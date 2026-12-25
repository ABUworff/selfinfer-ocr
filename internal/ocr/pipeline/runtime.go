//go:build ocr

// Package pipeline implements the self-developed Go OCR pipeline:
// PDFium rendering + native text layer / DB det / angle cls / fixed-bucket CTC rec / reading order.
// Runtime never invokes Python, RapidOCR, OpenCV or any external process.
package pipeline

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/ocr/ctc"
	"selfinfer-ocr/internal/ortbridge"
	"selfinfer-ocr/internal/pdfbridge"
)

const (
	// DefaultModelsDir / DefaultRuntimeDir：未显式指定且未设置 MYAGENT_MODELS_DIR /
	// MYAGENT_RUNTIME_DIR 时的默认目录（相对当前工作目录）。
	DefaultModelsDir = "runtime"
	DefaultRuntimeDir = "runtime"
	DetModelName = "ch_PP-OCRv4_det_infer.onnx"
	ClsModelName = "ch_ppocr_mobile_v2.0_cls_infer.onnx"
	RecModelName = "ch_PP-OCRv4_rec_infer.onnx"
	OrtDLLName   = "onnxruntime.dll"
	PdfDLLName   = "pdfium.dll"

	// RecBytesPerToken：rec 模型最大中间张量（[N,64,24,W/2] fp32）每 (N*W) token 占用的字节数。
	// 60×64×24×320×4B = 112.5 MiB ÷ (60×640 token) = 3072 B/token。
	// 用它把“中间张量体积上限”换算成“单批 token 上限”。
	RecBytesPerToken = 3072
)

type Runtime struct {
	mu       sync.Mutex
	Det      *ortbridge.Session
	Cls      *ortbridge.Session
	Rec      *ortbridge.Session
	Classes  []string
	ORTVer   string
	PDFVer   string
	Threads    int
	DetLimit   int
	DetMin     bool
	UseCls     bool
	Workers    int
	RecBatch   int
	// RecTokenBudget：rec 单批 token（N*W）上限，0 表示不限（默认，保持原行为）。
	RecTokenBudget int
	ExecMode   int
	DevicePlan string
	GPURatio   float64
	RecGPU     *ortbridge.Session // 混合调度时的第二路 rec 会话（DML）
	RecGPU2    *ortbridge.Session // 第二路独立 DML rec 会话（官方 DML 要求不同会话才能并发 Run）
	ModelsDir  string
	RuntimeDir string
	// SelfRec 非空时，rec 前向走自研引擎（输出紧凑 prob+classIdx），替代 ORT Rec/RecGPU。
	SelfRec       CompactRecRunner
	SelfRecLabel  string
	// PoolRec 非空时，rec 前向走支持多槽并发的外部引擎（如 OpenVINO CPU 多流），由引擎内部控制并发度。
	PoolRec PoolCompactRecRunner
}

// PoolCompactRecRunner 支持多路并发调用的紧凑输出 rec 引擎。
type PoolCompactRecRunner interface {
	CompactRecRunner
	Parallelism() int
}

func envInt(name string, def int) int {
	if v := strings.TrimSpace(os.Getenv(name)); v != "" {
		var n int
		if _, err := fmt.Sscanf(v, "%d", &n); err == nil && n > 0 {
			return n
		}
	}
	return def
}

// resolveRecTokenBudget 解析 rec 单批 token（N*W）上限：
//
//	MYAGENT_REC_TOKEN_BUDGET     单批 token 上限（正整数）；未设置/非法 → 不限（0）。
//	MYAGENT_REC_TOKEN_BUDGET_MIB 中间张量体积上限（MiB，正整数），按 RecBytesPerToken
//	                             换算成 token 数；仅在上一项未设置时生效。
//
// 两个变量都不设置时返回 0，调度行为与改造前完全一致。
func resolveRecTokenBudget() int {
	if v := strings.TrimSpace(os.Getenv("MYAGENT_REC_TOKEN_BUDGET")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	if v := strings.TrimSpace(os.Getenv("MYAGENT_REC_TOKEN_BUDGET_MIB")); v != "" {
		if m, err := strconv.Atoi(v); err == nil && m > 0 {
			return m * 1024 * 1024 / RecBytesPerToken
		}
	}
	return 0
}

func ResolveRuntimeDir(explicit string) string {
	if explicit != "" {
		return explicit
	}
	if v := os.Getenv("MYAGENT_RUNTIME_DIR"); v != "" {
		return v
	}
	return DefaultRuntimeDir
}

func ResolveModelsDir(explicit string) string {
	if explicit != "" {
		return explicit
	}
	if v := os.Getenv("MYAGENT_MODELS_DIR"); v != "" {
		return v
	}
	return DefaultModelsDir
}

// NewRuntime 加载官方 DLL 与 det/cls/rec 常驻会话（跨页复用）。
func NewRuntime(modelsDir, runtimeDir string) (*Runtime, error) {
	modelsDir = ResolveModelsDir(modelsDir)
	runtimeDir = ResolveRuntimeDir(runtimeDir)
	ortDLL := filepath.Join(runtimeDir, OrtDLLName)
	pdfDLL := filepath.Join(runtimeDir, PdfDLLName)
	for _, p := range []string{ortDLL, pdfDLL,
		filepath.Join(modelsDir, DetModelName),
		filepath.Join(modelsDir, ClsModelName),
		filepath.Join(modelsDir, RecModelName)} {
		if _, err := os.Stat(p); err != nil {
			return nil, fmt.Errorf("缺少运行时文件：%s", p)
		}
	}
	if err := ortbridge.Init(ortDLL); err != nil {
		return nil, fmt.Errorf("onnxruntime.dll 初始化失败：%w", err)
	}
	if err := pdfbridge.Init(pdfDLL); err != nil {
		return nil, fmt.Errorf("pdfium.dll 初始化失败：%w", err)
	}
	threads := envInt("MYAGENT_OCR_THREADS", 4)
	execMode := envInt("MYAGENT_ORT_EXEC_MODE", 0)
	det, err := ortbridge.CreateSessionEx(filepath.Join(modelsDir, DetModelName), threads, execMode)
	if err != nil {
		return nil, fmt.Errorf("det 会话创建失败：%w", err)
	}
	cls, err := ortbridge.CreateSessionEx(filepath.Join(modelsDir, ClsModelName), threads, execMode)
	if err != nil {
		det.Close()
		return nil, fmt.Errorf("cls 会话创建失败：%w", err)
	}
	rec, err := ortbridge.CreateSessionEx(filepath.Join(modelsDir, RecModelName), threads, execMode)
	if err != nil {
		det.Close()
		cls.Close()
		return nil, fmt.Errorf("rec 会话创建失败：%w", err)
	}
	classes, err := rec.Characters()
	if err != nil {
		det.Close()
		cls.Close()
		rec.Close()
		return nil, fmt.Errorf("rec 字典读取失败：%w", err)
	}
	if len(classes) != 6625 {
		det.Close()
		cls.Close()
		rec.Close()
		return nil, fmt.Errorf("rec 字典类别数 %d != 期望 6625（blank + 6623 + 空格）", len(classes))
	}
	detLimit := envInt("MYAGENT_DET_LIMIT", 384)
	useCls := strings.EqualFold(strings.TrimSpace(os.Getenv("MYAGENT_OCR_CLS")), "1")
	dmlDLL := os.Getenv("MYAGENT_DML_DLL")
	if dmlDLL == "" {
		dmlDLL = filepath.Join(runtimeDir, "dml", "onnxruntime", "capi", "onnxruntime.dll")
	}
	hasDML := common.Exists(dmlDLL)
	plan := strings.ToLower(strings.TrimSpace(os.Getenv("MYAGENT_OCR_DEVICE_PLAN")))
	if plan == "" || plan == "auto" {
		// 实测甜点区：DML 全 GPU（det+rec 走 DirectML）显著快于 CPU 与混合切分；
		// 无官方 DirectML 发行 DLL 时自动回退纯 CPU。
		plan = "cpu"
		if hasDML {
			plan = "dml"
		}
	}
	ratio := 0.0
	if v := strings.TrimSpace(os.Getenv("MYAGENT_OCR_GPU_RATIO")); v != "" {
		fmt.Sscanf(v, "%f", &ratio)
		if ratio < 0 {
			ratio = 0
		}
		if ratio > 1 {
			ratio = 1
		}
	}
	rt := &Runtime{
		Det: det, Cls: cls, Rec: rec, Classes: classes,
		ORTVer: ortbridge.Version(), PDFVer: pdfbridge.Version(),
		Threads: threads, DetLimit: detLimit, DetMin: true,
		UseCls: useCls, Workers: envInt("MYAGENT_OCR_WORKERS", 4),
		RecBatch: envInt("MYAGENT_OCR_BATCH", 64), ExecMode: execMode,
		RecTokenBudget: resolveRecTokenBudget(),
		DevicePlan: plan, GPURatio: ratio,
		ModelsDir: modelsDir, RuntimeDir: runtimeDir,
	}
	if plan != "cpu" {
		if err := ortbridge.InitDML(dmlDLL); err != nil {
			return nil, fmt.Errorf("DirectML 初始化失败（devicePlan=%s）：%w", plan, err)
		}
		dmlDet, err := ortbridge.CreateDMLSession(filepath.Join(modelsDir, DetModelName), threads, true)
		if err != nil {
			return nil, fmt.Errorf("DML det 会话创建失败：%w", err)
		}
		dmlRec, err := ortbridge.CreateDMLSession(filepath.Join(modelsDir, RecModelName), threads, true)
		if err != nil {
			dmlDet.Close()
			return nil, fmt.Errorf("DML rec 会话创建失败：%w", err)
		}
		dmlRec2, err := ortbridge.CreateDMLSession(filepath.Join(modelsDir, RecModelName), threads, true)
		if err != nil {
			dmlDet.Close()
			dmlRec.Close()
			return nil, fmt.Errorf("DML rec2 会话创建失败：%w", err)
		}
		switch plan {
		case "dml":
			rt.Det, rt.Rec, rt.RecGPU, rt.RecGPU2 = dmlDet, dmlRec, dmlRec, dmlRec2
		case "det-dml-rec-cpu":
			rt.Det, rt.Rec, rt.RecGPU = dmlDet, rec, nil
			dmlRec.Close()
			dmlRec2.Close()
		case "det-cpu-rec-dml":
			rt.Det, rt.Rec, rt.RecGPU, rt.RecGPU2 = det, dmlRec, dmlRec, dmlRec2
			dmlDet.Close()
		case "hybrid":
			rt.Det, rt.Rec, rt.RecGPU = det, rec, dmlRec
			dmlDet.Close()
			dmlRec2.Close()
		default:
			dmlDet.Close()
			dmlRec.Close()
			dmlRec2.Close()
			return nil, fmt.Errorf("未知 devicePlan：%s", plan)
		}
		if rt.Det != det {
			det.Close()
		}
		if rt.Rec != rec {
			rec.Close()
		}
	}
	return rt, nil
}

func (r *Runtime) Close() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.Det != nil { r.Det.Close(); r.Det = nil }
	if r.Cls != nil { r.Cls.Close(); r.Cls = nil }
	if r.Rec != nil { r.Rec.Close(); r.Rec = nil }
	if r.RecGPU != nil { r.RecGPU.Close(); r.RecGPU = nil }
	if r.RecGPU2 != nil { r.RecGPU2.Close(); r.RecGPU2 = nil }
	ortbridge.Shutdown()
	ortbridge.ShutdownDML()
	pdfbridge.Shutdown()
}

func (r *Runtime) Status() map[string]interface{} {
	return map[string]interface{}{
		"ocr": true,
		"ortVersion": r.ORTVer,
		"pdfium": r.PDFVer,
		"modelsDir": r.ModelsDir,
		"runtimeDir": r.RuntimeDir,
		"classes": len(r.Classes),
		"threads": r.Threads,
		"detLimit": r.DetLimit,
		"workers": r.Workers,
		"recBatch": r.RecBatch,
		"recTokenBudget": r.RecTokenBudget,
		"useCls": r.UseCls,
		"execMode": r.ExecMode,
		"devicePlan": r.DevicePlan,
		"gpuRatio": r.GPURatio,
		"dmlVersion": ortbridge.DMLVersion(),
		"detSession": r.Det != nil,
		"recGPUSession": r.RecGPU != nil,
		"clsSession": r.Cls != nil,
		"recSession": r.Rec != nil,
	}
}

// DecodeLine 用自写贪心 CTC 解码单行输出。
func (r *Runtime) DecodeLine(probs [][]float64) (ctc.Result, error) {
	return ctc.GreedyDecode(probs, r.Classes)
}
