//go:build ocr

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/ocr/pipeline"
	"selfinfer-ocr/internal/ocr/selfrec"
	"selfinfer-ocr/internal/ortbridge"
	"selfinfer-ocr/internal/ovbridge"
	"selfinfer-ocr/internal/pdfbridge"
	"selfinfer-ocr/internal/selfinfer"
)

var (
	rtMu sync.Mutex
	rt   *pipeline.Runtime
)

func getRuntime(req Request) (*pipeline.Runtime, error) {
	rtMu.Lock()
	defer rtMu.Unlock()
	if rt != nil {
		return rt, nil
	}
	r, err := pipeline.NewRuntime(
		strOf(req.Payload, "modelsDir"),
		strOf(req.Payload, "runtimeDir"),
	)
	if err != nil {
		return nil, err
	}
	if strings.EqualFold(strings.TrimSpace(os.Getenv("MYAGENT_REC_ENGINE")), "ov") {
		ovDLL := os.Getenv("MYAGENT_OV_DLL")
		if ovDLL == "" {
			// 默认在运行时目录里找 openvino_c.dll；也可用 MYAGENT_OV_DLL 指定完整路径。
			ovDLL = filepath.Join(r.RuntimeDir, "openvino_c.dll")
		}
		if err := ovbridge.Init(ovDLL); err != nil {
			return nil, fmt.Errorf("OpenVINO 初始化失败：%w", err)
		}
		modelPath := os.Getenv("MYAGENT_OV_MODEL")
		if modelPath == "" {
			modelPath = filepath.Join(r.ModelsDir, pipeline.RecModelName)
		}
		cfg := ovbridge.CompileConfig{
			MaxBatch:   envIntDefault("MYAGENT_OCR_BATCH", 64),
			CoreType:   envStrDefault("MYAGENT_OV_CORE_TYPE", "PCORE_ONLY"),
			PerfMode:   envStrDefault("MYAGENT_OV_PERF_MODE", "LATENCY"),
			NumThreads: envIntDefault("MYAGENT_OV_THREADS", 2),
			NumStreams: envIntDefault("MYAGENT_OV_STREAMS", 4),
			EnablePin:  os.Getenv("MYAGENT_OV_PIN") != "0",
		}
		if prec := os.Getenv("MYAGENT_OV_PRECISION"); prec != "" {
			cfg.ExtraPairs = append(cfg.ExtraPairs, [2]string{"INFERENCE_PRECISION_HINT", prec})
		}
		conc := envIntDefault("MYAGENT_OV_CONC", 4)
		pool, err := ovbridge.NewPool(modelPath, []int{128, 192, 256, 320, 480, 640}, cfg, conc)
		if err != nil {
			return nil, fmt.Errorf("OpenVINO rec 池初始化失败：%w", err)
		}
		r.PoolRec = pool
		r.SelfRecLabel = fmt.Sprintf("ov-%s-%s-c%d", cfg.CoreType, cfg.PerfMode, conc)
	}
	if strings.EqualFold(strings.TrimSpace(os.Getenv("MYAGENT_REC_ENGINE")), "self") {
		// 自研引擎：单实例内部用 runMu 串行化调用，批级并行只能靠多实例。
		// MYAGENT_SELFREC_PARALLEL=1（默认）保持现状；调大时每个实例分到一组物理核。
		// 自研引擎权重默认取模型目录下的 rec_ppocrv4.wbin / rec_ppocrv4.wgraph，
		// 也可用 MYAGENT_SELFREC_WBIN / MYAGENT_SELFREC_WGRAPH 指定完整路径。
		wbin := envStrDefault("MYAGENT_SELFREC_WBIN", filepath.Join(r.ModelsDir, "rec_ppocrv4.wbin"))
		wgraph := envStrDefault("MYAGENT_SELFREC_WGRAPH", filepath.Join(r.ModelsDir, "rec_ppocrv4.wgraph"))
		instances := envIntDefault("MYAGENT_SELFREC_PARALLEL", 1)
		quant := envIntDefault("MYAGENT_SELFREC_QUANT", 0)
		topo := selfinfer.DetectTopology()
		cpus := topo.PCoreMain
		if len(cpus) == 0 {
			cpus = topo.PCoreSMT
		}
		if len(cpus) == 0 {
			return nil, fmt.Errorf("自研 rec 引擎池初始化失败：未检测到可用 CPU（自研引擎需 --ocr 且启用 CGO）")
		}
		threadsPerInst := envIntDefault("MYAGENT_SELFREC_THREADS", 0)
		var explicitIDs [][]int
		if s := strings.TrimSpace(os.Getenv("MYAGENT_SELFREC_CPUSETS")); s != "" {
			for _, grp := range strings.Split(s, ";") {
				var ids []int
				for _, part := range strings.Split(grp, ",") {
					part = strings.TrimSpace(part)
					if part == "" {
						continue
					}
					if v, err := strconv.Atoi(part); err == nil && v >= 0 {
						ids = append(ids, v)
					}
				}
				if len(ids) > 0 {
					explicitIDs = append(explicitIDs, ids)
				}
			}
		}
		pool, err := selfrec.NewPool(selfrec.Config{
			WBin: wbin, WGraph: wgraph, QuantMode: quant, OutputMode: 2, CPUIds: cpus,
			Threads: threadsPerInst, ExplicitCPUIds: explicitIDs,
		}, instances)
		if err != nil {
			return nil, fmt.Errorf("自研 rec 引擎池初始化失败：%w", err)
		}
		r.SelfRec = pool
		r.SelfRecLabel = fmt.Sprintf("self-q%d-p%d", quant, instances)
		if instances >= 3 && r.RecTokenBudget <= 0 {
			// 单实例在 b5（N=60,W=640）实测峰值 ~3.6 GB，3 实例约 10.8 GB / 15.7 GB，
			// 建议同时设置 MYAGENT_REC_TOKEN_BUDGET 压小中间张量。
			fmt.Fprintf(os.Stderr, "[ocr] 警告：自研 rec 引擎实例数 %d 且未设 token 预算，内存峰值可能过高\n", instances)
		}
	}
	rt = r
	return rt, nil
}

func envIntDefault(key string, def int) int {
	if s := strings.TrimSpace(os.Getenv(key)); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v > 0 {
			return v
		}
	}
	return def
}

func envStrDefault(key, def string) string {
	if s := strings.TrimSpace(os.Getenv(key)); s != "" {
		return s
	}
	return def
}

func ocrHealthStatus() map[string]interface{} {
	modelsDir := pipeline.ResolveModelsDir("")
	runtimeDir := pipeline.ResolveRuntimeDir("")
	ortDLL := filepath.Join(runtimeDir, pipeline.OrtDLLName)
	pdfDLL := filepath.Join(runtimeDir, pipeline.PdfDLLName)
	status := map[string]interface{}{
		"ocr":             true,
		"modelsDir":       modelsDir,
		"runtimeDir":      runtimeDir,
		"ortDllExists":    common.Exists(ortDLL),
		"pdfiumDllExists": common.Exists(pdfDLL),
		"detModelExists":  common.Exists(filepath.Join(modelsDir, pipeline.DetModelName)),
		"clsModelExists":  common.Exists(filepath.Join(modelsDir, pipeline.ClsModelName)),
		"recModelExists":  common.Exists(filepath.Join(modelsDir, pipeline.RecModelName)),
	}
	if common.Exists(ortDLL) {
		if err := ortbridge.Init(ortDLL); err == nil {
			status["ortVersion"] = ortbridge.Version()
			status["ortDllLoaded"] = true
		} else {
			status["ortDllError"] = err.Error()
		}
	}
	if common.Exists(pdfDLL) {
		if err := pdfbridge.Init(pdfDLL); err == nil {
			status["pdfiumLoaded"] = true
		} else {
			status["pdfiumError"] = err.Error()
		}
	}
	rtMu.Lock()
	status["sessionsLoaded"] = rt != nil
	rtMu.Unlock()
	return status
}

func handleOp(role string, req Request, guard *JobGuard) Response {
	switch req.Op {
	case "ping":
		st := map[string]interface{}{
			"role": role, "alive": true, "jobObject": guard.Enabled(), "ocr": true,
		}
		rtMu.Lock()
		st["sessionsLoaded"] = rt != nil
		rtMu.Unlock()
		return Response{ID: req.ID, OK: true, Data: st}
	case "cancel":
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{
			"canceled": true, "jobObject": guard.Enabled(),
			"note": "Job Object 负责子进程树回收；取消状态在调用方生效",
		}}
	case "shutdown":
		rtMu.Lock()
		if rt != nil {
			rt.Close()
			rt = nil
		}
		rtMu.Unlock()
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"shutdown": true}}

	case "probe-pdf":
		pdfPath := strOf(req.Payload, "pdfPath")
		if pdfPath == "" {
			return errResponse(req.ID, "VALIDATION_ERROR", "pdfPath 不能为空")
		}
		r, err := getRuntime(req)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		doc, err := pdfbridge.Load(pdfPath)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		defer doc.Close()
		maxSample := 0
		if v, ok := req.Payload["maxSample"].(float64); ok {
			maxSample = int(v)
		}
		res, err := r.ProbePDF(doc, maxSample)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"probe": res}}

	case "extract-text":
		pdfPath := strOf(req.Payload, "pdfPath")
		if pdfPath == "" {
			return errResponse(req.ID, "VALIDATION_ERROR", "pdfPath 不能为空")
		}
		r, err := getRuntime(req)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		doc, err := pdfbridge.Load(pdfPath)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		defer doc.Close()
		page := 1
		if v, ok := req.Payload["page"].(float64); ok && int(v) > 0 {
			page = int(v)
		}
		res, err := r.ExtractText(doc, page-1)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"text": res}}

	case "ocr-page":
		pdfPath := strOf(req.Payload, "pdfPath")
		if pdfPath == "" {
			return errResponse(req.ID, "VALIDATION_ERROR", "pdfPath 不能为空")
		}
		r, err := getRuntime(req)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		doc, err := pdfbridge.Load(pdfPath)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		defer doc.Close()
		page := 1
		if v, ok := req.Payload["page"].(float64); ok && int(v) > 0 {
			page = int(v)
		}
		dpi := 200
		if v, ok := req.Payload["dpi"].(float64); ok && int(v) > 0 {
			dpi = int(v)
		}
		res, err := r.OCRPage(doc, page-1, pipeline.OCRPageOptions{DPI: dpi})
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"pageResult": res}}

	case "ocr-pages":
		pdfPath := strOf(req.Payload, "pdfPath")
		jsonPath := strOf(req.Payload, "jsonPath")
		if pdfPath == "" || jsonPath == "" {
			return errResponse(req.ID, "VALIDATION_ERROR", "ocr-pages 需要 pdfPath/jsonPath")
		}
		if err := common.GuardWritePath("", jsonPath); err != nil {
			return errResponse(req.ID, "FORBIDDEN", err.Error())
		}
		opts := pipeline.EPUBOptions{
			StartPage: int(toFloat(req.Payload["startPage"])),
			EndPage:   int(toFloat(req.Payload["endPage"])),
			DPI:       int(toFloat(req.Payload["dpi"])),
			Title:     strOf(req.Payload, "title"),
			Author:    strOf(req.Payload, "author"),
		}
		res, err := runStageA(pdfPath, jsonPath, opts)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"result": res}}

	case "pdf-to-epub":
		pdfPath := strOf(req.Payload, "pdfPath")
		if pdfPath == "" {
			return errResponse(req.ID, "VALIDATION_ERROR", "pdfPath 不能为空")
		}
		outPath := strOf(req.Payload, "outputPath")
		if outPath == "" {
			title := strOf(req.Payload, "title")
			if title == "" {
				title = filepath.Base(pdfPath)
			}
			outPath = filepath.Join(common.ExportDir(), title+".epub")
		}
		if err := common.GuardWritePath("", outPath); err != nil {
			return errResponse(req.ID, "FORBIDDEN", err.Error())
		}
		opts := pipeline.EPUBOptions{
			StartPage: int(toFloat(req.Payload["startPage"])),
			EndPage:   int(toFloat(req.Payload["endPage"])),
			DPI:       int(toFloat(req.Payload["dpi"])),
			Title:     strOf(req.Payload, "title"),
			Author:    strOf(req.Payload, "author"),
		}
		res, err := runOrchestratedPDFToEPUB(pdfPath, outPath, opts,
			strOf(req.Payload, "style"), strOf(req.Payload, "workDir"), false)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{"result": res}}

	case "render-region":
		pdfPath := strOf(req.Payload, "pdfPath")
		outputPath := strOf(req.Payload, "outputPath")
		raw, ok := req.Payload["bbox"].([]interface{})
		if pdfPath == "" || outputPath == "" || !ok || len(raw) != 4 {
			return errResponse(req.ID, "VALIDATION_ERROR", "render-region 需要 pdfPath/outputPath/bbox[4]")
		}
		if err := common.GuardWritePath("", outputPath); err != nil {
			return errResponse(req.ID, "FORBIDDEN", err.Error())
		}
		var bbox [4]float64
		for i := 0; i < 4; i++ {
			bbox[i] = toFloat(raw[i])
		}
		r, err := getRuntime(req)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		doc, err := pdfbridge.Load(pdfPath)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		defer doc.Close()
		page := 1
		if v, ok := req.Payload["page"].(float64); ok && int(v) > 0 {
			page = int(v)
		}
		dpi := 300
		if v, ok := req.Payload["dpi"].(float64); ok && int(v) > 0 {
			dpi = int(v)
		}
		data, w, h, err := r.RenderRegion(doc, page-1, bbox, dpi)
		if err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		if err := common.AtomicWrite(outputPath, data); err != nil {
			return errResponse(req.ID, "IO_ERROR", err.Error())
		}
		return Response{ID: req.ID, OK: true, Data: map[string]interface{}{
			"savedPath": outputPath, "width": w, "height": h, "bytes": len(data),
		}}

	default:
		return errResponse(req.ID, "UNSUPPORTED", fmt.Sprintf("未知操作：%s", req.Op))
	}
}

func strOf(m map[string]interface{}, key string) string {
	if m == nil {
		return ""
	}
	if s, ok := m[key].(string); ok {
		return s
	}
	return ""
}

func toFloat(v interface{}) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case int:
		return float64(x)
	default:
		return 0
	}
}
