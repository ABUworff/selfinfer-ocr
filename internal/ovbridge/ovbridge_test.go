//go:build ocr && cgo

package ovbridge

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"selfinfer-ocr/internal/ortbridge"
)

func TestOVRouterCompactVsORT(t *testing.T) {
	dll := os.Getenv("MYAGENT_OV_DLL")
	if dll == "" {
		t.Skip("需要 MYAGENT_OV_DLL 指向 openvino_c.dll")
	}
	modelsDir := os.Getenv("MYAGENT_MODELS_DIR")
	if modelsDir == "" {
		t.Skip("需要 MYAGENT_MODELS_DIR 指向 PP-OCRv4 rec ONNX 模型目录")
	}
	onnx := filepath.Join(modelsDir, "ch_PP-OCRv4_rec_infer.onnx")
	if _, err := os.Stat(dll); err != nil {
		t.Skip("openvino_c.dll 不存在，跳过")
	}
	if err := Init(dll); err != nil {
		t.Fatalf("Init 失败: %v", err)
	}
	cfg := CompileConfig{MaxBatch: 8, CoreType: "PCORE_ONLY", PerfMode: "LATENCY", NumThreads: 8, NumStreams: 1}
	wm, err := CompileWidth(onnx, 192, cfg)
	if err != nil {
		t.Fatalf("CompileWidth 失败: %v", err)
	}
	defer wm.Close()

	slot, err := wm.NewSlot()
	if err != nil {
		t.Fatalf("NewSlot 失败: %v", err)
	}
	defer slot.Close()

	n, w := 4, 192
	input := make([]float32, n*3*48*w)
	rnd := rand.New(rand.NewSource(42))
	for i := range input {
		input[i] = rnd.Float32()*2 - 1
	}
	compact, tSteps, err := slot.RunCompact(input, n, w)
	if err != nil {
		t.Fatalf("RunCompact 失败: %v", err)
	}
	if len(compact) != n*tSteps*2 || tSteps <= 0 {
		t.Fatalf("紧凑输出长度异常: len=%d tSteps=%d n=%d", len(compact), tSteps, n)
	}

	// 与 ORT CPU 对齐验证
	runtimeDir := os.Getenv("MYAGENT_RUNTIME_DIR")
	if runtimeDir == "" {
		t.Skip("需要 MYAGENT_RUNTIME_DIR 指向 onnxruntime.dll 所在目录")
	}
	ortDLL := filepath.Join(runtimeDir, "onnxruntime.dll")
	if err := ortbridge.Init(ortDLL); err != nil {
		t.Skipf("ORT 不可用，跳过数值对比: %v", err)
	}
	sess, err := ortbridge.CreateSessionEx(onnx, 4, 0)
	if err != nil {
		t.Fatalf("ORT 会话创建失败: %v", err)
	}
	defer sess.Close()
	probs, dims, err := sess.Run(input, []int64{int64(n), 3, 48, int64(w)})
	if err != nil || len(dims) != 3 {
		t.Fatalf("ORT Run 失败: %v %v", err, dims)
	}
	tORT := int(dims[1])
	if tORT != tSteps || int(dims[2]) != 6625 {
		t.Fatalf("输出维度不一致: OV t=%d ORT dims=%v", tSteps, dims)
	}
	agree, total := 0, n*tORT
	maxPDiff := 0.0
	for r := 0; r < total; r++ {
		base := r * 6625
		bestC, bestP := 0, float64(probs[base])
		for c := 1; c < 6625; c++ {
			if float64(probs[base+c]) > bestP {
				bestC, bestP = c, float64(probs[base+c])
			}
		}
		if int(compact[2*r+1]) == bestC {
			agree++
		}
		if d := math.Abs(float64(compact[2*r]) - bestP); d > maxPDiff {
			maxPDiff = d
		}
	}
	rate := float64(agree) / float64(total)
	t.Logf("OV vs ORT: tSteps=%d argmax一致率=%.4f maxProbDiff=%.6f", tSteps, rate, maxPDiff)
	if rate < 0.999 || maxPDiff > 1e-3 {
		t.Fatalf("数值对齐失败: argmax=%.4f maxPDiff=%f", rate, maxPDiff)
	}

	// 多槽并发测试（验证 InferSlot 并发安全）
	wm2, err := CompileWidth(onnx, 320, CompileConfig{MaxBatch: 64, CoreType: "PCORE_ONLY", PerfMode: "THROUGHPUT", NumThreads: 2, NumStreams: 4})
	if err != nil {
		t.Fatalf("CompileWidth THROUGHPUT 失败: %v", err)
	}
	defer wm2.Close()
	var wg sync.WaitGroup
	errs := make([]error, 4)
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			s, e := wm2.NewSlot()
			if e != nil { errs[idx] = e; return }
			defer s.Close()
			in := make([]float32, 16*3*48*320)
			_, ts, e := s.RunCompact(in, 16, 320)
			if e == nil && ts <= 0 {
				e = errBadSteps{}
			}
			errs[idx] = e
		}(i)
	}
	wg.Wait()
	for i, e := range errs {
		if e != nil {
			t.Fatalf("并发槽 %d 失败: %v", i, e)
		}
	}
}

type errBadSteps struct{}
func (errBadSteps) Error() string { return "tSteps<=0" }
