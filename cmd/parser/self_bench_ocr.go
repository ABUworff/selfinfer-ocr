//go:build ocr && cgo

package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"selfinfer-ocr/internal/ocr/pipeline"
	"selfinfer-ocr/internal/ocr/selfrec"
	"selfinfer-ocr/internal/ortbridge"
	"selfinfer-ocr/internal/pdfbridge"
	"selfinfer-ocr/internal/selfinfer"
)

func parseBenchPages(s string) ([]int, error) {
	start, end, err := parsePageRange(s)
	if err != nil || start <= 0 {
		return nil, fmt.Errorf("非法页码：%s", s)
	}
	out := make([]int, 0, end-start+1)
	for p := start; p <= end; p++ {
		out = append(out, p-1)
	}
	return out, nil
}

func subInts(a []int, n int) []int {
	if n > len(a) {
		n = len(a)
	}
	return append([]int(nil), a[:n]...)
}

func concatInts(lists ...[]int) []int {
	var out []int
	for _, l := range lists {
		out = append(out, l...)
	}
	return out
}

func cosineSim(a, b []float32) float64 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var dot, na, nb float64
	for i := 0; i < n; i++ {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 || math.IsNaN(na) || math.IsNaN(nb) || math.IsInf(na, 0) || math.IsInf(nb, 0) {
		return 0
	}
	cs := dot / (math.Sqrt(na) * math.Sqrt(nb))
	if math.IsNaN(cs) || math.IsInf(cs, 0) {
		return 0
	}
	return cs
}

func benchRecRun(runFn func() error, iters int) (float64, error) {
	if err := runFn(); err != nil { // 预热
		return 0, err
	}
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if err := runFn(); err != nil {
			return 0, err
		}
	}
	return float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters), nil
}

// runSelfBench 阶段 1 基准：int8 VNNI GEMM 单算子吞吐、P-Core 线程扩展曲线、
// 以及自研 rec 全模型 vs ORT CPU v1.29 / ORT DML 的真实裁片耗时与精度对比。
func runSelfBench(args []string) int {
	fs := flag.NewFlagSet("self-bench", flag.ContinueOnError)
	mode := fs.String("mode", "all", "gemm | rec | all")
	wbin := fs.String("wbin", "", "rec .wbin 路径（默认 <models-dir>/rec_ppocrv4.wbin，或 MYAGENT_SELFREC_WBIN）")
	wgraph := fs.String("wgraph", "", "rec .wgraph 路径（默认 <models-dir>/rec_ppocrv4.wgraph，或 MYAGENT_SELFREC_WGRAPH）")
	modelsDir := fs.String("models-dir", "", "ONNX 模型目录")
	runtimeDir := fs.String("runtime-dir", "", "ORT/PDFium 运行时目录")
	inputPDF := fs.String("input", "", "样本 PDF（rec 基准模式必填）")
	pagesStr := fs.String("pages", "214", "基准页码（1-based，如 214 或 200-229）")
	dpi := fs.Int("dpi", 120, "渲染 DPI")
	maxBatch := fs.Int("max-batch", 64, "rec 最大 batch")
	gemmIters := fs.Int("gemm-iters", 20, "GEMM 单算子计时迭代次数")
	recIters := fs.Int("rec-iters", 3, "rec 整批计时迭代次数")
	skipThreads := fs.Bool("skip-thread-sweep", false, "跳过全模型线程扫描")
	selfParallel := fs.Int("self-parallel", 1, "自研 rec 引擎实例数（>1 时批级并行，物理核按实例切分）")
	if err := fs.Parse(args); err != nil {
		return 2
	}

	result := map[string]interface{}{}
	topo := selfinfer.DetectTopology()
	result["topology"] = topo
	fmt.Fprintf(os.Stderr, "[self-bench] topology: P-Core=%d E-Core=%d avx2=%v avxvnni=%v main=%v smt=%v e=%v\n",
		topo.PCoreCount, topo.ECoreCount, topo.HasAVX2, topo.HasAVXVNni,
		topo.PCoreMain, topo.PCoreSMT, topo.ECoreLogical)

	// 1) GEMM 单算子吞吐与线程扩展
	if *mode == "gemm" || *mode == "all" {
		type gemmShape struct{ M, K, N int }
		shapes := []gemmShape{{8192, 64, 128}, {4096, 128, 256}, {2048, 256, 480}, {1024, 480, 960}, {1024, 120, 6625}}
		type gemmRow struct {
			M, K, N   int
			Kind      string `json:"-"`
			Group     string  `json:"group"`
			Threads   int     `json:"threads"`
			Quant     string  `json:"quant"`
			Ms        float64 `json:"ms"`
			GFLOPS    float64 `json:"gflops"`
		}
		var rows []gemmRow
		for _, sh := range shapes {
			// 单核 P-Core
			for _, qm := range []int{0, 1} {
				qname := "int8-vnni"
				if qm == 1 {
					qname = "fp32-avx2"
				}
				ms, gf, err := selfinfer.BenchGEMM(sh.M, sh.K, sh.N, 1, subInts(topo.PCoreMain, 1), qm, *gemmIters)
				if err != nil {
					fmt.Fprintln(os.Stderr, "GEMM 基准失败：", err)
					return 1
				}
				rows = append(rows, gemmRow{sh.M, sh.K, sh.N, qname, "P物理核单线程", 1, qname, round2(ms), round2(gf)})
			}
			// 多线程配置（同一 int8 / fp32）
			threadCfgs := []struct {
				group string
				ids   []int
			}{
				{"P物理核x2", subInts(topo.PCoreMain, 2)},
				{"P物理核x4", subInts(topo.PCoreMain, 4)},
				{"P物理核x8", subInts(topo.PCoreMain, 8)},
				{"P超线程x16", subInts(topo.PCoreSMT, 16)},
				{"E核x16", subInts(topo.ECoreLogical, 16)},
				{"P物理8+E8", concatInts(subInts(topo.PCoreMain, 8), subInts(topo.ECoreLogical, 8))},
			}
			for _, tc := range threadCfgs {
				for _, qm := range []int{0, 1} {
					qname := "int8-vnni"
					if qm == 1 {
						qname = "fp32-avx2"
					}
					ms, gf, err := selfinfer.BenchGEMM(sh.M, sh.K, sh.N, len(tc.ids), tc.ids, qm, *gemmIters)
					if err != nil {
						fmt.Fprintln(os.Stderr, "GEMM 多线程基准失败：", err)
						return 1
					}
					rows = append(rows, gemmRow{sh.M, sh.K, sh.N, qname, tc.group, len(tc.ids), qname, round2(ms), round2(gf)})
				}
			}
		}
		result["gemm"] = rows
		fmt.Fprintf(os.Stderr, "[self-bench] gemm 完成，共 %d 组\n", len(rows))
	}

	// 2) rec 真实裁片整模型基准
	if *mode == "rec" || *mode == "all" {
		if err := os.Setenv("MYAGENT_OCR_DEVICE_PLAN", "cpu"); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		rt, err := pipeline.NewRuntime(*modelsDir, *runtimeDir)
		if err != nil {
			fmt.Fprintln(os.Stderr, "ORT Runtime 初始化失败：", err)
			return 1
		}
		defer rt.Close()
		// 权重路径优先级：命令行 > 环境变量 > 模型目录默认值。
		if *wbin == "" {
			*wbin = strings.TrimSpace(os.Getenv("MYAGENT_SELFREC_WBIN"))
		}
		if *wbin == "" {
			*wbin = filepath.Join(rt.ModelsDir, "rec_ppocrv4.wbin")
		}
		if *wgraph == "" {
			*wgraph = strings.TrimSpace(os.Getenv("MYAGENT_SELFREC_WGRAPH"))
		}
		if *wgraph == "" {
			*wgraph = filepath.Join(rt.ModelsDir, "rec_ppocrv4.wgraph")
		}
		if *inputPDF == "" {
			fmt.Fprintln(os.Stderr, "self-bench rec 模式需要 --input 指定样本 PDF")
			return 2
		}
		doc, err := pdfbridge.Load(*inputPDF)
		if err != nil {
			fmt.Fprintln(os.Stderr, "打开 PDF 失败：", err)
			return 1
		}
		defer doc.Close()

		pageIdx, err := parseBenchPages(*pagesStr)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 2
		}
		tCollect := time.Now()
		batches, crops, err := rt.CollectRecBatches(doc, pageIdx, *dpi, *maxBatch)
		if err != nil {
			fmt.Fprintln(os.Stderr, "收集 rec 批次失败：", err)
			return 1
		}
		var batchShapes []string
		for bi, b := range batches {
			batchShapes = append(batchShapes, fmt.Sprintf("b%d(N=%d,W=%d)", bi, b.N, b.Width))
		}
		fmt.Fprintf(os.Stderr, "[self-bench] batches: %s\n", strings.Join(batchShapes, " "))
		result["cropCount"] = len(crops)
		result["batchCount"] = len(batches)
		result["collectMs"] = round2(float64(time.Since(tCollect).Microseconds()) / 1000.0)
		result["dpi"] = *dpi
		result["pages"] = *pagesStr
		fmt.Fprintf(os.Stderr, "[self-bench] 收集裁片 %d 行、%d 批完成（%.1f ms）\n", len(crops), len(batches), result["collectMs"])

		recONNX := filepath.Join(rt.ModelsDir, pipeline.RecModelName)
		// ORT CPU rec（固定 4 intra 线程作为现有基线，并额外记录 8 线程）
		ortCPU, err := ortbridge.CreateSessionEx(recONNX, 4, 0)
		if err != nil {
			fmt.Fprintln(os.Stderr, "创建 ORT CPU rec 会话失败：", err)
			return 1
		}
		defer ortCPU.Close()
		ortRun := func(sess *ortbridge.Session) func() error {
			return func() error {
				for _, b := range batches {
					out, dims, err := sess.Run(b.Input, []int64{int64(b.N), 3, 48, int64(b.Width)})
					if err != nil {
						return err
					}
					// 模拟现有流水线的逐行概率转换开销（基准对比公平起见也计入）
					_ = dims
					_ = out
				}
				return nil
			}
		}
		ortCPUMs, err := benchRecRun(ortRun(ortCPU), *recIters)
		if err != nil {
			fmt.Fprintln(os.Stderr, "ORT CPU rec 推理失败：", err)
			return 1
		}
		ortRecSummary := map[string]interface{}{"cpuMsPerPass": round2(ortCPUMs)}
		ortCPU8, err8 := ortbridge.CreateSessionEx(recONNX, 8, 0)
		if err8 == nil {
			ms8, e8 := benchRecRun(ortRun(ortCPU8), *recIters)
			if e8 == nil {
				ortRecSummary["cpu8MsPerPass"] = round2(ms8)
			}
			ortCPU8.Close()
		}

		// 取前若干批做精度对比（全 softmax 概率 + CTC 文本）
		refBatches := len(batches)
		if refBatches > 6 {
			refBatches = 6
		}
		type refItem struct {
			probs  []float32
			compact []float32
			tSteps int
			text   string
		}
		refs := make([]refItem, refBatches)
		for i := 0; i < refBatches; i++ {
			b := batches[i]
			out, dims, err := ortCPU.Run(b.Input, []int64{int64(b.N), 3, 48, int64(b.Width)})
			if err != nil || len(dims) != 3 {
				fmt.Fprintln(os.Stderr, "ORT CPU 参考推理失败：", err)
				return 1
			}
			tSteps := int(dims[1])
			comp := pipeline.FillCompactFromProbs(out, tSteps, 6625)
			dec, err := pipeline.DecodeCompactLine(comp, tSteps, rt.Classes)
			if err != nil {
				fmt.Fprintln(os.Stderr, "参考 CTC 解码失败：", err)
				return 1
			}
			refs[i] = refItem{probs: out, compact: comp, tSteps: tSteps, text: dec.Text}
		}

		// ORT DML rec
		dmlDLL := filepath.Join(rt.RuntimeDir, "dml", "onnxruntime", "capi", "onnxruntime.dll")
		if err := ortbridge.InitDML(dmlDLL); err == nil {
			dmlSess, derr := ortbridge.CreateDMLSession(recONNX, 4, true)
			if derr == nil {
				dmlMs, derr2 := benchRecRun(ortRun(dmlSess), *recIters)
				if derr2 == nil {
					ortRecSummary["dmlMsPerPass"] = round2(dmlMs)
					ortRecSummary["dmlVersion"] = ortbridge.DMLVersion()
				} else {
					ortRecSummary["dmlErr"] = derr2.Error()
				}
				dmlSess.Close()
			} else {
				ortRecSummary["dmlErr"] = derr.Error()
			}
		} else {
			ortRecSummary["dmlInitErr"] = err.Error()
		}
		result["ortRec"] = ortRecSummary
		fmt.Fprintf(os.Stderr, "[self-bench] ORT rec 基线完成：%v\n", ortRecSummary)

		// 自研全 softmax 输出精度对比（FP32 AVX2 与 int8 VNNI）
		accQMs := []int{1, 0}
		if s := os.Getenv("SELF_BENCH_QMS"); s != "" {
			accQMs = nil
			for _, part := range strings.Split(s, ",") {
				if p, err := strconv.Atoi(strings.TrimSpace(part)); err == nil && (p == 0 || p == 1) {
					accQMs = append(accQMs, p)
				}
			}
		}
		accList := []map[string]interface{}{}
		for _, qm := range accQMs {
			name := "fp32-avx2"
			if qm == 0 {
				name = "int8-vnni"
			}
			eng, err := selfinfer.NewEngine(*wbin, *wgraph, 8, subInts(topo.PCoreMain, 8), qm, 0)
			if err != nil {
				fmt.Fprintln(os.Stderr, "创建自研引擎（精度校验）失败：", err)
				return 1
			}
			cosSum := 0.0
			minCos := 2.0
			argmaxMatch, totalSteps := 0, 0
			textMatch, textTotal := 0, 0
			for i := 0; i < refBatches; i++ {
				b := batches[i]
				out, dims, err := eng.Run(b.Input, b.N, 3, 48, b.Width)
				if err != nil {
					fmt.Fprintln(os.Stderr, "自研整模型推理失败：", err)
					eng.Close()
					return 1
				}
				tSteps := int(dims[1])
				if len(dims) != 3 || dims[2] != 6625 {
					fmt.Fprintln(os.Stderr, "自研输出形状异常：", dims)
					eng.Close()
					return 1
				}
				cs := cosineSim(out, refs[i].probs)
				cosSum += cs
				if cs < minCos {
					minCos = cs
				}
				comp := pipeline.FillCompactFromProbs(out, tSteps, 6625)
				for s := 0; s < b.N*tSteps; s++ {
					totalSteps++
					if comp[2*s+1] == refs[i].compact[2*s+1] {
						argmaxMatch++
					}
				}
				dec, derr := pipeline.DecodeCompactLine(comp, tSteps, rt.Classes)
				if derr == nil {
					textTotal += b.N
					// 与参考逐行比较
					// 这里按行切分统计
					_ = dec
					refTexts := make([]string, b.N)
					for r := 0; r < b.N; r++ {
						dr, err2 := pipeline.DecodeCompactLine(refs[i].compact[r*tSteps*2:(r+1)*tSteps*2], tSteps, rt.Classes)
						if err2 == nil {
							refTexts[r] = dr.Text
						}
						ds, err3 := pipeline.DecodeCompactLine(comp[r*tSteps*2:(r+1)*tSteps*2], tSteps, rt.Classes)
						if err3 == nil && ds.Text == refTexts[r] {
							textMatch++
						}
					}
				}
			}
			accList = append(accList, map[string]interface{}{
				"mode": name, "batches": refBatches, "lines": textTotal,
				"meanCosine": round4(cosSum / float64(refBatches)), "minBatchCosine": round4(minCos),
				"argmaxAgreement": round4(float64(argmaxMatch) / math.Max(1, float64(totalSteps))),
				"textExactMatch":  round4(float64(textMatch) / math.Max(1, float64(textTotal))),
				"textMatched":     textMatch, "textTotal": textTotal,
			})
			eng.Close()
			fmt.Fprintf(os.Stderr, "[self-bench] 精度 %s 完成\n", name)
		}
		result["accuracy"] = accList

		// 自研紧凑输出吞吐与线程扫描
		type recCfg struct {
			quant string
			qm    int
			group string
			ids   []int
		}
		var cfgs []recCfg
		if *skipThreads {
			cfgs = []recCfg{
				{"int8-vnni", 0, "P物理8", subInts(topo.PCoreMain, 8)},
				{"fp32-avx2", 1, "P物理8", subInts(topo.PCoreMain, 8)},
			}
		} else {
			for _, t := range []int{1, 2, 4, 6, 8} {
				cfgs = append(cfgs, recCfg{"int8-vnni", 0, "P物理" + strconv.Itoa(t), subInts(topo.PCoreMain, t)})
			}
			for _, t := range []int{10, 12, 16} {
				cfgs = append(cfgs, recCfg{"int8-vnni", 0, "P超线程" + strconv.Itoa(t), subInts(topo.PCoreSMT, t)})
			}
			cfgs = append(cfgs, recCfg{"int8-vnni", 0, "E核16", subInts(topo.ECoreLogical, 16)})
			cfgs = append(cfgs, recCfg{"int8-vnni", 0, "P物理8+E8", concatInts(subInts(topo.PCoreMain, 8), subInts(topo.ECoreLogical, 8))})
			for _, t := range []int{1, 4, 8} {
				cfgs = append(cfgs, recCfg{"fp32-avx2", 1, "P物理" + strconv.Itoa(t), subInts(topo.PCoreMain, t)})
			}
			cfgs = append(cfgs, recCfg{"fp32-avx2", 1, "P超线程16", subInts(topo.PCoreSMT, 16)})
		}
		var perfRows []map[string]interface{}
		perfFilter := os.Getenv("SELF_BENCH_PERF_QM") // 非空时只跑指定 qm（"0" 或 "1"），"none" 跳过
		for _, c := range cfgs {
			if perfFilter == "none" {
				break
			}
			if perfFilter != "" && strconv.Itoa(c.qm) != perfFilter {
				continue
			}
			insts := *selfParallel
			if insts < 1 {
				insts = 1
			}
			var eng *selfinfer.Engine
			var pool *selfrec.Pool
			var err error
			if insts > 1 {
				// 多实例：单实例内部 runMu 串行，批级并行必须靠多实例，物理核按实例切分。
				pool, err = selfrec.NewPool(selfrec.Config{
					WBin: *wbin, WGraph: *wgraph, QuantMode: c.qm, OutputMode: 2, CPUIds: c.ids,
				}, insts)
				if err != nil {
					fmt.Fprintln(os.Stderr, "创建自研引擎池失败：", err)
					return 1
				}
			} else {
				eng, err = selfinfer.NewEngine(*wbin, *wgraph, len(c.ids), c.ids, c.qm, 2)
				if err != nil {
					fmt.Fprintln(os.Stderr, "创建自研引擎失败：", err)
					return 1
				}
			}
			ms, err := benchRecRun(func() error {
				if pool != nil {
					return runRecBatchesParallel(pool, batches)
				}
				for _, b := range batches {
					_, _, err := eng.RunCompact(b.Input, b.N, b.Width)
					if err != nil {
						return err
					}
				}
				return nil
			}, *recIters)
			if pool != nil {
				pool.Close()
			} else {
				eng.Close()
			}
			if err != nil {
				fmt.Fprintln(os.Stderr, "自研 rec 计时失败：", err)
				return 1
			}
			perfRows = append(perfRows, map[string]interface{}{
				"quant": c.quant, "group": c.group, "threads": len(c.ids),
				"msPerPass": round2(ms), "msPerLine": round3(ms / math.Max(1, float64(len(crops)))),
				"speedupVsOrtCPU4": round2(ortCPUMs / math.Max(0.01, ms)),
			})
			fmt.Fprintf(os.Stderr, "[self-bench] self rec %s %s threads=%d: %.2f ms/轮\n", c.quant, c.group, len(c.ids), ms)
		}
		result["selfRecPerf"] = perfRows
	}
	if werr := writeLine(os.Stdout, map[string]interface{}{"ok": true, "result": result}); werr != nil {
		fmt.Fprintln(os.Stderr, "writeLine 失败：", werr)
		return 1
	}
	return 0
}

// runRecBatchesParallel 用引擎池并行跑完整批序列（单实例内部串行，跨实例并行）。
func runRecBatchesParallel(pool *selfrec.Pool, batches []pipeline.RecBatchData) error {
	sem := make(chan struct{}, pool.Parallelism())
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	for i := range batches {
		wg.Add(1)
		sem <- struct{}{}
		go func(b pipeline.RecBatchData) {
			defer wg.Done()
			defer func() { <-sem }()
			if _, _, err := pool.RunCompact(b.Input, b.N, b.Width); err != nil {
				mu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				mu.Unlock()
			}
		}(batches[i])
	}
	wg.Wait()
	return firstErr
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }
func round3(v float64) float64 { return math.Round(v*1000) / 1000 }
func round4(v float64) float64 { return math.Round(v*10000) / 10000 }
