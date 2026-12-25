//go:build ocr

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"strings"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/ocr/pipeline"
	"selfinfer-ocr/internal/pdfbridge"
	"selfinfer-ocr/internal/typeset"
)

// runOCRJSON 是 Stage A：只做逐页路由与 OCR/原生文字抽取，落结构化中间 JSON。
func runOCRJSON(args []string) int {
	fs := flag.NewFlagSet("ocr-json", flag.ContinueOnError)
	input := fs.String("input", "", "源 PDF 绝对路径（只读）")
	output := fs.String("output", "", "中间 JSON 输出路径")
	pages := fs.String("pages", "", "页码范围，如 1-20 或 11")
	dpi := fs.Int("dpi", 120, "扫描页渲染 DPI（实测甜点区默认 120）")
	title := fs.String("title", "", "书名")
	author := fs.String("author", "", "作者")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(os.Stderr, "参数解析失败：", err)
		return 2
	}
	if *input == "" || *output == "" {
		fmt.Fprintln(os.Stderr, "ocr-json 需要 --input 与 --output")
		return 2
	}
	start, end, err := parsePageRange(*pages)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if err := common.GuardWritePath("", *output); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 3
	}
	res, err := runStageA(*input, *output, pipeline.EPUBOptions{
		StartPage: start, EndPage: end, DPI: *dpi, Title: *title, Author: *author,
	})
	if err != nil {
		fmt.Fprintln(os.Stderr, "OCR 出字失败：", err)
		return 1
	}
	_ = writeLine(os.Stdout, map[string]interface{}{"ok": true, "result": res})
	return 0
}

type stageAResult struct {
	JSONPath  string          `json:"jsonPath"`
	Pages     int             `json:"pages"`
	OCRPages  int             `json:"ocrPages"`
	RawLines  int             `json:"rawLines"`
	OCRMs     float64         `json:"ocrMs"`
	CacheHit  bool            `json:"cacheHit"`
	Timing    pipeline.Timing `json:"timing"`
}

func runStageA(inputPath, jsonPath string, opts pipeline.EPUBOptions) (*stageAResult, error) {
	r, err := getRuntime(Request{})
	if err != nil {
		return nil, err
	}
	doc, err := pdfbridge.Load(inputPath)
	if err != nil {
		return nil, err
	}
	defer doc.Close()
	ocrDoc, timing, err := r.OCRDocument(doc, opts, inputPath)
	if err != nil {
		return nil, err
	}
	if err := typeset.SaveDocJSON(jsonPath, ocrDoc); err != nil {
		return nil, err
	}
	lines := 0
	ocrPages := 0
	for _, p := range ocrDoc.Pages {
		lines += len(p.Lines)
		if strings.HasPrefix(p.SourceType, "ocr") {
			ocrPages++
		}
	}
	return &stageAResult{
		JSONPath: jsonPath, Pages: len(ocrDoc.Pages), OCRPages: ocrPages,
		RawLines: lines, OCRMs: timing.WallMs, Timing: timing,
	}, nil
}

type epubPipelineResult struct {
	StageA *stageAResult  `json:"stageA"`
	StageB *typeset.Result `json:"stageB"`
	WallMs float64        `json:"wallMs"`
}

// runPDFToEPUB 是薄编排：有缓存直接排版；无缓存先跑 Stage A 落 JSON 再跑 Stage B。
func runPDFToEPUB(subcmd string, args []string) int {
	if subcmd == "ocr-json" {
		return runOCRJSON(args)
	}
	fs := flag.NewFlagSet("pdf-to-epub", flag.ContinueOnError)
	input := fs.String("input", "", "源 PDF 绝对路径（只读）")
	output := fs.String("output", "", "输出 EPUB 绝对路径")
	pages := fs.String("pages", "", "页码范围，如 1-20 或 11")
	dpi := fs.Int("dpi", 120, "扫描页渲染 DPI（实测甜点区默认 120）")
	title := fs.String("title", "", "书名")
	author := fs.String("author", "", "作者")
	style := fs.String("style", "default", "排版预设：default / compact / large")
	workDir := fs.String("work-dir", "", "OCR 中间 JSON 缓存目录")
	noCache := fs.Bool("no-cache", false, "跳过缓存强制重跑 OCR")
	if err := fs.Parse(args); err != nil {
		fmt.Fprintln(os.Stderr, "参数解析失败：", err)
		return 2
	}
	if *input == "" {
		fmt.Fprintln(os.Stderr, "缺少 --input")
		return 2
	}
	start, end, err := parsePageRange(*pages)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	bookTitle := strings.TrimSpace(*title)
	if bookTitle == "" {
		bookTitle = strings.TrimSuffix(filepath.Base(*input), filepath.Ext(*input))
	}
	outPath := *output
	if outPath == "" {
		outPath = filepath.Join(common.ExportDir(), safeFileName(bookTitle)+".epub")
	}
	res, err := runOrchestratedPDFToEPUB(*input, outPath, pipeline.EPUBOptions{
		StartPage: start, EndPage: end, DPI: *dpi, Title: bookTitle, Author: *author,
	}, *style, *workDir, *noCache)
	if err != nil {
		fmt.Fprintln(os.Stderr, "EPUB 导出失败：", err)
		return 1
	}
	_ = writeLine(os.Stdout, map[string]interface{}{"ok": true, "result": res})
	return 0
}

func runOrchestratedPDFToEPUB(inputPath, outPath string, opts pipeline.EPUBOptions,
	style, workDir string, noCache bool) (*epubPipelineResult, error) {
	if err := common.GuardWritePath("", outPath); err != nil {
		return nil, err
	}
	cacheDir := workDir
	if cacheDir == "" {
		cacheDir = common.CacheDir()
	}
	if err := common.GuardWritePath("", cacheDir); err != nil {
		return nil, err
	}
	key := common.SHA256String(fmt.Sprintf("%s|%d-%d|%d|%s",
		inputPath, opts.StartPage, opts.EndPage, opts.DPI, opts.Title))
	jsonPath := filepath.Join(cacheDir, "ocr-"+key[:24]+".json")
	if err := os.MkdirAll(cacheDir, 0o755); err != nil {
		return nil, err
	}

	var stageA *stageAResult
	if !noCache && common.Exists(jsonPath) {
		doc, err := typeset.LoadDocJSON(jsonPath)
		if err == nil && len(doc.Pages) > 0 {
			stageA = &stageAResult{JSONPath: jsonPath, Pages: len(doc.Pages), CacheHit: true}
			for _, p := range doc.Pages {
				stageA.RawLines += len(p.Lines)
				if strings.HasPrefix(p.SourceType, "ocr") {
					stageA.OCRPages++
				}
			}
		}
	}
	if stageA == nil {
		var err error
		stageA, err = runStageA(inputPath, jsonPath, opts)
		if err != nil {
			return nil, err
		}
	}
	doc, err := typeset.LoadDocJSON(jsonPath)
	if err != nil {
		return nil, err
	}
	stageB, err := typeset.BuildEPUB(doc, typeset.Options{
		Title: opts.Title, Author: opts.Author, Style: style,
	}, outPath)
	if err != nil {
		return nil, err
	}
	return &epubPipelineResult{
		StageA: stageA, StageB: stageB,
		WallMs: stageA.OCRMs + stageB.TypesetMs,
	}, nil
}

func parsePageRange(s string) (int, int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, 0, nil
	}
	parts := strings.SplitN(s, "-", 2)
	var start, end int
	if _, err := fmt.Sscanf(parts[0], "%d", &start); err != nil || start <= 0 {
		return 0, 0, fmt.Errorf("非法页码范围：%s", s)
	}
	if len(parts) == 1 {
		return start, start, nil
	}
	if _, err := fmt.Sscanf(parts[1], "%d", &end); err != nil || end < start {
		return 0, 0, fmt.Errorf("非法页码范围：%s", s)
	}
	return start, end, nil
}

func safeFileName(s string) string {
	var b strings.Builder
	for _, r := range s {
		if strings.ContainsRune(`\/:*?"<>|`, r) || r < 32 {
			b.WriteRune('_')
		} else {
			b.WriteRune(r)
		}
	}
	out := strings.TrimSpace(b.String())
	if out == "" {
		return "book"
	}
	return out
}
