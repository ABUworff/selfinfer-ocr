//go:build ocr

package pipeline

import (
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"selfinfer-ocr/internal/ocr/geom"
	"selfinfer-ocr/internal/ocr/layout"
	"selfinfer-ocr/internal/pdfbridge"
	"selfinfer-ocr/internal/typeset"
)

// EPUBOptions 是 Stage A（OCR 出字）参数；排版选项交给 typeset 包。
type EPUBOptions struct {
	StartPage int
	EndPage   int
	DPI       int
	Title     string
	Author    string
}

// OCRDocument 仅执行「逐页路由 + 文字抽取/OCR」，输出结构化中间 JSON，不做任何排版。
// 路由依据原生文字层的版面墨迹覆盖率、正文行位置与跨页重复水印，
// 绝不按字符数阈值一刀切（防止 27 字水印文字层扫描页被跳过 OCR）。
func (r *Runtime) OCRDocument(doc *pdfbridge.Document, opts EPUBOptions, inputPath string) (*typeset.DocJSON, Timing, error) {
	if doc == nil || r.Det == nil || r.Cls == nil || r.Rec == nil {
		return nil, Timing{}, fmt.Errorf("OCR 运行时未就绪")
	}
	count := doc.PageCount()
	if count <= 0 {
		return nil, Timing{}, fmt.Errorf("PDF 页数为 0")
	}
	start, end := opts.StartPage, opts.EndPage
	if start <= 0 {
		start = 1
	}
	if end <= 0 || end > count {
		end = count
	}
	if start > end {
		return nil, Timing{}, fmt.Errorf("页范围非法：%d-%d（总页数 %d）", start, end, count)
	}
	dpi := opts.DPI
	if dpi <= 0 {
		dpi = 200
	}
	title := strings.TrimSpace(opts.Title)
	if title == "" {
		title = strings.TrimSuffix(filepath.Base(inputPath), filepath.Ext(inputPath))
	}
	if title == "" {
		title = "未命名文档"
	}

	type nativeProbe struct {
		text   *TextResult
		chars  int
		bodyInk float64
		bodyLines int
	}
	probes := make([]nativeProbe, 0, end-start+1)
	nativeRep := map[string]int{}
	for p := start; p <= end; p++ {
		idx := p - 1
		page, err := doc.Page(idx)
		if err != nil {
			return nil, Timing{}, err
		}
		chars, err := page.Chars()
		tr := TextResult{Page: p, WidthPt: page.Width, HeightPt: page.Height}
		if err == nil && len(chars) > 0 {
			tr = textFromChars(chars, page.Width, page.Height, idx)
		}
		var bodyInk float64
		bodyLines := 0
		if page.Width > 0 && page.Height > 0 {
			area := page.Width * page.Height
			for _, c := range chars {
				if c.Y0 >= page.Height*0.07 && c.Y1 <= page.Height*0.93 {
					bodyInk += math.Max(0, c.X1-c.X0) * math.Max(0, c.Y1-c.Y0) / area
				}
			}
		}
		for _, l := range tr.Lines {
			if l.BBox[1] >= page.Height*0.07 && l.BBox[3] <= page.Height*0.93 {
				bodyLines++
			}
			key := normRouteKey(l.Text) + "@" + itoa(int(l.BBox[1]/maxFloat(page.Height, 1)*20))
			nativeRep[key]++
		}
		probes = append(probes, nativeProbe{text: &tr, chars: len(chars), bodyInk: bodyInk, bodyLines: bodyLines})
		page.Close()
	}

	out := &typeset.DocJSON{
		FormatVersion: typeset.CurrentFormatVersion,
		Title: title, Author: opts.Author, Language: "zh-CN",
		Source: inputPath, DPI: dpi,
		Pages: make([]typeset.PageJSON, 0, len(probes)),
	}
	type routeInfo struct {
		needOCR bool
		reason  string
	}
	routes := make([]routeInfo, len(probes))
	var ocrIndices []int
	for i, pr := range probes {
		p := start + i
		tr := pr.text
		needOCR := pr.chars == 0 || (pr.bodyInk < 0.012 && pr.bodyLines <= 1)
		reason := "native-text-layer"
		if !needOCR {
			bodyNonRep := 0
			for _, l := range tr.Lines {
				key := normRouteKey(l.Text) + "@" + itoa(int(l.BBox[1]/maxFloat(tr.HeightPt, 1)*20))
				if nativeRep[key] >= 3 && nativeRep[key] >= len(probes)/3 {
					continue
				}
				if l.BBox[1] >= tr.HeightPt*0.07 && l.BBox[3] <= tr.HeightPt*0.93 {
					bodyNonRep++
				}
			}
			if bodyNonRep < 2 {
				needOCR = true
				reason = "repeated-watermark-or-margin-layer"
			}
		} else if pr.chars == 0 {
			reason = "no-text-layer"
		} else {
			reason = "watermark-only-text-layer"
		}
		routes[i] = routeInfo{needOCR: needOCR, reason: reason}
		if needOCR {
			ocrIndices = append(ocrIndices, p-1)
		}
	}
	ocrResults, err := r.BatchOCRPages(doc, ocrIndices, OCRPageOptions{DPI: dpi})
	if err != nil {
		return nil, Timing{}, err
	}
	ocrByPage := map[int]*PageResult{}
	var total Timing
	for _, pr := range ocrResults {
		ocrByPage[pr.Page-1] = pr
		total = addTiming(total, pr.Timing)
	}
	for i, pr := range probes {
		p := start + i
		tr := pr.text
		route := routes[i]
		pj := typeset.PageJSON{
			Page: p, WidthPt: tr.WidthPt, HeightPt: tr.HeightPt,
			RoutingReason: route.reason,
		}
		var lines []OCRLine
		if route.needOCR {
			pageRes := ocrByPage[p-1]
			pj.SourceType = "ocr"
			pj.RoutingReason = route.reason + "->ocr"
			lines = pageRes.Lines
		} else {
			pj.SourceType = "native"
			lines = tr.Lines
		}
		for _, l := range lines {
			chars := make([]typeset.CharJSON, 0, len(l.Chars))
			for _, c := range l.Chars {
				chars = append(chars, typeset.CharJSON{Char: c.Char, BBox: c.BBox, Prob: c.Prob})
			}
			pj.Lines = append(pj.Lines, typeset.LineJSON{
				Text: normalizeText(l.Text), BBox: l.BBox, Score: l.Score,
				Chars: chars, SourceType: l.SourceType,
			})
		}
		// 保险：按切栏阅读顺序契约输出中间 JSON，供 Stage B 直接使用。
		ll := make([]layout.Line, 0, len(pj.Lines))
		for j, l := range pj.Lines {
			ll = append(ll, layout.Line{
				ID: fmt.Sprintf("q%d", j),
				Box: geom.Box{X0: l.BBox[0], Y0: l.BBox[1], X1: l.BBox[2], Y1: l.BBox[3]},
				Text: l.Text, FontSize: l.BBox[3] - l.BBox[1],
			})
		}
		ordered := layout.OrderReadingLines(ll, pj.WidthPt)
		byID := map[string]layout.Line{}
		for _, l := range ll {
			byID[l.ID] = l
		}
		finalLines := make([]typeset.LineJSON, 0, len(ordered))
		for _, l := range ordered {
			finalLines = append(finalLines, pj.Lines[atoiID(byID[l.ID].ID)])
		}
		pj.Lines = finalLines
		out.Pages = append(out.Pages, pj)
	}
	return out, total, nil
}

func normRouteKey(s string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(s) {
		if !isSpaceRune(r) {
			b.WriteRune(r)
		}
	}
	return strings.ToLower(b.String())
}

func isSpaceRune(r rune) bool {
	return r == ' ' || r == '\t' || r == '\u3000' || r == '\n' || r == '\r'
}

func atoiID(s string) int {
	n := 0
	for _, r := range s[1:] {
		n = n*10 + int(r-'0')
	}
	return n
}

func addTiming(a, b Timing) Timing {
	return Timing{
		RenderMs: a.RenderMs + b.RenderMs,
		DetMs:    a.DetMs + b.DetMs,
		ClsMs:    a.ClsMs + b.ClsMs,
		RecMs:    a.RecMs + b.RecMs,
		WallMs:   a.WallMs + b.WallMs,
	}
}
