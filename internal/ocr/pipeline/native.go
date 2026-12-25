//go:build ocr

package pipeline

import (
	"math"
	"sort"
	"strings"

	"selfinfer-ocr/internal/ocr/geom"
	"selfinfer-ocr/internal/ocr/layout"
	"selfinfer-ocr/internal/pdfbridge"
)

func geomBox(x0, y0, x1, y1 float64) geom.Box {
	return geom.Box{X0: x0, Y0: y0, X1: x1, Y1: y1}
}

type TextResult struct {
	Page      int       `json:"page"`
	WidthPt   float64   `json:"widthPt"`
	HeightPt  float64   `json:"heightPt"`
	Lines     []OCRLine `json:"lines"`
	CharCount int       `json:"charCount"`
}

// ExtractText 用 PDFium 抽取原生文字层字符与 bbox（左上原点 PDF point），
// 按字距几何间距 + CJK/Latin 规则重组行，避免 kerning 假空格。
func (r *Runtime) ExtractText(doc *pdfbridge.Document, pageIndex int) (*TextResult, error) {
	page, err := doc.Page(pageIndex)
	if err != nil {
		return nil, err
	}
	defer page.Close()
	chars, err := page.Chars()
	if err != nil {
		return nil, err
	}
	if len(chars) == 0 {
		return &TextResult{Page: pageIndex + 1, WidthPt: page.Width, HeightPt: page.Height, Lines: []OCRLine{}}, nil
	}
	sort.SliceStable(chars, func(i, j int) bool {
		tol := math.Max(2.0, math.Min(chars[i].FontSize, chars[j].FontSize)*0.45)
		if math.Abs(chars[i].Y0-chars[j].Y0) > tol {
			return chars[i].Y0 < chars[j].Y0
		}
		return chars[i].X0 < chars[j].X0
	})
	type group struct {
		chars []pdfbridge.Char
		y0, y1 float64
	}
	var groups []*group
	for _, c := range chars {
		if c.Unicode == 0 {
			continue
		}
		tol := math.Max(2.0, c.FontSize*0.55)
		var target *group
		for _, g := range groups {
			if math.Abs(c.Y0-g.y0) <= tol {
				target = g
				break
			}
		}
		if target == nil {
			target = &group{y0: c.Y0, y1: c.Y1}
			groups = append(groups, target)
		}
		target.chars = append(target.chars, c)
		if c.Y1 > target.y1 {
			target.y1 = c.Y1
		}
	}
	sort.SliceStable(groups, func(i, j int) bool { return groups[i].y0 < groups[j].y0 })

	lines := make([]layout.Line, 0, len(groups))
	decByID := map[string]OCRLine{}
	for gi, g := range groups {
		var sb strings.Builder
		var charBoxes []CharBox
		x0, y0, x1, y1 := g.chars[0].X0, g.chars[0].Y0, g.chars[0].X1, g.chars[0].Y1
		prev := pdfbridge.Char{}
		for ci, c := range g.chars {
			if ci > 0 {
				gap := c.X0 - prev.X1
				threshold := math.Max(0.8, prev.FontSize*0.24)
				if gap > threshold && !isCJK(prev.Unicode) && !isCJK(c.Unicode) {
					sb.WriteByte(' ')
				}
			}
			sb.WriteRune(c.Unicode)
			charBoxes = append(charBoxes, CharBox{
				Char: string(c.Unicode), BBox: [4]float64{c.X0, c.Y0, c.X1, c.Y1}, Prob: 1.0,
			})
			if c.X0 < x0 { x0 = c.X0 }
			if c.Y0 < y0 { y0 = c.Y0 }
			if c.X1 > x1 { x1 = c.X1 }
			if c.Y1 > y1 { y1 = c.Y1 }
			prev = c
		}
		id := "native_p" + itoa(pageIndex+1) + "_" + itoa(gi)
		text := strings.TrimSpace(sb.String())
		if text == "" {
			continue
		}
		ol := OCRLine{
			Text: text, BBox: [4]float64{x0, y0, x1, y1}, Score: 1.0,
			Chars: charBoxes, SourceType: "native",
		}
		lines = append(lines, layout.Line{
			ID: id, Text: text,
			Box: geomBox(x0, y0, x1, y1),
			FontSize: g.chars[0].FontSize,
		})
		decByID[id] = ol
	}
	ordered := layout.OrderReadingLines(lines, page.Width)
	out := make([]OCRLine, 0, len(ordered))
	for _, l := range ordered {
		out = append(out, decByID[l.ID])
	}
	return &TextResult{
		Page: pageIndex + 1, WidthPt: page.Width, HeightPt: page.Height,
		Lines: out, CharCount: len(chars),
	}, nil
}

// ProbeResult 供上层调度器做跨页重复水印/页眉页脚检测与扫描页路由。
type ProbePage struct {
	Page      int      `json:"page"`
	Chars     int      `json:"chars"`
	WidthPt   float64  `json:"widthPt"`
	HeightPt  float64  `json:"heightPt"`
	Texts     []string `json:"texts"`
	Y0s       []float64 `json:"y0s"`
}

type ProbeResult struct {
	PageCount int         `json:"pageCount"`
	Pages     []ProbePage `json:"pages"`
}

func (r *Runtime) ProbePDF(doc *pdfbridge.Document, maxSample int) (*ProbeResult, error) {
	count := doc.PageCount()
	if maxSample <= 0 || maxSample > 12 {
		maxSample = 8
	}
	idxSet := map[int]bool{}
	for i := 0; i < count && i < 4 && len(idxSet) < maxSample; i++ {
		idxSet[i] = true
	}
	for k := 1; k <= maxSample && count > 0; k++ {
		idx := (k * count) / (maxSample + 1)
		if idx >= 0 && idx < count {
			idxSet[idx] = true
		}
	}
	if count > 0 {
		idxSet[count-1] = true
	}
	var indices []int
	for i := range idxSet {
		indices = append(indices, i)
	}
	sort.Ints(indices)
	res := &ProbeResult{PageCount: count, Pages: []ProbePage{}}
	for _, idx := range indices {
		page, err := doc.Page(idx)
		if err != nil {
			continue
		}
		chars, err := page.Chars()
		tr := TextResult{}
		if err == nil && len(chars) > 0 {
			// 复用 ExtractText 的行分组逻辑（这里读取已加载 page 的 chars）
			tr = textFromChars(chars, page.Width, page.Height, idx)
		}
		pp := ProbePage{Page: idx + 1, Chars: len(chars), WidthPt: page.Width, HeightPt: page.Height}
		for _, l := range tr.Lines {
			pp.Texts = append(pp.Texts, l.Text)
			pp.Y0s = append(pp.Y0s, l.BBox[1])
		}
		res.Pages = append(res.Pages, pp)
		page.Close()
	}
	return res, nil
}

func textFromChars(chars []pdfbridge.Char, pageW, pageH float64, pageIndex int) TextResult {
	// 与 ExtractText 相同分组规则的轻量入口（供 ProbePDF 复用）
	sort.SliceStable(chars, func(i, j int) bool {
		tol := math.Max(2.0, math.Min(chars[i].FontSize, chars[j].FontSize)*0.45)
		if math.Abs(chars[i].Y0-chars[j].Y0) > tol {
			return chars[i].Y0 < chars[j].Y0
		}
		return chars[i].X0 < chars[j].X0
	})
	type row struct {
		chars []pdfbridge.Char
		y0 float64
	}
	var rows []*row
	for _, c := range chars {
		if c.Unicode == 0 {
			continue
		}
		tol := math.Max(2.0, c.FontSize*0.55)
		var target *row
		for _, g := range rows {
			if math.Abs(c.Y0-g.y0) <= tol {
				target = g
				break
			}
		}
		if target == nil {
			target = &row{y0: c.Y0}
			rows = append(rows, target)
		}
		target.chars = append(target.chars, c)
	}
	sort.SliceStable(rows, func(i, j int) bool { return rows[i].y0 < rows[j].y0 })
	lines := make([]OCRLine, 0, len(rows))
	for gi, g := range rows {
		var sb strings.Builder
		bx0, by0, bx1, by1 := g.chars[0].X0, g.chars[0].Y0, g.chars[0].X1, g.chars[0].Y1
		prev := pdfbridge.Char{}
		for ci, c := range g.chars {
			if ci > 0 && c.X0-prev.X1 > math.Max(0.8, prev.FontSize*0.24) &&
				!isCJK(prev.Unicode) && !isCJK(c.Unicode) {
				sb.WriteByte(' ')
			}
			sb.WriteRune(c.Unicode)
			if c.X0 < bx0 { bx0 = c.X0 }
			if c.Y0 < by0 { by0 = c.Y0 }
			if c.X1 > bx1 { bx1 = c.X1 }
			if c.Y1 > by1 { by1 = c.Y1 }
			prev = c
		}
		t := strings.TrimSpace(sb.String())
		if t != "" {
			lines = append(lines, OCRLine{Text: t, BBox: [4]float64{bx0, by0, bx1, by1}, SourceType: "native"})
		}
		_ = gi
	}
	return TextResult{Page: pageIndex + 1, WidthPt: pageW, HeightPt: pageH, Lines: lines, CharCount: len(chars)}
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}
