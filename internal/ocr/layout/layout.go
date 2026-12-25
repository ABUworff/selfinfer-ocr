// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
// Package layout builds deterministic reading order and page-region separation
// from text/figure geometry, so sentence splitting never interleaves columns.
package layout

import (
	"sort"

	"selfinfer-ocr/internal/ocr/geom"
)

// Line is one spatial text line on a page (coordinates in page space).
type Line struct {
	ID       string
	Box      geom.Box
	Text     string
	FontSize float64
}

// Kind classifies page-level blocks before Markdown serialization.
type BlockKind string

const (
	KindParagraph BlockKind = "paragraph"
	KindHeading   BlockKind = "heading"
	KindFigure    BlockKind = "figure"
	KindTable     BlockKind = "table"
	KindCaption   BlockKind = "caption"
	KindNoise     BlockKind = "noise"
)

// OrderReadingLines orders text lines without mixing separate columns.
// Wide full-width elements (page headers, titles, wide banners, footers) act as
// horizontal section anchors. Between two anchors, if a clean vertical gutter
// separates all lines into left and right groups, the left group is emitted
// completely before the right group (column-major order, not naive y-sorted
// interleaving).
func OrderReadingLines(lines []Line, pageWidth float64) []Line {
	if len(lines) <= 1 {
		return append([]Line(nil), lines...)
	}
	minX, maxX := lines[0].Box.X0, lines[0].Box.X1
	for _, l := range lines[1:] {
		minX = min(minX, l.Box.X0)
		maxX = max(maxX, l.Box.X1)
	}
	span := max(maxX-minX, pageWidth*0.25)
	wideThreshold := span * 0.58

	var anchors, body []Line
	for _, l := range lines {
		if l.Box.Width() >= wideThreshold {
			anchors = append(anchors, l)
		} else {
			body = append(body, l)
		}
	}
	sort.SliceStable(anchors, func(i, j int) bool {
		if abs(anchors[i].Box.CenterY()-anchors[j].Box.CenterY()) > 1.0 {
			return anchors[i].Box.CenterY() < anchors[j].Box.CenterY()
		}
		return anchors[i].Box.X0 < anchors[j].Box.X0
	})

	bands := make([][]Line, len(anchors)+1)
	for _, l := range body {
		band := 0
		cy := l.Box.CenterY()
		for k, a := range anchors {
			if a.Box.CenterY() < cy {
				band = k + 1
			}
		}
		bands[band] = append(bands[band], l)
	}

	out := make([]Line, 0, len(lines))
	for b := 0; b <= len(anchors); b++ {
		out = append(out, orderWithinBand(bands[b], pageWidth)...)
		if b < len(anchors) {
			out = append(out, anchors[b])
		}
	}
	return out
}

// orderWithinBand finds the widest clean interior vertical gutter and splits
// left column before right column if every line lies strictly on one side.
func orderWithinBand(lines []Line, pageWidth float64) []Line {
	if len(lines) <= 1 {
		return append([]Line(nil), lines...)
	}
	// Candidate cut intervals: (mid-gap between right edge of one group and left
	// edge of another). Test cuts at midpoints between sorted unique X edges.
	xs := make([]float64, 0, len(lines)*2)
	for _, l := range lines {
		xs = append(xs, l.Box.X0, l.Box.X1)
	}
	sort.Float64s(xs)

	minGutter := max(pageWidth*0.02, 8.0)
	bestL, bestR := 0.0, 0.0
	bestW := 0.0
	// Sweep candidate split positions between sorted X edges.
	for i := 0; i+1 < len(xs); i++ {
		if xs[i+1]-xs[i] < minGutter {
			continue
		}
		cutL, cutR := xs[i], xs[i+1]
		w := cutR - cutL
		if w < minGutter || w <= bestW {
			continue
		}
		leftN, rightN, crossN := 0, 0, 0
		for _, l := range lines {
			switch {
			case l.Box.X1 <= cutL+1e-6:
				leftN++
			case l.Box.X0 >= cutR-1e-6:
				rightN++
			default:
				crossN++
			}
		}
		if crossN == 0 && leftN > 0 && rightN > 0 {
			bestL, bestR, bestW = cutL, cutR, w
		}
	}
	if bestW == 0 {
		out := append([]Line(nil), lines...)
		sort.SliceStable(out, func(i, j int) bool { return lessYThenX(out[i].Box, out[j].Box) })
		return out
	}
	left := make([]Line, 0)
	right := make([]Line, 0)
	for _, l := range lines {
		if l.Box.X1 <= bestL+1e-6 {
			left = append(left, l)
		} else if l.Box.X0 >= bestR-1e-6 {
			right = append(right, l)
		}
	}
	sort.SliceStable(left, func(i, j int) bool { return lessYThenX(left[i].Box, left[j].Box) })
	sort.SliceStable(right, func(i, j int) bool { return lessYThenX(right[i].Box, right[j].Box) })
	return append(left, right...)
}

// RepetitiveHeaderFooter finds normalized strings occurring at similar vertical
// bands across many pages (running headers, footers and watermark text layers).
// minPageRatio defaults to 0.4 when passed <= 0. Returns a set keyed by normalized text.
func RepetitiveHeaderFooter(perPage []LinePage, minPageRatio float64) map[string]bool {
	if minPageRatio <= 0 {
		minPageRatio = 0.4
	}
	type posCount struct{ pages map[int]bool }
	counts := make(map[string]*posCount)
	for p, page := range perPage {
		seen := make(map[string]bool)
		for _, l := range page.Lines {
			key := normalizeSpace(l.Text)
			if len(key) < 3 || key == "" {
				continue
			}
			// Position bucket (5% of page height) so shifted scans still match.
			bucket := int(l.Box.Y0 / max(page.PageHeight, 1) * 20)
			k := key + "@" + itoa(bucket)
			if seen[k] {
				continue
			}
			seen[k] = true
			pc := counts[k]
			if pc == nil {
				pc = &posCount{pages: make(map[int]bool)}
				counts[k] = pc
			}
			pc.pages[p] = true
		}
	}
	need := float64(len(perPage)) * minPageRatio
	bad := make(map[string]bool)
	for k, pc := range counts {
		if float64(len(pc.pages)) >= need && len(perPage) >= 5 {
			bad[k] = true
		}
	}
	return bad
}

// LinePage is a page's line list for cross-page repetition analysis.
type LinePage struct {
	PageHeight float64
	Lines      []Line
}

func normalizeSpace(s string) string {
	out := make([]rune, 0, len(s))
	inSpace := false
	for _, r := range s {
		if r == ' ' || r == '\t' || r == '\u3000' || r == '\n' || r == '\r' {
			if !inSpace {
				out = append(out, ' ')
				inSpace = true
			}
			continue
		}
		out = append(out, r)
		inSpace = false
	}
	for len(out) > 0 && out[0] == ' ' {
		out = out[1:]
	}
	for len(out) > 0 && out[len(out)-1] == ' ' {
		out = out[:len(out)-1]
	}
	return string(out)
}

func lessYThenX(a, b geom.Box) bool {
	tol := min(a.Height(), b.Height()) * 0.5
	if tol < 3 {
		tol = 3
	}
	if abs(a.Y0-b.Y0) > tol {
		return a.Y0 < b.Y0
	}
	return a.X0 < b.X0
}

func min(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}

func max(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [24]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}
