// Package typeset is the pure-Go (CGO_ENABLED=0) deterministic typesetting engine.
// It consumes only the structured OCR/native-text intermediate JSON produced by
// Stage A; it never loads PDFium, ONNX Runtime, or any model, and uses no LLM.
package typeset

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"regexp"
	"sort"
	"strings"
	"time"
	"unicode"

	"selfinfer-ocr/internal/common"
	"selfinfer-ocr/internal/epub"
	"selfinfer-ocr/internal/ocr/geom"
	"selfinfer-ocr/internal/ocr/layout"
)

// CharJSON is one character box in the intermediate OCR JSON.
type CharJSON struct {
	Char string     `json:"char"`
	BBox [4]float64 `json:"bbox"`
	Prob float64    `json:"prob"`
}

// LineJSON is one reading-ordered line with geometry and confidence.
type LineJSON struct {
	Text       string     `json:"text"`
	BBox       [4]float64 `json:"bbox"`
	Score      float64    `json:"score,omitempty"`
	Chars      []CharJSON `json:"chars,omitempty"`
	SourceType string     `json:"sourceType,omitempty"`
}

// PageJSON is the OCR/native extraction result for one page.
type PageJSON struct {
	Page          int        `json:"page"` // 1-based
	WidthPt       float64    `json:"widthPt"`
	HeightPt      float64    `json:"heightPt"`
	SourceType    string     `json:"sourceType"` // "ocr" | "native" | "mixed"
	RoutingReason string     `json:"routingReason,omitempty"`
	Lines         []LineJSON `json:"lines"`
}

// DocJSON is the Stage A -> Stage B contract (versioned).
type DocJSON struct {
	FormatVersion int        `json:"formatVersion"`
	Title         string     `json:"title"`
	Author        string     `json:"author,omitempty"`
	Language      string     `json:"language,omitempty"`
	Source        string     `json:"source,omitempty"`
	DPI           int        `json:"dpi,omitempty"`
	CreatedAt     string     `json:"createdAt,omitempty"`
	Pages         []PageJSON `json:"pages"`
}

const CurrentFormatVersion = 1

// Options controls deterministic typesetting and CSS preset.
type Options struct {
	Title  string
	Author string
	Style  string // "default" | "compact" | "large"
}

// Result reports the typesetting stage's own wall time and EPUB validation.
type Result struct {
	Title           string                 `json:"title"`
	Output          string                 `json:"output"`
	InputPages      int                    `json:"inputPages"`
	OCRPages        int                    `json:"ocrPages"`
	NativePages     int                    `json:"nativePages"`
	SkippedTOCPages []int                  `json:"skippedTocPages"`
	NoiseLines      int                    `json:"noiseLines"`
	RawLines        int                    `json:"rawLines"`
	Paragraphs      int                    `json:"paragraphs"`
	Headings        int                    `json:"headings"`
	NavItems        []string               `json:"navItems"`
	TypesetMs       float64                `json:"typesetMs"`
	Validation      *epub.ValidationResult `json:"validation"`
}

func LoadDocJSON(path string) (*DocJSON, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var d DocJSON
	if err := json.Unmarshal(b, &d); err != nil {
		return nil, fmt.Errorf("OCR 中间 JSON 解析失败：%w", err)
	}
	if d.FormatVersion != 0 && d.FormatVersion != CurrentFormatVersion {
		return nil, fmt.Errorf("不支持的 OCR 中间格式版本：%d", d.FormatVersion)
	}
	return &d, nil
}

func SaveDocJSON(path string, d *DocJSON) error {
	d.FormatVersion = CurrentFormatVersion
	if d.CreatedAt == "" {
		d.CreatedAt = common.NowISO()
	}
	b, err := json.Marshal(d)
	if err != nil {
		return err
	}
	return common.AtomicWrite(path, append(b, '\n'))
}

type exportLine struct {
	text     string
	bbox     [4]float64
	fontSize float64
	page     int
	kind     int // 0=body, 1=h1, 2=h2, 3=h3
	anchor   string
}

type pageDump struct {
	page   PageJSON
	index  int // 0-based
	width  float64
	height float64
	lines  []exportLine
}

var (
	rePageNumber  = regexp.MustCompile(`^[-—·–\s]*\d{1,4}[-—·–\s]*$`)
	rePageOf      = regexp.MustCompile(`第\s*\d{1,4}\s*页|共\s*\d{1,4}\s*页`)
	reH1Chinese   = regexp.MustCompile(`^第[一二三四五六七八九十百零〇0-9]+[章节篇部编]`)
	reH1English   = regexp.MustCompile(`^(?i)(chapter|part)\s+[ivxlcdm0-9]+\b`)
	reH2Chinese   = regexp.MustCompile(`^([一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|第[一二三四五六七八九十0-9]+节|附件[一二三四五六七八九十0-9]+|附录[A-Z一二三四五六七八九十0-9]*)`)
	reH3Chinese   = regexp.MustCompile(`^([（(]\d{1,2}[）)]|\d+\.\d+\.\d+)`)
	reCaption     = regexp.MustCompile(`^(图|表|附表|附图)\s*\d+[-—–.]?\d*`)
	reTOCDots     = regexp.MustCompile(`[.．·…]{3,}\s*\d{1,4}\s*$`)
	reTOCEntry    = regexp.MustCompile(`^(第[一二三四五六七八九十0-9]+[章节篇]|附件[一二三四五六七八九十0-9]+).{0,40}\d{1,4}\s*$`)
	reListStart   = regexp.MustCompile(`^([（(]\d{1,2}[）)]|\d+\.\d*|[一二三四五六七八九十]+、|【)`)
	reStandardNo  = regexp.MustCompile(`(YBB|GB/T|GB|ChP|USP|BP|ISO)\s*([A-Z0-9.\-]+?)\s*[-–—]{1,2}\s*(\d{4})`)
	reSentenceEnd = regexp.MustCompile(`[。；：！？）】》」』”"]$`)
	reFrontMatter = regexp.MustCompile(`主编|副主编|编委|出版社|出版发行|版权|ISBN|版次|印张|印次|定价|开本|字数|印刷|经销|购书热线|人民卫生`)
)

// BuildEPUB 从 OCR 中间 JSON 生成标准 EPUB3（纯 Go，零 cgo）。
func BuildEPUB(doc *DocJSON, opts Options, outputPath string) (*Result, error) {
	start := time.Now()
	if doc == nil || len(doc.Pages) == 0 {
		return nil, fmt.Errorf("OCR 中间 JSON 无页面数据")
	}
	title := strings.TrimSpace(opts.Title)
	if title == "" {
		title = strings.TrimSpace(doc.Title)
	}
	if title == "" {
		title = strings.TrimSuffix(strings.TrimSuffix(doc.Source, ".pdf"), ".pdf")
	}
	if title == "" {
		title = "未命名文档"
	}
	res := &Result{Title: title, Output: outputPath, InputPages: len(doc.Pages),
		SkippedTOCPages: []int{}, NavItems: []string{}}
	for _, p := range doc.Pages {
		switch strings.ToLower(p.SourceType) {
		case "native":
			res.NativePages++
		default:
			res.OCRPages++
		}
	}

	css := cssForStyle(opts.Style)
	// 阶段 1：按 reading-order 契约重建页内行（保险起见再跑一次切栏排序）。
	pages := make([]pageDump, 0, len(doc.Pages))
	for i, p := range doc.Pages {
		ll := make([]layout.Line, 0, len(p.Lines))
		for j, l := range p.Lines {
			ll = append(ll, layout.Line{
				ID: fmt.Sprintf("p%d_l%d", p.Page, j),
				Box: geom.Box{X0: l.BBox[0], Y0: l.BBox[1], X1: l.BBox[2], Y1: l.BBox[3]},
				Text: l.Text, FontSize: l.BBox[3] - l.BBox[1],
			})
		}
		ordered := layout.OrderReadingLines(ll, p.WidthPt)
		byID := map[string]layout.Line{}
		for _, l := range ll {
			byID[l.ID] = l
		}
		pd := pageDump{page: p, index: i, width: p.WidthPt, height: p.HeightPt}
		for _, l := range ordered {
			src := byID[l.ID]
			pd.lines = append(pd.lines, exportLine{
				text: normalizeText(l.Text),
				bbox: [4]float64{src.Box.X0, src.Box.Y0, src.Box.X1, src.Box.Y1},
				fontSize: src.FontSize, page: p.Page,
			})
		}
		res.RawLines += len(pd.lines)
		pages = append(pages, pd)
	}

	// 阶段 2：跨页重复行（页眉/页脚/水印/页码）剥离。
	allRep, globalRep := map[string]int{}, map[string]int{}
	for _, pd := range pages {
		seenBand, seenText := map[string]bool{}, map[string]bool{}
		for _, l := range pd.lines {
			key := normNoiseKey(l.text)
			if len(key) < 3 {
				continue
			}
			band := key + "@" + itoa(int(l.bbox[1]/maxFloat(pd.height, 1)*20))
			if !seenBand[band] {
				seenBand[band] = true
				allRep[band]++
			}
			if len(key) >= 8 && !seenText[key] {
				seenText[key] = true
				globalRep[key]++
			}
		}
	}
	repThreshold := maxInt(len(pages)/3, 3)
	globalThreshold := maxInt(len(pages)/2, 3)
	for i := range pages {
		pd := &pages[i]
		kept := make([]exportLine, 0, len(pd.lines))
		for _, l := range pd.lines {
			if isNoiseLine(l, pd.height, allRep, globalRep, repThreshold, globalThreshold) {
				res.NoiseLines++
				continue
			}
			kept = append(kept, l)
		}
		pd.lines = kept
	}

	// 阶段 3：跳过原书目录页，但记录页号便于核查是否误伤正文。
	filtered := pages[:0]
	for _, pd := range pages {
		if isOriginalTOC(pd.lines, pd.height) {
			res.SkippedTOCPages = append(res.SkippedTOCPages, pd.page.Page)
			continue
		}
		filtered = append(filtered, pd)
	}
	pages = filtered

	// 阶段 4：正文起点与字号基线；排除封面/版权/前置页的短行误入目录。
	bodyFont := estimateBodyFont(pages)
	bodyStart := findBodyStart(pages)
	headingSeq := 0
	for i := range pages {
		pd := &pages[i]
		front := pd.index < bodyStart
		for j := range pd.lines {
			l := &pd.lines[j]
			level := classifyHeading(*l, pd.width, pd.height, bodyFont, front, pd.index)
			if level > 0 {
				headingSeq++
				l.kind = level
				l.anchor = fmt.Sprintf("sec-%04d", headingSeq)
			}
		}
	}

	blocks := buildParagraphs(pages, bodyFont)
	res.Paragraphs = len(blocks)

	book := &epub.Book{
		Title: title, Author: opts.Author, Language: "zh-CN",
		Chapters: []epub.Chapter{}, Headings: []epub.Heading{},
	}
	cur := epub.Chapter{ID: "ch0001", Title: title}
	curChars, curBlocks := 0, 0
	curHasPara := false
	flushChapter := func() {
		if strings.TrimSpace(cur.Body) != "" {
			book.Chapters = append(book.Chapters, cur)
		}
		cur = epub.Chapter{ID: fmt.Sprintf("ch%04d", len(book.Chapters)+1), Title: title}
		curChars, curBlocks, curHasPara = 0, 0, false
	}
	for _, b := range blocks {
		if b.kind == 1 && curHasPara {
			flushChapter()
			cur.Title = b.text
		} else if (curChars > 6000 || curBlocks >= 45) && curHasPara {
			flushChapter()
		}
		if b.kind == 0 {
			curHasPara = true
		}
		var bld strings.Builder
		bld.WriteString("<")
		switch b.kind {
		case 1:
			bld.WriteString("h1 id=\"" + b.anchor + "\"")
		case 2:
			bld.WriteString("h2 id=\"" + b.anchor + "\"")
		case 3:
			bld.WriteString("h3 id=\"" + b.anchor + "\"")
		default:
			if reCaption.MatchString(b.text) && len([]rune(b.text)) <= 60 {
				bld.WriteString("p class=\"caption\"")
			} else {
				bld.WriteString("p")
			}
		}
		bld.WriteString(">")
		bld.WriteString(epub.EscXML(b.text))
		bld.WriteString("</")
		if b.kind > 0 {
			switch b.kind {
			case 1:
				bld.WriteString("h1>")
			case 2:
				bld.WriteString("h2>")
			case 3:
				bld.WriteString("h3>")
			}
			book.Headings = append(book.Headings, epub.Heading{
				Level: b.kind, Title: b.text, ChapterID: cur.ID, Anchor: b.anchor,
			})
		} else {
			bld.WriteString("p>")
		}
		cur.Body += bld.String() + "\n"
		curChars += len([]rune(b.text))
		curBlocks++
	}
	flushChapter()
	res.Headings = len(book.Headings)
	for _, h := range book.Headings {
		res.NavItems = append(res.NavItems, strings.Repeat("  ", h.Level-1)+h.Title)
	}

	override := epub.CSSOverride{StyleSheet: css}
	if _, err := epub.WriteWithStyle(book, outputPath, override); err != nil {
		return nil, err
	}
	val, err := epub.Validate(outputPath)
	if err != nil {
		return nil, err
	}
	res.Validation = val
	res.TypesetMs = float64(time.Since(start).Microseconds()) / 1000.0
	return res, nil
}

func cssForStyle(style string) string {
	switch strings.ToLower(strings.TrimSpace(style)) {
	case "compact":
		return "body { font-size: 0.94em; line-height: 1.55; }\np { margin-bottom: 0.2em; text-indent: 2em; }\n"
	case "large":
		return "body { font-size: 1.12em; line-height: 1.9; }\np { margin-bottom: 0.5em; text-indent: 2em; }\n"
	default:
		return ""
	}
}

// findBodyStart 找到第一个真正的编号章节（第X章/Chapter N）所在页序号；
// 之前全部视为封面/版权/前言/编委等前置页，禁止生成标题与目录项。
func findBodyStart(pages []pageDump) int {
	for i, pd := range pages {
		for _, l := range pd.lines {
			t := strings.TrimSpace(l.text)
			if reH1Chinese.MatchString(t) || reH1English.MatchString(t) {
				return i
			}
		}
	}
	return len(pages)
}

func normNoiseKey(s string) string {
	var b strings.Builder
	for _, r := range strings.TrimSpace(s) {
		if unicode.IsSpace(r) {
			continue
		}
		b.WriteRune(r)
	}
	return strings.ToLower(b.String())
}

func isNoiseLine(l exportLine, pageH float64, allRep, globalRep map[string]int, repThreshold, globalThreshold int) bool {
	txt := strings.TrimSpace(l.text)
	if txt == "" {
		return true
	}
	y0, y1 := l.bbox[1], l.bbox[3]
	inHeader := y0 < pageH*0.07
	inFooter := y1 > pageH*0.93
	if inHeader || inFooter {
		if rePageNumber.MatchString(txt) || rePageOf.MatchString(txt) {
			return true
		}
	}
	if (inHeader || inFooter) && len([]rune(txt)) <= 35 && (y0 < pageH*0.05 || y1 > pageH*0.95) {
		return true
	}
	if rePageNumber.MatchString(txt) && (y0 < pageH*0.12 || y0 > pageH*0.88) {
		return true
	}
	key := normNoiseKey(txt)
	if len(key) >= 3 {
		band := itoa(int(y0 / maxFloat(pageH, 1) * 20))
		if allRep[key+"@"+band] >= repThreshold && (inHeader || inFooter || y0 < pageH*0.15 || y0 > pageH*0.85) {
			return true
		}
	}
	if len(key) >= 8 && globalRep[key] >= globalThreshold {
		return true
	}
	return false
}

func isOriginalTOC(lines []exportLine, pageH float64) bool {
	if len(lines) < 8 {
		return false
	}
	dots, entries, pageNums, headings := 0, 0, 0, 0
	for _, l := range lines {
		t := strings.TrimSpace(l.text)
		if reTOCDots.MatchString(t) || strings.HasSuffix(t, "·") || strings.HasSuffix(t, "…") ||
			strings.Contains(t, "……") || strings.Contains(t, "...") {
			dots++
		}
		if reTOCEntry.MatchString(t) {
			entries++
		}
		if rePageNumber.MatchString(t) && len(t) <= 4 && l.bbox[1] < pageH*0.9 {
			pageNums++
		}
		if reH1Chinese.MatchString(t) || reH2Chinese.MatchString(t) || reH3Chinese.MatchString(t) {
			headings++
		}
	}
	if dots >= 5 && len(lines) >= 18 {
		return true
	}
	if entries >= 5 && len(lines) >= 18 {
		return true
	}
	return headings >= 10 && (dots >= 3 || pageNums >= 3) && len(lines) >= 20
}

func estimateBodyFont(pages []pageDump) float64 {
	var fs []float64
	for _, pd := range pages {
		for _, l := range pd.lines {
			if l.fontSize > 4 && l.fontSize < 40 {
				fs = append(fs, l.fontSize)
			}
		}
	}
	if len(fs) == 0 {
		return 11
	}
	sort.Float64s(fs)
	return fs[len(fs)/2]
}

func estimateLeftMargin(pages []pageDump) float64 {
	var xs []float64
	for _, pd := range pages {
		for _, l := range pd.lines {
			if l.bbox[0] > 0 && l.bbox[0] < pd.width*0.45 {
				xs = append(xs, l.bbox[0])
			}
		}
	}
	if len(xs) == 0 {
		return 0
	}
	sort.Float64s(xs)
	return xs[len(xs)/10]
}

func classifyHeading(l exportLine, pageW, pageH, bodyFont float64, frontMatter bool, pageIdx int) int {
	t := strings.TrimSpace(l.text)
	runes := []rune(t)
	if len(runes) == 0 || len(runes) > 45 || reSentenceEnd.MatchString(t) {
		return 0
	}
	// 前置页（封面/版权/编委/前言）与出版社/版次关键词行一律不进目录。
	if frontMatter || reFrontMatter.MatchString(t) {
		return 0
	}
	center := math.Abs((l.bbox[0]+l.bbox[2])/2-pageW/2) < pageW*0.12
	wide := l.bbox[2]-l.bbox[0] > pageW*0.45
	switch {
	case reH1Chinese.MatchString(t) || reH1English.MatchString(t):
		return 1
	case reH2Chinese.MatchString(t):
		return 2
	case reH3Chinese.MatchString(t):
		return 3
	}
	// 正文中的居中短行且字号明显更大，才允许作为非编号标题。
	if pageIdx > 0 && center && !wide && len(runes) <= 26 {
		if l.fontSize >= bodyFont*1.55 {
			return 1
		}
		if l.fontSize >= bodyFont*1.28 {
			return 2
		}
	}
	return 0
}

type block struct {
	kind   int
	text   string
	anchor string
}

func buildParagraphs(pages []pageDump, bodyFont float64) []block {
	var out []block
	var cur strings.Builder
	curKind := 0
	curAnchor := ""
	has := false
	var prev exportLine
	prevPage := -1
	flush := func() {
		if !has {
			return
		}
		t := cleanParagraph(cur.String())
		if t != "" {
			out = append(out, block{kind: curKind, text: t, anchor: curAnchor})
		}
		cur.Reset()
		has = false
		curKind, curAnchor = 0, ""
	}
	for _, pd := range pages {
		bodyLeft := estimateLeftMargin([]pageDump{pd})
		for _, l := range pd.lines {
			lineText := cleanLine(l.text)
			if lineText == "" {
				continue
			}
			if l.kind > 0 {
				flush()
				out = append(out, block{kind: l.kind, text: lineText, anchor: l.anchor})
				prev, prevPage = l, pd.index
				continue
			}
			if !has {
				cur.WriteString(lineText)
				has = true
				prev, prevPage = l, pd.index
				continue
			}
			lineH := maxFloat(l.bbox[3]-l.bbox[1], bodyFont)
			gap := l.bbox[1] - prev.bbox[3]
			indent := l.bbox[0] - bodyLeft
			columnChange := prevPage != pd.index || (math.Abs(l.bbox[0]-prev.bbox[0]) > pd.width*0.28 &&
				(prev.bbox[2] < pd.width*0.5) != (l.bbox[0] < pd.width*0.5))
			newPara := columnChange ||
				gap > 0.85*lineH ||
				indent > 1.25*bodyFont ||
				math.Abs(l.fontSize-prev.fontSize) > prev.fontSize*0.18 ||
				reSentenceEnd.MatchString(strings.TrimSpace(prev.text)) ||
				reListStart.MatchString(lineText)
			if newPara {
				flush()
				cur.WriteString(lineText)
				has = true
			} else {
				joinLine(&cur, lineText)
			}
			prev, prevPage = l, pd.index
		}
	}
	flush()
	return out
}

func cleanLine(s string) string {
	s = strings.TrimSpace(s)
	runes := []rune(s)
	var b strings.Builder
	prev := rune(0)
	for i, r := range runes {
		if r == ' ' || r == '\u3000' {
			if prev != 0 {
				next := rune(0)
				if i+1 < len(runes) {
					next = runes[i+1]
				}
				if isCJK(prev) || isCJK(next) {
					prev = r
					continue
				}
			}
			if prev == ' ' {
				continue
			}
		}
		b.WriteRune(r)
		prev = r
	}
	return strings.TrimSpace(b.String())
}

func cleanParagraph(s string) string {
	s = cleanLine(s)
	s = reStandardNo.ReplaceAllString(s, "$1$2—$3")
	s = strings.ReplaceAll(s, "--", "—")
	return strings.TrimSpace(s)
}

func joinLine(dst *strings.Builder, next string) {
	cur := dst.String()
	prevRunes := []rune(cur)
	nextRunes := []rune(next)
	if len(prevRunes) == 0 {
		dst.WriteString(next)
		return
	}
	last := prevRunes[len(prevRunes)-1]
	first := nextRunes[0]
	if last == '-' && ((first >= 'a' && first <= 'z') || (first >= 'A' && first <= 'Z')) {
		dst.Reset()
		dst.WriteString(strings.TrimRight(cur, "- \t"))
		dst.WriteString(next)
		return
	}
	isASCII := func(r rune) bool {
		return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
	}
	if isASCII(last) && isASCII(first) {
		dst.WriteByte(' ')
	}
	dst.WriteString(next)
}

func normalizeText(s string) string {
	runes := []rune(strings.TrimSpace(s))
	var b strings.Builder
	prev := rune(0)
	for i, r := range runes {
		if r == ' ' && prev != 0 {
			next := rune(0)
			if i+1 < len(runes) {
				next = runes[i+1]
			}
			if isCJK(prev) || isCJK(next) {
				prev = r
				continue
			}
		}
		b.WriteRune(r)
		prev = r
	}
	return b.String()
}

func isCJK(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) ||
		(r >= '\u3000' && r <= '\u303F') || (r >= '\uFF00' && r <= '\uFFEF')
}

func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [24]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}
