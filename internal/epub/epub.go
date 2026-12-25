// Package epub builds and validates standard EPUB3 archives with the Go standard
// library only (archive/zip + encoding/xml). No LLM, no external tooling.
package epub

import (
	"archive/zip"
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"selfinfer-ocr/internal/common"
)

// Heading is one entry in the EPUB3 navigation document and NCX fallback.
type Heading struct {
	Level     int    // 1..3
	Title     string
	ChapterID string
	Anchor    string // id attribute inside the chapter XHTML
}

// Chapter is one XHTML document in OEBPS/Text/.
type Chapter struct {
	ID       string
	Title    string
	Body     string // valid XHTML fragment (children of <body>)
	FileName string // e.g. chapter-0001.xhtml; filled by Write when empty
}

// Book holds the complete deterministic typeset result.
type Book struct {
	Title    string
	Author   string
	Language string
	ID       string
	Chapters []Chapter
	Headings []Heading
	Images   map[string][]byte // key = file name under OEBPS/Images/
}

// WriteResult is the verification summary returned after writing an EPUB3 file.
type WriteResult struct {
	Path          string   `json:"path"`
	Bytes         int64    `json:"bytes"`
	Entries       int      `json:"entries"`
	Chapters      int      `json:"chapters"`
	NavItems      int      `json:"navItems"`
	Images        int      `json:"images"`
	MimetypeFirst bool     `json:"mimetypeFirst"`
	MimetypeStore bool     `json:"mimetypeStore"`
	XMLValid      bool     `json:"xmlValid"`
	MissingRefs   []string `json:"missingRefs"`
	EntryNames    []string `json:"entryNames"`
}

const mainCSS = `@charset "UTF-8";
/* selfinfer-ocr 默认排版样式：衬线正文、2em 段首缩进、清晰标题层级、避免孤立标题 */
@page { margin: 6% 7% 7% 7%; }
body {
  font-family: "Noto Serif CJK SC", "Source Han Serif SC", "SimSun", "Songti SC", Georgia, serif;
  font-size: 1em;
  line-height: 1.75;
  color: #1f1f1f;
  margin: 0;
  padding: 0 0.2em;
  text-align: justify;
  hyphens: auto;
  widows: 2;
  orphans: 2;
}
h1, h2, h3 {
  font-family: "Noto Serif CJK SC", "Source Han Serif SC", "SimHei", "Songti SC", Georgia, serif;
  font-weight: 700;
  line-height: 1.4;
  text-align: left;
  break-after: avoid;
  page-break-after: avoid;
  -epub-break-after: avoid;
  adobe-hyphenate: none;
}
h1 { font-size: 1.65em; margin: 1.8em 0 1.2em; padding-bottom: 0.4em; border-bottom: 1px solid #d8d4cc; }
h2 { font-size: 1.3em; margin: 1.5em 0 0.8em; }
h3 { font-size: 1.12em; margin: 1.2em 0 0.6em; }
p {
  margin: 0 0 0.35em;
  text-indent: 2em;
  orphans: 2;
  widows: 2;
}
p.no-indent, h1 + p, h2 + p, h3 + p { text-indent: 0; }
p.caption { text-indent: 0; text-align: center; font-size: 0.9em; color: #444; margin: 0.6em 0 1.2em; }
figure { margin: 1.2em auto; text-align: center; break-inside: avoid; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; }
.cover {
  text-align: center;
  margin-top: 25%;
  break-after: page;
  page-break-after: always;
}
.cover h1 { border: none; font-size: 2em; margin: 0 0 0.8em; }
.cover .subtitle { font-size: 0.95em; color: #555; }
nav#toc ol { list-style-type: none; padding-left: 0; }
nav#toc li { margin: 0.35em 0; }
nav#toc li.l2 { padding-left: 1.2em; }
nav#toc li.l3 { padding-left: 2.4em; }
`

var xmlInvalidRunes = regexp.MustCompile(`[\x00-\x08\x0B\x0C\x0E-\x1F]`)

// EscXML escapes text and strips XML 1.0 illegal control characters.
func EscXML(s string) string {
	s = xmlInvalidRunes.ReplaceAllString(s, "")
	return common.EscapeHTML(s)
}

func escAttr(s string) string { return EscXML(s) }

// CSSOverride appends deterministic style overrides to the default stylesheet.
type CSSOverride struct {
	StyleSheet string
}

// Write 生成标准 EPUB3（mimetype STORE 首条目）并自校验。
func Write(book *Book, outPath string) (*WriteResult, error) {
	return WriteWithStyle(book, outPath, CSSOverride{})
}

// WriteWithStyle 支持排版引擎传入确定性 CSS 预设覆盖。
func WriteWithStyle(book *Book, outPath string, override CSSOverride) (*WriteResult, error) {
	if book == nil || strings.TrimSpace(book.Title) == "" {
		return nil, errors.New("EPUB 标题不能为空")
	}
	if err := common.GuardWritePath("", outPath); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return nil, err
	}
	title := strings.TrimSpace(book.Title)
	lang := book.Language
	if lang == "" {
		lang = "zh-CN"
	}
	ident := book.ID
	if ident == "" {
		ident = "urn:uuid:" + common.SHA256String(title + "|" + common.NowISO())[:32]
	}
	modified := time.Now().UTC().Format("2006-01-02T15:04:05Z")

	chapters := make([]Chapter, len(book.Chapters))
	for i, ch := range book.Chapters {
		chapters[i] = ch
		if chapters[i].ID == "" {
			chapters[i].ID = fmt.Sprintf("ch%04d", i+1)
		}
		if chapters[i].FileName == "" {
			chapters[i].FileName = fmt.Sprintf("chapter-%04d.xhtml", i+1)
		}
		if chapters[i].Title == "" {
			chapters[i].Title = title
		}
	}

	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	add := func(name, content string, method uint16) error {
		h := &zip.FileHeader{Name: name, Method: method}
		h.SetModTime(time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC))
		w, err := zw.CreateHeader(h)
		if err != nil {
			return err
		}
		_, err = io.WriteString(w, content)
		return err
	}
	addBytes := func(name string, data []byte) error {
		h := &zip.FileHeader{Name: name, Method: zip.Deflate}
		h.SetModTime(time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC))
		w, err := zw.CreateHeader(h)
		if err != nil {
			return err
		}
		_, err = w.Write(data)
		return err
	}

	// EPUB3 规范要求 mimetype 为第一个条目且不压缩、无额外字段。
	if err := add("mimetype", "application/epub+zip", zip.Store); err != nil {
		return nil, err
	}
	containerXML := `<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
`
	if err := add("META-INF/container.xml", containerXML, zip.Deflate); err != nil {
		return nil, err
	}
	if err := add("OEBPS/styles/main.css", mainCSS+"\n"+override.StyleSheet, zip.Deflate); err != nil {
		return nil, err
	}

	// 封面页（XHTML 标题页，零外部资源）
	coverXHTML := `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="` + escAttr(lang) + `" lang="` + escAttr(lang) + `">
<head><title>` + EscXML(title) + `</title><link rel="stylesheet" type="text/css" href="../styles/main.css"/></head>
<body><section class="cover" id="cover"><h1>` + EscXML(title) + `</h1>` +
		`<p class="subtitle">` + EscXML(book.Author) + `</p></section></body>
</html>
`
	if err := add("OEBPS/Text/cover.xhtml", coverXHTML, zip.Deflate); err != nil {
		return nil, err
	}

	manifest := []string{
		`<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>`,
		`<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>`,
		`<item id="css" href="styles/main.css" media-type="text/css"/>`,
		`<item id="cover" href="Text/cover.xhtml" media-type="application/xhtml+xml"/>`,
	}
	spine := []string{`<itemref idref="cover"/>`}
	for _, ch := range chapters {
		id := escAttr(ch.ID)
		manifest = append(manifest, `<item id="`+id+`" href="Text/`+escAttr(ch.FileName)+
			`" media-type="application/xhtml+xml"/>`)
		spine = append(spine, `<itemref idref="`+id+`"/>`)
	}
	imageNames := make([]string, 0, len(book.Images))
	for name := range book.Images {
		imageNames = append(imageNames, name)
	}
	sort.Strings(imageNames)
	for i, name := range imageNames {
		id := fmt.Sprintf("img%04d", i+1)
		media := "image/png"
		if strings.HasSuffix(strings.ToLower(name), ".jpg") || strings.HasSuffix(strings.ToLower(name), ".jpeg") {
			media = "image/jpeg"
		}
		manifest = append(manifest, `<item id="`+id+`" href="Images/`+escAttr(name)+`" media-type="`+media+`"/>`)
		if err := addBytes("OEBPS/Images/"+name, book.Images[name]); err != nil {
			return nil, err
		}
	}

	opf := `<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid" xml:lang="` + escAttr(lang) + `">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="bookid">` + EscXML(ident) + `</dc:identifier>
    <dc:title>` + EscXML(title) + `</dc:title>
    <dc:language>` + EscXML(lang) + `</dc:language>
    <dc:creator>` + EscXML(book.Author) + `</dc:creator>
    <meta property="dcterms:modified">` + modified + `</meta>
  </metadata>
  <manifest>
    ` + strings.Join(manifest, "\n    ") + `
  </manifest>
  <spine toc="ncx">
    ` + strings.Join(spine, "\n    ") + `
  </spine>
</package>
`
	if err := add("OEBPS/content.opf", opf, zip.Deflate); err != nil {
		return nil, err
	}

	headings := book.Headings
	if len(headings) == 0 {
		// 无真章节时，目录仅保留一条合理书名（指向封面），不堆砌封面/版权短行。
		headings = []Heading{{Level: 1, Title: title, ChapterID: "cover", Anchor: "cover"}}
	}
	navList, ncxPoints := renderTOC(headings, chapters)
	navXHTML := `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="` +
		escAttr(lang) + `" lang="` + escAttr(lang) + `">
<head><title>目录</title><link rel="stylesheet" type="text/css" href="styles/main.css"/></head>
<body><nav epub:type="toc" id="toc" aria-label="目录"><h1>目录</h1><ol>` + navList + `</ol></nav></body>
</html>
`
	if err := add("OEBPS/nav.xhtml", navXHTML, zip.Deflate); err != nil {
		return nil, err
	}
	ncx := `<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">
  <head><meta name="dtb:uid" content="` + escAttr(ident) + `"/><meta name="dtb:depth" content="3"/></head>
  <docTitle><text>` + EscXML(title) + `</text></docTitle>
  <navMap>` + ncxPoints + `</navMap>
</ncx>
`
	if err := add("OEBPS/toc.ncx", ncx, zip.Deflate); err != nil {
		return nil, err
	}

	chapterByID := map[string]Chapter{}
	for _, ch := range chapters {
		chapterByID[ch.ID] = ch
	}
	for _, ch := range chapters {
		doc := `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="` + escAttr(lang) + `" lang="` + escAttr(lang) + `">
<head><title>` + EscXML(ch.Title) + `</title><link rel="stylesheet" type="text/css" href="../styles/main.css"/></head>
<body>` + ch.Body + `</body>
</html>
`
		if err := add("OEBPS/Text/"+ch.FileName, doc, zip.Deflate); err != nil {
			return nil, err
		}
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	if err := common.AtomicWrite(outPath, buf.Bytes()); err != nil {
		return nil, err
	}
	val, err := Validate(outPath)
	if err != nil {
		return nil, fmt.Errorf("EPUB 自校验失败：%w（缺失引用：%v）", err, val.MissingRefs)
	}
	return &WriteResult{
		Path: outPath, Bytes: val.Bytes, Entries: val.Entries, Chapters: len(chapters),
		NavItems: len(headings), Images: len(imageNames),
		MimetypeFirst: val.MimetypeFirst, MimetypeStore: val.MimetypeStore,
		XMLValid: val.XMLValid, MissingRefs: val.MissingRefs, EntryNames: val.EntryNames,
	}, nil
}

func renderTOC(headings []Heading, chapters []Chapter) (string, string) {
	byID := map[string]Chapter{}
	for _, ch := range chapters {
		byID[ch.ID] = ch
	}
	var nav, ncx strings.Builder
	playOrder := 1
	for _, h := range headings {
		file := "cover.xhtml"
		if h.ChapterID != "cover" {
			file = byID[h.ChapterID].FileName
		}
		if file == "" {
			continue
		}
		href := "Text/" + file
		if h.Anchor != "" {
			href += "#" + h.Anchor
		}
		level := h.Level
		if level < 1 {
			level = 1
		}
		if level > 3 {
			level = 3
		}
		nav.WriteString(`<li class="l` + fmt.Sprint(level) + `"><a href="` + escAttr(href) + `">` +
			EscXML(h.Title) + `</a></li>`)
		ncx.WriteString(`<navPoint id="np` + fmt.Sprint(playOrder) + `" playOrder="` + fmt.Sprint(playOrder) + `">` +
			`<navLabel><text>` + EscXML(h.Title) + `</text></navLabel>` +
			`<content src="` + escAttr(href) + `"/></navPoint>`)
		playOrder++
	}
	return nav.String(), ncx.String()
}

// ValidationResult is the reproducible unpack/integrity check summary.
type ValidationResult struct {
	Path          string   `json:"path"`
	Bytes         int64    `json:"bytes"`
	Entries       int      `json:"entries"`
	XHTMLFiles    int      `json:"xhtmlFiles"`
	NavItems      int      `json:"navItems"`
	Images        int      `json:"images"`
	MimetypeFirst bool     `json:"mimetypeFirst"`
	MimetypeStore bool     `json:"mimetypeStore"`
	XMLValid      bool     `json:"xmlValid"`
	MissingRefs   []string `json:"missingRefs"`
	EntryNames    []string `json:"entryNames"`
}

var refAttrRe = regexp.MustCompile(`(?:href|src)="([^"]+)"`)

// Validate 解包校验 EPUB3 结构、mimetype、XML 可解析性和内部引用完整性。
func Validate(epubPath string) (*ValidationResult, error) {
	zr, err := zip.OpenReader(epubPath)
	if err != nil {
		return nil, err
	}
	defer zr.Close()
	res := &ValidationResult{Path: epubPath, MissingRefs: []string{}, XMLValid: true}
	names := map[string]bool{}
	for i, f := range zr.File {
		names[f.Name] = true
		res.EntryNames = append(res.EntryNames, f.Name)
		if i == 0 {
			res.MimetypeFirst = f.Name == "mimetype"
			res.MimetypeStore = f.Method == zip.Store
			if !res.MimetypeFirst || !res.MimetypeStore {
				return res, errors.New("mimetype 必须是首个 STORE 条目")
			}
			rc, err := f.Open()
			if err != nil {
				return res, err
			}
			b, err := io.ReadAll(rc)
			rc.Close()
			if err != nil || string(b) != "application/epub+zip" {
				return res, errors.New("mimetype 内容非法")
			}
		}
	}
	stat, err := os.Stat(epubPath)
	if err == nil {
		res.Bytes = stat.Size()
	}
	res.Entries = len(zr.File)
	for _, required := range []string{
		"mimetype", "META-INF/container.xml", "OEBPS/content.opf",
		"OEBPS/nav.xhtml", "OEBPS/styles/main.css",
	} {
		if !names[required] {
			return res, fmt.Errorf("缺少必需条目：%s", required)
		}
	}

	for _, f := range zr.File {
		lower := strings.ToLower(f.Name)
		if !(strings.HasSuffix(lower, ".xml") || strings.HasSuffix(lower, ".xhtml") || strings.HasSuffix(lower, ".opf") || strings.HasSuffix(lower, ".ncx")) {
			if strings.HasPrefix(f.Name, "OEBPS/Images/") {
				res.Images++
			}
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return res, err
		}
		b, err := io.ReadAll(rc)
		rc.Close()
		if err != nil {
			return res, err
		}
		d := xml.NewDecoder(bytes.NewReader(b))
		for {
			_, err := d.Token()
			if err == io.EOF {
				break
			}
			if err != nil {
				res.XMLValid = false
				return res, fmt.Errorf("%s XML 解析失败：%w", f.Name, err)
			}
		}
		if strings.HasSuffix(lower, ".xhtml") {
			res.XHTMLFiles++
		}
		for _, m := range refAttrRe.FindAllStringSubmatch(string(b), -1) {
			ref := m[1]
			if ref == "" || strings.HasPrefix(ref, "#") || strings.Contains(ref, ":") || strings.HasPrefix(ref, "data:") {
				continue
			}
			clean := strings.SplitN(ref, "#", 2)[0]
			resolved := path.Clean(path.Join(path.Dir(f.Name), clean))
			if !names[resolved] {
				res.MissingRefs = append(res.MissingRefs, f.Name+" -> "+ref)
			}
		}
		if f.Name == "OEBPS/nav.xhtml" {
			s := string(b)
			if !strings.Contains(s, `epub:type="toc"`) {
				return res, errors.New("nav.xhtml 缺少 epub:type=toc")
			}
			res.NavItems = strings.Count(s, "<li ")
		}
	}
	sort.Strings(res.MissingRefs)
	if len(res.MissingRefs) > 0 {
		return res, fmt.Errorf("存在 %d 处缺失资源引用", len(res.MissingRefs))
	}
	return res, nil
}
