package epub

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestWriteAndValidateEPUB3(t *testing.T) {
	out := filepath.Join(t.TempDir(), "sample.epub")
	book := &Book{
		Title:  "测试书 & <标题>",
		Author: "自研 OCR",
		Chapters: []Chapter{
			{ID: "ch1", Title: "第一章", Body: `<h1 id="h1">第一章</h1><p>正文第一段，含 &amp; 与 &lt; 字符。</p><p>第二段。</p>`},
			{ID: "ch2", Title: "第二章", Body: `<h1 id="h2">第二章</h1><p>测试假空格清理。</p>`},
		},
		Headings: []Heading{
			{Level: 1, Title: "第一章", ChapterID: "ch1", Anchor: "h1"},
			{Level: 2, Title: "第一节", ChapterID: "ch1", Anchor: "h1"},
			{Level: 1, Title: "第二章", ChapterID: "ch2", Anchor: "h2"},
		},
		Images: map[string][]byte{"figure-0001.png": {0x89, 0x50, 0x4E, 0x47}},
	}
	res, err := Write(book, out)
	if err != nil {
		t.Fatalf("Write failed: %v", err)
	}

	if !res.MimetypeFirst || !res.MimetypeStore || !res.XMLValid || len(res.MissingRefs) != 0 {
		t.Fatalf("invalid result: %+v", res)
	}
	if res.NavItems != 3 || res.Images != 1 || res.Chapters != 2 {
		t.Fatalf("unexpected counts: %+v", res)
	}
	if res.EntryNames[0] != "mimetype" {
		t.Fatalf("first entry = %s", res.EntryNames[0])
	}
	val, err := Validate(out)
	if err != nil {
		t.Fatalf("Validate failed: %v", err)
	}
	if strings.Join(val.MissingRefs, ",") != "" {
		t.Fatalf("missing refs: %v", val.MissingRefs)
	}
}
