// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
package layout

import (
	"testing"

	"selfinfer-ocr/internal/ocr/geom"
)

func TestOrderReadingLinesSeparatesColumns(t *testing.T) {
	lines := []Line{
		{ID: "R2", Box: geom.Box{X0: 115, Y0: 62, X1: 175, Y1: 74}},
		{ID: "L1", Box: geom.Box{X0: 20, Y0: 40, X1: 80, Y1: 52}},
		{ID: "H", Box: geom.Box{X0: 20, Y0: 10, X1: 175, Y1: 26}},
		{ID: "R1", Box: geom.Box{X0: 115, Y0: 40, X1: 175, Y1: 52}},
		{ID: "F", Box: geom.Box{X0: 30, Y0: 150, X1: 170, Y1: 164}},
		{ID: "L2", Box: geom.Box{X0: 20, Y0: 62, X1: 80, Y1: 74}},
	}
	got := OrderReadingLines(lines, 200)
	want := []string{"H", "L1", "L2", "R1", "R2", "F"}
	if len(got) != len(want) {
		t.Fatalf("len = %d", len(got))
	}
	for i := range want {
		if got[i].ID != want[i] {
			t.Fatalf("order[%d] = %s, want %s (full: %v)", i, got[i].ID, want[i], ids(got))
		}
	}
}

func TestRepetitiveHeaderFooterDetectsWatermarkLayer(t *testing.T) {
	// Simulates scanned page with a 27-char hidden text layer on many pages.
	pages := make([]LinePage, 10)
	for i := range pages {
		pages[i] = LinePage{
			PageHeight: 800,
			Lines: []Line{
				{ID: "wm", Box: geom.Box{X0: 50, Y0: 10, X1: 300, Y1: 24}, Text: "内部资料 注意保密 请勿外传"},
				{ID: "body", Box: geom.Box{X0: 40, Y0: 200 + float64(i)*2, X1: 400, Y1: 216}, Text: "body text unique"},
			},
		}
	}
	pages[0].Lines[1].Text = "body unique zero"
	pages[1].Lines[1].Text = "body unique one"
	pages[2].Lines[1].Text = "body unique two"
	pages[3].Lines[1].Text = "body unique three"
	pages[4].Lines[1].Text = "body unique four"
	pages[5].Lines[1].Text = "body unique five"
	pages[6].Lines[1].Text = "body unique six"
	pages[7].Lines[1].Text = "body unique seven"
	pages[8].Lines[1].Text = "body unique eight"
	pages[9].Lines[1].Text = "body unique nine"
	bad := RepetitiveHeaderFooter(pages, 0.4)
	if len(bad) == 0 {
		t.Fatal("expected repeated header/watermark to be detected")
	}
}

func ids(ls []Line) []string {
	out := make([]string, len(ls))
	for i, l := range ls {
		out[i] = l.ID
	}
	return out
}
