// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
package ctc

import (
	"math"
	"testing"

	"selfinfer-ocr/internal/ocr/geom"
)

func TestGreedyDecodeCollapseAndBlank(t *testing.T) {
	classes := []string{"<blank>", "知", "识", "a"}
	rows := [][]float64{
		{0.05, 0.9, 0.05, 0},     // 知
		{0.05, 0.85, 0.05, 0},    // 知 (consecutive duplicate -> collapse)
		{0.95, 0.02, 0.02, 0.01}, // blank resets repeat state
		{0.05, 0.8, 0.1, 0.05},   // 知 again -> second character
		{0.05, 0.05, 0.88, 0.02}, // 识
	}
	got, err := GreedyDecode(rows, classes)
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != "知知识" {
		t.Fatalf("Text = %q, want %q", got.Text, "知知识")
	}
	if len(got.Columns) != 3 || got.Columns[0] != 0 || got.Columns[1] != 3 || got.Columns[2] != 4 {
		t.Fatalf("Columns = %v, want [0 3 4]", got.Columns)
	}
	if math.Abs(got.MinProb-0.8) > 1e-9 {
		t.Fatalf("MinProb = %v, want 0.8", got.MinProb)
	}
}

func TestSoftmaxStable(t *testing.T) {
	p := Softmax([]float64{1000, 1001})
	sum := p[0] + p[1]
	if math.Abs(sum-1) > 1e-9 || p[1] <= p[0] {
		t.Fatalf("unexpected softmax: %v", p)
	}
}

func TestCharBoxesOrderedNonOverlapping(t *testing.T) {
	res := Result{Chars: []string{"A", "B"}, Columns: []int{2, 6}}
	quad := geom.Quad{
		{X: 0, Y: 0}, {X: 100, Y: 0}, {X: 100, Y: 20}, {X: 0, Y: 20},
	}
	boxes := CharBoxes(res, 8, quad)
	if len(boxes) != 2 {
		t.Fatalf("boxes len = %d", len(boxes))
	}
	maxRight0 := boxes[0][1].X
	minLeft1 := boxes[1][0].X
	if maxRight0 > minLeft1+1e-6 {
		t.Fatalf("adjacent boxes overlap: right0=%v left1=%v", maxRight0, minLeft1)
	}
}
