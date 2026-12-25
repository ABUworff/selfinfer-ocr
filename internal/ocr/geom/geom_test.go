// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
package geom

import (
	"math"
	"testing"
)

func TestUnclipRectangleExactMiter(t *testing.T) {
	q := Quad{{0, 0}, {10, 0}, {10, 10}, {0, 10}}
	// area=100, perimeter=40, ratio=1.6 -> distance = 4
	out := Unclip(q, 1.6)
	want := Quad{{-4, -4}, {14, -4}, {14, 14}, {-4, 14}}
	for i := range want {
		if math.Hypot(out[i].X-want[i].X, out[i].Y-want[i].Y) > 1e-6 {
			t.Fatalf("corner %d = %+v, want %+v", i, out[i], want[i])
		}
	}
}

func TestBoxScoreHalfFilled(t *testing.T) {
	w, h := 10, 10
	prob := make([]float64, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < 5; x++ {
			prob[y*w+x] = 1
		}
	}
	score, err := BoxScore(prob, w, h, Quad{{0, 0}, {10, 0}, {10, 10}, {0, 10}})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(score-0.5) > 1e-9 {
		t.Fatalf("score = %v, want 0.5", score)
	}
}

func TestUnitQuadToHomographyCorners(t *testing.T) {
	q := Quad{{10, 20}, {110, 25}, {105, 45}, {5, 40}}
	h := UnitQuadTo(q)
	corners := []Point{{0, 0}, {1, 0}, {1, 1}, {0, 1}}
	for i, c := range corners {
		got := h.Apply(c)
		if math.Hypot(got.X-q[i].X, got.Y-q[i].Y) > 1e-6 {
			t.Fatalf("corner %d -> %+v, want %+v", i, got, q[i])
		}
	}
}
