package imgproc

import (
	"math"
	"sort"

	"selfinfer-ocr/internal/ocr/geom"
)

type DBOptions struct {
	Thresh        float64
	BoxThresh     float64
	MinSize       float64
	UnclipRatio   float64
	MaxCandidates int
	UseDilation   bool
}

func DefaultDBOptions() DBOptions {
	return DBOptions{
		Thresh: 0.3, BoxThresh: 0.5, MinSize: 3,
		UnclipRatio: 1.6, MaxCandidates: 1000, UseDilation: true,
	}
}

type DetBox struct {
	Quad  geom.Quad
	Score float64
}

type pt struct{ X, Y float64 }

// DBPostProcess 实现 DB 文本检测后处理：阈值化 → 2×2 膨胀 → 连通域轮廓/凸包 →
// 最小旋转矩形 → 多边形内概率均值打分 → geom.Unclip 精确外扩 → 映射回原图坐标。
func DBPostProcess(prob []float32, w, h, origW, origH int, opts DBOptions) []DetBox {
	if w <= 0 || h <= 0 || len(prob) != w*h || origW <= 0 || origH <= 0 {
		return nil
	}
	if opts.Thresh <= 0 {
		opts.Thresh = 0.3
	}
	if opts.BoxThresh <= 0 {
		opts.BoxThresh = 0.5
	}
	if opts.MinSize <= 0 {
		opts.MinSize = 3
	}
	if opts.UnclipRatio <= 0 {
		opts.UnclipRatio = 1.6
	}
	if opts.MaxCandidates <= 0 {
		opts.MaxCandidates = 1000
	}
	bin := make([]uint8, w*h)
	for i, v := range prob {
		if float64(v) > opts.Thresh {
			bin[i] = 1
		}
	}
	if opts.UseDilation {
		bin = Dilate3x3(bin, w, h)
	}
	prob64 := make([]float64, len(prob))
	for i, v := range prob {
		prob64[i] = float64(v)
	}

	visited := make([]uint8, w*h)
	var boxes []DetBox
	stack := make([]int, 0, 512)
	for start := 0; start < len(bin); start++ {
		if bin[start] == 0 || visited[start] != 0 {
			continue
		}
		// 连通域像素收集 + 边界点提取（任一 4 邻域为背景）
		stack = append(stack[:0], start)
		visited[start] = 1
		var boundary []pt
		for len(stack) > 0 {
			idx := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			x, y := idx%w, idx/w
			if x == 0 || x == w-1 || y == 0 || y == h-1 ||
				bin[idx-1] == 0 || bin[idx+1] == 0 || bin[idx-w] == 0 || bin[idx+w] == 0 {
				boundary = append(boundary, pt{X: float64(x), Y: float64(y)})
			}
			if x > 0 {
				n := idx - 1
				if bin[n] != 0 && visited[n] == 0 {
					visited[n] = 1
					stack = append(stack, n)
				}
			}
			if x+1 < w {
				n := idx + 1
				if bin[n] != 0 && visited[n] == 0 {
					visited[n] = 1
					stack = append(stack, n)
				}
			}
			if y > 0 {
				n := idx - w
				if bin[n] != 0 && visited[n] == 0 {
					visited[n] = 1
					stack = append(stack, n)
				}
			}
			if y+1 < h {
				n := idx + w
				if bin[n] != 0 && visited[n] == 0 {
					visited[n] = 1
					stack = append(stack, n)
				}
			}
		}
		if len(boundary) < 4 {
			continue
		}
		hull := convexHull(boundary)
		if len(hull) < 3 {
			continue
		}
		q, _ := minAreaRect(hull)
		if minSide(q) < opts.MinSize {
			continue
		}
		score, err := geom.BoxScore(prob64, w, h, q)
		if err != nil || score < opts.BoxThresh {
			continue
		}
		expanded, _ := minAreaRect(convexQuadPoints(geom.Unclip(q, opts.UnclipRatio)))
		if minSide(expanded) < opts.MinSize+2 {
			continue
		}
		sx, sy := float64(w)/float64(origW), float64(h)/float64(origH)
		for i := range expanded {
			expanded[i].X = clampFloat(expanded[i].X/sx, 0, float64(origW))
			expanded[i].Y = clampFloat(expanded[i].Y/sy, 0, float64(origH))
		}
		boxes = append(boxes, DetBox{Quad: expanded, Score: score})
		if len(boxes) >= opts.MaxCandidates {
			break
		}
	}
	sort.SliceStable(boxes, func(i, j int) bool {
		a, b := boxes[i].Quad, boxes[j].Quad
		ay, by := minY(a), minY(b)
		if math.Abs(ay-by) > 4 {
			return ay < by
		}
		return minX(a) < minX(b)
	})
	return boxes
}

func convexQuadPoints(q geom.Quad) []pt {
	out := make([]pt, 4)
	for i, p := range q {
		out[i] = pt{X: p.X, Y: p.Y}
	}
	return out
}

func convexHull(points []pt) []pt {
	pts := append([]pt(nil), points...)
	sort.Slice(pts, func(i, j int) bool {
		if pts[i].X == pts[j].X {
			return pts[i].Y < pts[j].Y
		}
		return pts[i].X < pts[j].X
	})
	if len(pts) <= 2 {
		return pts
	}
	cross := func(o, a, b pt) float64 {
		return (a.X-o.X)*(b.Y-o.Y) - (a.Y-o.Y)*(b.X-o.X)
	}
	lower := make([]pt, 0, len(pts))
	for _, p := range pts {
		for len(lower) >= 2 && cross(lower[len(lower)-2], lower[len(lower)-1], p) <= 0 {
			lower = lower[:len(lower)-1]
		}
		lower = append(lower, p)
	}
	upper := make([]pt, 0, len(pts))
	for i := len(pts) - 1; i >= 0; i-- {
		p := pts[i]
		for len(upper) >= 2 && cross(upper[len(upper)-2], upper[len(upper)-1], p) <= 0 {
			upper = upper[:len(upper)-1]
		}
		upper = append(upper, p)
	}
	return append(lower[:len(lower)-1], upper[:len(upper)-1]...)
}

// minAreaRect 用旋转卡尺在凸包各边上寻找面积最小的外接旋转矩形。
func minAreaRect(hull []pt) (geom.Quad, float64) {
	bestArea := math.Inf(1)
	var best geom.Quad
	for i := 0; i < len(hull); i++ {
		a, b := hull[i], hull[(i+1)%len(hull)]
		dx, dy := b.X-a.X, b.Y-a.Y
		len := math.Hypot(dx, dy)
		if len < 1e-9 {
			continue
		}
		ux, uy := dx/len, dy/len
		nx, ny := -uy, ux
		minU, maxU := math.Inf(1), math.Inf(-1)
		minV, maxV := math.Inf(1), math.Inf(-1)
		for _, p := range hull {
			u := p.X*ux + p.Y*uy
			v := p.X*nx + p.Y*ny
			if u < minU {
				minU = u
			}
			if u > maxU {
				maxU = u
			}
			if v < minV {
				minV = v
			}
			if v > maxV {
				maxV = v
			}
		}
		area := (maxU - minU) * (maxV - minV)
		if area < bestArea {
			bestArea = area
			corners := []geom.Point{
				{X: minU*ux + minV*nx, Y: minU*uy + minV*ny},
				{X: maxU*ux + minV*nx, Y: maxU*uy + minV*ny},
				{X: maxU*ux + maxV*nx, Y: maxU*uy + maxV*ny},
				{X: minU*ux + maxV*nx, Y: minU*uy + maxV*ny},
			}
			if q, err := geom.OrderClockwise(corners); err == nil {
				best = q
			}
		}
	}
	return best, math.Sqrt(math.Max(0, bestArea))
}

func minSide(q geom.Quad) float64 {
	m := math.Inf(1)
	for i := 0; i < 4; i++ {
		a, b := q[i], q[(i+1)%4]
		m = math.Min(m, math.Hypot(b.X-a.X, b.Y-a.Y))
	}
	return m
}

func minX(q geom.Quad) float64 {
	m := q[0].X
	for _, p := range q[1:] {
		m = math.Min(m, p.X)
	}
	return m
}

func minY(q geom.Quad) float64 {
	m := q[0].Y
	for _, p := range q[1:] {
		m = math.Min(m, p.Y)
	}
	return m
}

func clampFloat(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func minInt(a, b int) int {
	if a < b {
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
