// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
// Package geom provides pure-Go 2D geometry primitives used by OCR detection
// post-processing, perspective mapping and page-region cropping.
package geom

import (
	"errors"
	"math"
	"sort"
)

// Point is a 2D coordinate. Page coordinates use top-left origin unless stated.
type Point struct{ X, Y float64 }

// Quad is a convex quadrilateral ordered clockwise in screen space:
// [top-left, top-right, bottom-right, bottom-left].
type Quad [4]Point

// Box is an axis-aligned bounding box.
type Box struct{ X0, Y0, X1, Y1 float64 }

// Width returns non-negative horizontal extent.
func (b Box) Width() float64 { return math.Max(0, b.X1-b.X0) }

// Height returns non-negative vertical extent.
func (b Box) Height() float64 { return math.Max(0, b.Y1-b.Y0) }

// CenterX returns horizontal midpoint.
func (b Box) CenterX() float64 { return (b.X0 + b.X1) / 2 }

// CenterY returns vertical midpoint.
func (b Box) CenterY() float64 { return (b.Y0 + b.Y1) / 2 }

// SignedArea returns the shoelace signed area (positive for clockwise screen order).
func SignedArea(q Quad) float64 {
	var s float64
	for i := 0; i < 4; i++ {
		a, b := q[i], q[(i+1)%4]
		s += a.X*b.Y - b.X*a.Y
	}
	return s / 2
}

// Perimeter returns boundary length.
func (q Quad) Perimeter() float64 {
	var p float64
	for i := 0; i < 4; i++ {
		a, b := q[i], q[(i+1)%4]
		p += math.Hypot(b.X-a.X, b.Y-a.Y)
	}
	return p
}

// OrderClockwise sorts four points into [top-left, top-right, bottom-right, bottom-left].
func OrderClockwise(pts []Point) (Quad, error) {
	if len(pts) != 4 {
		return Quad{}, errors.New("geom: need exactly four points")
	}
	cp := append([]Point(nil), pts...)
	sort.Slice(cp, func(i, j int) bool {
		if math.Abs(cp[i].X-cp[j].X) > 1e-6 {
			return cp[i].X < cp[j].X
		}
		return cp[i].Y < cp[j].Y
	})
	left := cp[:2]
	right := cp[2:]
	sort.Slice(left, func(i, j int) bool { return left[i].Y < left[j].Y })
	sort.Slice(right, func(i, j int) bool { return right[i].Y < right[j].Y })
	q := Quad{left[0], right[0], right[1], left[1]}
	if math.Abs(SignedArea(q)) < 1e-6 {
		return Quad{}, errors.New("geom: degenerate quadrilateral")
	}
	return q, nil
}

// UnclipDistance implements the DB text-detection expansion heuristic:
// distance = area * ratio / perimeter.
func UnclipDistance(q Quad, ratio float64) float64 {
	p := q.Perimeter()
	if p <= 1e-9 || ratio <= 0 {
		return 0
	}
	return math.Abs(SignedArea(q)) * ratio / p
}

// OffsetConvex expands (positive distance) or shrinks (negative distance) a
// convex quadrilateral by intersecting offset edge lines. Unlike iterative
// vertex averaging this is exact for convex quads (modulo miter-limit fallback).
func OffsetConvex(q Quad, distance float64) Quad {
	if distance == 0 {
		return q
	}
	sign := 1.0
	if SignedArea(q) < 0 {
		sign = -1
	}
	type line struct{ px, py, dx, dy float64 } // point + direction
	var lines [4]line
	for i := 0; i < 4; i++ {
		a, b := q[i], q[(i+1)%4]
		dx, dy := b.X-a.X, b.Y-a.Y
		l := math.Hypot(dx, dy)
		if l < 1e-12 {
			l = 1e-12
		}
		// Outward unit normal for positive signed area in y-down screen coords.
		nx, ny := sign*dy/l, sign*(-dx)/l
		lines[i] = line{px: a.X + nx*distance, py: a.Y + ny*distance, dx: dx, dy: dy}
	}
	var out Quad
	for i := 0; i < 4; i++ {
		l0 := lines[(i+3)%4]
		l1 := lines[i]
		cross := l0.dx*l1.dy - l0.dy*l1.dx
		if math.Abs(cross) < 1e-9 {
			out[i] = q[i]
			continue
		}
		t := ((l1.px-l0.px)*l1.dy - (l1.py-l0.py)*l1.dx) / cross
		x := l0.px + t*l0.dx
		y := l0.py + t*l0.dy
		// Guard extreme miter spikes at acute corners.
		if math.Hypot(x-q[i].X, y-q[i].Y) > math.Abs(distance)*8 {
			// Miter spike fallback: move a quarter of the spike offset.
			out[i] = Point{X: q[i].X + (x-q[i].X)*0.25, Y: q[i].Y + (y-q[i].Y)*0.25}
		} else {
			out[i] = Point{X: x, Y: y}
		}
	}
	return out
}

// Unclip expands a detected quad by DB area*ratio/perimeter rule.
func Unclip(q Quad, ratio float64) Quad {
	return OffsetConvex(q, UnclipDistance(q, ratio))
}

// PointInConvex reports whether p lies inside convex quad q (boundary included).
func PointInConvex(q Quad, p Point) bool {
	sign := 0
	for i := 0; i < 4; i++ {
		a, b := q[i], q[(i+1)%4]
		cross := (b.X-a.X)*(p.Y-a.Y) - (b.Y-a.Y)*(p.X-a.X)
		if math.Abs(cross) < 1e-9 {
			continue
		}
		s := 1
		if cross < 0 {
			s = -1
		}
		if sign == 0 {
			sign = s
		} else if sign != s {
			return false
		}
	}
	return true
}

// BoxScore returns mean probability inside q using pixel-center sampling on a
// pure-Go float32/probability bitmap (row-major, width w, height h).
func BoxScore(prob []float64, w, h int, q Quad) (float64, error) {
	if w <= 0 || h <= 0 || len(prob) != w*h {
		return 0, errors.New("geom: bitmap dimensions mismatch")
	}
	minX := q[0].X
	maxX := q[0].X
	minY := q[0].Y
	maxY := q[0].Y
	for _, p := range q[1:] {
		minX = math.Min(minX, p.X)
		maxX = math.Max(maxX, p.X)
		minY = math.Min(minY, p.Y)
		maxY = math.Max(maxY, p.Y)
	}
	x0 := maxInt(0, int(math.Floor(minX)))
	x1 := minInt(w-1, int(math.Ceil(maxX)))
	y0 := maxInt(0, int(math.Floor(minY)))
	y1 := minInt(h-1, int(math.Ceil(maxY)))
	var sum float64
	var n int
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			if PointInConvex(q, Point{X: float64(x) + 0.5, Y: float64(y) + 0.5}) {
				sum += prob[y*w+x]
				n++
			}
		}
	}
	if n == 0 {
		return 0, nil
	}
	return sum / float64(n), nil
}

// Homography is a 3x3 projective matrix in row-major order (h8 fixed to 1).
type Homography [9]float64

// UnitQuadTo returns a homography mapping normalized local coordinates
// (u,v) in [0,1]x[0,1] (where u runs along text direction and v across line
// thickness) to page quad q. This maps rectified line-crop boxes back to the page.
func UnitQuadTo(q Quad) Homography {
	return computeHomography(
		Quad{{0, 0}, {1, 0}, {1, 1}, {0, 1}},
		q,
	)
}

// Apply maps a point through the homography.
func (h Homography) Apply(p Point) Point {
	den := h[6]*p.X + h[7]*p.Y + 1
	if math.Abs(den) < 1e-12 {
		den = 1e-12
	}
	return Point{
		X: (h[0]*p.X + h[1]*p.Y + h[2]) / den,
		Y: (h[3]*p.X + h[4]*p.Y + h[5]) / den,
	}
}

// MapLocalQuad maps a normalized local axis-aligned rectangle to a page quad.
func MapLocalQuad(h Homography, u0, v0, u1, v1 float64) Quad {
	return Quad{h.Apply(Point{u0, v0}), h.Apply(Point{u1, v0}), h.Apply(Point{u1, v1}), h.Apply(Point{u0, v1})}
}

func computeHomography(src, dst Quad) Homography {
	// Solve 8x8 linear system for h0..h7.
	var a [8][9]float64
	for i := 0; i < 4; i++ {
		x, y := src[i].X, src[i].Y
		u, v := dst[i].X, dst[i].Y
		r0 := 2 * i
		r1 := r0 + 1
		a[r0] = [9]float64{x, y, 1, 0, 0, 0, -u * x, -u * y, u}
		a[r1] = [9]float64{0, 0, 0, x, y, 1, -v * x, -v * y, v}
	}
	for col := 0; col < 8; col++ {
		pivot := col
		for r := col + 1; r < 8; r++ {
			if math.Abs(a[r][col]) > math.Abs(a[pivot][col]) {
				pivot = r
			}
		}
		a[col], a[pivot] = a[pivot], a[col]
		if math.Abs(a[col][col]) < 1e-12 {
			continue
		}
		div := a[col][col]
		for k := col; k <= 8; k++ {
			a[col][k] /= div
		}
		for r := 0; r < 8; r++ {
			if r == col {
				continue
			}
			f := a[r][col]
			for k := col; k <= 8; k++ {
				a[r][k] -= f * a[col][k]
			}
		}
	}
	var h Homography
	for i := 0; i < 8; i++ {
		h[i] = a[i][8]
	}
	h[8] = 1
	return h
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
