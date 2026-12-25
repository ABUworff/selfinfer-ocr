// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
package ctc

import (
	"selfinfer-ocr/internal/ocr/geom"
)

// CharBoxes converts emitted CTC timestep columns into non-overlapping page
// quadrilaterals by using midpoints between adjacent emitted columns as local
// character boundaries (instead of averaging all character widths globally).
//
// Page coordinates are mapped through a unit-square homography so rotated and
// slightly skewed detection boxes map back to the exact source page quad.
func CharBoxes(res Result, colCount int, cropQuad geom.Quad) []geom.Quad {
	n := len(res.Columns)
	if n == 0 || colCount <= 0 {
		return nil
	}
	h := geom.UnitQuadTo(cropQuad)
	bounds := make([]float64, n+1)
	bounds[0] = 0
	bounds[n] = float64(colCount)
	for i := 1; i < n; i++ {
		prev, cur := res.Columns[i-1], res.Columns[i]
		bounds[i] = float64(prev+cur) / 2.0
	}
	// Keep the final span tied to the last observed column so trailing padding
	// does not stretch the last glyph across blank margins.
	if last := res.Columns[n-1]; n >= 2 {
		pitch := float64(last - res.Columns[n-2])
		if pitch > 0 {
			end := float64(last) + pitch*0.75
			if end < bounds[n] {
				bounds[n] = end
			}
		}
	}
	out := make([]geom.Quad, n)
	for i := 0; i < n; i++ {
		u0 := bounds[i] / float64(colCount)
		u1 := bounds[i+1] / float64(colCount)
		if u1 < u0 {
			u1 = u0
		}
		out[i] = geom.MapLocalQuad(h, u0, 0.04, u1, 0.96)
	}
	return out
}
