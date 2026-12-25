//go:build ocr

package pipeline

import (
	"fmt"
	"math"

	"selfinfer-ocr/internal/ocr/imgproc"
	"selfinfer-ocr/internal/pdfbridge"
)

// RenderRegion 按 PDF point（左上原点）bbox 在指定 DPI 渲染并裁剪为 PNG。
func (r *Runtime) RenderRegion(doc *pdfbridge.Document, pageIndex int, bbox [4]float64, dpi int) ([]byte, int, int, error) {
	if dpi <= 0 {
		dpi = 300
	}
	page, err := doc.Page(pageIndex)
	if err != nil {
		return nil, 0, 0, err
	}
	defer page.Close()
	rgba, err := page.Render(dpi)
	if err != nil {
		return nil, 0, 0, err
	}
	scale := float64(dpi) / 72.0
	w, h := rgba.Bounds().Dx(), rgba.Bounds().Dy()
	x0 := int(math.Floor(bbox[0] * scale))
	y0 := int(math.Floor(bbox[1] * scale))
	x1 := int(math.Ceil(bbox[2] * scale))
	y1 := int(math.Ceil(bbox[3] * scale))
	if x0 < 0 { x0 = 0 }
	if y0 < 0 { y0 = 0 }
	if x1 > w { x1 = w }
	if y1 > h { y1 = h }
	if x1 <= x0 || y1 <= y0 {
		return nil, 0, 0, fmt.Errorf("裁剪区域无效：%v", bbox)
	}
	data, err := imgproc.CropPNG(rgba, x0, y0, x1, y1)
	return data, x1 - x0, y1 - y0, err
}
