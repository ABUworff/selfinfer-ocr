// Package imgproc implements pure-Go image preprocessing, perspective warping,
// DB detection post-processing and PNG cropping for the self-developed OCR pipeline.
// No OpenCV / Python / third-party dependencies.
package imgproc

import (
	"bytes"
	"image"
	"image/png"
	"math"

	"selfinfer-ocr/internal/ocr/geom"
)

// FromBGRA converts a bottom-up/top-down BGRA bitmap into a top-down *image.RGBA.
// stride may exceed w*4 (PDFium row alignment).
func FromBGRA(buf []byte, w, h, stride int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		row := y * stride
		for x := 0; x < w; x++ {
			i := row + x*4
			if i+3 >= len(buf) {
				continue
			}
			j := dst.PixOffset(x, y)
			dst.Pix[j] = buf[i+2]
			dst.Pix[j+1] = buf[i+1]
			dst.Pix[j+2] = buf[i]
			dst.Pix[j+3] = buf[i+3]
		}
	}
	return dst
}

// ResizeBilinear resizes src to (nw, nh) with bilinear interpolation.
func ResizeBilinear(src *image.RGBA, nw, nh int) *image.RGBA {
	if nw <= 0 || nh <= 0 {
		return image.NewRGBA(image.Rect(0, 0, 1, 1))
	}
	dst := image.NewRGBA(image.Rect(0, 0, nw, nh))
	sw, sh := src.Bounds().Dx(), src.Bounds().Dy()
	if sw <= 0 || sh <= 0 {
		return dst
	}
	if nw == sw && nh == sh {
		copy(dst.Pix, src.Pix)
		return dst
	}
	sx := float64(sw) / float64(nw)
	sy := float64(sh) / float64(nh)
	for y := 0; y < nh; y++ {
		fy := (float64(y)+0.5)*sy - 0.5
		y0 := int(math.Floor(fy))
		y1 := y0 + 1
		if y0 < 0 {
			y0 = 0
		}
		if y1 >= sh {
			y1 = sh - 1
		}
		wy := clamp01(fy - float64(int(math.Floor(fy))))
		for x := 0; x < nw; x++ {
			fx := (float64(x)+0.5)*sx - 0.5
			x0 := int(math.Floor(fx))
			x1 := x0 + 1
			if x0 < 0 {
				x0 = 0
			}
			if x1 >= sw {
				x1 = sw - 1
			}
			wx := clamp01(fx - float64(int(math.Floor(fx))))
			i00 := src.PixOffset(x0, y0)
			i10 := src.PixOffset(x1, y0)
			i01 := src.PixOffset(x0, y1)
			i11 := src.PixOffset(x1, y1)
			di := dst.PixOffset(x, y)
			for c := 0; c < 3; c++ {
				v00 := float64(src.Pix[i00+c])
				v10 := float64(src.Pix[i10+c])
				v01 := float64(src.Pix[i01+c])
				v11 := float64(src.Pix[i11+c])
				top := v00*(1-wx) + v10*wx
				bot := v01*(1-wx) + v11*wx
				dst.Pix[di+c] = uint8(math.Round(top*(1-wy) + bot*wy))
			}
			dst.Pix[di+3] = 255
		}
	}
	return dst
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

// ScaleToMultiple32 implements RapidOCR DetResizeForTest with limit_type=min
// (default limit=736) and rounds width/height to multiples of 32.
func ScaleToMultiple32(src *image.RGBA, limitSide int, limitTypeMin bool) (*image.RGBA, float64, float64) {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	if limitSide <= 0 {
		limitSide = 736
	}
	ratio := 1.0
	if limitTypeMin {
		if float64(minInt(w, h)) < float64(limitSide) {
			if h < w {
				ratio = float64(limitSide) / float64(h)
			} else {
				ratio = float64(limitSide) / float64(w)
			}
		}
	} else {
		if maxInt(w, h) > limitSide {
			if h > w {
				ratio = float64(limitSide) / float64(h)
			} else {
				ratio = float64(limitSide) / float64(w)
			}
		}
	}
	rw := int(math.Round(float64(w)*ratio/32) * 32)
	rh := int(math.Round(float64(h)*ratio/32) * 32)
	if rw < 32 {
		rw = 32
	}
	if rh < 32 {
		rh = 32
	}
	return ResizeBilinear(src, rw, rh), float64(rw) / float64(w), float64(rh) / float64(h)
}

// ToNCHW normalizes RGB in [0,1] with (x/255 - 0.5)/0.5 into channel-first float32.
func ToNCHW(src *image.RGBA, outW, outH int, padRight bool) []float32 {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	out := make([]float32, 3*outH*outW)
	limitW := w
	if padRight && limitW > outW {
		limitW = outW
	}
	for y := 0; y < outH && y < h; y++ {
		for x := 0; x < limitW; x++ {
			si := src.PixOffset(x, y)
			for c := 0; c < 3; c++ {
				val := (float64(src.Pix[si+c])/255.0 - 0.5) / 0.5
				out[c*outH*outW+y*outW+x] = float32(val)
			}
		}
	}
	return out
}

// WarpQuadUltraFast 使用单应逆变换从整页图中裁出检测四边形对应的文本行（双线性采样）。
// dst 尺寸为 (outW, outH)，u 沿文本方向、v 沿行厚度。
func WarpQuad(src *image.RGBA, q geom.Quad, outW, outH int) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, outW, outH))
	h := geom.UnitQuadTo(q) // (u,v) -> page，直接正映射采样
	sw, sh := src.Bounds().Dx(), src.Bounds().Dy()
	for y := 0; y < outH; y++ {
		v := (float64(y) + 0.5) / float64(outH)
		for x := 0; x < outW; x++ {
			u := (float64(x) + 0.5) / float64(outW)
			p := h.Apply(geom.Point{X: u, Y: v})
			px := int(math.Round(p.X - 0.5))
			py := int(math.Round(p.Y - 0.5))
			di := dst.PixOffset(x, y)
			if px < 0 || py < 0 || px >= sw || py >= sh {
				dst.Pix[di] = 255
				dst.Pix[di+1] = 255
				dst.Pix[di+2] = 255
				dst.Pix[di+3] = 255
				continue
			}
			si := src.PixOffset(px, py)
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

// Rotate180 returns a 180-degree rotated copy.
func Rotate180(src *image.RGBA) *image.RGBA {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			si := src.PixOffset(w-1-x, h-1-y)
			di := dst.PixOffset(x, y)
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

// Rotate90Clockwise returns a 90-degree clockwise rotated copy.
func Rotate90Clockwise(src *image.RGBA) *image.RGBA {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	dst := image.NewRGBA(image.Rect(0, 0, h, w))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			si := src.PixOffset(x, y)
			di := dst.PixOffset(h-1-y, x)
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

// Dilate3x3 expands foreground mask by one pixel (3x3 structuring element).
func Dilate3x3(mask []uint8, w, h int) []uint8 {
	out := make([]uint8, len(mask))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if mask[y*w+x] == 0 {
				continue
			}
			for dy := -1; dy <= 1; dy++ {
				ny := y + dy
				if ny < 0 || ny >= h {
					continue
				}
				for dx := -1; dx <= 1; dx++ {
					nx := x + dx
					if nx < 0 || nx >= w {
						continue
					}
					out[ny*w+nx] = 1
				}
			}
		}
	}
	return out
}

// CropPNG 按左上原点像素坐标裁剪页面并编码为 PNG。
func CropPNG(src *image.RGBA, x0, y0, x1, y1 int) ([]byte, error) {
	w, h := src.Bounds().Dx(), src.Bounds().Dy()
	if x0 < 0 {
		x0 = 0
	}
	if y0 < 0 {
		y0 = 0
	}
	if x1 > w {
		x1 = w
	}
	if y1 > h {
		y1 = h
	}
	if x1 <= x0 || y1 <= y0 {
		return nil, nil
	}
	crop := image.NewRGBA(image.Rect(0, 0, x1-x0, y1-y0))
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			si := src.PixOffset(x, y)
			di := crop.PixOffset(x-x0, y-y0)
			copy(crop.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, crop); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// EncodePNG 编码整图为 PNG。
func EncodePNG(src *image.RGBA) ([]byte, error) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// FillWhite fills an RGBA image with opaque white (used as padding background).
func FillWhite(img *image.RGBA) {
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i] = 255
		img.Pix[i+1] = 255
		img.Pix[i+2] = 255
		img.Pix[i+3] = 255
	}
}

