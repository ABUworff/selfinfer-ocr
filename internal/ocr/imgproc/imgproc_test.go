package imgproc

import (
	"image"
	"math"
	"testing"

	"selfinfer-ocr/internal/ocr/geom"
)

func TestToNCHWAndScale(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 64, 32))
	for y := 0; y < 32; y++ {
		for x := 0; x < 64; x++ {
			i := src.PixOffset(x, y)
			src.Pix[i], src.Pix[i+1], src.Pix[i+2], src.Pix[i+3] = 255, 255, 255, 255
		}
	}
	scaled, sx, sy := ScaleToMultiple32(src, 736, true)
	if scaled.Bounds().Dx()%32 != 0 || scaled.Bounds().Dy()%32 != 0 {
		t.Fatal("det size must be multiple of 32")
	}
	if sx < 22 || sy < 22 {
		t.Fatalf("unexpected scales: %v %v", sx, sy)
	}
	tensor := ToNCHW(scaled, scaled.Bounds().Dx(), scaled.Bounds().Dy(), true)
	if len(tensor) != 3*scaled.Bounds().Dx()*scaled.Bounds().Dy() {
		t.Fatal("tensor size mismatch")
	}
	if math.Abs(float64(tensor[0])-1.0) > 1e-5 {
		t.Fatalf("white pixel should normalize to 1.0, got %v", tensor[0])
	}
}

func TestDBPostProcessSyntheticTextLine(t *testing.T) {
	w, h := 96, 32
	prob := make([]float32, w*h)
	for y := 10; y <= 20; y++ {
		for x := 8; x <= 88; x++ {
			prob[y*w+x] = 0.9
		}
	}
	boxes := DBPostProcess(prob, w, h, w, h, DefaultDBOptions())
	if len(boxes) != 1 {
		t.Fatalf("expected 1 box, got %d", len(boxes))
	}
	q := boxes[0].Quad
	if minX(q) > 12 || minY(q) > 10 || boxes[0].Score < 0.8 {
		t.Fatalf("unexpected box: %+v", boxes[0])
	}
}

func TestWarpQuadRect(t *testing.T) {
	src := image.NewRGBA(image.Rect(0, 0, 40, 20))
	for y := 0; y < 20; y++ {
		for x := 0; x < 40; x++ {
			i := src.PixOffset(x, y)
			src.Pix[i], src.Pix[i+1], src.Pix[i+2], src.Pix[i+3] = uint8(x*6), uint8(y*12), 200, 255
		}
	}
	q := geom.Quad{{X: 5, Y: 2}, {X: 35, Y: 2}, {X: 35, Y: 18}, {X: 5, Y: 18}}
	dst := WarpQuad(src, q, 30, 16)
	if dst.Bounds().Dx() != 30 || dst.Bounds().Dy() != 16 {
		t.Fatal("warp size mismatch")
	}
	di := dst.PixOffset(15, 8)
	// 中心 (20,10) 对应源图 R=120, G=120
	if math.Abs(float64(dst.Pix[di])-120) > 8 || math.Abs(float64(dst.Pix[di+1])-120) > 8 {
		t.Fatalf("warp center color mismatch: %v (expected ~120,120,200)", dst.Pix[di:di+4])
	}
}
