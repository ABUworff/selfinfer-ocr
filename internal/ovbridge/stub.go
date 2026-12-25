//go:build !ocr || !cgo

package ovbridge

import "errors"

var errNoOCR = errors.New("ovbridge 需要 --ocr 与 CGO_ENABLED=1 构建")

type CompileConfig struct {
	MaxBatch   int
	CoreType   string
	PerfMode   string
	NumThreads int
	NumStreams int
	EnablePin  bool
	ExtraPairs [][2]string
}

type WidthModel struct{}
type InferSlot struct{}

func Init(dllPath string) error { return errNoOCR }
func CompileWidth(onnxPath string, width int, cfg CompileConfig) (*WidthModel, error) { return nil, errNoOCR }
func (m *WidthModel) Close() {}
func (m *WidthModel) NewSlot() (*InferSlot, error) { return nil, errNoOCR }
func (s *InferSlot) Close()                        {}
func (s *InferSlot) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	return nil, 0, errNoOCR
}
