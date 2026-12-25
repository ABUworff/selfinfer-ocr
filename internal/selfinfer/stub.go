//go:build !ocr || !cgo

package selfinfer

import "errors"

var errNoOCR = errors.New("selfinfer 需要 --ocr 与 CGO_ENABLED=1 构建")

type Topology struct {
	LogicalCount int
	PCoreCount   int
	ECoreCount   int
	HasAVX2      bool
	HasAVXVNni   bool
	PCoreMain    []int
	PCoreSMT     []int
	ECoreLogical []int
}

func DetectTopology() Topology { return Topology{} }

type Engine struct{}

func NewEngine(wbinPath, graphPath string, threads int, cpuIds []int, quantMode, outputMode int) (*Engine, error) {
	return nil, errNoOCR
}
func (e *Engine) SetAffinity(cpuIds []int) error             { return errNoOCR }
func (e *Engine) Run(input []float32, n, c, h, w int) ([]float32, []int64, error) {
	return nil, nil, errNoOCR
}
func (e *Engine) Close() {}
func (e *Engine) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	return nil, 0, errNoOCR
}
func BenchGEMM(m, k, n, threads int, cpuIds []int, quantMode, iters int) (float64, float64, error) {
	return 0, 0, errNoOCR
}
