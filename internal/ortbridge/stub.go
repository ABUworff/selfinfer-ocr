//go:build !ocr

package ortbridge

import "errors"

var ErrNotBuilt = errors.New("parser.exe 未以 --ocr 构建（需 CGO_ENABLED=1 -tags ocr）")

func Init(dllPath string) error              { return ErrNotBuilt }
func Version() string                        { return "" }
func Shutdown()                              {}
func CreateSession(modelPath string, threads int) (*Session, error) {
	return nil, ErrNotBuilt
}

type Session struct{}

func (s *Session) Close()                       {}
func (s *Session) Characters() ([]string, error) { return nil, ErrNotBuilt }
func (s *Session) Run(input []float32, shape []int64) ([]float32, []int64, error) {
	return nil, nil, ErrNotBuilt
}
func CheckShapes(got, want []int64, model string) error { return ErrNotBuilt }
