//go:build !ocr

package pdfbridge

import (
	"errors"
	"image"
)

var ErrNotBuilt = errors.New("parser.exe 未以 --ocr 构建（需 CGO_ENABLED=1 -tags ocr）")

func Init(dllPath string) error   { return ErrNotBuilt }
func Version() string             { return "" }
func Shutdown()                   {}
func Load(path string) (*Document, error) { return nil, ErrNotBuilt }
func CheckLibrary(dllPath string) (string, error) { return "", ErrNotBuilt }

type Document struct{}
type Page struct {
	Width  float64
	Height float64
}
type Char struct {
	Unicode          rune
	X0, Y0, X1, Y1   float64
	FontSize         float64
}

func (d *Document) Close()                {}
func (d *Document) PageCount() int        { return 0 }
func (d *Document) Page(index int) (*Page, error) { return nil, ErrNotBuilt }
func (p *Page) Close()                    {}
func (p *Page) Render(dpi int) (*image.RGBA, error) { return nil, ErrNotBuilt }
func (p *Page) Chars() ([]Char, error)    { return nil, ErrNotBuilt }
