//go:build ocr

// Package pdfbridge provides a minimal cgo bridge to our own C shim that
// dynamically loads the official pdfium.dll via Win32 LoadLibraryA/GetProcAddress.
package pdfbridge

/*
#cgo CFLAGS: -O2
#include <stdlib.h>
#include "shim.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"image"
	"sync"
	"unsafe"

	"selfinfer-ocr/internal/ocr/imgproc"
)

var initMu sync.Mutex

func errFromC(buf *C.char) error {
	s := C.GoString(buf)
	if s == "" {
		return errors.New("PDFium 调用失败")
	}
	return errors.New(s)
}

// pdfiumMu 串行化所有 PDFium API 调用。
// 官方 fpdfview.h 明示「None of the PDFium APIs are thread-safe」，
// 即使操作不同文档/页面也必须通过 mutex 保证同一时刻仅有一个 PDFium 调用。
var pdfiumMu sync.Mutex

func Init(dllPath string) error {
	initMu.Lock()
	defer initMu.Unlock()
	pdfiumMu.Lock()
	defer pdfiumMu.Unlock()
	cs := C.CString(dllPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	if rc := C.mypdf_init(cs, &errBuf[0], C.int(len(errBuf))); rc != 0 {
		return errFromC(&errBuf[0])
	}
	return nil
}

func Version() string {
	pdfiumMu.Lock()
	defer pdfiumMu.Unlock()
	return C.GoString(C.mypdf_version())
}

func Shutdown() {
	initMu.Lock()
	defer initMu.Unlock()
	pdfiumMu.Lock()
	defer pdfiumMu.Unlock()
	C.mypdf_shutdown()
}

type Document struct{ ptr unsafe.Pointer }
type Page struct {
	ptr    unsafe.Pointer
	Width  float64 // PDF point
	Height float64 // PDF point
}

func Load(path string) (*Document, error) {
	cs := C.CString(path)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	pdfiumMu.Lock()
	p := C.mypdf_load(cs, &errBuf[0], C.int(len(errBuf)))
	pdfiumMu.Unlock()
	if p == nil {
		return nil, errFromC(&errBuf[0])
	}
	return &Document{ptr: p}, nil
}

func (d *Document) Close() {
	if d != nil && d.ptr != nil {
		pdfiumMu.Lock()
		C.mypdf_close_doc(d.ptr)
		pdfiumMu.Unlock()
		d.ptr = nil
	}
}

func (d *Document) PageCount() int {
	if d == nil || d.ptr == nil {
		return 0
	}
	pdfiumMu.Lock()
	defer pdfiumMu.Unlock()
	return int(C.mypdf_page_count(d.ptr))
}

// Page 加载 0 起页码。
func (d *Document) Page(index int) (*Page, error) {
	var w, h C.float
	var errBuf [512]C.char
	pdfiumMu.Lock()
	p := C.mypdf_load_page(d.ptr, C.int(index), &w, &h, &errBuf[0], C.int(len(errBuf)))
	pdfiumMu.Unlock()
	if p == nil {
		return nil, errFromC(&errBuf[0])
	}
	return &Page{ptr: p, Width: float64(w), Height: float64(h)}, nil
}

func (p *Page) Close() {
	if p != nil && p.ptr != nil {
		pdfiumMu.Lock()
		C.mypdf_close_page(p.ptr)
		pdfiumMu.Unlock()
		p.ptr = nil
	}
}

// Render 以指定 DPI 渲染页面为左上原点 RGBA 位图。
func (p *Page) Render(dpi int) (*image.RGBA, error) {
	var w, h, stride C.int
	var errBuf [512]C.char
	pdfiumMu.Lock()
	buf := C.mypdf_render_page(p.ptr, C.int(dpi), &w, &h, &stride, &errBuf[0], C.int(len(errBuf)))
	pdfiumMu.Unlock()
	if buf == nil {
		return nil, errFromC(&errBuf[0])
	}
	raw := C.GoBytes(unsafe.Pointer(buf), C.int(stride*h))
	pdfiumMu.Lock()
	C.mypdf_free_buffer(buf)
	pdfiumMu.Unlock()
	return imgproc.FromBGRA(raw, int(w), int(h), int(stride)), nil
}

type Char struct {
	Unicode    rune
	X0, Y0     float64 // PDF point, top-left origin
	X1, Y1     float64
	FontSize   float64
}

// Chars 返回文字层字符与左上原点 bbox（PDF point）。
func (p *Page) Chars() ([]Char, error) {
	const maxChars = 200000
	cchars := make([]C.MyPdfChar, maxChars)
	var errBuf [512]C.char
	pdfiumMu.Lock()
	n := C.mypdf_get_chars(p.ptr, &cchars[0], C.int(maxChars), &errBuf[0], C.int(len(errBuf)))
	pdfiumMu.Unlock()
	if n < 0 {
		return nil, errFromC(&errBuf[0])
	}
	out := make([]Char, 0, int(n))
	for i := 0; i < int(n); i++ {
		c := cchars[i]
		out = append(out, Char{
			Unicode: rune(c.unicode), X0: float64(c.x0), Y0: float64(c.y0),
			X1: float64(c.x1), Y1: float64(c.y1), FontSize: float64(c.size),
		})
	}
	return out, nil
}

func CheckLibrary(dllPath string) (string, error) {
	if err := Init(dllPath); err != nil {
		return "", fmt.Errorf("PDFium 初始化失败：%w", err)
	}
	return Version(), nil
}
