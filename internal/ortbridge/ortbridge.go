//go:build ocr

// Package ortbridge provides a minimal cgo bridge to our own C shim that
// dynamically loads the official onnxruntime.dll via Win32 LoadLibraryA/GetProcAddress.
package ortbridge

/*
#cgo CFLAGS: -O2
#include <stdlib.h>
#include "shim.h"
#include "shim_dml.h"
*/
import "C"

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"unsafe"
)

var initMu sync.Mutex

func errFromC(buf *C.char) error {
	s := C.GoString(buf)
	if s == "" {
		return errors.New("ONNX Runtime 调用失败")
	}
	return errors.New(s)
}

// Init 动态加载 onnxruntime.dll 并获取 OrtApi 表。
func Init(dllPath string) error {
	initMu.Lock()
	defer initMu.Unlock()
	cs := C.CString(dllPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	if rc := C.myort_init(cs, &errBuf[0], C.int(len(errBuf))); rc != 0 {
		return errFromC(&errBuf[0])
	}
	return nil
}

func Version() string { return C.GoString(C.myort_version()) }

func Shutdown() {
	initMu.Lock()
	defer initMu.Unlock()
	C.myort_shutdown()
}

type Session struct {
	ptr unsafe.Pointer
	mu  sync.Mutex // DirectML EP 不支持同一会话并发 Run，需串行化
	dml bool
}

func CreateSession(modelPath string, intraThreads int) (*Session, error) {
	return CreateSessionEx(modelPath, intraThreads, 0)
}

// CreateSessionEx 支持设置 ORT 执行模式（0=ORT_SEQUENTIAL，1=ORT_PARALLEL）。
func CreateSessionEx(modelPath string, intraThreads, execMode int) (*Session, error) {
	cs := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	p := C.myort_create_session_ex(cs, C.int(intraThreads), C.int(execMode), &errBuf[0], C.int(len(errBuf)))
	if p == nil {
		return nil, errFromC(&errBuf[0])
	}
	return &Session{ptr: p}, nil
}

func (s *Session) Close() {
	if s != nil && s.ptr != nil {
		if s.dml {
			C.mydml_release_session(s.ptr)
		} else {
			C.myort_release_session(s.ptr)
		}
		s.ptr = nil
	}
}

// Characters 从 rec 模型 metadata["character"] 读取字典，构造 CTC 类别表：
// index 0 = blank，末尾追加 " "；首字符是英文双引号 " 时绝不剥掉。
func (s *Session) Characters() ([]string, error) {
	var buf [65536]C.char
	var errBuf [512]C.char
	var n C.int
	if s.dml {
		n = C.mydml_get_characters(s.ptr, &buf[0], C.int(len(buf)), &errBuf[0], C.int(len(errBuf)))
	} else {
		n = C.myort_get_characters(s.ptr, &buf[0], C.int(len(buf)), &errBuf[0], C.int(len(errBuf)))
	}
	if n < 0 {
		return nil, errFromC(&errBuf[0])
	}
	raw := C.GoStringN(&buf[0], C.int(n))
	lines := strings.Split(raw, "\n")
	classes := make([]string, 0, len(lines)+2)
	classes = append(classes, "blank")
	for _, l := range lines {
		l = strings.TrimSuffix(l, "\r") // 仅删行尾 CR，绝不剥双引号或空格
		classes = append(classes, l)
	}
	classes = append(classes, " ")
	return classes, nil
}

// Run 提交 float32 NCHW 张量，返回首输出张量的 float32 数据与维度。
func (s *Session) Run(input []float32, shape []int64) ([]float32, []int64, error) {
	if len(input) == 0 || len(shape) == 0 {
		return nil, nil, errors.New("ORT 输入为空")
	}
	if s.dml {
		s.mu.Lock()
		defer s.mu.Unlock()
	}
	var outPtr *C.float
	var outShape [8]C.int64_t
	var errBuf [512]C.char
	var dims int
	if s.dml {
		dims = int(C.mydml_run(s.ptr,
			(*C.float)(unsafe.Pointer(&input[0])),
			(*C.int64_t)(unsafe.Pointer(&shape[0])),
			C.int(len(shape)),
			&outPtr, &outShape[0], C.int(len(outShape)),
			&errBuf[0], C.int(len(errBuf))))
	} else {
		dims = int(C.myort_run(s.ptr,
			(*C.float)(unsafe.Pointer(&input[0])),
			(*C.int64_t)(unsafe.Pointer(&shape[0])),
			C.int(len(shape)),
			&outPtr, &outShape[0], C.int(len(outShape)),
			&errBuf[0], C.int(len(errBuf))))
	}
	if dims < 0 || outPtr == nil {
		return nil, nil, errFromC(&errBuf[0])
	}
	if s.dml {
		defer C.mydml_free_output(outPtr)
	} else {
		defer C.myort_free_output(outPtr)
	}
	count := 1
	shapeOut := make([]int64, dims)
	for i := 0; i < dims; i++ {
		shapeOut[i] = int64(outShape[i])
		count *= int(shapeOut[i])
	}
	data := C.GoBytes(unsafe.Pointer(outPtr), C.int(count*4))
	out := make([]float32, count)
	for i := 0; i < count; i++ {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4 : i*4+4]))
	}
	return out, shapeOut, nil
}

func CheckShapes(got []int64, want []int64, model string) error {
	if len(got) != len(want) {
		return fmt.Errorf("%s 输出维度数 %d != 期望 %d", model, len(got), len(want))
	}
	for i := range want {
		if want[i] > 0 && got[i] != want[i] {
			return fmt.Errorf("%s 输出维度 %d 为 %d，期望 %d", model, i, got[i], want[i])
		}
	}
	return nil
}
