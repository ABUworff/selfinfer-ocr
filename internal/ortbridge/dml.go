//go:build ocr

package ortbridge

/*
#cgo CFLAGS: -O2
#include <stdlib.h>
#include "shim_dml.h"
*/
import "C"

import (
	"errors"
	"sync"
	"unsafe"
)

var dmlInitMu sync.Mutex

// InitDML 加载官方 onnxruntime-directml 发行包（ORT 1.24.4 / API v24），
// 与 CPU 版 onnxruntime.dll（v1.29 / API v29）按不同绝对路径独立加载。
func InitDML(dllPath string) error {
	dmlInitMu.Lock()
	defer dmlInitMu.Unlock()
	cs := C.CString(dllPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	if rc := C.mydml_init(cs, &errBuf[0], C.int(len(errBuf))); rc != 0 {
		return errFromC(&errBuf[0])
	}
	return nil
}

func DMLVersion() string { return C.GoString(C.mydml_version()) }

func ShutdownDML() {
	dmlInitMu.Lock()
	defer dmlInitMu.Unlock()
	C.mydml_shutdown()
}

// CreateDMLSession 按模型选择 DmlExecutionProvider 或 CPU EP。
func CreateDMLSession(modelPath string, intraThreads int, useDML bool) (*Session, error) {
	cs := C.CString(modelPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [512]C.char
	flag := C.int(0)
	if useDML {
		flag = 1
	}
	p := C.mydml_create_session(cs, C.int(intraThreads), flag, &errBuf[0], C.int(len(errBuf)))
	if p == nil {
		msg := C.GoString(&errBuf[0])
		if msg == "" {
			msg = "DML 会话创建失败"
		}
		return nil, errors.New(msg)
	}
	return &Session{ptr: p, dml: useDML}, nil
}
