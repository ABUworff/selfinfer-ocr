//go:build ocr && cgo

// Package ovbridge 提供 OpenVINO C API 的最小 cgo 封装（仅用于 parser.exe 的 rec 后端对比/加速）。
package ovbridge

/*
#cgo CFLAGS: -O3
#include <stdlib.h>
#include "shim.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

var initMu sync.Mutex
var inited bool

// Init 加载指定路径的 openvino_c.dll 并初始化 Core。
func Init(dllPath string) error {
	initMu.Lock()
	defer initMu.Unlock()
	if inited {
		return nil
	}
	cs := C.CString(dllPath)
	defer C.free(unsafe.Pointer(cs))
	var errBuf [1024]C.char
	if C.ov_e_init(cs, &errBuf[0], C.int(len(errBuf))) != 0 {
		return errors.New(C.GoString(&errBuf[0]))
	}
	inited = true
	return nil
}

// CompileConfig 控制单个宽度桶静态编译参数。
type CompileConfig struct {
	MaxBatch     int
	CoreType     string // PCORE_ONLY / ECORE_ONLY / ""(默认)
	PerfMode     string // LATENCY / THROUGHPUT / ""
	NumThreads   int    // 每流线程数（0 为默认）
	NumStreams   int    // 流数（0 为默认）
	EnablePin    bool   // CPU 绑核
	ExtraPairs   [][2]string
}


// WidthModel 持有某一固定宽度桶的 OpenVINO compiled_model。
type WidthModel struct {
	ptr unsafe.Pointer
}

// CompileWidth 编译指定宽度桶（输入 [1..MaxBatch, 3, 48, width] 动态 batch）。
func CompileWidth(onnxPath string, width int, cfg CompileConfig) (*WidthModel, error) {
	if !inited {
		return nil, errors.New("ovbridge 未初始化")
	}
	if cfg.MaxBatch <= 0 {
		cfg.MaxBatch = 64
	}
	pairs := [][2]string{
		{"SCHEDULING_CORE_TYPE", cfg.CoreType},
		{"PERFORMANCE_HINT", cfg.PerfMode},
		{"INFERENCE_NUM_THREADS", ""},
		{"NUM_STREAMS", ""},
		{"ENABLE_CPU_PINNING", ""},
	}
	if cfg.NumThreads > 0 {
		pairs[2][1] = itoaStr(cfg.NumThreads)
	}
	if cfg.NumStreams > 0 {
		pairs[3][1] = itoaStr(cfg.NumStreams)
	}
	if cfg.EnablePin {
		pairs[4][1] = "YES"
	}
	pairs = append(pairs, cfg.ExtraPairs...)

	// 转为 C 字符串数组，最多 6 对
	cArr := make([]*C.char, 0, 12)
	alloc := make([]*C.char, 0, 12)
	for _, kv := range pairs {
		if kv[0] == "" || kv[1] == "" {
			continue
		}
		ck := C.CString(kv[0])
		cv := C.CString(kv[1])
		alloc = append(alloc, ck, cv)
		cArr = append(cArr, ck, cv)
	}
	defer func() {
		for _, p := range alloc {
			C.free(unsafe.Pointer(p))
		}
	}()

	cpath := C.CString(onnxPath)
	defer C.free(unsafe.Pointer(cpath))
	var ptrArr unsafe.Pointer
	if len(cArr) > 0 {
		ptrArr = unsafe.Pointer(&cArr[0])
	}
	var errBuf [1024]C.char
	cm := C.ov_e_compile_width(cpath, C.int(width), C.int(cfg.MaxBatch),
		(**C.char)(ptrArr), C.int(len(cArr)/2), &errBuf[0], C.int(len(errBuf)))
	if cm == nil {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return &WidthModel{ptr: cm}, nil
}

func (m *WidthModel) Close() {
	if m != nil && m.ptr != nil {
		C.ov_e_free_compiled(m.ptr)
		m.ptr = nil
	}
}

// InferSlot 绑定单个独立 ov_infer_request_t，不可并发重入；放入池后即可多流并行。
type InferSlot struct {
	req unsafe.Pointer
}

func (m *WidthModel) NewSlot() (*InferSlot, error) {
	var errBuf [512]C.char
	r := C.ov_e_new_req(m.ptr, &errBuf[0], C.int(len(errBuf)))
	if r == nil {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return &InferSlot{req: r}, nil
}

func (s *InferSlot) Close() {
	if s != nil && s.req != nil {
		C.ov_e_free_req(s.req)
		s.req = nil
	}
}

// RunCompact 在独占的 InferSlot 上运行同步推理，返回紧凑 [prob, classIdx] 序列与 tSteps。
func (s *InferSlot) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	if s.req == nil {
		return nil, 0, errors.New("ovbridge slot 已关闭")
	}
	if len(input) < n*3*48*w {
		return nil, 0, fmt.Errorf("输入长度不足 %d < %d", len(input), n*3*48*w)
	}
	var outBuf *C.float
	var tSteps, outLen C.int
	var errBuf [512]C.char
	rc := C.ov_e_run_compact(s.req, (*C.float)(unsafe.Pointer(&input[0])),
		C.int(n), C.int(w), &outBuf, &tSteps, &outLen, &errBuf[0], C.int(len(errBuf)))
	if rc != 0 {
		return nil, 0, errors.New(C.GoString(&errBuf[0]))
	}
	defer C.ov_e_free_buf(unsafe.Pointer(outBuf))
	nOut := int(outLen)
	out := make([]float32, nOut)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(outBuf)), nOut))
	return out, int(tSteps), nil
}

func itoaStr(v int) string {
	return fmt.Sprintf("%d", v)
}
