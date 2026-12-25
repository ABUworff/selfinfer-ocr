//go:build ocr && cgo

// Package selfinfer 是纯自研轻量推理引擎（C++ AVX-VNNI int8 / AVX2 FP32 内核 + 线程亲和池）。
// 运行时读取离线导出的 .wbin/.wgraph，不加载 onnxruntime.dll。
package selfinfer

/*
#cgo CXXFLAGS: -O3
#cgo LDFLAGS: -static -lstdc++
#include <stdlib.h>
#include <stdint.h>
#include "engine.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

type Topology struct {
	LogicalCount int   `json:"logicalCount"`
	PCoreCount   int   `json:"pCoreCount"`
	ECoreCount   int   `json:"eCoreCount"`
	HasAVX2      bool  `json:"hasAvx2"`
	HasAVXVNni   bool  `json:"hasAvxvnni"`
	PCoreMain    []int `json:"pCoreMain"`    // 每个 P-Core 物理核的主逻辑 CPU（如 0,2,4..14）
	PCoreSMT     []int `json:"pCoreSmt"`     // 全部 P-Core 逻辑 CPU（0..15）
	ECoreLogical []int `json:"eCoreLogical"` // 全部 E-Core 逻辑 CPU（16..31）
}

func DetectTopology() Topology {
	need := int(C.si_cpu_info(nil, 0))
	if need < 0 {
		need = -need
	}
	buf := make([]C.int, need)
	n := int(C.si_cpu_info(&buf[0], C.int(len(buf))))
	if n < 0 {
		return Topology{}
	}
	vals := make([]int, n)
	for i := 0; i < n; i++ {
		vals[i] = int(buf[i])
	}
	t := Topology{
		LogicalCount: vals[0], PCoreCount: vals[1], ECoreCount: vals[2],
		HasAVX2: vals[3] != 0, HasAVXVNni: vals[4] != 0,
	}
	p, smt, e := vals[1], 0, vals[2]
	smt = p * 2 // 仅当每个 P-Core 超线程数相同时成立；长度按总长度反推更稳
	totalTail := n - 5
	smt = totalTail - p - e
	if p >= 0 && smt >= 0 && e >= 0 && p+smt+e <= totalTail {
		t.PCoreMain = vals[5 : 5+p]
		t.PCoreSMT = vals[5+p : 5+p+smt]
		t.ECoreLogical = vals[5+p+smt : 5+p+smt+e]
	}
	return t
}

type Engine struct {
	mu   sync.Mutex
	ptr  unsafe.Pointer
	qm   int
	om   int
}

func NewEngine(wbinPath, graphPath string, threads int, cpuIds []int, quantMode, outputMode int) (*Engine, error) {
	cw := C.CString(wbinPath)
	cg := C.CString(graphPath)
	defer C.free(unsafe.Pointer(cw))
	defer C.free(unsafe.Pointer(cg))
	var cp *C.int
	if len(cpuIds) > 0 {
		arr := make([]C.int, len(cpuIds))
		for i, v := range cpuIds {
			arr[i] = C.int(v)
		}
		cp = &arr[0]
	}
	var errBuf [512]C.char
	p := C.si_create(cw, cg, C.int(threads), cp, C.int(len(cpuIds)), C.int(quantMode), C.int(outputMode), &errBuf[0], C.int(len(errBuf)))
	if p == nil {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return &Engine{ptr: p, qm: quantMode, om: outputMode}, nil
}

func (e *Engine) SetAffinity(cpuIds []int) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	var cp *C.int
	if len(cpuIds) > 0 {
		arr := make([]C.int, len(cpuIds))
		for i, v := range cpuIds {
			arr[i] = C.int(v)
		}
		cp = &arr[0]
	}
	var errBuf [512]C.char
	if C.si_set_affinity(e.ptr, cp, C.int(len(cpuIds)), &errBuf[0], C.int(len(errBuf))) != 0 {
		return errors.New(C.GoString(&errBuf[0]))
	}
	return nil
}

// Run 输入 NCHW float32，返回输出 float32 与形状。
func (e *Engine) Run(input []float32, n, c, h, w int) ([]float32, []int64, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr == nil {
		return nil, nil, errors.New("引擎已关闭")
	}
	if len(input) < n*c*h*w {
		return nil, nil, fmt.Errorf("输入长度 %d 不足 %d", len(input), n*c*h*w)
	}
	var outPtr *C.float
	var outShape [8]C.int64_t
	var errBuf [512]C.char
	cnt := int(C.si_run(e.ptr, (*C.float)(unsafe.Pointer(&input[0])),
		C.int(n), C.int(c), C.int(h), C.int(w),
		&outPtr, &outShape[0], C.int(len(outShape)), &errBuf[0], C.int(len(errBuf))))
	if cnt <= 0 || outPtr == nil {
		return nil, nil, errors.New(C.GoString(&errBuf[0]))
	}
	defer C.si_free_output(outPtr)
	dims := make([]int64, 0, 3)
	for i := 0; i < 8; i++ {
		d := int64(outShape[i])
		if d <= 0 {
			break
		}
		dims = append(dims, d)
	}
	// 计算元素总数
	total := 1
	for _, d := range dims {
		total *= int(d)
	}
	if total != cnt {
		return nil, nil, fmt.Errorf("返回元素数 %d 与形状 %v 不一致", cnt, dims)
	}
	out := make([]float32, cnt)
	copy(out, unsafe.Slice((*float32)(unsafe.Pointer(outPtr)), cnt))
	return out, dims, nil
}

func (e *Engine) Close() {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.si_destroy(e.ptr)
		e.ptr = nil
	}
}

// RunCompact 实现 pipeline.CompactRecRunner 接口（outputMode 需为 2）。
func (e *Engine) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	out, dims, err := e.Run(input, n, 3, 48, w)
	if err != nil {
		return nil, 0, err
	}
	if len(dims) != 3 || dims[2] != 2 || int(dims[0]) != n {
		return nil, 0, fmt.Errorf("自研紧凑输出形状异常：%v（期望 [%d,T,2]）", dims, n)
	}
	return out, int(dims[1]), nil
}

func BenchGEMM(m, k, n, threads int, cpuIds []int, quantMode, iters int) (ms, gflops float64, err error) {
	arr := make([]C.int, len(cpuIds))
	for i, v := range cpuIds {
		arr[i] = C.int(v)
	}
	var cp *C.int
	if len(arr) > 0 {
		cp = &arr[0]
	}
	var msC, gfC C.double
	var errBuf [512]C.char
	rc := C.si_bench_gemm(C.int(m), C.int(k), C.int(n), C.int(threads), cp, C.int(len(cpuIds)),
		C.int(quantMode), C.int(iters), &msC, &gfC, &errBuf[0], C.int(len(errBuf)))
	if rc != 0 {
		return 0, 0, errors.New(C.GoString(&errBuf[0]))
	}
	return float64(msC), float64(gfC), nil
}
