//go:build ocr

// Package selfrec 封装自研推理引擎（internal/selfinfer）的多实例并发池。
//
// 自研引擎在 C++ 侧用每个 Engine 实例自己的 runMu 串行化调用，
// 因此“批级并行”只能靠多个引擎实例实现；同一 .wbin/.wgraph 的权重由引擎全局缓存共享，
// 多实例不重复占用权重内存，只有激活缓冲与线程池是每实例一份。
package selfrec

import (
	"fmt"

	"selfinfer-ocr/internal/selfinfer"
)

// Config 描述自研 rec 引擎实例的构建参数。
type Config struct {
	WBin           string  // .wbin 权重路径
	WGraph         string  // .wgraph 图路径
	QuantMode      int     // 0=int8 VNNI，1=FP32 AVX2
	OutputMode     int     // 2=每步 (prob,classIdx) 紧凑输出
	Threads        int     // 每实例线程数；<=0 时取该实例分到的 CPU 数
	CPUIds         []int   // 可用物理核；多实例时按顺序切分给各实例
	ExplicitCPUIds [][]int // 可选：每实例显式逻辑核列表（支持 SMT 组合与重叠核测试）
}

// Pool 持有多个自研引擎实例，把并发调用分配到空闲实例上。
// 实现了 pipeline.CompactRecRunner 与 pipeline.PoolCompactRecRunner 接口。
type Pool struct {
	engines []*selfinfer.Engine
	idle    chan *selfinfer.Engine
}

// NewPool 构建 instances 个引擎实例；instances <= 1 时等价于单实例（顺序提交）。
func NewPool(cfg Config, instances int) (*Pool, error) {
	if len(cfg.ExplicitCPUIds) > 0 {
		// Explicit per-instance CPU lists: caller controls exact instance count, overlap and SMT grouping.
		instances = len(cfg.ExplicitCPUIds)
	}
	if instances <= 0 {
		instances = 1
	}
	if cfg.WBin == "" || cfg.WGraph == "" {
		return nil, fmt.Errorf("selfrec: 需要 .wbin 与 .wgraph 路径")
	}
	if len(cfg.CPUIds) == 0 && len(cfg.ExplicitCPUIds) == 0 {
		return nil, fmt.Errorf("selfrec: 需要 CPU 列表（物理核）")
	}
	if len(cfg.ExplicitCPUIds) == 0 && instances > len(cfg.CPUIds) {
		instances = len(cfg.CPUIds)
	}
	if instances > 32 {
		instances = 32
	}
	p := &Pool{
		engines: make([]*selfinfer.Engine, 0, instances),
		idle:    make(chan *selfinfer.Engine, instances),
	}
	for i := 0; i < instances; i++ {
		var ids []int
		if len(cfg.ExplicitCPUIds) > 0 {
			ids = append([]int(nil), cfg.ExplicitCPUIds[i]...)
		} else {
			ids = splitCPU(cfg.CPUIds, instances, i)
		}
		if len(ids) == 0 {
			p.Close()
			return nil, fmt.Errorf("selfrec: instance %d has empty CPU list", i+1)
		}
		threads := cfg.Threads
		if threads <= 0 {
			threads = len(ids)
		}
		if threads < 1 {
			threads = 1
		}
		eng, err := selfinfer.NewEngine(cfg.WBin, cfg.WGraph, threads, ids, cfg.QuantMode, cfg.OutputMode)
		if err != nil {
			p.Close()
			return nil, fmt.Errorf("selfrec: 创建引擎实例 %d/%d 失败：%w", i+1, instances, err)
		}
		p.engines = append(p.engines, eng)
		p.idle <- eng
	}
	return p, nil
}

// RunCompact 取一个空闲实例执行紧凑 rec 前向；输出为每时间步 (prob, classIdx) 两个 float32。
func (p *Pool) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	eng := <-p.idle
	defer func() { p.idle <- eng }()
	return eng.RunCompact(input, n, w)
}

// Parallelism 返回可并发执行的最大批数（= 实例数）。
func (p *Pool) Parallelism() int { return len(p.engines) }

// Instances 返回实例数。
func (p *Pool) Instances() int { return len(p.engines) }

// Close 关闭全部引擎实例。
func (p *Pool) Close() {
	for _, eng := range p.engines {
		if eng != nil {
			eng.Close()
		}
	}
	p.engines = nil
}

// splitCPU 把 CPU 列表切成 parts 份连续块，第 idx 份给第 idx 个实例。
// 连续切分保证同一物理核的两个超线程尽量落在同一个实例内，减少跨实例抢占。
func splitCPU(ids []int, parts, idx int) []int {
	if parts <= 1 || idx < 0 {
		return append([]int(nil), ids...)
	}
	if idx >= parts {
		idx = parts - 1
	}
	per := len(ids) / parts
	rem := len(ids) % parts
	start := idx * per
	if idx < rem {
		start += idx
	} else {
		start += rem
	}
	n := per
	if idx < rem {
		n++
	}
	if n < 1 {
		n = 1
	}
	if start >= len(ids) {
		// 理论不可达（NewPool 已把实例数收敛到核数），保底返回最后一个核。
		return []int{ids[len(ids)-1]}
	}
	if start+n > len(ids) {
		n = len(ids) - start
	}
	if n < 1 {
		n = 1
	}
	return append([]int(nil), ids[start:start+n]...)
}
