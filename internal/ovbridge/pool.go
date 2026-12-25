//go:build ocr && cgo

package ovbridge

import (
	"fmt"
	"sync"
)

// Pool 管理多宽度桶的 OpenVINO 编译产物与 InferSlot 池，支持外部 goroutine 并发调用 RunCompact。
// 通过全局信号量限制总在途推理数，避免跨宽度并发导致 CPU 线程超订。
type Pool struct {
	onnxPath   string
	cfg        CompileConfig
	conc       int
	sem        chan struct{}
	mu         sync.Mutex
	models     map[int]*WidthModel
	pools      map[int]chan *InferSlot
	closed     bool
}

// NewPool 预编译给定宽度桶列表，并为每个宽度建立 slotsPerModel 个独立推理槽。
func NewPool(onnxPath string, widths []int, cfg CompileConfig, conc int) (*Pool, error) {
	if conc <= 0 {
		conc = 4
	}
	p := &Pool{
		onnxPath: onnxPath, cfg: cfg, conc: conc,
		sem: make(chan struct{}, conc),
		models: make(map[int]*WidthModel), pools: make(map[int]chan *InferSlot),
	}
	for _, w := range widths {
		if _, err := p.ensureModel(w); err != nil {
			p.Close()
			return nil, err
		}
	}
	return p, nil
}

func (p *Pool) ensureModel(w int) (*WidthModel, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, fmt.Errorf("ovbridge Pool 已关闭")
	}
	if m, ok := p.models[w]; ok {
		return m, nil
	}
	m, err := CompileWidth(p.onnxPath, w, p.cfg)
	if err != nil {
		return nil, err
	}
	slots := make(chan *InferSlot, p.conc)
	for i := 0; i < p.conc; i++ {
		s, err := m.NewSlot()
		if err != nil {
			m.Close()
			for i := 0; i < len(slots); i++ {
				(<-slots).Close()
			}
			return nil, err
		}
		slots <- s
	}
	p.models[w] = m
	p.pools[w] = slots
	return m, nil
}

// Parallelism 返回建议的外部批并发度（供 pipeline 并发提交批次）。
func (p *Pool) Parallelism() int { return p.conc }

// RunCompact 从对应宽度池取一个空闲槽执行同步推理，用完归还。
func (p *Pool) RunCompact(input []float32, n, w int) ([]float32, int, error) {
	p.sem <- struct{}{}
	defer func() { <-p.sem }()
	if _, err := p.ensureModel(w); err != nil {
		return nil, 0, err
	}
	p.mu.Lock()
	pool := p.pools[w]
	p.mu.Unlock()
	s := <-pool
	out, tSteps, err := s.RunCompact(input, n, w)
	pool <- s
	return out, tSteps, err
}

// Close 释放所有推理槽与编译模型。
func (p *Pool) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil
	}
	p.closed = true
	for w, ch := range p.pools {
		close(ch)
		for s := range ch {
			s.Close()
		}
		p.models[w].Close()
	}
	return nil
}
