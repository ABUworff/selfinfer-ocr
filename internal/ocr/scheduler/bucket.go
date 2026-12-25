// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
// Package scheduler plans deterministic, fixed-shape inference batches so OCR
// recognition avoids both giant padding waste and per-call dynamic tensor shapes.
package scheduler

import (
	"errors"
	"sort"
)

// Batch is one inference tensor batch of shape [N, 3, Height, Width].
// Indices refer to positions in the caller's original naturalWidths slice.
type Batch struct {
	Width   int
	Indices []int
}

// Plan is the result of width-bucket scheduling.
type Plan struct {
	Batches         []Batch
	OverflowIndices []int // natural width exceeds max bucket; caller segments these lines
}

// PlanBatches assigns each naturalWidth to the smallest bucket >= naturalWidth,
// sorts items inside each bucket by naturalWidth so neighboring aspect ratios
// stay together, and chunks into batches of at most maxBatchSize.
//
// 等价于 PlanBatchesWithBudget(..., tokenBudget=0)，即不限制单批 token 数。
func PlanBatches(naturalWidths []int, buckets []int, maxBatchSize int) (Plan, error) {
	return PlanBatchesWithBudget(naturalWidths, buckets, maxBatchSize, 0)
}

// PlanBatchesWithBudget 在 PlanBatches 的基础上追加“单批 token 上限”。
//
// token 定义为 N*W（批内行数 × 批宽度），它与 rec 模型最大中间张量成正比：
// 该张量形如 [N, 64, 24, W/2]（fp32），字节数 = N*W*3072，
// 因此限制 token 数即限制中间张量体积，使其可驻留 L3 而非反复走 DRAM。
//
// tokenBudget <= 0 表示不限制，输出与 PlanBatches 逐字段完全一致。
// tokenBudget > 0 时，每个宽度桶 W 的批内行数上限为 max(1, tokenBudget/W)，
// 再与 maxBatchSize 取较小者。当 W > tokenBudget 时单行即已超预算，
// 此时退化为每批 1 行（预算无法再细分），桶内顺序与切分点保持确定。
func PlanBatchesWithBudget(naturalWidths []int, buckets []int, maxBatchSize int, tokenBudget int) (Plan, error) {
	if maxBatchSize <= 0 {
		return Plan{}, errors.New("scheduler: maxBatchSize must be positive")
	}
	if len(buckets) == 0 {
		return Plan{}, errors.New("scheduler: at least one width bucket is required")
	}
	ws := append([]int(nil), buckets...)
	sort.Ints(ws)
	clean := ws[:0]
	for _, w := range ws {
		if w <= 0 {
			return Plan{}, errors.New("scheduler: bucket widths must be positive")
		}
		if len(clean) == 0 || clean[len(clean)-1] != w {
			clean = append(clean, w)
		}
	}

	type item struct{ idx, nat int }
	groups := make([][]item, len(clean))
	var out Plan
	for i, nw := range naturalWidths {
		if nw <= 0 {
			return Plan{}, errors.New("scheduler: natural widths must be positive")
		}
		b := sort.SearchInts(clean, nw)
		if b == len(clean) {
			out.OverflowIndices = append(out.OverflowIndices, i)
			continue
		}
		groups[b] = append(groups[b], item{idx: i, nat: nw})
	}
	for b := range groups {
		g := groups[b]
		sort.SliceStable(g, func(i, j int) bool { return g[i].nat < g[j].nat })
		limit := maxBatchSize
		if tokenBudget > 0 {
			if n := tokenBudget / clean[b]; n < limit {
				limit = n
			}
			if limit < 1 {
				limit = 1
			}
		}
		for start := 0; start < len(g); start += limit {
			end := minInt(start+limit, len(g))
			ids := make([]int, 0, end-start)
			for _, it := range g[start:end] {
				ids = append(ids, it.idx)
			}
			out.Batches = append(out.Batches, Batch{Width: clean[b], Indices: ids})
		}
	}
	return out, nil
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
