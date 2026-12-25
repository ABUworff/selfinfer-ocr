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
func PlanBatches(naturalWidths []int, buckets []int, maxBatchSize int) (Plan, error) {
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
		for start := 0; start < len(g); start += maxBatchSize {
			end := minInt(start+maxBatchSize, len(g))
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
