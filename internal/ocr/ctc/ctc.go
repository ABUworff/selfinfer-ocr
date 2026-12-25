// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
// Package ctc implements deterministic Connectionist Temporal Classification
// decoding and CTC-column to geometry mapping from first principles.
package ctc

import (
	"errors"
	"math"
)

// Result is a greedy CTC decoding of one text-line crop.
// Columns[i] and Probs[i] correspond to rune i in Chars, enabling position
// reconstruction without a second model call.
type Result struct {
	Text     string
	Chars    []string
	Columns  []int
	Probs    []float64
	MeanProb float64
	MinProb  float64
}

// Softmax converts one logit vector to probabilities with max-shift stability.
func Softmax(logits []float64) []float64 {
	out := make([]float64, len(logits))
	if len(logits) == 0 {
		return out
	}
	maxLogit := logits[0]
	for _, v := range logits[1:] {
		if v > maxLogit {
			maxLogit = v
		}
	}
	var sum float64
	for i, v := range logits {
		out[i] = math.Exp(v - maxLogit)
		sum += out[i]
	}
	if sum == 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
		// Degenerate row: uniform distribution avoids NaN propagation.
		u := 1.0 / float64(len(logits))
		for i := range out {
			out[i] = u
		}
		return out
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

// GreedyDecode performs standard best-path CTC decoding on per-timestep class
// probabilities. classes[0] must be the CTC blank symbol.
//
// Consecutive duplicate class IDs collapse BEFORE blank removal (so class a,
// blank, class a decodes to two 'a' characters). Each emitted character keeps
// the timestep column where its winning probability occurs.
func GreedyDecode(probs [][]float64, classes []string) (Result, error) {
	if len(classes) == 0 {
		return Result{}, errors.New("ctc: classes must not be empty")
	}
	if len(probs) == 0 {
		return Result{MinProb: 0}, nil
	}
	res := Result{MinProb: math.MaxFloat64}
	var sumProb float64
	prevClass := -1
	for t, row := range probs {
		if len(row) != len(classes) {
			return Result{}, errors.New("ctc: timestep probability width does not match classes")
		}
		best := 0
		bestP := row[0]
		for c := 1; c < len(row); c++ {
			if row[c] > bestP {
				best, bestP = c, row[c]
			}
		}
		if best != prevClass && best != 0 {
			res.Chars = append(res.Chars, classes[best])
			res.Columns = append(res.Columns, t)
			res.Probs = append(res.Probs, bestP)
			sumProb += bestP
			if bestP < res.MinProb {
				res.MinProb = bestP
			}
		}
		prevClass = best
	}
	res.Text = joinStrings(res.Chars)
	if len(res.Probs) == 0 {
		res.MinProb = 0
		return res, nil
	}
	res.MeanProb = sumProb / float64(len(res.Probs))
	return res, nil
}

func joinStrings(parts []string) string {
	n := 0
	for _, s := range parts {
		n += len(s)
	}
	b := make([]byte, 0, n)
	for _, s := range parts {
		b = append(b, s...)
	}
	return string(b)
}
