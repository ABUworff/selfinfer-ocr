//go:build ocr

package pipeline

import (
	"fmt"
	"math"

	"selfinfer-ocr/internal/ocr/ctc"
	"selfinfer-ocr/internal/ocr/imgproc"
	"selfinfer-ocr/internal/ocr/scheduler"
	"selfinfer-ocr/internal/pdfbridge"
)

// CompactRecRunner 自研紧凑输出 rec 引擎：返回每时间步 (prob, classIdx) 两 float32。
// 相比完整 [N,T,6625] softmax 概率，避免巨型概率矩阵拷贝与逐行分配。
type CompactRecRunner interface {
	RunCompact(input []float32, n, w int) (compact []float32, tSteps int, err error)
}

// DecodeCompactLine 与 ctc.GreedyDecode 等价的贪心 CTC 解码（输入已是 argmax 下标与概率）。
func DecodeCompactLine(compact []float32, tSteps int, classes []string) (ctc.Result, error) {
	res := ctc.Result{MinProb: math.MaxFloat64}
	if tSteps <= 0 || len(compact) < tSteps*2 {
		return res, fmt.Errorf("紧凑输出长度 %d 不足 tSteps=%d", len(compact), tSteps)
	}
	if len(classes) == 0 {
		return res, fmt.Errorf("ctc: classes must not be empty")
	}
	var sumProb float64
	prevClass := -1
	for t := 0; t < tSteps; t++ {
		p := float64(compact[2*t])
		best := int(compact[2*t+1] + 0.5)
		if best < 0 || best >= len(classes) {
			return res, fmt.Errorf("ctc: classIdx %d 越界", best)
		}
		if best != prevClass && best != 0 {
			res.Chars = append(res.Chars, classes[best])
			res.Columns = append(res.Columns, t)
			res.Probs = append(res.Probs, p)
			sumProb += p
			if p < res.MinProb {
				res.MinProb = p
			}
		}
		prevClass = best
	}
	res.Text = joinStringsCompact(res.Chars)
	if len(res.Probs) == 0 {
		res.MinProb = 0
		return res, nil
	}
	res.MeanProb = sumProb / float64(len(res.Probs))
	return res, nil
}

func joinStringsCompact(parts []string) string {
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

// FillCompactFromProbs 从完整 softmax 概率矩阵提取每行 argmax（与 GreedyDecode 语义完全一致）。
func FillCompactFromProbs(out []float32, tSteps, classCount int) []float32 {
	rows := 0
	if tSteps > 0 {
		rows = (len(out) / (tSteps * classCount)) * tSteps
	}
	compact := make([]float32, rows*2)
	for r := 0; r < rows; r++ {
		base := r * classCount
		best := 0
		bestP := out[base]
		for c := 1; c < classCount; c++ {
			if out[base+c] > bestP {
				best, bestP = c, out[base+c]
			}
		}
		compact[2*r] = bestP
		compact[2*r+1] = float32(best)
	}
	return compact
}

func fillDecodedFromCTC(crop lineCrop, tSteps, bw int, dec ctc.Result, scoreThresh float64) (decoded, bool) {
	text := normalizeText(dec.Text)
	if text == "" || dec.MeanProb < scoreThresh {
		return decoded{}, false
	}
	colEff := int(float64(tSteps) * float64(crop.natW) / float64(bw))
	if colEff < 1 {
		colEff = 1
	}
	if colEff > tSteps {
		colEff = tSteps
	}
	quads := ctc.CharBoxes(dec, colEff, crop.quad)
	charBoxes := make([]CharBox, 0, len(quads))
	uChars := make([]uChar, 0, len(quads))
	for ci, q := range quads {
		if ci >= len(dec.Chars) {
			break
		}
		cb := CharBox{Char: dec.Chars[ci], BBox: quadToBBox(q, 1, 1), Prob: dec.Probs[ci]}
		charBoxes = append(charBoxes, cb)
		uSeg := (float64(dec.Columns[ci]) + 0.5) / float64(colEff)
		if uSeg < 0 {
			uSeg = 0
		}
		if uSeg > 1 {
			uSeg = 1
		}
		uChars = append(uChars, uChar{
			ch: cb.Char, prob: cb.Prob, seg: crop.segIndex,
			u: crop.u0 + uSeg*(crop.u1-crop.u0), box: cb,
		})
	}
	return decoded{text: text, score: dec.MeanProb, chars: charBoxes, uChars: uChars}, true
}

// RecBatchData 是一批已按宽度桶打包好的 rec 输入，供基准与校准器复用。
type RecBatchData struct {
	Input []float32
	N     int
	Width int
}

// CollectRecBatches 对给定页执行渲染+检测+裁片（不跑 rec），返回按宽度桶调度的 rec 批次
// 以及全部行裁片列表（批次 Indices 引用该列表下标）。
func makeBatchInput(indices []int, bw int, crops []lineCrop) []float32 {
	input := make([]float32, len(indices)*3*recHeight*bw)
	for k, idx := range indices {
		copy(input[k*3*recHeight*bw:], imgproc.ToNCHW(crops[idx].crop, bw, recHeight, true))
	}
	return input
}

func (r *Runtime) CollectRecBatches(doc *pdfbridge.Document, pageIndices []int, dpi, maxBatch int) ([]RecBatchData, []lineCrop, error) {
	if maxBatch <= 0 {
		maxBatch = r.RecBatch
	}
	if maxBatch <= 0 {
		maxBatch = 64
	}
	var allCrops []lineCrop
	for _, pi := range pageIndices {
		st, err := r.renderAndDetect(doc, pi, dpi)
		if err != nil {
			return nil, nil, err
		}
		crops, _, _, _ := r.segmentCrops(st, 0)
		allCrops = append(allCrops, crops...)
	}
	natWidths := make([]int, len(allCrops))
	for i, c := range allCrops {
		natWidths[i] = c.natW
	}
	plan, err := scheduler.PlanBatchesWithBudget(natWidths, recBuckets, maxBatch, r.RecTokenBudget)
	if err != nil {
		return nil, nil, err
	}
	batches := make([]RecBatchData, 0, len(plan.Batches))
	for _, b := range plan.Batches {
		bw := b.Width
		n := len(b.Indices)
		input := make([]float32, n*3*recHeight*bw)
		for k, idx := range b.Indices {
			copy(input[k*3*recHeight*bw:], imgproc.ToNCHW(allCrops[idx].crop, bw, recHeight, true))
		}
		batches = append(batches, RecBatchData{Input: input, N: n, Width: bw})
	}
	return batches, allCrops, nil
}
