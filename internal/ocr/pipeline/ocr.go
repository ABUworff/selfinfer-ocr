//go:build ocr

package pipeline

import (
	"fmt"
	"image"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"

	"selfinfer-ocr/internal/ocr/ctc"
	"selfinfer-ocr/internal/ocr/geom"
	"selfinfer-ocr/internal/ocr/imgproc"
	"selfinfer-ocr/internal/ocr/layout"
	"selfinfer-ocr/internal/ocr/scheduler"
	"selfinfer-ocr/internal/pdfbridge"
)

type CharBox struct {
	Char string     `json:"char"`
	BBox [4]float64 `json:"bbox"` // PDF point, top-left origin
	Prob float64    `json:"prob"`
}

type OCRLine struct {
	Text       string     `json:"text"`
	BBox       [4]float64 `json:"bbox"` // PDF point, top-left origin
	Score      float64    `json:"score"`
	Chars      []CharBox  `json:"chars"`
	SourceType string     `json:"sourceType"`
}

type Timing struct {
	RenderMs float64 `json:"renderMs"`
	DetMs    float64 `json:"detMs"`
	ClsMs    float64 `json:"clsMs"`
	RecMs    float64 `json:"recMs"`
	WallMs   float64 `json:"wallMs"`
}

type PageResult struct {
	Page           int       `json:"page"` // 1-based
	DPI            int       `json:"dpi"`
	WidthPt        float64   `json:"widthPt"`
	HeightPt       float64   `json:"heightPt"`
	Lines          []OCRLine `json:"lines"`
	CharBoxCount   int       `json:"charBoxCount"`
	Timing         Timing    `json:"timing"`
	OverflowLines  int       `json:"overflowLines"`  // 分段后仍被挤压/截断的行数（0 表示无内容丢失）
	SegmentedLines int       `json:"segmentedLines"` // 经重叠滑窗分段的超宽行数
	MaxNatW        int       `json:"maxNatW"`
}

type OCRPageOptions struct {
	DPI       int
	TextScore float64
	MaxLines  int
}

type lineCrop struct {
	quad      geom.Quad // pixel coords, top-left origin
	crop      *image.RGBA
	natW      int     // 本分段自然宽度（48px 高纵横比）
	natFull   int     // 整行自然宽度
	u0, u1    float64 // 本分段在整行 [0,1] 区间内的位置
	segmented bool
	lineGroup int // 同一检测框分段共享，解码后合并回一整行
	segIndex  int
}

type pageStage struct {
	pageIndex int
	dpi       int
	rgba      *image.RGBA
	pxW, pxH  int
	ptPerPxX  float64
	ptPerPxY  float64
	pageW     float64
	pageH     float64
	boxes     []imgproc.DetBox
	renderMs  float64
	detMs     float64
}

const (
	recHeight      = 48
	recMaxBucket   = 640
	recMaxSegNat   = 560 // 单段自然宽度上限，低于 recMaxBucket 避免横向挤压
	recSegOverlap  = 80  // 相邻分段重叠自然宽度，防止切字导致首尾字符丢失
	recMaxSegments = 16
)

var recBuckets = []int{128, 192, 256, 320, 480, 640}

type lineSpan struct {
	u0, u1   float64
	natW     int
	overflow bool // 超上限发生挤压或截断
}

// planLineSegments 将自然宽度超过单段上限的行切为带重叠的滑窗，
// 保证 [0,1] 完整覆盖且每段 ow 不超过 recMaxBucket。
func planLineSegments(natW int) []lineSpan {
	if natW <= recMaxSegNat {
		return []lineSpan{{u0: 0, u1: 1, natW: maxInt(natW, 8)}}
	}
	step := recMaxSegNat - recSegOverlap
	segments := int(math.Ceil(float64(natW-recSegOverlap) / float64(step)))
	if segments < 2 {
		segments = 2
	}
	overflow := segments > recMaxSegments
	if overflow {
		segments = recMaxSegments
	}
	out := make([]lineSpan, 0, segments)
	for s := 0; s < segments; s++ {
		startNat := s * step
		endNat := minInt(natW, startNat+recMaxSegNat)
		if s == segments-1 {
			endNat = natW
		}
		spanNat := endNat - startNat
		ow := maxInt(spanNat, 8)
		if ow > recMaxBucket {
			ow = recMaxBucket
			overflow = true
		}
		out = append(out, lineSpan{
			u0:   float64(startNat) / float64(natW),
			u1:   float64(endNat) / float64(natW),
			natW: ow, overflow: overflow,
		})
	}
	return out
}

type uChar struct {
	ch   string
	prob float64
	u    float64 // 整行归一化水平位置，用于重叠区去重
	seg  int     // 来源分段序号，只在跨分段重叠区去重
	box  CharBox
}

type decoded struct {
	text   string
	score  float64
	chars  []CharBox
	uChars []uChar
}

type pageWork struct {
	stage      *pageStage
	crops      []lineCrop
	overflow   int
	segmented  int
	maxNatW    int
	resultBase int // 在全局 crops 切片中的起始位置
}

// renderAndDetect 执行 PDFium 渲染 + DB 检测（PDFium 调用已由 pdfbridge 全局 mutex 串行化）。
func (r *Runtime) renderAndDetect(doc *pdfbridge.Document, pageIndex, dpi int) (*pageStage, error) {
	page, err := doc.Page(pageIndex)
	if err != nil {
		return nil, err
	}
	defer page.Close()
	tRender := time.Now()
	rgba, err := page.Render(dpi)
	if err != nil {
		return nil, err
	}
	renderMs := float64(time.Since(tRender).Microseconds()) / 1000.0
	pxW, pxH := rgba.Bounds().Dx(), rgba.Bounds().Dy()
	if pxW <= 0 || pxH <= 0 {
		return nil, fmt.Errorf("页面渲染尺寸无效")
	}
	tDet := time.Now()
	detImg, _, _ := imgproc.ScaleToMultiple32(rgba, r.DetLimit, r.DetMin)
	dw, dh := detImg.Bounds().Dx(), detImg.Bounds().Dy()
	detInput := imgproc.ToNCHW(detImg, dw, dh, false)
	detOut, detDims, err := r.Det.Run(detInput, []int64{1, 3, int64(dh), int64(dw)})
	if err != nil {
		return nil, fmt.Errorf("det 推理失败：%w", err)
	}
	if len(detDims) < 2 || len(detOut) < dw*dh {
		return nil, fmt.Errorf("det 输出形状异常：%v", detDims)
	}
	boxes := imgproc.DBPostProcess(detOut[:dw*dh], dw, dh, pxW, pxH, imgproc.DefaultDBOptions())
	detMs := float64(time.Since(tDet).Microseconds()) / 1000.0
	return &pageStage{
		pageIndex: pageIndex, dpi: dpi, rgba: rgba, pxW: pxW, pxH: pxH,
		ptPerPxX: page.Width / float64(pxW), ptPerPxY: page.Height / float64(pxH),
		pageW: page.Width, pageH: page.Height, boxes: boxes,
		renderMs: renderMs, detMs: detMs,
	}, nil
}

// segmentCrops 单应透视裁行 + 竖排旋转 + 超宽行带重叠滑窗分段。
func (r *Runtime) segmentCrops(st *pageStage, maxLines int) ([]lineCrop, int, int, int) {
	var crops []lineCrop
	overflow, segmented, maxNatW := 0, 0, 0
	for gi, dbox := range st.boxes {
		q := dbox.Quad
		w := dist(q[0], q[1])
		h := dist(q[1], q[2])
		if w < 4 || h < 4 {
			continue
		}
		if h/w >= 1.5 { // 竖排旋转 90°
			q = rotateQuad90(q)
			w, h = h, w
		}
		natW := int(math.Ceil(recHeight * w / h))
		if natW < 8 {
			natW = 8
		}
		if natW > maxNatW {
			maxNatW = natW
		}
		if natW <= recMaxSegNat {
			crops = append(crops, lineCrop{
				quad: q, crop: imgproc.WarpQuad(st.rgba, q, natW, recHeight),
				natW: natW, natFull: natW, u0: 0, u1: 1,
				lineGroup: gi, segIndex: 0,
			})
			continue
		}
		segmented++
		spans := planLineSegments(natW)
		if spans[0].overflow {
			overflow++
		}
		hom := geom.UnitQuadTo(q)
		for s, sp := range spans {
			sq := geom.MapLocalQuad(hom, sp.u0, 0, sp.u1, 1)
			segW := dist(sq[0], sq[1])
			segH := dist(sq[1], sq[2])
			ow := int(math.Ceil(recHeight * segW / maxFloat(segH, 1)))
			if ow < 8 {
				ow = 8
			}
			if ow > recMaxBucket {
				ow = recMaxBucket
			}
			crops = append(crops, lineCrop{
				quad: sq, crop: imgproc.WarpQuad(st.rgba, sq, ow, recHeight),
				natW: ow, natFull: natW, u0: sp.u0, u1: sp.u1, segmented: true,
				lineGroup: gi, segIndex: s,
			})
		}
	}
	if maxLines > 0 && len(crops) > maxLines {
		crops = crops[:maxLines]
	}
	if os.Getenv("MYAGENT_OCR_DEBUG") != "" && len(crops) > 0 {
		fmt.Fprintf(os.Stderr, "[ocr-debug] boxes=%d crops=%d firstNatW=%d\n",
			len(st.boxes), len(crops), crops[0].natW)
	}
	return crops, overflow, segmented, maxNatW
}

// decodeCrops 执行按需方向分类 + 固定宽度桶 CTC 批推理，支持跨页大 batch 与批级并行。
func (r *Runtime) decodeCrops(crops []lineCrop, scoreThresh float64, useCls bool, parallel int) ([]decoded, float64, float64, error) {
	results := make([]decoded, len(crops))
	if len(crops) == 0 {
		return results, 0, 0, nil
	}
	tCls := time.Now()
	if useCls {
		const clsW, clsH = 192, 48
		const clsBatch = 16
		clsJobs := make([][2]int, 0)
		for s := 0; s < len(crops); s += clsBatch {
			clsJobs = append(clsJobs, [2]int{s, minInt(s+clsBatch, len(crops))})
		}
		runParallel(len(clsJobs), parallel, func(i int) {
			s, e := clsJobs[i][0], clsJobs[i][1]
			n := e - s
			input := make([]float32, n*3*clsH*clsW)
			for i := s; i < e; i++ {
				copy(input[(i-s)*3*clsH*clsW:], imgproc.ToNCHW(crops[i].crop, clsW, clsH, true))
			}
			out, dims, err := r.Cls.Run(input, []int64{int64(n), 3, clsH, clsW})
			if err != nil || len(dims) < 2 || dims[1] < 2 || len(out) < n*2 {
				return
			}
			for i := s; i < e; i++ {
				a, b := float64(out[(i-s)*2]), float64(out[(i-s)*2+1])
				m := math.Max(a, b)
				if m <= 0 {
					continue
				}
				pa, pb := math.Exp(a-m), math.Exp(b-m)
				if pb/(pa+pb) > 0.9 {
					crops[i].crop = imgproc.Rotate180(crops[i].crop)
				}
			}
		})
	}
	clsMs := float64(time.Since(tCls).Microseconds()) / 1000.0

	tRec := time.Now()
	natWidths := make([]int, len(crops))
	for i, c := range crops {
		natWidths[i] = c.natW
	}
	maxBatch := r.RecBatch
	if maxBatch <= 0 {
		maxBatch = 16
	}
	// RecTokenBudget>0 时限制单批 token 数（N*W），把 rec 中间张量压到可驻留 L3 的体积；
	// 未设置（0）时计划与改造前完全一致。
	plan, err := scheduler.PlanBatchesWithBudget(natWidths, recBuckets, maxBatch, r.RecTokenBudget)
	if err != nil {
		return nil, clsMs, 0, fmt.Errorf("rec 调度失败：%w", err)
	}

	// Optional batch scheduling order override (default unset = original bucket-ascending order).
	// Results are written back to results[idx] per original crop index, so batch order does not
	// change per-line recognition results.
	switch strings.ToLower(strings.TrimSpace(os.Getenv("MYAGENT_REC_ORDER"))) {
	case "lpt":
		sort.SliceStable(plan.Batches, func(i, j int) bool {
			ti := len(plan.Batches[i].Indices) * plan.Batches[i].Width
			tj := len(plan.Batches[j].Indices) * plan.Batches[j].Width
			if ti != tj {
				return ti > tj
			}
			return plan.Batches[i].Width > plan.Batches[j].Width
		})
	case "lpt_asc":
		sort.SliceStable(plan.Batches, func(i, j int) bool {
			ti := len(plan.Batches[i].Indices) * plan.Batches[i].Width
			tj := len(plan.Batches[j].Indices) * plan.Batches[j].Width
			if ti != tj {
				return ti < tj
			}
			return plan.Batches[i].Width < plan.Batches[j].Width
		})
	case "wdesc":
		sort.SliceStable(plan.Batches, func(i, j int) bool {
			if plan.Batches[i].Width != plan.Batches[j].Width {
				return plan.Batches[i].Width > plan.Batches[j].Width
			}
			return len(plan.Batches[i].Indices) > len(plan.Batches[j].Indices)
		})
	}
	classCount := len(r.Classes)
	if r.PoolRec != nil {
		par := r.PoolRec.Parallelism()
		if par < 1 {
			par = 1
		}
		var errMu sync.Mutex
		var firstErr error
		runParallel(len(plan.Batches), par, func(bi int) {
			errMu.Lock()
			stopped := firstErr != nil
			errMu.Unlock()
			if stopped {
				return
			}
			batch := plan.Batches[bi]
			bw := batch.Width
			compact, tSteps, err := r.PoolRec.RunCompact(makeBatchInput(batch.Indices, bw, crops), len(batch.Indices), bw)
			if err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
				return
			}
			for k, idx := range batch.Indices {
				row := compact[k*tSteps*2 : (k+1)*tSteps*2]
				dec, err := DecodeCompactLine(row, tSteps, r.Classes)
				if err != nil {
					continue
				}
				if d, ok := fillDecodedFromCTC(crops[idx], tSteps, bw, dec, scoreThresh); ok {
					results[idx] = d
				}
			}
		})
		if firstErr != nil {
			return nil, clsMs, 0, firstErr
		}
		return results, clsMs, float64(time.Since(tRec).Microseconds()) / 1000.0, nil
	}
	if r.SelfRec != nil {
		// 自研引擎：单实例内部用 runMu 串行化调用，批级并行只能靠多实例。
		// r.SelfRec 若实现 PoolCompactRecRunner（多实例池），按其并发度并行提交批次；
		// 单实例（默认）时并发度=1，仍是顺序提交、遇错即停，与改造前一致。
		par := 1
		if pr, ok := r.SelfRec.(PoolCompactRecRunner); ok {
			par = pr.Parallelism()
			if par < 1 {
				par = 1
			}
		}
		var errMu sync.Mutex
		var firstErr error
		runParallel(len(plan.Batches), par, func(bi int) {
			errMu.Lock()
			stopped := firstErr != nil
			errMu.Unlock()
			if stopped {
				return
			}
			batch := plan.Batches[bi]
			bw := batch.Width
			compact, tSteps, err := r.SelfRec.RunCompact(makeBatchInput(batch.Indices, bw, crops), len(batch.Indices), bw)
			if err != nil {
				errMu.Lock()
				if firstErr == nil {
					firstErr = err
				}
				errMu.Unlock()
				return
			}
			for k, idx := range batch.Indices {
				row := compact[k*tSteps*2 : (k+1)*tSteps*2]
				dec, err := DecodeCompactLine(row, tSteps, r.Classes)
				if err != nil {
					continue
				}
				if d, ok := fillDecodedFromCTC(crops[idx], tSteps, bw, dec, scoreThresh); ok {
					results[idx] = d
				}
			}
		})
		if firstErr != nil {
			return nil, clsMs, 0, firstErr
		}
		return results, clsMs, float64(time.Since(tRec).Microseconds()) / 1000.0, nil
	}
	runParallel(len(plan.Batches), parallel, func(bi int) {
		batch := plan.Batches[bi]
		bw := batch.Width
		n := len(batch.Indices)
		input := make([]float32, n*3*recHeight*bw)
		for k, idx := range batch.Indices {
			copy(input[k*3*recHeight*bw:], imgproc.ToNCHW(crops[idx].crop, bw, recHeight, true))
		}
		sess := r.Rec
		if r.RecGPU != nil {
			useGPU := r.RecGPU2 != nil ||
				(len(plan.Batches) > 1 && float64(bi)/float64(len(plan.Batches)) < r.GPURatio)
			if useGPU {
				sess = r.RecGPU
				if r.RecGPU2 != nil && bi%2 == 1 {
					sess = r.RecGPU2
				}
			}
		}
		out, dims, err := sess.Run(input, []int64{int64(n), 3, recHeight, int64(bw)})
		if err != nil {
			return
		}
		if len(dims) != 3 || dims[2] != int64(classCount) || dims[1] <= 0 {
			return
		}
		tSteps := int(dims[1])
		for k, idx := range batch.Indices {
			probs := make([][]float64, tSteps)
			base := k * tSteps * classCount
			for t := 0; t < tSteps; t++ {
				row := make([]float64, classCount)
				for c := 0; c < classCount; c++ {
					row[c] = float64(out[base+t*classCount+c])
				}
				probs[t] = row
			}
			dec, err := r.DecodeLine(probs)
			if err != nil {
				continue
			}
			text := normalizeText(dec.Text)
			if text == "" || dec.MeanProb < scoreThresh {
				continue
			}
			colEff := int(float64(tSteps) * float64(crops[idx].natW) / float64(bw))
			if colEff < 1 {
				colEff = 1
			}
			if colEff > tSteps {
				colEff = tSteps
			}
			quads := ctc.CharBoxes(dec, colEff, crops[idx].quad)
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
					ch: cb.Char, prob: cb.Prob, seg: crops[idx].segIndex,
					u: crops[idx].u0 + uSeg*(crops[idx].u1-crops[idx].u0), box: cb,
				})
			}
			results[idx] = decoded{text: text, score: dec.MeanProb, chars: charBoxes, uChars: uChars}
		}
	})
	recMs := float64(time.Since(tRec).Microseconds()) / 1000.0
	return results, clsMs, recMs, nil
}

// assemblePage 将同一检测框的分段合并回整行，映射 PDF point 坐标并按切栏阅读顺序排列。
func (r *Runtime) assemblePage(st *pageStage, crops []lineCrop, dec []decoded,
	scoreThresh float64, overflow, segmented, maxNatW int, start time.Time) (*PageResult, error) {
	type mergedLine struct {
		text  string
		score float64
		chars []CharBox
		bbox  [4]float64
	}
	groupOrder := make([]int, 0, len(st.boxes))
	groupMap := map[int][]int{}
	for i, c := range crops {
		if _, ok := groupMap[c.lineGroup]; !ok {
			groupOrder = append(groupOrder, c.lineGroup)
		}
		groupMap[c.lineGroup] = append(groupMap[c.lineGroup], i)
	}
	lines := make([]layout.Line, 0, len(groupOrder))
	decByLine := make([]mergedLine, 0, len(groupOrder))
	for _, gid := range groupOrder {
		idxs := groupMap[gid]
		sort.SliceStable(idxs, func(a, b int) bool { return crops[idxs[a]].segIndex < crops[idxs[b]].segIndex })
		var fullText string
		var chars []CharBox
		var avgScore float64
		var bbox [4]float64
		first := true
		segmentedLine := crops[idxs[0]].segmented
		if !segmentedLine {
			var text strings.Builder
			for _, idx := range idxs {
				if dec[idx].text == "" {
					continue
				}
				if text.Len() > 0 {
					prevRunes, nextRunes := []rune(text.String()), []rune(dec[idx].text)
					if isASCIIWord(prevRunes[len(prevRunes)-1]) && isASCIIWord(nextRunes[0]) {
						text.WriteByte(' ')
					}
				}
				text.WriteString(dec[idx].text)
				for _, cb := range dec[idx].chars {
					cb.BBox = scaleBBox(cb.BBox, st.ptPerPxX, st.ptPerPxY)
					chars = append(chars, cb)
				}
				avgScore += dec[idx].score
				bb := quadToBBox(crops[idx].quad, st.ptPerPxX, st.ptPerPxY)
				if first {
					bbox = bb
					first = false
				} else {
					bbox = unionBBox(bbox, bb)
				}
			}
			fullText = normalizeText(text.String())
			if len(idxs) > 0 {
				avgScore /= float64(len(idxs))
			}
		} else {
			natFull := maxInt(crops[idxs[0]].natFull, 8)
			charU := float64(recHeight) / float64(natFull)
			trim := 0.35 * float64(recSegOverlap) / float64(natFull)
			var all []uChar
			for si, idx := range idxs {
				bb := quadToBBox(crops[idx].quad, st.ptPerPxX, st.ptPerPxY)
				if first {
					bbox = bb
					first = false
				} else {
					bbox = unionBBox(bbox, bb)
				}
				coreStart := crops[idx].u0
				if si > 0 {
					coreStart += trim
				}
				coreEnd := crops[idx].u1
				if si < len(idxs)-1 {
					coreEnd -= trim
				}
				for _, uc := range dec[idx].uChars {
					if uc.u >= coreStart && uc.u < coreEnd {
						uc.box.BBox = scaleBBox(uc.box.BBox, st.ptPerPxX, st.ptPerPxY)
						all = append(all, uc)
					}
				}
			}
			sort.SliceStable(all, func(a, b int) bool {
				if all[a].u != all[b].u {
					return all[a].u < all[b].u
				}
				return all[a].prob > all[b].prob
			})
			kept := make([]uChar, 0, len(all))
			for _, uc := range all {
				if len(kept) > 0 && kept[len(kept)-1].seg != uc.seg && uc.u-kept[len(kept)-1].u < 0.4*charU {
					if uc.prob > kept[len(kept)-1].prob {
						kept[len(kept)-1] = uc
					}
					continue
				}
				kept = append(kept, uc)
			}
			var text strings.Builder
			var probSum float64
			for i, uc := range kept {
				if i > 0 && len(kept[i-1].ch) > 0 && len(uc.ch) > 0 &&
					isASCIIWord([]rune(kept[i-1].ch)[0]) && isASCIIWord([]rune(uc.ch)[0]) &&
					uc.u-kept[i-1].u > 1.35*charU {
					text.WriteByte(' ')
				}
				text.WriteString(uc.ch)
				chars = append(chars, uc.box)
				probSum += uc.prob
			}
			fullText = normalizeText(text.String())
			if len(kept) > 0 {
				avgScore = probSum / float64(len(kept))
			}
		}
		if fullText == "" {
			continue
		}
		lid := fmt.Sprintf("p%d_l%d", st.pageIndex+1, gid)
		lines = append(lines, layout.Line{
			ID: lid, Box: geom.Box{X0: bbox[0], Y0: bbox[1], X1: bbox[2], Y1: bbox[3]},
			Text: fullText, FontSize: bbox[3] - bbox[1],
		})
		decByLine = append(decByLine, mergedLine{text: fullText, score: avgScore, chars: chars, bbox: bbox})
	}
	ordered := layout.OrderReadingLines(lines, st.pageW)
	decByText := map[string]mergedLine{}
	for i, l := range lines {
		decByText[l.ID] = decByLine[i]
	}
	outLines := make([]OCRLine, 0, len(ordered))
	charCount := 0
	for _, l := range ordered {
		d := decByText[l.ID]
		outLines = append(outLines, OCRLine{
			Text: l.Text, BBox: [4]float64{l.Box.X0, l.Box.Y0, l.Box.X1, l.Box.Y1},
			Score: d.score, Chars: d.chars, SourceType: "ocr",
		})
		charCount += len(d.chars)
	}
	_ = scoreThresh
	return &PageResult{
		Page: st.pageIndex + 1, DPI: st.dpi, WidthPt: st.pageW, HeightPt: st.pageH,
		Lines: outLines, CharBoxCount: charCount, OverflowLines: overflow, SegmentedLines: segmented,
		MaxNatW: maxNatW,
		Timing: Timing{
			RenderMs: st.renderMs, DetMs: st.detMs, WallMs: float64(time.Since(start).Microseconds()) / 1000.0,
		},
	}, nil
}

// OCRPage 用 PDFium 渲染 + 自研 det/cls/rec 流水线识别单页。
func (r *Runtime) OCRPage(doc *pdfbridge.Document, pageIndex int, opts OCRPageOptions) (*PageResult, error) {
	start := time.Now()
	if doc == nil || r.Det == nil || r.Cls == nil || (r.Rec == nil && r.SelfRec == nil) {
		return nil, fmt.Errorf("OCR 运行时未就绪")
	}
	dpi := opts.DPI
	if dpi <= 0 {
		dpi = 200
	}
	scoreThresh := opts.TextScore
	if scoreThresh <= 0 {
		scoreThresh = 0.45
	}
	st, err := r.renderAndDetect(doc, pageIndex, dpi)
	if err != nil {
		return nil, err
	}
	crops, overflow, segmented, maxNatW := r.segmentCrops(st, opts.MaxLines)
	if len(crops) == 0 {
		return &PageResult{
			Page: pageIndex + 1, DPI: dpi, WidthPt: st.pageW, HeightPt: st.pageH,
			Lines: []OCRLine{}, Timing: Timing{
				RenderMs: st.renderMs, DetMs: st.detMs,
				WallMs: float64(time.Since(start).Microseconds()) / 1000.0,
			},
		}, nil
	}
	dec, clsMs, recMs, err := r.decodeCrops(crops, scoreThresh, r.UseCls, 1)
	if err != nil {
		return nil, err
	}
	out, err := r.assemblePage(st, crops, dec, scoreThresh, overflow, segmented, maxNatW, start)
	if err != nil {
		return nil, err
	}
	out.Timing.ClsMs, out.Timing.RecMs = clsMs, recMs
	return out, nil
}

// BatchOCRPages 多页并行 + 跨页大 batch rec：
// 同一波内并行渲染/检测，汇合所有页面的行裁片统一宽度桶调度并并行批推理，
// 既提高 CPU 利用率，又避免单页短批造成的 ORT 调度开销。
func (r *Runtime) BatchOCRPages(doc *pdfbridge.Document, pageIndices []int, opts OCRPageOptions) ([]*PageResult, error) {
	if len(pageIndices) == 0 {
		return nil, nil
	}
	start := time.Now()
	dpi := opts.DPI
	if dpi <= 0 {
		dpi = 200
	}
	scoreThresh := opts.TextScore
	if scoreThresh <= 0 {
		scoreThresh = 0.45
	}
	workers := maxInt(r.Workers, 1)
	out := make([]*PageResult, len(pageIndices))
	type waveBatch struct {
		waveStart   int
		works       []*pageWork
		waveErr     []error
		renderDetMs float64
	}
	// renderWave 渲染+检测一波页面（内部并行，完成后通过 channel 交付）。
	renderWave := func(waveStart int) *waveBatch {
		t0 := time.Now()
		waveEnd := minInt(waveStart+workers, len(pageIndices))
		n := waveEnd - waveStart
		wb := &waveBatch{waveStart: waveStart, works: make([]*pageWork, n), waveErr: make([]error, n)}
		var wg sync.WaitGroup
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(slot int) {
				defer wg.Done()
				ts := time.Now()
				st, err := r.renderAndDetect(doc, pageIndices[waveStart+slot], dpi)
				if err != nil {
					wb.waveErr[slot] = err
					return
				}
				crops, overflow, segmented, maxNatW := r.segmentCrops(st, opts.MaxLines)
				wb.works[slot] = &pageWork{
					stage: st, crops: crops, overflow: overflow,
					segmented: segmented, maxNatW: maxNatW,
				}
				wb.works[slot].stage.renderMs += float64(time.Since(ts).Microseconds())/1000.0 - st.renderMs - st.detMs
			}(i)
		}
		wg.Wait()
		wb.renderDetMs = float64(time.Since(t0).Microseconds()) / 1000.0
		return wb
	}
	// 双缓冲滚动流水线：预取通道容量=1，同一时刻最多只有 1 个下一波在后台渲染/检测，
	// 与当前波 decodeCrops 重叠执行，消除波间渲染/检测与识别的串行栅栏。
	ch := make(chan *waveBatch, 1)
	nextWave := 0
	ch <- renderWave(nextWave)
	prevWaveEnd := time.Now()
	for waveStart := 0; waveStart < len(pageIndices); waveStart += workers {
		wb := <-ch
		nextWave = wb.waveStart + workers
		if nextWave < len(pageIndices) {
			go func(ws int) { ch <- renderWave(ws) }(nextWave)
		}
		n := len(wb.works)
		for i, e := range wb.waveErr {
			if e != nil {
				return nil, fmt.Errorf("第 %d 页渲染/检测失败：%w", pageIndices[wb.waveStart+i], e)
			}
		}
		// 跨页汇合行裁片，一次宽度桶调度，批级并行推理。
		var allCrops []lineCrop
		for _, w := range wb.works {
			w.resultBase = len(allCrops)
			allCrops = append(allCrops, w.crops...)
		}
		dec, clsMs, recMs, err := r.decodeCrops(allCrops, scoreThresh, r.UseCls, workers)
		if err != nil {
			return nil, err
		}
		now := time.Now()
		waveSpanMs := float64(now.Sub(prevWaveEnd).Microseconds()) / 1000.0
		prevWaveEnd = now
		for i, w := range wb.works {
			sub := dec[w.resultBase : w.resultBase+len(w.crops)]
			pr, err := r.assemblePage(w.stage, w.crops, sub, scoreThresh,
				w.overflow, w.segmented, w.maxNatW, start)
			if err != nil {
				return nil, err
			}
			pr.Timing.ClsMs = clsMs / float64(n)
			pr.Timing.RecMs = recMs / float64(n)
			// 按真实流逝墙钟（含重叠）均摊到页，使上层求和等于真实总墙钟
			pr.Timing.WallMs = waveSpanMs / float64(n)
			out[wb.waveStart+i] = pr
		}
	}
	return out, nil
}

func runParallel(n, maxConcurrency int, fn func(int)) {
	if n <= 0 {
		return
	}
	if maxConcurrency <= 1 || n == 1 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	sem := make(chan struct{}, maxConcurrency)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		sem <- struct{}{}
		go func(k int) {
			defer wg.Done()
			defer func() { <-sem }()
			fn(k)
		}(i)
	}
	wg.Wait()
}

func scaleBBox(b [4]float64, sx, sy float64) [4]float64 {
	return [4]float64{b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy}
}

func unionBBox(a, b [4]float64) [4]float64 {
	return [4]float64{
		math.Min(a[0], b[0]), math.Min(a[1], b[1]),
		math.Max(a[2], b[2]), math.Max(a[3], b[3]),
	}
}

func quadToBBox(q geom.Quad, sx, sy float64) [4]float64 {
	x0, y0, x1, y1 := q[0].X, q[0].Y, q[0].X, q[0].Y
	for _, p := range q[1:] {
		x0 = math.Min(x0, p.X)
		y0 = math.Min(y0, p.Y)
		x1 = math.Max(x1, p.X)
		y1 = math.Max(y1, p.Y)
	}
	return [4]float64{x0 * sx, y0 * sy, x1 * sx, y1 * sy}
}

func rotateQuad90(q geom.Quad) geom.Quad {
	var cx, cy float64
	for _, p := range q {
		cx += p.X / 4
		cy += p.Y / 4
	}
	rot := make([]geom.Point, 4)
	for i, p := range q {
		rot[i] = geom.Point{X: cx + (p.Y - cy), Y: cy - (p.X - cx)}
	}
	out, err := geom.OrderClockwise(rot)
	if err != nil {
		return q
	}
	return out
}

func isASCIIWord(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z')
}

func dist(a, b geom.Point) float64 { return math.Hypot(b.X-a.X, b.Y-a.Y) }
func maxFloat(a, b float64) float64 {
	if a > b {
		return a
	}
	return b
}
func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// normalizeText 做确定性排版规范化：清理 CJK 字间多余空格，保留拉丁词内空格与标点。
func normalizeText(s string) string {
	runes := []rune(strings.TrimSpace(s))
	var b strings.Builder
	prev := rune(0)
	for i, r := range runes {
		if r == ' ' && prev != 0 {
			next := rune(0)
			if i+1 < len(runes) {
				next = runes[i+1]
			}
			if isCJK(prev) || isCJK(next) {
				prev = r
				continue
			}
		}
		b.WriteRune(r)
		prev = r
	}
	return b.String()
}

func isCJK(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) ||
		(r >= '\u3000' && r <= '\u303F') || (r >= '\uFF00' && r <= '\uFFEF')
}
