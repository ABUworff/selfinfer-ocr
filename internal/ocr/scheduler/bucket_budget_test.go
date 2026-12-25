package scheduler

import (
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// page214Widths 复刻基准页（page 214，95 行）的宽度桶分布：
// b0(N=1,W=128) b1(N=5,W=192) b2(N=10,W=256) b3(N=4,W=320) b4(N=15,W=480) b5(N=60,W=640)。
// 顺序刻意打乱，用于验证桶内按自然宽度排序 + 顺序切分的确定性。
func page214Widths() []int {
	var w []int
	w = append(w, 100) // (64,128] x1
	for _, v := range []int{150, 160, 170, 180, 190} {
		w = append(w, v) // (128,192] x5
	}
	for _, v := range []int{200, 210, 220, 230, 240, 250, 205, 215, 225, 235} {
		w = append(w, v) // (192,256] x10
	}
	for _, v := range []int{260, 280, 300, 320} {
		w = append(w, v) // (256,320] x4
	}
	for _, v := range []int{330, 350, 370, 390, 410, 430, 450, 470, 480, 340, 360, 380, 400, 420, 440} {
		w = append(w, v) // (320,480] x15
	}
	for i := 0; i < 60; i++ {
		w = append(w, 490+i*2) // (480,640] x60
	}
	return w
}

var page214Buckets = []int{128, 192, 256, 320, 480, 640}

// bucketOf 返回自然宽度落在的桶宽（与 PlanBatches 的选桶规则一致）。
func bucketOf(nat int, buckets []int) int {
	ws := append([]int(nil), buckets...)
	sort.Ints(ws)
	clean := ws[:0]
	for _, w := range ws {
		if len(clean) == 0 || clean[len(clean)-1] != w {
			clean = append(clean, w)
		}
	}
	b := sort.SearchInts(clean, nat)
	if b == len(clean) {
		return 0
	}
	return clean[b]
}

func planShapes(p Plan) []string {
	out := make([]string, 0, len(p.Batches))
	for _, b := range p.Batches {
		out = append(out, strconv.Itoa(len(b.Indices))+"x"+strconv.Itoa(b.Width))
	}
	return out
}

// expandSpec 把 "5x480*3 4x640*15" 展开为具体批形状序列，避免手写重复项出错。
func expandSpec(spec string) []string {
	out := []string{}
	for _, tok := range strings.Fields(spec) {
		rep := 1
		if i := strings.Index(tok, "*"); i >= 0 {
			r, err := strconv.Atoi(tok[i+1:])
			if err != nil {
				panic("bad spec: " + tok)
			}
			rep = r
			tok = tok[:i]
		}
		for j := 0; j < rep; j++ {
			out = append(out, tok)
		}
	}
	return out
}

// TestPlanBatchesTokenBudgetUnsetIsIdentical 未设置预算时，PlanBatchesWithBudget 的输出
// 必须与今天的 PlanBatches 逐字段一致（默认行为不变）。
func TestPlanBatchesTokenBudgetUnsetIsIdentical(t *testing.T) {
	cases := [][]int{
		page214Widths(),
		{50, 120, 60, 1200, 40, 300},
		{1},
		{},
	}
	for ci, nw := range cases {
		for _, maxBatch := range []int{1, 2, 16, 64} {
			base, err := PlanBatches(nw, page214Buckets, maxBatch)
			if err != nil {
				t.Fatalf("case %d: PlanBatches 失败：%v", ci, err)
			}
			for _, budget := range []int{0, -1, -12345} {
				got, err := PlanBatchesWithBudget(nw, page214Buckets, maxBatch, budget)
				if err != nil {
					t.Fatalf("case %d: PlanBatchesWithBudget 失败：%v", ci, err)
				}
				if !reflect.DeepEqual(base, got) {
					t.Fatalf("case %d maxBatch=%d budget=%d：未设预算时计划不一致\nbase=%v\ngot =%v",
						ci, maxBatch, budget, planShapes(base), planShapes(got))
				}
			}
		}
	}
}

// TestPlanBatchesTokenBudgetInvariants 设置预算后，计划必须满足：
// 1) 每批 N*W 不超过预算；
// 2) 同一批内所有输入行的自然宽度落在同一宽度桶（宽度同质）；
// 3) 每个输入下标恰好出现一次，无遗漏无重复。
func TestPlanBatchesTokenBudgetInvariants(t *testing.T) {
	nw := page214Widths()
	for _, budget := range []int{640, 1024, 2048, 2730, 4096, 5461, 10922, 20000, 100000} {
		p, err := PlanBatchesWithBudget(nw, page214Buckets, 64, budget)
		if err != nil {
			t.Fatalf("budget=%d: %v", budget, err)
		}
		seen := make(map[int]int, len(nw))
		for bi, b := range p.Batches {
			tokens := len(b.Indices) * b.Width
			if tokens > budget {
				t.Fatalf("budget=%d: 批 %d 超预算：N=%d W=%d tokens=%d", budget, bi, len(b.Indices), b.Width, tokens)
			}
			for _, idx := range b.Indices {
				if idx < 0 || idx >= len(nw) {
					t.Fatalf("budget=%d: 批 %d 含越界下标 %d", budget, bi, idx)
				}
				seen[idx]++
				if got := bucketOf(nw[idx], page214Buckets); got != b.Width {
					t.Fatalf("budget=%d: 批 %d 宽度不同质：自然宽 %d 属于桶 %d，批次宽 %d",
						budget, bi, nw[idx], got, b.Width)
				}
			}
		}
		if len(seen) != len(nw) {
			t.Fatalf("budget=%d: 覆盖 %d 个输入，期望 %d", budget, len(seen), len(nw))
		}
		for i, c := range seen {
			if c != 1 {
				t.Fatalf("budget=%d: 下标 %d 出现 %d 次", budget, i, c)
			}
		}
	}
}

// TestPlanBatchesTokenBudgetGolden 固化基准页 95 裁片在各预算下的批形状。
func TestPlanBatchesTokenBudgetGolden(t *testing.T) {
	nw := page214Widths()
	cases := []struct {
		budget int
		want   string
	}{
		{0, "1x128 5x192 10x256 4x320 15x480 60x640"},
		{2048, "1x128 5x192 8x256 2x256 4x320 4x480*3 3x480 3x640*20"},
		{2730, "1x128 5x192 10x256 4x320 5x480*3 4x640*15"},
		{5461, "1x128 5x192 10x256 4x320 11x480 4x480 8x640*7 4x640"},
		{10922, "1x128 5x192 10x256 4x320 15x480 17x640*3 9x640"},
	}
	for _, c := range cases {
		p, err := PlanBatchesWithBudget(nw, page214Buckets, 64, c.budget)
		if err != nil {
			t.Fatalf("budget=%d: %v", c.budget, err)
		}
		got := planShapes(p)
		want := expandSpec(c.want)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("budget=%d 批形状不符\n got=%v\nwant=%v", c.budget, got, want)
		}
	}
}

// TestPlanBatchesTokenBudgetBelowBucketWidth 预算小于桶宽时退化为每批 1 行。
func TestPlanBatchesTokenBudgetBelowBucketWidth(t *testing.T) {
	nw := page214Widths()
	p, err := PlanBatchesWithBudget(nw, page214Buckets, 64, 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Batches) != len(nw) {
		t.Fatalf("批数 = %d，期望 %d（每批 1 行）", len(p.Batches), len(nw))
	}
	for _, b := range p.Batches {
		if len(b.Indices) != 1 {
			t.Fatalf("批次 %+v 行数不为 1", b)
		}
	}
}

// TestPlanBatchesTokenBudgetRespectsMaxBatchSize 预算宽于 maxBatchSize 时仍以 maxBatchSize 为准。
func TestPlanBatchesTokenBudgetRespectsMaxBatchSize(t *testing.T) {
	nw := page214Widths()
	p, err := PlanBatchesWithBudget(nw, page214Buckets, 2, 100000)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range p.Batches {
		if len(b.Indices) > 2 {
			t.Fatalf("批次 %+v 超过 maxBatchSize=2", b)
		}
	}
}
