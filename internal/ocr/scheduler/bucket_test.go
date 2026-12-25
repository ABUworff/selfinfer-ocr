// 来源：本仓库 parser 模块的同名纯 Go 算法模块（复制到本模块并扩展；原文件未修改）
package scheduler

import "testing"

func TestPlanBatchesBucketsAndOverflow(t *testing.T) {
	// Natural widths: idx0=50, idx1=120, idx2=60, idx3=1200 (overflow), idx4=40, idx5=300.
	nw := []int{50, 120, 60, 1200, 40, 300}
	p, err := PlanBatches(nw, []int{512, 64, 128, 256}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.OverflowIndices) != 1 || p.OverflowIndices[0] != 3 {
		t.Fatalf("overflow = %v, want [3]", p.OverflowIndices)
	}
	// Bucket 64: naturals [40,50,60] sorted by nat -> indices [4,0,2] in two batches [4,0] and [2].
	// Bucket 128: idx1 -> [1]. Bucket 512: idx5 (natural 300 -> smallest bucket >=300 is 512) -> [5].
	if len(p.Batches) != 4 {
		t.Fatalf("batches = %+v, want 4 batches", p.Batches)
	}
	if p.Batches[0].Width != 64 || len(p.Batches[0].Indices) != 2 || p.Batches[0].Indices[0] != 4 || p.Batches[0].Indices[1] != 0 {
		t.Fatalf("batch0 = %+v", p.Batches[0])
	}
	if p.Batches[1].Indices[0] != 2 {
		t.Fatalf("batch1 = %+v", p.Batches[1])
	}
}
