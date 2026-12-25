//go:build ocr

package selfrec

import "testing"

func TestSplitCPUPartitions(t *testing.T) {
	ids := []int{0, 2, 4, 6, 8, 10, 12, 14}
	cases := []struct {
		parts int
		want  [][]int
	}{
		{1, [][]int{{0, 2, 4, 6, 8, 10, 12, 14}}},
		{2, [][]int{{0, 2, 4, 6}, {8, 10, 12, 14}}},
		{3, [][]int{{0, 2, 4}, {6, 8, 10}, {12, 14}}},
		{4, [][]int{{0, 2}, {4, 6}, {8, 10}, {12, 14}}},
	}
	for _, c := range cases {
		seen := map[int]bool{}
		for i, want := range c.want {
			got := splitCPU(ids, c.parts, i)
			if len(got) != len(want) {
				t.Fatalf("parts=%d idx=%d: got %v, want %v", c.parts, i, got, want)
			}
			for j := range want {
				if got[j] != want[j] {
					t.Fatalf("parts=%d idx=%d: got %v, want %v", c.parts, i, got, want)
				}
				if seen[want[j]] {
					t.Fatalf("parts=%d: CPU %d 被分给多个实例", c.parts, want[j])
				}
				seen[want[j]] = true
			}
		}
		if len(seen) != len(ids) {
			t.Fatalf("parts=%d: 覆盖 %d 个 CPU，期望 %d", c.parts, len(seen), len(ids))
		}
	}
}

func TestSplitCPUEdgeCases(t *testing.T) {
	ids := []int{2, 6}
	// 实例数超过核数时不得越界 panic
	for i := 0; i < 5; i++ {
		got := splitCPU(ids, 5, i)
		if len(got) == 0 {
			t.Fatalf("idx=%d: 切分结果为空", i)
		}
		for _, v := range got {
			if v != 2 && v != 6 {
				t.Fatalf("idx=%d: 切分出未知 CPU %d", i, v)
			}
		}
	}
}
