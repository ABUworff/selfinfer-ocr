//go:build ocr

package pipeline

import (
	"math"
	"testing"
)

func TestPlanLineSegments(t *testing.T) {
	cases := []struct {
		natW         int
		wantSegments int
		wantOverflow bool
	}{
		{8, 1, false},
		{320, 1, false},
		{560, 1, false},
		{561, 2, false},
		{1600, 4, false},
		{2086, 5, false},
		{recMaxSegments*(recMaxSegNat-recSegOverlap) + recSegOverlap, recMaxSegments, false},
		{10000, recMaxSegments, true},
	}
	for _, tc := range cases {
		spans := planLineSegments(tc.natW)
		if len(spans) != tc.wantSegments {
			t.Fatalf("natW=%d: got %d segments, want %d", tc.natW, len(spans), tc.wantSegments)
		}
		if spans[0].overflow != tc.wantOverflow {
			t.Fatalf("natW=%d: overflow=%v, want %v", tc.natW, spans[0].overflow, tc.wantOverflow)
		}
		if math.Abs(spans[0].u0) > 1e-9 || math.Abs(spans[len(spans)-1].u1-1.0) > 1e-9 {
			t.Fatalf("natW=%d: coverage does not span [0,1]: %+v", tc.natW, spans)
		}
		for i, sp := range spans {
			if sp.natW > recMaxBucket || sp.natW < 8 {
				t.Fatalf("natW=%d seg=%d: ow=%d out of range", tc.natW, i, sp.natW)
			}
			if i > 0 {
				if sp.u0 >= spans[i-1].u1 {
					t.Fatalf("natW=%d seg=%d: missing overlap", tc.natW, i)
				}
				if sp.u0 < spans[i-1].u0 {
					t.Fatalf("natW=%d seg=%d: segment order regressed", tc.natW, i)
				}
			}
		}
	}
}
