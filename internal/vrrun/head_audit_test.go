package vrrun

import (
	"math"
	"testing"

	"pokerlab/internal/poker"
)

func TestPairedHeadArenaUsesIdenticalBlocks(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, tournament := range []bool{false, true} {
		opt := HeadAuditOptions{Seed: 9157, Blocks: 16, Workers: 4, Tournament: tournament}
		rows, err := compareHeads(t.Context(), rules, opt, fixedGrid, fixedGrid, fixedGrid)
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 3 {
			t.Fatalf("want three distinct formats, got %+v", rows)
		}
		for i, row := range rows {
			seats := 2
			if i == 2 {
				seats = 3
			}
			if row.ROnly != row.Predictive || row.Difference != (HeadEstimate{}) ||
				row.Blocks != opt.Blocks || row.Games != opt.Blocks*seats {
				t.Fatalf("identical policies must tie with identical seeds: %+v", row)
			}
			neutral := 0.
			if tournament {
				neutral = 1 / float64(seats)
			}
			if math.Abs(row.ROnly.Mean-neutral) > 1e-12 {
				t.Fatalf("rotated positions with identical policies must be neutral: %+v", row)
			}
		}
	}
}
