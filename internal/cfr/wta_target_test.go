package cfr

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wta "github.com/pokerbot-lab/poker-core/value"
)

// Installing the analytic WTA table must not change a single target: the
// linear table is exactly the chip-share delta the walker already used.
func TestLinearWTAEqualsChipEVTargets(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	table := Table{Heuristic("pushfold"), Heuristic("tight"), Heuristic("pressure")}
	boundary, _ := poker.FirstTournamentHand(rules, poker.Seed(5150, 3))
	run := func() []Example {
		var rows []Example
		counts := &Counters{}
		if _, err := BankedHandRegretRoot(context.Background(), rules, boundary, poker.Seed(9000, 3), 0, 1,
			table, nil, counts, nil, func(e Example) error {
				copied := make([]float32, len(e.Target))
				copy(copied, e.Target)
				e.Target = copied
				rows = append(rows, e)
				return nil
			}); err != nil && err != ErrFullRegretDepth {
			t.Fatalf("walk: %v", err)
		}
		return rows
	}
	SetWTA(nil)
	base := run()
	SetWTA(wta.Linear(rules.TotalChips()))
	defer SetWTA(nil)
	linear := run()
	if len(base) != len(linear) {
		t.Fatalf("row count changed: %d vs %d", len(base), len(linear))
	}
	for i := range base {
		for a := range base[i].Target {
			if math.Abs(float64(base[i].Target[a])-float64(linear[i].Target[a])) > 1e-9 {
				t.Fatalf("row %d slot %d: chip EV %f vs linear WTA %f", i, a, base[i].Target[a], linear[i].Target[a])
			}
		}
	}
}

// A non-linear table must change targets, otherwise the hook is dead code.
func TestNonLinearWTAChangesTargets(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	table := Table{Heuristic("pushfold"), Heuristic("tight"), Heuristic("pressure")}
	boundary, _ := poker.FirstTournamentHand(rules, poker.Seed(5150, 5))
	run := func() []Example {
		var rows []Example
		counts := &Counters{}
		if _, err := BankedHandRegretRoot(context.Background(), rules, boundary, poker.Seed(9000, 5), 0, 1,
			table, nil, counts, nil, func(e Example) error {
				copied := make([]float32, len(e.Target))
				copy(copied, e.Target)
				e.Target = copied
				rows = append(rows, e)
				return nil
			}); err != nil && err != ErrFullRegretDepth {
			t.Fatalf("walk: %v", err)
		}
		return rows
	}
	SetWTA(nil)
	base := run()
	curved := wta.Linear(rules.TotalChips())
	for s := 0; s <= curved.Total/2; s++ {
		curved.P[s] *= 0.5
	}
	SetWTA(curved)
	defer SetWTA(nil)
	alt := run()
	diff := 0
	for i := range base {
		for a := range base[i].Target {
			if math.Abs(float64(base[i].Target[a])-float64(alt[i].Target[a])) > 1e-6 {
				diff++
			}
		}
	}
	if diff == 0 {
		t.Fatal("non-linear WTA table did not change any target")
	}
}
