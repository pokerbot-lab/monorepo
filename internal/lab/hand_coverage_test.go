package lab

import (
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

func TestMatchedHandCoverageCountsAndOrder(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	roster := fixedFounders(5)
	root := func(line, index int) (rootPlan, cfr.Table) {
		r, _ := populationRoot(2961910898804266179, 850, 8, line, index, nil, populationPolicies(roster))
		return r, cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	}
	o := TournamentLengthOptions{Roots: 64, Workers: 1}
	first, err := measureHandCoverage(t.Context(), o, len(roster), "check", root, rules)
	if err != nil {
		t.Fatal(err)
	}
	o.Workers = 4
	second, err := measureHandCoverage(t.Context(), o, len(roster), "check", root, rules)
	if err != nil || !reflect.DeepEqual(first, second) {
		t.Fatalf("parallel audit changed coverage or its order: %v", err)
	}
	var assigned, branched, rows, cellRoots, cellRows uint64
	for _, b := range first.Hands {
		if b.Assigned != b.Missed+b.Reached || b.Reached != b.Aborted+b.Branched+b.NoHero+b.OnlyForced {
			t.Fatalf("inconsistent coverage: %+v", b)
		}
		assigned += b.Assigned
		branched += b.Branched
		rows += b.Rows
	}
	for _, c := range first.Cells {
		if c.Branched > c.Multi || c.Multi > c.Rows {
			t.Fatalf("inconsistent coverage cell: %+v", c)
		}
		cellRoots += c.Branched
		cellRows += c.Rows
	}
	if assigned != uint64(o.Roots*len(roster)) || branched == 0 || cellRoots != branched || cellRows != rows {
		t.Fatalf("coverage strata do not reconcile: %d attempts, %d/%d roots, %d/%d rows", assigned, branched, cellRoots, rows, cellRows)
	}
}
