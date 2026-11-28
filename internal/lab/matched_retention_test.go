package lab

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestMatchedRetentionAndTeacherWindows(t *testing.T) {
	const last = 6
	var history []Generation
	for g := 1; g <= last; g++ {
		p := &PopulationReport{FixedCohort: true}
		for l := range 5 {
			id := memberID(g, fmt.Sprintf("learner-%02d", l))
			head := func(name string) *wire.Trained {
				return &wire.Trained{Model: &wire.Model{Id: id + "-" + name, Head: name,
					Path: fmt.Sprintf("%s-%s-%04d-a0001.pt", id, name, g)}}
			}
			p.Candidates = append(p.Candidates, &PopulationCandidate{Member: &PopulationMember{
				ID: id, Advantage: head("advantage"), Policy: head("policy"),
				Strategy: []string{fmt.Sprintf("%s-strategy-%04d-00000-a0001.parquet", id, g)},
			}})
		}
		history = append(history, Generation{Iteration: g, Population: p})
		retired, err := matchedRetirementPlan(history, filepath.Base)
		if err != nil {
			t.Fatal(err)
		}
		got := 0
		for s := range retired {
			if strings.HasSuffix(s, ".pt") {
				got++
			}
		}
		if got != max(0, g-3)*10 || len(retired) != got+5*g {
			t.Fatalf("G%d: retired %d weights, %d total payloads", g, got, len(retired))
		}
	}
	lastMember := history[last-1].Population.Candidates[0].Member
	o := Options{MatchedHandLeaf: cfr.MatchedChip, PopulationAveragePolicy: true}
	teachers := o.cohortTeachers(history[:last-1], 0, lastMember.Advantage.Model)
	if len(teachers) != 3 {
		t.Fatalf("used %d teachers", len(teachers))
	}
	for i, teacher := range teachers {
		span := history[last-3+i].Population.Candidates[0].Member
		if teacher.weight != last-2+i || teacher.model != span.Advantage.Model {
			t.Fatalf("bad retained teacher: %+v", teacher)
		}
	}
	history[0].Population.Candidates[0].Member.Advantage.Model.Path = lastMember.Advantage.Model.Path
	if _, err := matchedRetirementPlan(history, filepath.Base); err == nil {
		t.Fatal("expired lineage referenced a live checkpoint")
	}
}

func TestMatchedProductionDefaultsAndDistinctRecoveryModes(t *testing.T) {
	o := Options{ArtifactBucket: "fixture", DatasetMiB: 2048}
	o.ApplyChipEVDefaults(nil)
	if err := o.validateMatchedHand(); err != nil || !o.MatchedWarmup || o.Iterations != 8 ||
		!o.DirectAdvantage || o.MatchedHandLeaf != cfr.MatchedChip || o.Roots != 2048 || o.StrategyRoots != 0 ||
		o.Width != 256 || o.Blocks != 5 || o.Steps != 12288 || o.TrainBatch != 128 {
		t.Fatalf("unexpected production defaults: %+v / %v", o, err)
	}
	legacy := o
	legacy.DirectAdvantage, legacy.StrategyRoots = false, 8192
	legacy.TrainBatch = 64
	if err := legacy.validateMatchedHand(); err != nil {
		t.Fatalf("historical 64-row recipe rejected: %v", err)
	}
	if recoveryVersionFor(o) == recoveryVersionFor(legacy) || recoveryVersionFor(legacy) == storedRecoveryVersion(legacy, true) {
		t.Fatal("direct, two-head and archived Chip EV recipes must have distinct fingerprints")
	}
	for _, leaf := range []string{"rollout", "value"} {
		removed := o
		removed.MatchedHandLeaf = leaf
		if removed.validateMatchedHand() == nil {
			t.Fatalf("accepted deleted mode %q", leaf)
		}
	}
	o.PopulationLateCoverage = true
	if o.validateMatchedHand() == nil {
		t.Fatal("accepted forced late targets in matched schedule")
	}
}
