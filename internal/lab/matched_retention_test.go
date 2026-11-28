package lab

import (
	"fmt"
	"path/filepath"
	"slices"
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
				Value: &ValueReport{Checkpoint: head("value"),
					Shards: []string{fmt.Sprintf("%s-value-%04d-00000-a0001.parquet", id, g)}},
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
		if got != max(0, g-3)*15 || len(retired) != got+10*g {
			t.Fatalf("G%d: retired %d weights, %d total payloads", g, got, len(retired))
		}
	}
	lastMember := history[last-1].Population.Candidates[0].Member
	o := Options{MatchedHandLeaf: cfr.MatchedValue, PopulationAveragePolicy: true}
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
	o := Options{MatchedHandLeaf: cfr.MatchedChip, ArtifactBucket: "fixture", TrainBatch: 64, DatasetMiB: 2048}
	o.ApplyNewFixedCohortDefaults(nil)
	if err := o.validateMatchedHand(); err != nil || !o.MatchedWarmup || o.Iterations != 8 ||
		o.Roots != 2048 || o.StrategyRoots != 8192 || o.Width != 256 || o.Blocks != 5 || o.ValueWidth != 448 ||
		o.ValueBlocks != 5 || o.Steps != 12288 || o.PopulationValueSteps != 2048 {
		t.Fatalf("unexpected production defaults: %+v / %v", o, err)
	}
	var versions []string
	for _, leaf := range []string{cfr.MatchedChip, cfr.MatchedRollout, cfr.MatchedValue} {
		o.MatchedHandLeaf = leaf
		version := recoveryVersionFor(o)
		if slices.Contains(versions, version) || version == recoveryVersionFor(Options{}) {
			t.Fatalf("matched leaf recovery version is not isolated: %q", version)
		}
		versions = append(versions, version)
	}
	o.PopulationLateCoverage = true
	if o.validateMatchedHand() == nil {
		t.Fatal("accepted forced late targets in matched schedule")
	}
}
