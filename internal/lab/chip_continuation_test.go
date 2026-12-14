package lab

import (
	"fmt"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"
)

func TestChipContinuationDefaultsToDirectPlay(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Run: "run-123", Generation: 8}, PopulationAveragePolicy: true}
	o.ApplyChipEVDefaults(nil)
	if o.Iterations != 9 || !o.DirectAdvantage || o.PopulationAveragePolicy || o.StrategyRoots != 0 ||
		o.Steps != 12288 || o.baseGeneration() != 8 {
		t.Fatalf("wrong continuation defaults: %+v", o)
	}
	old := &wire.Model{Id: "previous", Head: "advantage"}
	current := &wire.Model{Id: "fresh", Head: "advantage"}
	past := []Generation{{Iteration: 9, Population: &PopulationReport{Candidates: []*PopulationCandidate{
		{Member: &PopulationMember{Advantage: &wire.Trained{Model: old}}},
	}}}}
	teachers := o.cohortTeachers(past, 0, current)
	if len(teachers) != 0 {
		t.Fatalf("included a distillation teacher: %+v", teachers)
	}
	m := &PopulationMember{Advantage: &wire.Trained{Model: current}}
	if populationPolicies([]*PopulationMember{m})[0] != current {
		t.Fatal("direct gameplay must use the exact Advantage checkpoint")
	}
}

func TestDirectChipContinuationAllowsOneHundredNewGenerations(t *testing.T) {
	o := Options{Iterations: 146, ChipParent: &ChipParent{Run: "run-123", Generation: 46}, Steps: 96,
		AdvantageFitCoverage: true, AdvantageMicrobatches: 2, ArtifactBucket: "fixture", DatasetMiB: 4096}
	o.ApplyChipEVDefaults(map[string]bool{"iterations": true, "steps": true})
	if err := o.validatePopulation(); err != nil {
		t.Fatal(err)
	}
	if o.Iterations-o.baseGeneration() != 100 || o.fitSteps(int32(o.Steps), 47) != 96 {
		t.Fatal("changed the requested continuation or fit horizon")
	}
	o.Iterations = maxDirectChipGeneration + 1
	if err := o.validatePopulation(); err == nil {
		t.Fatal("accepted unchecked direct Chip EV generation count")
	}
}

func TestChipContinuationRejectsUnapprovedSourceOrPins(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Run: "run-123", Generation: 8}, ArtifactBucket: "fixture"}
	o.ApplyChipEVDefaults(nil)
	source := runSetup{options: o, state: "complete", committed: 8}
	source.options.DirectAdvantage, source.options.PolicyWidth = false, 128
	source.options.TrainBatch = 64
	source.options.Iterations = 8
	source.options.ChipParent = nil
	if err := compatibleChipParent(o, poker.Rules{}, source); err != nil {
		t.Fatal(err)
	}
	bad := source
	bad.options.MatchedHandLeaf = "rollout"
	if err := compatibleChipParent(o, poker.Rules{}, bad); err == nil {
		t.Fatal("borrowed regret from a different payoff")
	}
	bad = source
	bad.state = "running"
	if err := compatibleChipParent(o, poker.Rules{}, bad); err == nil {
		t.Fatal("accepted an active source")
	}
	bad = source
	bad.options.Width = 32
	if err := compatibleChipParent(o, poker.Rules{}, bad); err == nil {
		t.Fatal("accepted incompatible checkpoints")
	}
	known := make(map[string]ledger.Artifact)
	for i := range o.PopulationSize {
		id := memberID(8, fmt.Sprintf("learner-%02d", i))
		artifact := func(key string, j int) ledger.Artifact {
			a := ledger.Artifact{Name: id + key, Digest: fmt.Sprintf("%064x", i*3+j), Bytes: 10}
			known[a.Name] = a
			return a
		}
		o.ChipParent.Lines = append(o.ChipParent.Lines, ChipParentLine{
			Advantage: artifact("-advantage-0008-a0001.pt", 1),
			Regret:    []ledger.Artifact{artifact("-regret-0008-00000-a0001.parquet", 3)}, Rows: 256,
		})
	}
	if err := o.validatePinnedChipParent("run-456", known); err != nil {
		t.Fatal(err)
	}
	if len(o.ChipParent.artifacts()) != 10 {
		t.Fatal("the continuation should only copy Advantage and regret")
	}
	swap := o.ChipParent.Lines[0].Advantage
	o.ChipParent.Lines[0].Advantage = o.ChipParent.Lines[1].Advantage
	if err := o.validatePinnedChipParent("run-456", known); err == nil {
		t.Fatal("accepted another line's parent")
	}
	o.ChipParent.Lines[0].Advantage = swap
	o.ChipParent.Lines[0].Policy = swap
	if err := o.validatePinnedChipParent("run-456", known); err == nil {
		t.Fatal("accepted a second head in a direct continuation")
	}
	o.ChipParent.Lines[0].Policy = ledger.Artifact{}
	delete(known, o.ChipParent.Lines[4].Regret[0].Name)
	if err := o.validatePinnedChipParent("run-456", known); err == nil {
		t.Fatal("accepted replay without a committed receipt")
	}
	if o.MatchedHandLeaf != cfr.MatchedChip {
		t.Fatal("fixture did not use Chip EV")
	}
}

func TestChipContinuationMayPinLatestCommittedBoundaryOnlyWhenExplicit(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Run: "run-123", Generation: 15}, ArtifactBucket: "fixture"}
	o.ApplyChipEVDefaults(nil)
	source := runSetup{options: o, state: "running", committed: 15}
	source.options.Iterations, source.options.ChipParent = 19, nil
	if err := compatibleChipParent(o, poker.Rules{}, source); err == nil {
		t.Fatal("accepted an unfinished parent without explicit opt-in")
	}
	o.ChipParent.CommittedBoundary = true
	if err := compatibleChipParent(o, poker.Rules{}, source); err != nil {
		t.Fatal(err)
	}
	source.committed = 16
	if err := compatibleChipParent(o, poker.Rules{}, source); err == nil {
		t.Fatal("accepted a stale parent boundary")
	}
	source.committed = 14
	if err := compatibleChipParent(o, poker.Rules{}, source); err == nil {
		t.Fatal("accepted an uncommitted parent boundary")
	}
}

func TestStructuredContinuationOnlyWidensMatchingLegacyTeachers(t *testing.T) {
	parent := &ChipParent{Run: "run-123", Generation: 84, CommittedBoundary: true}
	o := Options{ChipParent: parent, ArtifactBucket: "fixture", StructuredAdvantage: true}
	o.ApplyChipEVDefaults(nil)
	source := runSetup{options: o, committed: 84, state: "failed", rules: poker.Rules{StartingStack: 500}}
	source.options.Blocks, source.options.StructuredAdvantage = 5, false
	if err := compatibleChipParent(o, source.rules, source); err != nil {
		t.Fatal(err)
	}
	source.options.Width = 192
	if err := compatibleChipParent(o, source.rules, source); err == nil {
		t.Fatal("accepted a different teacher width")
	}
}
