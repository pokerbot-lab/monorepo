package lab

import (
	"fmt"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func TestChipContinuationUsesOnlyCurrentTeacher(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Run: "run-123", Generation: 8}, PopulationAveragePolicy: true}
	o.ApplyChipEVDefaults(nil)
	if o.Iterations != 9 || o.PopulationAveragePolicy || o.Steps != 12288 || o.baseGeneration() != 8 {
		t.Fatalf("wrong continuation defaults: %+v", o)
	}
	old := &wire.Model{Id: "previous", Head: "advantage"}
	current := &wire.Model{Id: "fresh", Head: "advantage"}
	past := []Generation{{Iteration: 9, Population: &PopulationReport{Candidates: []*PopulationCandidate{
		{Member: &PopulationMember{Advantage: &wire.Trained{Model: old}}},
	}}}}
	teachers := o.cohortTeachers(past, 0, current)
	if len(teachers) != 1 || teachers[0].model != current || teachers[0].weight != 1 {
		t.Fatalf("included historical teacher: %+v", teachers)
	}
	r := run{options: o}
	roster := []*wire.Model{{Id: "frozen-opponent", Head: "policy", ExactBlindClock: true}}
	job, _ := r.populationPlan(10, 0, 852, nil, roster, teachers).job("draft", "strategy", nil, 10, 0, 8)
	if len(job.GetTeachers()) != 1 || job.Teachers[0].ModelId != current.Id || job.Teachers[0].Weight != 1 {
		t.Fatalf("teacher changed in the traversal descriptor: %v", job.GetTeachers())
	}
	for _, root := range job.Roots {
		for seat, id := range root.ModelIds {
			if int(root.Seat) != seat && id != roster[0].Id {
				t.Fatal("distillation teacher changed an opponent's policy")
			}
		}
	}
}

func TestChipContinuationRejectsUnapprovedSourceOrPins(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Run: "run-123", Generation: 8}, ArtifactBucket: "fixture"}
	o.ApplyChipEVDefaults(nil)
	source := runSetup{options: o, state: "complete", committed: 8}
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
			Advantage: artifact("-advantage-0008-a0001.pt", 1), Policy: artifact("-policy-0008-a0001.pt", 2),
			Regret: []ledger.Artifact{artifact("-regret-0008-00000-a0001.parquet", 3)}, Rows: 256,
		})
	}
	if err := o.validatePinnedChipParent("run-456", known); err != nil {
		t.Fatal(err)
	}
	swap := o.ChipParent.Lines[0].Policy
	o.ChipParent.Lines[0].Policy = o.ChipParent.Lines[1].Policy
	if err := o.validatePinnedChipParent("run-456", known); err == nil {
		t.Fatal("accepted another line's parent")
	}
	o.ChipParent.Lines[0].Policy = swap
	delete(known, o.ChipParent.Lines[4].Regret[0].Name)
	if err := o.validatePinnedChipParent("run-456", known); err == nil {
		t.Fatal("accepted replay without a committed receipt")
	}
	if o.MatchedHandLeaf != cfr.MatchedChip {
		t.Fatal("fixture did not use Chip EV")
	}
}
