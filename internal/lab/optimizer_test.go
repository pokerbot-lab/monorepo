package lab

import (
	"testing"

	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"
)

func TestOptimizerTrackerUsesEffectivePolicyBudgetNotAdvantageBudget(t *testing.T) {
	o := Options{Steps: 1792, PolicySteps: 2048, OptimizerEvery: 64}
	job := &wire.Training{Head: "policy", Steps: int32(o.Steps), CheckpointEvery: int32(o.OptimizerEvery)}
	o.applyPolicyPlan(job)
	tracker := &optimizerAttempt{total: job.GetSteps(), every: job.GetCheckpointEvery()}
	if err := tracker.configure(t.Context(), job); err != nil {
		t.Fatal(err)
	}
	tracker.latest = ledger.TrainingCheckpoint{Step: 1792}
	if step := tracker.nextCheckpoint(); step != 1856 {
		t.Fatalf("truncated Policy training at the Advantage budget: next=%d", step)
	}
	tracker.latest.Step = 1984
	if step := tracker.nextCheckpoint(); step != 2048 {
		t.Fatalf("wrong terminal Policy snapshot: %d", step)
	}
	tracker.total = int32(o.Steps)
	if err := tracker.configure(t.Context(), job); err == nil {
		t.Fatal("accepted a tracker pinned to the wrong head's step budget")
	}
}
