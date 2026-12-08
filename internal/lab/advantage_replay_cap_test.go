package lab

import (
	"testing"

	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func TestReplayCapStartsAfterFrozenPrefixAndRequiresReceipt(t *testing.T) {
	o := Options{FrozenPrefix: &FrozenPrefix{Through: 2}, AdvantageCurrentReplayCap: 60}
	stages := []DatasetStage{{Kind: "regret", Examples: 100}, {Kind: "strategy", Examples: 11}}
	old, err := o.advantageReplayPlan(2, nil)
	if old != nil || err != nil {
		t.Fatalf("attempted to cap a frozen generation: %v %v", old, err)
	}
	if _, err := o.advantageReplayPlan(3, nil); err == nil {
		t.Fatal("accepted cap without a source count")
	}
	plan, err := o.advantageReplayPlan(3, stages)
	if err != nil || plan.GetIteration() != 3 || plan.GetCurrentRows() != 100 || plan.GetMaxRows() != 60 {
		t.Fatalf("wrong Advantage descriptor: %v %v", plan, err)
	}
	receipt := &wire.Trained{Seen: 180, AdvantageReplayCap: proto.CloneOf(plan)}
	if !confirmReplayCap(receipt, plan) || confirmReplayCap(receipt, nil) {
		t.Fatal("did not distinguish capped and uncapped worker receipts")
	}
	receipt.AdvantageReplayCap.CurrentRows++
	if confirmReplayCap(receipt, plan) {
		t.Fatal("accepted a different current row count")
	}
	uncapped := o
	uncapped.AdvantageCurrentReplayCap = 0
	if recoveryVersionFor(o) == recoveryVersionFor(uncapped) {
		t.Fatal("old API could restore a capped replay plan")
	}
}
