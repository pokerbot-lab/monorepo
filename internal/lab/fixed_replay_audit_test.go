package lab

import (
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

func TestFreshRegretAuditCountsLegalSignalAndTies(t *testing.T) {
	var l FixedReplayLine
	rules := poker.Rules{Levels: [][2]int{{10, 20}, {15, 30}}}
	row := func(mask uint32, hand, active int32, target []float32) cfr.Example {
		obs, err := proto.Marshal(&wire.Observation{Legal: mask, Globals: []int32{1, active, hand, 0, 20, 0}})
		if err != nil {
			t.Fatal(err)
		}
		return cfr.Example{Observation: obs, Iteration: 3, Target: target}
	}
	for _, r := range []cfr.Example{
		row(7, 1, 3, []float32{.5, .5, -.5, 0, 0, 0}), // Spread with tied best.
		row(3, 11, 2, []float32{0, 0, 0, 0, 0, 0}),    // Near-zero HU.
		row(5, 15, 3, []float32{.5, 0, -.5, 0, 0, 0}), // Spread with unique best.
		row(1, 4, 3, []float32{0, 0, 0, 0, 0, 0}),     // Forced action.
	} {
		if err := l.observe(r, 3, rules); err != nil {
			t.Fatal(err)
		}
	}
	if l.Total != (RegretSignal{Rows: 4, Multi: 3, NearZero: 1, Spread: 2, UniqueBest: 1, Positive: 2}) ||
		l.ByHandBand[2].Rows != 2 || l.BySeatCount[0].NearZero != 1 {
		t.Fatalf("miscounted legal or late regret signal: %+v", l)
	}
	for _, r := range []cfr.Example{
		row(1, 1, 3, []float32{0, 1, 0, 0, 0, 0}),
		row(1, 1, 3, []float32{float32(math.NaN()), 0, 0, 0, 0, 0}),
	} {
		if err := l.observe(r, 3, rules); err == nil {
			t.Fatal("accepted illegal or nonfinite target")
		}
	}
	rules.ExactBlindClock = true
	if err := l.observe(row(1, 1, 3, make([]float32, 6)), 3, rules); err == nil {
		t.Fatal("accepted a legacy row in an obs-v2 regret audit")
	}
	exact := row(1, 1, 3, make([]float32, 6))
	obs := new(wire.Observation)
	if err := proto.Unmarshal(exact.Observation, obs); err != nil {
		t.Fatal(err)
	}
	obs.ExactBlindClock, obs.Globals[5] = true, 21
	var err error
	exact.Observation, err = proto.Marshal(obs)
	if err != nil {
		t.Fatal(err)
	}
	if err := l.observe(exact, 3, rules); err != nil || l.Total.ExpiredClock != 1 {
		t.Fatalf("missed the expired v2 clock: %+v %v", l.Total, err)
	}
}

func TestMatchedReplayAuditCountsCounterfactualLeaves(t *testing.T) {
	l := FixedReplayLine{MatchedHand: &MatchedHandStats{Leaf: cfr.MatchedChip}}
	rules := poker.Rules{Levels: [][2]int{{10, 20}}}
	raw, err := proto.Marshal(&wire.Observation{Legal: 0b101101, Globals: []int32{0, 3, 1, 0, 0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	if err := l.observe(cfr.Example{Observation: raw, Target: make([]float32, 6), Iteration: 3}, 3, rules); err != nil {
		t.Fatal(err)
	}
	if l.additionalLeaves != 3 {
		t.Fatalf("four legal actions add three leaves, got %d", l.additionalLeaves)
	}
}
