package vr

import (
	"context"
	"errors"
	"testing"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func testRules(t *testing.T) poker.Rules {
	t.Helper()
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	r.ExactBlindClock = true
	return r
}

func alwaysCall(context.Context, *wire.Observation) (Distribution, error) {
	return Distribution{0, 1}, nil
}

func TestEpisodeProducesOnlyVisitedTransitionsAndLegalWeights(t *testing.T) {
	rules := testRules(t)
	tests := []Start{
		{poker.HandBoundary{Hand: 1, Button: 0, Stacks: [3]int{500, 500, 500}}, 2},
		{poker.HandBoundary{Hand: 7, Button: 0, Clock: 240, Stacks: [3]int{1000, 0, 500}}, 2},
	}
	for _, start := range tests {
		var verifiedExploration bool
		for seed := uint64(0); seed < 16; seed++ {
			got, calls, requests := Episode{}, 0, 0
			var seen []*wire.Observation
			policy := func(ctx context.Context, obs *wire.Observation) (Distribution, error) {
				calls++
				seen = append(seen, obs)
				return alwaysCall(ctx, obs)
			}
			baseline := func(_ context.Context, obs poker.BaselineView) (Values, error) {
				requests++
				if obs.View.Globals[2] != int32(start.Boundary.Hand) {
					t.Fatal("critic got a different hand")
				}
				return Values{.2, -.3, .7, .4}, nil
			}
			var err error
			got, err = SampleEpisode(t.Context(), rules, start, seed, 29, 128, .6, policy, baseline)
			if err != nil {
				t.Fatal(err)
			}
			if calls == 0 || calls != requests || calls != len(got.Critic) || calls != len(got.Advantage)+len(got.Strategy) {
				t.Fatalf("wrong row counts or extra model calls: %d / %d / %d", calls, requests, len(got.Critic))
			}
			var nextAdv, nextStrategy int
			for j, row := range got.Critic {
				actor := seen[j]
				if row.Current.View.Legal != actor.Legal || row.Current.View.Globals[9] != actor.Globals[9] {
					t.Fatal("critic input does not describe the acting player's grid")
				}
				if j+1 < calls {
					if row.Done || row.Reward != 0 || !proto.Equal(row.NextActor, seen[j+1]) ||
						!proto.Equal(row.Next.View, got.Critic[j+1].Current.View) ||
						row.Next.RelativeActor != got.Critic[j+1].Current.RelativeActor {
						t.Fatal("critic transition mixes the next actor and beneficiary or has a nonterminal reward")
					}
				} else if !row.Done || row.Next.View != nil || row.NextActor != nil || row.Reward != got.Payoff[start.Traverser] {
					t.Fatal("terminal target crossed the hand boundary")
				}
				if row.Current.RelativeActor == 0 {
					adv := got.Advantage[nextAdv]
					nextAdv++
					if !proto.Equal(actor, adv.Observation) || !closeTo(adv.Target[1], 0) {
						t.Fatal("Advantage target must be from the focal decision, centered on its fixed call policy")
					}
					verifiedExploration = verifiedExploration || row.Action != 1
				} else {
					s := got.Strategy[nextStrategy]
					nextStrategy++
					if row.Action != 1 || s.Iteration != 29 || s.Policy != (Distribution{0, 1}) || !proto.Equal(actor, s.Observation) {
						t.Fatal("an opponent explored or supplied an invalid strategy sample")
					}
				}
			}
			if !closeTo(got.Payoff[0]+got.Payoff[1]+got.Payoff[2], 0) ||
				start.Boundary.Stacks[1] == 0 && got.Payoff[1] != 0 {
				t.Fatalf("bad chip delta: %v", got.Payoff)
			}
		}
		if !verifiedExploration {
			t.Fatal("did not exercise a sampled action with zero target-policy mass")
		}
	}
}

func TestEpisodeDoesNotReturnPartialRows(t *testing.T) {
	r := testRules(t)
	b := poker.HandBoundary{Hand: 1, Button: 0, Stacks: [3]int{500, 500, 500}}
	// With the non-traverser opening with a call, the hand must not settle.
	start := Start{b, 2}
	out, err := SampleEpisode(t.Context(), r, start, 912, 1, 1, .6, alwaysCall, nil)
	if !errors.Is(err, ErrHandLimit) || out.Advantage != nil || out.Strategy != nil || out.Critic != nil {
		t.Fatalf("decision guard kept a partial episode: %+v, %v", out, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	policy := func(ctx context.Context, obs *wire.Observation) (Distribution, error) {
		cancel()
		return alwaysCall(ctx, obs)
	}
	out, err = SampleEpisode(ctx, r, start, 912, 1, 128, .6, policy, nil)
	if !errors.Is(err, context.Canceled) || out.Advantage != nil || out.Strategy != nil || out.Critic != nil {
		t.Fatalf("cancellation kept a partial episode: %+v, %v", out, err)
	}
}

func TestForcedHandRemainsACompletedEpisode(t *testing.T) {
	r := testRules(t)
	start := Start{poker.HandBoundary{Hand: 32, Button: 1, Clock: 4800, Stacks: [3]int{0, 5, 1495}}, 1}
	policy := func(context.Context, *wire.Observation) (Distribution, error) {
		t.Fatal("forced hand must not invent a decision")
		return Distribution{}, nil
	}
	ep, err := SampleEpisode(t.Context(), r, start, 17, 1, 32, .6, policy, nil)
	if err != nil || len(ep.Advantage)+len(ep.Strategy)+len(ep.Critic) != 0 || ep.Payoff[0] != 0 ||
		!closeTo(ep.Payoff[1]+ep.Payoff[2], 0) {
		t.Fatalf("forced hand settlement: %+v, %v", ep, err)
	}
}
