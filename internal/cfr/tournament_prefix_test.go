package cfr

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func TestLateRegretCollectionOnlySeesTheSampledHeroPrefix(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	// A seeded, independently replayed first hand has two legal hero
	// prefixes. Against always-call opponents both reach hand two, but
	// with different hero stacks. Each behavior gives the other zero mass.
	var seed uint64
	var seat int
	var stacks [2]int
	for candidate := uint64(1); candidate <= 256; candidate++ {
		s := poker.New(r, candidate)
		if wideRegretTarget(poker.RNG(poker.Seed(candidate, 22, uint64(s.Actor)))) != 2 {
			continue
		}
		for branch := range stacks {
			next := s
			for next.Hand == 1 {
				a := poker.Action{Kind: poker.CheckCall}
				if branch == 0 && next.Actor == s.Actor {
					a.Kind = poker.Fold
				}
				next, err = next.Next(a)
				if err != nil {
					t.Fatal(err)
				}
			}
			stacks[branch] = next.Players[s.Actor].Stack + next.Players[s.Actor].Paid
		}
		if stacks[0] != stacks[1] {
			seed, seat = candidate, s.Actor
			break
		}
	}
	if seed == 0 {
		t.Fatal("missing two-hand fixture")
	}
	for branch, wantStack := range stacks {
		caller := func(_ context.Context, _ poker.State, _ []byte) (Distribution, error) {
			return Distribution{1: 1}, nil
		}
		var profile = Table{caller, caller, caller}
		if branch == 0 {
			profile[seat] = func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
				if s.Hand == 1 {
					return Distribution{0: 1}, nil
				}
				return Distribution{1: 1}, nil
			}
		}
		// The continuation is deliberately cheap here; values are not
		// used by this coverage test and this is never a training label.
		stop := func(_ context.Context, _ poker.State, _ int, _ uint64, _ *Counters) (float64, error) {
			return 0, nil
		}
		n := 0
		root, err := RegretRootWithHandSchedule(t.Context(), r, seed, seat, 1, profile, stop, nil, true, &Counters{},
			func(e Example) error {
				var obs wire.Observation
				if err := proto.Unmarshal(e.Observation, &obs); err != nil {
					return err
				}
				if obs.Globals[2] != 2 || int(obs.Globals[16]+obs.Globals[17]) != wantStack {
					t.Fatal("unexpected second-hand state from the hero prefix")
				}
				n++
				return nil
			})
		if err != nil || !root.Reached || root.TargetHand != 2 || n == 0 {
			t.Fatalf("no late regrets for branch %d: %+v, rows=%d, err=%v", branch, root, n, err)
		}
	}
}

func TestExactTwoHandOracleOwnReachCanReverseTheProjectedRanking(t *testing.T) {
	// A tiny two-hand oracle. Two distinct first-hand hero actions lead
	// to the same *recorded* observation. Each second-hand action can
	// win in a subset of five equally likely deals. This table is independent
	// of the sampler and the simulated training labels.
	wins := [2][2]int{{4, 1}, {0, 5}}
	proposal, reference, err := prefixProposal(Distribution{0: 1}, 0b11, .25)
	if err != nil {
		t.Fatal(err)
	}
	var exact, onPolicy, corrected [2]float64
	for branch, counts := range wins {
		// Artificial exploratory behavior over the first-hand prefix. The
		// expectation of the importance-corrected traversal enumerates all
		// eight sampler outcomes; action counts differ but its target must not.
		multiplicity := int(8 * proposal[branch])
		if multiplicity != [2]int{7, 1}[branch] || reference[branch] != .5 {
			t.Fatal("the real sampler does not match the exact test distribution")
		}
		for a, n := range counts {
			value := float64(n) / 5
			exact[a] += reference[branch] * value // Equal weight on both legal prefixes.
			if branch == 0 {
				onPolicy[a] += value
			}
			for range multiplicity {
				corrected[a] += (reference[branch] / proposal[branch]) * value / 8
			}
		}
	}
	if math.Abs(exact[0]-.4) > 1e-12 || math.Abs(exact[1]-.6) > 1e-12 ||
		onPolicy[0] <= onPolicy[1] || exact[0] >= exact[1] {
		t.Fatalf("oracle failed to distinguish own-reach bias: %v / %v", exact, onPolicy)
	}
	for i, v := range corrected {
		if math.Abs(v-exact[i]) > 1e-12 {
			t.Fatalf("full-support correction disagrees with enumeration: %v / %v", corrected, exact)
		}
	}
}

func TestPrefixProbeKeepsTheHandDrawAndDoesNotResampleUnchangedPaths(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	call := func(_ context.Context, _ poker.State, _ []byte) (Distribution, error) {
		return Distribution{1: 1}, nil
	}
	n := 0
	for seed := uint64(1); seed <= 256; seed++ {
		seat := int(seed % poker.Seats)
		table := Table{call, call, call}
		p, err := ProbeRegretPrefixes(t.Context(), r, seed, seat, table, .25, PrefixPreceding)
		if err != nil {
			t.Fatal(err)
		}
		a, b := p.Baseline, p.Explored
		first, err := ProbeRegretPrefixes(t.Context(), r, seed, seat, table, .25, PrefixFirst)
		if err != nil || first.TargetHand != p.TargetHand || first.Baseline.public != a.public ||
			first.Baseline.Reached != a.Reached || (first.InterventionHand == 1) != (p.TargetHand > 1) {
			t.Fatal("selecting an earlier intervention shifted the on-policy control")
		}
		if p.TargetHand == 1 || a.Choice == nil {
			if b.Choice != nil || a.Reached != b.Reached || p.ChangedBoundary {
				t.Fatal("changed an ineligible trajectory")
			}
			continue
		}
		if a.Choice.Slot == b.Choice.Slot {
			if a.Reached != b.Reached || p.ChangedBoundary {
				t.Fatal("changed the continuation RNG on an unchanged prefix")
			}
		} else if b.Choice.Base == 0 {
			n++
		}
	}
	if n == 0 {
		t.Fatal("the proposal did not reach any zero-base actions")
	}
}
