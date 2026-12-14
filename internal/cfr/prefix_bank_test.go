package cfr

import (
	"context"
	"slices"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func TestBankSnapshotsAreTakenBeforeCurrentHandPlay(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	const seed uint64 = 83
	seat := poker.New(r, seed).Actor
	passive := func(context.Context, poker.State, []byte) (Distribution, error) { return Distribution{1: 1}, nil }
	table := Table{passive, passive, passive}
	x, err := CollectHandBoundaries(t.Context(), r, seed, seat, 16, table, &Counters{}, nil)
	if err != nil || len(x) < 2 {
		t.Fatalf("bank coverage: %v, %v", x, err)
	}
	for _, got := range x {
		// Reconstruct the same hand with the old preselected-target path:
		// future actions in the long prefix must not influence the snapshot.
		s, err := reachRegretHand(t.Context(), poker.New(r, seed), seat, got.Hand, table,
			poker.RNG(poker.Seed(seed, 20, uint64(seat))), &Counters{}, nil)
		want, ok := s.HandBoundary()
		if err != nil || !ok || want != got {
			t.Fatalf("bank boundary differs at hand %d: %v / %v / %v", got.Hand, got, want, err)
		}
	}
}

func TestBankPrecheckMatchesActualTreeAndTargetsOnlyOneHand(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	// First force both opponents to fold before the BB (no decision),
	// then use general sampled replies and compare the compiled tree.
	fold := func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
		if s.ToCall() > 0 {
			return Distribution{0: 1}, nil
		}
		return Distribution{1: 1}, nil
	}
	fork := func(ctx context.Context, n int, visit Root, emit func(Example) error) error {
		for i := range n {
			if err := visit(ctx, i, emit); err != nil {
				return err
			}
		}
		return nil
	}
	b := poker.HandBoundary{Hand: 15, Clock: 470, Button: 0, Stacks: [3]int{400, 700, 400}}
	for _, table := range []Table{{fold, fold, fold}, {Random, Random, Random}} {
		for seed := uint64(1); seed < 16; seed++ {
			for seat := range poker.Seats {
				ok, err := BankedHandHasDecision(t.Context(), r, b, seed, seat, table)
				if err != nil {
					t.Fatal(err)
				}
				var rows int
				res, err := BankedHandRegretRoot(t.Context(), r, b, seed, seat, 2, table, fork, &Counters{}, nil, func(e Example) error {
					rows++
					var o wire.Observation
					if proto.Unmarshal(e.Observation, &o) != nil || int(o.Globals[2]) != b.Hand || e.Iteration != 2 {
						t.Fatal("banked tree learned a different hand")
					}
					return nil
				})
				if err != nil || !res.Reached || ok != (rows > 0) {
					t.Fatalf("precheck=%v, rows=%d, result=%+v, err=%v", ok, rows, res, err)
				}
			}
		}
	}
}

func TestSupplementalPrefixesMatchNaturalHistoryUntilHU(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	table := Table{Random, Random, Random}
	reachedHU := false
	for seed := uint64(1); seed < 32; seed++ {
		s := poker.New(r, seed)
		counters := &Counters{}
		natural, err := CollectHandBoundaries(t.Context(), r, seed, s.Actor, 20, table, counters, nil)
		if err != nil {
			t.Fatal(err)
		}
		extra, err := CollectThreeMaxBoundaries(t.Context(), r, seed, s.Actor, 20, table, &Counters{})
		if err != nil {
			t.Fatal(err)
		}
		i := slices.IndexFunc(natural, func(b poker.HandBoundary) bool { return b.Active() == 2 })
		if i < 0 {
			i = len(natural)
		} else {
			reachedHU = true
		}
		if !slices.Equal(natural[:i], extra) {
			t.Fatalf("seed %d: natural %v, supplemental %v", seed, natural, extra)
		}
	}
	if !reachedHU {
		t.Fatal("test never reached HU")
	}
}

func TestMatchedHandQuotasPreserveOriginalSchedule(t *testing.T) {
	q := MatchedHandQuotas(16384)
	var early, middle, late int
	for _, n := range q[1:7] {
		early += n
	}
	for _, n := range q[7:10] {
		middle += n
	}
	for _, n := range q[10:] {
		late += n
	}
	if early+middle+late != 16384 || early < 6552 || early > 6555 || late < 1636 || late > 1641 ||
		!slices.Equal(q[7:10], []int{1311, 3605, 3277}) || q[15] != 106 {
		t.Fatalf("distribution changed: early=%d, middle=%v late=%d #15=%d", early, q[7:10], late, q[15])
	}
}
