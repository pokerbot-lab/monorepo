package cfr

import (
	"context"
	"math"
	"testing"
	"time"

	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func valueRules(t *testing.T) poker.Rules {
	t.Helper()
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestValueMasksBustedSeatAndChecksProfile(t *testing.T) {
	ctx := context.Background()
	s := poker.NewHeadsUp(valueRules(t), 9, 900, 1)
	b, err := PublicBoundary(s)
	if err != nil {
		t.Fatal(err)
	}
	eliminated := s.RelativeSeat(2)
	batcher := neural.NewBatcher(ctx, neural.Config{BatchSize: 1, QueueSize: 1, MaxWait: time.Millisecond},
		func(context.Context, *wire.Model, [][]byte) ([]neural.Vector, error) {
			var logits neural.Vector
			logits[eliminated], logits[4] = 1e6, 1e6
			return []neural.Vector{logits}, nil
		})
	defer batcher.Close()
	checkpoint := &wire.Model{Id: "value1", Head: "value", ProfileId: "teacher1"}
	if _, err := BindBoundaryModel(batcher, checkpoint, "teacher2"); err == nil {
		t.Fatal("accepted stale Value checkpoint for a changed teacher")
	}
	m, err := BindBoundaryModel(batcher, checkpoint, "teacher1")
	if err != nil {
		t.Fatal(err)
	}
	p, err := m.Predict(ctx, b)
	if err != nil || p[eliminated] != 0 || math.Abs(p[0]+p[1]+p[2]-1) > 1e-12 {
		t.Fatalf("invalid distribution: %v, %v", p, err)
	}
	for seat := range 2 {
		v, err := m.Continuation(ctx, s, seat, 0, &Counters{})
		if err != nil || v != 0.5 {
			t.Fatalf("bad seat probability: %v, %v", v, err)
		}
	}
}

func TestValueCutoffPreservesRegretTree(t *testing.T) {
	ctx, rules := context.Background(), valueRules(t)
	profile := Table{Random, Random, Random}
	var roll, cut Counters
	var callbacks uint64
	for seed := uint64(1); seed <= 16; seed++ {
		seat := int(seed % poker.Seats)
		collect := func(Example) error { return nil }
		r, err := RegretRoot(ctx, rules, seed, seat, 1, profile, nil, &roll, collect)
		if err != nil {
			t.Fatal(err)
		}
		m, err := RegretRoot(ctx, rules, seed, seat, 1, profile,
			func(_ context.Context, s poker.State, got int, _ uint64, _ *Counters) (float64, error) {
				callbacks++
				if s.Terminal() || s.Players[got].Finish != 0 || got != seat {
					t.Fatal("terminal or eliminated seat sent to the Value model")
				}
				if _, ok := s.Boundary(); !ok {
					t.Fatal("non-boundary sent to Value")
				}
				return 0.4, nil
			}, &cut, collect)
		if err != nil {
			t.Fatal(err)
		}
		if r.Reached != m.Reached || m.Value < 0 || m.Value > 1 {
			t.Fatalf("invalid paired estimates: %v vs %v", r, m)
		}
	}
	if callbacks == 0 || callbacks != cut.Cuts.Load() || cut.Cuts.Load() != roll.Cuts.Load() ||
		cut.Nodes.Load() >= roll.Nodes.Load() || cut.Examples.Load() != roll.Examples.Load() {
		t.Fatal("cutoff changed the sampled regret tree or failed to skip rollouts")
	}
}

func TestValueRolloutLabelsOnlyLiveWinners(t *testing.T) {
	n := 0
	for seed := uint64(1); seed <= 32; seed++ {
		err := ValueRoot(context.Background(), valueRules(t), seed, Table{Random, Random, Random}, &Counters{},
			func(s ValueSample) error {
				n++
				row := s.Example()
				if s.Live&(1<<s.Winner) == 0 || row.Target[s.Winner] != 1 ||
					math.Abs(s.ChipShare[0]+s.ChipShare[1]+s.ChipShare[2]-1) > 1e-12 {
					t.Fatalf("invalid winner or chip share: %+v", s)
				}
				return nil
			})
		if err != nil {
			t.Fatal(err)
		}
	}
	if n == 0 {
		t.Fatal("no Value labels generated")
	}
}
