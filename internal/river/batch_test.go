package river

import (
	"context"
	"math"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type fakeBatch struct {
	fn    cfr.Agent
	calls int
	rows  int
}

func (f *fakeBatch) InferBatch(ctx context.Context, states []poker.State) ([]cfr.Distribution, error) {
	f.calls++
	f.rows += len(states)
	out := make([]cfr.Distribution, len(states))
	for i, s := range states {
		d, err := f.fn(ctx, s, nil)
		if err != nil {
			return nil, err
		}
		out[i] = d
	}
	return out, nil
}

// The batched range likelihood must be exactly the per-state computation, just
// with one call instead of one request per hand.
func TestBatchLikelihoodMatchesPerState(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	s, err := Fixture(rules, 123, 0)
	if err != nil {
		t.Fatal(err)
	}
	view, err := s.RiverPublic()
	if err != nil {
		t.Fatal(err)
	}
	hands := handsOn(view.Board)
	actions := evidence(view.Prefix, 0)
	if len(actions) == 0 {
		t.Skip("fixture carries no postflop evidence")
	}
	fake := func(ctx context.Context, st poker.State, _ []byte) (cfr.Distribution, error) {
		var d cfr.Distribution
		_, mask := st.Grid()
		hole := st.OwnHole()
		for i := 0; i < poker.ActionCount; i++ {
			if mask&(1<<i) != 0 {
				d[i] = 0.2 + 0.001*float64(hole[0]) + 0.01*float64(i)
			}
		}
		return d, nil
	}
	want, err := likelihood(context.Background(), fake, nil, hands, actions, 8)
	if err != nil {
		t.Fatal(err)
	}
	batched := &fakeBatch{fn: fake}
	have, err := likelihood(context.Background(), fake, batched, hands, actions, 8)
	if err != nil {
		t.Fatal(err)
	}
	if batched.calls != 1 {
		t.Fatalf("batch calls = %d, want 1", batched.calls)
	}
	if batched.rows != len(hands)*len(actions) {
		t.Fatalf("batch rows = %d, want %d", batched.rows, len(hands)*len(actions))
	}
	for p := range want {
		for i := range want[p] {
			if math.Abs(want[p][i]-have[p][i]) > 1e-12 {
				t.Fatalf("player %d hand %d: batched %.15f != per-state %.15f", p, i, have[p][i], want[p][i])
			}
		}
	}
}
