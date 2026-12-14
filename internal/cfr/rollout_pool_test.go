package cfr

import (
	"context"
	"errors"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestParallelContinuationLeavesActuallyOverlap(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	pool := NewRolloutPool(2)
	var started atomic.Int32
	both := make(chan struct{})
	describe := func(_ context.Context, state int) (Node[int], error) {
		if state == 0 {
			return Node[int]{Actor: 0, Legal: 0b11, Probability: Distribution{0.5, 0.5},
				Child: func(a int) (int, error) { return a + 1, nil }}, nil
		}
		return Node[int]{Leaf: true, resolve: func(ctx context.Context) (float64, error) {
			if started.Add(1) == 2 {
				close(both)
			}
			select {
			case <-both:
				return float64(state - 1), nil
			case <-ctx.Done():
				return 0, ctx.Err()
			}
		}}, nil
	}
	var output []Targets
	v, err := externalRollouts(ctx, 0, 0, poker.RNG(14), pool, describe, func(int) (func(Targets) error, error) {
		return func(r Targets) error { output = append(output, r); return nil }, nil
	})
	if err != nil || v != 0.5 || !reflect.DeepEqual(output, []Targets{{-0.5, 0.5}}) || pool.Started() != 2 {
		t.Fatalf("parallel leaves did not complete together: %v %v %v", v, err, output)
	}
	if len(pool.slots) != 0 {
		t.Fatal("continuation slots leaked")
	}
}

func TestParallelContinuationsPreserveRegretTargetsAndOrder(t *testing.T) {
	ctx := t.Context()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	profile := Table{Random, Heuristic("pressure"), Heuristic("pushfold")}
	pool := NewRolloutPool(8)
	for i := range 32 {
		seed := poker.Seed(34, uint64(i))
		serial, parallel := &Counters{}, &Counters{}
		var before, after []Example
		a, err := RegretRoot(ctx, rules, seed, i%poker.Seats, 7, profile, nil, serial,
			func(e Example) error { before = append(before, e); return nil })
		if err != nil {
			t.Fatal(err)
		}
		b, err := RegretRootWithRollouts(ctx, rules, seed, i%poker.Seats, 7, profile, nil, pool, parallel,
			func(e Example) error { after = append(after, e); return nil })
		if err != nil {
			t.Fatal(err)
		}
		if a != b || !reflect.DeepEqual(before, after) || serial.Nodes.Load() != parallel.Nodes.Load() ||
			serial.Cuts.Load() != parallel.Cuts.Load() || serial.Games.Load() != parallel.Games.Load() {
			t.Fatalf("parallel scheduling changed root seed %d", seed)
		}
	}
	if pool.Started() == 0 || len(pool.slots) != 0 {
		t.Fatalf("expected real async work and clean shutdown: %d completed, %d active", pool.Started(), len(pool.slots))
	}
}

func TestParallelContinuationFailureCancelsSiblings(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	pool := NewRolloutPool(2)
	ready := make(chan struct{})
	aborted := make(chan struct{})
	stop := errors.New("inference disconnected")
	describe := func(_ context.Context, state int) (Node[int], error) {
		if state == 0 {
			return Node[int]{Actor: 0, Legal: 0b11, Probability: Distribution{0.5, 0.5},
				Child: func(a int) (int, error) { return a + 1, nil }}, nil
		}
		return Node[int]{Leaf: true, resolve: func(ctx context.Context) (float64, error) {
			if state == 1 {
				close(ready)
				<-ctx.Done()
				close(aborted)
				return 0, ctx.Err()
			}
			select {
			case <-ready:
				return 0, stop
			case <-ctx.Done():
				return 0, ctx.Err()
			}
		}}, nil
	}
	_, err := externalRollouts(ctx, 0, 0, poker.RNG(14), pool, describe, func(int) (func(Targets) error, error) {
		return func(Targets) error { t.Error("training target escaped after failed continuation"); return nil }, nil
	})
	if !errors.Is(err, stop) || len(pool.slots) != 0 {
		t.Fatalf("failed continuation leaked workers or lost its error: %v", err)
	}
	select {
	case <-aborted:
	default:
		t.Fatal("sibling continued after the root returned")
	}
}

func TestDeferredReductionsCanFlushBeforeRootCompletes(t *testing.T) {
	describe := func(_ context.Context, state int) (Node[int], error) {
		if state <= 0 {
			return Node[int]{Leaf: true, resolve: func(context.Context) (float64, error) {
				return float64((-state) % 2), nil
			}}, nil
		}
		return Node[int]{Actor: 0, Legal: 0b11, Probability: Distribution{0.5, 0.5},
			Child: func(a int) (int, error) {
				if a == 0 {
					return state - 1, nil
				}
				return -state, nil
			}}, nil
	}
	type row struct {
		node    int
		targets Targets
	}
	const depth = 2*reductionLimit + 1
	var expected, got []row
	value, err := External(t.Context(), depth, 0, poker.RNG(0), describe, func(n int, targets Targets) error {
		expected = append(expected, row{n, targets})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	parallel, err := externalRollouts(t.Context(), depth, 0, poker.RNG(0), NewRolloutPool(8), describe,
		func(n int) (func(Targets) error, error) {
			return func(targets Targets) error { got = append(got, row{n, targets}); return nil }, nil
		})
	if err != nil || parallel != value || len(got) != depth || !reflect.DeepEqual(expected, got) {
		t.Fatalf("flushing reduced the wrong dependency or reordered examples: %v %v", parallel, err)
	}
}
