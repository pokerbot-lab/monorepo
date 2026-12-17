package cfr

import (
	"context"
	"fmt"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// This fixture is conditional on a fixed deal stream. Independently enumerate
// the remaining tournament's action probabilities and score from terminal
// stacks, not Winner(), Regrets(), External(), or a learned Value.
type shortTournamentOracle struct {
	seat, chips       int
	mixedAfterHandOne bool
	cuts, hu          bool
}

func (o *shortTournamentOracle) weights(s poker.State, mask uint16) (w [poker.ActionCount]int, total int) {
	if s.Hand == 1 || !o.mixedAfterHandOne {
		a := 1
		if s.Hand > 1 && mask&(1<<5) != 0 {
			a = 5
		}
		w[a] = 1
		return w, 1
	}
	for a := range w {
		if mask&(1<<a) != 0 {
			w[a] = a + 1
			total += w[a]
		}
	}
	return w, total
}

func (o *shortTournamentOracle) value(s poker.State, depth int) (float64, error) {
	if depth > 128 {
		return 0, fmt.Errorf("test tournament did not exhaust its reduced action tree")
	}
	o.cuts = o.cuts || s.Hand > 1
	o.hu = o.hu || s.Active() == 2
	if s.Terminal() {
		for _, p := range s.Players {
			if p.Paid != 0 || p.Stack != 0 && p.Stack != o.chips {
				return 0, fmt.Errorf("invalid terminal chip outcome: %v", s.Players)
			}
		}
		return float64(s.Players[o.seat].Stack) / float64(o.chips), nil
	}
	actions, mask := s.Grid()
	w, total := o.weights(s, mask)
	var sum float64
	for a, weight := range w {
		if weight == 0 {
			continue
		}
		next, err := s.Next(actions[a])
		if err != nil {
			return 0, err
		}
		v, err := o.value(next, depth+1)
		if err != nil {
			return 0, err
		}
		sum += float64(weight) * v
	}
	return sum / float64(total), nil
}

// Enumerate first-hand decisions that should be recorded. Every branch of
// the hero is visited, although only check/call has positive baseline weight.
func (o *shortTournamentOracle) labels(s poker.State, out map[string]Targets) error {
	if s.Terminal() || s.Hand != 1 || s.Players[o.seat].Finish != 0 {
		return nil
	}
	grid, mask := s.Grid()
	if s.Actor != o.seat {
		next, err := s.Next(poker.Action{Kind: poker.CheckCall})
		if err != nil {
			return err
		}
		return o.labels(next, out)
	}
	var values [poker.ActionCount]float64
	for i, a := range grid {
		if mask&(1<<i) == 0 {
			continue
		}
		next, err := s.Next(a)
		if err != nil {
			return err
		}
		if values[i], err = o.value(next, 0); err != nil {
			return err
		}
		if err := o.labels(next, out); err != nil {
			return err
		}
	}
	var target Targets
	for i, v := range values {
		if mask&(1<<i) != 0 {
			target[i] = float32(v - values[1])
		}
	}
	raw, err := Observation(s)
	if err != nil {
		return err
	}
	out[string(raw)] = target
	return nil
}

func TestTournamentRegretAgainstIndependentActionTree(t *testing.T) {
	rules := poker.Rules{ID: "regret-oracle", StartingStack: 5, LevelSeconds: 9, HandOverheadSeconds: 1,
		ActionSeconds: 1, Levels: [][2]int{{1, 2}, {2, 4}, {5, 10}, {15, 15}}, ExactBlindClock: true}
	for _, tc := range []struct {
		name  string
		mixed bool
	}{{"terminal_rollout", false}, {"exact_stochastic_continuation", true}} {
		t.Run(tc.name, func(t *testing.T) {
			var checked, positive, negative, fractional int
			var hu, cut bool
			for seed := uint64(1); seed <= 32; seed++ {
				start := poker.New(rules, seed)
				seat := start.Actor
				if wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(seat)))) != 1 {
					continue
				}
				oracle := shortTournamentOracle{seat: seat, chips: 15, mixedAfterHandOne: tc.mixed}
				expected := make(map[string]Targets)
				if err := oracle.labels(start, expected); err != nil {
					t.Fatal(err)
				}
				wantRoot, err := oracle.value(start, 0)
				if err != nil {
					t.Fatal(err)
				}
				hu, cut = hu || oracle.hu, cut || oracle.cuts
				agent := func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
					_, mask := s.Grid()
					w, total := oracle.weights(s, mask)
					var p Distribution
					for i, n := range w {
						p[i] = float64(n) / float64(total)
					}
					return p, nil
				}
				var continuation Continuation
				if tc.mixed {
					continuation = func(_ context.Context, s poker.State, gotSeat int, _ uint64, _ *Counters) (float64, error) {
						if gotSeat != seat || s.Hand <= 1 {
							return 0, fmt.Errorf("continuation saw wrong seat or hand")
						}
						return oracle.value(s, 0)
					}
				}
				out, err := RegretRootScheduled(t.Context(), rules, seed, seat, 3, Table{agent, agent, agent},
					continuation, nil, RegretSchedule{Wide: true}, &Counters{}, func(e Example) error {
						key := string(e.Observation)
						want, ok := expected[key]
						if !ok || e.Iteration != 3 || len(e.Target) != len(want) {
							return fmt.Errorf("unexpected or repeated regret row")
						}
						delete(expected, key)
						for a, v := range e.Target {
							if math.Abs(float64(v-want[a])) > 1e-7 {
								return fmt.Errorf("slot %d target %g, exact %g", a, v, want[a])
							}
							if want[a] > 0 {
								positive++
							} else if want[a] < 0 {
								negative++
							}
							if want[a] != 0 && math.Abs(float64(want[a])) < 1 {
								fractional++
							}
						}
						checked++
						return nil
					})
				if err != nil || !out.Reached || math.Abs(out.Value-wantRoot) > 1e-12 || len(expected) != 0 {
					t.Fatalf("seed %d: result %+v, want %.9f, missing rows %d: %v", seed, out, wantRoot, len(expected), err)
				}
			}
			if checked < 100 || positive == 0 || negative == 0 || !hu || !cut || tc.mixed && fractional == 0 {
				t.Fatalf("weak fixture: %d rows, +/- %d/%d, fractional %d, HU/cut %t/%t",
					checked, positive, negative, fractional, hu, cut)
			}
			t.Logf("checked %d decisions; positive/negative/fractional legal targets: %d/%d/%d",
				checked, positive, negative, fractional)
		})
	}
}
