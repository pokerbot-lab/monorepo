package cfr

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Exhaust all hero branches directly. Opponent behavior is deterministic to
// make the expected tree independent of the sampler or stack implementation.
func TestFullTournamentRegretMatchesTerminalActionTree(t *testing.T) {
	rules := poker.Rules{ID: "full-regret-oracle", StartingStack: 5, LevelSeconds: 9, HandOverheadSeconds: 1,
		ActionSeconds: 1, Levels: [][2]int{{1, 2}, {2, 4}, {5, 10}, {15, 15}}, ExactBlindClock: true}
	const batch = 24
	var across, late, hu uint64
	total := float64(poker.Seats * rules.StartingStack)
	mustNext := func(s poker.State, a poker.Action) poker.State {
		next, err := s.Next(a)
		if err != nil {
			t.Fatal(err)
		}
		return next
	}
	pick := func(s poker.State, mask uint16) int {
		if s.Hand > 1 && mask&(1<<5) != 0 {
			return 5
		}
		return 1
	}
	agent := func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
		_, legal := s.Grid()
		var p Distribution
		p[pick(s, legal)] = 1
		return p, nil
	}
	table := Table{agent, agent, agent}
	for seed := uint64(1); seed <= batch; seed++ {
		root := poker.New(rules, seed)
		seat := root.Actor
		wantStats := FullRegretStats{DealtHands: uint64(root.Hand)}
		var want, got []Example
		var expectedExtraLeaves uint64
		var oracle func(poker.State) float64
		oracle = func(s poker.State) float64 {
			if s.Terminal() || s.Players[seat].Finish != 0 {
				if float64(s.Players[seat].Stack) == total {
					wantStats.WinLeaves++
					return 1
				}
				if s.Players[seat].Stack != 0 {
					t.Fatal("terminal oracle found neither winner nor eliminated player")
				}
				wantStats.LossLeaves++
				return 0
			}
			actions, legal := s.Grid()
			p := pick(s, legal)
			child := func(i int) float64 {
				n := mustNext(s, actions[i])
				wantStats.DealtHands += uint64(n.Hand - s.Hand)
				return oracle(n)
			}
			if s.Actor != seat {
				return child(p)
			}
			var q [poker.ActionCount]float64
			for i := range actions {
				if legal&(1<<i) != 0 {
					q[i] = child(i)
				}
			}
			target := make([]float32, poker.ActionCount)
			for i := range target {
				if legal&(1<<i) != 0 {
					target[i] = float32(q[i] - q[p])
				}
			}
			ob, err := Observation(s)
			if err != nil {
				t.Fatal(err)
			}
			want = append(want, Example{Observation: ob, Target: target, Iteration: 4})
			wantStats.ExamplesByHand[RegretHandBand(s.Hand)]++
			wantStats.MaxLabelHand = max(wantStats.MaxLabelHand, uint64(s.Hand))
			expectedExtraLeaves += uint64(bits.OnesCount16(legal) - 1)
			if s.Active() == 2 {
				hu++
			}
			if s.Hand > 1 {
				for i, regret := range target {
					if i != p && regret != 0 {
						late++
					}
				}
			}
			return q[p]
		}
		wantV := oracle(root)
		counts := &Counters{}
		result, err := RegretRootScheduled(t.Context(), rules, seed, seat, 4, table, nil, NewRolloutPool(8),
			RegretSchedule{FullTournament: true}, counts, func(row Example) error {
				got = append(got, row)
				return nil
			})
		if err != nil || !result.Reached || result.TargetHand != 0 || math.Abs(result.Value-wantV) > 1e-9 ||
			counts.Cuts.Load() != 0 || result.FullRegret == nil || *result.FullRegret != wantStats ||
			!result.FullRegret.Valid(1, uint64(len(got)), counts.Nodes.Load()) || !reflect.DeepEqual(got, want) ||
			wantStats.WinLeaves+wantStats.LossLeaves != 1+expectedExtraLeaves {
			t.Fatalf("seed %d: result %+v, got %d rows vs %d; exact stats %+v: %v",
				seed, result, len(got), len(want), wantStats, err)
		}
		across += uint64(len(got))
	}
	if across == 0 || late == 0 || hu == 0 {
		t.Fatal("fixture must check decisions with nonzero regret beyond hand one and in HU")
	}
	t.Logf("exact agreement on %d decisions over %d trees; %d HU decisions and %d nonzero regrets on off-policy later actions",
		across, batch, hu, late)
}

// Run with -benchtime=1x to compare the same ordinary Spin roots. The
// deadline cancels the attempt; it never substitutes an estimated payoff.
func BenchmarkTournamentRegretWork(b *testing.B) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		b.Fatal(err)
	}
	rules.ExactBlindClock = true
	table := Table{Random, Random, Random}
	var seeds []uint64
	for seed := uint64(1); len(seeds) < 2; seed++ {
		hero := poker.New(rules, seed).Actor
		if wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(hero)))) == 1 {
			seeds = append(seeds, seed)
		}
	}
	for _, seed := range seeds {
		seat := poker.New(rules, seed).Actor
		for _, full := range []bool{false, true} {
			mode := "first-hand"
			if full {
				mode = "full-tree"
			}
			b.Run(fmt.Sprintf("seed-%d/%s", seed, mode), func(b *testing.B) {
				var nodes, rows, completed uint64
				for b.Loop() {
					ctx, cancel := context.WithTimeout(b.Context(), 3*time.Second)
					c := &Counters{}
					result, err := RegretRootScheduled(ctx, rules, seed, seat, 1, table, nil, nil,
						RegretSchedule{Wide: !full, FullTournament: full}, c, func(Example) error { return nil })
					cancel()
					nodes += c.Nodes.Load()
					rows += c.Examples.Load()
					if err == nil && result.Reached {
						completed++
						continue
					}
					if !full || !errors.Is(err, context.DeadlineExceeded) || result.FullRegret != nil {
						b.Fatalf("invalid work measurement: %+v / %v", result, err)
					}
				}
				b.ReportMetric(float64(nodes)/float64(b.N), "visited-nodes/root")
				b.ReportMetric(float64(rows)/float64(b.N), "emitted-rows/root")
				b.ReportMetric(float64(completed)/float64(b.N), "completed/root")
			})
		}
	}
}
