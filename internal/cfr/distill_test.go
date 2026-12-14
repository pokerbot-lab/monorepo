package cfr

import (
	"bytes"
	"context"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func TestVisitStrategyRootUsesExactlyTheTrainingTrajectory(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	snaps := []Snapshot{{Agent: Random, Weight: 1}, {Agent: Heuristic("pressure"), Weight: 2}}
	for _, seat := range []int{-1, 1} {
		var original, visited Counters
		var examples []Example
		emit := func(e Example) error { examples = append(examples, e); return nil }
		table := Table{Random, Random, Random}
		ctx := context.Background()
		if seat < 0 {
			err = StrategyRoot(ctx, rules, 42, snaps, &original, emit)
		} else {
			err = FocalStrategyRoot(ctx, rules, 42, snaps, table, seat, &original, emit)
		}
		if err != nil {
			t.Fatal(err)
		}
		i := 0
		err = VisitStrategyRoot(ctx, rules, 42, snaps, table, seat, &visited, func(d StrategyDecision) error {
			if i >= len(examples) || !bytes.Equal(examples[i].Observation, d.Observation) || d.Active < 2 || d.Active > 3 {
				t.Fatal("visitor changed the teacher trajectory")
			}
			for a, p := range d.Target {
				if float32(p) != examples[i].Target[a] || p > 0 && d.Legal&(1<<a) == 0 {
					t.Fatal("visitor labels differ from training targets")
				}
			}
			i++
			return nil
		})
		if err != nil || i == 0 || i != len(examples) || visited.Nodes.Load() != original.Nodes.Load() {
			t.Fatalf("visited %d/%d decisions: %v", i, len(examples), err)
		}
	}
}

func TestFocalAverageWeightsASnapshotByItsTrajectoryReach(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	call := func(context.Context, poker.State, []byte) (Distribution, error) {
		return Distribution{1: 1}, nil
	}
	fold := func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
		_, legal := s.Grid()
		if legal&1 != 0 {
			return Distribution{0: 1}, nil
		}
		return Distribution{1: 1}, nil
	}
	var observed [2]int
	for seed := uint64(1); seed <= 32; seed++ {
		s := poker.New(rules, seed)
		light := poker.RNG(poker.Seed(seed, 30)).IntN(3) == 0
		flop := false
		err := FocalStrategyRoot(t.Context(), rules, seed, []Snapshot{{Agent: fold, Weight: 1}, {Agent: call, Weight: 2}},
			Table{call, call, call}, s.Actor, &Counters{}, func(e Example) error {
				var obs wire.Observation
				if err := proto.Unmarshal(e.Observation, &obs); err != nil {
					return err
				}
				if (e.Target[0] > 0) != (light && obs.Legal&1 != 0) || e.Iteration != 1 {
					t.Fatal("distillation resampled teachers or weighted an already weighted draw")
				}
				flop = flop || obs.Globals[2] == 1 && obs.Globals[0] == 1
				return nil
			})
		if err != nil || flop == light {
			t.Fatalf("flop labels did not respect trajectory reach: seed=%d light=%t err=%v", seed, light, err)
		}
		if light {
			observed[0]++
		} else {
			observed[1]++
		}
	}
	if observed[0] == 0 || observed[1] == 0 {
		t.Fatal("the fixture did not visit both snapshots")
	}
}

func TestFocalDistillationDoesNotCopyOpponentTargets(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	var counters Counters
	teacherCalls, opponentCalls := 0, 0
	teacher := func(context.Context, poker.State, []byte) (Distribution, error) {
		teacherCalls++
		return Distribution{0, 1}, nil
	}
	opponent := func(ctx context.Context, s poker.State, obs []byte) (Distribution, error) {
		opponentCalls++
		return Random(ctx, s, obs)
	}
	emit := func(e Example) error {
		if e.Target[1] != 1 || len(e.Observation) == 0 {
			t.Fatal("received a target from an opponent instead of the focal teacher")
		}
		return nil
	}
	for i := range 12 {
		err := FocalStrategyRoot(context.Background(), rules, uint64(i), []Snapshot{{Agent: teacher, Weight: 1}},
			Table{opponent, opponent, opponent}, i%poker.Seats, &counters, emit)
		if err != nil {
			t.Fatal(err)
		}
	}
	if teacherCalls == 0 || opponentCalls == 0 || counters.Examples.Load() != uint64(teacherCalls) ||
		counters.Nodes.Load() != uint64(teacherCalls+opponentCalls) || counters.Games.Load() != 12 {
		t.Fatal("unexpected distillation or rollout accounting")
	}
}
