package traverse

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func matchedJob(t testing.TB, leaf string, g, roots int) (*wire.TraverseJob, map[string]*wire.Model) {
	t.Helper()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	raw, err := json.Marshal(rules)
	if err != nil {
		t.Fatal(err)
	}
	j := &wire.TraverseJob{Kind: "regret", Shard: "matched-fixture", Iteration: int32(g), RulesJson: raw,
		WideRegretHands: true, ExactBlindClock: true, MatchedHandLeaf: leaf}
	models := map[string]*wire.Model{}
	add := func(m *wire.Model) {
		j.Models = append(j.Models, m)
		models[m.Id] = m
	}
	if g > 1 {
		add(&wire.Model{Id: "hero-advantage", Head: "advantage", ExactBlindClock: true, StableAdvantageInference: true})
		var policy []*wire.Model
		for i := range 5 {
			m := &wire.Model{Id: fmt.Sprintf("p%d", i), Head: "policy", ExactBlindClock: true}
			add(m)
			policy = append(policy, m)
			j.MatchedPolicyRoster = append(j.MatchedPolicyRoster, m.Id)
		}
		j.MatchedHeroPolicyId = policy[0].Id
		if leaf == cfr.MatchedValue {
			profile, err := cfr.MatchedValueProfile(rules, policy[0], policy)
			if err != nil {
				t.Fatal(err)
			}
			j.MatchedValueModelId = "hero-value"
			add(&wire.Model{Id: j.MatchedValueModelId, Head: "value", ProfileId: profile})
		}
	}
	for i := range roots {
		ids := make([]string, 3)
		seat := i % 3
		if g > 1 {
			ids[seat], ids[(seat+1)%3], ids[(seat+2)%3] = "hero-advantage", "p1", "p2"
		}
		j.Roots = append(j.Roots, &wire.TraverseRoot{
			Seed: poker.Seed(14883278879397072296, 850, uint64(g), 0, uint64(i), 2), Seat: int32(seat), ModelIds: ids,
		})
	}
	return j, models
}

var matchedPredict = neural.PredictFunc(func(_ context.Context, m *wire.Model, obs []byte) (neural.Vector, error) {
	if m.Head == "value" {
		o := &wire.Observation{}
		if err := proto.Unmarshal(obs, o); err != nil || len(o.Globals) != 32 || o.Globals[2] < 2 ||
			o.Legal != 0 || len(o.History) != 0 || o.ExactBlindClock {
			return neural.Vector{}, fmt.Errorf("not a public continuation boundary")
		}
		for _, card := range o.Cards {
			if card != 0 {
				return neural.Vector{}, fmt.Errorf("Value saw a card")
			}
		}
	}
	return neural.Vector{}, nil // Frozen uniform strategy and equally likely alive winners.
})

func TestMatchedHandArmsAndWireLease(t *testing.T) {
	for _, g := range []int{1, 2} {
		t.Run(fmt.Sprint(g), func(t *testing.T) {
			var base []cfr.Example
			for _, mode := range []string{cfr.MatchedChip, cfr.MatchedRollout, cfr.MatchedValue} {
				j, models := matchedJob(t, mode, g, 48)
				var inline, streamed []cfr.Example
				a, err := Execute(t.Context(), j, matchedPredict, func(e cfr.Example) error {
					inline = append(inline, e)
					return nil
				})
				if err != nil || len(inline) == 0 {
					t.Fatalf("%s fixture: %v", mode, err)
				}
				s := NewScheduledServer(matchedPredict, 4, 0)
				client := pipe(t, s)
				done := make(chan error, 1)
				go func() {
					b, err := s.Run(t.Context(), j, models, func(e cfr.Example) error {
						streamed = append(streamed, e)
						return nil
					})
					if err == nil && !proto.Equal(a, b) {
						err = fmt.Errorf("lease counts %v differ from inline %v", b, a)
					}
					done <- err
				}()
				if err := WorkOnce(t.Context(), client); err != nil {
					t.Fatal(err)
				}
				if err := <-done; err != nil || !reflect.DeepEqual(inline, streamed) {
					t.Fatalf("%s gRPC changed labels or order: %v", mode, err)
				}
				x := a.GetMatchedHand()
				if mode == cfr.MatchedChip {
					base = inline
				} else {
					if len(base) != len(inline) {
						t.Fatal("matched leaf changed tree")
					}
					for i := range base {
						if !bytes.Equal(base[i].Observation, inline[i].Observation) {
							t.Fatalf("%s changed observations", mode)
						}
					}
				}
				switch {
				case mode == cfr.MatchedRollout:
					if x.RolloutLeaves == 0 || x.ValueLeaves != 0 {
						t.Fatal("rollout arm did not continue through frozen Policy")
					}
				case mode == cfr.MatchedValue && g == 1:
					if !reflect.DeepEqual(base, inline) || x.ValueLeaves != 0 {
						t.Fatal("G1 Value must exactly match Chip EV")
					}
				case mode == cfr.MatchedValue && g == 2:
					if x.ValueLeaves == 0 || x.RolloutLeaves != 0 || x.ExactLeaves == 0 {
						t.Fatal("C did not use both exact outcomes and Value boundary estimates")
					}
				}
			}
		})
	}
}

func TestMatchedValueRejectsWrongProfileAndOldProtocol(t *testing.T) {
	j, models := matchedJob(t, cfr.MatchedValue, 2, 8)
	models["hero-value"].ProfileId = "wrong"
	if _, err := Execute(t.Context(), j, matchedPredict, func(cfr.Example) error { return nil }); err == nil {
		t.Fatal("accepted a wrong Value profile")
	}
	s := NewServer(nil, 4)
	client := pipe(t, s)
	done := make(chan error, 1)
	go func() {
		_, err := s.Run(t.Context(), j, models, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: handChipVersion}}); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err == nil {
		t.Fatal("v12 silently accepted a v13 job")
	}
}

func TestWarmMatchedFirstGenerationUsesNonUniformRoster(t *testing.T) {
	j, models := matchedJob(t, cfr.MatchedRollout, 2, 32)
	j.Iteration = 1
	emit := func(cfr.Example) error { return nil }
	if _, err := Execute(t.Context(), j, matchedPredict, emit); err == nil {
		t.Fatal("accepted frozen G1 policies without an explicit warm marker")
	}
	j.MatchedWarmStart = true
	var queriedHeroPolicy, queriedValue bool
	predict := neural.PredictFunc(func(ctx context.Context, m *wire.Model, raw []byte) (neural.Vector, error) {
		queriedHeroPolicy = queriedHeroPolicy || m.Id == j.MatchedHeroPolicyId
		queriedValue = queriedValue || m.Head == "value"
		return matchedPredict.Predict(ctx, m, raw)
	})
	receipt, err := Execute(t.Context(), j, predict, func(e cfr.Example) error {
		if e.Iteration != 1 {
			t.Fatal("warm labels did not use generation 1 of the new run")
		}
		return nil
	})
	if err != nil || receipt.GetMatchedHand().GetRolloutLeaves() == 0 || receipt.GetMatchedHand().GetChipLeaves() != 0 ||
		!queriedHeroPolicy || queriedValue {
		t.Fatalf("warm G1 was not the frozen tournament rollout: %v / %v", receipt, err)
	}
	s := NewServer(matchedPredict, 4)
	client := pipe(t, s)
	done := make(chan error, 1)
	go func() {
		_, err := s.Run(t.Context(), j, models, emit)
		done <- err
	}()
	old, err := client.Connect(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if err := old.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: matchedHandVersion}}); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err == nil {
		t.Fatal("v13 traverser was allowed to interpret a warm job")
	}
	j.MatchedHandLeaf = cfr.MatchedChip
	if _, err := Execute(t.Context(), j, matchedPredict, emit); err == nil {
		t.Fatal("accepted a warm start on an unrelated recipe")
	}
}

func BenchmarkMatchedLeafCPU(b *testing.B) {
	for _, mode := range []string{cfr.MatchedRollout, cfr.MatchedValue} {
		b.Run(mode, func(b *testing.B) {
			j, _ := matchedJob(b, mode, 2, 128)
			var stats *wire.TraverseCounts
			var err error
			for b.Loop() {
				stats, err = ExecuteParallel(b.Context(), j, matchedPredict, 4, 0, func(cfr.Example) error { return nil })
				if err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(stats.Roots), "attempts/shard")
			b.ReportMetric(float64(stats.Examples), "rows/shard")
			b.ReportMetric(float64(stats.MatchedHand.SettledLeaves), "leaves/shard")
			b.ReportMetric(float64(stats.MatchedHand.RolloutLeaves), "rollouts/shard")
			b.ReportMetric(float64(stats.MatchedHand.ValueLeaves), "value_calls/shard")
		})
	}
}
