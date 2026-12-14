package traverse

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func chipTestJob(t *testing.T, g int) (*wire.TraverseJob, map[string]*wire.Model) {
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
	j := &wire.TraverseJob{Kind: "regret", Shard: "chip-test", Iteration: int32(g), RulesJson: raw,
		WideRegretHands: true, ExactBlindClock: true, MatchedHandLeaf: cfr.MatchedChip}
	models := map[string]*wire.Model{}
	add := func(m *wire.Model) {
		j.Models = append(j.Models, m)
		models[m.Id] = m
	}
	if g > 1 {
		add(&wire.Model{Id: "hero-advantage", Head: "advantage", ExactBlindClock: true, StableAdvantageInference: true})
		for i := range 5 {
			m := &wire.Model{Id: fmt.Sprintf("p%d", i), Head: "policy", ExactBlindClock: true}
			add(m)
			j.MatchedPolicyRoster = append(j.MatchedPolicyRoster, m.Id)
		}
		j.MatchedHeroPolicyId = "p0"
	}
	for i := range 24 {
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

var chipTestPredict = neural.PredictFunc(func(_ context.Context, m *wire.Model, obs []byte) (neural.Vector, error) {
	o := &coreobs.Observation{}
	if err := proto.Unmarshal(obs, o); err != nil || o.Legal == 0 || !o.ExactBlindClock ||
		m.Head != "policy" && m.Head != "advantage" {
		return neural.Vector{}, fmt.Errorf("not a Chip EV action observation")
	}
	return neural.Vector{}, nil
})

func TestChipEVLeaseMatchesInline(t *testing.T) {
	for _, g := range []int{1, 2} {
		j, models := chipTestJob(t, g)
		var want, got []cfr.Example
		ref, err := Execute(t.Context(), j, chipTestPredict, func(e cfr.Example) error {
			want = append(want, e)
			return nil
		})
		if err != nil || len(want) == 0 || ref.GetMatchedHand().GetChipLeaves() == 0 || ref.GetCuts() != 0 {
			t.Fatalf("invalid Chip EV receipt: %v / %v", ref, err)
		}
		a := ref.GetTraversalActions()
		if len(a.GetTreeOpponents()) != cfr.ActionHistogramSize || len(a.GetPrefixHero()) != cfr.ActionHistogramSize {
			t.Fatal("sampled action receipts were not preserved")
		}
		var sampled uint64
		for _, n := range a.GetTreeOpponents() {
			sampled += n
		}
		if sampled == 0 {
			t.Fatal("no opponent actions recorded in nonempty regret trees")
		}
		s := NewServer(chipTestPredict, 4)
		client := pipe(t, s)
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan error, 1)
		go func() {
			out, err := s.Run(ctx, j, models, func(e cfr.Example) error {
				got = append(got, e)
				return nil
			})
			if err == nil && !proto.Equal(ref, out) {
				err = fmt.Errorf("lease counts %v differ from inline %v", out, ref)
			}
			done <- err
		}()
		if err := WorkOnce(ctx, client); err != nil {
			cancel()
			t.Fatal(err)
		}
		err = <-done
		cancel()
		if err != nil || !reflect.DeepEqual(want, got) {
			t.Fatalf("G%d gRPC and inline traversals differ: %v", g, err)
		}
	}
}

func TestBankedHandLeaseMatchesInlineAndPreservesEmptySlot(t *testing.T) {
	j, models := chipTestJob(t, 1)
	j.BankedHandRegret = true
	j.Roots = j.Roots[:3]
	j.Roots[0].Seat = 0
	j.Roots[0].BankedHand = &wire.TraverseHandStart{Hand: 14, Clock: 390, Button: 0, Stacks: []uint32{500, 600, 400}}
	j.Roots[1].Seat = 1
	j.Roots[1].BankedHand = &wire.TraverseHandStart{Hand: 15}
	j.Roots[2].Seat = 2
	j.Roots[2].BankedHand = &wire.TraverseHandStart{Hand: 16, Clock: 410, Button: 2, Stacks: []uint32{500, 0, 1000}}
	var want, got []cfr.Example
	inline, err := Execute(t.Context(), j, chipTestPredict, func(e cfr.Example) error {
		want = append(want, e)
		return nil
	})
	if err != nil || !reflect.DeepEqual(inline.GetBankedTargets(), []uint32{14, 15, 16}) ||
		!reflect.DeepEqual(inline.GetBankedDecisionPlayers(), []uint32{3, 0, 2}) {
		t.Fatalf("invalid banked roots: %v / %v", inline, err)
	}
	for _, e := range want {
		var o coreobs.Observation
		if proto.Unmarshal(e.Observation, &o) != nil || o.Globals[2] != 14 && o.Globals[2] != 16 {
			t.Fatal("empty or foreign quota slot produced rows")
		}
	}
	s := NewServer(chipTestPredict, 4)
	client := pipe(t, s)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	go func() {
		out, err := s.Run(ctx, j, models, func(e cfr.Example) error {
			got = append(got, e)
			return nil
		})
		if err == nil && !proto.Equal(inline, out) {
			err = fmt.Errorf("lease receipt differs from inline")
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(want, got) {
		t.Fatalf("banked lease differs from inline: %v", err)
	}
	inline.BankedDecisionPlayers[1] = 3
	if CheckBankedHandReceipt(j, inline) == nil {
		t.Fatal("accepted decisions from an unfilled quota slot")
	}
}

func TestDirectAdvantageRosterPinsHeroAndAllOpponents(t *testing.T) {
	j, models := chipTestJob(t, 2)
	j.Models = j.Models[1:]
	delete(models, "hero-advantage")
	for _, m := range j.Models {
		m.Head, m.StableAdvantageInference = "advantage", true
	}
	for _, r := range j.Roots {
		r.ModelIds[r.Seat] = j.MatchedHeroPolicyId
	}
	if !usesDirectAdvantageRoster(j) || protocolLevel(directAdvantageVersion) != 16 ||
		protocolLevel(bankedHandVersion) != 17 || protocolLevel(Version) != 18 {
		t.Fatal("direct Advantage was not marked for the new worker")
	}
	p, err := bindMatchedHand(j, models)
	if err != nil || !p.directAdvantage {
		t.Fatalf("direct roster rejected: %v", err)
	}
	for _, r := range j.Roots {
		if err := p.validateRoot(r, j, models); err != nil {
			t.Fatal(err)
		}
	}
	r := j.Roots[0]
	r.ModelIds[r.Seat] = j.MatchedPolicyRoster[1]
	if p.validateRoot(r, j, models) == nil {
		t.Fatal("hero trained against another line's strategy")
	}
	m := models[j.MatchedPolicyRoster[1]]
	m.Head = "policy"
	if _, err := bindMatchedHand(j, models); err == nil {
		t.Fatal("mixed Policy and Advantage roster")
	}
}

func TestRemovedTraversalModesAreRejected(t *testing.T) {
	for _, leaf := range []string{"rollout", "value"} {
		j, _ := chipTestJob(t, 2)
		j.MatchedHandLeaf = leaf
		if _, err := Execute(t.Context(), j, chipTestPredict, func(cfr.Example) error { return nil }); err == nil {
			t.Fatalf("accepted obsolete leaf mode %q", leaf)
		}
	}
	j, _ := chipTestJob(t, 2)
	stale := protowire.AppendTag(nil, 21, protowire.BytesType)
	j.ProtoReflect().SetUnknown(protowire.AppendString(stale, "stale-continuation"))
	if _, err := Execute(t.Context(), j, chipTestPredict, func(cfr.Example) error { return nil }); err == nil {
		t.Fatal("silently ignored a retired continuation descriptor")
	}
	j.ProtoReflect().SetUnknown(nil)
	j.Roots[0].ModelIds[0] = "p0"
	if _, err := Execute(t.Context(), j, chipTestPredict, func(cfr.Example) error { return nil }); err == nil {
		t.Fatal("accepted Policy as the hero's regret model")
	}
}
