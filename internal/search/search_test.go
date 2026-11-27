package search

import (
	"context"
	"errors"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

func fixtureRules(t *testing.T) poker.Rules {
	t.Helper()
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func reachStreet(t *testing.T, s poker.State, street int) poker.SearchView {
	t.Helper()
	for s.Hand == 1 && !s.Terminal() && s.Street < street {
		var err error
		s, err = s.Next(poker.Action{Kind: poker.CheckCall})
		if err != nil {
			t.Fatal(err)
		}
	}
	if s.Street != street || s.Hand != 1 {
		t.Fatal("test fixture did not reach the requested street")
	}
	v, err := s.SearchPublic()
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func passive(_ context.Context, _ poker.State, _ []byte) (d cfr.Distribution, err error) {
	d[1] = 1
	return d, nil
}

func testConfig() Config {
	return Config{Worlds: 16, Workers: 4, MaxLikelihood: 12000, MaxDecisions: 128, Blend: .5, Seed: 1723}
}

func TestSearchGoesAcrossStreetsAndKeepsSchedulingIndependent(t *testing.T) {
	rules := fixtureRules(t)
	for _, s := range []poker.State{poker.New(rules, 19), poker.NewHeadsUp(rules, 91, 750, 0)} {
		v := reachStreet(t, s, 1)
		_, mask := v.Grid()
		base := cfr.Uniform(mask)
		var calls, riverCalls atomic.Int64
		record := func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
			calls.Add(1)
			if s.Street == 3 {
				riverCalls.Add(1)
			}
			return passive(ctx, s, obs)
		}
		cfg := testConfig()
		x, err := Evaluate(t.Context(), v, base, record, cfg)
		if err != nil || x.Fallback != "" || x.Worlds != cfg.Worlds || x.Legal != mask || x.Tournament != nil ||
			x.DecisionRows <= 0 || x.LikelihoodRows <= 0 || riverCalls.Load() <= 0 ||
			calls.Load() != int64(x.DecisionRows+x.LikelihoodRows) || !validDistribution(x.Policy, mask) {
			t.Fatalf("incomplete branch search: %+v %v", x, err)
		}
		cfg.Workers = 1
		y, err := Evaluate(t.Context(), v, base, passive, cfg)
		if err != nil || !reflect.DeepEqual(x, y) {
			t.Fatalf("workers changed sampled values: %+v vs %+v, %v", x, y, err)
		}
	}
}

func TestSearchBudgetFallbackKeepsUnmodifiedPolicy(t *testing.T) {
	s := poker.NewHeadsUp(fixtureRules(t), 91, 750, 0)
	v := reachStreet(t, s, 1)
	_, mask := v.Grid()
	base := cfr.Uniform(mask)
	for _, tc := range []struct {
		name string
		set  func(*Config)
	}{
		{"likelihood_budget", func(c *Config) { c.MaxLikelihood = 1 }},
		{"decision_budget", func(c *Config) { c.MaxDecisions = 1 }},
		{"deadline", func(c *Config) { c.Timeout = time.Nanosecond }},
	} {
		cfg := testConfig()
		tc.set(&cfg)
		got, err := Evaluate(t.Context(), v, base, passive, cfg)
		if err != nil || got.Fallback != tc.name || got.Policy != base || got.Changed || got.Worlds != 0 {
			t.Fatalf("expected %s without partial search recommendation, got %+v %v", tc.name, got, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Evaluate(ctx, v, base, passive, testConfig()); !errors.Is(err, context.Canceled) {
		t.Fatalf("parent cancellation was swallowed: %v", err)
	}
}

func TestEvidenceRangeAndJointDealsUseBlockers(t *testing.T) {
	s := poker.New(fixtureRules(t), 111)
	first := s.Actor
	s, err := s.Next(poker.Action{Kind: poker.CheckCall})
	if err != nil {
		t.Fatal(err)
	}
	v, err := s.SearchPublic()
	if err != nil {
		t.Fatal(err)
	}
	preferred := availableHands(v)[13]
	p, rows, reason, err := buildPosterior(t.Context(), v, func(_ context.Context, s poker.State, _ []byte) (d cfr.Distribution, err error) {
		if s.OwnHole() == preferred.cards {
			d[1] = 1
		} else {
			d[0] = 1 // observed call gives these hands zero likelihood
		}
		return d, nil
	}, testConfig())
	if err != nil || reason != "" || rows != len(p.hands) || len(p.seats) != 2 {
		t.Fatalf("range: %+v, %d, %s, %v", p, rows, reason, err)
	}
	rng, buf := poker.RNG(90), make([]float64, len(p.hands))
	for range 64 {
		h := p.deal(rng, buf)
		if h[first] != preferred.cards {
			t.Fatal("drew a hand with no observed reach")
		}
		if _, err := v.World(h, 98); err != nil {
			t.Fatal(err)
		}
	}
}

func TestJointFirstMarginalIncludesSecondRivalCompatibleMass(t *testing.T) {
	s := poker.New(fixtureRules(t), 81)
	a := s.Actor
	var err error
	s, err = s.Next(poker.Action{Kind: poker.CheckCall})
	if err != nil {
		t.Fatal(err)
	}
	b := s.Actor
	s, err = s.Next(poker.Action{Kind: poker.CheckCall})
	if err != nil {
		t.Fatal(err)
	}
	a, b = min(a, b), max(a, b)
	v, err := s.SearchPublic()
	if err != nil {
		t.Fatal(err)
	}
	hands := availableHands(v)
	find := func(f func(combo) bool) combo {
		for _, h := range hands {
			if f(h) {
				return h
			}
		}
		t.Fatal("invalid blocker fixture")
		return combo{}
	}
	x := hands[0]
	y := find(func(h combo) bool { return h.mask&x.mask == 0 })
	z := find(func(h combo) bool { return h.mask&x.mask != 0 && h.mask&y.mask == 0 })
	w := find(func(h combo) bool { return h.mask&(x.mask|y.mask) == 0 })
	likelihood := func(_ context.Context, s poker.State, _ []byte) (d cfr.Distribution, err error) {
		h := s.OwnHole()
		if s.Actor == a && (h == x.cards || h == y.cards) || s.Actor == b && (h == z.cards || h == w.cards) {
			d[1] = 1
		} else {
			d[0] = 1
		}
		return d, nil
	}
	p, _, reason, err := buildPosterior(t.Context(), v, likelihood, testConfig())
	if err != nil || reason != "" || p.seats[0] != a {
		t.Fatalf("bad joint fixture: %s %v", reason, err)
	}
	rng, buffer := poker.RNG(772), make([]float64, len(p.hands))
	var nx int
	for range 3000 {
		h := p.deal(rng, buffer)
		if h[a] == x.cards {
			nx++
			if h[b] != w.cards {
				t.Fatal("picked incompatible second hand")
			}
		}
	}
	// There are three equally weighted joint deals: (x,w), (y,z), (y,w).
	if nx < 875 || nx > 1125 {
		t.Fatalf("joint posterior first marginal should be 1/3, got %d/3000", nx)
	}
}

func TestPairedScreenDoesNotTreatVarianceAsImprovement(t *testing.T) {
	base := cfr.Distribution{0.5, 0.5}
	cfg := testConfig()
	x := make([][poker.ActionCount]sample, 8)
	for i := range x {
		x[i][1].chips = .8
		x[i][0].chips = .2
	}
	a := Result{Best: 1, Policy: base}
	choose(base, cfg, x, &a)
	if !a.Changed || a.Policy != (cfr.Distribution{.25, .75}) {
		t.Fatalf("did not update a clear paired gain: %+v", a)
	}
	for i := range x[:4] {
		x[i][0].chips, x[i][1].chips = .9, .1
	}
	x[0][1].chips = 1 // Noisy positive mean, but no robust gain.
	b := Result{Best: 1, Policy: base}
	choose(base, cfg, x, &b)
	if b.Gain <= 0 || b.Changed || b.Policy != base {
		t.Fatalf("overrode policy on noise: %+v", b)
	}
}

func TestConsensusNeedsTheSamePositiveActionUnderEveryHypothesis(t *testing.T) {
	base := cfr.Distribution{.5, .5}
	prefer := Result{Best: 1, Changed: true, Policy: cfr.Distribution{.25, .75}, Gain: .15, LowerGain: .06}
	weak := prefer
	weak.Gain, weak.LowerGain = .1, .02
	other := prefer
	other.Best = 0
	unclear := prefer
	unclear.Changed = false
	for _, dissent := range []Result{other, unclear} {
		out := Result{Best: -1, Policy: base}
		if applyConsensus(&out, []Result{prefer, dissent}) || out.Changed || out.Policy != base {
			t.Fatalf("consensus used a partial result: %+v", out)
		}
	}
	var out Result
	if !applyConsensus(&out, []Result{prefer, weak}) || !out.Changed || out.Policy != prefer.Policy ||
		out.Best != prefer.Best || out.Gain != weak.Gain || out.LowerGain != weak.LowerGain {
		t.Fatalf("did not apply common recommendation and weakest gain: %+v", out)
	}
}

func TestConsensusSharesLikelihoodBudgetAndKeepsBaseOnPartialWork(t *testing.T) {
	v := reachStreet(t, poker.NewHeadsUp(fixtureRules(t), 91, 750, 0), 1)
	_, mask := v.Grid()
	base := cfr.Uniform(mask)
	cfg := testConfig()
	one, err := Evaluate(t.Context(), v, base, passive, cfg)
	if err != nil || one.Fallback != "" || one.LikelihoodRows < 2 {
		t.Fatalf("invalid fixture: %+v %v", one, err)
	}
	cfg.MaxLikelihood = 2*one.LikelihoodRows - 1
	got, err := EvaluateConsensus(t.Context(), v, base, passive, []cfr.Agent{passive, passive}, cfg)
	if err != nil || got.Fallback != "likelihood_budget" || got.LikelihoodRows != one.LikelihoodRows ||
		got.Changed || got.Worlds != 0 || got.Policy != base {
		t.Fatalf("consensus spent more than the shared budget or used a partial result: %+v %v", got, err)
	}
	cfg.Timeout = time.Nanosecond
	got, err = EvaluateConsensus(t.Context(), v, base, passive, []cfr.Agent{passive, passive}, cfg)
	if err != nil || got.Fallback != "deadline" || got.Policy != base || got.Changed {
		t.Fatalf("consensus deadline did not fail closed: %+v %v", got, err)
	}
}

func TestAuditSeparatesPolicyArenaFromForecastLabels(t *testing.T) {
	rules := fixtureRules(t)
	cfg := testConfig()
	cfg.Tournament = true
	cfg.Worlds, cfg.MaxDecisions = 8, 512
	lineup := cfr.Lineup{Name: "fixture", HeadsUp: true, Opponent: [2]cfr.Agent{cfr.Random}}
	o := AuditConfig{Search: cfg, Street: 1, MaxHands: 1, Workers: 2, ForecastRoots: 16, ArenaBlocks: 8, Seed: 127}
	// The uniform frozen model makes the exercise fast and does not depend
	// on MinIO or CUDA. This remains a genuine tournament and label path.
	r, err := Audit(t.Context(), rules, lineup, cfr.Random, o)
	if err != nil || r.Play == nil || r.Play.GamesPerSide != 16 || r.Search == nil || r.Forecast == nil ||
		r.Forecast.Labeled == 0 || r.Forecast.RolloutBrier == nil || r.Forecast.LabeledMoves < 2*r.Forecast.Labeled ||
		r.Forecast.Candidates < r.Forecast.Labeled {
		t.Fatalf("missing independent arena or action-label results: %+v %v", r, err)
	}
}
