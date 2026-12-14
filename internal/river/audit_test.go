package river

import (
	"context"
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/solver"

	"pokerlab/internal/cfr"
)

func auditRules(t *testing.T) poker.Rules {
	t.Helper()
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	return rules
}

func TestScriptedResolverDoesNotTreatForcedHistoryAsEvidence(t *testing.T) {
	ctx := context.Background()
	s, err := solver.Fixture(auditRules(t), 99, 1)
	if err != nil {
		t.Fatal(err)
	}
	resolver, err := solver.New(solver.Config{Iterations: 4, MaxNodes: 512, MaxLikelihood: 16000, Workers: 4, Blend: 1})
	if err != nil {
		t.Fatal(err)
	}
	a := resolver.ScriptedAgent(cfr.Random, func(s poker.State) bool { return s.Hand == 1 && !s.ActorHasActed() })
	if _, err := a(ctx, s, nil); err != nil {
		t.Fatal(err)
	}
	if q := resolver.Stats(); q.Resolved != 1 || q.LikelihoodRows != 0 {
		t.Fatalf("synthetic prefix was used as likelihood: %+v", q)
	}
	s, err = s.Next(poker.Action{Kind: poker.CheckCall})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a(ctx, s, nil); err != nil {
		t.Fatal(err)
	}
	if q := resolver.Stats(); q.Resolved != 2 || q.LikelihoodRows != 1081 {
		t.Fatalf("real river action not incorporated: %+v", q)
	}
	grid, legal := s.Grid()
	if legal&(1<<2) == 0 {
		t.Fatal("fixture must admit a river bet")
	}
	s, err = s.Next(grid[2])
	if err != nil || !s.ActorHasActed() {
		t.Fatalf("expected first player after checking and facing a bet: %v", err)
	}
	if _, err = a(ctx, s, nil); err != nil || resolver.Stats().Eligible != 2 {
		t.Fatal("experiment resolved a second action for the same player")
	}
}

func TestOrganicCheckDownHasUniformConditionalRanges(t *testing.T) {
	check := func(context.Context, poker.State, []byte) (cfr.Distribution, error) {
		return cfr.Distribution{0, 1}, nil
	}
	out, err := Audit(context.Background(), auditRules(t), AuditConfig{Roots: 6, Replays: 4, Workers: 4, MaxLikelihood: 16000,
		Seed: 777}, check, check, &cfr.Counters{})
	if err != nil || out.Reached != 6 || out.ExactEnds != 0 || out.Range == nil || out.Leaf == nil {
		t.Fatalf("unexpected audit coverage: %+v, %v", out, err)
	}
	r := out.Range
	if r.Scored != 6 || r.BlueprintZero != 0 || r.KnownOpponentZero != 0 ||
		math.Abs(r.BlueprintNLL-math.Log(990)) > 1e-12 || math.Abs(r.KnownOpponentNLL-r.UniformNLL) > 1e-12 {
		t.Fatalf("wrong blocker-conditioned prior: %+v", r)
	}
	if out.Leaf.Boundaries != 6 || out.Leaf.ReplaysPerBoundary != 4 {
		t.Fatalf("wrong continuation accounting: %+v", out.Leaf)
	}
}

func TestAuditSubtractsFiniteRolloutVariance(t *testing.T) {
	out := summarizeAudit([]auditCase{{reached: true, leaf: &leafScore{share: 0.5, win: 0.5}}}, 5)
	if out.Leaf == nil || out.Leaf.ObservedRMSE != 0 || out.Leaf.NoiseAdjustedMSE != -0.25/4 {
		t.Fatalf("audit mistook rollout noise for prediction error: %+v", out.Leaf)
	}
}
