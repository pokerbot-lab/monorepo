package lab

import (
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/wire"
)

func TestPolicyOnlyPlanDoesNotChangeTeacherOrMinibatch(t *testing.T) {
	o := Options{Width: 128, Blocks: 3, Steps: 256, PolicyWidth: 256, PolicyBlocks: 5,
		PolicySteps: 768, PolicyLearningRate: 0.0006}
	for _, head := range []string{"advantage", "value", "policy"} {
		m := &wire.Training{Head: head, Width: 128, Blocks: 3, Steps: 256, BatchSize: 64}
		o.applyPolicyPlan(m)
		if m.BatchSize != 64 {
			t.Fatal("the Policy plan changed the shared AdamW minibatch")
		}
		if head == "policy" {
			if m.Width != 256 || m.Blocks != 5 || m.Steps != 768 || m.PolicyLearningRate != 0.0006 {
				t.Fatalf("missing Policy fit settings: %v", m)
			}
		} else if m.Width != 128 || m.Blocks != 3 || m.Steps != 256 || m.PolicyLearningRate != 0 {
			t.Fatalf("the Policy plan affected %s: %v", head, m)
		}
	}
}

func TestStrategyBenchmarkFingerprintPinsTheSameRootAndTeacherPlan(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	teacher := &wire.Model{Id: "teacher", Head: "advantage"}
	m := manifest{Rules: rules, Status: Status{History: []Generation{
		{Iteration: 1, Advantage: &wire.Trained{Model: teacher}},
	}}}
	o := StrategyBenchOptions{RegretBenchOptions: RegretBenchOptions{Generation: 1, Seed: 101, Roots: 11, ShardSize: 4}}
	plan, models, digest, err := strategyBenchPlan(m, o)
	if err != nil || len(models) != 1 || models[0] != teacher || len(digest) != 64 {
		t.Fatalf("missing frozen plan: %v %q %v", models, digest, err)
	}
	if root := plan.root(1); root.seat != -1 || root.seed != poker.Seed(o.Seed, strategyTrainDomain, 1, 1) {
		t.Fatalf("incorrect frozen root: %+v", root)
	}
	o.RootCases = []int{128, 256}
	_, _, same, err := strategyBenchPlan(m, o)
	if err != nil || digest != same {
		t.Fatalf("case parallelism changed root plan: %q %q %v", digest, same, err)
	}
	o.Seed++
	_, _, changed, err := strategyBenchPlan(m, o)
	if err != nil || digest == changed {
		t.Fatalf("a different seed did not change the root plan: %q %v", changed, err)
	}
}

func TestPolicyTuneArmsChangeOneFactorAtATime(t *testing.T) {
	a, err := policyTuneRecipes(256, 0)
	if err != nil || len(a) != 4 {
		t.Fatalf("invalid recipe: %+v, %v", a, err)
	}
	if a[0].override != 0 || a[0].LearningRate != 3e-4 || a[3].override != 0 ||
		a[3].Steps != 768 || a[3].LearningRate != a[0].LearningRate {
		t.Fatalf("invalid baseline or extended budget: %+v", a)
	}
	for i, rate := range []float64{1e-4, 6e-4} {
		r := a[i+1]
		if r.Steps != 256 || math.Abs(r.LearningRate-rate) > 1e-12 || r.override != r.LearningRate {
			t.Fatalf("invalid LR arm: %+v", r)
		}
	}
}

func TestFrozenStrategyUsesAdmittedWeightsAndBeforeRoster(t *testing.T) {
	adv := &wire.Model{Head: "advantage", Id: "admitted"}
	archive := &wire.Model{Head: "policy", Id: "archive"}
	history := []Generation{
		{Iteration: 1, Advantage: &wire.Trained{Model: adv}, Policy: &wire.Trained{Model: archive}},
		{Iteration: 2, TeacherGate: &TeacherGateReport{Rejected: true}, League: &LeagueReport{
			DistillID: adv.Id,
			Before:    []LeagueMember{{Iteration: 1, Model: archive}},
			After:     []LeagueMember{{Iteration: 2, Model: &wire.Model{Head: "policy", Id: "unavailable"}}},
		}},
	}
	tp, err := frozenStrategyTeachers(history, 2)
	if err != nil || len(tp) != 2 || tp[0].model != nil || tp[0].weight != 1 || tp[1].model != adv || tp[1].weight != 2 {
		t.Fatalf("wrong admitted teacher mixture: %+v %v", tp, err)
	}
	roster, err := frozenStrategyRoster(history, 2, adv, 0)
	if err != nil || len(roster.members) != 1 || roster.members[0].Model != archive {
		t.Fatalf("wrong frozen archive: %+v %v", roster, err)
	}
}

func TestPairedPolicyCEWeightsDecisionsAndClustersByTournament(t *testing.T) {
	var a, b [3]policyBlock
	a[0][0], b[0][0] = policyLoss{n: 4, ce: 5}, policyLoss{n: 4, ce: 6}
	a[1][0], b[1][0] = policyLoss{n: 1, ce: 2}, policyLoss{n: 1, ce: 1}
	a[2][0], b[2][0] = policyLoss{n: 5, ce: 2}, policyLoss{n: 5, ce: 5}
	d, ci := pairedPolicyCE(a[:], b[:])
	if d != -0.3 || !(ci[0] < d && ci[1] > d) {
		t.Fatalf("unexpected paired effect: %v [%v]", d, ci)
	}
	if d, ci := pairedPolicyCE(a[:], a[:]); d != 0 || ci != [2]float64{} {
		t.Fatalf("the same arm differs from itself: %v [%v]", d, ci)
	}
}
