package vrrun

import (
	"encoding/json"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
)

func TestDeployedV17Plans(t *testing.T) {
	// vr-spin3x4-league-v17-20261204: pokerlab_runs.rules matched this
	// rules file; options.League bound these v14 generation receipts.
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	p := LeagueProduction(20261201)
	if err := p.Recipe.ValidateTrainingRules(rules); err != nil {
		t.Fatal(err)
	}
	p.League.OriginRun, p.League.Offset = "vr-spin3x4-fresh-v14-20261203", 122
	p.League.Parent = [3]ledger.Artifact{
		{Name: "vr-i00122-fit-R-a0001.pt", Bytes: 8232719, Digest: "ed88ce5cea25b378eb4dc76974da8795ec9fced5c98eb678923e5f0f8f7a8002"},
		{Name: "vr-i00122-fit-r-a0001.pt", Bytes: 3362095, Digest: "4d626f171bf60a85c835447f49fbad3b1a1bb9ea8e8e8bb0893d8c5c47ca0f94"},
		{Name: "vr-i00122-fit-Q-a0001.pt", Bytes: 8232719, Digest: "09613cc8173e9fdeb2aa73f96e3baa155e98dc81b5ac4ad7074493cee204a26f"},
	}
	p.League.Opponents = [2]leagueOpponent{
		{Iteration: 50, Weights: [2]ledger.Artifact{
			{Name: "vr-i00050-fit-R-a0001.pt", Bytes: 8232719, Digest: "d0d98e4ee53150af7eb4d9e3a6c3b485aad20c69e5426c8916f9dd3b9ea2924f"},
			{Name: "vr-i00050-fit-r-a0001.pt", Bytes: 3362095, Digest: "665f989cb78ee5aadeb4886cc5b2171acf783cf5820e12cb63a677de097cace8"},
		}},
		{Iteration: 100, Weights: [2]ledger.Artifact{
			{Name: "vr-i00100-fit-R-a0001.pt", Bytes: 8232719, Digest: "6322176dadf70696199f72bc3fae27519d9114263acdbb0ff371e2243a638313"},
			{Name: "vr-i00100-fit-r-a0001.pt", Bytes: 3362095, Digest: "c2f179a1e601ea7dd6bba13670855851470d326b86f647394bfaa5a39c9f3c5c"},
		}},
	}

	// pokerlab_generations.result->>'plan_sha256'; in each row, config
	// equaled pokerlab_vr_iteration_plans.plan for the same run/iteration.
	const after = "e14287ef878f3a0905f3e74f1a6397647b3f07f11accae48d1f3eb151e25f7fe"
	for _, tc := range []struct {
		iteration, retuneFrom int
		want                  string
	}{
		{17, 18, "550fe4ac45f8061727d5b508072303204d38ce5eb08cb116f81347943e781ca3"},
		{18, 18, after},
		{118, 0, after}, // Resume from the revised plan without the boundary flag.
	} {
		raw, err := proposedIterationPlan(Runtime{LeagueInstantFrom: tc.retuneFrom}, p, tc.iteration)
		if err != nil {
			t.Fatalf("I%d: %v", tc.iteration, err)
		}
		var next Plan
		if err := json.Unmarshal(raw, &next); err != nil {
			t.Fatal(err)
		}
		got, err := descriptor(rules, next)
		if err != nil {
			t.Fatal(err)
		}
		if got != tc.want {
			t.Fatalf("I%d descriptor: got %s, want published %s", tc.iteration, got, tc.want)
		}
		p = next
	}
}
