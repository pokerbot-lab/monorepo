package vrrun

import (
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
)

func TestParentAndLeagueDescriptorCompatibility(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	parent := freshEpochParent(20261201)
	p := LeagueProduction(parent.Seed)
	p.League.OriginRun, p.League.Offset = "vr-v14", 122
	for i := range p.League.Parent {
		p.League.Parent[i] = ledger.Artifact{Name: parentName(leagueBaseRoles[i]), Bytes: int64(i + 1)}
	}
	for i, t := range []int{50, 100} {
		p.League.Opponents[i] = leagueOpponent{Iteration: t, Weights: [2]ledger.Artifact{p.League.Parent[0], p.League.Parent[1]}}
	}
	for _, tc := range []struct {
		p    Plan
		want string
	}{{parent, "9c4d7171836012d1b8dff4048125aac45d503cb95d5528b90b6d6f1bcf5ea628"}, {p, "df35a6fe4b79a49554d4aed7b33cd18f7bcaa6446dcc31705a69537a7f4e4400"}, {p.withRetunedInstant(), "c5249697bfe022da442af3b7b54f4a0b5f98e912f510f28423a7e76035f68f8c"}} {
		got, err := descriptor(rules, tc.p)
		if err != nil || got != tc.want {
			t.Errorf("v%d descriptor: %s (%v)", tc.p.Version, got, err)
		}
	}
}
