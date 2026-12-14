package cfr

import (
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestTrainingOpponentsAreDistinctMaskedPolicies(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	ids := TrainingOpponentIDs()
	for _, heldout := range []string{"random", "tight", "pressure", "pushfold"} {
		if TrainingOpponent(heldout) != nil {
			t.Fatalf("held-out agent %q is selectable as a training style", heldout)
		}
	}
	var differs [len(ids)][len(ids)]bool
	for seed := range uint64(64) {
		for _, s := range []poker.State{poker.New(rules, seed), poker.NewHeadsUp(rules, seed, 750, 3)} {
			_, mask := s.Grid()
			var probs [len(ids)]Distribution
			for i, id := range ids {
				p, err := TrainingOpponent(id)(t.Context(), s, nil)
				if err != nil {
					t.Fatal(err)
				}
				var n float64
				for slot, x := range p {
					if math.IsNaN(x) || (x > 0) != (mask&(1<<slot) != 0) {
						t.Fatalf("%s leaked an illegal action or removed support: %v", id, p)
					}
					n += x
				}
				if math.Abs(n-1) > 1e-12 {
					t.Fatalf("%s has unnormalized distribution %v", id, p)
				}
				probs[i] = p
				for j := range i {
					differs[i][j] = differs[i][j] || p != probs[j]
				}
			}
		}
	}
	for i := range ids {
		for j := range i {
			if !differs[i][j] {
				t.Fatalf("training styles %q and %q are identical", ids[i], ids[j])
			}
		}
	}
}
