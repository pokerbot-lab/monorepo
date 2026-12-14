package cfr

import (
	"context"
	"fmt"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func TestLateStrataHaveLegalStartsAndNeverCallModelsInCoveragePrefix(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []LateRegretMode{LateThreeMax, LateHeadsUp} {
		reached, examples := 0, 0
		for seed := uint64(1); seed <= 24; seed++ {
			seat := int(seed % poker.Seats)
			target := 10 + poker.RNG(poker.Seed(seed, 24, uint64(seat))).IntN(8)
			first := true
			policy := func(ctx context.Context, s poker.State, obs []byte) (Distribution, error) {
				if s.Hand < target {
					return Distribution{}, fmt.Errorf("coverage prefix used an inference model")
				}
				if first && (s.Hand != target || s.Active() != int(mode)) {
					return Distribution{}, fmt.Errorf("wrong public start for mode %d", mode)
				}
				first = false
				return Random(ctx, s, obs)
			}
			res, err := RegretRootInLateStratum(t.Context(), r, seed, seat, 1,
				Table{policy, policy, policy}, nil, mode, &Counters{}, func(e Example) error {
					var obs wire.Observation
					if err := proto.Unmarshal(e.Observation, &obs); err != nil {
						return err
					}
					if int(obs.Globals[1]) != int(mode) || int(obs.Globals[2]) != target {
						return fmt.Errorf("wrong training data for targeted stratum")
					}
					examples++
					return nil
				})
			if err != nil || res.TargetHand != target || res.Reached == first {
				t.Fatalf("invalid late start receipt: mode=%d target=%d result=%+v err=%v", mode, target, res, err)
			}
			if res.Reached {
				reached++
			}
		}
		if reached < 8 || examples == 0 {
			t.Fatalf("targeted mode %d failed to populate: %d reached, %d rows", mode, reached, examples)
		}
	}
}
