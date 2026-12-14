package cfr

import (
	"context"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func TestNetworkReadsTheCheckpointClockFormatAcrossTables(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, tableExact := range []bool{false, true} {
		r.ExactBlindClock = tableExact
		s := poker.New(r, 471)
		obs, err := Observation(s)
		if err != nil {
			t.Fatal(err)
		}
		for _, modelExact := range []bool{false, true} {
			m := &wire.Model{Id: "frozen", Head: "policy", ExactBlindClock: modelExact}
			predict := neural.PredictFunc(func(ctx context.Context, model *wire.Model, raw []byte) (neural.Vector, error) {
				row := new(coreobs.Observation)
				if err := proto.Unmarshal(raw, row); err != nil {
					return neural.Vector{}, err
				}
				if !proto.Equal(row, s.ObservationWithClock(modelExact)) {
					t.Fatal("model received the table's encoding instead of its own")
				}
				return neural.Vector{}, nil
			})
			if _, err := Network(predict, m)(t.Context(), s, obs); err != nil {
				t.Fatal(err)
			}
		}
	}
}
