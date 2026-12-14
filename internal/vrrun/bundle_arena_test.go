package vrrun

import (
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/vr"
)

func TestBundleArenaPairsEverySeatAndBatchOrder(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	policy := func(_ int, rows [][]byte) ([]vr.Distribution, error) {
		out := make([]vr.Distribution, len(rows))
		for i, raw := range rows {
			o := new(wire.Observation)
			if err := proto.Unmarshal(raw, o); err != nil {
				return nil, err
			}
			slot := 1
			if o.Legal&(1<<5) != 0 {
				slot = 5
			}
			out[i][slot] = 1
		}
		return out, nil
	}
	for _, roots := range []int{1, 31} {
		got, seats, err := bundleGames(t.Context(), rules, 42, 16, roots, policy)
		if err != nil {
			t.Fatal(err)
		}
		for i, values := range got {
			for _, rate := range values {
				if rate != 1./3 {
					t.Fatalf("identical policies should tie in each permuted block: %v", got)
				}
			}
			if !reflect.DeepEqual(seats[i], seats[0]) {
				t.Fatalf("unequal seat balance: %v", seats)
			}
		}
	}
}

func TestBundleArenaBatchingDoesNotChangeSampledGames(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	policy := func(player int, rows [][]byte) ([]vr.Distribution, error) {
		out := make([]vr.Distribution, len(rows))
		for i, raw := range rows {
			o := new(wire.Observation)
			if err := proto.Unmarshal(raw, o); err != nil {
				return nil, err
			}
			var total float64
			for j := range out[i] {
				if o.Legal&(1<<j) != 0 {
					out[i][j] = float64((player+1)*(j+1)%7 + 1)
					total += out[i][j]
				}
			}
			for j := range out[i] {
				out[i][j] /= total
			}
		}
		return out, nil
	}
	a, seats, err := bundleGames(t.Context(), rules, 9837, 12, 1, policy)
	if err != nil {
		t.Fatal(err)
	}
	b, other, err := bundleGames(t.Context(), rules, 9837, 12, 23, policy)
	if err != nil || seats != other || !reflect.DeepEqual(a, b) {
		t.Fatalf("the batch width changed deals or actions: %v / %v / %v", a, b, err)
	}
}
