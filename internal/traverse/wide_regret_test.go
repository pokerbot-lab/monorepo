package traverse

import (
	"testing"

	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestWideRegretReceiptsMatchActualObservedHands(t *testing.T) {
	j := job(t)
	j.Kind, j.WideRegretHands, j.Teachers, j.Roots = "regret", true, nil, nil
	for i := range 192 {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(101 + i), Seat: int32(i % 3), ModelIds: []string{"", "", ""}})
	}
	var emitted [3]uint64
	counts, err := ExecuteParallel(t.Context(), j, nil, 4, 2, func(e cfr.Example) error {
		var obs coreobs.Observation
		if err := proto.Unmarshal(e.Observation, &obs); err != nil {
			return err
		}
		emitted[cfr.RegretHandBand(int(obs.Globals[2]))]++
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(counts.RegretHandExamples) != 3 || [3]uint64(counts.RegretHandExamples) != emitted ||
		emitted[2] == 0 || counts.RegretHandReached[2] == 0 || counts.RegretHandRoots[2] <= counts.RegretHandReached[2] {
		t.Fatalf("wide regret receipt did not account for observed and missed late roots: %v / %v", counts, emitted)
	}
}
