package wire_test

import (
	"bytes"
	"testing"

	"github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/wire"
)

// Archived trajectories and the Python worker still read lab.Observation.
// Unknown fields must not make a schema mismatch look like a successful replay.
func TestCoreObservationMatchesWorkerSchema(t *testing.T) {
	r, err := game.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, exact := range []bool{false, true} {
		r.ExactBlindClock = exact
		s := game.New(r, 77)
		for s.Hand == 1 && !s.Terminal() {
			in, err := proto.Marshal(s.Observation())
			if err != nil {
				t.Fatal(err)
			}
			var worker wire.Observation
			if err := (proto.UnmarshalOptions{DiscardUnknown: true}).Unmarshal(in, &worker); err != nil {
				t.Fatal(err)
			}
			out, err := proto.Marshal(&worker)
			if err != nil || !bytes.Equal(in, out) || worker.ExactBlindClock != exact {
				t.Fatalf("observation mismatch at street %d: %v", s.Street, err)
			}
			s, err = s.Next(game.Action{Kind: game.CheckCall})
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}
