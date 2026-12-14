// Offline CPU audit: reproduce a sealed episode's two opening decisions.
// Input and output contain no private opponent cards or future board.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"io"
	"log"
	"os"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

func main() {
	path := flag.String("rules", "config/spin3x4-vr.json", "sealed rules")
	flag.Parse()
	rules, err := poker.LoadRules(*path)
	if err != nil {
		log.Fatal(err)
	}
	in, out := json.NewDecoder(os.Stdin), json.NewEncoder(os.Stdout)
	for {
		var row struct {
			Seed                          uint64
			Iteration, Episode, Traverser int
			Boundary                      poker.HandBoundary
			Observation                   []byte
		}
		if err := in.Decode(&row); errors.Is(err, io.EOF) {
			return
		} else if err != nil {
			log.Fatal(err)
		}
		s, err := row.Boundary.Redeal(rules, row.Traverser, poker.Seed(poker.Seed(row.Seed, 9013, uint64(row.Iteration), uint64(row.Episode)), 1))
		if err != nil {
			log.Fatal(err)
		}
		grid, mask := s.Grid()
		if mask&32 == 0 {
			log.Fatal("not an open jam")
		}
		s, err = s.NextInHand(grid[5])
		if err != nil {
			log.Fatal(err)
		}
		var obs wire.Observation
		if err := proto.Unmarshal(row.Observation, &obs); err != nil || s.Terminal() || s.Actor != row.Traverser || !proto.Equal(s.Observation(), &obs) {
			log.Fatalf("redeal mismatch in episode %d", row.Episode)
		}
		delta, ok := s.OpenShoveDelta()
		if !ok {
			log.Fatal("not a terminal HU response")
		}
		if err := out.Encode(delta); err != nil {
			log.Fatal(err)
		}
	}
}
