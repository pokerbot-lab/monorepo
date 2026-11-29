package lab

import (
	"testing"

	"pokerlab/internal/wire"
)

func TestThreeMaxReplayReceiptRejectsForcedOrInventedSamples(t *testing.T) {
	x := &wire.Trained{Examples: 2000}
	const steps, batch = 20, 128
	if !validThreeMaxReplay(x, false, steps, batch) || validThreeMaxReplay(x, true, steps, batch) {
		t.Fatal("accepted missing receipt for the enabled recipe")
	}
	r := &wire.ThreeMaxReplay{UniqueObservations: 1900, SampledRows: steps * batch,
		Pool: make([]int64, 16), Draws: make([]int64, 16), Bonus: make([]int64, 16)}
	x.ThreeMaxReplay = r
	r.Pool[1], r.Draws[1], r.Bonus[1] = 10, 16, 4
	if !validThreeMaxReplay(x, true, steps, batch) || validThreeMaxReplay(x, false, steps, batch) {
		t.Fatal("failed to match a well-formed receipt to its recipe")
	}
	r.Draws[0]++
	if validThreeMaxReplay(x, true, steps, batch) {
		t.Fatal("accepted draw from an empty stratum")
	}
	r.Draws[0] = 0
	r.Draws[1], r.Bonus[1] = 100, 41
	if validThreeMaxReplay(x, true, steps, batch) {
		t.Fatal("accepted too many bonus rows for a single stratum")
	}
}
