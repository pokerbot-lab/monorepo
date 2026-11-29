package lab

import (
	"testing"

	"pokerlab/internal/wire"
)

func TestThreeMaxReplayReceiptRejectsForcedOrInventedSamples(t *testing.T) {
	x := &wire.Trained{Examples: 2000}
	const steps, batch = 20, 128
	if !validThreeMaxReplay(x, false, steps, batch, 0) || validThreeMaxReplay(x, true, steps, batch, 0) {
		t.Fatal("accepted missing receipt for the enabled recipe")
	}
	r := &wire.ThreeMaxReplay{UniqueObservations: 1900, SampledRows: steps * batch,
		Pool: make([]int64, 16), Draws: make([]int64, 16), Bonus: make([]int64, 16)}
	x.ThreeMaxReplay = r
	r.Pool[1], r.Draws[1], r.Bonus[1] = 10, 16, 4
	if !validThreeMaxReplay(x, true, steps, batch, 0) || validThreeMaxReplay(x, false, steps, batch, 0) {
		t.Fatal("failed to match a well-formed receipt to its recipe")
	}
	r.Draws[0]++
	if validThreeMaxReplay(x, true, steps, batch, 0) {
		t.Fatal("accepted draw from an empty stratum")
	}
	r.Draws[0] = 0
	r.Draws[1], r.Bonus[1] = 100, 41
	if validThreeMaxReplay(x, true, steps, batch, 0) {
		t.Fatal("accepted too many bonus rows for a single stratum")
	}
}

func TestThreeMaxAccumulationReceiptCountsOneEffectiveBatchPerUpdate(t *testing.T) {
	const steps, micro, batch = 64, 2, 128
	x := &wire.Trained{Examples: 650000, AdvantageMicrobatches: micro}
	r := &wire.ThreeMaxReplay{UniqueObservations: 649000, SampledRows: steps * micro * batch,
		Pool: make([]int64, 16), Draws: make([]int64, 16), Bonus: make([]int64, 16),
		SampledByFormatStreet: []int64{8000, 0, 0, 0, 8384, 0, 0, 0}}
	x.ThreeMaxReplay = r
	r.Pool[1], r.Draws[1], r.Bonus[1] = 2000, 800, 240
	if !validThreeMaxReplay(x, true, steps, batch, micro) || validThreeMaxReplay(x, true, steps, batch, 0) {
		t.Fatal("effective batch receipt not bound to accumulation")
	}
	r.SampledByFormatStreet[0]--
	if validThreeMaxReplay(x, true, steps, batch, micro) {
		t.Fatal("accepted incomplete sampled format counts")
	}
	r.SampledByFormatStreet[0]++
	r.SampledRows /= 2
	if validThreeMaxReplay(x, true, steps, batch, micro) {
		t.Fatal("accepted half an effective batch")
	}
}
