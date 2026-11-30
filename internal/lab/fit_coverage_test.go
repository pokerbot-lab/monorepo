package lab

import (
	"strings"
	"testing"

	"pokerlab/internal/wire"
)

func TestWholeFitCoverageReceipt(t *testing.T) {
	const steps, batch, micros = 96, 128, 2
	const size, unique = steps * batch * micros, 600000
	receipt := &wire.FitCoverageReplay{UniquePool: unique, SampledRows: size, PriorityRows: size / 4,
		SelectionSha256: strings.Repeat("a", 64), PostflopCardPool: 3000, PostflopCardSampled: 400}
	for i, spec := range fitCoverageAxes {
		a := &wire.FitCoverageAxis{Name: spec.name, Available: make([]int64, spec.bins), Sampled: make([]int64, spec.bins)}
		a.Available[0], a.Available[1] = unique-5000, 5000
		a.Sampled[0], a.Sampled[1] = size-500, 500
		if i < 2 {
			a.Goal = make([]int64, spec.bins)
			a.Goal[0], a.Goal[1] = size-800, 800
		}
		receipt.Axes = append(receipt.Axes, a)
	}
	trained := &wire.Trained{Examples: 650000, AdvantageMicrobatches: micros, FitCoverage: receipt}
	if !validAdvantageReplay(trained, false, true, steps, batch, micros) ||
		validAdvantageReplay(trained, false, false, steps, batch, micros) ||
		validAdvantageReplay(trained, true, true, steps, batch, micros) {
		t.Fatal("receipt not bound to whole-fit coverage")
	}
	receipt.Axes[0].Sampled[1]--
	if validAdvantageReplay(trained, false, true, steps, batch, micros) {
		t.Fatal("incomplete format counts accepted")
	}
	receipt.Axes[0].Sampled[1]++
	receipt.PostflopCardSampled = 501
	if validAdvantageReplay(trained, false, true, steps, batch, micros) {
		t.Fatal("invented postflop card coverage accepted")
	}
}
