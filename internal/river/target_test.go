package river

import (
	"math"
	"testing"

	"pokerlab/internal/poker"
)

func TestTargetFromValuesIsAProbabilityOverLegalSlots(t *testing.T) {
	const n = 4
	values := make([]float64, poker.ActionCount*n)
	// hand 1: action 2 clearly best, action 5 illegal
	values[0*n+1] = 0.1
	values[2*n+1] = 0.9
	values[3*n+1] = 0.2
	values[5*n+1] = 5.0 // must be ignored: illegal
	legal := uint8(1<<0 | 1<<2 | 1<<3)
	target := TargetFromValues(values, 1, n, legal, 0.1)
	var sum float64
	for a := 0; a < poker.ActionCount; a++ {
		sum += target[a]
		if legal&(1<<a) == 0 && target[a] != 0 {
			t.Fatalf("mass %.6f on illegal slot %d", target[a], a)
		}
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("target sums to %f", sum)
	}
	if target[2] < 0.99 {
		t.Fatalf("best action share = %f, want almost one", target[2])
	}
	if target[0] >= target[2] || target[3] >= target[2] {
		t.Fatal("target does not order actions by value")
	}
}

func TestTargetFromValuesTauControlsSharpness(t *testing.T) {
	const n = 1
	values := make([]float64, poker.ActionCount*n)
	values[0*n] = 0.10
	values[1*n] = 0.08
	legal := uint8(1<<0 | 1<<1)
	wide := TargetFromValues(values, 0, n, legal, 0.5)
	sharp := TargetFromValues(values, 0, n, legal, 0.01)
	if !(sharp[0] > wide[0]) {
		t.Fatalf("smaller tau did not sharpen: sharp %.6f wide %.6f", sharp[0], wide[0])
	}
	if math.Abs(wide[0]-wide[1]) < 1e-6 {
		t.Fatal("equal values produced a degenerate target")
	}
}

func TestTargetFromValuesHandlesEqualAndMissingValues(t *testing.T) {
	const n = 1
	values := make([]float64, poker.ActionCount*n)
	legal := uint8(1<<0 | 1<<1)
	uniform := TargetFromValues(values, 0, n, legal, 0.05)
	if math.Abs(uniform[0]-0.5) > 1e-9 {
		t.Fatalf("equal values gave %.9f/%.9f", uniform[0], uniform[1])
	}
	empty := TargetFromValues(values, 0, n, 0, 0.05)
	for _, v := range empty {
		if v != 0 {
			t.Fatal("target with no legal slots is not empty")
		}
	}
	bad := TargetFromValues(values, 5, n, legal, 0.05)
	for _, v := range bad {
		if v != 0 {
			t.Fatal("out-of-range hand produced mass")
		}
	}
}
