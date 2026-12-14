package main

import (
	"math"
	"math/rand/v2"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestSelectStratifiedPrefersHeavyParticles(t *testing.T) {
	rng := pokerRNG(7)
	logw := []float64{math.Log(0.7), math.Log(0.2), math.Log(0.05), math.Log(0.05)}
	var hits [4]int
	const rounds = 2000
	for i := 0; i < rounds; i++ {
		for _, idx := range selectStratified(logw, 2, rng) {
			hits[idx]++
		}
	}
	if hits[0] < hits[1] {
		t.Fatalf("heavy particle selected less often: %v", hits)
	}
	if hits[0] == 0 {
		t.Fatalf("heavy particle never selected: %v", hits)
	}
}

func TestSelectStratifiedPreservesMultiplicity(t *testing.T) {
	out := selectStratified([]float64{math.Log(3), 0, math.Inf(-1), math.Inf(-1)}, 4, pokerRNG(11))
	if len(out) != 4 || out[0] != 0 || out[1] != 0 || out[2] != 0 || out[3] != 1 {
		t.Fatal(out)
	}
}

func TestSelectStratifiedUniformAndBounds(t *testing.T) {
	rng := pokerRNG(11)
	logw := []float64{0, 0, 0, 0}
	out := selectStratified(logw, 4, rng)
	if len(out) == 0 || len(out) > 4 {
		t.Fatalf("selected %d particles", len(out))
	}
	seen := map[int]bool{}
	for _, idx := range out {
		if idx < 0 || idx >= 4 {
			t.Fatalf("index %d out of range", idx)
		}
		if seen[idx] {
			t.Fatalf("duplicate index %d", idx)
		}
		seen[idx] = true
	}
	empty := selectStratified(logw, 0, rng)
	if empty != nil {
		t.Fatal("zero particles should return nil")
	}
}

// pokerRNG borrows the engine's seed derivation so the test stays deterministic.
func pokerRNG(v uint64) *rand.Rand {
	return poker.RNG(poker.Seed(4242, v))
}
