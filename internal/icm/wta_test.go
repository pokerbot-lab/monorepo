package icm

import (
	"math"
	"testing"
)

func TestWTASumsToOneAndTracksStacks(t *testing.T) {
	cases := [][3]int{
		{500, 500, 500},
		{1000, 300, 200},
		{1400, 50, 50},
		{250, 250, 0},
		{1499, 1, 0},
	}
	for _, stacks := range cases {
		p := WTA(stacks)
		var sum float64
		for i, s := range stacks {
			sum += p[i]
			if s == 0 && p[i] != 0 {
				t.Fatalf("busted seat %d has probability %f for %v", i, p[i], stacks)
			}
			if s > 0 && p[i] <= 0 {
				t.Fatalf("live seat %d has probability %f for %v", i, p[i], stacks)
			}
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Fatalf("probabilities sum to %f for %v", sum, stacks)
		}
	}
}

func TestWTAMonotoneInStack(t *testing.T) {
	low := WTA([3]int{300, 600, 600})[0]
	high := WTA([3]int{600, 300, 600})[0]
	if !(high > low) {
		t.Fatalf("win probability did not grow with the stack: %f vs %f", high, low)
	}
}

func TestDeltaWTAConservesProbabilities(t *testing.T) {
	before := [3]int{1000, 300, 200}
	after := [3]int{200, 1100, 200}
	var sum float64
	for seat := 0; seat < 3; seat++ {
		sum += DeltaWTA(before, after, seat)
	}
	if math.Abs(sum) > 1e-12 {
		t.Fatalf("probability changes sum to %f, want 0", sum)
	}
	// The seat that lost chips must lose win probability.
	if DeltaWTA(before, after, 0) >= 0 {
		t.Fatal("seat 0 gained probability while losing chips")
	}
	if DeltaWTA(before, after, 1) <= 0 {
		t.Fatal("seat 1 lost probability while gaining chips")
	}
}

func TestDeltaWTAEqualsChipShareDeltaForLinearICM(t *testing.T) {
	before := [3]int{900, 400, 200}
	after := [3]int{1100, 300, 100}
	const total = 1500.0
	for seat := 0; seat < 3; seat++ {
		chip := float64(after[seat]-before[seat]) / total
		wta := DeltaWTA(before, after, seat)
		if math.Abs(chip-wta) > 1e-12 {
			t.Fatalf("seat %d: chip share delta %.12f != WTA delta %.12f", seat, chip, wta)
		}
	}
}
