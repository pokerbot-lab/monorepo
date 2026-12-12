package wta

import (
	"math"
	"testing"
)

// The Go feature vector must equal the trainer's, otherwise the exported net is
// fed different numbers than it was fitted on. Values produced by
// neural_agent/vr/hawk_wta_train.py for row [500,300,700, button 2, level 3,
// clock 30, hand 1, BB 20, next BB 30, 2 hands to level, 5 per level, 500 start].
func TestFeaturesMatchTrainer(t *testing.T) {
	row := Snapshot{Stacks: [3]int{500, 300, 700}, Button: 2, Seat: 1,
		BB: 20, NextBB: 30, HandsToLevel: 2, HandsPerLevel: 5, StartStack: 500, Total: 1500}
	want := []float64{
		0.2, 0.466666666667, 0.333333333333, 0.0, 0.0, 0.0, 1.0, 1.426777566187,
		0.333333333333, 1.638126971759, 1.554151525271, 0.0, 0.0, 0.0, 0.0,
		1.426777566187, 1.554151525271, 0.013333333333, 0.721788890048, 0.5,
		0.25, -0.25, 1.0, 0.2, 0.133333333333,
	}
	got := Features(row)
	if len(got) != len(want) {
		t.Fatalf("feature count %d, want %d", len(got), len(want))
	}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			t.Fatalf("feature %d = %.12f, want %.12f", i, got[i], want[i])
		}
	}
}

// With a zero residual the net must reproduce the analytic share: that is the
// guarantee that the network is a residual over ICM, not a replacement.
func TestZeroResidualEqualsICM(t *testing.T) {
	net := &Net{layers: []layer{
		{W: make([][]float64, 1), B: []float64{0}},
	}}
	net.layers[0].W[0] = make([]float64, 25)
	for _, chips := range [][3]int{{500, 500, 500}, {1000, 250, 250}, {1400, 100, 0}} {
		for seat := 0; seat < 3; seat++ {
			snap := Snapshot{Stacks: chips, Button: 0, Seat: seat, BB: 20, NextBB: 20,
				HandsToLevel: 1, HandsPerLevel: 1, StartStack: 500, Total: 1500}
			got := net.Win(snap)
			want := float64(chips[seat]) / 1500
			if math.Abs(got-want) > 1e-9 {
				t.Fatalf("stacks %v seat %d: %.9f, want %.9f", chips, seat, got, want)
			}
		}
	}
}

// A positive residual must raise the winner probability for the same chips.
func TestResidualRaisesProbability(t *testing.T) {
	zero := &Net{layers: []layer{{W: [][]float64{make([]float64, 25)}, B: []float64{0}}}}
	hot := &Net{layers: []layer{{W: [][]float64{make([]float64, 25)}, B: []float64{0.5}}}}
	snap := Snapshot{Stacks: [3]int{500, 500, 500}, Button: 0, Seat: 0, BB: 20, NextBB: 20,
		HandsToLevel: 1, HandsPerLevel: 1, StartStack: 500, Total: 1500}
	w, h := zero.Win(snap), hot.Win(snap)
	if !(h > w) {
		t.Fatalf("positive residual did not raise the probability: %.6f vs %.6f", h, w)
	}
	if h >= 1 || h <= 0 {
		t.Fatalf("probability out of range: %f", h)
	}
}

// HU is encoded explicitly and the empty third seat must contribute nothing.
func TestHeadsUpEmptySeat(t *testing.T) {
	snap := Snapshot{Stacks: [3]int{700, 800, 0}, Button: 0, Seat: 1, BB: 20, NextBB: 20,
		HandsToLevel: 1, HandsPerLevel: 1, StartStack: 500, Total: 1500}
	f := Features(snap)
	if f[3] != 1 {
		t.Fatalf("HU flag = %v", f[3])
	}
	if f[2] != 0 || f[10] != 0 {
		t.Fatalf("empty seat shares = %v/%v", f[2], f[10])
	}
	// Button is SB in HU: seat 0 is both, seat 1 is BB.
	if f[4] != 0 || f[5] != 0 || f[6] != 1 {
		t.Fatalf("HU seat1 flags BTN/SB/BB = %v/%v/%v", f[4], f[5], f[6])
	}
	btn := Features(Snapshot{Stacks: [3]int{700, 800, 0}, Button: 0, Seat: 0, BB: 20, NextBB: 20,
		HandsToLevel: 1, HandsPerLevel: 1, StartStack: 500, Total: 1500})
	if btn[4] != 1 || btn[5] != 1 || btn[6] != 0 {
		t.Fatalf("HU button flags BTN/SB/BB = %v/%v/%v", btn[4], btn[5], btn[6])
	}
}
