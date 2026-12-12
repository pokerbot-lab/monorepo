package wta

import (
	"math"
	"testing"
)

// The Go feature vector must equal the trainer's, otherwise the exported net is
// fed different numbers than it was fitted on. Values produced by
// neural_agent/vr/hawk_wta_train.py for stacks [500,300,700], button 2,
// level 3, clock 30, seat 1, total 1500.
func TestFeaturesMatchTrainer(t *testing.T) {
	want := []float64{
		0.2, 0.466666666667, 0.333333333333, 0.777075762636, 0.713388783094,
		0.819063485879, 0.713388783094, 0.819063485879, 0.777075762636, 1, 0, 0, 0, 1,
		0.1875, 1, 0.05, 0.15, 0.35, 0.25, 0.428571428571, -0.266666666667, 0, 1, 1,
	}
	got := Features([3]int{500, 300, 700}, 2, 3, 30, 1, 1500)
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
			got := net.Win(chips, 0, 0, 0, seat, 1500)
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
	w, h := zero.Win([3]int{500, 500, 500}, 0, 0, 0, 0, 1500), hot.Win([3]int{500, 500, 500}, 0, 0, 0, 0, 1500)
	if !(h > w) {
		t.Fatalf("positive residual did not raise the probability: %.6f vs %.6f", h, w)
	}
	if h >= 1 || h <= 0 {
		t.Fatalf("probability out of range: %f", h)
	}
}
