package lab

import (
	"testing"

	"pokerlab/internal/cfr"
)

func TestAdvantageCurveUsesMatchedPoolsAndFixedCheckpoints(t *testing.T) {
	o := Options{Steps: 256, TrainBatch: 64, Reservoir: 150_000}
	p, err := planAdvantageCurve(512, o, 441_356)
	if err != nil || len(p.Points) != 12 {
		t.Fatalf("incomplete curve: %v", err)
	}
	for i, w := range []int{128, 256} {
		for j, n := range []int{150_000, 441_356} {
			for k, step := range []int{256, 1024, 4096} {
				a := p.Points[6*i+3*j+k]
				if a.Architecture.Width != w || a.Capacity != n || a.Steps != step {
					t.Fatalf("wrong curve point: %+v", a)
				}
			}
		}
	}
	o.TrainBatch = 32
	if _, err := planAdvantageCurve(512, o, 441_356); err == nil {
		t.Fatal("curve accepted a different minibatch recipe")
	}
}

func TestAdvantageCurveSelectionDoesNotUseTrainingLoss(t *testing.T) {
	a := []AdvantageCurvePoint{
		{Trace: &AdvantageCurveTrace{TrainingLoss: .12}, Selection: []cfr.Score{{DeltaPct: 0}, {DeltaPct: 0}}},
		{Trace: &AdvantageCurveTrace{TrainingLoss: .01}, Selection: []cfr.Score{{DeltaPct: 1}, {DeltaPct: -3}}},
		{Trace: &AdvantageCurveTrace{TrainingLoss: .13}, Selection: []cfr.Score{{DeltaPct: 1}, {DeltaPct: 2}}},
		{Trace: &AdvantageCurveTrace{TrainingLoss: .08}, Selection: []cfr.Score{{DeltaPct: 2}, {DeltaPct: 1}}},
	}
	if got := pickAdvantageCurvePoint(a); got != 2 {
		t.Fatalf("wrong curve selection, got %d", got)
	}
	x := AdvantageCurveTrace{Steps: 256, Draws: 16_384, DistinctRows: 15_500, DistinctObservations: 14_000, OrderedPositions: "a"}
	y := x
	y.TrainingLoss = .2
	if !identicalCurveExposure(&x, &y) {
		t.Fatal("different loss does not imply different replay")
	}
	y.OrderedPositions = "b"
	if identicalCurveExposure(&x, &y) {
		t.Fatal("different order accepted as the same training exposure")
	}
}
