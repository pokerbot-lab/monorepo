package lab

import (
	"math"
	"testing"
)

func TestRolloutNoiseUsesSiblingDifferencesAndPairsAtRoot(t *testing.T) {
	// Two actions have identical marginal win counts in both arms.
	// Their coupling alone changes the variance of the difference.
	common := meanSiblingVariance([]uint8{7, 0, 3, 4}, 0b11)
	separate := meanSiblingVariance([]uint8{1, 2, 1, 2}, 0b11)
	if common != 0 || math.Abs(separate-4.0/3) > 1e-10 {
		t.Fatalf("wrong sibling variance: %v / %v", common, separate)
	}
	out := summarizeRolloutNoise([]cohortProbeRow{
		{group: 0, noise: rolloutNoiseRow{shared: common, separate: separate, sharedNodes: 8, separateNodes: 10, drawsPerArm: 8}},
		{group: 0, noise: rolloutNoiseRow{shared: common, separate: separate, sharedNodes: 9, separateNodes: 10, drawsPerArm: 8}},
	})
	g := out.Groups[0]
	if g.Roots != 2 || g.DrawsPerArm != 16 || g.SharedNodes != 17 || g.SeparateNodes != 20 ||
		g.DeltaCI95 == nil || *g.DeltaCI95 != [2]float64{-separate, -separate} || out.Groups[1].DeltaCI95 != nil {
		t.Fatalf("incorrect root-paired aggregation: %+v", g)
	}
}
