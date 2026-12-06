package vr

import (
	"math"
	"testing"
)

func closeTo(got, want float64) bool { return math.Abs(got-want) < 1e-12 }

func TestPredictiveTargetAndSignedFallback(t *testing.T) {
	old := Values{3, -8, 10, 4}
	instant := Values{-4, -2, 0, 100}
	got, err := CumulativeTarget(old, instant, 0b111, 2, 2.3)
	if err != nil || got != (Values{-2.5, -2, 5}) {
		t.Fatalf("second iteration: %v, %v", got, err)
	}
	got, err = CumulativeTarget(old, instant, 0b111, 1, 2.3)
	if err != nil || got != (Values{-4, -2}) {
		t.Fatalf("first iteration: %v, %v", got, err)
	}
	for _, s := range []struct {
		scores Values
		p      Distribution
	}{
		{Values{-5, -1, -3, 100}, Distribution{0, 1}},
		{Values{-1, -1, -3, 100}, Distribution{.5, .5}},
		{Values{}, Distribution{1.0 / 3, 1.0 / 3, 1.0 / 3}},
		{Values{1, 3, -3}, Distribution{.25, .75}},
	} {
		p, err := RegretMatching(s.scores, 0b111)
		if err != nil || p != s.p {
			t.Errorf("%v: got %v, %v; want %v", s.scores, p, err, s.p)
		}
	}
}

func TestOutcomeSamplingIsUnbiasedOnExactThreePlayerTree(t *testing.T) {
	// Each of three different seats acts once. Enumerate *all* sampled paths
	// and compare their weighted mean to an independent exact policy value.
	sigma := [3]Distribution{{.8, .2}, {0, 1}, {.35, .65}}
	xi := sigma
	xi[0] = behavior(sigma[0], 3, .6)
	q := [3]Values{{-2, 3}, {1, -1}, {2, -.5}} // Deliberately inaccurate fixed baseline.
	value := func(a, b, c int) float64 { return float64(2*a-b+3*c+a*c-1) / 5 }
	var exact, sampled Values
	var sampledMean float64
	for a := range 2 {
		for b := range 2 {
			for c := range 2 {
				v := value(a, b, c)
				exact[a] += sigma[1][b] * sigma[2][c] * v
				w := xi[0][a] * xi[1][b] * xi[2][c]
				if w == 0 {
					continue
				}
				_, child, err := CorrectedValues(q[2], sigma[2], xi[2], 3, c, v)
				if err != nil {
					t.Fatal(err)
				}
				_, child, err = CorrectedValues(q[1], sigma[1], xi[1], 3, b, child)
				if err != nil {
					t.Fatal(err)
				}
				backed, mean, err := CorrectedValues(q[0], sigma[0], xi[0], 3, a, child)
				if err != nil {
					t.Fatal(err)
				}
				for k := range 2 {
					sampled[k] += w * backed[k]
				}
				sampledMean += w * mean
			}
		}
	}
	exactMean := sigma[0][0]*exact[0] + sigma[0][1]*exact[1]
	if !closeTo(sampled[0], exact[0]) || !closeTo(sampled[1], exact[1]) || !closeTo(sampledMean, exactMean) {
		t.Fatalf("biased correction: exact %v/%f vs sampled %v/%f", exact, exactMean, sampled, sampledMean)
	}
	if _, _, err := CorrectedValues(q[0], sigma[0], Distribution{1}, 3, 0, .3); err == nil {
		t.Fatal("accepted a target policy without sampling support")
	}
}

func TestCriticTerminalNeverBootstraps(t *testing.T) {
	next := Values{.4, -.1, math.NaN()}
	v, err := CriticTarget(0, false, Distribution{.2, .8}, next, 3)
	if err != nil || !closeTo(v, 0) {
		t.Fatalf("wrong next-policy dot product: %v (%v)", v, err)
	}
	v, err = CriticTarget(-.2, true, Distribution{}, next, 0)
	if err != nil || v != -.2 {
		t.Fatalf("terminal values used next state: %v (%v)", v, err)
	}
}
