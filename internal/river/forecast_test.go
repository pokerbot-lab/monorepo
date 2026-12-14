package river

import "testing"

func TestForecastBrierUsesBinaryLabelsNotSquaredDeviationFromTheirMean(t *testing.T) {
	if got := brier(.5, .5); got != .25 {
		t.Fatalf("incorrect Brier against a balanced set of binary labels: %v", got)
	}
}
