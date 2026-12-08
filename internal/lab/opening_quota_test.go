package lab

import (
	"testing"

	"pokerlab/internal/wire"
)

func TestOpeningQuotaRespectsItsStartGeneration(t *testing.T) {
	o := Options{AdvantageOpeningQuota: 8, AdvantageOpeningStart: 3}
	if o.openingQuota(1) != 0 || o.openingQuota(2) != 0 || o.openingQuota(3) != 8 || o.openingQuota(4) != 8 {
		t.Fatal("opening quota does not honor its start generation")
	}
	if recoveryVersionFor(o) == recoveryVersionFor(Options{}) {
		t.Fatal("older APIs must not resume a run that uses a different sampler")
	}
}

func TestOpeningReceiptMustMatchTrainingDescriptor(t *testing.T) {
	got := &wire.Trained{Examples: 50, AdvantageOpeningQuota: 8, AdvantageOpeningPool: 12}
	if !validOpeningReceipt(got, 8) || validOpeningReceipt(got, 0) || validOpeningReceipt(&wire.Trained{}, 8) {
		t.Fatal("a worker could silently ignore the requested sampler")
	}
	got.AdvantageOpeningPool = 51
	if validOpeningReceipt(got, 8) {
		t.Fatal("opening stratum cannot exceed the reservoir")
	}
}
