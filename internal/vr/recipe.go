// Package vr implements the hand-local 3-Max VR-DeepPDCFR+ contract. It
// deliberately has no dependency on the legacy training orchestration.
package vr

import (
	"fmt"

	"pokerlab/internal/poker"
)

const Protocol = "pokerlab-vr-deep-pdcfr-3p-v1"

type HeadBudget struct {
	Steps                        int
	Width, Blocks, FFN           int
	MinParameters, MaxParameters int
}

type Recipe struct {
	Iterations, Episodes, ProtectedStarts int
	Epsilon, Alpha, Gamma                 float64
	PayoutBuyIns                          [poker.Seats]int
	R, Instant, Q, Pi                     HeadBudget
	QCapacity, PiCapacity                 int
}

// Spin4x is the production budget, not a pilot configuration. The final
// parameter counts must be verified by the worker before training.
func Spin4x() Recipe {
	return Recipe{
		Iterations: 10000, Episodes: 10000, ProtectedStarts: 500,
		Epsilon: .6, Alpha: 2.3, Gamma: 2, PayoutBuyIns: [poker.Seats]int{4, 0, 0},
		R:         HeadBudget{750, 192, 5, 1024, 2000000, 5000000},
		Instant:   HeadBudget{750, 128, 4, 768, 1000000, 2000000},
		Q:         HeadBudget{1000, 192, 5, 1024, 2000000, 5000000},
		Pi:        HeadBudget{5000, 192, 4, 768, 1000000, 3000000},
		QCapacity: 1000000, PiCapacity: 1000000,
	}
}

func (r Recipe) ValidateTrainingRules(rules poker.Rules) error {
	if err := rules.Validate(); err != nil {
		return err
	}
	if rules.PlayersAtStart() != 3 || rules.StartingStack != 500 || !rules.ExactBlindClock ||
		r.PayoutBuyIns != ([poker.Seats]int{4, 0, 0}) {
		return fmt.Errorf("VR Spin 3-Max ×4 requires 500 chips per seat, exact clock and (4,0,0) payouts")
	}
	return nil
}
