// Package vr implements the hand-local 3-Max VR-DeepPDCFR+ contract. It
// deliberately has no dependency on the legacy training orchestration.
package vr

import (
	"fmt"

	poker "github.com/pokerbot-lab/poker-core/game"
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
