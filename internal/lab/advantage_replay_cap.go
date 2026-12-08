package lab

import (
	"fmt"
	"math"

	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func (o Options) capsAdvantageReplay(it int) bool {
	return o.FrozenPrefix != nil && it > o.FrozenPrefix.Through && o.AdvantageCurrentReplayCap > 0
}

func (o Options) advantageReplayPlan(it int, stages []DatasetStage) (*wire.AdvantageReplayCap, error) {
	if !o.capsAdvantageReplay(it) {
		return nil, nil
	}
	var plan *wire.AdvantageReplayCap
	for _, p := range stages {
		if p.Kind != "regret" {
			continue
		}
		if plan != nil || p.Examples > math.MaxInt64 || it > math.MaxInt32 {
			return nil, fmt.Errorf("invalid current regret dataset size for the Advantage replay cap")
		}
		plan = &wire.AdvantageReplayCap{Iteration: int32(it), CurrentRows: int64(p.Examples), MaxRows: o.AdvantageCurrentReplayCap}
	}
	if plan == nil {
		return nil, fmt.Errorf("current regret dataset is required for the Advantage replay cap")
	}
	return plan, nil
}

func confirmReplayCap(t *wire.Trained, plan *wire.AdvantageReplayCap) bool {
	return t != nil && proto.Equal(t.GetAdvantageReplayCap(), plan) &&
		(plan == nil || t.GetSeen() >= min(plan.CurrentRows, plan.MaxRows))
}
