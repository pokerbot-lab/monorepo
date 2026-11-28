package traverse

import (
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

type matchedHandPlan struct {
	roster map[string]bool
	value  cfr.BoundaryModel
}

func bindMatchedHand(j *wire.TraverseJob, rules poker.Rules, models map[string]*wire.Model,
	agents map[string]cfr.Agent, predictor neural.Predictor,
) (matchedHandPlan, error) {
	var plan matchedHandPlan
	if j.MatchedHandLeaf == "" {
		if j.MatchedHeroPolicyId != "" || len(j.MatchedPolicyRoster) != 0 || j.MatchedValueModelId != "" || j.GetMatchedWarmStart() {
			return plan, fmt.Errorf("matched continuation metadata without a matched leaf")
		}
		return plan, nil
	}
	if !cfr.ValidMatchedHandLeaf(j.MatchedHandLeaf) || j.Kind != "regret" || !j.WideRegretHands ||
		!j.ExactBlindClock || j.LateRegretCoverage || j.CommonRolloutRng || j.FullTournamentRegret || guardedFullRegret(j) ||
		j.HandChipRegret || j.ValueModelId != "" || j.StrategyLabelModelId != "" || len(j.Teachers) != 0 || usesTrainingOpponents(j) {
		return plan, fmt.Errorf("incompatible matched hand traversal job")
	}
	if j.GetMatchedWarmStart() && (j.Iteration != 1 || j.MatchedHandLeaf != cfr.MatchedRollout) {
		return plan, fmt.Errorf("warm first traversal is only valid for generation 1 of matched rollout")
	}
	if j.Iteration == 1 && !j.GetMatchedWarmStart() {
		if j.MatchedHeroPolicyId != "" || len(j.MatchedPolicyRoster) != 0 || j.MatchedValueModelId != "" {
			return plan, fmt.Errorf("matched generation 1 must have only uniform sources")
		}
		return plan, nil
	}
	if len(j.MatchedPolicyRoster) != 5 || (j.MatchedValueModelId != "") != (j.MatchedHandLeaf == cfr.MatchedValue) {
		return plan, fmt.Errorf("matched continuation requires the frozen roster and C-only Value")
	}
	var ordered []*wire.Model
	plan.roster = make(map[string]bool, len(j.MatchedPolicyRoster))
	for _, id := range j.MatchedPolicyRoster {
		m := models[id]
		if id == "" || m.GetHead() != "policy" || !m.GetExactBlindClock() || agents[id] == nil {
			return plan, fmt.Errorf("invalid matched frozen Policy")
		}
		plan.roster[id] = true
		ordered = append(ordered, m)
	}
	if !plan.roster[j.MatchedHeroPolicyId] {
		return plan, fmt.Errorf("matched continuation hero Policy is absent from the roster")
	}
	if j.MatchedValueModelId != "" {
		profile, err := cfr.MatchedValueProfile(rules, models[j.MatchedHeroPolicyId], ordered)
		if err != nil {
			return plan, err
		}
		plan.value, err = cfr.BindBoundaryModel(predictor, models[j.MatchedValueModelId], profile)
		if err != nil {
			return plan, err
		}
	}
	return plan, nil
}

func (p matchedHandPlan) evaluator(root *wire.TraverseRoot, j *wire.TraverseJob, c *cfr.Counters,
	agents map[string]cfr.Agent, models map[string]*wire.Model,
) (cfr.HandLeaf, error) {
	continuation := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	for seat, id := range root.ModelIds {
		if j.Iteration == 1 && !j.GetMatchedWarmStart() {
			if id != "" {
				return nil, fmt.Errorf("matched generation 1 root must be uniform")
			}
			continue
		}
		if seat == int(root.Seat) {
			m := models[id]
			if m.GetHead() != "advantage" || !m.GetExactBlindClock() || !m.GetStableAdvantageInference() {
				return nil, fmt.Errorf("matched root hero must use frozen stable Advantage")
			}
			continuation[seat] = agents[j.MatchedHeroPolicyId]
		} else {
			if !p.roster[id] {
				return nil, fmt.Errorf("matched root opponent is absent from frozen roster")
			}
			continuation[seat] = agents[id]
		}
	}
	switch {
	case j.MatchedHandLeaf == cfr.MatchedRollout:
		return cfr.SettledTournamentRollout(continuation, c), nil
	case j.MatchedHandLeaf == cfr.MatchedValue && j.Iteration > 1:
		return cfr.SettledBoundaryValue(p.value, c), nil
	default:
		return nil, nil
	}
}

func CheckMatchedHandReceipt(j *wire.TraverseJob, s *wire.TraverseCounts) error {
	x := s.GetMatchedHand()
	if j.GetMatchedHandLeaf() == "" && x == nil {
		return nil
	}
	if x == nil || !cfr.ValidMatchedHandLeaf(x.Leaf) || x.Leaf != j.GetMatchedHandLeaf() ||
		len(s.RegretHandReached) != 3 || s.ChipRegret != nil || s.FullRegret != nil || s.LateRegret != nil ||
		s.Cuts != 0 || s.ParallelRollouts != 0 || s.CommonRolloutRng {
		return fmt.Errorf("matched hand receipt does not match its leaf recipe")
	}
	n := s.RegretHandReached[0] + s.RegretHandReached[1] + s.RegretHandReached[2]
	if n > s.Roots || x.AbortedRoots > s.Roots-n || x.SettledLeaves < n ||
		x.ChipLeaves+x.ExactLeaves+x.RolloutLeaves+x.ValueLeaves != x.SettledLeaves ||
		(x.RolloutLeaves == 0 && x.RolloutNodes != 0) || x.RolloutNodes < x.RolloutLeaves {
		return fmt.Errorf("invalid matched hand settlement/continuation counts")
	}
	switch {
	case x.Leaf == cfr.MatchedChip || x.Leaf == cfr.MatchedValue && j.Iteration == 1:
		if x.ChipLeaves != x.SettledLeaves {
			return fmt.Errorf("Chip leaf receipt contains tournament continuation")
		}
	case x.Leaf == cfr.MatchedRollout:
		if x.ChipLeaves != 0 || x.ValueLeaves != 0 {
			return fmt.Errorf("rollout leaf receipt contains Chip EV or Value leaves")
		}
	default:
		if x.ChipLeaves != 0 || x.RolloutLeaves != 0 {
			return fmt.Errorf("Value leaf receipt contains Chip EV or rollout leaves")
		}
	}
	return nil
}
