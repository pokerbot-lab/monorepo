package traverse

import (
	"fmt"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

type matchedHandPlan struct {
	roster          map[string]bool
	directAdvantage bool
}

func usesDirectAdvantageRoster(j *wire.TraverseJob) bool {
	if j.GetMatchedHandLeaf() == "" || j.GetMatchedHeroPolicyId() == "" {
		return false
	}
	for _, m := range j.GetModels() {
		if m.GetId() == j.GetMatchedHeroPolicyId() {
			return m.GetHead() == "advantage"
		}
	}
	return false
}

func bindMatchedHand(j *wire.TraverseJob, models map[string]*wire.Model) (matchedHandPlan, error) {
	var plan matchedHandPlan
	if j.MatchedHandLeaf == "" {
		if j.MatchedHeroPolicyId != "" || len(j.MatchedPolicyRoster) != 0 {
			return plan, fmt.Errorf("frozen roster without a Chip EV job")
		}
		return plan, nil
	}
	if j.MatchedHandLeaf != cfr.MatchedChip || j.Kind != "regret" || !j.WideRegretHands ||
		!j.ExactBlindClock || j.LateRegretCoverage || j.CommonRolloutRng || j.FullTournamentRegret || guardedFullRegret(j) ||
		j.HandChipRegret || j.StrategyLabelModelId != "" || len(j.Teachers) != 0 || usesTrainingOpponents(j) {
		return plan, fmt.Errorf("incompatible matched hand traversal job")
	}
	if j.Iteration == 1 {
		if j.MatchedHeroPolicyId != "" || len(j.MatchedPolicyRoster) != 0 {
			return plan, fmt.Errorf("matched generation 1 must have only uniform sources")
		}
		return plan, nil
	}
	if len(j.MatchedPolicyRoster) != 5 {
		return plan, fmt.Errorf("Chip EV requires the five-line frozen roster")
	}
	head := models[j.MatchedPolicyRoster[0]].GetHead()
	plan.directAdvantage = head == "advantage"
	if !plan.directAdvantage && head != "policy" {
		return plan, fmt.Errorf("invalid matched roster head")
	}
	plan.roster = make(map[string]bool, len(j.MatchedPolicyRoster))
	for _, id := range j.MatchedPolicyRoster {
		m := models[id]
		if id == "" || plan.roster[id] || m.GetHead() != head || !m.GetExactBlindClock() ||
			(plan.directAdvantage && !m.GetStableAdvantageInference()) {
			return plan, fmt.Errorf("invalid or mixed matched frozen roster")
		}
		plan.roster[id] = true
	}
	if !plan.roster[j.MatchedHeroPolicyId] {
		return plan, fmt.Errorf("hero's frozen action model is absent from the roster")
	}
	return plan, nil
}

func (p matchedHandPlan) validateRoot(root *wire.TraverseRoot, j *wire.TraverseJob, models map[string]*wire.Model) error {
	for seat, id := range root.ModelIds {
		if j.Iteration == 1 {
			if id != "" {
				return fmt.Errorf("matched generation 1 root must be uniform")
			}
			continue
		}
		if seat == int(root.Seat) {
			m := models[id]
			if m.GetHead() != "advantage" || !m.GetExactBlindClock() || !m.GetStableAdvantageInference() ||
				(p.directAdvantage && id != j.MatchedHeroPolicyId) {
				return fmt.Errorf("matched root hero must use its frozen stable Advantage")
			}
		} else {
			if !p.roster[id] {
				return fmt.Errorf("matched root opponent is absent from frozen roster")
			}
		}
	}
	return nil
}

func CheckMatchedHandReceipt(j *wire.TraverseJob, s *wire.TraverseCounts) error {
	x := s.GetMatchedHand()
	if j.GetMatchedHandLeaf() == "" && x == nil {
		if s.GetTraversalActions() != nil {
			return fmt.Errorf("matched action counts on a non-matched job")
		}
		return nil
	}
	if x == nil || x.Leaf != cfr.MatchedChip || x.Leaf != j.GetMatchedHandLeaf() ||
		len(s.RegretHandReached) != 3 || s.ChipRegret != nil || s.FullRegret != nil || s.LateRegret != nil ||
		s.Cuts != 0 || s.ParallelRollouts != 0 || s.CommonRolloutRng {
		return fmt.Errorf("matched hand receipt does not match its leaf recipe")
	}
	n := s.RegretHandReached[0] + s.RegretHandReached[1] + s.RegretHandReached[2]
	if n > s.Roots || x.AbortedRoots > s.Roots-n || x.SettledLeaves < n || x.ChipLeaves != x.SettledLeaves {
		return fmt.Errorf("invalid Chip EV settlement counts")
	}
	if a := s.GetTraversalActions(); a != nil {
		var count uint64
		for _, cells := range [][]uint64{a.PrefixHero, a.PrefixOpponents, a.TreeOpponents} {
			if len(cells) != cfr.ActionHistogramSize {
				return fmt.Errorf("invalid traversal action dimensions")
			}
			for _, x := range cells {
				if x > s.GetNodes()-count {
					return fmt.Errorf("more sampled actions than visited nodes")
				}
				count += x
			}
		}
	}
	return nil
}
