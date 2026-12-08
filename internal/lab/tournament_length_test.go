package lab

import (
	"math"
	"testing"
)

func TestLengthProposalUsesTrainingHalfAndMeasuresHeldOutReach(t *testing.T) {
	p := TournamentLengthProfile{Tournaments: 4}
	p.record(1, []lengthVisit{{hand: 1, live: true, decisions: 2, multi: 2}}, false)
	p.record(3, []lengthVisit{{hand: 1, live: true}, {hand: 3, mode: 1, live: true, decisions: 2, multi: 2}}, false)
	p.record(6, []lengthVisit{{hand: 1, live: true}, {hand: 3, mode: 1, decisions: 0}}, true)
	p.record(10, []lengthVisit{{hand: 1, live: true}, {hand: 3, mode: 1, live: true}}, true)
	p.finish(2)
	if p.Mean != 5 || p.Median != 3 || p.P90 != 10 || p.ThreeToSix != 2 ||
		p.Hands[2].AtLeast != 3 || p.Hands[2].Multi != [2]int{0, 2} ||
		p.Hands[0].ProposedWeight != .5 || p.Hands[2].ProposedWeight != .5 ||
		math.Abs(p.NewReach-.75) > 1e-12 || math.Abs(p.OldReach-.515625) > 1e-12 {
		t.Fatalf("bad counts or held-out reach: %+v", p)
	}
}
