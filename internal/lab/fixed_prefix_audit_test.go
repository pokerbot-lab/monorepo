package lab

import (
	"math"
	"testing"

	"pokerlab/internal/cfr"
)

func TestPrefixAuditKeepsMissedRootsInTheWeightedDenominator(t *testing.T) {
	base := &cfr.PrefixChoice{Slot: 0, Legal: 3, Base: 1, Proposal: 1, Uniform: .5}
	sampledRare := &cfr.PrefixChoice{Slot: 1, Legal: 3, Base: 0, Proposal: .125, Uniform: .5}
	sampledCommon := &cfr.PrefixChoice{Slot: 0, Legal: 3, Base: 1, Proposal: .875, Uniform: .5}
	var s PrefixBandAudit
	for _, p := range []cfr.RegretPrefixPair{
		{Baseline: cfr.RegretPrefixProbe{Choice: base}, Explored: cfr.RegretPrefixProbe{Choice: sampledRare, Reached: true, Active: 2}},
		{Baseline: cfr.RegretPrefixProbe{Choice: base}, Explored: cfr.RegretPrefixProbe{Choice: sampledCommon}},
		{},
	} {
		if err := s.record(p, .25); err != nil {
			t.Fatal(err)
		}
	}
	s.finish()
	if s.Attempts != 3 || s.Eligible != 2 || s.ChangedAction != 1 || s.NewAction != 1 || s.Gained != 1 ||
		s.ProposedHU != 1 || s.WeightMax != 4 || math.Abs(s.UniformReach-4/(4+4.0/7+1)) > 1e-10 ||
		s.EffectiveRoots >= 3 || s.EffectiveRoots < 1 {
		t.Fatalf("wrong audit summary: %+v", s)
	}
}
