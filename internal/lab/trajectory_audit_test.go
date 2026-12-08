package lab

import (
	"math"
	"testing"

	"pokerlab/internal/cfr"
)

func TestPairedTrajectoryGroupsCountOnlySupportedDecisions(t *testing.T) {
	blocks := make([]traceBlock, 4)
	for i := range blocks {
		x := cfr.TraceDecision{Players: 3, Street: 0, FacingBet: true, Opening: true, Supported: true, Legal: 3,
			Teacher: cfr.Distribution{.75, .25}, Control: cfr.Distribution{.75, .25},
			Student: cfr.Distribution{.75, .25}}
		blocks[i].record(cfr.TeacherTrace, x)
		x.Student = cfr.Distribution{.5, .5}
		blocks[i].record(cfr.StudentTrace, x)
		x.Supported = false
		blocks[i].record(cfr.StudentTrace, x)
	}
	s, a := summarizeTrace(blocks, cfr.StudentTrace, 6), summarizeTrace(blocks, cfr.TeacherTrace, 6)
	if s.Decisions != 4 || s.Unsupported != 4 || s.TeacherFold != .75 || s.StudentFold != .5 ||
		s.ControlKL != 0 || s.StudentKL <= 0 || a.StudentKL != 0 {
		t.Fatalf("bad conditional metrics: %+v %+v", s, a)
	}
	delta := traceKLInterval(blocks, 6, a, s)
	if delta == nil || math.Abs(delta[0]-s.StudentKL) > 1e-12 || math.Abs(delta[1]-s.StudentKL) > 1e-12 {
		t.Fatalf("identical blocks should have no uncertainty: %v", delta)
	}
	if summarizeTrace(blocks, cfr.StudentTrace, 4) != nil {
		t.Fatal("preflop 3-max decisions leaked into HU postflop")
	}
}
