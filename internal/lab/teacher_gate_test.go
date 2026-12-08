package lab

import (
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestTeacherGateRejectsOnlyMaterialConfidentLoss(t *testing.T) {
	report := TeacherGateReport{Method: teacherGateMethod, Proposed: "candidate", Baseline: "incumbent"}
	for _, l := range cfr.Baselines() {
		report.Results = append(report.Results, cfr.Score{Lineup: l.Name, HeadsUp: l.HeadsUp,
			Seeds: 256, DeltaPct: -7, IntervalPct: &[2]float64{-10, -4}})
	}
	if !report.valid("candidate", teacherGateMethod, "incumbent", 256) || rejectsTeacher(report.Results, teacherGateMethod) {
		t.Fatal("an interval crossing the material-loss threshold should not reject")
	}
	report.Results[1].IntervalPct = &[2]float64{-9, -6}
	if !rejectsTeacher(report.Results, teacherGateMethod) || report.valid("candidate", teacherGateMethod, "incumbent", 256) {
		t.Fatal("a clear loss must reject, including in persisted metadata")
	}
	report.Rejected = true
	if !report.valid("candidate", teacherGateMethod, "incumbent", 256) || report.valid("candidate", teacherGateMethod, "wrong baseline", 256) {
		t.Fatal("the decision must be pinned to its original checkpoints")
	}
}

func TestPriorTeacherGateStartsWithoutIncumbentAndPinsWeights(t *testing.T) {
	old := Options{TeacherGateSeeds: 1024}
	current := Options{TeacherGateSeeds: 1024, TeacherGatePrior: true}
	prior := []teacherPlan{{weight: 1}, {model: &wire.Model{Id: "teacher"}, weight: 2}}
	if method, _ := current.teacherGateReference(1, "", prior); method != "" {
		t.Fatal("prior gate ran without any fitted history")
	}
	method, base := current.teacherGateReference(2, "", prior)
	if method != teacherGatePriorMethod || base == "" || recoveryVersionFor(current) == recoveryVersionFor(old) {
		t.Fatal("prior gate was not pinned or versioned")
	}
	if method, _ := old.teacherGateReference(2, "", prior); method != "" {
		t.Fatal("legacy semantics changed")
	}
	if _, same := current.teacherGateReference(2, "ignored-incumbent", prior); base != same {
		t.Fatal("prior gate depended on the incumbent")
	}
	prior[1].weight++
	if _, changed := current.teacherGateReference(2, "", prior); base == changed {
		t.Fatal("prior gate did not pin mixture weights")
	}
	scores := []cfr.Score{{IntervalPct: &[2]float64{-5, -3.25}}}
	if !rejectsTeacher(scores, teacherGatePriorMethod) || rejectsTeacher(scores, teacherGateMethod) {
		t.Fatal("prior gate did not apply its separately versioned threshold")
	}
}

func TestRejectedAdvantageIsNotTheCurrentTeacher(t *testing.T) {
	a, b := &wire.Trained{Model: &wire.Model{Id: "a"}}, &wire.Trained{Model: &wire.Model{Id: "b"}}
	history := []Generation{{Iteration: 1, Advantage: a}, {Iteration: 2, Advantage: b, TeacherGate: &TeacherGateReport{Rejected: true}}}
	if got := lastAdmittedAdvantage(history); got != a {
		t.Fatalf("using rejected teacher: %v", got)
	}
	history[1].TeacherGate.Rejected = false
	if got := lastAdmittedAdvantage(history); got != b {
		t.Fatalf("failed to advance teacher: %v", got)
	}
	if recoveryVersionFor(Options{}) != recoveryVersion || recoveryVersionFor(Options{TeacherGateSeeds: 256}) == recoveryVersion {
		t.Fatal("a pre-gate API could misinterpret a guarded run")
	}
}
