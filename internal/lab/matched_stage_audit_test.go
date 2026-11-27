package lab

import (
	"reflect"
	"testing"

	"pokerlab/internal/wire"
)

func TestMatchedStagesUseActualAdmissionAndKeepLatestSeparate(t *testing.T) {
	adv := func(id string) *wire.Trained { return &wire.Trained{Model: &wire.Model{Id: id, Head: "advantage"}} }
	g := []Generation{
		{Iteration: 1, Advantage: adv("accepted")},
		{Iteration: 2, Advantage: adv("rejected-early"), TeacherGate: &TeacherGateReport{Rejected: true}},
		{Iteration: 3, Advantage: adv("rejected-latest"), TeacherGate: &TeacherGateReport{Rejected: true}},
	}
	latest, mix, routed, err := stageTeacherPlans(g)
	if err != nil || !reflect.DeepEqual(auditStageSnapshots(latest), []AuditStageSnapshot{{"rejected-latest", 1}}) ||
		!reflect.DeepEqual(auditStageSnapshots(mix), []AuditStageSnapshot{{"uniform-legal-v1", 1}, {"accepted", 2}}) ||
		!reflect.DeepEqual(routed, []*wire.Model{g[0].Advantage.Model, g[2].Advantage.Model}) {
		t.Fatalf("wrong checkpoint selection: %v %v %v %v", latest, mix, routed, err)
	}
	g[2].TeacherGate.Rejected = false
	_, mix, _, err = stageTeacherPlans(g)
	if err != nil || !reflect.DeepEqual(auditStageSnapshots(mix), []AuditStageSnapshot{{"uniform-legal-v1", 1}, {"accepted", 2}, {"rejected-latest", 4}}) {
		t.Fatalf("changed iteration weights: %v %v", mix, err)
	}
	g[2].Iteration = 4
	if _, _, _, err := stageTeacherPlans(g); err == nil {
		t.Fatal("accepted a noncontiguous training history")
	}
}
