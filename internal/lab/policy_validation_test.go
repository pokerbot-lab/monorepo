package lab

import (
	"math"
	"testing"

	"pokerlab/internal/cfr"
)

func TestPolicyHoldoutMeasuresDistributions(t *testing.T) {
	teacher := cfr.Distribution{1}
	student := cfr.Distribution{0.75, 0.25}
	b := policyDecisionLoss(teacher, student, 0b11)
	q := summarizePolicy([]policyBlock{{0: b}}, 0)
	if q.Decisions != 1 || q.Tournaments != 1 || q.PolicyCE != -math.Log(0.75) ||
		q.UniformCE != math.Log(2) || q.TeacherEntropy != 0 || q.TeacherKL != q.PolicyCE || q.TotalVariation != 0.25 ||
		q.DeltaCI95 != nil {
		t.Fatalf("unexpected holdout scores: %+v", q)
	}
	b = policyDecisionLoss(cfr.Distribution{0.25, 0, 0.75}, cfr.Distribution{0.25, 0, 0.75}, 0b101)
	q = summarizePolicy([]policyBlock{{0: b}}, 0)
	if q.TeacherKL != 0 || q.TotalVariation != 0 || q.TeacherEntropy != q.PolicyCE || q.UniformCE != math.Log(2) {
		t.Fatalf("exact match did not give KL=TV=0: %+v", q)
	}
	zero := policyDecisionLoss(teacher, cfr.Distribution{0, 1}, 0b11)
	if math.IsInf(zero.ce, 0) || zero.tv != 1 {
		t.Fatalf("zero support is not scored correctly: %+v", zero)
	}
}

func TestPolicyHoldoutWeightsDecisionsButClustersTournaments(t *testing.T) {
	result := []policyBlock{
		{0: {n: 4, ce: 4, entropy: 2, uniformCE: 8}, 2: {n: 4, ce: 4, entropy: 2, uniformCE: 8}},
		{0: {n: 1, ce: 4, entropy: 0.5, uniformCE: 2}, 3: {n: 1, ce: 4, entropy: 0.5, uniformCE: 2}},
	}
	q := summarizePolicy(result, 0)
	if q.Decisions != 5 || q.PolicyCE != 1.6 || q.UniformCE != 2 || q.TeacherKL != 1.1 ||
		q.Tournaments != 2 || q.DeltaCI95 == nil || q.DeltaCI95[0] >= -0.4 || q.DeltaCI95[1] <= 0 {
		t.Fatalf("incorrect decision weighting or uncertainty: %+v", q)
	}
	hu := summarizePolicy(result, 2)
	if hu.Decisions != 4 || hu.Tournaments != 1 || hu.DeltaCI95 != nil || summarizePolicy(result, 1) != nil {
		t.Fatal("reported uncertainty without independent tournaments")
	}
}
