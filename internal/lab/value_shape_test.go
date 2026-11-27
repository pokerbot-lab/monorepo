package lab

import (
	"testing"

	"pokerlab/internal/wire"
)

func TestIndependentValueArchitectureAndRecoveryVersion(t *testing.T) {
	base := Options{PopulationValues: true, PopulationFixedLines: true, PopulationValueSteps: 1024}
	opt := base
	opt.ValueWidth, opt.ValueBlocks = 448, 5
	if err := opt.validateValueShape(); err != nil || recoveryVersionFor(opt) == recoveryVersionFor(base) ||
		recoveryVersionFor(Options{}) != recoveryVersion {
		t.Fatalf("invalid shape or recovery version: %v", err)
	}
	for _, head := range []string{"advantage", "policy", "value"} {
		job := &wire.Training{Head: head, Width: 256, Blocks: 3, Steps: 6144}
		opt.applyValuePlan(job)
		if head == "value" {
			if job.Width != 448 || job.Blocks != 5 || job.Steps != 1024 {
				t.Fatalf("wrong Value descriptor: %v", job)
			}
		} else if job.Width != 256 || job.Blocks != 3 || job.Steps != 6144 {
			t.Fatalf("affected unrelated head: %v", job)
		}
	}
	legacy := &wire.Training{Head: "value", Width: 256, Blocks: 3, Steps: 6144}
	base.applyValuePlan(legacy)
	if legacy.Width != 256 || legacy.Blocks != 3 || legacy.Steps != 1024 {
		t.Fatalf("changed legacy Value descriptor: %v", legacy)
	}
	for _, bad := range []Options{{ValueWidth: 448}, {PopulationValues: true, ValueWidth: 450}, {PopulationValues: true, ValueBlocks: 13}} {
		if bad.validateValueShape() == nil {
			t.Fatalf("accepted invalid Value override: %+v", bad)
		}
	}
}
