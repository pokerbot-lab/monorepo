package lab

import (
	"context"
	"fmt"
	"log"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type AuditStageSnapshot struct {
	Checkpoint string `json:"checkpoint"`
	Weight     int    `json:"weight"`
}

type MatchedStageArm struct {
	Name      string               `json:"name"`
	Candidate []AuditStageSnapshot `json:"candidate"`
	Control   []AuditStageSnapshot `json:"control"`
	Results   []cfr.Score          `json:"results"`
}

type MatchedStageAudit struct {
	ControlRun string            `json:"control_run"`
	Opponents  []LearnedOpponent `json:"opponents,omitempty"`
	Arms       []MatchedStageArm `json:"arms"`
}

type stagePair struct {
	name               string
	candidate, control []teacherPlan
}

// The mixture is the actual admitted set, not the proposed one. The
// latest-Advantage arm still diagnoses the rejected head, if any.
func stageTeacherPlans(history []Generation) (latest, admitted []teacherPlan, models []*wire.Model, err error) {
	if len(history) == 0 || len(history) > 64 {
		return nil, nil, nil, fmt.Errorf("matched stages require 1..64 published generations")
	}
	admitted = []teacherPlan{{weight: 1}}
	for i, g := range history {
		model := g.Advantage.GetModel()
		if g.Iteration != i+1 || model.GetHead() != "advantage" {
			return nil, nil, nil, fmt.Errorf("generation %d has no published Advantage", i+1)
		}
		w := i + 2
		if g.admitsTeacher() {
			admitted = append(admitted, teacherPlan{model: model, weight: w})
			models = append(models, model)
		}
		if i == len(history)-1 {
			latest = []teacherPlan{{model: model, weight: 1}}
			if !g.admitsTeacher() {
				models = append(models, model)
			}
		}
	}
	return latest, admitted, models, nil
}

func auditStageSnapshots(plan []teacherPlan) []AuditStageSnapshot {
	out := make([]AuditStageSnapshot, 0, len(plan))
	for _, p := range plan {
		out = append(out, AuditStageSnapshot{Checkpoint: checkpointName(p.model), Weight: p.weight})
	}
	return out
}

func auditMatchedStages(ctx context.Context, o PolicyAuditOptions, source manifest, candidate *wire.Model, control policyAuditControl) (PolicyAuditReport, error) {
	var report PolicyAuditReport
	if control.source == nil {
		return report, fmt.Errorf("matched stages require a separately verified control run")
	}
	candidateLatest, candidateMix, sourceModels, err := stageTeacherPlans(source.Status.History[:o.Generation])
	if err != nil {
		return report, err
	}
	controlLatest, controlMix, otherModels, err := stageTeacherPlans(control.source.Status.History[:o.Control])
	if err != nil {
		return report, fmt.Errorf("control: %w", err)
	}
	sourceModels = append(sourceModels, candidate)
	objects, err := verifyBenchModels(ctx, source, sourceModels)
	if err != nil {
		return report, err
	}
	otherModels = append(otherModels, control.model)
	otherStore, err := verifyBenchModels(ctx, *control.source, otherModels)
	if err != nil {
		return report, fmt.Errorf("verify control stages: %w", err)
	}
	routes := make([]auditCheckpointSource, 0, len(otherModels))
	for _, model := range otherModels {
		routes = append(routes, auditCheckpointSource{model: model, objects: otherStore})
	}
	rivals, err := loadLearnedOpponents(ctx, source, o.OpponentManifests, *control.source)
	if err != nil {
		return report, err
	}
	hub := neural.NewHub()
	if err := setPolicyAuditSources(hub, objects, sourceModels, rivals, routes...); err != nil {
		return report, err
	}
	b := neural.NewBatcher(ctx, neural.Config{BatchSize: 2048, QueueSize: 2048, MaxWait: auditBatchWait, CacheBytes: 256 << 20}, hub.Infer)
	defer b.Close()
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, min(len(sourceModels)+len(otherModels)+len(rivals), 8))
	if err != nil {
		return report, err
	}
	defer stop()

	out := &MatchedStageAudit{ControlRun: control.source.Status.Run}
	for _, r := range rivals {
		out.Opponents = append(out.Opponents, r.LearnedOpponent)
	}
	report = PolicyAuditReport{Run: source.Status.Run, Device: device, Options: o, Control: control.model.Id, Student: candidate.Id,
		Stages: out}
	type seededLineup struct {
		cfr.Lineup
		seed uint64
	}
	var lineups []seededLineup
	for i, l := range cfr.Baselines() {
		lineups = append(lineups, seededLineup{l, poker.Seed(o.Seed, 760, uint64(i))})
	}
	if len(rivals) != 0 {
		for i, l := range learnedLineups(b, rivals) {
			lineups = append(lineups, seededLineup{l.Lineup, poker.Seed(o.Seed, 769, uint64(i))})
		}
	}
	pairs := []stagePair{
		{"policy", []teacherPlan{{model: candidate, weight: 1}}, []teacherPlan{{model: control.model, weight: 1}}},
		{"latest_advantage", candidateLatest, controlLatest},
		{"admitted_teacher_mixture", candidateMix, controlMix},
	}
	for _, pair := range pairs {
		arm := MatchedStageArm{Name: pair.name, Candidate: auditStageSnapshots(pair.candidate), Control: auditStageSnapshots(pair.control)}
		a, base := bindTeachers(b, pair.candidate), bindTeachers(b, pair.control)
		for _, l := range lineups {
			score, err := cfr.EvaluateMixturePair(ctx, source.Rules, l.seed, o.Seeds, o.Workers, &cfr.Counters{}, a, base, l.Lineup)
			if err != nil {
				return report, fmt.Errorf("matched %s / %s: %w", pair.name, l.Name, err)
			}
			arm.Results = append(arm.Results, score)
			log.Printf("matched %s / %s: %+.2f pp", pair.name, l.Name, score.DeltaPct)
		}
		out.Arms = append(out.Arms, arm)
	}
	return report, nil
}
