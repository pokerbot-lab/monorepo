package lab

import (
	"context"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"reflect"
	"strconv"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type FixedHoldoutOptions struct {
	Control, Candidate, RivalManifest, RivalSHA string
	Directory, Python, Device                   string
	Iteration, RivalIteration, Blocks, Workers  int
	ControlIteration                            int
	Seed                                        uint64
	TeacherControl                              bool
}

type FixedHoldoutReport struct {
	Protocol     string              `json:"protocol"`
	Options      FixedHoldoutOptions `json:"options"`
	Directory    string              `json:"artifact_directory"`
	Schemas      [2]string           `json:"control_candidate_schemas"`
	TrainingSeed [2]uint64           `json:"control_candidate_training_seeds"`
	Rival        LearnedOpponent     `json:"frozen_learned_rival"`
	Device       string              `json:"device,omitempty"`
	Lineups      []string            `json:"lineups"`
	Lines        []FixedHoldoutLine  `json:"lines"`
	ByMode       []cfr.Score         `json:"cohort_by_mode,omitempty"`
}

type FixedHoldoutLine struct {
	Lineage   string          `json:"lineage"`
	Control   string          `json:"control_policy_sha256,omitempty"`
	Candidate string          `json:"candidate_policy_sha256"`
	Teachers  []FrozenTeacher `json:"control_teacher_mixture,omitempty"`
	Scores    []cfr.Score     `json:"scores,omitempty"`
}

func sameArenaRules(a, b poker.Rules) bool {
	// The clock flag changes encoding, not dealing, time or blind rules.
	a.ExactBlindClock, b.ExactBlindClock = false, false
	return reflect.DeepEqual(a, b)
}

// AuditFixedHoldout compares every slot in two committed cohorts. The ledger
// reads are read-only, and neither training run needs to release ownership.
func AuditFixedHoldout(ctx context.Context, o FixedHoldoutOptions) (FixedHoldoutReport, error) {
	var out FixedHoldoutReport
	if o.Control == o.Candidate || (o.Control == "") != o.TeacherControl || o.ControlIteration < 0 ||
		o.TeacherControl && o.ControlIteration != 0 ||
		o.Seed == 0 || o.Directory == "" || o.Python == "" ||
		o.Blocks < 2 || o.Blocks > 8192 || o.Workers < 1 || o.Workers > 512 ||
		o.Iteration < 1 || o.RivalIteration < 1 || !curveDigest(o.RivalSHA) {
		return out, fmt.Errorf("invalid fixed-cohort holdout plan")
	}
	candidate, err := loadFixedPrefix(ctx, o.Candidate, o.Iteration)
	if err != nil {
		return out, err
	}
	if o.TeacherControl && candidate.options.DirectAdvantage {
		return out, fmt.Errorf("direct Advantage has no distinct Policy or distillation teacher to compare")
	}
	control := candidate
	if !o.TeacherControl {
		if o.ControlIteration == 0 {
			o.ControlIteration = o.Iteration
		}
		control, err = loadFixedPrefix(ctx, o.Control, o.ControlIteration)
		if err != nil {
			return out, err
		}
	}
	if !sameArenaRules(control.rules, candidate.rules) || control.options.PopulationSize != candidate.options.PopulationSize ||
		o.Seed == control.options.Seed || o.Seed == candidate.options.Seed {
		return out, fmt.Errorf("holdout requires matching tournament rules, slot counts and a fresh seed")
	}
	ref, err := readPolicyAuditManifest(o.RivalManifest)
	if err != nil {
		return out, err
	}
	if !sameArenaRules(control.rules, ref.Rules) || ref.Options.ArtifactBucket == "" ||
		ref.Status.Run == o.Control || ref.Status.Run == o.Candidate ||
		ref.Options.Seed == control.options.Seed || ref.Options.Seed == candidate.options.Seed || ref.Options.Seed == o.Seed ||
		o.RivalIteration > len(ref.Status.History) {
		return out, fmt.Errorf("learned rival must be independently trained under matching rules")
	}
	g := ref.Status.History[o.RivalIteration-1]
	rival := g.Policy.GetModel()
	if g.Iteration != o.RivalIteration || rival.GetHead() != "policy" || rival.GetId() != o.RivalSHA {
		return out, fmt.Errorf("published rival does not match the pinned Policy SHA-256")
	}
	rivalObjects, err := verifyBenchModels(ctx, ref, []*wire.Model{rival})
	if err != nil {
		return out, err
	}
	out = FixedHoldoutReport{Protocol: "fixed-cohort-paired-holdout-v1", Options: o,
		Schemas:      [2]string{control.rules.ObservationSchema(), candidate.rules.ObservationSchema()},
		TrainingSeed: [2]uint64{control.options.Seed, candidate.options.Seed},
		Rival: LearnedOpponent{Manifest: o.RivalManifest, Run: ref.Status.Run, TrainingSeed: ref.Options.Seed,
			Generation: o.RivalIteration, Checkpoint: rival.Id},
	}
	left := control.history[len(control.history)-1].Population.Candidates
	right := candidate.history[len(candidate.history)-1].Population.Candidates
	approved := []auditCheckpointSource{{model: rival, objects: rivalObjects}}
	mixes := make([][]teacherPlan, len(right))
	if o.TeacherControl {
		out.Protocol = "fixed-cohort-policy-vs-own-teachers-v1"
	}
	for i, a := range left {
		b := right[i]
		if a.Member.Lineage != b.Member.Lineage {
			return out, fmt.Errorf("lineage mismatch in slot %d", i)
		}
		x, y := a.Member.playModel(), b.Member.playModel()
		if x.Id == rival.Id || y.Id == rival.Id {
			return out, fmt.Errorf("rival belongs to an evaluated slot")
		}
		approved = append(approved, auditCheckpointSource{y, candidate.objects})
		line := FixedHoldoutLine{Lineage: a.Member.Lineage, Candidate: y.Id}
		if o.TeacherControl {
			mixes[i] = candidate.options.cohortTeachers(candidate.history[:len(candidate.history)-1], i, b.Member.Advantage.Model)
			for _, teacher := range mixes[i] {
				approved = append(approved, auditCheckpointSource{teacher.model, candidate.objects})
			}
			line.Teachers = describePopulationTeachers(mixes[i])
		} else {
			approved = append(approved, auditCheckpointSource{x, control.objects})
			line.Control = x.Id
		}
		out.Lines = append(out.Lines, line)
	}
	if err := cfr.Parallel(ctx, len(approved)-1, min(4, o.Workers), func(ctx context.Context, i int) error {
		m := approved[i+1]
		return m.objects.RegisterCheckpoint(ctx, m.model.Path, m.model.Id)
	}); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	if err := setPolicyAuditSources(hub, control.objects, nil, nil, approved...); err != nil {
		return out, err
	}
	base, err := filepath.Abs(o.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	prefix := "cohort-holdout-g"
	if o.TeacherControl {
		prefix = "cohort-distillation-g"
	}
	out.Directory, err = os.MkdirTemp(base, prefix+strconv.Itoa(o.Iteration)+"-")
	if err != nil {
		return out, err
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer b.Close()
	external := cfr.Network(b, rival)
	lineups := []cfr.Lineup{
		{Name: "frozen Policy + pressure 3-max", Opponent: [2]cfr.Agent{external, cfr.Heuristic("pressure")}},
		{Name: "push/fold + pressure 3-max", Opponent: [2]cfr.Agent{cfr.Heuristic("pushfold"), cfr.Heuristic("pressure")}},
		{Name: "frozen Policy HU", Opponent: [2]cfr.Agent{external}, HeadsUp: true},
		{Name: "tight HU", Opponent: [2]cfr.Agent{cfr.Heuristic("tight")}, HeadsUp: true},
	}
	for _, lineup := range lineups {
		out.Lineups = append(out.Lineups, lineup.Name)
	}
	if err := writeJSON(filepath.Join(out.Directory, "plan.json"), out); err != nil {
		return out, err
	}
	log.Printf("fixed cohort holdout G%d: %s", o.Iteration, out.Directory)
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, min(9, len(approved)))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	var modes [2][]cfr.PairedArena
	arenaSeed := poker.Seed(o.Seed, 954) // Distinct from both training and fixed-cohort milestone arenas.
	if o.TeacherControl {
		arenaSeed = poker.Seed(o.Seed, 955)
	}
	for i := range out.Lines {
		challenger := cfr.Network(b, right[i].Member.playModel())
		incumbent := cfr.Network(b, left[i].Member.playModel())
		var teachers []cfr.Snapshot
		for _, teacher := range mixes[i] {
			teachers = append(teachers, cfr.Snapshot{Agent: cfr.Network(b, teacher.model), Weight: teacher.weight})
		}
		for _, lineup := range lineups {
			counts := &cfr.Counters{}
			var pair cfr.PairedArena
			var err error
			if o.TeacherControl {
				pair, err = cfr.EvaluatePolicyAgainstTeachers(ctx, candidate.rules, arenaSeed, o.Blocks, o.Workers,
					counts, challenger, teachers, lineup)
			} else {
				pair, err = cfr.EvaluatePairedArena(ctx, candidate.rules, arenaSeed, o.Blocks, o.Workers,
					counts, challenger, incumbent, lineup)
			}
			if err != nil {
				return out, err
			}
			mode := 0
			if lineup.HeadsUp {
				mode = 1
			}
			modes[mode] = append(modes[mode], pair)
			s := pair.Score()
			out.Lines[i].Scores = append(out.Lines[i].Scores, s)
			log.Printf("G%d %s / %s: %+.2f pp", o.Iteration, out.Lines[i].Lineage, s.Lineup, s.DeltaPct)
		}
		if err := writeJSON(filepath.Join(out.Directory, out.Lines[i].Lineage+".json"), out.Lines[i]); err != nil {
			return out, err
		}
	}
	for i, mode := range []string{"whole cohort 3-max", "whole cohort HU"} {
		score, err := cfr.CombinedArenaScore(mode, modes[i])
		if err != nil {
			return out, err
		}
		out.ByMode = append(out.ByMode, score)
	}
	return out, writeJSON(filepath.Join(out.Directory, "report.json"), out)
}
