package lab

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"log"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/types/known/wrapperspb"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const teacherGateMethod = "proposed-mixture-vs-incumbent:v1"
const teacherGatePriorMethod = "proposed-mixture-vs-prior:-3pp:v1"

func (o Options) teacherGateReference(iteration int, incumbent string, prior []teacherPlan) (method, baseline string) {
	if o.TeacherGateSeeds == 0 {
		return "", ""
	}
	if o.TeacherGatePrior {
		if iteration < 2 {
			return "", ""
		}
		h := sha256.New()
		for _, t := range prior {
			fmt.Fprintf(h, "%s:%d\n", checkpointName(t.model), t.weight)
		}
		return teacherGatePriorMethod, fmt.Sprintf("mixture:%x", h.Sum(nil))
	}
	if incumbent == "" {
		return "", ""
	}
	return teacherGateMethod, incumbent
}

type TeacherGateReport struct {
	Method   string      `json:"method"`
	Proposed string      `json:"proposed_advantage_id"`
	Baseline string      `json:"baseline_policy_id"`
	Rejected bool        `json:"rejected"`
	Results  []cfr.Score `json:"results"`
}

func (g Generation) admitsTeacher() bool { return g.TeacherGate == nil || !g.TeacherGate.Rejected }

func lastAdmittedAdvantage(history []Generation) *wire.Trained {
	for i := len(history) - 1; i >= 0; i-- {
		if history[i].admitsTeacher() {
			return history[i].Advantage
		}
	}
	return nil
}

func rejectsTeacher(results []cfr.Score, method string) bool {
	floor := -5.0
	if method == teacherGatePriorMethod {
		floor = -3.0
	}
	for _, s := range results {
		if s.IntervalPct != nil && s.IntervalPct[1] < floor {
			return true
		}
	}
	return false
}

func (r *TeacherGateReport) valid(proposed, method, baseline string, seeds int) bool {
	lineups := cfr.Baselines()
	if r == nil || r.Method != method || r.Proposed != proposed || r.Baseline != baseline ||
		len(r.Results) != len(lineups) || r.Rejected != rejectsTeacher(r.Results, method) {
		return false
	}
	for i, s := range r.Results {
		if s.Lineup != lineups[i].Name || s.HeadsUp != lineups[i].HeadsUp || s.Seeds != seeds ||
			s.IntervalPct == nil || s.IntervalPct[0] > s.DeltaPct || s.IntervalPct[1] < s.DeltaPct {
			return false
		}
	}
	return true
}

func bindTeachers(p neural.Predictor, plan []teacherPlan) []cfr.Snapshot {
	out := make([]cfr.Snapshot, 0, len(plan))
	for _, t := range plan {
		agent := cfr.Agent(cfr.Random)
		if t.model != nil {
			agent = cfr.Network(p, t.model)
		}
		out = append(out, cfr.Snapshot{Agent: agent, Weight: t.weight})
	}
	return out
}

// The decision must commit before creating any dependent strategy shard.
// Retrying the arena after a restart could otherwise change an already
// leased strategy descriptor near the statistical threshold.
func (r *run) teacherGate(ctx context.Context, it int, plan []teacherPlan, method, baseline string,
	incumbent cfr.Agent,
) (*TeacherGateReport, error) {
	type teacher struct {
		ID     string `json:"id"`
		Weight int    `json:"weight"`
	}
	var models []teacher
	for _, t := range plan {
		models = append(models, teacher{checkpointName(t.model), t.weight})
	}
	proposed := plan[len(plan)-1].model.GetId()
	seeds := r.options.TeacherGateSeeds
	seed := poker.Seed(r.options.Seed, 761, uint64(it))
	if method == teacherGatePriorMethod {
		seed = poker.Seed(r.options.Seed, 845, uint64(it))
	}
	desc, err := json.Marshal(struct {
		Method   string
		Rules    poker.Rules
		Seed     uint64
		Seeds    int
		Baseline string
		Teachers []teacher
	}{method, r.rules, seed, seeds, baseline, models})
	if err != nil {
		return nil, err
	}
	_, saved, err := artifactTask(ctx, r, fmt.Sprintf("teacher-gate-%04d", it), "traverse", ".json", wrapperspb.Bytes(desc),
		func() *wrapperspb.BytesValue { return &wrapperspb.BytesValue{} },
		func(target taskTarget) (*wrapperspb.BytesValue, error) {
			x := TeacherGateReport{Method: method, Proposed: proposed, Baseline: baseline}
			mix := bindTeachers(r.batcher, plan)
			for i, lineup := range cfr.Baselines() {
				var counts cfr.Counters
				r.monitor.Stage(it, "teacher-gate", lineup.Name, "seed blocks", seeds, &counts)
				var s cfr.Score
				var err error
				key := poker.Seed(seed, uint64(i))
				if method == teacherGatePriorMethod {
					s, err = cfr.EvaluateMixturePair(ctx, r.rules, key, seeds, r.options.Workers, &counts, mix, mix[:len(mix)-1], lineup)
				} else {
					s, err = cfr.EvaluateMixture(ctx, r.rules, key, seeds, r.options.Workers, &counts, mix, incumbent, lineup)
				}
				if err != nil {
					return nil, err
				}
				x.Results = append(x.Results, s)
			}
			x.Rejected = rejectsTeacher(x.Results, method)
			data, err := json.Marshal(x)
			if err != nil {
				return nil, err
			}
			if err := writeJSON(target.local, x); err != nil {
				return nil, err
			}
			return wrapperspb.Bytes(data), nil
		})
	if err != nil {
		return nil, err
	}
	var report TeacherGateReport
	if err := json.Unmarshal(saved.GetValue(), &report); err != nil || !report.valid(proposed, method, baseline, seeds) {
		return nil, fmt.Errorf("invalid teacher gate result for generation %d", it)
	}
	log.Printf("teacher gate %d: checkpoint %.12s rejected=%t", it, proposed, report.Rejected)
	return &report, nil
}
