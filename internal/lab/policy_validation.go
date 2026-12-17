package lab

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/bits"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const (
	strategyTrainDomain    = 110
	policyValidationDomain = 111 // Independent of strategy shards and the strength arena.
	policyValidationMethod = "held-out-frozen-teacher-trajectories:v1"
)

type PolicyQuality struct {
	Decisions      int         `json:"decisions"`
	Tournaments    int         `json:"tournaments_with_decisions"`
	TeacherEntropy float64     `json:"teacher_entropy"`
	PolicyCE       float64     `json:"policy_cross_entropy"`
	UniformCE      float64     `json:"uniform_legal_cross_entropy"`
	TeacherKL      float64     `json:"teacher_to_policy_kl"`
	TotalVariation float64     `json:"total_variation"`
	DeltaCI95      *[2]float64 `json:"policy_minus_uniform_ce_ci95,omitempty"`
}

type PolicyValidation struct {
	Method        string         `json:"method"`
	Tournaments   int            `json:"tournaments"`
	Teachers      int            `json:"teacher_snapshots"`
	Overall       PolicyQuality  `json:"overall"`
	HeadsUp       *PolicyQuality `json:"heads_up,omitempty"`
	ThreeMax      *PolicyQuality `json:"three_max,omitempty"`
	OpponentDraws []LeagueDraw   `json:"league_draws,omitempty"`
	Seconds       float64        `json:"seconds"`
	Inference     neural.Stats   `json:"inference"`
	BatchProfile  *BatchProfile  `json:"batch_profile,omitempty"`
}

func (r *run) strategyPlan(it int, domain uint64, current *wire.Model, snapshots []teacherPlan,
	roster leagueRoster, draws *leagueDraws,
) datasetPlan {
	return datasetPlan{teachers: snapshots, root: func(i int) rootPlan {
		key := poker.Seed(r.options.Seed, domain, uint64(it), uint64(i))
		if len(roster.members) > 0 {
			seat := i % poker.Seats
			return rootPlan{key, seat, roster.table(key, seat, current, draws)}
		}
		return rootPlan{seed: key, seat: -1}
	}}
}

type policyLoss struct {
	n                      int
	entropy, ce, uniformCE float64
	tv                     float64
}

type policyBlock [poker.Seats + 1]policyLoss

func (a *policyLoss) add(b policyLoss) {
	a.n += b.n
	a.entropy += b.entropy
	a.ce += b.ce
	a.uniformCE += b.uniformCE
	a.tv += b.tv
}

func policyDecisionLoss(p, q cfr.Distribution, legal uint16) policyLoss {
	out := policyLoss{n: 1, uniformCE: math.Log(float64(bits.OnesCount16(legal)))}
	for a, target := range p {
		if target > 0 {
			out.entropy -= target * math.Log(target)
			out.ce -= target * math.Log(math.Max(1e-12, q[a]))
		}
		out.tv += math.Abs(target-q[a]) / 2
	}
	return out
}

func summarizePolicy(blocks []policyBlock, group int) *PolicyQuality {
	var sum policyLoss
	var clusters int
	for _, block := range blocks {
		b := block[group]
		sum.add(b)
		if b.n > 0 {
			clusters++
		}
	}
	if sum.n == 0 {
		return nil
	}
	n := float64(sum.n)
	out := &PolicyQuality{Decisions: sum.n, Tournaments: clusters, TeacherEntropy: sum.entropy / n,
		PolicyCE: sum.ce / n, UniformCE: sum.uniformCE / n, TeacherKL: max(0, (sum.ce-sum.entropy)/n),
		TotalVariation: sum.tv / n}
	if clusters >= 2 {
		delta := out.PolicyCE - out.UniformCE
		var squares float64
		for _, block := range blocks {
			b := block[group]
			residual := b.ce - b.uniformCE - delta*float64(b.n)
			squares += residual * residual
		}
		// Decisions within one tournament are correlated. Use paired
		// tournament clusters for the decision-weighted difference.
		count := float64(len(blocks))
		half := 1.96 * math.Sqrt(squares*count/(count-1)) / n
		out.DeltaCI95 = &[2]float64{delta - half, delta + half}
	}
	return out
}

func (r *run) validatePolicy(ctx context.Context, it int, current *wire.Model, snapshots []teacherPlan,
	roster leagueRoster, student *wire.Model,
) (*PolicyValidation, error) {
	var counts cfr.Counters
	var draws leagueDraws
	plan := r.strategyPlan(it, policyValidationDomain, current, snapshots, roster, &draws)
	batcher := neural.NewBatcher(ctx, r.options.batcherConfig(), r.hub.Infer)
	defer batcher.Close()
	agent := func(p neural.Predictor, model *wire.Model) cfr.Agent {
		if model == nil {
			return cfr.Random
		}
		return cfr.Network(p, model)
	}
	teachersFor := func(p neural.Predictor) []cfr.Snapshot {
		teachers := make([]cfr.Snapshot, 0, len(plan.teachers))
		for _, t := range plan.teachers {
			teachers = append(teachers, cfr.Snapshot{Agent: agent(p, t.model), Weight: t.weight})
		}
		return teachers
	}
	teachers := teachersFor(batcher)
	var traces []inferenceTrace
	if it == r.options.Iterations && r.options.BatchProfileRoots > 0 {
		traces = make([]inferenceTrace, r.options.BatchProfileRoots)
	}
	blocks := make([]policyBlock, r.options.PolicyValidationRoots)
	r.monitor.Stage(it, "policy-validation", "Held-out teacher tournaments", "tournaments", len(blocks), &counts)
	start := time.Now()
	err := cfr.Parallel(ctx, len(blocks), r.options.Workers, func(ctx context.Context, i int) error {
		root := plan.root(i)
		var predictor neural.Predictor = batcher
		visiting := teachers
		if i < len(traces) {
			predictor = tracePredictor{source: batcher, trace: &traces[i]}
			visiting = teachersFor(predictor)
		}
		var table cfr.Table
		for seat, model := range root.table {
			table[seat] = agent(predictor, model)
		}
		err := cfr.VisitStrategyRoot(ctx, r.rules, root.seed, visiting, table, root.seat, &counts, func(d cfr.StrategyDecision) error {
			logits, err := predictor.Predict(ctx, student, d.Observation)
			if err != nil {
				return err
			}
			loss := policyDecisionLoss(d.Target, cfr.FromNetwork(logits, d.Legal, true), d.Legal)
			blocks[i][0].add(loss)
			blocks[i][d.Active].add(loss)
			return nil
		})
		counts.Roots.Add(1)
		return err
	})
	if err != nil {
		return nil, err
	}
	all := summarizePolicy(blocks, 0)
	if all == nil {
		return nil, fmt.Errorf("no eligible decisions in Policy holdout; increase --policy-validation-roots")
	}
	out := &PolicyValidation{Method: policyValidationMethod, Tournaments: len(blocks), Teachers: len(teachers), Overall: *all,
		HeadsUp: summarizePolicy(blocks, 2), ThreeMax: summarizePolicy(blocks, 3),
		Seconds: time.Since(start).Seconds(), Inference: batcher.Stats()}
	if len(roster.members) > 0 {
		out.OpponentDraws = roster.summarize(&draws)
	}
	log.Printf("Policy holdout %d: %d decisions; CE %.5f vs uniform %.5f; KL %.5f, TV %.5f; batch %.1f, queue p95 bucket %d ms",
		it, out.Overall.Decisions, out.Overall.PolicyCE, out.Overall.UniformCE, out.Overall.TeacherKL,
		out.Overall.TotalVariation, out.Inference.MeanBatchSize, out.Inference.QueueP95MS)
	if len(traces) > 0 {
		batcher.Close()
		out.BatchProfile, err = r.profileBatches(ctx, it, traces)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
