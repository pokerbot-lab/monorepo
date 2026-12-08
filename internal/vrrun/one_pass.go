package vrrun

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"slices"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const freshEpochVersion = 14

type AdvantageEpochs struct {
	R, Instant int
	TailFifths int `json:",omitempty"` // Reserved; must be zero in supported descriptors.
}

func (p AdvantageEpochs) forRole(role string) int {
	switch role {
	case "R":
		return p.R
	case "r":
		return p.Instant
	default:
		return 0
	}
}

type AdamWPlan struct {
	LearningRate, Beta1, Beta2, InstantBeta2 float64
	Epsilon, AdvantageDecay, QDecay, MaxNorm float64
	InstantDecay                             float64 `json:",omitempty"` // Zero shares the cumulative head's decay, as in old plans.
	CumulativeLR                             float64 `json:",omitempty"`
}

func (p AdamWPlan) rate(role string) float64 {
	if role == "R" && p.CumulativeLR != 0 {
		return p.CumulativeLR
	}
	return p.LearningRate
}

func (p AdamWPlan) forRole(role string) *vrwire.AdamW {
	beta2, decay := p.Beta2, p.AdvantageDecay
	if role == "r" {
		beta2 = p.InstantBeta2
		if p.InstantDecay != 0 {
			decay = p.InstantDecay
		}
	} else if role == "Q" {
		decay = p.QDecay
	}
	return &vrwire.AdamW{Beta1: p.Beta1, Beta2: beta2, Epsilon: p.Epsilon, Decay: decay, MaxNorm: p.MaxNorm}
}

// freshEpochParent describes the immutable v14 warm-start source. Keep its
// serialized form stable: parent and archive generation hashes depend on it.
func freshEpochParent(seed uint64) Plan {
	return Plan{
		Version: freshEpochVersion, Seed: seed, Tournaments: 512, ShardSize: 500, NaturalPool: 20_000, ProtectedPool: 2_000,
		MaxHands: 8192, MaxSourceActions: 65536, MaxHandDecisions: 128,
		AdvBatch: paperBatchSize, QBatch: paperBatchSize, PiBatch: paperBatchSize, MicroBatch: paperBatchSize,
		LearningRate: 1e-3, ManualPi: true, ReferenceFit: true, PartitionedPi: true, OnePass: true,
		OptimizerCheckpointEvery: 16,
		Optimizer: AdamWPlan{LearningRate: 3e-4, Beta1: .9, Beta2: .999, InstantBeta2: .99, Epsilon: 1e-8,
			AdvantageDecay: 1e-5, QDecay: 1e-4, MaxNorm: 1},
		AdvantageEpochs: AdvantageEpochs{R: 8, Instant: 3},
		Recipe: vr.Recipe{
			Iterations: 10_000, Episodes: 80_000, ProtectedStarts: 4_000,
			Epsilon: .2, Alpha: 2.3, Gamma: 2, PayoutBuyIns: [3]int{4, 0, 0},
			R:         vr.HeadBudget{Steps: 1268, Width: 128, Blocks: 3, FFN: 512, MinParameters: 679809, MaxParameters: 679809},
			Instant:   vr.HeadBudget{Steps: 1000, Width: 96, Blocks: 2, FFN: 384, MinParameters: 275137, MaxParameters: 275137},
			Q:         vr.HeadBudget{Steps: 1560, Width: 128, Blocks: 3, FFN: 512, MinParameters: 679809, MaxParameters: 679809},
			Pi:        vr.HeadBudget{Steps: 5000, Width: 192, Blocks: 4, FFN: 768, MinParameters: 1000000, MaxParameters: 3000000},
			QCapacity: 3_000_000, PiCapacity: 10_000_000,
		},
	}
}

func (p Plan) validateAdvantageEpochs() error {
	e := p.AdvantageEpochs
	if !p.OnePass || !p.ReferenceFit || !p.ManualPi || !p.PartitionedPi || p.AdvantageCapacity != 0 ||
		p.AdvBatch < 1 || p.MicroBatch != p.AdvBatch || p.QBatch != p.MicroBatch || p.PiBatch != p.MicroBatch || e.TailFifths != 0 {
		return fmt.Errorf("invalid fresh Advantage epoch profile")
	}
	if p.Version == freshEpochVersion {
		if p.League != (LeaguePlan{}) || e != (AdvantageEpochs{R: 8, Instant: 3}) || p.Optimizer.InstantDecay != 0 || p.Optimizer.CumulativeLR != 0 {
			return fmt.Errorf("invalid v14 parent profile")
		}
		return nil
	}
	if !leagueProfile(p.Version) {
		return fmt.Errorf("unsupported VR plan version %d", p.Version)
	}
	n := p.League.AttemptsPerLearner
	if p.League.Offset < 1 || n < 1 || n > (1<<20)/3 || p.Recipe.Episodes != 3*n ||
		p.Recipe.ProtectedStarts < 0 || p.Recipe.ProtectedStarts > p.Recipe.Episodes || p.Recipe.ProtectedStarts%3 != 0 {
		return fmt.Errorf("invalid v%d per-learner league budget", p.Version)
	}
	want, decay := clippedEpochs(), 0.0
	if p.Version >= leagueInstantVersion {
		want.Instant, decay = 8, leagueInstantDecay
	}
	lr := 0.
	if p.Version >= leagueCumulativeVersion {
		want.R, lr = 6, leagueCumulativeLR
	}
	if p.Version >= leagueWidthVersion {
		want.R, want.Instant = 4, 5
	}
	if p.Version >= leagueRPassesVersion {
		want.R = 3
	}
	exploration := clippedExploration()
	if p.Version == leagueWidthVersion {
		exploration = [3]float64{.3, .3, .3}
	}
	if p.Version >= leagueExploreVersion {
		exploration = [3]float64{.2, .2, .2}
	}
	if p.Version == leagueWidthVersion && (p.League.Bots != 0 || p.League.BotPercent != 0 || p.League.ArchivePercent != 0) {
		return fmt.Errorf("revision 21 has no scripted population")
	}
	if p.Version == leagueExploreVersion && (p.League.Bots != 5 || p.League.BotPercent != 20 || p.League.ArchivePercent != 10 || p.League.Exploration != ([3]float64{.2, .2, .2})) {
		return fmt.Errorf("invalid scripted population profile")
	}
	if e != want || p.Optimizer.CumulativeLR != lr || p.Optimizer.InstantDecay != decay || p.League.Exploration != exploration ||
		p.League.AdvantageISCap != leagueImportanceCap || p.League.RTargetCap != leagueRTargetCap {
		return fmt.Errorf("invalid clipped league profile v%d", p.Version)
	}
	return nil
}

func onePassSize(eligible int64, batch, limit int) (steps int, sampled int64) {
	sampled = min(eligible, int64(batch)*int64(limit))
	return int((sampled + int64(batch) - 1) / int64(batch)), sampled
}

func epochBatches(rows int64, batch int) int {
	return int((rows + int64(batch) - 1) / int64(batch))
}

// Q uses one bounded pass. Each Advantage head must finish all full epochs.
func adaptiveFitSize(eligible int64, batch, limit, epochs int) (steps int, sampled int64, err error) {
	if eligible < 0 || batch < 1 || limit < 1 || epochs < 0 || epochs > 16 {
		return 0, 0, fmt.Errorf("invalid adaptive VR fit budget")
	}
	if epochs == 0 {
		steps, sampled = onePassSize(eligible, batch, limit)
		return steps, sampled, nil
	}
	steps = epochs * epochBatches(eligible, batch)
	if steps > limit {
		return 0, 0, fmt.Errorf("%d complete Advantage epochs need %d steps, above limit %d", epochs, steps, limit)
	}
	return steps, int64(epochs) * eligible, nil
}

func checkAdaptiveFit(res *vrwire.Result, b vr.HeadBudget, batch int, eligible, stored, seen, carried int64, epochs int, sync bool) error {
	steps, sampled, err := adaptiveFitSize(eligible, batch, b.Steps, epochs)
	if err != nil {
		return err
	}
	syncs := 0
	if sync {
		syncs = steps / qTargetPeriod
	}
	if res == nil || eligible > stored || res.Eligible != eligible || res.Examples != stored ||
		res.Seen != seen || res.Batch != int32(batch) || res.Microbatch != int32(batch) ||
		res.Steps != int32(steps) || res.Sampled != sampled ||
		res.AdamSteps < 0 || int64(res.AdamSteps) != carried+int64(steps) || res.TargetSyncs != int32(syncs) ||
		res.Parameters < int64(b.MinParameters) || res.Parameters > int64(b.MaxParameters) ||
		math.IsNaN(res.Loss) || math.IsInf(res.Loss, 0) || res.Loss < 0 ||
		math.IsNaN(res.GradNorm) || math.IsInf(res.GradNorm, 0) || res.GradNorm < 0 ||
		res.Clipped < 0 || res.Clipped > res.Steps ||
		!shaRE.MatchString(res.SelectionSha256) || res.AdvantagePrefixSha256 != "" ||
		len(res.AdvantageEpochSha256) != epochs || len(res.AdvantageEpochPrefixSha256) != 0 {
		return fmt.Errorf("invalid adaptive VR fit receipt")
	}
	for _, sha := range res.AdvantageEpochSha256 {
		if !shaRE.MatchString(sha) {
			return fmt.Errorf("invalid Advantage epoch order receipt")
		}
	}
	return nil
}

func checkSharedAdvantageEpochs(g *Generation) error {
	e := g.Config.AdvantageEpochs
	a, b := g.Fits["R"].GetAdvantageEpochSha256(), g.Fits["r"].GetAdvantageEpochSha256()
	if len(a) != e.R || len(b) != e.Instant || len(a) < len(b) || !slices.Equal(a[:len(b)], b) {
		return fmt.Errorf("generation %d R/r fitted different shared Advantage epochs", g.Iteration)
	}
	return nil
}

func (s store) fitParentHeads(ctx context.Context, w *Worker, rt Runtime, g, prev *Generation,
	prefix string, raw []ledger.Artifact, fresh int64,
) error {
	p, t := g.Config, g.Iteration
	for _, role := range []string{"R", "r", "Q"} {
		b := budget(p.Recipe, role)
		epochs := p.AdvantageEpochs.forRole(role)
		freshInput := role != "Q"
		batch, stored, seen := p.AdvBatch, fresh, fresh
		deps := append([]ledger.Artifact(nil), raw...)
		var frozen []*Generation
		var frozenRoles []string
		var carried int64
		if role == "Q" {
			batch, seen = p.QBatch, g.QSeen
			stored = min(g.QSeen, int64(p.Recipe.QCapacity))
			frozen, frozenRoles = []*Generation{g, g}, []string{"R", "r"}
		}
		if !freshInput {
			deps = []ledger.Artifact{g.Buffers}
		}
		if t > 1 {
			prior := prev.Fits[role]
			if prior == nil || prior.AdamSteps < 0 || !shaRE.MatchString(prior.SelectionSha256) {
				return fmt.Errorf("%s is missing its previous one-pass receipt", role)
			}
			carried = int64(prior.AdamSteps)
			frozen = append(frozen, prev)
			frozenRoles = append(frozenRoles, role)
		}
		for i, dep := range frozenRoles {
			deps = append(deps, frozen[i].Weights[dep])
		}
		steps, _, err := adaptiveFitSize(stored, batch, b.Steps, epochs)
		if err != nil {
			return fmt.Errorf("fit %s: %w", role, err)
		}
		rt.Monitor.phase("fit " + role)
		check := func(res *vrwire.Result) error {
			return checkAdaptiveFit(res, b, batch, stored, stored, seen, carried, epochs, role == "Q")
		}
		task, err := s.workerTask(ctx, w, prefix+"-fit-"+role, "pt",
			inputPlan{g.PlanSHA, t, "one-pass/" + role, deps, 0, steps}, steps, p.OptimizerCheckpointEvery,
			func(io stages) (*vrwire.Request, error) {
				req := &vrwire.Fit{Plan: io.plan, Output: &vrwire.Weights{Role: role, Iteration: int32(t), Shape: head(b)},
					OnePass: true, ReferenceFit: true, Seed: p.Seed, Steps: int32(b.Steps), Batch: int32(batch),
					Microbatch: int32(p.MicroBatch), LearningRate: p.Optimizer.LearningRate, Adamw: p.Optimizer.forRole(role),
					CarryAdam: t > 1, CarriedSteps: carried, Alpha: p.Recipe.Alpha, Gamma: p.Recipe.Gamma,
					QCapacity: int32(p.Recipe.QCapacity), PiCapacity: noPiCapacity,
					Upload: io.output, CheckpointEvery: int32(p.OptimizerCheckpointEvery), CheckpointUpload: io.optimizer,
					ResumeStep: io.step, ResumeCheckpoint: io.resume, AdvantageEpochs: int32(epochs)}
				for i, dep := range frozenRoles {
					m, err := s.generationModel(ctx, frozen[i], dep)
					if err != nil {
						return nil, err
					}
					req.Frozen = append(req.Frozen, m)
				}
				var err error
				if freshInput {
					req.Episodes = int32(p.Recipe.Episodes)
					req.Shards, err = s.signedShards(ctx, g.Shards)
				} else {
					req.Buffers, err = s.download(ctx, g.Buffers)
				}
				return &vrwire.Request{Job: &vrwire.Request_Fit{Fit: req}}, err
			}, func(update *vrwire.Progress) {
				rt.Monitor.progressEpochs(role, update, int32(epochs))
				if update.Step == 1 || update.Step == update.Steps || update.Step%25 == 0 {
					log.Printf("vr iteration=%d head=%s step=%d/%d batch=%d microbatch=%d loss=%.6g grad_norm=%.5g clipped=%d/%d",
						t, role, update.Step, update.Steps, update.Batch, update.Microbatch, update.Loss,
						update.GradNorm, update.Clipped, update.Step)
				}
			}, check)
		if err != nil {
			return fmt.Errorf("fit %s: %w", role, err)
		}
		result := new(vrwire.Result)
		if err := json.Unmarshal(task.Result, result); err != nil {
			return err
		}
		if err := check(result); err != nil {
			return fmt.Errorf("fit %s: %w", role, err)
		}
		g.Fits[role], g.Weights[role] = result, task.Artifact
		if role == "r" {
			if err := checkSharedAdvantageEpochs(g); err != nil {
				return err
			}
		}
		lastBatch := int32(0)
		if result.Steps > 0 {
			lastBatch = int32((result.Sampled-1)%int64(batch) + 1)
			if epochs > 0 {
				lastBatch = int32((stored-1)%int64(batch) + 1)
			}
		}
		rt.Monitor.progressEpochs(role, &vrwire.Progress{Step: result.Steps, Steps: result.Steps, Loss: result.Loss,
			Batch: lastBatch, Microbatch: lastBatch, GradNorm: result.GradNorm, Clipped: result.Clipped}, int32(epochs))
	}
	return nil
}
