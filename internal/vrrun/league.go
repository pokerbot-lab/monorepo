package vrrun

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"reflect"
	"slices"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const (
	leagueVersion          = 15
	leagueRebaseVersion    = 16
	leagueClippedVersion   = 17
	leagueInstantVersion   = 18
	leagueCriticParameters = 729857
	leagueImportanceCap    = 5.0
	leagueRTargetCap       = 8.0
	leagueInstantDecay     = 1e-4
)

type leagueOpponent struct {
	Iteration int
	Weights   [2]ledger.Artifact
}

// Source digests are part of the frozen run descriptor. Imported objects
// have reserved names and are never touched by retention of live fits.
type LeaguePlan struct {
	OriginRun   string
	Offset      int
	Parent      [3]ledger.Artifact
	Opponents   [2]leagueOpponent
	Exploration [3]float64
	// Omit this field for shared-budget plans so historical hashes stay valid.
	AttemptsPerLearner int `json:",omitempty"`
	// Omit disabled caps so v14–v16 descriptors hash exactly as before.
	AdvantageISCap float64 `json:",omitempty"`
	RTargetCap     float64 `json:",omitempty"`
}

var leagueBaseRoles = [...]string{"R", "r", "Q"}

func leagueProfile(version int) bool {
	return version == leagueVersion || version == leagueRebaseVersion || clippedLeagueProfile(version)
}

func clippedLeagueProfile(version int) bool {
	return version == leagueClippedVersion || version == leagueInstantVersion
}

func rebaseEpochs() AdvantageEpochs { return AdvantageEpochs{R: 6, Instant: 2, TailFifths: 2} }

func rebaseExploration() [3]float64 { return [3]float64{.4, .4, .4} }

func (p Plan) rebaseLeague() Plan {
	p.Version, p.AdvantageEpochs, p.League.Exploration = leagueRebaseVersion, rebaseEpochs(), rebaseExploration()
	return p.withPerLearnerBudget()
}

func clippedEpochs() AdvantageEpochs { return AdvantageEpochs{R: 8, Instant: 4} }

func clippedExploration() [3]float64 { return [3]float64{.1, .1, .1} }

func (p Plan) clippedLeague() Plan {
	p.Version, p.AdvantageEpochs, p.League.Exploration = leagueClippedVersion, clippedEpochs(), clippedExploration()
	p.League.AdvantageISCap, p.League.RTargetCap = leagueImportanceCap, leagueRTargetCap
	return p.withPerLearnerBudget()
}

func (p Plan) withRetunedInstant() Plan {
	p.Version, p.AdvantageEpochs.Instant = leagueInstantVersion, 8
	p.Optimizer.InstantDecay = leagueInstantDecay
	return p
}

// Promote the original shared natural and protected quotas to per-learner
// quotas. Once promoted, the frozen plan carries the new budget on its own.
func (p Plan) withPerLearnerBudget() Plan {
	if p.League.AttemptsPerLearner == 0 {
		p.League.AttemptsPerLearner = p.Recipe.Episodes
		p.Recipe.Episodes *= poker.Seats
		p.Recipe.ProtectedStarts *= poker.Seats
	}
	return p
}

func proposedIterationPlan(rt Runtime, previous Plan, iteration int) ([]byte, error) {
	if rt.LeagueInstantFrom > 0 && iteration >= rt.LeagueInstantFrom && previous.Version != leagueInstantVersion {
		if previous.Version != leagueClippedVersion || iteration != rt.LeagueInstantFrom {
			return nil, fmt.Errorf("r-fit revision requires an unfrozen v17 league boundary at I%d", rt.LeagueInstantFrom)
		}
		next := previous.withRetunedInstant()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	if rt.LeagueAttempts == 0 {
		return proposedPlan(rt.Config, previous)
	}
	next := previous.withPerLearnerBudget()
	if rt.Config != "" || previous.League.Offset < 1 || rt.LeagueAttempts != next.League.AttemptsPerLearner {
		return nil, fmt.Errorf("league attempt upgrade must use the original shared budget per learner")
	}
	if err := next.validate(previous); err != nil {
		return nil, err
	}
	return json.Marshal(next)
}

func leagueShape(b vr.HeadBudget, lineup bool) *vrwire.Head {
	m := head(b)
	m.Lineup = lineup
	return m
}

func learnerHead(agent int, role string) string {
	if !isLearner(agent) {
		return role
	}
	return fmt.Sprintf("A%d-%s", agent, role)
}

func isLearner(agent int) bool { return agent >= 1 && agent <= 3 }

func fittedRoles(p Plan) []string {
	if p.League.Offset != 0 {
		return []string{"A1-R", "A1-r", "A2-R", "A2-r", "A3-R", "A3-r", "Q"}
	}
	if p.ManualPi {
		return roles[:3]
	}
	return roles[:]
}

func resolveLeague(ctx context.Context, dsn, id string, resume bool, rules poker.Rules, seed uint64, rt Runtime) (Plan, error) {
	p := FreshEpochProduction(seed)
	if resume {
		row, err := ledger.ReadRunDescriptor(ctx, dsn, id, vr.Protocol)
		if err != nil {
			return p, err
		}
		if err := json.Unmarshal(row.Options, &p); err != nil {
			return p, err
		}
		if !leagueProfile(p.Version) || p.League.Offset < 1 || seed != p.Seed || rt.Config != "" {
			return p, fmt.Errorf("league resume requires its frozen run and original seed")
		}
		if rt.LeagueInstantFrom != 0 && p.Version != leagueClippedVersion {
			return p, fmt.Errorf("r-fit revision is only supported for a run created with --league-clipped")
		}
		if quota := p.withPerLearnerBudget().League.AttemptsPerLearner; rt.LeagueAttempts != 0 && rt.LeagueAttempts != quota {
			return p, fmt.Errorf("league attempt upgrade must use %d attempts per learner", quota)
		}
		return p, nil
	}
	if !runIDPattern.MatchString(rt.Parent) || id == rt.Parent || rt.ParentIteration < 1 || rt.Config != "" {
		return p, fmt.Errorf("a new league requires a separate --run and an explicit --league-parent / --league-iteration")
	}
	read := func(t int) (Generation, error) {
		var g Generation
		row, data, err := ledger.ReadGeneration(ctx, dsn, rt.Parent, vr.Protocol, t)
		if err != nil {
			return g, err
		}
		var sourceRules poker.Rules
		if err := json.Unmarshal(row.Rules, &sourceRules); err != nil {
			return g, err
		}
		if err := json.Unmarshal(data, &g); err != nil {
			return g, err
		}
		hash, err := descriptor(sourceRules, g.Config)
		if err != nil || hash != g.PlanSHA || g.Iteration != t || g.Config.Version != freshEpochVersion ||
			!reflect.DeepEqual(rules, sourceRules) {
			return g, fmt.Errorf("league warm start requires a compatible, committed v14 snapshot")
		}
		for _, role := range leagueBaseRoles[:2] {
			if err := validateHeadAuditFit(&g, role); err != nil {
				return g, err
			}
		}
		return g, checkSharedAdvantageEpochs(&g)
	}
	g, err := read(rt.ParentIteration)
	if err != nil {
		return p, err
	}
	p.Version, p.League.OriginRun, p.League.Offset = leagueVersion, rt.Parent, g.Iteration
	p.League.Exploration = [3]float64{.1, .3, .5}
	for i, role := range leagueBaseRoles {
		a, b, fit := g.Weights[role], budget(g.Config.Recipe, role), g.Fits[role]
		if a.Bytes <= 0 || !shaRE.MatchString(a.Digest) || fit.GetSha256() != a.Digest || b != budget(p.Recipe, role) ||
			fit.GetParameters() != int64(b.MinParameters) {
			return p, fmt.Errorf("incompatible warm-start %s receipt", role)
		}
		p.League.Parent[i] = a
	}
	for i, t := range [...]int{50, 100} {
		g, err := read(t)
		if err != nil {
			return p, err
		}
		for _, role := range leagueBaseRoles[:2] {
			if budget(g.Config.Recipe, role) != budget(p.Recipe, role) {
				return p, fmt.Errorf("incompatible league opponent")
			}
		}
		p.League.Opponents[i] = leagueOpponent{t, [2]ledger.Artifact{g.Weights["R"], g.Weights["r"]}}
	}
	p.Recipe.Q.MinParameters, p.Recipe.Q.MaxParameters = leagueCriticParameters, leagueCriticParameters
	if rt.LeagueClipped {
		p = p.clippedLeague()
	} else if rt.LeagueRebase {
		p = p.rebaseLeague()
	}
	return p, nil
}

func (l LeaguePlan) importWeights(ctx context.Context, dest *objectstore.Store, bucket string) error {
	src, err := objectstore.Open(ctx, l.OriginRun, bucket, false)
	if err != nil {
		return err
	}
	copy := func(a ledger.Artifact, name string) error {
		return dest.CopyVerifiedAs(ctx, src, a, name)
	}
	for i, role := range leagueBaseRoles {
		if err := copy(l.Parent[i], parentName(role)); err != nil {
			return err
		}
	}
	for j, ref := range l.Opponents {
		for i, role := range leagueBaseRoles[:2] {
			if err := copy(ref.Weights[i], opponentName(j+4, role)); err != nil {
				return err
			}
		}
	}
	log.Printf("vr league sealed warm start %s/I%d; immutable reference lineups I50, I100", l.OriginRun, l.Offset)
	return nil
}

func parentName(role string) string { return "league-parent-" + role + ".pt" }
func opponentName(agent int, role string) string {
	return fmt.Sprintf("league-archive-%d-%s.pt", agent, role)
}

type leagueModelRef struct {
	a                ledger.Artifact
	role             string
	agent, iteration int
	shape            *vrwire.Head
}

func (l LeaguePlan) predecessor(p Plan, prev Generation, t, agent int, role string) leagueModelRef {
	ref := leagueModelRef{prev.Weights[learnerHead(agent, role)], role, agent, t - 1, leagueShape(budget(p.Recipe, role), role == "Q")}
	if t == 1 {
		ref.iteration = l.Offset
		ref.a = l.Parent[slices.Index(leagueBaseRoles[:], role)]
		ref.a.Name = parentName(role)
		if role == "Q" {
			ref.shape.Lineup = false
			w := ref.shape.Width
			extra := 3*w*w + 7*w // Ordered projection, its bias and six ID embeddings.
			ref.shape.MinParameters -= extra
			ref.shape.MaxParameters -= extra
		}
	}
	return ref
}

func (l LeaguePlan) archiveRefs(p Plan) (refs []leagueModelRef) {
	for j, ref := range l.Opponents {
		for i, role := range leagueBaseRoles[:2] {
			a := ref.Weights[i]
			a.Name = opponentName(j+4, role)
			refs = append(refs, leagueModelRef{a, role, j + 4, ref.Iteration, leagueShape(budget(p.Recipe, role), false)})
		}
	}
	return refs
}

func (l LeaguePlan) collectionRefs(p Plan, prev Generation, t int) (refs []leagueModelRef) {
	for agent := 1; agent <= 3; agent++ {
		for _, role := range leagueBaseRoles[:2] {
			refs = append(refs, l.predecessor(p, prev, t, agent, role))
		}
	}
	refs = append(refs, l.predecessor(p, prev, t, 0, "Q"))
	return append(refs, l.archiveRefs(p)...)
}

func (s store) openLeagueRefs(ctx context.Context, refs []leagueModelRef) ([]*vrwire.Weights, []ledger.Artifact, error) {
	var models []*vrwire.Weights
	var deps []ledger.Artifact
	for _, ref := range refs {
		link, err := s.download(ctx, ref.a)
		if err != nil {
			return nil, nil, err
		}
		models = append(models, &vrwire.Weights{Role: ref.role, Agent: int32(ref.agent), Iteration: int32(ref.iteration), Shape: ref.shape, File: link})
		deps = append(deps, ref.a)
	}
	return models, deps, nil
}

func (s store) fitLeague(ctx context.Context, w *Worker, rt Runtime, g, prev *Generation, prefix string,
	raw []ledger.Artifact, fresh [3]int64,
) error {
	p, t := g.Config, g.Iteration
	for agent := 1; agent <= 4; agent++ {
		trains := leagueBaseRoles[:2]
		owner := agent
		if agent == 4 {
			trains, owner = leagueBaseRoles[2:], 0
		}
		for _, role := range trains {
			name := learnerHead(owner, role)
			b, epochs, batch := budget(p.Recipe, role), p.AdvantageEpochs.forRole(role), p.AdvBatch
			tailFifths := 0
			if epochs != 0 {
				tailFifths = p.AdvantageEpochs.TailFifths
			}
			var stored, seen int64
			var deps []ledger.Artifact
			refs := []leagueModelRef{p.League.predecessor(p, *prev, t, owner, role)}
			if role != "Q" {
				stored = fresh[owner-1]
				seen = stored
				deps = append(deps, raw...)
			} else {
				batch, seen = p.QBatch, g.QSeen
				stored = min(seen, int64(p.Recipe.QCapacity))
				deps = append(deps, g.Buffers)
				for a := 1; a <= 3; a++ {
					for _, mode := range leagueBaseRoles[:2] {
						refs = append(refs, leagueModelRef{g.Weights[learnerHead(a, mode)], mode, a, t, leagueShape(budget(p.Recipe, mode), false)})
					}
				}
				refs = append(refs, p.League.archiveRefs(p)...)
			}
			models, refsDeps, err := s.openLeagueRefs(ctx, refs)
			if err != nil {
				return err
			}
			deps = append(deps, refsDeps...)
			var carried int64
			if t > 1 {
				prior := prev.Fits[name]
				if prior == nil || prior.GetAdamSteps() <= 0 {
					return fmt.Errorf("missing previous league fit %s", name)
				}
				carried = int64(prior.AdamSteps)
			}
			steps, sampled, err := adaptiveEpochFitSize(stored, batch, b.Steps, epochs, tailFifths)
			if err != nil || steps == 0 {
				return fmt.Errorf("invalid league fit size for %s: %d rows: %v", name, stored, err)
			}
			tail := epochTailRows(stored, tailFifths)
			passes := epochs
			displayTail := 0
			if tail > 0 {
				passes++
				displayTail = tailFifths
				log.Printf("vr iteration=%d head=%s full_epochs=%d partial_rows=%d eligible=%d sampled=%d steps=%d",
					t, name, epochs, tail, stored, sampled, steps)
			}
			progress := func(u *vrwire.Progress) {
				rt.Monitor.progressAdvantage(name, u, int32(passes), int32(epochBatches(stored, batch)), int32(displayTail))
			}
			rt.Monitor.phase("fit " + name)
			check := func(res *vrwire.Result) error {
				return checkEpochFit(res, b, batch, stored, stored, seen, carried, epochs, tailFifths, role == "Q")
			}
			task, err := s.workerTask(ctx, w, prefix+"-fit-"+name, "pt",
				inputPlan{g.PlanSHA, t, "league/" + name, deps, 0, steps}, steps, p.OptimizerCheckpointEvery,
				func(io stages) (*vrwire.Request, error) {
					req := &vrwire.Fit{Plan: io.plan, Output: &vrwire.Weights{Role: role, Agent: int32(owner), Iteration: int32(t),
						Shape: leagueShape(b, role == "Q")}, LeagueOffset: int32(p.League.Offset), OnePass: true, ReferenceFit: true,
						Seed: poker.Seed(p.Seed, 15101, uint64(owner)), Steps: int32(b.Steps), Batch: int32(batch), Microbatch: int32(p.MicroBatch),
						LearningRate: p.Optimizer.LearningRate, Adamw: p.Optimizer.forRole(role), CarryAdam: t > 1, CarriedSteps: carried,
						Alpha: p.Recipe.Alpha, Gamma: p.Recipe.Gamma, QCapacity: int32(p.Recipe.QCapacity), PiCapacity: int32(p.bufferPiCapacity()),
						Upload: io.output, CheckpointEvery: int32(p.OptimizerCheckpointEvery), CheckpointUpload: io.optimizer,
						ResumeStep: io.step, ResumeCheckpoint: io.resume, AdvantageEpochs: int32(epochs),
						AdvantageTailFifths: int32(tailFifths), Frozen: models}
					if role == "R" {
						req.RTargetCap = p.League.RTargetCap
					}
					if role == "r" && p.Version == leagueInstantVersion && prev.Config.Version == leagueClippedVersion {
						req.PriorAdamwDecay = prev.Config.Optimizer.forRole(role).Decay
					}
					var err error
					if role == "Q" {
						req.Buffers, err = s.download(ctx, g.Buffers)
					} else {
						req.Episodes = int32(p.Recipe.Episodes)
						req.Shards, err = s.signedShards(ctx, g.Shards)
					}
					return &vrwire.Request{Job: &vrwire.Request_Fit{Fit: req}}, err
				}, func(u *vrwire.Progress) {
					progress(u)
					if u.Step == 1 || u.Step == u.Steps || u.Step%25 == 0 {
						log.Printf("vr iteration=%d head=%s step=%d/%d loss=%.6g grad_norm=%.5g clipped=%d/%d", t, name, u.Step, u.Steps, u.Loss, u.GradNorm, u.Clipped, u.Step)
					}
				}, check)
			if err != nil {
				return fmt.Errorf("fit %s: %w", name, err)
			}
			result := new(vrwire.Result)
			if err := json.Unmarshal(task.Result, result); err != nil {
				return err
			}
			if err := check(result); err != nil {
				return err
			}
			g.Fits[name], g.Weights[name] = result, task.Artifact
			lastRows := stored
			if tail > 0 {
				lastRows = tail
			}
			last := int32((lastRows-1)%int64(batch) + 1)
			progress(&vrwire.Progress{Step: result.Steps, Steps: result.Steps, Loss: result.Loss,
				Batch: last, Microbatch: last, GradNorm: result.GradNorm, Clipped: result.Clipped})
			if role == "r" {
				if err := checkAuditEpochs(g, owner); err != nil {
					return err
				}
			}
		}
	}
	return nil
}
