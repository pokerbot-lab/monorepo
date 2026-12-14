package vrrun

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"maps"
	"reflect"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const (
	leagueClippedVersion    = 17
	leagueInstantVersion    = 18
	leagueCumulativeVersion = 19
	leagueFeatureVersion    = 20
	leagueWidthVersion      = 21
	leagueExploreVersion    = 22
	leagueRPassesVersion    = 23
	leagueCumulativeLR      = 7.5e-5
	leagueCriticParameters  = 729857
	leagueImportanceCap     = 5.0
	leagueRTargetCap        = 8.0
	leagueInstantDecay      = 1e-4
)

type leagueOpponent struct {
	Iteration int
	Weights   [2]ledger.Artifact
}

// Source digests are part of the frozen run descriptor. Imported objects
// have reserved names and are never touched by retention of live fits.
type LeaguePlan struct {
	OriginRun          string
	Offset             int
	Parent             [3]ledger.Artifact
	Opponents          [2]leagueOpponent
	Exploration        [3]float64
	AttemptsPerLearner int     `json:",omitempty"`
	AdvantageISCap     float64 `json:",omitempty"`
	RTargetCap         float64 `json:",omitempty"`
	Bots               int     `json:",omitempty"`
	BotPercent         int     `json:",omitempty"`
	ArchivePercent     int     `json:",omitempty"`
}

var leagueBaseRoles = [...]string{"R", "r", "Q"}

func leagueProfile(version int) bool {
	return version >= leagueClippedVersion && version <= leagueRPassesVersion
}

func clippedEpochs() AdvantageEpochs { return AdvantageEpochs{R: 8, Instant: 4} }

func clippedExploration() [3]float64 { return [3]float64{.1, .1, .1} }

func (p Plan) clippedLeague() Plan {
	p.Version, p.AdvantageEpochs, p.League.Exploration = leagueClippedVersion, clippedEpochs(), clippedExploration()
	p.League.AdvantageISCap, p.League.RTargetCap = leagueImportanceCap, leagueRTargetCap
	p.League.AttemptsPerLearner = p.Recipe.Episodes
	p.Recipe.Episodes *= poker.Seats
	p.Recipe.ProtectedStarts *= poker.Seats
	return p
}

func (p Plan) withRetunedInstant() Plan {
	p.Version, p.AdvantageEpochs.Instant = leagueInstantVersion, 8
	p.Optimizer.InstantDecay = leagueInstantDecay
	return p
}

func (p Plan) withRetunedCumulative() Plan {
	p.Version, p.AdvantageEpochs.R, p.Optimizer.CumulativeLR = leagueCumulativeVersion, 6, leagueCumulativeLR
	return p
}

func proposedIterationPlan(rt Runtime, previous Plan, iteration int) ([]byte, error) {
	if rt.LeagueRPassesFrom > 0 && iteration >= rt.LeagueRPassesFrom && previous.Version < leagueRPassesVersion {
		if previous.Version != leagueExploreVersion || iteration != rt.LeagueRPassesFrom {
			return nil, fmt.Errorf("R-pass revision requires an unfrozen revision-22 boundary at I%d", rt.LeagueRPassesFrom)
		}
		next := previous.withFewerRPasses()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	if rt.LeagueExploreRestoreFrom > 0 && iteration >= rt.LeagueExploreRestoreFrom && previous.Version < leagueExploreVersion {
		if previous.Version != leagueWidthVersion || iteration != rt.LeagueExploreRestoreFrom {
			return nil, fmt.Errorf("population revision requires an unfrozen revision-21 boundary at I%d", rt.LeagueExploreRestoreFrom)
		}
		next := previous.withPopulation()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	if rt.LeagueResizeFrom > 0 && iteration >= rt.LeagueResizeFrom && previous.Version < leagueWidthVersion {
		if previous.Version != leagueFeatureVersion || iteration != rt.LeagueResizeFrom {
			return nil, fmt.Errorf("width expansion requires an unfrozen revision-20 boundary at I%d", rt.LeagueResizeFrom)
		}
		next := previous.withWidenedHeads()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	if rt.LeagueFeatureFrom > 0 && iteration >= rt.LeagueFeatureFrom && previous.Version < leagueFeatureVersion {
		if previous.Version != leagueCumulativeVersion || iteration != rt.LeagueFeatureFrom {
			return nil, fmt.Errorf("hand features require an unfrozen revision-19 boundary at I%d", rt.LeagueFeatureFrom)
		}
		return json.Marshal(previous.withHandFeatures())
	}
	if rt.LeagueCumulativeFrom > 0 && iteration >= rt.LeagueCumulativeFrom && previous.Version < leagueCumulativeVersion {
		if previous.Version != leagueInstantVersion || iteration != rt.LeagueCumulativeFrom {
			return nil, fmt.Errorf("cumulative revision requires an unfrozen revision-18 boundary at I%d", rt.LeagueCumulativeFrom)
		}
		next := previous.withRetunedCumulative()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	if rt.LeagueInstantFrom > 0 && iteration >= rt.LeagueInstantFrom && previous.Version < leagueInstantVersion {
		if previous.Version != leagueClippedVersion || iteration != rt.LeagueInstantFrom {
			return nil, fmt.Errorf("r-fit revision requires an unfrozen v17 league boundary at I%d", rt.LeagueInstantFrom)
		}
		next := previous.withRetunedInstant()
		if err := next.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(next)
	}
	return json.Marshal(previous)
}

func leagueShape(b vr.HeadBudget, lineup bool) *vrwire.Head {
	m := head(b)
	m.Lineup = lineup
	return m
}

const handFeatureCount = 34

func (p Plan) withWidenedHeads() Plan {
	p.Version = leagueWidthVersion
	p.AdvantageEpochs.R, p.AdvantageEpochs.Instant = 4, 5
	p.League.Exploration = [3]float64{.3, .3, .3}
	p.Recipe.R = vr.HeadBudget{Steps: p.Recipe.R.Steps, Width: 256, Blocks: 3, FFN: 512,
		MinParameters: 1891073, MaxParameters: 1891073}
	p.Recipe.Instant = vr.HeadBudget{Steps: p.Recipe.Instant.Steps, Width: 192, Blocks: 2, FFN: 384,
		MinParameters: 777217, MaxParameters: 777217}
	p.Recipe.Q = vr.HeadBudget{Steps: p.Recipe.Q.Steps, Width: 256, Blocks: 3, FFN: 512,
		MinParameters: 2080769, MaxParameters: 2080769}
	return p
}

func (p Plan) withFewerRPasses() Plan {
	p.Version = leagueRPassesVersion
	p.AdvantageEpochs.R = 3
	return p
}

func (p Plan) withPopulation() Plan {
	p.Version = leagueExploreVersion
	p.League.Exploration = [3]float64{.2, .2, .2}
	p.League.Bots, p.League.BotPercent, p.League.ArchivePercent = 5, 20, 10
	return p
}

func (p Plan) withHandFeatures() Plan {
	p.Version = leagueFeatureVersion
	for _, b := range []*vr.HeadBudget{&p.Recipe.R, &p.Recipe.Instant, &p.Recipe.Pi} {
		b.MinParameters += handFeatureCount * b.Width
		b.MaxParameters += handFeatureCount * b.Width
	}
	return p
}

func (p Plan) learnerShape(role string) *vrwire.Head {
	h := leagueShape(budget(p.Recipe, role), role == "Q")
	h.HandFeatures = p.Version >= leagueFeatureVersion && role != "Q"
	return h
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
	return leagueBaseRoles[:]
}

func resolveLeague(ctx context.Context, dsn, id string, resume bool, rules poker.Rules, seed uint64, rt Runtime) (Plan, error) {
	p := freshEpochParent(seed)
	if resume {
		row, err := ledger.ReadRunDescriptor(ctx, dsn, id, vr.Protocol)
		if err != nil {
			return p, err
		}
		if err := json.Unmarshal(row.Options, &p); err != nil {
			return p, err
		}
		if p.Version != leagueClippedVersion || p.League.Offset < 1 || seed != p.Seed {
			return p, fmt.Errorf("league resume requires its frozen run and original seed")
		}
		return p, nil
	}
	if !runIDPattern.MatchString(rt.Parent) || id == rt.Parent || rt.ParentIteration < 1 {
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
	p.League.OriginRun, p.League.Offset = rt.Parent, g.Iteration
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
	return p.leagueProduction(), nil
}

// LeagueProduction describes a new v17 run before binding the immutable source receipts.
func LeagueProduction(seed uint64) Plan { return freshEpochParent(seed).leagueProduction() }

func (p Plan) leagueProduction() Plan {
	p.Recipe.Q.MinParameters, p.Recipe.Q.MaxParameters = leagueCriticParameters, leagueCriticParameters
	return p.clippedLeague()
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
	ref := leagueModelRef{prev.Weights[learnerHead(agent, role)], role, agent, t - 1, p.learnerShape(role)}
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

func leagueArchiveShape(role string) *vrwire.Head {
	switch role {
	case "R":
		return &vrwire.Head{Width: 128, Blocks: 3, Ffn: 512, MinParameters: 679809, MaxParameters: 679809}
	case "r":
		return &vrwire.Head{Width: 96, Blocks: 2, Ffn: 384, MinParameters: 275137, MaxParameters: 275137}
	default:
		panic("unknown archive role")
	}
}

func (l LeaguePlan) archiveRefs(p Plan) (refs []leagueModelRef) {
	for j, ref := range l.Opponents {
		for i, role := range leagueBaseRoles[:2] {
			a := ref.Weights[i]
			a.Name = opponentName(j+4, role)
			refs = append(refs, leagueModelRef{a, role, j + 4, ref.Iteration, leagueArchiveShape(role)})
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

// Keep the original generation immutable. Only actor weight dependencies
// change; its replay counts, receipts and iteration clocks remain the parent's.
func (g Generation) migrationInputs(prev Generation) Generation {
	if len(g.Migrated) > 0 {
		prev.Weights = maps.Clone(prev.Weights)
		maps.Copy(prev.Weights, g.Migrated)
	}
	return prev
}

func (s store) migrateActors(ctx context.Context, w *Worker, p Plan, prev Generation, version, prefix string) (map[string]ledger.Artifact, error) {
	out := make(map[string]ledger.Artifact)
	for agent := 1; agent <= 3; agent++ {
		for _, role := range leagueBaseRoles[:2] {
			name := learnerHead(agent, role)
			parent := prev.Weights[name]
			prior := prev.Fits[name]
			steps := prior.GetAdamSteps()
			if steps < 1 || prior.GetSha256() != parent.Digest {
				return nil, fmt.Errorf("invalid migration parent %s", name)
			}
			dst := p.learnerShape(role)
			task, err := s.workerTask(ctx, w, prefix+"-migrate-"+name, "pt", inputPlan{version, prev.Iteration + 1, "feature-migration/" + name, []ledger.Artifact{parent}, 0, int(steps)}, 0, 0,
				func(io stages) (*vrwire.Request, error) {
					link, err := s.download(ctx, parent)
					if err != nil {
						return nil, err
					}
					job := &vrwire.MigrateHead{Source: &vrwire.Weights{Role: role, Agent: int32(agent), Iteration: int32(prev.Iteration), Shape: prev.Config.learnerShape(role), File: link},
						Destination: dst, Upload: io.output, AdamSteps: int64(steps), Adamw: p.Optimizer.forRole(role), LearningRate: p.Optimizer.rate(role)}
					return &vrwire.Request{Job: &vrwire.Request_MigrateHead{MigrateHead: job}}, nil
				}, nil, func(r *vrwire.Result) error {
					if r.AdamSteps != steps || r.Parameters != prior.Parameters+int64(handFeatureCount*dst.Width) {
						return fmt.Errorf("incorrect migration receipt for %s", name)
					}
					return nil
				})
			if err != nil {
				return nil, err
			}
			out[name] = task.Artifact
		}
	}
	return out, nil
}

func (s store) migrateWidths(ctx context.Context, w *Worker, p Plan, prev Generation, version, prefix string) (map[string]ledger.Artifact, error) {
	out := make(map[string]ledger.Artifact)
	type head struct {
		name  string
		role  string
		agent int
	}
	heads := []head{{"Q", "Q", 0}}
	for agent := 1; agent <= 3; agent++ {
		heads = append(heads, head{learnerHead(agent, "R"), "R", agent}, head{learnerHead(agent, "r"), "r", agent})
	}
	for _, h := range heads {
		parent := prev.Weights[h.name]
		prior := prev.Fits[h.name]
		steps := prior.GetAdamSteps()
		if steps < 1 || prior.GetSha256() != parent.Digest {
			return nil, fmt.Errorf("invalid width migration parent %s", h.name)
		}
		dst := p.learnerShape(h.role)
		task, err := s.workerTask(ctx, w, prefix+"-migrate-"+h.name, "pt",
			inputPlan{version, prev.Iteration + 1, "width-migration/" + h.name, []ledger.Artifact{parent}, 0, int(steps)}, 0, 0,
			func(io stages) (*vrwire.Request, error) {
				link, err := s.download(ctx, parent)
				if err != nil {
					return nil, err
				}
				job := &vrwire.MigrateHead{Source: &vrwire.Weights{Role: h.role, Agent: int32(h.agent), Iteration: int32(prev.Iteration), Shape: prev.Config.learnerShape(h.role), File: link},
					Destination: dst, Upload: io.output, AdamSteps: int64(steps), Adamw: p.Optimizer.forRole(h.role), LearningRate: p.Optimizer.rate(h.role)}
				return &vrwire.Request{Job: &vrwire.Request_MigrateHead{MigrateHead: job}}, nil
			}, nil, func(r *vrwire.Result) error {
				if r.AdamSteps != steps || r.Parameters != int64(dst.MinParameters) {
					return fmt.Errorf("incorrect width migration receipt for %s", h.name)
				}
				return nil
			})
		if err != nil {
			return nil, err
		}
		out[h.name] = task.Artifact
	}
	return out, nil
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
						refs = append(refs, leagueModelRef{g.Weights[learnerHead(a, mode)], mode, a, t, p.learnerShape(mode)})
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
			steps, _, err := adaptiveFitSize(stored, batch, b.Steps, epochs)
			if err != nil || steps == 0 {
				return fmt.Errorf("invalid league fit size for %s: %d rows: %v", name, stored, err)
			}
			progress := func(u *vrwire.Progress) {
				rt.Monitor.progressEpochs(name, u, int32(epochs))
			}
			rt.Monitor.phase("fit " + name)
			check := func(res *vrwire.Result) error {
				return checkAdaptiveFit(res, b, batch, stored, stored, seen, carried, epochs, role == "Q")
			}
			task, err := s.workerTask(ctx, w, prefix+"-fit-"+name, "pt",
				inputPlan{g.PlanSHA, t, "league/" + name, deps, 0, steps}, steps, p.OptimizerCheckpointEvery,
				func(io stages) (*vrwire.Request, error) {
					req := &vrwire.Fit{Plan: io.plan, Output: &vrwire.Weights{Role: role, Agent: int32(owner), Iteration: int32(t),
						Shape: p.learnerShape(role)}, LeagueOffset: int32(p.League.Offset), OnePass: true, ReferenceFit: true,
						Seed: poker.Seed(p.Seed, 15101, uint64(owner)), Steps: int32(b.Steps), Batch: int32(batch), Microbatch: int32(p.MicroBatch),
						LearningRate: p.Optimizer.rate(role), Adamw: p.Optimizer.forRole(role), CarryAdam: t > 1, CarriedSteps: carried,
						Alpha: p.Recipe.Alpha, Gamma: p.Recipe.Gamma, QCapacity: int32(p.Recipe.QCapacity), PiCapacity: noPiCapacity,
						Upload: io.output, CheckpointEvery: int32(p.OptimizerCheckpointEvery), CheckpointUpload: io.optimizer,
						ResumeStep: io.step, ResumeCheckpoint: io.resume, AdvantageEpochs: int32(epochs),
						Frozen: models}
					if role == "R" {
						req.RTargetCap = p.League.RTargetCap
					}
					if role == "r" && p.Version == leagueInstantVersion && prev.Config.Version == leagueClippedVersion {
						req.PriorAdamwDecay = prev.Config.Optimizer.forRole(role).Decay
					}
					if role == "R" && p.Version == leagueCumulativeVersion && prev.Config.Version == leagueInstantVersion {
						req.PriorLearningRate = prev.Config.Optimizer.rate(role)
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
			last := int32((stored-1)%int64(batch) + 1)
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
