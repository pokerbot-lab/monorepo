package vrrun

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"reflect"
	"regexp"
	"strings"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const (
	paperBatchSize = 2048
	qTargetPeriod  = 50
	noPiCapacity   = 1 // Keep the V1 Parquet metadata schema in Q-only snapshots.
)

type Plan struct {
	Version                    int
	Seed                       uint64
	Tournaments, ShardSize     int
	NaturalPool, ProtectedPool int
	MaxHands, MaxSourceActions int
	MaxHandDecisions           int
	AdvBatch, QBatch, PiBatch  int
	LearningRate               float64
	OptimizerCheckpointEvery   int
	Recipe                     vr.Recipe
	MicroBatch                 int             `json:",omitempty"` // Zero preserves v1 fit and descriptor bytes.
	ManualPi                   bool            `json:",omitempty"`
	ReferenceFit               bool            `json:",omitempty"`
	PartitionedPi              bool            `json:",omitempty"`
	AdvantageCapacity          int             `json:",omitempty"`
	OnePass                    bool            `json:",omitempty"`
	Optimizer                  AdamWPlan       `json:",omitzero"`
	AdvantageEpochs            AdvantageEpochs `json:",omitzero"`
	League                     LeaguePlan      `json:",omitzero"`
}

type Runtime struct {
	Workers, InferenceBatch  int
	Scratch                  string
	Monitor                  *Monitor
	LeagueInstantFrom        int
	LeagueCumulativeFrom     int
	LeagueFeatureFrom        int
	LeagueResizeFrom         int
	LeagueExploreRestoreFrom int
	LeagueRPassesFrom        int
	Parent                   string
	ParentIteration          int
}

type Generation struct {
	Iteration     int                        `json:"iteration"`
	PlanSHA       string                     `json:"plan_sha256"`
	Config        Plan                       `json:"config"`
	Schedule      ledger.Artifact            `json:"schedule"`
	Shards        []sealedShard              `json:"shards"`
	Buffers       ledger.Artifact            `json:"buffers"`
	QSeen         int64                      `json:"q_seen"`
	PiSeen        int64                      `json:"pi_seen"`
	AdvantageSeen int64                      `json:"advantage_seen,omitempty"`
	Weights       map[string]ledger.Artifact `json:"weights"`
	Fits          map[string]*vrwire.Result  `json:"fits"`
	Policy        *ledger.Artifact           `json:"policy,omitempty"`
	PiReplay      *piReplay                  `json:"pi_replay,omitempty"`
	Migrated      map[string]ledger.Artifact `json:"migrated,omitempty"`
}

var runIDPattern = regexp.MustCompile(`^vr-[a-zA-Z0-9][a-zA-Z0-9_.-]{0,87}$`)

func budget(r vr.Recipe, role string) vr.HeadBudget {
	switch role {
	case "R":
		return r.R
	case "r":
		return r.Instant
	case "Q":
		return r.Q
	case "Pi":
		return r.Pi
	default:
		panic("unknown VR role")
	}
}

func head(b vr.HeadBudget) *vrwire.Head {
	return &vrwire.Head{Width: int32(b.Width), Blocks: int32(b.Blocks), Ffn: int32(b.FFN),
		MinParameters: int32(b.MinParameters), MaxParameters: int32(b.MaxParameters)}
}

// Only an exact, sequential league revision can cross a frozen boundary.
func (p Plan) validate(previous Plan) error {
	if p == previous {
		return nil
	}
	if previous.Version == leagueClippedVersion && p == previous.withRetunedInstant() ||
		previous.Version == leagueInstantVersion && p == previous.withRetunedCumulative() ||
		previous.Version == leagueCumulativeVersion && p == previous.withHandFeatures() ||
		previous.Version == leagueFeatureVersion && p == previous.withWidenedHeads() ||
		previous.Version == leagueWidthVersion && p == previous.withPopulation() ||
		previous.Version == leagueExploreVersion && p == previous.withFewerRPasses() {
		return p.validateAdvantageEpochs()
	}
	return fmt.Errorf("unsupported change to the frozen VR plan")
}

func descriptor(rules poker.Rules, plan Plan) (string, error) {
	shard := vr.ShardProtocol
	if plan.League.Offset != 0 {
		shard = vr.LeagueShardProtocol
	}
	return planHash(struct {
		Protocol, Shard string
		Rules           poker.Rules
		Plan            Plan
	}{vr.Protocol, shard, rules, plan})
}

// Run starts or resumes an explicitly named independent training run.
// Dependency receipts always come from this run's committed checkpoints.
func Run(ctx context.Context, b *Broker, dsn, bucket, id string, resume bool, rules poker.Rules, seed uint64, rt Runtime) error {
	if rt.LeagueFeatureFrom != 0 && (!resume || rt.LeagueFeatureFrom < 2 || rt.LeagueFeatureFrom <= rt.LeagueCumulativeFrom) {
		return fmt.Errorf("--league-features-from requires --resume and an unfrozen revision-19 boundary")
	}
	if rt.LeagueResizeFrom != 0 && (!resume || rt.LeagueResizeFrom < 2 ||
		rt.LeagueFeatureFrom != 0 && rt.LeagueResizeFrom <= rt.LeagueFeatureFrom) {
		return fmt.Errorf("--league-resize-from requires --resume and an unfrozen boundary after revision 20")
	}
	if rt.LeagueExploreRestoreFrom != 0 && (!resume || rt.LeagueExploreRestoreFrom <= rt.LeagueResizeFrom) {
		return fmt.Errorf("--league-explore-restore-from requires --resume after the width boundary")
	}
	if rt.LeagueRPassesFrom != 0 && (!resume || rt.LeagueRPassesFrom <= rt.LeagueExploreRestoreFrom) {
		return fmt.Errorf("--league-r-passes-from requires --resume after the population boundary")
	}
	if rt.LeagueCumulativeFrom != 0 && (!resume || rt.LeagueCumulativeFrom < 2 || rt.LeagueCumulativeFrom <= rt.LeagueInstantFrom) {
		return fmt.Errorf("--league-cumulative-from requires --resume and an unfrozen boundary after the r revision")
	}
	if rt.LeagueInstantFrom != 0 && (!resume || rt.LeagueInstantFrom < 2) {
		return fmt.Errorf("--league-r-retune-from requires --resume and a boundary >= 2")
	}
	if resume && (rt.Parent != "" || rt.ParentIteration != 0) {
		return fmt.Errorf("parent inputs apply only to league creation")
	}
	p, err := resolveLeague(ctx, dsn, id, resume, rules, seed, rt)
	if err != nil {
		return err
	}
	return run(ctx, b, dsn, bucket, id, resume, rules, p, rt)
}

func run(ctx context.Context, b *Broker, dsn, bucket, id string, resume bool, rules poker.Rules, plan Plan, rt Runtime) (retErr error) {
	defer func() {
		if retErr != nil {
			rt.Monitor.update(func(p *Status) { p.Phase, p.Failure = "failed", retErr.Error() })
		}
	}()
	if !runIDPattern.MatchString(id) || dsn == "" || !objectstore.Requested() ||
		rt.Workers < 1 || rt.Workers > 8192 || rt.InferenceBatch < 1 || rt.InferenceBatch > 1024 {
		return fmt.Errorf("VR requires a vr-* run ID, PostgreSQL, MinIO and a valid worker/batch limit")
	}
	if err := plan.Recipe.ValidateTrainingRules(rules); err != nil {
		return err
	}
	if err := plan.validateAdvantageEpochs(); err != nil {
		return err
	}
	rt.Monitor.league(plan)
	db, err := ledger.Open(ctx, dsn)
	if err != nil {
		return err
	}
	defer db.Close()
	if err := db.Own(ctx, id); err != nil {
		return err
	}
	objects, err := objectstore.Open(ctx, id, bucket, !resume)
	if err != nil {
		return err
	}
	s := store{db, objects, rt.Scratch}
	var generation int
	if resume {
		row, err := db.Load(ctx)
		if err != nil {
			return err
		}
		if row.Version != vr.Protocol {
			return fmt.Errorf("refusing to resume a different training protocol")
		}
		var persisted Plan
		var persistedRules poker.Rules
		if err := json.Unmarshal(row.Options, &persisted); err != nil {
			return err
		}
		if err := json.Unmarshal(row.Rules, &persistedRules); err != nil {
			return err
		}
		if !reflect.DeepEqual(persisted, plan) || !reflect.DeepEqual(persistedRules, rules) {
			return fmt.Errorf("resume descriptor differs; use the original VR seed and rules")
		}
		if row.State == "complete" {
			return nil
		}
		generation = row.Iteration
		if err := db.SetState(ctx, "running", ""); err != nil {
			return err
		}
	} else {
		if plan.League.Offset != 0 {
			if err := plan.League.importWeights(ctx, objects, bucket); err != nil {
				return err
			}
		}
		opt, err := json.Marshal(plan)
		if err != nil {
			return err
		}
		raw, err := json.Marshal(rules)
		if err != nil {
			return err
		}
		if err := db.Create(ctx, ledger.Run{ID: id, Version: vr.Protocol, Directory: id, Options: opt, Rules: raw}); err != nil {
			return err
		}
	}
	defer func() {
		if retErr != nil {
			closeCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer cancel()
			_ = db.SetState(closeCtx, "failed", retErr.Error())
		}
	}()
	current := plan
	var generations []Generation
	if generation != 0 {
		rows, err := db.Generations(ctx)
		if err != nil {
			return err
		}
		if len(rows) != generation {
			return fmt.Errorf("VR generation count and committed boundary do not match")
		}
		for i, row := range rows {
			var g Generation
			if err := json.Unmarshal(row, &g); err != nil {
				return err
			}
			hash, err := descriptor(rules, g.Config)
			if err != nil {
				return err
			}
			if g.Iteration != i+1 || g.PlanSHA != hash {
				return fmt.Errorf("unexpected VR generation descriptor")
			}
			if g.Config != current {
				if err := g.Config.validate(current); err != nil {
					return fmt.Errorf("historical VR config %d: %w", g.Iteration, err)
				}
			}
			current = g.Config
			generations = append(generations, g)
			rt.Monitor.commit(g)
		}
		// If we lost power immediately after publishing, retry the same GC.
		if err := s.retain(ctx, generations, plan.Recipe.Iterations); err != nil {
			return err
		}
	}
	for t := generation + 1; t <= plan.Recipe.Iterations; t++ {
		var previous Generation
		if n := len(generations); n > 0 {
			previous = generations[n-1]
		}
		rawPlan, err := db.VRIterationPlan(ctx, t, func() ([]byte, error) { return proposedIterationPlan(rt, current, t) })
		if err != nil {
			return fmt.Errorf("freeze VR plan for iteration %d: %w", t, err)
		}
		var persisted Plan
		if err := json.Unmarshal(rawPlan, &persisted); err != nil {
			return err
		}
		if rt.LeagueFeatureFrom > 0 && (t >= rt.LeagueFeatureFrom) != (persisted.Version >= leagueFeatureVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the feature boundary I%d", t, rt.LeagueFeatureFrom)
		}
		if rt.LeagueResizeFrom > 0 && (t >= rt.LeagueResizeFrom) != (persisted.Version >= leagueWidthVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the width boundary I%d", t, rt.LeagueResizeFrom)
		}
		if rt.LeagueExploreRestoreFrom > 0 && (t >= rt.LeagueExploreRestoreFrom) != (persisted.Version >= leagueExploreVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the population boundary I%d", t, rt.LeagueExploreRestoreFrom)
		}
		if rt.LeagueRPassesFrom > 0 && (t >= rt.LeagueRPassesFrom) != (persisted.Version >= leagueRPassesVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the R-pass boundary I%d", t, rt.LeagueRPassesFrom)
		}
		if rt.LeagueCumulativeFrom > 0 && (t >= rt.LeagueCumulativeFrom) != (persisted.Version >= leagueCumulativeVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the cumulative revision boundary I%d", t, rt.LeagueCumulativeFrom)
		}
		if rt.LeagueInstantFrom > 0 && (t >= rt.LeagueInstantFrom) != (persisted.Version >= leagueInstantVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the r-fit revision boundary I%d", t, rt.LeagueInstantFrom)
		}
		if persisted != current {
			if err := persisted.validate(current); err != nil {
				return err
			}
			current = persisted
			if current.Version == leagueRPassesVersion {
				log.Printf("vr %s iteration=%d config_revision=%d R_epochs=3 population=70/20/10", id, t, current.Version)
			} else if current.Version == leagueExploreVersion {
				log.Printf("vr %s iteration=%d config_revision=%d epsilon=0.2 bots=5 population=70/20/10", id, t, current.Version)
			} else if current.Version == leagueWidthVersion {
				log.Printf("vr %s iteration=%d config_revision=%d width=R256/r192/Q256 epochs=4/5 epsilon=0.3", id, t, current.Version)
			} else if current.Version == leagueFeatureVersion {
				log.Printf("vr %s iteration=%d config_revision=%d hand_features_v1 exact_terminal fresh_pi_epoch", id, t, current.Version)
			} else if current.Version == leagueCumulativeVersion {
				log.Printf("vr %s iteration=%d config_revision=%d cumulative_epochs=%d cumulative_lr=%g", id, t, current.Version, current.AdvantageEpochs.R, current.Optimizer.rate("R"))
			} else if current.Version == leagueInstantVersion {
				log.Printf("vr %s iteration=%d config_revision=%d r_epochs=%d r_weight_decay=%g",
					id, t, current.Version, current.AdvantageEpochs.Instant, current.Optimizer.InstantDecay)
			} else if current.League.AttemptsPerLearner > 0 {
				log.Printf("vr %s iteration=%d league_attempts_per_learner=%d total_attempts=%d protected_attempts=%d",
					id, t, current.League.AttemptsPerLearner, current.Recipe.Episodes, current.Recipe.ProtectedStarts)
			} else {
				log.Printf("vr %s iteration=%d config_revision=%d", id, t, current.Version)
			}
		}
		hash, err := descriptor(rules, current)
		if err != nil {
			return err
		}
		log.Printf("vr %s iteration=%d/%d", id, t, plan.Recipe.Iterations)
		g, err := s.iteration(ctx, b, rules, current, hash, rt, t, previous)
		if err != nil {
			return fmt.Errorf("VR iteration %d: %w", t, err)
		}
		raw, err := json.Marshal(g)
		if err != nil {
			return err
		}
		if err := db.Publish(ctx, t, raw); err != nil {
			return err
		}
		generations = append(generations, g)
		rt.Monitor.commit(g)
		log.Printf("vr %s committed=%d q_replay_seen=%d pi_replay_seen=%d", id, t, g.QSeen, g.PiSeen)
		if err := s.retain(ctx, generations, plan.Recipe.Iterations); err != nil {
			return err
		}
	}
	if err := db.SetState(ctx, "complete", ""); err != nil {
		return err
	}
	rt.Monitor.phase("complete")
	return nil
}

func pin(t, final int) bool { return t == 1 || t == 10 || t == 50 || t%100 == 0 || t == final }

// Only receipts outside the new run's live window are removed. Replay
// snapshots are independent of previous raw shards; the latest three sets
// of buffers/weights protect in-flight retries and read-only evaluations.
func (s store) retain(ctx context.Context, generations []Generation, final int) error {
	last := len(generations) - 1
	if last >= 2 && len(generations[last-1].Migrated) == 0 {
		old := generations[last-2]
		if err := s.objects.RemoveArtifact(ctx, old.Schedule.Name); err != nil {
			return err
		}
		for _, row := range old.Shards {
			if err := s.objects.RemoveArtifact(ctx, row.Artifact.Name); err != nil {
				return err
			}
		}
	}
	if last >= 3 && len(generations[last-2].Migrated) == 0 {
		unlock, err := s.db.LockVRReplay(ctx)
		if err != nil {
			return err
		}
		defer unlock()
		old := generations[last-3]
		live := make(map[string]bool)
		for _, g := range generations[last-2:] {
			for _, a := range g.PiReplay.artifacts() {
				live[a.Name] = true
			}
		}
		for _, a := range append([]ledger.Artifact{old.Buffers}, old.PiReplay.artifacts()...) {
			if !live[a.Name] {
				if err := s.objects.RemoveArtifact(ctx, a.Name); err != nil {
					return err
				}
			}
		}
		if !pin(old.Iteration, final) {
			for _, role := range fittedRoles(old.Config) {
				if err := s.objects.RemoveArtifact(ctx, old.Weights[role].Name); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (s store) model(ctx context.Context, p Plan, role string, n int, a ledger.Artifact) (*vrwire.Weights, error) {
	file, err := s.download(ctx, a)
	if err != nil {
		return nil, err
	}
	return &vrwire.Weights{Role: role, Iteration: int32(n), Shape: head(budget(p.Recipe, role)), File: file}, nil
}

func (s store) generationModel(ctx context.Context, g *Generation, role string) (*vrwire.Weights, error) {
	// The shape belongs to the plan that wrote this artifact, not the
	// plan of the iteration that is about to consume it.
	return s.model(ctx, g.Config, role, g.Iteration, g.Weights[role])
}

type inputPlan struct {
	Descriptor string
	Iteration  int
	Kind       string
	Artifacts  []ledger.Artifact
	First, N   int
}

func (s store) iteration(ctx context.Context, broker *Broker, rules poker.Rules, p Plan, planHash string, rt Runtime, t int, prev Generation) (Generation, error) {
	for {
		rt.Monitor.phase("waiting for worker")
		w, err := broker.Wait(ctx)
		if err != nil {
			return Generation{}, err
		}
		g, err := s.withWorker(ctx, w, rules, p, planHash, rt, t, prev)
		if !errors.Is(err, errWorkerLost) {
			return g, err
		}
		log.Printf("vr iteration=%d worker lost; waiting for replacement", t)
		select {
		case <-ctx.Done():
			return Generation{}, ctx.Err()
		case <-w.done:
		}
	}
}

func (s store) withWorker(ctx context.Context, w *Worker, rules poker.Rules, p Plan, version string, rt Runtime, t int,
	prev Generation,
) (Generation, error) {
	g := Generation{Iteration: t, PlanSHA: version, Config: p, Weights: make(map[string]ledger.Artifact), Fits: make(map[string]*vrwire.Result)}
	if !w.logicalBatch {
		return g, fmt.Errorf("this VR iteration requires a worker with logical batch support")
	}
	if !w.referenceFit {
		return g, fmt.Errorf("this VR iteration requires a worker with reference fit support")
	}
	if !w.partitionedPi {
		return g, fmt.Errorf("this VR iteration requires partitioned Π replay support")
	}
	if !w.onePass {
		return g, fmt.Errorf("this VR iteration requires one-pass fit support")
	}
	if !w.advantageEpochs {
		return g, fmt.Errorf("this VR iteration requires complete Advantage epoch support")
	}
	if p.League.RTargetCap > 0 && !w.rTargetCap {
		return g, fmt.Errorf("this VR iteration requires cumulative target clipping support")
	}
	if p.Version == leagueInstantVersion && !w.adamwDecayTransition {
		return g, fmt.Errorf("this VR revision requires AdamW decay transition support")
	}
	if p.Version == leagueCumulativeVersion && !w.learningRateTransition {
		return g, fmt.Errorf("this VR revision requires AdamW learning-rate transition support")
	}
	rt.Monitor.begin(t, p.Version)
	rt.Monitor.league(p)
	rt.Monitor.phase("freezing collection weights")
	prefix := fmt.Sprintf("vr-i%05d", t)
	if p.Version >= leagueFeatureVersion {
		if !w.handFeatures {
			return g, fmt.Errorf("revision 20 requires hand feature and Pi epoch support")
		}
		if p.Version == leagueWidthVersion && prev.Config.Version == leagueFeatureVersion {
			rt.Monitor.phase("widening R/r/Q weights and AdamW")
			var err error
			g.Migrated, err = s.migrateWidths(ctx, w, p, prev, version, prefix)
			if err != nil {
				return g, err
			}
			prev = g.migrationInputs(prev)
		} else if p.Version == leagueFeatureVersion && prev.Config.Version == leagueCumulativeVersion {
			rt.Monitor.phase("migrating actor weights and AdamW")
			var err error
			g.Migrated, err = s.migrateActors(ctx, w, p, prev, version, prefix)
			if err != nil {
				return g, err
			}
			prev = g.migrationInputs(prev)
		}
	}
	r := p.Recipe
	frozen := make(map[string]*vrwire.Weights)
	league := p.League.Offset != 0
	if league {
		if !w.league {
			return g, fmt.Errorf("the league requires a league-aware worker")
		}
	} else if t > 1 {
		for _, role := range []string{"R", "r", "Q"} {
			m, err := s.generationModel(ctx, &prev, role)
			if err != nil {
				return g, err
			}
			frozen[role] = m
		}
	}
	freeze := &vrwire.Freeze{Iteration: int32(t)}
	var priorWeights []ledger.Artifact
	if league {
		freeze.LeagueOffset = int32(p.League.Offset)
		refs := p.League.collectionRefs(p, prev, t)
		weights, leagueDeps, err := s.openLeagueRefs(ctx, refs)
		if err != nil {
			return g, err
		}
		freeze.Weights = weights
		priorWeights = append(priorWeights, leagueDeps...)
	}
	for _, role := range []string{"R", "r", "Q"} {
		if m := frozen[role]; m != nil {
			freeze.Weights = append(freeze.Weights, m)
			priorWeights = append(priorWeights, prev.Weights[role])
		}
	}
	if _, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_Freeze{Freeze: freeze}}, nil, nil); err != nil {
		return g, err
	}
	collectCtx, stop := context.WithCancel(ctx)
	defer stop()
	var policy vr.Policy
	var baseline vr.Baseline
	if league {
		// Inference is routed after the collection context has been created.
	} else if t == 1 {
		policy = func(_ context.Context, o *wire.Observation) (vr.Distribution, error) {
			return vr.RegretMatching(vr.Values{}, uint16(o.GetLegal()))
		}
	} else {
		policy, baseline = streamInference(collectCtx, w, rt.InferenceBatch, rt.Workers, r.Alpha)
	}
	c := vr.Collection{Seed: p.Seed, Iteration: t, Workers: rt.Workers,
		MaxHands: p.MaxHands, MaxActions: p.MaxSourceActions, MaxHandDecisions: p.MaxHandDecisions}
	if league {
		c.League, c.Critic = leagueInference(collectCtx, w, rt.InferenceBatch, rt.Workers, r.Alpha)
		c.Exploration, c.Archives = p.League.Exploration, len(p.League.Opponents)
		c.Bot, c.Bots, c.BotPercent, c.ArchivePercent = vr.ScriptedBot, p.League.Bots, p.League.BotPercent, p.League.ArchivePercent
		c.AdvantageISCap = p.League.AdvantageISCap
		c.ExactTerminal = p.Version >= leagueFeatureVersion
	}
	var starts []vr.ScheduledStart
	rt.Monitor.phase("public starts")
	task, err := s.localTask(ctx, prefix+"-starts", "json", inputPlan{version, t, "starts", priorWeights, 0, r.Episodes},
		func(f *os.File) (any, string, int64, error) {
			pool, err := c.CollectSources(collectCtx, rules, p.Tournaments, p.NaturalPool, p.ProtectedPool, policy)
			if err != nil {
				return nil, "", 0, err
			}
			seed := poker.Seed(p.Seed, uint64(t), 9014)
			if p.League.AttemptsPerLearner != 0 {
				starts, err = pool.ScheduleLeague(p.League.AttemptsPerLearner, r.ProtectedStarts/poker.Seats, seed)
			} else {
				starts, err = pool.Schedule(r.Episodes, r.ProtectedStarts, seed)
			}
			if err != nil {
				return nil, "", 0, err
			}
			return writeSchedule(f, starts, pool.Seen())
		})
	if err != nil {
		return g, err
	}
	g.Schedule = task.Artifact
	if starts == nil {
		var out strings.Builder
		if err := s.objects.StreamVerified(ctx, task.Artifact, &out); err != nil {
			return g, err
		}
		if err := json.Unmarshal([]byte(out.String()), &starts); err != nil {
			return g, err
		}
	}
	if len(starts) != r.Episodes {
		return g, fmt.Errorf("VR schedule differs from episode budget")
	}
	deps := append(append([]ledger.Artifact{}, priorWeights...), g.Schedule)
	rt.Monitor.phase("one-hand self-play")
	var adv, pi, decisions, aborted, backfill, forced int
	var freshByLearner [3]int64
	var attemptsByLearner [3]int
	protocol := vr.ShardProtocol
	if league {
		protocol = vr.LeagueShardProtocol
	}
	var raw []ledger.Artifact
	for first := 0; first < len(starts); first += p.ShardSize {
		end := min(first+p.ShardSize, len(starts))
		key := fmt.Sprintf("%s-hands-%05d", prefix, first)
		task, err := s.localTask(ctx, key, "parquet", inputPlan{version, t, "hands", deps, first, end - first},
			func(f *os.File) (any, string, int64, error) {
				rx, err := c.WriteShard(collectCtx, f, rules, starts[first:end], first, r.Epsilon, policy, baseline)
				return rx, rx.SHA256, rx.Bytes, err
			})
		if err != nil {
			return g, err
		}
		var rx vr.ShardReceipt
		if err := json.Unmarshal(task.Result, &rx); err != nil {
			return g, err
		}
		if rx.Protocol != protocol || rx.First != first || rx.Episodes != end-first ||
			rx.SHA256 != task.Digest || rx.Bytes != task.Bytes || rx.Advantage+rx.Strategy != rx.Decisions {
			return g, fmt.Errorf("VR shard receipt does not match [%d,%d)", first, end)
		}
		if league {
			a, n := 0, 0
			for i := range freshByLearner {
				freshByLearner[i] += int64(rx.LearnerAdvantage[i])
				attemptsByLearner[i] += rx.LearnerAttempts[i]
				a, n = a+rx.LearnerAdvantage[i], n+rx.LearnerAttempts[i]
			}
			if a != rx.Advantage || n != rx.Episodes {
				return g, fmt.Errorf("unsealed league routing counts")
			}
		}
		g.Shards = append(g.Shards, sealedShard{task.Artifact, rx})
		rt.Monitor.shard(rx)
		raw = append(raw, task.Artifact)
		adv, pi, decisions = adv+rx.Advantage, pi+rx.Strategy, decisions+rx.Decisions
		aborted, backfill, forced = aborted+rx.Aborted, backfill+rx.Backfill, forced+rx.Forced
	}
	stop()
	if quota := p.League.AttemptsPerLearner; quota > 0 {
		if attemptsByLearner != [3]int{quota, quota, quota} {
			return g, fmt.Errorf("league attempt quotas did not seal: %v, expected %d each", attemptsByLearner, quota)
		}
		log.Printf("vr iteration=%d league_attempts=%v league_advantage=%v", t, attemptsByLearner, freshByLearner)
	}
	log.Printf("vr iteration=%d hands=%d aborted=%d forced=%d backfill=%d advantage=%d strategy=%d",
		t, r.Episodes, aborted, forced, backfill, adv, pi)
	wantQ, wantPi := prev.QSeen+int64(decisions), prev.PiSeen+int64(pi)
	rt.Monitor.phase("updating replay")
	bufferDeps := append([]ledger.Artifact{}, raw...)
	if t > 1 {
		bufferDeps = append(bufferDeps, prev.Buffers)
	}
	checkBuffers := func(res *vrwire.Result) error {
		if res.QSeen != wantQ || res.PiSeen != 0 || res.AdvantageSeen != 0 {
			return fmt.Errorf("VR buffers do not match committed row counts")
		}
		return nil
	}
	task, err = s.workerTask(ctx, w, prefix+"-buffers", "parquet", inputPlan{version, t, "buffers", bufferDeps, 0, 0}, 0, 0,
		func(io stages) (*vrwire.Request, error) {
			shards, err := s.signedShards(ctx, g.Shards)
			if err != nil {
				return nil, err
			}
			job := &vrwire.Prepare{Iteration: int32(t), Seed: p.Seed, QCapacity: int32(r.QCapacity), PiCapacity: noPiCapacity,
				Episodes: int32(r.Episodes), Shards: shards, Upload: io.output, FifoQ: true, QOnly: true, League: league}
			if t > 1 {
				job.PreviousPiCapacity = noPiCapacity
				job.Previous, err = s.download(ctx, prev.Buffers)
			}
			return &vrwire.Request{Job: &vrwire.Request_Prepare{Prepare: job}}, err
		}, nil, checkBuffers)
	if err != nil {
		return g, err
	}
	var bufferResult vrwire.Result
	if err := json.Unmarshal(task.Result, &bufferResult); err != nil {
		return g, err
	}
	if err := checkBuffers(&bufferResult); err != nil {
		return g, err
	}
	g.Buffers, g.QSeen, g.PiSeen = task.Artifact, wantQ, wantPi
	g.PiReplay, err = s.preparePi(ctx, w, &g, &prev, raw, prefix)
	if err != nil {
		return g, err
	}
	rt.Monitor.replay(g)
	if league {
		err := s.fitLeague(ctx, w, rt, &g, &prev, prefix, raw, freshByLearner)
		return g, err
	}
	// The v14 parent path is used to verify warm-start inputs in isolated tests.
	err = s.fitParentHeads(ctx, w, rt, &g, &prev, prefix, raw, int64(adv))
	return g, err
}

func writeSchedule(w io.Writer, starts []vr.ScheduledStart, seen any) (any, string, int64, error) {
	data, err := json.Marshal(starts)
	if err != nil {
		return nil, "", 0, err
	}
	n, err := w.Write(data)
	if err == nil && n != len(data) {
		err = io.ErrShortWrite
	}
	return seen, fmt.Sprintf("%x", sha256.Sum256(data)), int64(n), err
}
