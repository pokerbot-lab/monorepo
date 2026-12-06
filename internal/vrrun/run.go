package vrrun

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"reflect"
	"regexp"
	"strings"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
	"pokerlab/internal/wire"
)

const (
	configVersion          = 1
	paperBatchSize         = 2048
	paperQSteps            = 10000
	tunedQSteps            = 5000
	refQSteps              = 1000
	refMicrobatch          = 512
	refLR                  = 1e-3
	qTargetPeriod          = 50
	compactVersion         = 6
	compactRParams         = 461089
	expandedVersion        = 7
	expandedPiCapacity     = 10_000_000
	longInstantVersion     = 8
	longInstantSteps       = 1500
	extendedInstantVersion = 9
	extendedInstantSteps   = 2000
	largerAdvantageVersion = 10
	largerCumulativeSteps  = 975
	largerInstantSteps     = 4000
	longCriticVersion      = 11
	longCriticSteps        = 1200
	scaledTrainingVersion  = 12
	scaledCumulativeSteps  = (largerCumulativeSteps*13 + 5) / 10
	scaledInstantSteps     = (largerInstantSteps*13 + 5) / 10
	scaledCriticSteps      = (longCriticSteps*13 + 5) / 10
	noPiCapacity           = 1 // Keep the V1 Parquet metadata schema in Q-only snapshots.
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

func Production(seed uint64) Plan {
	return Plan{
		Version: configVersion, Seed: seed, Recipe: vr.Spin4x(),
		Tournaments: 512, ShardSize: 500, NaturalPool: 20000, ProtectedPool: 2000,
		MaxHands: 8192, MaxSourceActions: 65536, MaxHandDecisions: 128,
		AdvBatch: 128, QBatch: 64, PiBatch: 128, LearningRate: 3e-4, OptimizerCheckpointEvery: 250,
	}
}

// PaperProduction uses Table 2's logical batch and step counts on the
// existing Spin 3-Max horizon. Physical microbatching is only an execution detail.
func PaperProduction(seed uint64) Plan {
	p := Production(seed)
	p.Version++
	p.AdvBatch, p.QBatch, p.PiBatch = paperBatchSize, paperBatchSize, paperBatchSize
	p.Recipe.Q.Steps = paperQSteps
	p.MicroBatch = 64
	return p
}

// TunedProduction retains the paper batch size with a shorter critic fit.
func TunedProduction(seed uint64) Plan {
	p := PaperProduction(seed)
	p.Version++
	p.Recipe.Q.Steps = tunedQSteps
	p.MicroBatch = 128
	return p
}

func ManualProduction(seed uint64) Plan {
	p := TunedProduction(seed)
	p.Version++
	p.ManualPi = true
	return p
}

func ReferenceProduction(seed uint64) Plan {
	p := ManualProduction(seed)
	p.Version++
	p.ReferenceFit, p.MicroBatch, p.LearningRate = true, refMicrobatch, refLR
	p.Recipe.Q.Steps = refQSteps
	return p
}

// CompactProduction changes only the cold-start instantaneous advantage head.
func CompactProduction(seed uint64) Plan {
	p := ReferenceProduction(seed)
	p.Version = compactVersion
	p.Recipe.Instant = compactInstant(p.Recipe.Instant)
	return p
}

func compactInstant(b vr.HeadBudget) vr.HeadBudget {
	b.Width, b.Blocks, b.FFN = 96, 3, 512
	b.MinParameters, b.MaxParameters = compactRParams, compactRParams
	return b
}

func ExpandedProduction(seed uint64) Plan {
	p := CompactProduction(seed)
	p.Version, p.PartitionedPi, p.Recipe.PiCapacity = expandedVersion, true, expandedPiCapacity
	return p
}

func LongInstantProduction(seed uint64) Plan {
	p := ExpandedProduction(seed)
	p.Version, p.Recipe.Instant.Steps = longInstantVersion, longInstantSteps
	return p
}

func ExtendedInstantProduction(seed uint64) Plan {
	p := LongInstantProduction(seed)
	p.Version, p.Recipe.Instant.Steps = extendedInstantVersion, extendedInstantSteps
	return p
}

func LargerAdvantageProduction(seed uint64) Plan {
	p := ExtendedInstantProduction(seed)
	p.Version, p.Recipe.R.Steps, p.Recipe.Instant.Steps = largerAdvantageVersion, largerCumulativeSteps, largerInstantSteps
	return p
}

func LongCriticProduction(seed uint64) Plan {
	p := LargerAdvantageProduction(seed)
	p.Version, p.Recipe.Q.Steps = longCriticVersion, longCriticSteps
	return p
}

func ScaledTrainingProduction(seed uint64) Plan {
	p := LongCriticProduction(seed)
	p.Version = scaledTrainingVersion
	p.Recipe.R.Steps, p.Recipe.Instant.Steps, p.Recipe.Q.Steps = scaledCumulativeSteps, scaledInstantSteps, scaledCriticSteps
	return p
}

func (p Plan) bufferPiCapacity() int {
	if p.PartitionedPi {
		return noPiCapacity
	}
	return p.Recipe.PiCapacity
}

type Runtime struct {
	Workers, InferenceBatch int
	Scratch                 string
	Config                  string
	Monitor                 *Monitor
	League                  bool
	LeagueRebase            bool
	LeagueClipped           bool
	LeagueAttempts          int
	LeagueInstantFrom       int
	Parent                  string
	ParentIteration         int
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
}

var runIDPattern = regexp.MustCompile(`^vr-[a-zA-Z0-9][a-zA-Z0-9_.-]{0,87}$`)
var roles = [...]string{"R", "r", "Q", "Pi"}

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

func (p Plan) validate(previous Plan) error {
	if p != previous && (p.League != (LeaguePlan{}) || previous.League != (LeaguePlan{})) {
		if previous.Version == leagueVersion && previous.League.Offset > 0 &&
			previous.League.AttemptsPerLearner == 0 && previous.Recipe.Episodes > 0 && previous.Recipe.Episodes <= (1<<20)/poker.Seats &&
			previous.Recipe.ProtectedStarts >= 0 && previous.Recipe.ProtectedStarts <= previous.Recipe.Episodes &&
			p == previous.withPerLearnerBudget() {
			return nil
		}
		if previous.Version == leagueClippedVersion && p == previous.withRetunedInstant() {
			return p.validateAdvantageEpochs()
		}
		return fmt.Errorf("the league requires an explicitly supported one-time revision")
	}
	if p.OnePass || previous.OnePass {
		if p != previous {
			return fmt.Errorf("the one-pass profile requires its own new run and an unchanged descriptor")
		}
		return nil
	}
	if p.AdvantageCapacity != 0 || p.Optimizer != (AdamWPlan{}) || p.AdvantageEpochs != (AdvantageEpochs{}) {
		return fmt.Errorf("advantage replay and AdamW require the one-pass profile")
	}
	want := previous.Recipe
	switch {
	case p.ReferenceFit && !previous.ReferenceFit && previous.MicroBatch > 0:
		want.Q.Steps = refQSteps
	case previous.MicroBatch == 0 && p.MicroBatch > 0:
		want.Q.Steps = paperQSteps
	case previous.MicroBatch > 0 && previous.Recipe.Q.Steps == paperQSteps && p.Recipe.Q.Steps == tunedQSteps:
		want.Q.Steps = tunedQSteps
	}
	if p.Version == compactVersion && previous.Version < compactVersion {
		want.Instant = compactInstant(want.Instant)
	}
	if p.PartitionedPi && !previous.PartitionedPi {
		if previous.Version != compactVersion || p.Version != expandedVersion || !p.ReferenceFit ||
			!p.ManualPi || p.Recipe.PiCapacity != expandedPiCapacity {
			return fmt.Errorf("partitioned Π requires a v6→v7 revision and capacity 10000000")
		}
		want.PiCapacity = expandedPiCapacity
	}
	if previous.PartitionedPi && !p.PartitionedPi || p.Version == expandedVersion && !p.PartitionedPi {
		return fmt.Errorf("v7 requires partitioned Π replay")
	}
	if p.Version == longInstantVersion && previous.Version < longInstantVersion {
		if previous.Version != expandedVersion || !previous.PartitionedPi {
			return fmt.Errorf("long r fit requires the v7→v8 revision")
		}
		want.Instant.Steps = longInstantSteps
	}
	if p.Version == extendedInstantVersion && previous.Version < extendedInstantVersion {
		if previous.Version != longInstantVersion || previous.Recipe.Instant.Steps != longInstantSteps {
			return fmt.Errorf("extended r fit requires the v8→v9 revision")
		}
		want.Instant.Steps = extendedInstantSteps
	}
	// A staged v10 may be folded into v11 if it wasn't frozen yet.
	combinedAdvantage := p.Version == longCriticVersion && previous.Version == extendedInstantVersion
	if (p.Version == largerAdvantageVersion && previous.Version < largerAdvantageVersion) || combinedAdvantage {
		if previous.Version != extendedInstantVersion || previous.Recipe.R.Steps != 750 ||
			previous.Recipe.Instant.Steps != extendedInstantSteps {
			return fmt.Errorf("larger advantage fits require the v9 budgets")
		}
		want.R.Steps, want.Instant.Steps = largerCumulativeSteps, largerInstantSteps
	}
	if p.Version == longCriticVersion && previous.Version < longCriticVersion {
		if (!combinedAdvantage && previous.Version != largerAdvantageVersion) || !previous.ReferenceFit ||
			previous.Recipe.Q.Steps != refQSteps {
			return fmt.Errorf("long Q fit requires the v10 reference critic")
		}
		want.Q.Steps = longCriticSteps
	}
	if p.Version == scaledTrainingVersion && previous.Version < scaledTrainingVersion {
		if previous.Version != longCriticVersion || previous.Recipe.R.Steps != largerCumulativeSteps ||
			previous.Recipe.Instant.Steps != largerInstantSteps || previous.Recipe.Q.Steps != longCriticSteps {
			return fmt.Errorf("scaled training requires the v11→v12 revision")
		}
		want.R.Steps, want.Instant.Steps, want.Q.Steps = scaledCumulativeSteps, scaledInstantSteps, scaledCriticSteps
	}
	if p.Seed != previous.Seed || p.Recipe != want || previous.MicroBatch > 0 && p.MicroBatch == 0 {
		return fmt.Errorf("a VR revision cannot change the run seed or unapproved head and training budgets")
	}
	// If v4/v5 were staged but not frozen, combine their changes with the
	// next revision. Previously frozen or committed descriptors still win.
	merged := combinedAdvantage || p.ReferenceFit && p.ManualPi &&
		(previous.Version == 3 && !previous.ManualPi && (p.Version == 5 || p.Version == compactVersion) ||
			previous.Version == 4 && p.Version == compactVersion)
	if !merged && p.Version != previous.Version && p.Version != previous.Version+1 ||
		p.Version == previous.Version && p != previous {
		return fmt.Errorf("VR config revisions must increment Version by one")
	}
	if previous.ManualPi && !p.ManualPi || p.ManualPi && p.MicroBatch == 0 {
		return fmt.Errorf("manual Π requires logical batches and cannot be switched back to online fitting")
	}
	if previous.ReferenceFit && !p.ReferenceFit {
		return fmt.Errorf("cannot revert the Adam and FIFO critic migration")
	}
	if p.Version == compactVersion && !p.ReferenceFit {
		return fmt.Errorf("compact r requires the reference fit")
	}
	qSteps := refQSteps
	switch {
	case p.Version >= scaledTrainingVersion:
		qSteps = scaledCriticSteps
	case p.Version >= longCriticVersion:
		qSteps = longCriticSteps
	}
	if p.ReferenceFit && (!p.ManualPi || p.MicroBatch != refMicrobatch || p.LearningRate != refLR ||
		p.Recipe.Q.Steps != qSteps || p.MaxHandDecisions > 128) {
		return fmt.Errorf("reference fit requires manual Π, Adam 0.001, microbatch 512 and %d Q steps", qSteps)
	}
	if p.MicroBatch == 0 {
		if p.AdvBatch < 1 || p.AdvBatch > 1024 || p.QBatch < 1 || p.QBatch > 1024 || p.PiBatch < 1 || p.PiBatch > 1024 {
			return fmt.Errorf("invalid v1 VR batch limits")
		}
	} else if p.MicroBatch < 1 || p.AdvBatch != paperBatchSize || p.QBatch != paperBatchSize || p.PiBatch != paperBatchSize ||
		!p.ReferenceFit && (p.MicroBatch > 256 || p.Recipe.Q.Steps != paperQSteps && p.Recipe.Q.Steps != tunedQSteps) {
		return fmt.Errorf("logical VR plan requires batches of %d and %d or %d Q steps", paperBatchSize, paperQSteps, tunedQSteps)
	}
	if p.Tournaments < 1 || p.Tournaments > 10000 || p.ShardSize < 100 || p.ShardSize > p.Recipe.Episodes ||
		p.NaturalPool < 1 || p.NaturalPool > 1<<20 || p.ProtectedPool < 1 || p.ProtectedPool > 1<<20 ||
		p.MaxHands < 1 || p.MaxSourceActions < 1 || p.MaxHandDecisions < 1 || p.MaxHandDecisions > 512 ||
		p.LearningRate <= 0 || p.LearningRate >= 1 || math.IsNaN(p.LearningRate) ||
		p.OptimizerCheckpointEvery < 1 || p.OptimizerCheckpointEvery > min(750, p.Recipe.R.Steps, p.Recipe.Instant.Steps, p.Recipe.Q.Steps, p.Recipe.Pi.Steps) {
		return fmt.Errorf("invalid VR configuration limits")
	}
	return nil
}

func proposedPlan(path string, previous Plan) ([]byte, error) {
	if path != "" {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		p := previous
		decoder := json.NewDecoder(io.LimitReader(f, 32768))
		decoder.DisallowUnknownFields()
		if err := decoder.Decode(&p); err != nil {
			return nil, err
		}
		if err := decoder.Decode(new(any)); err != io.EOF {
			return nil, fmt.Errorf("expected exactly one VR config revision")
		}
		if err := p.validate(previous); err != nil {
			return nil, err
		}
		return json.Marshal(p)
	}
	return json.Marshal(previous)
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
	if rt.LeagueRebase && (!rt.League || resume || rt.Config != "" || rt.LeagueAttempts != 0) {
		return fmt.Errorf("--league-rebase requires creation of a separate --league run")
	}
	if rt.LeagueClipped && (!rt.League || resume || rt.Config != "" || rt.LeagueRebase || rt.LeagueAttempts != 0) {
		return fmt.Errorf("--league-clipped requires creation of a separate --league run without --league-rebase or --revision")
	}
	if rt.LeagueAttempts != 0 && (!resume || !rt.League || rt.LeagueAttempts < 0 || rt.Config != "") {
		return fmt.Errorf("--league-attempts-per-agent requires --league --resume, a positive quota and no --revision")
	}
	if rt.LeagueInstantFrom != 0 && (!resume || !rt.League || rt.LeagueInstantFrom < 2 || rt.Config != "" || rt.LeagueAttempts != 0) {
		return fmt.Errorf("--league-r-retune-from requires --league --resume, a boundary >= 2 and no other revision")
	}
	if !rt.League {
		return run(ctx, b, dsn, bucket, id, resume, rules, FreshEpochProduction(seed), rt)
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
		if (plan == ScaledTrainingProduction(plan.Seed) || plan == OnePassProduction(plan.Seed) ||
			plan == FreshEpochProduction(plan.Seed)) &&
			(persisted == Production(plan.Seed) || persisted == PaperProduction(plan.Seed) ||
				persisted == TunedProduction(plan.Seed) || persisted == ManualProduction(plan.Seed) ||
				persisted == ReferenceProduction(plan.Seed) || persisted == CompactProduction(plan.Seed) ||
				persisted == ExpandedProduction(plan.Seed) || persisted == LongInstantProduction(plan.Seed) ||
				persisted == ExtendedInstantProduction(plan.Seed) || persisted == LargerAdvantageProduction(plan.Seed) ||
				persisted == LongCriticProduction(plan.Seed) || persisted == ScaledTrainingProduction(plan.Seed) ||
				persisted == OnePassProduction(plan.Seed)) {
			// A historical run is always read from its original root
			// descriptor. Don't change a pending iteration on restart.
			plan = persisted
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
		if rt.LeagueInstantFrom > 0 && (t >= rt.LeagueInstantFrom) != (persisted.Version == leagueInstantVersion) {
			return fmt.Errorf("frozen plan at I%d does not match the r-fit revision boundary I%d", t, rt.LeagueInstantFrom)
		}
		if persisted != current {
			if err := persisted.validate(current); err != nil {
				return err
			}
			current = persisted
			if current.Version == leagueInstantVersion {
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
	if last >= 2 {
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
	if last >= 3 {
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
	if p.MicroBatch > 0 && !w.logicalBatch {
		return g, fmt.Errorf("this VR iteration requires a worker with logical batch support")
	}
	if p.ReferenceFit && !w.referenceFit {
		return g, fmt.Errorf("this VR iteration requires a worker with reference fit support")
	}
	if p.PartitionedPi && !w.partitionedPi {
		return g, fmt.Errorf("this VR iteration requires partitioned Π replay support")
	}
	if p.OnePass && !w.onePass {
		return g, fmt.Errorf("this VR iteration requires one-pass fit support")
	}
	if p.AdvantageEpochs.R > 0 && !w.advantageEpochs {
		return g, fmt.Errorf("this VR iteration requires complete Advantage epoch support")
	}
	if p.AdvantageEpochs.TailFifths > 0 && !w.advantageTail {
		return g, fmt.Errorf("this VR iteration requires fractional Advantage epoch support")
	}
	if p.League.RTargetCap > 0 && !w.rTargetCap {
		return g, fmt.Errorf("this VR iteration requires cumulative target clipping support")
	}
	if p.Version == leagueInstantVersion && !w.adamwDecayTransition {
		return g, fmt.Errorf("this VR revision requires AdamW decay transition support")
	}
	rt.Monitor.begin(t, p.Version)
	rt.Monitor.league(p)
	rt.Monitor.phase("freezing collection weights")
	prefix := fmt.Sprintf("vr-i%05d", t)
	r := p.Recipe
	longerInstant := r.R.Steps != r.Instant.Steps
	if !p.OnePass && longerInstant && (!w.advantagePrefix || p.MicroBatch == 0 || r.R.Steps > r.Instant.Steps) {
		return g, fmt.Errorf("long r fit requires shared advantage prefix support")
	}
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
			return vr.RegretMatching(vr.Values{}, uint8(o.GetLegal()))
		}
	} else {
		policy, baseline = streamInference(collectCtx, w, rt.InferenceBatch, rt.Workers, r.Alpha)
	}
	c := vr.Collection{Seed: p.Seed, Iteration: t, Workers: rt.Workers,
		MaxHands: p.MaxHands, MaxActions: p.MaxSourceActions, MaxHandDecisions: p.MaxHandDecisions}
	if league {
		c.League, c.Critic = leagueInference(collectCtx, w, rt.InferenceBatch, rt.Workers, r.Alpha)
		c.Exploration, c.Archives = p.League.Exploration, len(p.League.Opponents)
		c.AdvantageISCap = p.League.AdvantageISCap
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
	if !p.OnePass && p.MicroBatch > 0 && adv < p.AdvBatch {
		return g, fmt.Errorf("iteration has %d Advantage rows for a fixed logical batch of %d", adv, p.AdvBatch)
	}
	wantQ, wantPi := prev.QSeen+int64(decisions), prev.PiSeen+int64(pi)
	wantAdv := int64(0)
	if p.AdvantageCapacity > 0 {
		wantAdv = prev.AdvantageSeen + int64(adv)
	}
	rt.Monitor.phase("updating replay")
	bufferDeps := append([]ledger.Artifact{}, raw...)
	if t > 1 {
		bufferDeps = append(bufferDeps, prev.Buffers)
	}
	checkBuffers := func(res *vrwire.Result) error {
		storedPi := wantPi
		if p.PartitionedPi {
			storedPi = 0
		}
		if res.QSeen != wantQ || res.PiSeen != storedPi || res.AdvantageSeen != wantAdv {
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
			job := &vrwire.Prepare{Iteration: int32(t), Seed: p.Seed, QCapacity: int32(r.QCapacity), PiCapacity: int32(p.bufferPiCapacity()),
				Episodes: int32(r.Episodes), Shards: shards, Upload: io.output, FifoQ: p.ReferenceFit, QOnly: p.PartitionedPi,
				AdvantageCapacity: int32(p.AdvantageCapacity), League: league}
			if t > 1 {
				if p.PartitionedPi {
					job.PreviousPiCapacity = int32(prev.Config.bufferPiCapacity())
				}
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
	g.AdvantageSeen = wantAdv
	if p.PartitionedPi {
		g.PiReplay, err = s.preparePi(ctx, w, &g, &prev, raw, prefix)
		if err != nil {
			return g, err
		}
	}
	rt.Monitor.replay(g)
	if league {
		err := s.fitLeague(ctx, w, rt, &g, &prev, prefix, raw, freshByLearner)
		return g, err
	}
	if p.OnePass {
		err := s.fitOnePassHeads(ctx, w, rt, &g, &prev, prefix, raw, int64(adv))
		return g, err
	}
	for _, role := range roles {
		if role == "Pi" && p.ManualPi {
			continue
		}
		b := budget(r, role)
		rt.Monitor.phase("fit " + role)
		batch := p.AdvBatch
		examples := int64(adv)
		var frozenRoles []string
		if t > 1 {
			switch role {
			case "R", "Pi":
				frozenRoles = []string{role}
			case "Q":
				frozenRoles = []string{"R", "r", "Q"}
			}
		}
		if p.ReferenceFit && role == "Q" && t == 1 {
			frozenRoles = []string{"R", "r"}
		}
		frozenGeneration := func(dep string) *Generation {
			if p.ReferenceFit && role == "Q" && (dep == "R" || dep == "r") {
				return &g
			}
			return &prev
		}
		carryAdam := p.ReferenceFit && role == "R" && prev.Config.ReferenceFit
		wantAdam, wantSyncs := 0, 0
		if p.ReferenceFit {
			wantAdam = b.Steps
			if carryAdam {
				prior := prev.Fits["R"].GetAdamSteps()
				if prior < 1 {
					return g, fmt.Errorf("previous R receipt is missing committed Adam steps")
				}
				wantAdam += int(prior)
			}
			if role == "Q" {
				wantSyncs = b.Steps / qTargetPeriod
			}
		}
		var fitDeps []ledger.Artifact
		advantage := role == "R" || role == "r"
		prefixSteps := 0
		if role == "r" && longerInstant {
			prefixSteps = r.R.Steps
		}
		if advantage {
			fitDeps = append(fitDeps, raw...)
		} else {
			fitDeps = append(fitDeps, g.Buffers)
			if role == "Q" {
				batch, examples = p.QBatch, wantQ
			} else {
				batch, examples = p.PiBatch, wantPi
			}
		}
		for _, dep := range frozenRoles {
			fitDeps = append(fitDeps, frozenGeneration(dep).Weights[dep])
		}
		checkFit := func(res *vrwire.Result) error {
			if res.Steps != int32(b.Steps) || res.Batch < 1 || res.Batch > int32(batch) ||
				res.Seen != examples || res.Parameters < int64(b.MinParameters) || res.Parameters > int64(b.MaxParameters) ||
				res.Examples < 1 || res.Examples > examples || math.IsNaN(res.Loss) || math.IsInf(res.Loss, 0) ||
				advantage && !shaRE.MatchString(res.SelectionSha256) ||
				prefixSteps > 0 && !shaRE.MatchString(res.AdvantagePrefixSha256) ||
				prefixSteps == 0 && res.AdvantagePrefixSha256 != "" ||
				res.AdamSteps != int32(wantAdam) || res.TargetSyncs != int32(wantSyncs) {
				return fmt.Errorf("bad VR fit receipt for %s", role)
			}
			if p.MicroBatch > 0 {
				if res.Batch != int32(batch) || res.Microbatch != int32(p.MicroBatch) || res.Sampled != int64(b.Steps)*int64(batch) ||
					advantage && res.Examples != examples {
					return fmt.Errorf("VR fit %s did not use the fixed logical batch", role)
				}
			} else if res.Microbatch != 0 || res.Sampled != 0 ||
				advantage && res.Examples != int64(res.Steps)*int64(res.Batch) {
				return fmt.Errorf("bad disjoint-fit receipt for %s", role)
			}
			return nil
		}
		task, err := s.workerTask(ctx, w, prefix+"-fit-"+role, "pt", inputPlan{version, t, role, fitDeps, 0, 0},
			b.Steps, p.OptimizerCheckpointEvery, func(io stages) (*vrwire.Request, error) {
				fit := &vrwire.Fit{Plan: io.plan, Output: &vrwire.Weights{Role: role, Iteration: int32(t), Shape: head(b)},
					Seed: p.Seed, Steps: int32(b.Steps), Batch: int32(batch), LearningRate: p.LearningRate, Alpha: r.Alpha, Gamma: r.Gamma,
					QCapacity: int32(r.QCapacity), PiCapacity: int32(p.bufferPiCapacity()),
					Upload: io.output, CheckpointEvery: int32(p.OptimizerCheckpointEvery), CheckpointUpload: io.optimizer,
					ResumeStep: io.step, ResumeCheckpoint: io.resume, Microbatch: int32(p.MicroBatch),
					ReferenceFit: p.ReferenceFit, CarryAdam: carryAdam, AdvantagePrefixSteps: int32(prefixSteps)}
				for _, dep := range frozenRoles {
					m, err := s.generationModel(ctx, frozenGeneration(dep), dep)
					if err != nil {
						return nil, err
					}
					fit.Frozen = append(fit.Frozen, m)
				}
				var err error
				if advantage {
					fit.Episodes = int32(r.Episodes)
					fit.Shards, err = s.signedShards(ctx, g.Shards)
				} else {
					fit.Buffers, err = s.download(ctx, g.Buffers)
				}
				return &vrwire.Request{Job: &vrwire.Request_Fit{Fit: fit}}, err
			}, func(update *vrwire.Progress) {
				rt.Monitor.progress(role, update)
				log.Printf("vr iteration=%d head=%s step=%d/%d batch=%d microbatch=%d loss=%.6g",
					t, role, update.Step, b.Steps, update.Batch, update.Microbatch, update.Loss)
			}, checkFit)
		if err != nil {
			return g, err
		}
		result := new(vrwire.Result)
		if err := json.Unmarshal(task.Result, result); err != nil {
			return g, err
		}
		if err := checkFit(result); err != nil {
			return g, err
		}
		g.Fits[role], g.Weights[role] = result, task.Artifact
		rt.Monitor.progress(role, &vrwire.Progress{Step: result.Steps, Steps: result.Steps, Loss: result.Loss,
			Batch: result.Batch, Microbatch: result.Microbatch})
	}
	sharedSelection := g.Fits["r"].SelectionSha256
	if longerInstant {
		sharedSelection = g.Fits["r"].AdvantagePrefixSha256
	}
	if g.Fits["R"].SelectionSha256 != sharedSelection {
		return g, fmt.Errorf("VR advantage heads fitted different shared batches")
	}
	if !p.ManualPi && pin(t, r.Iterations) {
		rt.Monitor.phase("archiving Pi")
		a := g.Weights["Pi"]
		task, err := s.workerTask(ctx, w, prefix+"-archive-policy", "pt", inputPlan{version, t, "archive-policy", []ledger.Artifact{a}, 0, 0}, 0, 0,
			func(io stages) (*vrwire.Request, error) {
				model, err := s.generationModel(ctx, &g, "Pi")
				return &vrwire.Request{Job: &vrwire.Request_Release{Release: &vrwire.Release{Pi: model, Upload: io.output}}}, err
			}, nil, func(*vrwire.Result) error { return nil })
		if err != nil {
			return g, err
		}
		g.Policy = &task.Artifact
	}
	return g, nil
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
