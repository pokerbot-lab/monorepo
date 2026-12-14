package lab

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/wire"
)

// Preserve the serialized historical namespace for read-only audits.
const recoveryVersion = "pokerlab-recovery-v1:" + poker.ObservationVersion + ":boundary-v1"

func recoveryVersionFor(o Options) string {
	return storedRecoveryVersion(o, false)
}

// Keep archived and two-head Chip EV fingerprints unchanged.
func storedRecoveryVersion(o Options, archivedChip bool) string {
	v := recoveryVersion
	if o.TeacherGatePrior {
		v += ":" + teacherGatePriorMethod
	} else if o.TeacherGateSeeds > 0 {
		v += ":" + teacherGateMethod
	}
	if o.AdvantageOpeningQuota > 0 {
		v += ":advantage-opening-quota-v1"
	}
	if o.TrainingOpponentShare > 0 {
		v += ":" + trainingOpponentMethod
	}
	if o.FrozenPrefix != nil {
		v += ":frozen-prefix-v1"
	}
	if o.AdvantageCurrentReplayCap > 0 {
		v += ":advantage-current-replay-cap-v1"
	}
	if o.PolicyWidth != 0 || o.PolicyBlocks != 0 || o.PolicySteps != 0 || o.PolicyLearningRate != 0 {
		v += ":independent-policy-fit-v1"
	}
	if archivedChip {
		v += ":independent-value-shape-v1"
	}
	if o.PopulationSize > 0 {
		v += ":" + populationMethod
	}
	if o.PopulationSoloTeacher {
		v += ":population-solo-teacher-v1"
	}
	if o.PopulationFixedLines {
		v += ":fixed-population-cohort-v1"
	}
	if o.ExactBlindClock {
		v += ":" + poker.ExactClockObservationVersion
	}
	if o.PopulationLateCoverage {
		v += ":late-regret-coverage-v1"
	}
	if o.PopulationAveragePolicy {
		v += ":own-lineage-strategy-average-v1"
	}
	if o.StableAdvantageInference {
		v += ":stable-advantage-inference-v1"
	}
	if o.CommonRolloutRNG {
		v += ":common-rollout-action-rng-v1"
	}
	if o.FullTournamentRegret {
		v += ":full-tournament-regret-v1"
	}
	if o.guardedFullRegret() {
		v += ":guarded-path-rng-two-round-replay-v1"
	}
	if o.HandChipRegret {
		v += ":hand-chip-regret-two-round-replay-v1"
	}
	if o.MatchedHandLeaf != "" {
		v += ":matched-hand-leaves-v1:" + o.MatchedHandLeaf
	}
	if o.MatchedArena != nil {
		v += ":" + matchedArenaProtocol
	}
	if o.ExpireRegretPayloads {
		v += ":expire-committed-regret-payload-v1"
	}
	if o.DirectAdvantage {
		v += ":direct-advantage-chip-ev-v1"
	} else if o.MatchedHandLeaf == cfr.MatchedChip && !archivedChip {
		v += ":two-head-chip-ev-v1"
	}
	if o.PrefixBank {
		v += ":" + o.prefixBankProtocol()
	}
	if o.AdvantageThreeMaxReplay {
		v += ":advantage-3max-replay-v1"
	}
	if o.AdvantageMicrobatches != 0 {
		v += ":advantage-accumulation-v1"
	}
	if o.AdvantageFitCoverage {
		v += ":advantage-fit-coverage-v1"
	}
	if o.StructuredAdvantage {
		v += ":" + structuredAdvantageArchitecture
	}
	if o.ChipParent != nil {
		v += ":" + chipContinuationProtocol
	}
	return v
}

type runSetup struct {
	options      Options
	rules        poker.Rules
	dir          string
	store        *ledger.Store
	history      []Generation
	artifacts    map[string]ledger.Artifact
	usedBytes    int64
	created      time.Time
	objects      *objectstore.Store
	committed    int
	state        string
	archivedChip bool // read-only loading of existing A checkpoints
}

func setupRun(ctx context.Context, opt Options) (out runSetup, err error) {
	out.options = opt
	dsn := os.Getenv("POKERLAB_POSTGRES_DSN")
	if opt.Resume != "" && dsn == "" {
		return out, fmt.Errorf("--resume requires POKERLAB_POSTGRES_DSN")
	}
	if opt.Resume == "" && objectstore.Requested() {
		if dsn == "" {
			return out, fmt.Errorf("MinIO mode requires Postgres for artifact commits")
		}
		opt.ArtifactBucket = objectstore.Bucket()
		out.options = opt
	}
	if dsn != "" {
		out.store, err = ledger.Open(ctx, dsn)
		if err != nil {
			return out, err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, out.store.Close())
			}
		}()
	}
	if opt.Resume != "" {
		err = out.restore(ctx, opt)
		return out, err
	}
	if out.store == nil {
		// No durable ledger to prove retirement; only the live fit window
		// is bounded in local scratch experiments.
		opt.ExpireRegretPayloads = false
		out.options = opt
	}
	if opt.FrozenPrefix != nil {
		return out, fmt.Errorf("a new frozen prefix must be initialized with fork-run")
	}
	if err := opt.validate(); err != nil {
		return out, err
	}
	out.rules, err = poker.LoadRules(opt.Rules)
	if err != nil {
		return out, err
	}
	out.rules.ExactBlindClock = opt.ExactBlindClock
	source, err := pinChipParent(ctx, &opt, out.rules)
	if err != nil {
		return out, err
	}
	out.options = opt
	base, err := filepath.Abs(opt.Directory)
	if err != nil {
		return out, err
	}
	if err := os.MkdirAll(base, 0755); err != nil {
		return out, err
	}
	out.dir, err = os.MkdirTemp(base, "run-")
	if err != nil || out.store == nil {
		return out, err
	}
	id := filepath.Base(out.dir)
	if err := out.store.Own(ctx, id); err != nil {
		return out, err
	}
	if opt.ArtifactBucket != "" {
		out.objects, err = objectstore.Open(ctx, id, opt.ArtifactBucket, true)
		if err != nil {
			return out, err
		}
	}
	if source != nil {
		if err := out.copyChipParent(ctx, source); err != nil {
			return out, err
		}
		if opt.StructuredAdvantage && opt.ChipParent.Lines[0].Architecture == "" {
			if err := out.transferChipParent(ctx, source); err != nil {
				return out, err
			}
			if err := opt.validatePinnedChipParent(id, out.artifacts); err != nil {
				return out, err
			}
		}
	}
	options, err := json.Marshal(opt)
	if err != nil {
		return out, err
	}
	rules, err := json.Marshal(out.rules)
	if err != nil {
		return out, err
	}
	record := ledger.Run{ID: id, Version: recoveryVersionFor(opt), Directory: out.dir,
		Options: options, Rules: rules, Iteration: opt.baseGeneration()}
	if p := opt.ChipParent; p != nil {
		err = out.store.CreateContinuation(ctx, record, p.Run, p.artifacts(), p.CommittedBoundary, p.students()...)
	} else {
		err = out.store.Create(ctx, record)
	}
	return out, err
}

func (o *runSetup) restore(ctx context.Context, requested Options) error {
	if err := o.store.Own(ctx, requested.Resume); err != nil {
		return err
	}
	run, err := o.store.Load(ctx)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(run.Options, &o.options); err != nil {
		return err
	}
	if o.options.MatchedHandLeaf != cfr.MatchedChip || run.Version != recoveryVersionFor(o.options) {
		return fmt.Errorf("run %s uses an incompatible pipeline version", run.ID)
	}
	if o.options.Continuation != cfr.MatchedChip {
		return fmt.Errorf("run %s did not commit a supported Chip EV recipe", run.ID)
	}
	if chosen := requested.ChipParent; chosen != nil {
		p := o.options.ChipParent
		if p == nil || chosen.Run != p.Run || chosen.Generation != p.Generation {
			return fmt.Errorf("cannot change the pinned Chip EV parent when resuming")
		}
	}
	if requested.ExactBlindClock && !o.options.ExactBlindClock {
		return fmt.Errorf("cannot enable obs-v2 while resuming an obs-v1 run")
	}
	if requested.PopulationLateCoverage && !o.options.PopulationLateCoverage ||
		requested.PopulationAveragePolicy && !o.options.PopulationAveragePolicy {
		return fmt.Errorf("cannot switch the coverage/averaging recipe when resuming")
	}
	if requested.StableAdvantageInference && !o.options.StableAdvantageInference {
		return fmt.Errorf("cannot switch Advantage inference when resuming")
	}
	if requested.CommonRolloutRNG && !o.options.CommonRolloutRNG {
		return fmt.Errorf("cannot switch rollout RNG when resuming")
	}
	if requested.FullTournamentRegret && !o.options.FullTournamentRegret {
		return fmt.Errorf("cannot switch to full tournament regret when resuming")
	}
	if requested.HandChipRegret && !o.options.HandChipRegret {
		return fmt.Errorf("cannot switch to hand Chip EV when resuming")
	}
	if requested.MatchedHandLeaf != "" && requested.MatchedHandLeaf != o.options.MatchedHandLeaf {
		return fmt.Errorf("cannot switch matched hand leaf when resuming")
	}
	if requested.MatchedArena != nil && (o.options.MatchedArena == nil || *requested.MatchedArena != *o.options.MatchedArena) {
		return fmt.Errorf("cannot change the frozen matched arena plan when resuming")
	}
	if requested.guardedFullRegret() && (requested.FullRegretMaxHands != o.options.FullRegretMaxHands ||
		requested.FullRegretMaxActions != o.options.FullRegretMaxActions) {
		return fmt.Errorf("cannot change full tournament depth guards when resuming")
	}
	if requested.ArchiveExpiredRegret && o.options.ExpireRegretPayloads {
		return fmt.Errorf("cannot change regret archive retention when resuming")
	}
	o.options.Resume = requested.Resume
	o.options.HTTP, o.options.GRPC, o.options.Stay = requested.HTTP, requested.GRPC, requested.Stay
	o.options.LocalWorkerResident = requested.LocalWorkerResident
	o.options.WorkerTLS = requested.WorkerTLS
	if requested.OverridePython {
		o.options.Python = requested.Python
	}
	if requested.OverrideTraverser {
		o.options.Traverser = requested.Traverser
	}
	if requested.OverrideTreeSchedule {
		if requested.TreeWorkers > 0 && requested.TreeWorkersFrom <= 0 {
			return fmt.Errorf("enabling --tree-workers on resume requires an explicit --tree-workers-from-generation")
		}
		o.options.TreeWorkers, o.options.TreeWorkersFrom = requested.TreeWorkers, requested.TreeWorkersFrom
	}
	if err := o.options.validate(); err != nil {
		return err
	}
	if err := json.Unmarshal(run.Rules, &o.rules); err != nil {
		return err
	}
	if err := o.rules.Validate(); err != nil {
		return err
	}
	if o.rules.ExactBlindClock != o.options.ExactBlindClock {
		return fmt.Errorf("persisted blind clock schema does not match the run options")
	}
	if !filepath.IsAbs(run.Directory) || filepath.Base(run.Directory) != run.ID {
		return fmt.Errorf("invalid local artifact directory for %s", run.ID)
	}
	o.dir, o.created = run.Directory, run.CreatedAt
	if o.options.ArtifactBucket != "" {
		if !objectstore.Requested() || objectstore.Bucket() != o.options.ArtifactBucket {
			return fmt.Errorf("resume requires the original MinIO bucket %q", o.options.ArtifactBucket)
		}
		o.objects, err = objectstore.Open(ctx, run.ID, o.options.ArtifactBucket, false)
		if err != nil {
			return err
		}
		// Only metadata and new staging files are local in this mode.
		if err := os.MkdirAll(o.dir, 0700); err != nil {
			return err
		}
	}
	files, err := os.ReadDir(o.dir)
	if err != nil {
		return fmt.Errorf("resume requires the original local artifact directory: %w", err)
	}
	for _, file := range files {
		if file.Type().IsRegular() && (strings.HasSuffix(file.Name(), ".parquet") || strings.HasPrefix(file.Name(), ".shard-")) {
			info, err := file.Info()
			if err != nil {
				return err
			}
			o.usedBytes += info.Size()
		}
	}
	artifacts, err := o.store.Artifacts(ctx)
	if err != nil {
		return err
	}
	o.artifacts = make(map[string]ledger.Artifact, len(artifacts))
	for _, a := range artifacts {
		o.artifacts[a.Name] = a
	}
	history, err := o.store.Generations(ctx)
	if err != nil {
		return err
	}
	if len(history)+o.options.baseGeneration() != run.Iteration || run.Iteration > o.options.Iterations {
		return fmt.Errorf("generation ledger is inconsistent")
	}
	if err := o.options.validatePinnedChipParent(run.ID, o.artifacts); err != nil {
		return err
	}
	if p := o.options.FrozenPrefix; p != nil && (len(history) < p.Through || p.Source == run.ID) {
		return fmt.Errorf("inconsistent frozen prefix for %s", run.ID)
	}
	if err := o.loadHistory(history); err != nil {
		return err
	}
	retention := o.options.chipRetentionHistory(o.history, o.objects)
	retired, err := retiredRegretArtifacts(o.options, retention, o.dir, o.objects)
	if err != nil {
		return err
	}
	other, err := retiredMatchedArtifacts(o.options, retention, o.objects)
	if err != nil {
		return err
	}
	for name := range other {
		retired[name] = true
	}
	for _, a := range artifacts {
		if retired[a.Name] {
			// A commit alone determines retirement, so resume also finishes
			// cleanup if the API exited immediately after committing.
			n, err := removeLocalRetired(o.dir, a.Name)
			if err != nil {
				return err
			}
			o.usedBytes -= n
			if o.objects != nil {
				if err := o.objects.RemoveArtifact(ctx, a.Name); err != nil {
					return err
				}
			}
			continue
		}
		if o.objects != nil {
			if err := o.objects.Verify(ctx, a); err != nil {
				return err
			}
			o.objects.Register(a)
			if strings.HasSuffix(a.Name, ".parquet") {
				o.usedBytes += a.Bytes
			}
		} else if err := verifyArtifact(ctx, o.dir, a); err != nil {
			return err
		}
	}
	return o.store.SetState(ctx, "running", "")
}

func (o *runSetup) loadHistory(history [][]byte) error {
	refName := func(ref string) string {
		if o.objects != nil {
			return o.objects.Name(ref)
		}
		if filepath.Dir(ref) == o.dir {
			return filepath.Base(ref)
		}
		return ""
	}
	teachers, incumbentID := []teacherPlan{{weight: 1}}, ""
	for i, record := range history {
		it := i + 1 + o.options.baseGeneration()
		var g Generation
		if err := json.Unmarshal(record, &g); err != nil {
			return err
		}
		if g.Iteration != it || (g.League != nil) != (o.options.LeagueSize != 0) {
			return fmt.Errorf("invalid persisted generation %d", it)
		}
		if o.options.PopulationSize != 0 {
			if err := o.validatePopulationGeneration(g, refName); err != nil {
				return fmt.Errorf("population generation %d: %w", it, err)
			}
			o.history = append(o.history, g)
			continue
		}
		if g.Population != nil {
			return fmt.Errorf("population metadata in a single-learner run")
		}
		checkpoint := func(m *wire.Model) bool {
			a := o.artifacts[refName(m.GetPath())]
			return a.Digest != "" && a.Digest == m.GetId()
		}
		if !checkpoint(g.Advantage.GetModel()) || !checkpoint(g.Policy.GetModel()) {
			return fmt.Errorf("generation %d references an uncommitted checkpoint", i+1)
		}
		if (g.TrainingOpponents != nil) != o.options.hasTrainingOpponents(i+1) ||
			g.TrainingOpponents != nil && !g.TrainingOpponents.valid(o.options.Roots, o.options.TrainingOpponentShare) {
			return fmt.Errorf("generation %d has inconsistent training opponent metadata", i+1)
		}
		if !validOpeningReceipt(g.Advantage, o.options.openingQuota(i+1)) || !validOpeningReceipt(g.Policy, 0) {
			return fmt.Errorf("generation %d has inconsistent Advantage replay metadata", i+1)
		}
		if g.Policy.GetPolicyLearningRate() != o.options.PolicyLearningRate || g.Advantage.GetPolicyLearningRate() != 0 {
			return fmt.Errorf("generation %d has inconsistent Policy learning rate", i+1)
		}
		plan, err := o.options.advantageReplayPlan(i+1, g.DatasetStages)
		if err != nil || !confirmReplayCap(g.Advantage, plan) || !confirmReplayCap(g.Policy, nil) {
			return fmt.Errorf("generation %d has inconsistent Advantage replay cap metadata", i+1)
		}
		method, baseline := o.options.teacherGateReference(i+1, incumbentID, teachers)
		wantGate := method != ""
		if (g.TeacherGate != nil) != wantGate ||
			wantGate && !g.TeacherGate.valid(g.Advantage.GetModel().GetId(), method, baseline, o.options.TeacherGateSeeds) {
			return fmt.Errorf("generation %d has invalid teacher gate metadata", i+1)
		}
		if g.admitsTeacher() {
			teachers = append(teachers, teacherPlan{model: g.Advantage.GetModel(), weight: i + 2})
		}
		if g.Promoted {
			incumbentID = g.Policy.GetModel().GetId()
		}
		if (g.PolicyValidation != nil) != (o.options.PolicyValidationRoots > 0) {
			return fmt.Errorf("generation %d has inconsistent Policy holdout metadata", i+1)
		}
		if v := g.PolicyValidation; v != nil && (v.Method != policyValidationMethod ||
			v.Tournaments != o.options.PolicyValidationRoots || v.Teachers != len(teachers) || v.Overall.Decisions <= 0) {
			return fmt.Errorf("generation %d has invalid Policy holdout report", i+1)
		}
		if v := g.PolicyValidation; v != nil && (v.BatchProfile != nil) !=
			(o.options.BatchProfileRoots > 0 && i+1 == o.options.Iterations) {
			return fmt.Errorf("generation %d has inconsistent batch profile metadata", i+1)
		}
		if v := g.PolicyValidation; v != nil && v.BatchProfile != nil {
			p := v.BatchProfile
			if p.Method != batchProfileMethod || p.Roots != o.options.BatchProfileRoots || p.Requests <= 0 ||
				p.BatchCap != o.options.InferenceBatch || len(p.Cases) == 0 {
				return fmt.Errorf("generation %d has invalid batch profile report", i+1)
			}
		}
		if (g.Crossover != nil) != (i > 0 && o.options.CrossoverSeeds > 0) {
			return fmt.Errorf("generation %d has inconsistent crossover metadata", i+1)
		}
		if x := g.Crossover; x != nil {
			_, layers := o.options.policyShape()
			if !checkpoint(x.Child.GetModel()) || !checkpoint(x.Control.GetModel()) ||
				!x.Child.GetPolicyInitialized() || !x.Control.GetPolicyInitialized() ||
				x.Child.GetPolicyLearningRate() != o.options.PolicyLearningRate ||
				x.Control.GetPolicyLearningRate() != o.options.PolicyLearningRate ||
				x.Method != crossoverMethod || x.Block != crossoverBlock(i+1, layers) ||
				x.Steps != o.options.policyStepBudget() || len(x.Results) != len(cfr.Baselines()) ||
				x.BaseID != g.Policy.GetModel().GetId() || x.DonorID != o.history[i-1].Policy.GetModel().GetId() {
				return fmt.Errorf("generation %d references invalid crossover checkpoints", i+1)
			}
		}
		shards := append(append([]string(nil), g.RegretShards...), g.StrategyShards...)
		for _, ref := range shards {
			if o.artifacts[refName(ref)].Name == "" {
				return fmt.Errorf("generation %d references an uncommitted shard", i+1)
			}
		}
		o.history = append(o.history, g)
	}
	return nil
}

type contextReader struct {
	ctx context.Context
	io.Reader
}

func (r contextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.Reader.Read(p)
}

func inspectArtifact(ctx context.Context, path string) (ledger.Artifact, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return ledger.Artifact{}, err
	}
	if !st.Mode().IsRegular() || st.Size() == 0 {
		return ledger.Artifact{}, fmt.Errorf("expected nonempty regular artifact %s", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return ledger.Artifact{}, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, contextReader{ctx, f})
	if err != nil {
		return ledger.Artifact{}, err
	}
	if n != st.Size() {
		return ledger.Artifact{}, fmt.Errorf("artifact changed while hashing: %s", path)
	}
	return ledger.Artifact{Name: filepath.Base(path), Digest: hex.EncodeToString(h.Sum(nil)), Bytes: n}, nil
}

func verifyArtifact(ctx context.Context, dir string, expected ledger.Artifact) error {
	if expected.Name == "" || filepath.Base(expected.Name) != expected.Name || expected.Name == "." || expected.Name == ".." {
		return fmt.Errorf("invalid persisted artifact name")
	}
	actual, err := inspectArtifact(ctx, filepath.Join(dir, expected.Name))
	if err != nil {
		return fmt.Errorf("committed artifact %s is missing or unreadable: %w", expected.Name, err)
	}
	if actual != expected {
		return fmt.Errorf("committed artifact digest or size differs: %s", expected.Name)
	}
	return nil
}

type taskTarget struct {
	local     string
	ref       string
	stage     objectstore.Stage
	optimizer *optimizerAttempt
}

func artifactPlanID(plan proto.Message) (string, error) {
	descriptor, err := (proto.MarshalOptions{Deterministic: true}).Marshal(plan)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(descriptor)
	return hex.EncodeToString(digest[:]), nil
}

// artifactTask wraps the DB/filesystem commit boundary without assuming a
// transaction across them. An interrupted attempt never overwrites a file
// from a previous attempt, and only committed file names enter the replay.
func artifactTask[T proto.Message](ctx context.Context, r *run, key, kind, ext string, plan proto.Message,
	empty func() T, produce func(taskTarget) (T, error),
) (ref string, result T, err error) {
	if r.store == nil {
		ref = filepath.Join(r.dir, key+ext)
		result, err = produce(taskTarget{local: ref, ref: ref})
		return
	}
	planID, err := artifactPlanID(plan)
	if err != nil {
		return "", result, err
	}
	t, err := r.store.Begin(ctx, key, kind, planID)
	if err != nil {
		return "", result, err
	}
	file := fmt.Sprintf("%s-a%04d%s", key, t.Attempt, ext)
	local := filepath.Join(r.dir, file)
	ref = local
	if r.objects != nil {
		ref = r.objects.Ref(file)
	}
	if t.Done {
		if t.Artifact.Name != file || r.artifacts[file] != t.Artifact {
			return ref, result, fmt.Errorf("task %s artifact is not verified for this API", key)
		}
		result = empty()
		if err := protojson.Unmarshal(t.Result, result); err != nil {
			return ref, result, err
		}
		if err := confirmCheckpoint(ref, t.Artifact, result); err != nil {
			return ref, result, err
		}
		r.monitor.ReuseTask()
		return ref, result, nil
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, r.store.Fail(context.WithoutCancel(ctx), t, err.Error()))
		}
	}()
	target := taskTarget{local: local, ref: ref}
	remoteTrain := r.objects != nil && kind == "train"
	if remoteTrain {
		training, ok := plan.(*wire.Training)
		if !ok || training.GetSteps() <= 0 || training.GetCheckpointEvery() < 0 {
			return ref, result, fmt.Errorf("remote training task %s lacks a valid fit plan", key)
		}
		target.stage, err = r.objects.Stage(ctx, file)
		if err != nil {
			return ref, result, err
		}
		defer r.objects.CleanupStage(ctx, target.stage)
		if training.GetCheckpointEvery() > 0 {
			stage, err := r.objects.Stage(ctx, optimizerName(key, t.Attempt, 0))
			if err != nil {
				return ref, result, err
			}
			defer r.objects.CleanupStage(ctx, stage)
			target.optimizer = &optimizerAttempt{run: r, task: t, stage: stage, latest: t.Checkpoint,
				total: training.GetSteps(), every: training.GetCheckpointEvery(), planID: planID}
		}
	}
	result, err = produce(target)
	if err != nil {
		return ref, result, err
	}
	var a ledger.Artifact
	if remoteTrain {
		trained, ok := proto.Message(result).(*wire.Trained)
		if !ok {
			return ref, result, fmt.Errorf("training result does not describe a checkpoint")
		}
		a, err = r.objects.CommitUpload(ctx, target.stage, file, trained.GetModel().GetId())
	} else {
		a, err = inspectArtifact(ctx, local)
		if err == nil && r.objects != nil {
			err = r.objects.PutFile(ctx, local, a)
		}
	}
	if err != nil {
		return ref, result, err
	}
	if err := confirmCheckpoint(ref, a, result); err != nil {
		return ref, result, err
	}
	payload, err := protojson.Marshal(result)
	if err != nil {
		return ref, result, err
	}
	if err := r.store.Complete(ctx, t, a, payload); err != nil {
		return ref, result, err
	}
	if target.optimizer != nil {
		target.optimizer.remove(ctx, target.optimizer.latest)
	}
	if r.objects != nil {
		r.objects.Register(a)
		if !remoteTrain {
			// This file was created exclusively by this task. Its bytes
			// stay charged to the dataset budget as a committed object.
			if err := os.Remove(local); err != nil {
				log.Printf("committed %s but could not remove local staging file: %v", file, err)
			}
		}
	}
	return ref, result, nil
}

func confirmCheckpoint(path string, a ledger.Artifact, result proto.Message) error {
	if ckpt, ok := result.(*wire.Trained); ok && (ckpt.GetModel().GetPath() != path || ckpt.GetModel().GetId() != a.Digest) {
		return fmt.Errorf("checkpoint metadata does not match artifact %s", path)
	}
	return nil
}

func (r *run) publishGeneration(ctx context.Context, g Generation) error {
	if r.store == nil {
		return nil
	}
	data, err := json.Marshal(g)
	if err != nil {
		return err
	}
	return r.store.Publish(ctx, g.Iteration, data)
}
