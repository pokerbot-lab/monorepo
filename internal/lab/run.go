package lab

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	river "github.com/pokerbot-lab/poker-core/solver"
	"google.golang.org/grpc"
	"google.golang.org/grpc/keepalive"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
	"pokerlab/internal/workertls"
)

type Options struct {
	Directory, Rules, Python, Device, HTTP, GRPC              string
	Continuation                                              string
	Traverser                                                 string
	Resume                                                    string          `json:"-"`
	PrepareOnly                                               bool            `json:"-"`
	ArtifactBucket                                            string          `json:"artifact_bucket,omitempty"`
	WorkerTLS                                                 workertls.Files `json:"-"`
	OverridePython, OverrideTraverser                         bool            `json:"-"`
	OverrideTreeSchedule                                      bool            `json:"-"`
	LocalWorkerResident                                       int             `json:"-"`
	ShardRetries                                              int
	Iterations, Roots, StrategyRoots, EvalSeeds, ProbeRoots   int
	PolicyValidationRoots                                     int  `json:"policy_validation_roots,omitempty"`
	MonitorSampleRoots                                        int  `json:"monitor_sample_roots,omitempty"`
	TeacherGateSeeds                                          int  `json:"teacher_gate_seeds,omitempty"`
	TeacherGatePrior                                          bool `json:"teacher_gate_prior,omitempty"`
	BatchProfileRoots                                         int  `json:"batch_profile_roots,omitempty"`
	LeagueSize, LeagueEvalSeeds, LeagueReplay                 int
	PopulationSize                                            int                  `json:"population_size,omitempty"`
	PopulationReplay                                          int                  `json:"population_replay,omitempty"`
	PopulationSoloTeacher                                     bool                 `json:"population_solo_teacher,omitempty"`
	PopulationFixedLines                                      bool                 `json:"population_fixed_lines,omitempty"`
	PopulationLateCoverage                                    bool                 `json:"population_late_coverage,omitempty"`
	PopulationAveragePolicy                                   bool                 `json:"population_average_policy,omitempty"`
	ExactBlindClock                                           bool                 `json:"exact_blind_clock,omitempty"`
	StableAdvantageInference                                  bool                 `json:"stable_advantage_inference,omitempty"`
	CommonRolloutRNG                                          bool                 `json:"common_rollout_rng,omitempty"`
	FullTournamentRegret                                      bool                 `json:"full_tournament_regret,omitempty"`
	HandChipRegret                                            bool                 `json:"hand_chip_regret,omitempty"`
	MatchedHandLeaf                                           string               `json:"matched_hand_leaf,omitempty"`
	MatchedWarmup                                             bool                 `json:"matched_warmup,omitempty"`
	DirectAdvantage                                           bool                 `json:"direct_advantage,omitempty"`
	PrefixBank                                                bool                 `json:"prefix_bank,omitempty"`
	PrefixWorkers                                             int                  `json:"prefix_workers,omitempty"`
	PrefixThreeMaxQuotas                                      bool                 `json:"prefix_3max_quotas,omitempty"`
	PrefixPruneDense                                          bool                 `json:"prefix_prune_dense,omitempty"`
	PrefixThreeMaxExtra                                       int                  `json:"prefix_3max_extra,omitempty"`
	AdvantageThreeMaxReplay                                   bool                 `json:"advantage_3max_replay,omitempty"`
	AdvantageFitCoverage                                      bool                 `json:"advantage_fit_coverage,omitempty"`
	StructuredAdvantage                                       bool                 `json:"structured_advantage,omitempty"`
	AdvantageMicrobatches                                     int                  `json:"advantage_microbatches,omitempty"`
	TreeWorkers                                               int                  `json:"tree_workers,omitempty"`
	TreeWorkersFrom                                           int                  `json:"tree_workers_from_generation,omitempty"`
	MatchedArena                                              *MatchedArenaOptions `json:"matched_arena,omitempty"`
	ChipParent                                                *ChipParent          `json:"chip_parent,omitempty"`
	FullRegretMaxHands                                        int                  `json:"full_regret_max_hands,omitempty"`
	FullRegretMaxActions                                      int                  `json:"full_regret_max_actions,omitempty"`
	ArchiveExpiredRegret                                      bool                 `json:"archive_expired_regret,omitempty"`
	ExpireRegretPayloads                                      bool                 `json:"expire_regret_payloads,omitempty"`
	CrossoverSeeds                                            int                  `json:"policy_crossover_seeds,omitempty"`
	LeagueCurrentShare                                        float64
	TrainingOpponentShare                                     float64       `json:"training_opponent_share,omitempty"`
	TrainingOpponentStart                                     int           `json:"training_opponent_start,omitempty"`
	FrozenPrefix                                              *FrozenPrefix `json:"frozen_prefix,omitempty"`
	AdvantageCurrentReplayCap                                 int64         `json:"advantage_current_replay_cap,omitempty"`
	RiverSeeds, RiverIterations, RiverNodes, RiverLikelihood  int
	RiverAuditRoots, RiverAuditReplays                        int
	RiverBlend                                                float64
	Workers, ShardSize, InferenceBatch, CacheMiB, DatasetMiB  int
	TraverseRootWorkers                                       int `json:"traverse_root_workers,omitempty"`
	TraverseRolloutWorkers                                    int `json:"traverse_rollout_workers,omitempty"`
	Steps, TrainBatch, Reservoir, Width, Blocks, TorchThreads int
	PolicyWidth                                               int     `json:"policy_width,omitempty"`
	PolicyBlocks                                              int     `json:"policy_blocks,omitempty"`
	PolicySteps                                               int     `json:"policy_steps,omitempty"`
	PolicyLearningRate                                        float64 `json:"policy_learning_rate,omitempty"`
	AdvantageOpeningQuota                                     int     `json:"advantage_opening_quota,omitempty"`
	AdvantageOpeningStart                                     int     `json:"advantage_opening_start,omitempty"`
	OptimizerEvery                                            int     `json:"optimizer_checkpoint_every,omitempty"`
	Seed                                                      uint64
	BatchWait                                                 time.Duration
	InferenceTimeline                                         bool `json:"inference_timeline,omitempty"`
	Stay                                                      bool
}

func (o Options) validate() error {
	for _, field := range []struct {
		name string
		n    int
	}{
		{"iterations", o.Iterations}, {"roots", o.Roots},
		{"eval-seeds", o.EvalSeeds}, {"workers", o.Workers}, {"shard-size", o.ShardSize},
		{"inference-batch", o.InferenceBatch}, {"steps", o.Steps}, {"train-batch", o.TrainBatch},
		{"reservoir", o.Reservoir}, {"width", o.Width}, {"blocks", o.Blocks}, {"torch-threads", o.TorchThreads},
	} {
		if field.n <= 0 || field.n > 1<<30 {
			return fmt.Errorf("--%s out of range", field.name)
		}
	}
	if o.Width%32 != 0 || o.BatchWait <= 0 || o.CacheMiB < 0 || o.CacheMiB > 2048 || o.ProbeRoots < 0 ||
		(o.ProbeRoots > 0 && o.CacheMiB == 0) || o.Workers > 1024 || o.InferenceBatch > 4096 ||
		o.DatasetMiB < 0 || o.DatasetMiB > 1<<30 {
		return fmt.Errorf("invalid model width, batch delay, worker limit, or cache/probe configuration")
	}
	if !o.DirectAdvantage && (o.StrategyRoots <= 0 || o.StrategyRoots > 1<<30) {
		return fmt.Errorf("--strategy-roots out of range")
	}
	if o.PolicyWidth < 0 || o.PolicyWidth > 512 || o.PolicyWidth%32 != 0 ||
		o.PolicyBlocks < 0 || o.PolicyBlocks > 12 || o.PolicySteps < 0 || o.PolicySteps > 1<<30 ||
		o.PolicyLearningRate != 0 && !(o.PolicyLearningRate >= 1e-6 && o.PolicyLearningRate <= 1e-2) {
		return fmt.Errorf("invalid independent Policy architecture, step budget or AdamW rate")
	}
	if o.LocalWorkerResident < 0 || o.LocalWorkerResident > 64 {
		return fmt.Errorf("--resident-checkpoints must be in 0..64")
	}
	if o.Continuation != "rollout" && (o.Continuation != cfr.MatchedChip || o.MatchedHandLeaf != cfr.MatchedChip) {
		return fmt.Errorf("unsupported historical continuation mode")
	}
	if o.PolicyValidationRoots < 0 || o.PolicyValidationRoots > 100000 {
		return fmt.Errorf("--policy-validation-roots must be in 0..100000")
	}
	if o.MonitorSampleRoots < 0 || o.MonitorSampleRoots > 64 || o.MonitorSampleRoots > 0 && o.MatchedHandLeaf == "" {
		return fmt.Errorf("--monitor-sample-roots requires a matched cohort and 0..64 roots")
	}
	if o.TeacherGateSeeds != 0 && (o.TeacherGateSeeds < 100 || o.TeacherGateSeeds > 100000 || o.Continuation != "rollout") {
		return fmt.Errorf("--teacher-gate-seeds requires rollout mode and 100..100000 seed blocks, or 0 to disable")
	}
	if o.TeacherGatePrior && (o.TeacherGateSeeds == 0 || o.Iterations < 2) {
		return fmt.Errorf("--teacher-gate-prior requires an enabled teacher gate and at least two generations")
	}
	if o.BatchProfileRoots < 0 || o.BatchProfileRoots > maxBatchProfileRoots || o.BatchProfileRoots > o.PolicyValidationRoots {
		return fmt.Errorf("--batch-profile-roots must be in 0..%d and no greater than --policy-validation-roots", maxBatchProfileRoots)
	}
	if o.OptimizerEvery < 0 || o.OptimizerEvery > 1<<30 || (o.OptimizerEvery > 0 && o.ArtifactBucket == "") {
		return fmt.Errorf("--optimizer-checkpoint-every requires a valid interval and MinIO with Postgres")
	}
	if o.AdvantageOpeningQuota < 0 || o.AdvantageOpeningQuota >= o.TrainBatch || o.AdvantageOpeningStart < 0 ||
		o.AdvantageOpeningStart > o.Iterations || (o.AdvantageOpeningStart > 0 && o.AdvantageOpeningQuota == 0) {
		return fmt.Errorf("Advantage opening quota must be below the training batch size, with a start generation in the run")
	}
	switch o.Traverser {
	case "inline", "process", "attach":
	default:
		return fmt.Errorf("--traverser must be inline, process or attach")
	}
	loopback, err := workertls.ValidateAddress(o.GRPC, o.WorkerTLS.Enabled(), true)
	if err != nil {
		return err
	}
	if !loopback && o.ArtifactBucket == "" {
		return fmt.Errorf("non-loopback gRPC requires Postgres and MinIO for the neural worker")
	}
	if o.WorkerTLS.Enabled() && (o.Python != "" || o.Traverser == "process") {
		return fmt.Errorf("gRPC mTLS requires --python '' and --traverser attach or inline")
	}
	if o.ShardRetries < 0 || o.ShardRetries > 10 || o.ShardSize > traverse.MaxShardRoots {
		return fmt.Errorf("invalid shard size or retry budget")
	}
	if o.TraverseRootWorkers < 0 || o.TraverseRootWorkers > traverse.MaxRootWorkers ||
		o.TraverseRolloutWorkers < 0 || o.TraverseRolloutWorkers > traverse.MaxRolloutWorkers ||
		o.Workers*o.inferenceSlotsPerShard() > traverse.MaxActiveRoots {
		return fmt.Errorf("root workers must be at most %d, rollout workers at most %d, and total inference slots at most %d",
			traverse.MaxRootWorkers, traverse.MaxRolloutWorkers, traverse.MaxActiveRoots)
	}
	if o.PrefixBank && (!o.DirectAdvantage || o.MatchedHandLeaf != cfr.MatchedChip ||
		o.PrefixWorkers < 1 || o.PrefixWorkers > traverse.MaxActiveRoots || o.Roots > PrefixBankRoots) ||
		!o.PrefixBank && o.PrefixWorkers != 0 {
		return fmt.Errorf("prefix bank requires direct Advantage Chip EV, at most %d roots per line and 1..%d prefix workers",
			PrefixBankRoots, traverse.MaxActiveRoots)
	}
	if o.PrefixThreeMaxQuotas && !o.PrefixBank ||
		o.PrefixThreeMaxExtra < 0 || o.PrefixThreeMaxExtra > PrefixBankMaxExtra ||
		o.PrefixThreeMaxExtra > 0 && !o.PrefixThreeMaxQuotas {
		return fmt.Errorf("--prefix-3max-quotas requires --prefix-bank; --prefix-3max-extra requires quotas and 0..%d prefixes per line", PrefixBankMaxExtra)
	}
	if o.PrefixPruneDense && (!o.PrefixBank || !o.PrefixThreeMaxQuotas || o.Roots != PrefixBankCompactTrees) {
		return fmt.Errorf("--prefix-prune-dense requires a 3-Max prefix bank with %d regret slots per line", PrefixBankCompactTrees)
	}
	if o.AdvantageThreeMaxReplay && (!o.DirectAdvantage || o.MatchedHandLeaf != cfr.MatchedChip ||
		!o.ExactBlindClock || o.TrainBatch < 16 || o.Reservoir < o.TrainBatch || o.AdvantageOpeningQuota != 0 ||
		o.AdvantageCurrentReplayCap != 0) {
		return fmt.Errorf("--advantage-3max-replay requires direct Advantage Chip EV, an exact clock, a batch of at least 16 within the reservoir, and no other replay overrides")
	}
	if o.AdvantageMicrobatches != 0 && (o.AdvantageMicrobatches != 2 || !(o.AdvantageThreeMaxReplay || o.AdvantageFitCoverage) ||
		o.TrainBatch != DirectAdvantageBatch || o.Reservoir < 2*DirectAdvantageBatch) {
		return fmt.Errorf("--advantage-microbatches=2 requires 3-Max replay or fit coverage and two full 128-row microbatches")
	}
	if o.AdvantageFitCoverage && (!o.DirectAdvantage || o.MatchedHandLeaf != cfr.MatchedChip || !o.ExactBlindClock ||
		o.AdvantageMicrobatches != 2 || o.Steps > o.Reservoir/(2*DirectAdvantageBatch) ||
		o.AdvantageThreeMaxReplay || o.AdvantageOpeningQuota != 0 || o.AdvantageCurrentReplayCap != 0) {
		return fmt.Errorf("--advantage-fit-coverage requires exact-clock direct Advantage Chip EV, room for the entire fit, and no other replay overrides")
	}
	if o.StructuredAdvantage && (!o.AdvantageFitCoverage || !o.StableAdvantageInference ||
		o.Width != 256 || o.Blocks != 6 || o.ArtifactBucket == "" || o.ChipParent == nil || o.Python == "") {
		return fmt.Errorf("--structured-advantage requires a durable local-worker Chip EV continuation with 256×6 and fit coverage")
	}
	if o.TreeWorkers < 0 || o.TreeWorkers > traverse.MaxActiveRoots || o.TreeWorkers > 0 && !o.PrefixBank ||
		o.TreeWorkersFrom < 0 || o.TreeWorkersFrom > o.Iterations || o.TreeWorkers == 0 && o.TreeWorkersFrom != 0 {
		return fmt.Errorf("parallel regret needs --prefix-bank, 0..%d tree workers, and a valid start generation", traverse.MaxActiveRoots)
	}
	if o.TraverseRolloutWorkers > 0 && o.Continuation != "rollout" {
		return fmt.Errorf("--traverse-rollout-workers requires --continuation rollout")
	}
	if !(o.TrainingOpponentShare >= 0 && o.TrainingOpponentShare <= 1) ||
		o.TrainingOpponentStart < 0 || o.TrainingOpponentStart > o.Iterations ||
		o.TrainingOpponentStart > 0 && o.TrainingOpponentShare == 0 ||
		o.TrainingOpponentShare > 0 && o.Continuation != "rollout" {
		return fmt.Errorf("training opponents require a seat share in [0,1] and a valid start generation")
	}
	if p := o.FrozenPrefix; p != nil && (!p.valid(o.Iterations) || o.ArtifactBucket == "" ||
		o.hasTrainingOpponents(p.Through)) {
		return fmt.Errorf("invalid frozen prefix or training opponents scheduled within it")
	}
	if o.AdvantageCurrentReplayCap < 0 || o.AdvantageCurrentReplayCap > 1<<40 ||
		o.AdvantageCurrentReplayCap > 0 && o.FrozenPrefix == nil {
		return fmt.Errorf("Advantage current replay cap is a frozen-fork option and must be in [0, 2^40]")
	}
	if o.LeagueSize != 0 {
		if o.LeagueSize < 2 || o.LeagueSize > maxLeagueSize || o.LeagueEvalSeeds <= 0 || o.LeagueEvalSeeds > 100000 ||
			o.LeagueReplay <= 0 || o.LeagueReplay > 10000 || !(o.LeagueCurrentShare >= 0 && o.LeagueCurrentShare <= 1) {
			return fmt.Errorf("invalid league settings: size 2–%d, positive budgets and current share in [0,1] required", maxLeagueSize)
		}
	}
	if err := o.validatePopulation(); err != nil {
		return err
	}
	if o.RiverSeeds < 0 || o.RiverSeeds > 4096 {
		return fmt.Errorf("--hu-search-seeds out of range")
	}
	if o.CrossoverSeeds < 0 || o.CrossoverSeeds > 100000 || (o.CrossoverSeeds > 0 && o.Iterations < 2) {
		return fmt.Errorf("--policy-crossover-seeds must be in 0..100000; enabling it requires two iterations")
	}
	if o.RiverSeeds > 0 {
		if _, err := river.New(o.riverConfig()); err != nil {
			return err
		}
	}
	if o.RiverAuditRoots < 0 {
		return fmt.Errorf("--hu-audit-roots out of range")
	}
	if o.RiverAuditRoots > 0 {
		if err := o.riverAuditConfig().Validate(); err != nil {
			return err
		}
	}
	return nil
}

func (o Options) policyShape() (width, blocks int) {
	width, blocks = o.Width, o.Blocks
	if o.PolicyWidth > 0 {
		width = o.PolicyWidth
	}
	if o.PolicyBlocks > 0 {
		blocks = o.PolicyBlocks
	}
	return
}

func (o Options) policyStepBudget() int {
	if o.PolicySteps > 0 {
		return o.PolicySteps
	}
	return o.Steps
}

// Long extensions may query all admitted Advantage snapshots during a
// Strategy stage. This is a local worker capacity, not a training setting.
func (o Options) localWorkerResident() int {
	if o.LocalWorkerResident > 0 {
		return o.LocalWorkerResident
	}
	base := max(4, o.LeagueSize+2)
	if o.PopulationSize != 0 {
		if o.DirectAdvantage {
			return max(base, 2*o.PopulationSize+1) // parents, fresh checkpoints and the optional arena rival
		}
		return max(base, 2*o.PopulationSize+4)
	}
	if o.FrozenPrefix == nil || !o.FrozenPrefix.Extension {
		return base
	}
	w, b := o.policyShape()
	if o.Width < 32 || o.Width > 512 || o.Blocks < 1 || o.Blocks > 12 || w < 32 || w > 512 || b < 1 || b > 12 {
		return base
	}
	const weightBudget = 192 << 20
	adv := policyArchitecture(o.Width, o.Blocks).Parameters * 4
	policy := policyArchitecture(w, b).Parameters * 4
	policySlots := o.LeagueSize + 2
	teachers := min(o.Iterations, max(0, weightBudget-policySlots*policy)/adv)
	return max(base, policySlots+teachers)
}

func (o Options) applyPolicyPlan(m *wire.Training) {
	if m.Head != "policy" {
		return
	}
	w, d := o.policyShape()
	m.Width, m.Blocks = int32(w), int32(d)
	m.Steps, m.PolicyLearningRate = int32(o.policyStepBudget()), o.PolicyLearningRate
}

func (o Options) rootWorkers() int { return max(1, o.TraverseRootWorkers) }

const maxBankedShardWorkers = 128
const maxBankedTreesPerShard = 64

// One credit per independent tree. Keep the immutable shard size and give
// each lease a bounded share of the global runtime budget.
func (o Options) bankedTreeSchedule(it int) (shards, treesPerShard int) {
	if !o.PrefixBank || o.TreeWorkers <= 0 || it < o.TreeWorkersFrom || o.ShardSize <= 0 {
		return o.Workers, 0
	}
	per := min(o.ShardSize, maxBankedTreesPerShard)
	shards = min(maxBankedShardWorkers, (o.TreeWorkers+per-1)/per)
	return shards, min(per, o.TreeWorkers/shards)
}

func (o Options) inferenceSlotsPerShard() int {
	n := min(o.ShardSize, o.rootWorkers()) + o.TraverseRolloutWorkers
	if o.boundedRegretReplay() {
		n = max(n, min(poker.ActionCount, o.rootWorkers()))
	}
	return n
}

func (o Options) batcherConfig() neural.Config {
	shards, trees := o.bankedTreeSchedule(o.Iterations)
	return neural.Config{BatchSize: o.InferenceBatch, QueueSize: max(o.InferenceBatch, o.Workers*o.inferenceSlotsPerShard(), o.PrefixWorkers, shards*trees),
		MaxWait: o.BatchWait, CacheBytes: o.CacheMiB << 20}
}

func (o Options) inferenceInterval() time.Duration {
	if o.InferenceTimeline {
		return 5 * time.Second
	}
	return 0
}

func (o Options) openingQuota(it int) int32 {
	if it < max(o.AdvantageOpeningStart, 1) {
		return 0
	}
	return int32(o.AdvantageOpeningQuota)
}

type run struct {
	options       Options
	rules         poker.Rules
	dir           string
	hub           *neural.Hub
	batcher       *neural.Batcher
	monitor       *Monitor
	budget        cfr.DatasetBudget
	traverser     *traverse.Server
	store         *ledger.Store
	history       []Generation
	artifacts     map[string]ledger.Artifact
	objects       *objectstore.Store
	datasetStages []DatasetStage
	matchedArena  *matchedArenaSource
}

type manifest struct {
	Schema       string      `json:"schema"`
	Options      Options     `json:"options"`
	Rules        poker.Rules `json:"rules"`
	Status       Status      `json:"status"`
	DatasetBytes int64       `json:"parquet_bytes"`
}

const wireLimit = 16 << 20

func Run(ctx context.Context, opt Options) (dir string, runErr error) {
	if opt.Resume == "" {
		if opt.MatchedHandLeaf != cfr.MatchedChip || !opt.DirectAdvantage ||
			opt.Continuation != "" && opt.Continuation != cfr.MatchedChip {
			return "", fmt.Errorf("new training runs require Chip EV with direct Advantage play")
		}
		opt.Continuation = cfr.MatchedChip
	}
	if opt.PrepareOnly && (opt.Resume != "" || opt.ChipParent == nil) {
		return "", fmt.Errorf("--prepare-only requires a new Chip EV continuation")
	}
	if opt.Traverser == "" {
		opt.Traverser = "process"
	}
	transport, err := opt.WorkerTLS.ServerOptions()
	if err != nil {
		return "", err
	}
	setup, err := setupRun(ctx, opt)
	if err != nil {
		return setup.dir, err
	}
	opt, dir = setup.options, setup.dir
	var savedState bool
	if setup.store != nil {
		defer func() {
			if !savedState {
				runErr = errors.Join(runErr, finishRunState(ctx, setup.store, runErr))
			}
			runErr = errors.Join(runErr, setup.store.Close())
		}()
	}
	if err := publishAPIReference(dir, opt, setup.store != nil); err != nil {
		return dir, err
	}
	hub := neural.NewHub()
	arena, err := prepareMatchedArena(ctx, opt, setup.rules)
	if err != nil {
		return dir, err
	}
	if setup.objects != nil {
		hub.SetCheckpointSource(func(ctx context.Context, ref string) (*wire.ArtifactLink, error) {
			if arena != nil && ref == arena.rival.GetPath() {
				return arena.objects.Download(ctx, ref)
			}
			return setup.objects.Download(ctx, ref)
		})
	}
	b := neural.NewBatcher(ctx, opt.batcherConfig(), hub.Infer)
	defer b.Close()
	m := NewMonitor(filepath.Base(dir), opt.Iterations, b)
	m.setArm(opt.MatchedHandLeaf)
	m.setChipParent(opt.ChipParent)
	m.view.DirectAdvantage = opt.DirectAdvantage
	if opt.MatchedHandLeaf == cfr.MatchedChip {
		m.coverage = newCoverageBook(dir, filepath.Base(dir), opt.ChipParent)
	}
	if opt.DirectAdvantage {
		m.decisions = &decisionBook{dir: dir, run: m.view.Run, parent: opt.ChipParent}
	}
	if opt.WorkerTLS.Enabled() {
		m.view.WorkerTransport = "mtls"
	}
	r := &run{options: opt, rules: setup.rules, dir: dir, hub: hub, batcher: b, monitor: m,
		store: setup.store, history: setup.history, artifacts: setup.artifacts, objects: setup.objects, matchedArena: arena}
	if r.objects != nil {
		m.SetArtifactStorage("minio")
	}
	if r.store != nil {
		m.SetLedger(opt.Resume != "", setup.created, len(setup.history))
		log.Printf("Postgres ledger: %s, %d completed generations", filepath.Base(dir), len(setup.history))
		for _, g := range setup.history {
			m.Add(g)
		}
	}
	treeShards, treesPerShard := opt.bankedTreeSchedule(opt.Iterations)
	if opt.Traverser != "inline" {
		r.traverser = traverse.NewBankedTreeServer(b, opt.rootWorkers(), opt.TraverseRolloutWorkers, treesPerShard, opt.TreeWorkersFrom)
	}
	m.SetTraverser(opt.Traverser, r.traverser)
	r.budget.Limit = int64(opt.DatasetMiB) << 20
	if err := r.budget.AccountExisting(setup.usedBytes); err != nil {
		return dir, err
	}

	if opt.PrepareOnly {
		m.Stage(opt.baseGeneration()+1, "prepared", "Chip EV continuation is ready to resume", "", 0, nil)
		if err := r.save(); err != nil {
			return dir, err
		}
		savedState = true // No workers or tasks were started; resume opens the ledger normally.
		return dir, nil
	}
	m.Stage(opt.baseGeneration()+len(setup.history), "worker", "Waiting for the neural worker", "", 0, nil)
	if err := r.save(); err != nil {
		return dir, err
	}
	listen := listenLocal
	if opt.WorkerTLS.Enabled() {
		listen = func(addr string) (net.Listener, error) { return net.Listen("tcp", addr) }
	}
	l, err := listen(opt.GRPC)
	if err != nil {
		return dir, err
	}
	defer l.Close()
	srv := grpc.NewServer(append(transport,
		grpc.MaxRecvMsgSize(wireLimit), grpc.MaxSendMsgSize(wireLimit),
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: 45 * time.Second, Timeout: 10 * time.Second}),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: 30 * time.Second}),
	)...)
	wire.RegisterNeuralServer(srv, hub)
	if r.traverser != nil {
		wire.RegisterTraverserServer(srv, r.traverser)
	}
	defer srv.Stop()
	go func() { _ = srv.Serve(l) }()
	if opt.HTTP != "" {
		h, err := listenLocal(opt.HTTP)
		if err != nil {
			return dir, err
		}
		server := &http.Server{Handler: m.HTTP(), ReadHeaderTimeout: 5 * time.Second}
		defer server.Close()
		log.Printf("dashboard: http://%s/", h.Addr())
		go func() { _ = server.Serve(h) }()
	}
	log.Printf("run: %s; neural gRPC: %s", dir, l.Addr())
	if opt.WorkerTLS.Enabled() {
		log.Printf("gRPC worker authentication: mTLS")
	}

	workerCtx, stop := context.WithCancel(ctx)
	var children sync.WaitGroup
	defer func() {
		stop()
		children.Wait()
	}()
	if opt.Traverser == "process" {
		bin, err := os.Executable()
		if err != nil {
			m.Finish(err)
			return dir, errors.Join(err, r.save())
		}
		children.Go(func() { superviseTraverser(workerCtx, bin, l.Addr().String(), max(opt.Workers, treeShards)) })
	}
	proc := make(chan error, 1)
	if opt.Python != "" {
		cmd := neuralCommand(workerCtx, opt.Python, "-m", "neural_agent.worker", "--address", l.Addr().String(),
			"--device", opt.Device, "--threads", fmt.Sprint(opt.TorchThreads), "--resident", fmt.Sprint(opt.localWorkerResident()))
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Start(); err != nil {
			m.Finish(err)
			return dir, errors.Join(err, r.save())
		}
		children.Go(func() { proc <- cmd.Wait() })
	}
	readyCtx, cancel := context.WithTimeout(ctx, 45*time.Second)
	devices := make(chan string, 1)
	go func() {
		dev, _ := hub.Wait(readyCtx)
		devices <- dev
	}()
	select {
	case dev := <-devices:
		if dev == "" {
			err = fmt.Errorf("neural worker not ready: %w", readyCtx.Err())
		} else {
			log.Printf("worker: %s", dev)
			m.Device(dev)
		}
	case workerErr := <-proc:
		err = fmt.Errorf("neural worker exited before connecting: %v", workerErr)
	}
	cancel()
	if err == nil {
		err = r.execute(ctx)
	}
	m.Finish(err)
	err = errors.Join(err, r.save())
	if r.store != nil {
		savedState = true
		if stateErr := finishRunState(ctx, r.store, err); stateErr != nil {
			err = errors.Join(err, stateErr)
			m.Finish(err)
			err = errors.Join(err, r.save())
		}
	}
	stop()
	children.Wait()
	if opt.Stay && opt.HTTP != "" && ctx.Err() == nil {
		log.Printf("run finished; dashboard remains available until Ctrl-C")
		<-ctx.Done()
	}
	return dir, err
}

func finishRunState(ctx context.Context, store *ledger.Store, err error) error {
	state, msg := "complete", ""
	if err != nil {
		state, msg = "failed", err.Error()
	}
	return store.SetState(context.WithoutCancel(ctx), state, msg)
}

func listenLocal(addr string) (net.Listener, error) {
	l, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	if !l.Addr().(*net.TCPAddr).IP.IsLoopback() {
		l.Close()
		return nil, fmt.Errorf("only loopback addresses supported in local mode")
	}
	return l, nil
}

func (r *run) execute(ctx context.Context) error {
	if r.options.PopulationSize != 0 {
		return r.executePopulation(ctx)
	}
	opt := r.options
	incumbent := cfr.Agent(cfr.Random)
	previous := cfr.Agent(cfr.Random)
	snapshots := []teacherPlan{{weight: 1}}
	lineups := cfr.Baselines()
	var regretMemory [][]string
	var currentModel, incumbentModel, previousModel *wire.Model
	registry := LeagueRegistry{Capacity: opt.LeagueSize}
	addReplay := func(shards []string) {
		regretMemory = append(regretMemory, shards)
		if opt.LeagueSize > 0 && len(regretMemory) > opt.LeagueReplay {
			regretMemory = regretMemory[len(regretMemory)-opt.LeagueReplay:]
		}
	}
	for _, g := range r.history {
		addReplay(g.RegretShards)
		if g.admitsTeacher() {
			currentModel = g.Advantage.Model
			snapshots = append(snapshots, teacherPlan{model: currentModel, weight: g.Iteration + 1})
		}
		candidate := cfr.Network(r.batcher, g.Policy.Model)
		if g.Promoted {
			incumbent, incumbentModel = candidate, g.Policy.Model
		}
		if g.League != nil {
			member, err := leagueMember(g.Iteration, g.Policy.Model, g.Results)
			if err != nil {
				return err
			}
			registry = registry.next(member, incumbentModel.GetId())
		}
		previous, previousModel = candidate, g.Policy.Model
	}
	if len(r.history) > 0 {
		// SQL is authoritative; these local indexes may not have been
		// written before an API crash just after publishing a generation.
		if err := r.writeSelectionFiles(incumbentModel, registry); err != nil {
			return err
		}
	}
	for it := len(r.history) + 1; it <= opt.Iterations; it++ {
		r.datasetStages = nil
		g := Generation{Iteration: it, Continuation: "rollout"}
		var roster leagueRoster
		var traverseDraws, distillDraws leagueDraws
		if opt.LeagueSize > 0 {
			roster = r.roster(registry)
			g.League = &LeagueReport{Before: roster.members, CurrentID: checkpointName(currentModel),
				BaselineID: checkpointName(previousModel)}
		}
		var extra *trainingOpponentDraws
		if opt.hasTrainingOpponents(it) {
			extra = &trainingOpponentDraws{share: opt.TrainingOpponentShare}
		}
		regrets, err := r.shards(ctx, it, "traverse", "regret", opt.Roots, datasetPlan{
			trainingOpponents: extra, root: func(i int) rootPlan {
				key := poker.Seed(opt.Seed, 100, uint64(it), uint64(i))
				seat := i % poker.Seats
				table := uniformTable(currentModel)
				if g.League != nil {
					table = roster.table(key, seat, currentModel, &traverseDraws)
				}
				return rootPlan{key, seat, table}
			},
		})
		if err != nil {
			return err
		}
		if extra != nil {
			g.TrainingOpponents = extra.report()
			log.Printf("training opponents %d: %d/%d roots, %d replaced seats", it, g.TrainingOpponents.Roots, opt.Roots,
				g.TrainingOpponents.Seats)
		}
		addReplay(regrets)
		if g.League != nil {
			g.League.RegretWindow = len(regretMemory)
			g.League.TraverseDraws = roster.summarize(&traverseDraws)
			log.Printf("league %d: %d archived opponents, %d training compositions", it,
				len(roster.members), len(g.League.TraverseDraws))
		}
		adv, err := r.train(ctx, it, "advantage", "", slices.Concat(regretMemory...))
		if err != nil {
			return err
		}
		proposed := append(snapshots, teacherPlan{model: adv.Model, weight: it + 1})
		if method, baseline := opt.teacherGateReference(it, incumbentModel.GetId(), snapshots); method != "" {
			g.TeacherGate, err = r.teacherGate(ctx, it, proposed, method, baseline, incumbent)
			if err != nil {
				return err
			}
		}
		if g.admitsTeacher() {
			currentModel = adv.Model
			snapshots = proposed
		}
		if it == 1 && opt.ProbeRoots > 0 {
			if err := r.probe(ctx, adv.Model); err != nil {
				return err
			}
		}
		strategies, err := r.shards(ctx, it, "average", "strategy", opt.StrategyRoots,
			r.strategyPlan(it, strategyTrainDomain, currentModel, snapshots, roster, &distillDraws))
		if err != nil {
			return err
		}
		if g.League != nil && len(roster.members) > 0 {
			g.League.DistillID = currentModel.Id
			g.League.DistillDraws = roster.summarize(&distillDraws)
		}
		policy, err := r.train(ctx, it, "policy", "", strategies)
		if err != nil {
			return err
		}
		candidate := cfr.Network(r.batcher, policy.Model)
		g.Advantage, g.Policy, g.RegretShards, g.StrategyShards = adv, policy, regrets, strategies
		g.DatasetStages = r.datasetStages
		if opt.PolicyValidationRoots > 0 {
			g.PolicyValidation, err = r.validatePolicy(ctx, it, currentModel, snapshots, roster, policy.Model)
			if err != nil {
				return err
			}
		}
		for i, lineup := range lineups {
			var counts cfr.Counters
			r.monitor.Stage(it, "evaluate", lineup.Name, "seed blocks", opt.EvalSeeds, &counts)
			// Held-out tournament seeds are independent of training.
			key := poker.Seed(opt.Seed, 701, uint64(i))
			score, err := cfr.Evaluate(ctx, r.rules, key, opt.EvalSeeds, opt.Workers, &counts, candidate, incumbent, lineup)
			if err != nil {
				return err
			}
			g.Results = append(g.Results, score)
			log.Printf("arena %s: %.1f%% vs %.1f%% (%+0.1f pp, %d games/side)", score.Lineup,
				score.WinPct, score.BaseWinPct, score.DeltaPct, score.GamesPerSide)
		}
		if g.League != nil {
			g.League.Matches, err = r.leagueArena(ctx, it, roster, candidate, previous)
			if err != nil {
				return err
			}
		}
		if opt.CrossoverSeeds > 0 && previousModel != nil {
			g.Crossover, err = r.crossover(ctx, it, policy.Model, previousModel, strategies, lineups)
			if err != nil {
				return err
			}
		}
		if opt.RiverSeeds > 0 {
			g.River, err = r.riverArena(ctx, it, candidate)
			if err != nil {
				return err
			}
		}
		if opt.RiverAuditRoots > 0 {
			g.RiverAudit, err = r.riverAudit(ctx, it, candidate)
			if err != nil {
				return err
			}
		}
		r.monitor.Stage(it, "selection", "Comparing paired tournament results", "", 0, nil)
		if promotion(g.Results) {
			incumbent = candidate
			incumbentModel = policy.Model
			g.Promoted = true
		}
		if g.League != nil {
			member, err := leagueMember(it, policy.Model, g.Results)
			if err != nil {
				return err
			}
			registry = registry.next(member, incumbentModel.GetId())
			g.League.After = slices.Clone(registry.Active)
		}
		previous, previousModel = candidate, policy.Model
		if err := r.publishGeneration(ctx, g); err != nil {
			return err
		}
		if err := r.writeSelectionFiles(incumbentModel, registry); err != nil {
			return err
		}
		r.monitor.Add(g)
		if err := r.save(); err != nil {
			return err
		}
	}
	return nil
}

func (r *run) writeSelectionFiles(incumbent *wire.Model, registry LeagueRegistry) error {
	if incumbent != nil {
		if err := writeJSON(filepath.Join(r.dir, "incumbent.json"), incumbent); err != nil {
			return err
		}
	}
	if registry.Iteration > 0 {
		return r.saveLeague(registry)
	}
	return nil
}

func promotion(scores []cfr.Score) bool {
	hasGain := false
	for _, s := range scores {
		if s.Seeds < 100 || s.IntervalPct == nil {
			return false
		}
		lo := (*s.IntervalPct)[0]
		if s.HeadsUp {
			if lo < -5 {
				return false
			}
		} else {
			if lo < 0 {
				return false
			}
			hasGain = hasGain || lo > 0
		}
	}
	return hasGain
}

func (r *run) train(ctx context.Context, it int, head, profileID string, shards []string) (*wire.Trained, error) {
	return r.fit(ctx, it, head, head, profileID, shards, nil)
}

func (r *run) fit(ctx context.Context, it int, label, head, profileID string, shards []string, init *wire.PolicyInit) (*wire.Trained, error) {
	return r.fitSeed(ctx, it, label, head, profileID, shards, init, poker.Seed(r.options.Seed, 130, uint64(it)))
}

func (r *run) fitSeed(ctx context.Context, it int, label, head, profileID string, shards []string, init *wire.PolicyInit, seed uint64) (*wire.Trained, error) {
	return r.fitSeedFrom(ctx, it, label, head, profileID, shards, init, nil, seed)
}

func (r *run) fitSeedFrom(ctx context.Context, it int, label, head, profileID string, shards []string,
	init *wire.PolicyInit, parent *wire.Model, seed uint64,
) (*wire.Trained, error) {
	opt := r.options
	m := &wire.Training{Head: head, Shards: shards, ExactBlindClock: opt.ExactBlindClock,
		Seed: seed, Steps: int32(opt.Steps), BatchSize: int32(opt.TrainBatch),
		ReservoirSize: int32(opt.Reservoir), Width: int32(opt.Width), Blocks: int32(opt.Blocks), ProfileId: profileID,
		CheckpointEvery: int32(opt.OptimizerEvery), PolicyInit: init, LineageParent: parent}
	opt.applyPolicyPlan(m)
	m.Steps = opt.fitSteps(m.Steps, it)
	r.monitor.Stage(it, "train", label, "steps", int(m.Steps), nil)
	if head == "advantage" {
		m.StableAdvantageInference = opt.StableAdvantageInference
		m.AdvantageOpeningQuota = opt.openingQuota(it)
		m.Advantage_3MaxReplay = opt.AdvantageThreeMaxReplay
		m.AdvantageFitCoverage = opt.AdvantageFitCoverage
		m.AdvantageMicrobatches = int32(opt.AdvantageMicrobatches)
		var err error
		if opt.StructuredAdvantage {
			m.Architecture, m.Ffn = structuredAdvantageArchitecture, 1536
			m.RulesJson, err = json.Marshal(r.rules)
			if err != nil {
				return nil, err
			}
		}
		m.AdvantageReplayCap, err = opt.advantageReplayPlan(it, r.datasetStages)
		if err != nil {
			return nil, err
		}
	}
	_, result, err := artifactTask(ctx, r, fmt.Sprintf("%s-%04d", label, it), "train", ".pt", m,
		func() *wire.Trained { return &wire.Trained{} },
		func(target taskTarget) (*wire.Trained, error) {
			// Output depends on the attempt, not on the immutable plan hash.
			m.Output = target.ref
			if r.objects != nil {
				index, err := r.objects.Index(ctx, target.stage, shards)
				if err != nil {
					return nil, err
				}
				m.Shards = nil
				m.DatasetIndex, m.UploadUrl = index, target.stage.PutURL
			}
			var checkpoint func(*wire.TrainingCheckpoint) error
			if tracker := target.optimizer; tracker != nil {
				if err := tracker.configure(ctx, m); err != nil {
					return nil, err
				}
				checkpoint = func(cp *wire.TrainingCheckpoint) error { return tracker.commit(ctx, cp) }
			}
			if init != nil && r.objects != nil && m.ResumeStep == 0 {
				link, err := r.objects.Download(ctx, init.Base.Path)
				if err != nil {
					return nil, err
				}
				m.PolicyInit.BaseLink = link
				if init.Donor != nil {
					link, err = r.objects.Download(ctx, init.Donor.Path)
					if err != nil {
						return nil, err
					}
					m.PolicyInit.DonorLink = link
				}
			}
			if parent != nil && r.objects != nil && m.ResumeStep == 0 {
				link, err := r.objects.Download(ctx, parent.Path)
				if err != nil {
					return nil, err
				}
				m.LineageParentLink = link
			}
			log.Printf("train %s %d started", label, it)
			trained, err := r.hub.Train(ctx, m, func(p *wire.Progress) {
				r.monitor.Loss(label, head, p)
				if p.GetStep() == 1 {
					log.Printf("train %s %d: first optimizer step confirmed by worker", label, it)
				}
			}, checkpoint)
			if err == nil && target.optimizer != nil && (target.optimizer.latest.Step != m.Steps ||
				trained.GetResumedFromStep() != m.ResumeStep) {
				return nil, fmt.Errorf("worker did not confirm the expected optimizer state")
			}
			if err == nil && init != nil && !trained.GetPolicyInitialized() {
				return nil, fmt.Errorf("worker did not confirm warm-start Policy initialization; update the worker")
			}
			if err == nil && !validOpeningReceipt(trained, m.AdvantageOpeningQuota) {
				return nil, fmt.Errorf("worker did not confirm the configured Advantage opening quota")
			}
			if err == nil && !confirmReplayCap(trained, m.AdvantageReplayCap) {
				return nil, fmt.Errorf("worker did not confirm the configured Advantage replay cap")
			}
			if err == nil && !validAdvantageReplay(trained, m.Advantage_3MaxReplay, m.AdvantageFitCoverage, m.Steps, m.BatchSize, m.AdvantageMicrobatches) {
				return nil, fmt.Errorf("invalid worker receipt for Advantage replay")
			}
			if err == nil && trained.GetModel().GetArchitecture() != m.Architecture {
				return nil, fmt.Errorf("worker returned a checkpoint with the wrong architecture")
			}
			return trained, err
		})
	if err == nil {
		if result.GetModel().GetArchitecture() != m.Architecture {
			return nil, fmt.Errorf("committed checkpoint has the wrong architecture")
		}
		if !confirmReplayCap(result, m.AdvantageReplayCap) {
			return nil, fmt.Errorf("worker did not confirm the configured Advantage replay cap")
		}
		if !validAdvantageReplay(result, m.Advantage_3MaxReplay, m.AdvantageFitCoverage, m.Steps, m.BatchSize, m.AdvantageMicrobatches) {
			return nil, fmt.Errorf("invalid committed receipt for Advantage replay")
		}
		log.Printf("%s %d: %d/%d examples, loss %.5f, checkpoint %s", label, it, result.Examples, result.Seen, result.Loss, result.Model.Id[:12])
		if coverage := result.GetFitCoverage(); coverage != nil {
			log.Printf("%s %d fit coverage: %d unique sampled / %d pool; %d priority rows; plan %s",
				label, it, coverage.SampledRows, coverage.UniquePool, coverage.PriorityRows, coverage.SelectionSha256[:12])
		}
		if m := result.GetCudaMemory(); m != nil {
			log.Printf("%s %d CUDA peak: %.1f MiB allocated / %.1f MiB reserved", label, it,
				float64(m.PeakAllocatedBytes)/(1<<20), float64(m.PeakReservedBytes)/(1<<20))
		}
	}
	return result, err
}

func (o Options) fitSteps(steps int32, generation int) int32 {
	if o.MatchedWarmup && generation <= 5 {
		return max(1, steps/2)
	}
	return steps
}

func validThreeMaxReplay(t *wire.Trained, enabled bool, steps, batch, microbatches int32) bool {
	r := t.GetThreeMaxReplay()
	if t.GetAdvantageMicrobatches() != microbatches || microbatches != 0 && (!enabled || microbatches != 2 || batch != DirectAdvantageBatch) {
		return false
	}
	if !enabled {
		return r == nil
	}
	const strata = 16
	unique, examples := r.GetUniqueObservations(), t.GetExamples()
	if steps <= 0 || batch < 16 || unique < 1 || unique > examples || len(r.GetPool()) != strata ||
		len(r.GetDraws()) != strata || len(r.GetBonus()) != strata {
		return false
	}
	micro := int64(max(1, microbatches))
	microSize := min(int64(batch), unique)
	batchSize := microSize * micro
	if batchSize > unique {
		return false
	}
	n := int64(steps)
	total := batchSize * n
	if r.SampledRows != total {
		return false
	}
	formats := r.GetSampledByFormatStreet()
	if microbatches == 2 {
		left := total
		if len(formats) != 8 {
			return false
		}
		for _, count := range formats {
			if count < 0 || count > left {
				return false
			}
			left -= count
		}
		if left != 0 {
			return false
		}
	} else if len(formats) != 0 {
		return false
	}
	remainingPool, remainingDraws, remainingBonus := examples, total, (microSize/16)*micro*n
	for i, p := range r.Pool {
		d, b := r.Draws[i], r.Bonus[i]
		if p < 0 || p > remainingPool || d < 0 || d > min(remainingDraws, min(batchSize, p)*n) ||
			b < 0 || b > min(d, 2*micro*n, remainingBonus) {
			return false
		}
		remainingPool, remainingDraws, remainingBonus = remainingPool-p, remainingDraws-d, remainingBonus-b
	}
	return true
}

func validOpeningReceipt(t *wire.Trained, quota int32) bool {
	pool := t.GetAdvantageOpeningPool()
	return t != nil && t.GetAdvantageOpeningQuota() == quota && pool >= 0 &&
		pool <= t.GetExamples() && (quota > 0 || pool == 0)
}

func (r *run) probe(ctx context.Context, model *wire.Model) error {
	opt := r.options
	root := func(i int) uint64 { return poker.Seed(opt.Seed, 1000, uint64(i)) }
	ob, err := cfr.Observation(poker.New(r.rules, root(0)))
	if err != nil {
		return err
	}
	if _, err = r.hub.Infer(ctx, model, [][]byte{ob}); err != nil {
		return err
	}
	var first Probe
	for _, cache := range []bool{false, true} {
		var counts cfr.Counters
		r.monitor.Stage(1, "probe", fmt.Sprintf("Identical seeds, cache=%v", cache), "roots", opt.ProbeRoots, &counts)
		cfg := opt.batcherConfig()
		if !cache {
			cfg.CacheBytes = 0
		}
		b := neural.NewBatcher(ctx, cfg, r.hub.Infer)
		a := cfr.Network(b, model)
		winners := make([]int, opt.ProbeRoots)
		t0 := time.Now()
		err := cfr.Parallel(ctx, opt.ProbeRoots, opt.Workers, func(ctx context.Context, i int) error {
			s, err := cfr.Play(ctx, poker.New(r.rules, root(i)), cfr.Table{a, a, a}, poker.Seed(root(i), 7), &counts)
			winners[i] = s.Winner()
			counts.Roots.Add(1)
			return err
		})
		d := time.Since(t0).Seconds()
		b.Close()
		if err != nil {
			return err
		}
		p := Probe{Cache: cache, Seconds: d, Nodes: counts.Nodes.Load(), Inference: b.Stats()}
		p.NodesPerSec = float64(p.Nodes) / max(0.001, d)
		for _, seat := range winners {
			p.Wins[seat]++
		}
		r.monitor.AddProbe(p)
		log.Printf("probe cache=%t: %.0f nodes/s, %d neural queries, %d hits, %d joins", cache, p.NodesPerSec,
			p.Inference.Queries, p.Inference.Hits, p.Inference.Coalesced)
		if !cache {
			first = p
		} else if p.Nodes != first.Nodes || p.Wins != first.Wins {
			log.Printf("probe changed trajectories: check numerical sensitivity to batch shape")
		}
	}
	return nil
}

func (r *run) save() error {
	return writeJSON(filepath.Join(r.dir, "manifest.json"),
		manifest{Schema: r.rules.ObservationSchema(), Options: r.options, Rules: r.rules,
			Status: r.monitor.Snapshot(), DatasetBytes: r.budget.Used()})
}
