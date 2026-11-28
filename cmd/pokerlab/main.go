package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/lab"
	"pokerlab/internal/poker"
	"pokerlab/internal/traverse"
	"pokerlab/internal/workertls"
)

func main() {
	log.SetFlags(log.Ltime)
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: pokerlab run [flags] | pokerlab fork-run [flags] | pokerlab arena [flags] | pokerlab audit-policy [flags] | pokerlab audit-policy-scale [flags] | pokerlab audit-advantage-scale [flags] | pokerlab audit-policy-tune [flags] | pokerlab audit-policy-transfer [flags] | pokerlab audit-population-breeding [flags] | pokerlab audit-population-holdout [flags] | pokerlab audit-population-gates [flags] | pokerlab audit-decisions [flags] | pokerlab audit-search [flags] | pokerlab audit-leaf-value [flags] | pokerlab forecast-river [flags] | pokerlab bench-regret [flags] | pokerlab bench-strategy [flags] | pokerlab traverser [flags]")
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	var err error
	switch os.Args[1] {
	case "run":
		err = run(ctx, os.Args[2:])
	case "monitor":
		err = serveArchiveMonitor(ctx, os.Args[2:])
	case "fork-run":
		err = forkRun(ctx, os.Args[2:])
	case "arena":
		err = arena(ctx, os.Args[2:])
	case "audit-policy":
		err = auditPolicy(ctx, os.Args[2:])
	case "audit-policy-scale":
		err = auditPolicyScale(ctx, os.Args[2:])
	case "audit-advantage-scale":
		err = auditAdvantageScale(ctx, os.Args[2:])
	case "audit-policy-tune":
		err = auditPolicyTune(ctx, os.Args[2:])
	case "audit-policy-transfer":
		err = auditPolicyTransfer(ctx, os.Args[2:])
	case "audit-population-breeding":
		err = auditPopulationBreeding(ctx, os.Args[2:])
	case "audit-population-holdout":
		err = auditPopulationHoldout(ctx, os.Args[2:])
	case "audit-population-gates":
		err = auditPopulationGates(ctx, os.Args[2:])
	case "audit-population-labels":
		err = auditPopulationLabels(ctx, os.Args[2:])
	case "audit-cohort-stability":
		err = auditCohortStability(ctx, os.Args[2:])
	case "audit-cohort-holdout":
		err = auditFixedHoldout(ctx, os.Args[2:])
	case "audit-decisions":
		err = auditDecisions(ctx, os.Args[2:])
	case "audit-cohort-length":
		err = auditTournamentLength(ctx, os.Args[2:])
	case "audit-cohort-replay":
		err = auditCohortReplay(ctx, os.Args[2:])
	case "audit-cohort-prefix":
		err = auditCohortPrefix(ctx, os.Args[2:])
	case "audit-search":
		err = auditSearch(ctx, os.Args[2:])
	case "audit-leaf-value":
		err = auditLeafValue(ctx, os.Args[2:])
	case "forecast-river":
		err = forecastRiver(ctx, os.Args[2:])
	case "bench-regret":
		err = benchRegret(ctx, os.Args[2:])
	case "bench-strategy":
		err = benchStrategy(ctx, os.Args[2:])
	case "traverser":
		f := flag.NewFlagSet("traverser", flag.ExitOnError)
		address := f.String("address", "127.0.0.1:8786", "API gRPC listener")
		slots := f.Int("slots", 16, "concurrent shard streams")
		var tls workertls.Files
		workerTLSFlags(f, &tls, "traverser")
		_ = f.Parse(os.Args[2:])
		err = traverse.Worker(ctx, *address, *slots, tls)
	default:
		err = fmt.Errorf("unknown command %q; use run, fork-run, arena, audit-policy, audit-policy-scale, audit-advantage-scale, audit-policy-tune, audit-policy-transfer, audit-population-breeding, audit-population-holdout, audit-population-gates, audit-population-labels, audit-cohort-stability, audit-cohort-holdout, audit-cohort-replay, audit-cohort-prefix, audit-decisions, audit-search, audit-leaf-value, forecast-river, bench-regret, bench-strategy or traverser", os.Args[1])
	}
	if err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, args []string) error {
	var opt lab.Options
	var matchedArena lab.MatchedArenaOptions
	var warm lab.MatchedWarmStart
	f := flag.NewFlagSet("run", flag.ExitOnError)
	f.StringVar(&opt.Directory, "out", "runs", "parent directory for local run artifacts")
	f.StringVar(&opt.Resume, "resume", "", "resume a PostgreSQL run ID from its committed tasks")
	f.StringVar(&opt.Rules, "rules", "config/spin3x4.json", "versioned tournament rules profile")
	f.StringVar(&opt.Python, "python", ".venv/bin/python", "worker Python; empty to attach manually")
	f.StringVar(&opt.Device, "device", "auto", "PyTorch device: auto, cpu or cuda")
	f.IntVar(&opt.LocalWorkerResident, "resident-checkpoints", 0, "local worker's model cache capacity, 0 chooses automatically; not part of the training recipe")
	f.StringVar(&opt.HTTP, "http", "127.0.0.1:8787", "loopback dashboard address; empty disables")
	f.StringVar(&opt.GRPC, "grpc", "127.0.0.1:0", "worker broker address; non-loopback requires mTLS and MinIO")
	workerTLSFlags(f, &opt.WorkerTLS, "API")
	f.StringVar(&opt.Traverser, "traverser", "process", "dataset traverser: process, attach or inline")
	f.IntVar(&opt.ShardRetries, "shard-retries", 2, "retries for a disconnected traversal lease")
	f.IntVar(&opt.Iterations, "iterations", 1, "CFR training iterations")
	f.IntVar(&opt.Roots, "roots", 128, "sampled regret roots per iteration")
	f.IntVar(&opt.StrategyRoots, "strategy-roots", 128, "sampled strategy tournaments per iteration")
	f.IntVar(&opt.PolicyValidationRoots, "policy-validation-roots", 0, "held-out teacher tournaments per iteration; zero disables")
	f.IntVar(&opt.TeacherGateSeeds, "teacher-gate-seeds", 0, "independent paired seed blocks for testing new teacher mixtures against the incumbent; zero disables")
	f.BoolVar(&opt.TeacherGatePrior, "teacher-gate-prior", false, "from generation 2, compare the proposed mixture to the prior mixture even without an incumbent")
	f.IntVar(&opt.BatchProfileRoots, "batch-profile-roots", 0, "record this many final holdout tournaments for a fixed inference replay")
	f.IntVar(&opt.EvalSeeds, "eval-seeds", 16, "paired seed blocks per arena lineup")
	f.IntVar(&opt.MonitorSampleRoots, "monitor-sample-roots", 0, "read-only held-out telemetry roots per line; 0 disables Policy/Advantage probes")
	f.IntVar(&opt.ProbeRoots, "probe-roots", 0, "run an optional cache on/off comparison after first update")
	f.StringVar(&opt.Continuation, "continuation", "rollout", "tournament continuation: rollout or experimental value")
	f.IntVar(&opt.ValueRoots, "value-roots", 256, "self-play tournaments for each fitted Value head")
	f.IntVar(&opt.ValueValidationRoots, "value-validation-roots", 128, "independent self-play tournaments for Value scoring")
	f.IntVar(&opt.ValueProbeRoots, "value-probe-roots", 0, "paired cutoff comparison roots; positive enables Value even in rollout mode")
	f.IntVar(&opt.ValueStartIteration, "value-start-iteration", 1, "first iteration to fit/probe/use Value; use 2 to skip the cheap uniform profile")
	f.IntVar(&opt.LeagueSize, "league-size", 0, "active frozen Policy snapshots (2–5); 0 keeps ordinary self-play")
	f.IntVar(&opt.LeagueEvalSeeds, "league-eval-seeds", 16, "paired arena seed blocks per archived opponent pair")
	f.IntVar(&opt.LeagueReplay, "league-replay", 3, "recent regret iterations to retain in league training")
	f.IntVar(&opt.PopulationSize, "population-size", 0, "synchronous population of 2–5 learners (0 uses the existing single-learner pipeline)")
	f.IntVar(&opt.PopulationReplay, "population-replay", 3, "recent regret generations to keep per population lineage")
	f.BoolVar(&opt.PopulationValues, "population-shadow-values", false, "fit separate, profile-pinned population Value heads without using them in traversal")
	f.BoolVar(&opt.PopulationSoloTeacher, "population-solo-teacher", false, "arena-select one lineage Advantage for Strategy labels, preserving the behavior snapshot draw")
	f.BoolVar(&opt.PopulationFixedLines, "population-fixed-lines", false, "keep every population slot and continue its whole triple without selection or breeding")
	f.BoolVar(&opt.PopulationLateCoverage, "population-late-coverage", false, "reserve regret roots for legal, preassigned late 3-max and HU starts")
	f.BoolVar(&opt.PopulationAveragePolicy, "population-average-policy", false, "distill the reach-weighted mixture of own Advantage snapshots")
	f.BoolVar(&opt.ExactBlindClock, "exact-blind-clock", false, "use obs-v2 with a lossless public blind timer in a new fixed cohort")
	f.BoolVar(&opt.StableAdvantageInference, "stable-advantage-inference", false, "use the training encoder path for new fixed-cohort Advantage checkpoints")
	f.BoolVar(&opt.CommonRolloutRNG, "common-rollout-rng", false, "couple action draws across continuation rollouts of a fixed-cohort regret root")
	f.BoolVar(&opt.FullTournamentRegret, "full-tournament-regret", false, "experimental whole-tournament tree; use =false for legacy rollout controls")
	f.BoolVar(&opt.HandChipRegret, "hand-chip-regret", false, "default for new fixed cohorts: settle the target hand for chip EV")
	f.StringVar(&opt.MatchedHandLeaf, "matched-hand-leaf", "", "matched hand-tree experiment: chip, rollout, or value")
	f.StringVar(&warm.Run, "matched-warm-start-run", "", "warm rollout fork from a finished matched Chip EV run (weights only)")
	f.IntVar(&warm.Generation, "matched-warm-start-generation", 0, "latest committed source generation to pin")
	f.StringVar(&matchedArena.RivalManifest, "matched-arena-rival-manifest", "", "pinned independent rival manifest; enables G2/G4/G8 raw arena receipts")
	f.StringVar(&matchedArena.RivalSHA, "matched-arena-rival-sha256", "", "pinned independent Policy digest for matched milestones")
	f.IntVar(&matchedArena.RivalIteration, "matched-arena-rival-iteration", 2, "rival Policy generation")
	f.IntVar(&matchedArena.Workers, "matched-arena-workers", 96, "bounded concurrent seed blocks on matched milestones")
	f.Uint64Var(&matchedArena.Seed, "matched-arena-seed", 1234243859744999839, "independent arena master seed")
	f.IntVar(&opt.FullRegretMaxHands, "full-regret-max-hands", 0, "full-tree depth guard; default 512 at new fixed runs")
	f.IntVar(&opt.FullRegretMaxActions, "full-regret-max-actions", 0, "full-tree actions-per-path guard; default 2048 at new fixed runs")
	f.BoolVar(&opt.ArchiveExpiredRegret, "archive-expired-regret", false, "keep historical regret payloads for audit without using them in the two-generation replay")
	f.IntVar(&opt.PopulationValueSteps, "population-value-steps", 0, "shadow Value AdamW steps for fixed lines; zero inherits --steps")
	f.IntVar(&opt.CrossoverSeeds, "policy-crossover-seeds", 0, "paired seed blocks for optional weight crossover vs warm-start control")
	f.Float64Var(&opt.LeagueCurrentShare, "league-current-share", 0.25, "probability of drawing the current model per opponent seat")
	f.Float64Var(&opt.TrainingOpponentShare, "training-opponent-share", 0, "per-opponent chance of a distinct scripted style in regret rollouts only")
	f.IntVar(&opt.TrainingOpponentStart, "training-opponent-start", 0, "first generation with scripted training opponents; zero selects 1")
	f.IntVar(&opt.RiverSeeds, "hu-search-seeds", 0, "paired seeded HU river starts in the sandbox; 0 disables search A/B")
	f.IntVar(&opt.RiverIterations, "hu-search-iterations", 24, "CFR+ passes per public river resolve")
	f.IntVar(&opt.RiverNodes, "hu-search-nodes", 256, "river tree node cap; larger trees fall back to Policy")
	f.IntVar(&opt.RiverLikelihood, "hu-search-likelihood-rows", 16000, "max blueprint hand-action likelihood rows per resolve")
	f.Float64Var(&opt.RiverBlend, "hu-search-blend", 0.5, "weight of the resolved river strategy against the blueprint")
	f.IntVar(&opt.RiverAuditRoots, "hu-audit-roots", 0, "independent HU hands to audit, with policies playing the whole prefix")
	f.IntVar(&opt.RiverAuditReplays, "hu-audit-replays", 24, "fresh continuation rollouts per settled nonterminal river")
	f.IntVar(&opt.Workers, "workers", 16, "concurrent traversal shards or arena seed blocks")
	f.IntVar(&opt.TraverseRootWorkers, "traverse-root-workers", 1, "concurrent root goroutines inside each traversal shard")
	f.IntVar(&opt.TraverseRolloutWorkers, "traverse-rollout-workers", 0, "extra goroutines for independent regret rollouts per shard")
	f.IntVar(&opt.ShardSize, "shard-size", 8, "roots per atomic Parquet shard")
	f.IntVar(&opt.InferenceBatch, "inference-batch", 128, "max observations in a neural request window")
	f.DurationVar(&opt.BatchWait, "batch-wait", 2*time.Millisecond, "max time to collect a request window")
	f.BoolVar(&opt.InferenceTimeline, "inference-timeline", false, "record 5-second inference statistics during dataset collection")
	f.IntVar(&opt.CacheMiB, "cache-mib", 256, "limit for the in-memory inference cache; zero disables")
	f.IntVar(&opt.DatasetMiB, "dataset-mib", 2048, "total Parquet budget for this run; zero disables")
	f.IntVar(&opt.Steps, "steps", 40, "optimizer steps per head")
	f.IntVar(&opt.OptimizerEvery, "optimizer-checkpoint-every", 0, "save AdamW state every N steps and at the end; requires MinIO")
	f.IntVar(&opt.TrainBatch, "train-batch", 64, "training minibatch size")
	f.IntVar(&opt.AdvantageOpeningQuota, "advantage-opening-quota", 0, "first decisions per Advantage minibatch; zero uses uniform replay")
	f.IntVar(&opt.AdvantageOpeningStart, "advantage-opening-start", 0, "first generation using the Advantage opening quota; zero selects 1")
	f.IntVar(&opt.Reservoir, "reservoir", 50000, "uniform replay reservoir size")
	f.IntVar(&opt.Width, "width", 128, "transformer width divisible by 32")
	f.IntVar(&opt.Blocks, "blocks", 3, "transformer blocks")
	f.IntVar(&opt.PolicyWidth, "policy-width", 0, "Policy-only transformer width, 0 inherits --width")
	f.IntVar(&opt.PolicyBlocks, "policy-blocks", 0, "Policy-only transformer blocks, 0 inherits --blocks")
	f.IntVar(&opt.ValueWidth, "value-width", 0, "Value-only hidden width, 0 inherits --width")
	f.IntVar(&opt.ValueBlocks, "value-blocks", 0, "Value-only residual blocks, 0 inherits --blocks")
	f.IntVar(&opt.PolicySteps, "policy-steps", 0, "Policy-only AdamW steps, 0 inherits --steps")
	f.Float64Var(&opt.PolicyLearningRate, "policy-learning-rate", 0, "Policy-only AdamW rate, 0 uses 3e-4")
	f.IntVar(&opt.TorchThreads, "torch-threads", 2, "PyTorch intra-op CPU threads")
	f.Uint64Var(&opt.Seed, "seed", 42, "reproducible run seed")
	f.BoolVar(&opt.Stay, "stay", false, "keep dashboard after training until Ctrl-C")
	timeout := f.Duration("timeout", 0, "overall time budget; zero disables")
	restarts := f.Int("api-restarts", 0, "automatically resume a PostgreSQL run after API failure, up to 8 times")
	_ = f.Parse(args)
	if matchedArena.RivalManifest != "" || matchedArena.RivalSHA != "" {
		opt.MatchedArena = &matchedArena
	}
	if warm.Run != "" || warm.Generation != 0 {
		opt.MatchedWarmStart = &warm
	}
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected positional argument: %s", f.Arg(0))
	}
	explicit := map[string]bool{}
	f.Visit(func(flag *flag.Flag) {
		explicit[flag.Name] = true
		switch flag.Name {
		case "python":
			opt.OverridePython = true
		case "traverser":
			opt.OverrideTraverser = true
		}
	})
	if opt.Resume == "" {
		opt.ApplyNewFixedCohortDefaults(explicit)
	}
	if *restarts < 0 || *restarts > 8 {
		return fmt.Errorf("--api-restarts must be in 0..8")
	}
	if *timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, *timeout)
		defer cancel()
	}
	if *restarts > 0 {
		var flags []string
		f.Visit(func(arg *flag.Flag) {
			switch arg.Name {
			case "api-restarts", "resume", "timeout":
				// The supervisor owns restart policy, run identity and the
				// total deadline. The API child must not supervise itself.
			default:
				flags = append(flags, "--"+arg.Name+"="+arg.Value.String())
			}
		})
		return lab.SuperviseAPI(ctx, opt.Resume, flags, *restarts)
	}
	path, err := lab.Run(ctx, opt)
	if path != "" {
		log.Printf("manifest: %s/manifest.json", path)
	}
	return err
}

func workerTLSFlags(f *flag.FlagSet, tls *workertls.Files, role string) {
	f.StringVar(&tls.CA, "tls-ca", "", "trusted worker CA PEM for gRPC mTLS")
	f.StringVar(&tls.Cert, "tls-cert", "", role+" certificate PEM for gRPC mTLS")
	f.StringVar(&tls.Key, "tls-key", "", role+" private key PEM for gRPC mTLS")
}

func arena(ctx context.Context, args []string) error {
	f := flag.NewFlagSet("arena", flag.ExitOnError)
	rules := f.String("rules", "config/spin3x4.json", "tournament rules profile")
	seeds := f.Int("seeds", 128, "paired seed blocks per lineup")
	workers := f.Int("workers", 8, "concurrent seed blocks")
	seed := f.Uint64("seed", 42, "arena seed")
	_ = f.Parse(args)
	if *workers <= 0 || *seeds <= 0 {
		return fmt.Errorf("workers and seeds must be positive")
	}
	r, err := poker.LoadRules(*rules)
	if err != nil {
		return err
	}
	var scores []cfr.Score
	for i, lineup := range cfr.Baselines() {
		var counts cfr.Counters
		score, err := cfr.Evaluate(ctx, r, poker.Seed(*seed, uint64(i)), *seeds, *workers, &counts,
			cfr.Heuristic("pressure"), cfr.Random, lineup)
		if err != nil {
			return err
		}
		scores = append(scores, score)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(scores)
}
