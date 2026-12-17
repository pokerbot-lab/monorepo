package lab

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/parquet-go/parquet-go"
	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/grpc"
	"google.golang.org/grpc/keepalive"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/traverse"
	"pokerlab/internal/wire"
)

type RegretBenchOptions struct {
	Manifest        string        `json:"manifest"`
	Generation      int           `json:"generation"`
	Python          string        `json:"python"`
	Device          string        `json:"device"`
	Seed            uint64        `json:"seed"`
	Roots           int           `json:"roots"`
	Shards          int           `json:"workers"`
	ShardSize       int           `json:"shard_size"`
	RootWorkers     int           `json:"root_workers"`
	BatchSize       int           `json:"inference_batch"`
	BatchWait       time.Duration `json:"batch_wait_ns"`
	ComparePriority bool          `json:"compare_batch_priority,omitempty"`
	CompareAffinity bool          `json:"compare_model_affinity,omitempty"`
	CacheMiB        int           `json:"cache_mib"`
	DatasetMiB      int           `json:"dataset_mib"`
	CaseTimeout     time.Duration `json:"case_timeout_ns"`
	RolloutCases    []int         `json:"rollout_cases"`
}

type RegretFingerprint struct {
	Rows         uint64 `json:"rows"`
	Observations string `json:"observations_sha256"`
	Targets      string `json:"targets_sha256"`
}

type RegretAgreement struct {
	SameObservations bool     `json:"same_observations"`
	SameTargets      bool     `json:"same_targets"`
	MaxTargetDelta   *float64 `json:"max_target_delta,omitempty"`
}

type RegretBenchCase struct {
	RolloutWorkers int                `json:"rollout_workers"`
	PreferLarge    bool               `json:"prefer_large_batches"`
	ShardAdmission string             `json:"shard_admission,omitempty"`
	Device         string             `json:"device,omitempty"`
	Complete       bool               `json:"complete"`
	Stage          *DatasetStage      `json:"stage,omitempty"`
	Fingerprint    *RegretFingerprint `json:"fingerprint,omitempty"`
	VsFirst        *RegretAgreement   `json:"vs_first_completed_case,omitempty"`
	Error          string             `json:"error,omitempty"`
	files          []string
}

type regretBenchVariant struct {
	workers     int
	preferLarge bool
	admission   string
}

func (o RegretBenchOptions) variants() []regretBenchVariant {
	var cases []regretBenchVariant
	for _, workers := range o.RolloutCases {
		if o.CompareAffinity {
			cases = append(cases, regretBenchVariant{workers: workers, admission: "interleaved"},
				regretBenchVariant{workers: workers, admission: "model-affine"})
			continue
		}
		cases = append(cases, regretBenchVariant{workers: workers})
		if o.ComparePriority {
			cases = append(cases, regretBenchVariant{workers: workers, preferLarge: true})
		}
	}
	return cases
}

type RegretBenchReport struct {
	SourceRun string                `json:"source_run"`
	Options   RegretBenchOptions    `json:"options"`
	Models    []*wire.Model         `json:"models"`
	RootPlan  string                `json:"root_plan_sha256"`
	Layout    *RegretAffinityLayout `json:"affinity_layout,omitempty"`
	Cases     []RegretBenchCase     `json:"cases"`
}

func (o RegretBenchOptions) validate() error {
	if o.Manifest == "" || o.Python == "" || o.Generation < 0 ||
		(o.Device != "auto" && o.Device != "cpu" && o.Device != "cuda") {
		return fmt.Errorf("a source manifest, valid generation, Python interpreter and device are required")
	}
	if o.Roots < 1 || o.Roots > 65536 || o.Shards < 1 || o.Shards > 1024 ||
		o.ShardSize < 1 || o.ShardSize > traverse.MaxShardRoots ||
		o.RootWorkers < 1 || o.RootWorkers > traverse.MaxRootWorkers ||
		o.BatchSize < 1 || o.BatchSize > 4096 || o.BatchWait <= 0 || o.CaseTimeout <= 0 ||
		o.CacheMiB < 0 || o.CacheMiB > 2048 || o.DatasetMiB < 1 || o.DatasetMiB > 8192 ||
		len(o.RolloutCases) < 1 || len(o.RolloutCases) > 4 {
		return fmt.Errorf("invalid benchmark resource budget")
	}
	if o.CompareAffinity {
		if o.ComparePriority {
			return fmt.Errorf("compare only one scheduling factor at a time")
		}
		if (o.Roots+o.ShardSize-1)/o.ShardSize <= o.Shards {
			return fmt.Errorf("--compare-model-affinity requires more shards than simultaneous workers")
		}
	}
	seen := make(map[int]bool)
	for _, workers := range o.RolloutCases {
		if seen[workers] || workers < 0 || workers > traverse.MaxRolloutWorkers ||
			o.Shards*(min(o.ShardSize, o.RootWorkers)+workers) > traverse.MaxActiveRoots {
			return fmt.Errorf("duplicate case or invalid inference credit for rollout case %d", workers)
		}
		seen[workers] = true
	}
	return nil
}

func BenchRegrets(ctx context.Context, opt RegretBenchOptions) (*RegretBenchReport, error) {
	if err := opt.validate(); err != nil {
		return nil, err
	}
	input, err := os.ReadFile(opt.Manifest)
	if err != nil {
		return nil, err
	}
	var source manifest
	if err := json.Unmarshal(input, &source); err != nil {
		return nil, fmt.Errorf("read source manifest: %w", err)
	}
	if source.Schema != poker.ObservationVersion || source.Status.Stage != "complete" || !supervisedRunID.MatchString(source.Status.Run) {
		return nil, fmt.Errorf("a completed source run with the current observation format is required")
	}
	if err := source.Rules.Validate(); err != nil {
		return nil, err
	}
	if opt.Generation == 0 {
		opt.Generation = len(source.Status.History)
	}
	if opt.Generation <= 0 || opt.Generation > len(source.Status.History) ||
		source.Status.History[opt.Generation-1].Iteration != opt.Generation {
		return nil, fmt.Errorf("source generation %d is not available", opt.Generation)
	}
	g := source.Status.History[opt.Generation-1]
	g.Advantage = lastAdmittedAdvantage(source.Status.History[:opt.Generation])
	plan, models, rootDigest, err := frozenRegretPlan(g, opt.Seed, opt.Roots, source.Options.LeagueCurrentShare)
	if err != nil {
		return nil, err
	}
	var layout *RegretAffinityLayout
	var controlOrder []int
	if opt.CompareAffinity {
		plan, controlOrder, layout, err = regretCohorts(plan, opt.Roots, opt.ShardSize)
		if err != nil {
			return nil, err
		}
	}
	objects, err := verifyBenchModels(ctx, source, models)
	if err != nil {
		return nil, err
	}
	tmp, err := os.MkdirTemp("", "pokerlab-regret-bench-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)
	report := &RegretBenchReport{SourceRun: source.Status.Run, Options: opt, Models: models, RootPlan: rootDigest, Layout: layout}
	var used int64
	var first *RegretBenchCase
	for i, variant := range opt.variants() {
		if ctx.Err() != nil {
			break
		}
		dir := filepath.Join(tmp, fmt.Sprintf("case-%02d", i))
		if err := os.Mkdir(dir, 0700); err != nil {
			return nil, err
		}
		casePlan := plan
		if variant.admission != "" {
			log.Printf("regret benchmark case %d shard admission: %s", i+1, variant.admission)
			if variant.admission == "interleaved" {
				casePlan.shardOrder = controlOrder
			}
		}
		log.Printf("regret benchmark case %d: %d extra rollout slots per shard, prefer large batches: %t",
			i+1, variant.workers, variant.preferLarge)
		caseCtx, cancel := context.WithTimeout(ctx, opt.CaseTimeout)
		c, bytes, err := runTraversalBenchCase(caseCtx, opt, source.Rules, models, objects, casePlan,
			dir, "regret", opt.Generation+1, variant, used)
		used = bytes
		if err == nil && c.Complete {
			if first != nil {
				c.VsFirst, err = compareRegrets(caseCtx, *first, c)
			} else {
				first = &c
			}
		}
		cancel()
		if err != nil {
			c.Complete = false
			c.Error = err.Error()
			log.Printf("regret benchmark case %d failed: %v", i+1, err)
		}
		report.Cases = append(report.Cases, c)
	}
	return report, nil
}

func frozenRegretPlan(g Generation, seed uint64, count int, share float64) (datasetPlan, []*wire.Model, string, error) {
	current := g.Advantage.GetModel()
	if current.GetHead() != "advantage" || current.GetId() == "" {
		return datasetPlan{}, nil, "", fmt.Errorf("generation is missing its Advantage checkpoint")
	}
	roster := leagueRoster{currentShare: share}
	candidates := []*wire.Model{current}
	if g.League != nil {
		if len(g.League.After) > maxLeagueSize || !(share >= 0 && share <= 1) {
			return datasetPlan{}, nil, "", fmt.Errorf("invalid source league")
		}
		roster.members = g.League.After
		for _, member := range roster.members {
			if m := member.Model; m.GetHead() != "policy" || m.GetId() == "" {
				return datasetPlan{}, nil, "", fmt.Errorf("source league is missing a Policy checkpoint")
			}
			candidates = append(candidates, member.Model)
		}
	}
	seen := make(map[string]*wire.Model)
	var models []*wire.Model
	for _, m := range candidates {
		if earlier := seen[m.Id]; earlier != nil {
			if earlier.GetHead() != m.GetHead() || earlier.GetPath() != m.GetPath() || earlier.GetProfileId() != m.GetProfileId() {
				return datasetPlan{}, nil, "", fmt.Errorf("checkpoint ID has conflicting descriptors")
			}
			continue
		}
		seen[m.Id] = m
		models = append(models, m)
	}
	var draws leagueDraws
	roots := make([]rootPlan, count)
	h := sha256.New()
	for i := range roots {
		key := poker.Seed(seed, 741, uint64(g.Iteration), uint64(i))
		seat := i % poker.Seats
		table := uniformTable(current)
		if len(roster.members) > 0 {
			table = roster.table(key, seat, current, &draws)
		}
		roots[i] = rootPlan{key, seat, table}
		h.Write(binary.LittleEndian.AppendUint64(nil, key))
		h.Write([]byte{byte(seat)})
		for _, model := range table {
			h.Write([]byte(model.Id))
			h.Write([]byte{0})
		}
	}
	return datasetPlan{root: func(i int) rootPlan { return roots[i] }}, models, hex.EncodeToString(h.Sum(nil)), nil
}

func verifyBenchModels(ctx context.Context, m manifest, models []*wire.Model) (*objectstore.Store, error) {
	var objects *objectstore.Store
	if m.Options.ArtifactBucket != "" {
		var err error
		objects, err = objectstore.Open(ctx, m.Status.Run, m.Options.ArtifactBucket, false)
		if err != nil {
			return nil, err
		}
	}
	for _, model := range models {
		digest, err := hex.DecodeString(model.Id)
		if err != nil || len(digest) != sha256.Size || hex.EncodeToString(digest) != model.Id {
			return nil, fmt.Errorf("source checkpoint has an invalid SHA-256")
		}
		if objects != nil {
			if err := objects.RegisterCheckpoint(ctx, model.Path, model.Id); err != nil {
				return nil, err
			}
			continue
		}
		if !filepath.IsAbs(model.Path) {
			return nil, fmt.Errorf("source checkpoint must be an absolute local path")
		}
		a, err := inspectArtifact(ctx, model.Path)
		if err != nil {
			return nil, err
		}
		if a.Digest != model.Id {
			return nil, fmt.Errorf("checkpoint digest mismatch: %s", a.Name)
		}
	}
	return objects, nil
}

func runTraversalBenchCase(ctx context.Context, opt RegretBenchOptions, rules poker.Rules, models []*wire.Model,
	objects *objectstore.Store, plan datasetPlan, dir, kind string, iteration int, variant regretBenchVariant, used int64,
) (RegretBenchCase, int64, error) {
	c := RegretBenchCase{RolloutWorkers: variant.workers, PreferLarge: variant.preferLarge, ShardAdmission: variant.admission}
	hub := neural.NewHub()
	if objects != nil {
		hub.SetCheckpointSource(objects.Download)
	}
	runOpt := Options{Workers: opt.Shards, ShardSize: opt.ShardSize, InferenceBatch: opt.BatchSize,
		BatchWait: opt.BatchWait, CacheMiB: opt.CacheMiB, TraverseRootWorkers: opt.RootWorkers,
		TraverseRolloutWorkers: variant.workers, Traverser: "process", InferenceTimeline: true}
	cfg := runOpt.batcherConfig()
	cfg.PreferLarge = variant.preferLarge
	b := neural.NewBatcher(ctx, cfg, hub.Infer)
	defer b.Close()
	t := traverse.NewScheduledServer(b, opt.RootWorkers, variant.workers)
	r := &run{options: runOpt, rules: rules, dir: dir, hub: hub, batcher: b, traverser: t,
		monitor: NewMonitor(kind+"-bench", 1, b)}
	r.budget.Limit = int64(opt.DatasetMiB) << 20
	if err := r.budget.AccountExisting(used); err != nil {
		return c, used, err
	}
	l, err := listenLocal("127.0.0.1:0")
	if err != nil {
		return c, used, err
	}
	defer l.Close()
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(wireLimit), grpc.MaxSendMsgSize(wireLimit),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: 30 * time.Second}))
	wire.RegisterNeuralServer(srv, hub)
	wire.RegisterTraverserServer(srv, t)
	defer srv.Stop()
	go func() { _ = srv.Serve(l) }()
	binary, err := os.Executable()
	if err != nil {
		return c, used, err
	}
	workerCtx, stop := context.WithCancel(ctx)
	var children sync.WaitGroup
	defer func() { stop(); children.Wait() }()
	addr := l.Addr().String()
	children.Go(func() { superviseTraverser(workerCtx, binary, addr, opt.Shards) })
	proc := neuralCommand(workerCtx, opt.Python, "-m", "neural_agent.worker", "--address", addr,
		"--device", opt.Device, "--threads", "2", "--resident", fmt.Sprint(max(4, len(models))))
	proc.Stdout, proc.Stderr = log.Writer(), log.Writer()
	if err := proc.Start(); err != nil {
		return c, used, err
	}
	exited := make(chan error, 1)
	children.Go(func() { exited <- proc.Wait() })
	ready, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	device := make(chan string, 1)
	go func() { name, _ := hub.Wait(ready); device <- name }()
	select {
	case c.Device = <-device:
		if c.Device == "" {
			return c, used, fmt.Errorf("benchmark worker was not ready: %w", ready.Err())
		}
	case err := <-exited:
		return c, used, fmt.Errorf("benchmark worker exited before readiness: %v", err)
	}
	// Warm up each pinned checkpoint, not the measured exact-state cache.
	obs, err := cfr.Observation(poker.New(rules, opt.Seed))
	if err != nil {
		return c, used, err
	}
	for _, model := range models {
		if _, err := hub.Infer(ready, model, [][]byte{obs}); err != nil {
			return c, used, err
		}
	}
	cancel()
	paths, err := r.shards(ctx, iteration, kind+"-bench", kind, opt.Roots, plan)
	if len(r.datasetStages) > 0 {
		c.Stage = &r.datasetStages[0]
	}
	if err != nil {
		return c, r.budget.Used(), err
	}
	fingerprint, err := fingerprintRegrets(ctx, paths)
	if err != nil {
		return c, r.budget.Used(), err
	}
	if c.Stage == nil || c.Stage.Examples != fingerprint.Rows {
		return c, r.budget.Used(), fmt.Errorf("benchmark fingerprints disagree with the completed shard counts")
	}
	c.Fingerprint, c.Complete = &fingerprint, true
	c.files = paths
	return c, r.budget.Used(), nil
}

func compareRegrets(ctx context.Context, baseline, current RegretBenchCase) (*RegretAgreement, error) {
	a, b := baseline.Fingerprint, current.Fingerprint
	diff := &RegretAgreement{SameObservations: a.Observations == b.Observations, SameTargets: a.Targets == b.Targets}
	// Row indices only have meaning on the same observation sequence.
	if !diff.SameObservations {
		return diff, nil
	}
	var largest float64
	if !diff.SameTargets {
		if len(baseline.files) != len(current.files) {
			return diff, fmt.Errorf("inconsistent shard layout in paired benchmark")
		}
		for i, path := range baseline.files {
			v, err := maxDeltaInShard(ctx, path, current.files[i])
			if err != nil {
				return diff, err
			}
			largest = max(largest, v)
		}
	}
	diff.MaxTargetDelta = &largest
	return diff, nil
}

func maxDeltaInShard(ctx context.Context, a, b string) (float64, error) {
	left, err := os.Open(a)
	if err != nil {
		return 0, err
	}
	defer left.Close()
	right, err := os.Open(b)
	if err != nil {
		return 0, err
	}
	defer right.Close()
	x, y := parquet.NewGenericReader[cfr.Example](left), parquet.NewGenericReader[cfr.Example](right)
	defer x.Close()
	defer y.Close()
	if x.NumRows() != y.NumRows() {
		return 0, fmt.Errorf("paired shard has a different row count")
	}
	p, q := make([]cfr.Example, 256), make([]cfr.Example, 256)
	var largest float64
	// Fill across reader page boundaries independently before comparing.
	read := func(r *parquet.GenericReader[cfr.Example], rows []cfr.Example) error {
		for len(rows) > 0 {
			n, err := r.Read(rows)
			rows = rows[n:]
			if err != nil && (!errors.Is(err, io.EOF) || len(rows) > 0) {
				return err
			}
			if n == 0 {
				return io.ErrUnexpectedEOF
			}
		}
		return nil
	}
	for remaining := x.NumRows(); remaining > 0; {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		n := int(min(int64(len(p)), remaining))
		if err := read(x, p[:n]); err != nil {
			return 0, err
		}
		if err := read(y, q[:n]); err != nil {
			return 0, err
		}
		for i, row := range p[:n] {
			for j, target := range row.Target {
				d := math.Abs(float64(target) - float64(q[i].Target[j]))
				if math.IsNaN(d) || math.IsInf(d, 0) {
					return 0, fmt.Errorf("nonfinite paired traversal target")
				}
				largest = max(largest, d)
			}
		}
		remaining -= int64(n)
	}
	return largest, nil
}

func fingerprintRegrets(ctx context.Context, paths []string) (RegretFingerprint, error) {
	observations, targets := sha256.New(), sha256.New()
	var report RegretFingerprint
	rows := make([]cfr.Example, 256)
	var header [8]byte
	var bits [poker.ActionCount * 4]byte
	for _, path := range paths {
		err := func() error {
			f, err := os.Open(path)
			if err != nil {
				return err
			}
			defer f.Close()
			p := parquet.NewGenericReader[cfr.Example](f)
			defer p.Close()
			for {
				if err := ctx.Err(); err != nil {
					return err
				}
				n, err := p.Read(rows)
				for _, row := range rows[:n] {
					if !validTargetWidth(len(row.Target)) {
						return fmt.Errorf("invalid traversal target in %s", filepath.Base(path))
					}
					binary.LittleEndian.PutUint32(header[:4], uint32(len(row.Observation)))
					binary.LittleEndian.PutUint32(header[4:], uint32(row.Iteration))
					observations.Write(header[:])
					observations.Write(row.Observation)
					for a, v := range row.Target {
						binary.LittleEndian.PutUint32(bits[4*a:], math.Float32bits(v))
					}
					targets.Write(bits[:4*len(row.Target)])
					report.Rows++
				}
				if errors.Is(err, io.EOF) {
					return nil
				}
				if err != nil {
					return err
				}
			}
		}()
		if err != nil {
			return RegretFingerprint{}, err
		}
	}
	report.Observations = hex.EncodeToString(observations.Sum(nil))
	report.Targets = hex.EncodeToString(targets.Sum(nil))
	return report, nil
}
