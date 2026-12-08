package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/protobuf/proto"
	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/hawkstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
)

type oracle struct {
	cmd                 *exec.Cmd
	in                  *bufio.Writer
	out                 *bufio.Scanner
	mu                  sync.Mutex
	cache               map[string][6]float32
	hits, sent, batches int
}

func newOracle(python, model, device string) (*oracle, error) {
	cmd := exec.Command(python, "-B", "-m", "neural_agent.vr.hawk_policy_server", model, "--device", device)
	cmd.Stderr = os.Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	s := bufio.NewScanner(out)
	s.Buffer(make([]byte, 1<<20), 64<<20)
	return &oracle{cmd: cmd, in: bufio.NewWriterSize(in, 1<<20), out: s, cache: make(map[string][6]float32)}, nil
}

func (o *oracle) Close() {
	_ = o.in.Flush()
	_ = o.cmd.Process.Kill()
	_ = o.cmd.Wait()
}

func (o *oracle) InferBatch(ctx context.Context, reqs []batchbroker.Request) ([]batchbroker.Response, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]batchbroker.Response, len(reqs))
	var missing []int
	var obs []string
	for i, r := range reqs {
		k := base64.StdEncoding.EncodeToString(r.Observation)
		if v, ok := o.cache[k]; ok {
			o.hits++
			out[i].Values = v
			continue
		}
		missing = append(missing, i)
		obs = append(obs, k)
	}
	if len(obs) == 0 {
		return out, nil
	}
	o.sent += len(obs)
	o.batches++
	b, _ := json.Marshal(struct {
		ID           int      `json:"id"`
		Observations []string `json:"observations"`
	}{o.sent, obs})
	if _, e := o.in.Write(append(b, '\n')); e != nil {
		return nil, e
	}
	if e := o.in.Flush(); e != nil {
		return nil, e
	}
	if !o.out.Scan() {
		return nil, fmt.Errorf("policy server closed")
	}
	var res struct {
		Rows  [][6]float32 `json:"rows"`
		Error string       `json:"error"`
	}
	if e := json.Unmarshal(o.out.Bytes(), &res); e != nil {
		return nil, e
	}
	if res.Error != "" || len(res.Rows) != len(obs) {
		return nil, fmt.Errorf("policy server: %s (%d/%d)", res.Error, len(res.Rows), len(obs))
	}
	for j, i := range missing {
		out[i].Values = res.Rows[j]
		o.cache[base64.StdEncoding.EncodeToString(reqs[i].Observation)] = res.Rows[j]
	}
	return out, nil
}

// agent is one seat policy: either a TorchScript model behind the local
// policy server, or a scripted bot. cfr calls it with the serialized
// observation it already has, but the broker expects its own bytes.
type agent struct {
	name   string
	broker *batchbroker.Broker
	bot    uint8
}

func (a *agent) distribution(ctx context.Context, s poker.State) (cfr.Distribution, error) {
	_, legal := s.Grid()
	if a.bot != 0 {
		d, err := vr.ScriptedBot(ctx, a.bot, s.Observation())
		if err != nil {
			return cfr.Distribution{}, err
		}
		values := [poker.ActionCount]float32{}
		for i, v := range d {
			values[i] = float32(v)
		}
		return cfr.FromNetwork(values, legal, false), nil
	}
	obs, err := proto.Marshal(s.Observation())
	if err != nil {
		return cfr.Distribution{}, err
	}
	res, err := a.broker.Infer(ctx, batchbroker.Request{Observation: obs})
	if err != nil {
		return cfr.Distribution{}, err
	}
	return cfr.FromNetwork(res.Values, legal, false), nil
}

func (a *agent) cfrAgent() cfr.Agent {
	return func(ctx context.Context, s poker.State, _ []byte) (cfr.Distribution, error) {
		return a.distribution(ctx, s)
	}
}

type pool struct {
	current    *agent
	a2         *agent
	br         *agent
	hof        []*agent
	bots       []*agent
	fixedV2    bool
	fixedDraws atomic.Int64
	brDraws    atomic.Int64
	hofDraws   atomic.Int64
	botDraws   atomic.Int64
}

// table draws one complete table before cards. The learner always occupies
// the traverser seat; the two opponents are independent draws:
// 65% current, 25% BR/archive, 10% Hall of Fame.
func (p *pool) table(traverser int, rng *rand.Rand) cfr.Table {
	t := cfr.Table{p.current.cfrAgent(), p.current.cfrAgent(), p.current.cfrAgent()}
	seats := make([]int, 0, poker.Seats-1)
	for s := 0; s < poker.Seats; s++ {
		if s != traverser {
			seats = append(seats, s)
		}
	}
	sort.Ints(seats)
	if p.fixedV2 {
		for _, seat := range seats {
			t[seat] = p.a2.cfrAgent()
		}
		p.fixedDraws.Add(1)
		return t
	}
	opponent := seats[rng.IntN(len(seats))]
	switch draw := rng.Float64(); {
	case draw < 0.25:
		if p.br != nil {
			t[opponent] = p.br.cfrAgent()
		} else if p.a2 != nil {
			t[opponent] = p.a2.cfrAgent()
		}
		p.brDraws.Add(1)
	case draw < 0.35:
		if len(p.hof) != 0 {
			t[opponent] = p.hof[rng.IntN(len(p.hof))].cfrAgent()
		} else if p.a2 != nil {
			t[opponent] = p.a2.cfrAgent()
		}
		p.hofDraws.Add(1)
	case draw < 0.40:
		if len(p.bots) != 0 {
			t[opponent] = p.bots[rng.IntN(len(p.bots))].cfrAgent()
		} else if p.a2 != nil {
			t[opponent] = p.a2.cfrAgent()
		}
		p.botDraws.Add(1)
	}
	return t
}

type stats struct {
	nodes, leaves, rows, capped, aborted, roots atomic.Int64
}

type collector struct {
	mu   sync.Mutex
	seen map[[32]byte]int
	cap  int
	st   *stats
}

func newCollector(cap int, st *stats) *collector {
	return &collector{seen: make(map[[32]byte]int), cap: cap, st: st}
}

func (c *collector) allow(e cfr.Example) bool {
	h, err := dedupKey(e.Observation)
	if err != nil {
		h = sha256.Sum256(e.Observation)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.seen[h] >= c.cap {
		c.st.capped.Add(1)
		return false
	}
	c.seen[h]++
	return true
}

func serialFork(ctx context.Context, n int, run cfr.Root, emit func(cfr.Example) error) error {
	for i := 0; i < n; i++ {
		if err := run(ctx, i, emit); err != nil {
			return err
		}
	}
	return nil
}

// targetHand selects the hand to traverse before any cards are seen. Hand 1
// is deliberately excluded: it carries the least information about inherited
// tournament stacks.
func targetHand(rng *rand.Rand) int {
	switch draw := rng.IntN(100); {
	case draw < 3:
		return 1 // small opening slice
	case draw < 45:
		return 2 + rng.IntN(3) // hands 2-4
	case draw < 75:
		return 5 + rng.IntN(5) // hands 5-9
	default:
		h := 10
		for h < 24 && rng.IntN(100) < 65 {
			h++
		}
		return h
	}
}

type collectConfig struct {
	rules        poker.Rules
	pool         *pool
	hands        int
	workers      int
	iteration    int
	seed         uint64
	out          string
	cap          int
	telemetry    *telemetry
	api          *apiClient
	run          string
	brTournament bool
}

func collect(ctx context.Context, cfg collectConfig) error {
	if cfg.hands < 1 || cfg.workers < 1 || cfg.iteration < 1 || cfg.out == "" {
		return fmt.Errorf("invalid collection settings")
	}
	if err := os.MkdirAll(cfg.out, 0o755); err != nil {
		return err
	}
	st := &stats{}
	c := newCollector(cfg.cap, st)
	var done atomic.Int64
	start := time.Now()
	if cfg.api != nil {
		cfg.api.stage(cfg.run, cfg.iteration, "collect", "Hawk tournament roots", 0, cfg.hands)
	}
	stop := make(chan struct{})
	go func() {
		t := time.NewTicker(5 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				var m runtime.MemStats
				runtime.ReadMemStats(&m)
				elapsed := time.Since(start)
				fmt.Printf("progress hands=%d roots=%d nodes=%d rows=%d capped=%d aborted=%d fixed=%d br=%d hof=%d bots=%d elapsed=%s heap=%dMB\n",
					done.Load(), st.roots.Load(), st.nodes.Load(), st.rows.Load(), st.capped.Load(), st.aborted.Load(), cfg.pool.fixedDraws.Load(),
					cfg.pool.brDraws.Load(), cfg.pool.hofDraws.Load(), cfg.pool.botDraws.Load(), elapsed, m.HeapAlloc>>20)
				if cfg.api != nil {
					cfg.api.status(hawkstore.Collect{Run: cfg.run, Iteration: cfg.iteration, Stage: "collect",
						Detail: "Hawk tournament roots", Done: int(done.Load()), Total: cfg.hands,
						Hands: done.Load(), Roots: st.roots.Load(), Nodes: st.nodes.Load(), Rows: st.rows.Load(),
						Capped: st.capped.Load(), Aborted: st.aborted.Load(), BR: cfg.pool.brDraws.Load(),
						Hof: cfg.pool.hofDraws.Load(), Fixed: cfg.pool.fixedDraws.Load(), Elapsed: elapsed.Seconds()})
					if cfg.telemetry != nil {
						targets, actions := cfg.telemetry.snapshot(cfg.run, cfg.iteration)
						cfg.api.targets(cfg.run, cfg.iteration, targets)
						cfg.api.actions(cfg.run, cfg.iteration, actions)
					}
				}
			}
		}
	}()
	defer close(stop)
	perWorker := (cfg.hands + cfg.workers - 1) / cfg.workers
	var wg sync.WaitGroup
	var firstErr error
	var firstOnce sync.Once
	for wi := 0; wi < cfg.workers; wi++ {
		wg.Add(1)
		go func(wi int) {
			defer wg.Done()
			path := filepath.Join(cfg.out, fmt.Sprintf("worker-%05d.parquet", wi))
			budget := &cfr.DatasetBudget{Limit: 0}
			err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
				rng := poker.RNG(poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(wi), 17))
				for j := 0; j < perWorker; j++ {
					n := int(done.Add(1))
					if n > cfg.hands {
						return nil
					}
					seat := rng.IntN(poker.Seats)
					target := targetHand(rng)
					table := cfg.pool.table(seat, rng)
					seed := poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(wi), uint64(j), 1)
					var rows []cfr.Example
					var actions cfr.TraversalActions
					counts := &cfr.Counters{}
					if cfg.telemetry != nil {
						cfg.telemetry.attempt(target)
					}
					var est cfr.RootEstimate
					var err error
					if cfg.brTournament {
						est, err = cfr.RegretRootScheduled(ctx, cfg.rules, seed, seat, cfg.iteration, table, nil, nil,
							cfr.RegretSchedule{Wide: true}, counts, func(e cfr.Example) error {
								rows = append(rows, e)
								return nil
							})
					} else {
						est, err = cfr.HandRegretRootObserved(ctx, cfg.rules, seed, seat, cfg.iteration, target, table, serialFork, counts, &actions,
							func(e cfr.Example) error {
								rows = append(rows, e)
								return nil
							})
					}
					st.nodes.Add(int64(counts.Nodes.Load()))
					st.leaves.Add(int64(counts.Examples.Load()))
					st.roots.Add(1)
					if err != nil {
						if errors.Is(err, cfr.ErrFullRegretDepth) {
							st.aborted.Add(1)
							continue
						}
						return err
					}
					if !est.Reached {
						st.aborted.Add(1)
						continue
					}
					if cfg.telemetry != nil {
						cfg.telemetry.record(target, &actions)
					}
					for _, e := range rows {
						if !c.allow(e) {
							continue
						}
						if err := emit(e); err != nil {
							return err
						}
						st.rows.Add(1)
					}
				}
				return nil
			})
			if err != nil {
				firstOnce.Do(func() { firstErr = err })
			}
		}(wi)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	fmt.Printf("hands=%d workers=%d roots=%d nodes=%d rows=%d capped=%d aborted=%d fixed=%d br=%d hof=%d bots=%d elapsed=%s\n",
		cfg.hands, cfg.workers, st.roots.Load(), st.nodes.Load(), st.rows.Load(), st.capped.Load(), st.aborted.Load(),
		cfg.pool.fixedDraws.Load(), cfg.pool.brDraws.Load(), cfg.pool.hofDraws.Load(), cfg.pool.botDraws.Load(), time.Since(start))

	return nil
}

func findHof(dirs string, limit int) []string {
	var matches []string
	for _, dir := range strings.Split(dirs, ",") {
		dir = strings.TrimSpace(dir)
		if dir == "" {
			continue
		}
		found, _ := filepath.Glob(filepath.Join(dir, "*", "model.pt"))
		matches = append(matches, found...)
	}
	sort.Strings(matches)
	if limit > 0 && len(matches) > limit {
		matches = matches[len(matches)-limit:]
	}
	return matches
}

func main() {
	var (
		python    = flag.String("python", "", "Python executable")
		model     = flag.String("model", "", "current V2 TorchScript policy")
		a2        = flag.String("a2", "", "A2-I236 baseline TorchScript policy")
		br        = flag.String("br", "", "optional BR TorchScript policy")
		hofDir    = flag.String("hof-dir", "", "directory with archived V2 bundles")
		hofLimit  = flag.Int("hof-limit", 3, "maximum number of Hall of Fame policies to load")
		out       = flag.String("out", "", "output directory for Parquet shards")
		opponents = flag.String("opponents", "mixed", "opponent pool: mixed (65/25/10) or v2 (both opponents are --a2)")
		hands     = flag.Int("hands", 50000, "number of tournament roots")
		workers   = flag.Int("workers", 512, "concurrent roots")
		iteration = flag.Int("iteration", 1, "iteration number written into every row")
		seed      = flag.Uint64("seed", 424242, "master seed")
		capRows   = flag.Int("cap", 10, "maximum rows per info-state")
		device    = flag.String("device", "cuda", "policy server device")
		apiURL    = flag.String("api", "", "optional Hawk dashboard API")
		runID     = flag.String("run", "vr-hawk-v24", "Hawk run id")
		brTourn   = flag.Bool("br-tournament", false, "collect BR targets with tournament-win continuation")
	)
	flag.Parse()
	if *python == "" || *model == "" || *a2 == "" || *out == "" {
		flag.Usage()
		os.Exit(2)
	}
	if *workers < 1 || *hands < 1 || *iteration < 1 || *capRows < 1 {
		fmt.Fprintln(os.Stderr, "workers, hands, iteration and cap must be positive")
		os.Exit(2)
	}
	if *opponents != "mixed" && *opponents != "v2" {
		fmt.Fprintln(os.Stderr, "--opponents must be mixed or v2")
		os.Exit(2)
	}
	rules, err := poker.LoadRules("config/spin3x4-vr.json")
	if err != nil {
		panic(err)
	}
	rules.ExactBlindClock = true

	makeAgent := func(path, name string) (*agent, error) {
		o, err := newOracle(*python, path, *device)
		if err != nil {
			return nil, err
		}
		b := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
		return &agent{name: name, broker: b}, nil
	}
	current, err := makeAgent(*model, "current")
	if err != nil {
		panic(err)
	}
	baseline, err := makeAgent(*a2, "a2")
	if err != nil {
		panic(err)
	}
	var brAgent *agent
	if *br != "" {
		brAgent, err = makeAgent(*br, "br")
		if err != nil {
			panic(err)
		}
	}
	var hof []*agent
	for i, path := range findHof(*hofDir, *hofLimit) {
		a, err := makeAgent(path, fmt.Sprintf("hof-%d", i))
		if err != nil {
			panic(err)
		}
		hof = append(hof, a)
	}
	bots := []*agent{{name: "nit-strict", bot: 1}, {name: "station-anypair", bot: 2}, {name: "maniac-push", bot: 3}, {name: "tag-20", bot: 6}}
	p := &pool{current: current, a2: baseline, br: brAgent, hof: hof, bots: bots, fixedV2: *opponents == "v2"}
	api := newAPIClient(*apiURL, *runID)
	tm := newTelemetry()
	if err := collect(context.Background(), collectConfig{
		rules: rules, pool: p, hands: *hands, workers: *workers, iteration: *iteration,
		seed: *seed, out: *out, cap: *capRows, telemetry: tm, api: api, run: *runID, brTournament: *brTourn,
	}); err != nil {
		panic(err)
	}
}
