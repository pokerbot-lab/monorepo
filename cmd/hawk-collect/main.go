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
	"math"
	"math/rand/v2"
	"net/http"
	_ "net/http/pprof"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	river "github.com/pokerbot-lab/poker-core/solver"
	wta "github.com/pokerbot-lab/poker-core/value"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/hawkpool"
	"pokerlab/internal/hawkstore"
	"pokerlab/internal/vr"
)

type oracle struct {
	cmd                 *exec.Cmd
	in                  *bufio.Writer
	out                 *bufio.Scanner
	mu                  sync.Mutex
	cache               map[string][poker.ActionCount]float32
	hits, sent, batches int
}

// inferenceServer is either a dedicated policy process or a pooled view of
// one model inside the shared hawk-daemon.
type inferenceServer interface {
	batchbroker.BatchOracle
	Close()
}

var modelPool *hawkpool.Pool

func newOracle(python, model, device string) (inferenceServer, error) {
	if modelPool != nil {
		return modelPool.Oracle(model), nil
	}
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
	return &oracle{cmd: cmd, in: bufio.NewWriterSize(in, 1<<20), out: s, cache: make(map[string][poker.ActionCount]float32)}, nil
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
		Rows  [][poker.ActionCount]float32 `json:"rows"`
		Error string                       `json:"error"`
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
	oracle inferenceServer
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

// InferBatch resolves every hand at one river node. It stays on the broker so
// requests from all collection workers merge into large daemon batches; a
// direct oracle call bypassed that merge and serialised the whole chunk on the
// oracle mutex. Eight lanes per node keep the broker full without the goroutine
// churn that came from one pool per tree node.
func (a *agent) InferBatch(ctx context.Context, states []poker.State) ([]cfr.Distribution, error) {
	out := make([]cfr.Distribution, len(states))
	err := cfr.Parallel(ctx, len(states), 8, func(ctx context.Context, i int) error {
		d, err := a.distribution(ctx, states[i])
		if err != nil {
			return err
		}
		out[i] = d
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

type pool struct {
	currentShare float64
	brShare      float64
	hofShare     float64
	brWeights    [3]float64
	current      *agent
	a2           *agent
	br           []*agent
	hof          []*agent
	bots         []*agent
	fixedV2      bool
	fixedDraws   atomic.Int64
	brDraws      atomic.Int64
	brTables     atomic.Int64
	brPairs      atomic.Int64
	brNewest     atomic.Int64
	brPrevious   atomic.Int64
	brOlder      atomic.Int64
	hofDraws     atomic.Int64
	botDraws     atomic.Int64
}

var brWeights = [3]float64{0.5, 0.3, 0.2}

// sampleBR picks one checkpoint from the recency-ordered BR pool.
// defaultShares keeps pools built without explicit shares on the classic mix.
func (p *pool) defaultShares() {
	if p.currentShare == 0 && p.brShare == 0 && p.hofShare == 0 {
		p.currentShare, p.brShare, p.hofShare = 0.60, 0.25, 0.10
	}
	if p.brWeights == ([3]float64{}) {
		p.brWeights = brWeights
	}
}

func (p *pool) sampleBR(rng *rand.Rand) int {
	p.defaultShares()
	n := len(p.br)
	if n == 0 {
		return -1
	}
	total := 0.0
	for i := 0; i < n; i++ {
		total += p.brWeights[i]
	}
	u := rng.Float64() * total
	for i := 0; i < n; i++ {
		u -= p.brWeights[i]
		if u < 0 {
			return i
		}
	}
	return n - 1
}

// table draws one complete table before cards. The learner always occupies
// the traverser seat; both opponent seats are independent draws:
// 60% current, 25% BR, 10% Hall of Fame, 5% scripted bot.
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
	p.defaultShares()
	brCount := 0
	currentEdge := p.currentShare
	brEdge := currentEdge + p.brShare
	hofEdge := brEdge + p.hofShare
	for _, seat := range seats {
		switch draw := rng.Float64(); {
		case draw < currentEdge:
			// current
		case draw < brEdge:
			if len(p.br) > 0 {
				idx := p.sampleBR(rng)
				t[seat] = p.br[idx].cfrAgent()
				brCount++
				p.brDraws.Add(1)
				switch idx {
				case 0:
					p.brNewest.Add(1)
				case 1:
					p.brPrevious.Add(1)
				default:
					p.brOlder.Add(1)
				}
			} else if p.a2 != nil {
				t[seat] = p.a2.cfrAgent()
			}
		case draw < hofEdge:
			if len(p.hof) != 0 {
				t[seat] = p.hof[rng.IntN(len(p.hof))].cfrAgent()
				p.hofDraws.Add(1)
			} else if p.a2 != nil {
				t[seat] = p.a2.cfrAgent()
			}
		default:
			if len(p.bots) != 0 {
				t[seat] = p.bots[rng.IntN(len(p.bots))].cfrAgent()
				p.botDraws.Add(1)
			} else if p.a2 != nil {
				t[seat] = p.a2.cfrAgent()
			}
		}
	}
	if brCount > 0 {
		p.brTables.Add(1)
	}
	if brCount == 2 {
		p.brPairs.Add(1)
	}
	return t
}

type stats struct {
	nodes, leaves, rows, capped, aborted         atomic.Int64
	attempts, success, unreached, depth, partial atomic.Int64
	mergeAdds, mergeUnique, mergeMulti           atomic.Int64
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

// rolloutRows averages paired samples of the same observation. The target
// hand's cards and prefix are fixed across rollouts, so this removes
// opponent-branch noise instead of hiding it inside a larger batch.
type rolloutRows struct {
	order []string
	rows  map[string]*rolloutRow
	adds  int
}

type rolloutRow struct {
	obs []byte
	sum [poker.ActionCount]float64
	n   int
}

func newRolloutRows() *rolloutRows {
	return &rolloutRows{rows: make(map[string]*rolloutRow)}
}

func (r *rolloutRows) add(e cfr.Example) {
	r.adds++
	key := string(e.Observation)
	item := r.rows[key]
	if item == nil {
		item = &rolloutRow{obs: append([]byte(nil), e.Observation...)}
		r.rows[key] = item
		r.order = append(r.order, key)
	}
	for i := 0; i < len(e.Target) && i < poker.ActionCount; i++ {
		item.sum[i] += float64(e.Target[i])
	}
	item.n++
}

func (r *rolloutRows) unique() int { return len(r.order) }

func (r *rolloutRows) multi() int {
	n := 0
	for _, item := range r.rows {
		if item.n > 1 {
			n++
		}
	}
	return n
}

func (r *rolloutRows) examples(iteration int) []cfr.Example {
	out := make([]cfr.Example, 0, len(r.order))
	for _, key := range r.order {
		item := r.rows[key]
		if item.n == 0 {
			continue
		}
		target := make([]float32, poker.ActionCount)
		for i := range target {
			target[i] = float32(item.sum[i] / float64(item.n))
		}
		out = append(out, cfr.Example{Observation: item.obs, Target: target, Iteration: int32(iteration)})
	}
	return out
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

var huStacks = [][2]int{{900, 600}, {1100, 400}, {800, 700}, {1000, 500}}

type collectConfig struct {
	rules           poker.Rules
	pool            *pool
	hands           int
	workers         int
	iteration       int
	seed            uint64
	out             string
	cap             int
	telemetry       *telemetry
	api             *apiClient
	run             string
	brTournament    bool
	rollouts        int
	runouts         int
	huMix           float64
	successfulRoots bool
	selfPlay        bool
	rangeParticles  int
	riverExact      int
	riverIterations int
	riverNodes      int
	riverTau        float64
	wtaTable        *wta.Table
	streetQuota     *streetQuota
	stackPool       []int
}

func collect(ctx context.Context, cfg collectConfig) error {
	if cfg.hands < 1 || cfg.workers < 1 || cfg.iteration < 1 || cfg.out == "" {
		return fmt.Errorf("invalid collection settings")
	}
	if err := os.MkdirAll(cfg.out, 0o755); err != nil {
		return err
	}
	if cfg.selfPlay {
		return collectSelfPlay(ctx, cfg)
	}
	if cfg.riverExact > 0 {
		return collectRiverExact(ctx, cfg)
	}
	if cfg.rangeParticles > 0 {
		return collectRange(ctx, cfg)
	}
	st := &stats{}
	c := newCollector(cfg.cap, st)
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
				doneCount := st.success.Load()
				if !cfg.successfulRoots {
					doneCount = st.attempts.Load()
				}
				fmt.Printf("progress attempts=%d success=%d nodes=%d rows=%d capped=%d aborted=%d fixed=%d br_seats=%d br_tables=%d br_pairs=%d br_newest=%d br_prev=%d br_older=%d hof=%d bots=%d elapsed=%s heap=%dMB\n",
					st.attempts.Load(), st.success.Load(), st.nodes.Load(), st.rows.Load(), st.capped.Load(), st.aborted.Load(), cfg.pool.fixedDraws.Load(),
					cfg.pool.brDraws.Load(), cfg.pool.brTables.Load(), cfg.pool.brPairs.Load(),
					cfg.pool.brNewest.Load(), cfg.pool.brPrevious.Load(), cfg.pool.brOlder.Load(),
					cfg.pool.hofDraws.Load(), cfg.pool.botDraws.Load(), elapsed, m.HeapAlloc>>20)
				if cfg.api != nil {
					cfg.api.status(hawkstore.Collect{Run: cfg.run, Iteration: cfg.iteration, Stage: "collect",
						Detail: "Hawk tournament roots", Done: int(doneCount), Total: cfg.hands,
						Hands: st.attempts.Load(), Roots: st.success.Load(), Nodes: st.nodes.Load(), Rows: st.rows.Load(),
						Capped: st.capped.Load(), Aborted: st.aborted.Load(), BR: cfg.pool.brTables.Load(),
						BRSeats: cfg.pool.brDraws.Load(), BRPairs: cfg.pool.brPairs.Load(),
						BRNewest: cfg.pool.brNewest.Load(), BRPrevious: cfg.pool.brPrevious.Load(), BROlder: cfg.pool.brOlder.Load(),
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
	var wg sync.WaitGroup
	var firstErr error
	var firstOnce sync.Once
	maxAttempts := int64(cfg.hands) * 5
	for wi := 0; wi < cfg.workers; wi++ {
		wg.Add(1)
		go func(wi int) {
			defer wg.Done()
			path := filepath.Join(cfg.out, fmt.Sprintf("worker-%05d.parquet", wi))
			budget := &cfr.DatasetBudget{Limit: 0}
			err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
				rng := poker.RNG(poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(wi), 17))
				for {
					if cfg.successfulRoots {
						if st.success.Load() >= int64(cfg.hands) {
							return nil
						}
					} else if st.attempts.Load() >= int64(cfg.hands) {
						return nil
					}
					attempt := st.attempts.Add(1)
					if cfg.successfulRoots && attempt > maxAttempts {
						return nil
					}
					if !cfg.successfulRoots && attempt > int64(cfg.hands) {
						return nil
					}
					seed := poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(wi), uint64(attempt), 1)
					hu := false
					if cfg.huMix > 0 {
						hu = rng.Float64() < cfg.huMix
					}
					seat := rng.IntN(poker.Seats)
					if hu {
						seat = rng.IntN(2)
					}
					target := targetHand(rng)
					table := cfg.pool.table(seat, rng)
					stack := 0
					if n := len(cfg.stackPool); n > 0 {
						stack = cfg.stackPool[rng.IntN(n)]
					}
					start := poker.New(cfg.rules, seed)
					if stack > 0 {
						start = poker.NewWithStack(cfg.rules, seed, stack)
					}
					if hu {
						pick := huStacks[rng.IntN(len(huStacks))]
						hero := pick[0]
						if stack > 0 {
							hero = hero * stack / cfg.rules.StartingStack
						}
						start = poker.NewHeadsUp(cfg.rules, seed, hero, rng.IntN(3))
					}
					var rows []cfr.Example
					var actions cfr.TraversalActions
					counts := &cfr.Counters{}
					if cfg.telemetry != nil {
						cfg.telemetry.attempt(target)
					}
					merged := newRolloutRows()
					complete := true
					var err error
					if cfg.brTournament {
						var est cfr.RootEstimate
						est, err = cfr.RegretRootScheduled(ctx, cfg.rules, seed, seat, cfg.iteration, table, nil, nil,
							cfr.RegretSchedule{Wide: true}, counts, func(e cfr.Example) error {
								rows = append(rows, e)
								return nil
							})
						if err != nil {
							complete = false
						} else if !est.Reached {
							complete = false
							st.unreached.Add(1)
						} else {
							for _, e := range rows {
								merged.add(e)
							}
						}
					} else {
						for rollout := 0; rollout < cfg.rollouts; rollout++ {
							rows = rows[:0]
							var est cfr.RootEstimate
							est, err = cfr.HandRegretRootFromRollout(ctx, cfg.rules, start, seed, seat, cfg.iteration, target, table, serialFork, counts, &actions, rollout, cfg.runouts,
								func(e cfr.Example) error {
									rows = append(rows, e)
									return nil
								})
							if err != nil {
								complete = false
								break
							}
							if !est.Reached {
								complete = false
								st.unreached.Add(1)
								break
							}
							for _, e := range rows {
								merged.add(e)
							}
						}
					}
					st.nodes.Add(int64(counts.Nodes.Load()))
					st.leaves.Add(int64(counts.Examples.Load()))
					if err != nil {
						if errors.Is(err, cfr.ErrFullRegretDepth) {
							st.depth.Add(1)
							st.aborted.Add(1)
							continue
						}
						return err
					}
					if !complete {
						st.partial.Add(1)
						st.aborted.Add(1)
						continue
					}
					if cfg.successfulRoots {
						reserved := false
						for {
							n := st.success.Load()
							if n >= int64(cfg.hands) {
								break
							}
							if st.success.CompareAndSwap(n, n+1) {
								reserved = true
								break
							}
						}
						if !reserved {
							continue
						}
					} else {
						st.success.Add(1)
					}
					st.mergeAdds.Add(int64(merged.adds))
					st.mergeUnique.Add(int64(merged.unique()))
					st.mergeMulti.Add(int64(merged.multi()))
					if cfg.telemetry != nil {
						cfg.telemetry.record(target, &actions)
					}
					for _, e := range merged.examples(cfg.iteration) {
						if !c.allow(e) {
							continue
						}
						if err := emit(e); err != nil {
							return err
						}
						st.rows.Add(1)
					}
				}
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
	fmt.Printf("hands=%d workers=%d attempts=%d roots=%d unreached=%d depth=%d partial=%d nodes=%d rows=%d capped=%d aborted=%d fixed=%d br_seats=%d br_tables=%d br_pairs=%d br_newest=%d br_prev=%d br_older=%d hof=%d bots=%d merged_adds=%d merged_unique=%d merged_multi=%d elapsed=%s\n",
		cfg.hands, cfg.workers, st.attempts.Load(), st.success.Load(), st.unreached.Load(), st.depth.Load(), st.partial.Load(),
		st.nodes.Load(), st.rows.Load(), st.capped.Load(), st.aborted.Load(),
		cfg.pool.fixedDraws.Load(), cfg.pool.brDraws.Load(), cfg.pool.brTables.Load(), cfg.pool.brPairs.Load(),
		cfg.pool.brNewest.Load(), cfg.pool.brPrevious.Load(), cfg.pool.brOlder.Load(),
		cfg.pool.hofDraws.Load(), cfg.pool.botDraws.Load(),
		st.mergeAdds.Load(), st.mergeUnique.Load(), st.mergeMulti.Load(), time.Since(start))

	return nil
}

// collectSelfPlay records every decision of a full teacher self-play
// tournament. Targets are the teacher's action probabilities, which the V3
// distillation path can consume directly.
func collectSelfPlay(ctx context.Context, cfg collectConfig) error {
	teacher := cfg.pool.current
	if teacher == nil {
		return fmt.Errorf("self-play needs a teacher policy")
	}
	var rows, done atomic.Int64
	start := time.Now()
	stop := make(chan struct{})
	go func() {
		t := time.NewTicker(5 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				fmt.Printf("progress tournaments=%d rows=%d elapsed=%s\n", done.Load(), rows.Load(), time.Since(start))
			}
		}
	}()
	defer close(stop)
	perWorker := (cfg.hands + cfg.workers - 1) / cfg.workers
	var wg sync.WaitGroup
	var firstErr error
	var firstOnce sync.Once
	for w := 0; w < cfg.workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			path := filepath.Join(cfg.out, fmt.Sprintf("worker-%05d.parquet", w))
			budget := &cfr.DatasetBudget{Limit: 0}
			err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
				rng := poker.RNG(poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(w), 771))
				for j := 0; j < perWorker; j++ {
					id := w*perWorker + j
					if id >= cfg.hands {
						return nil
					}
					s := poker.New(cfg.rules, poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(id), 1))
					for !s.Terminal() && s.Hand <= 512 {
						grid, legal := s.Grid()
						p, err := teacher.distribution(ctx, s)
						if err != nil {
							return err
						}
						target := make([]float32, poker.ActionCount)
						for i := range target {
							target[i] = float32(p[i])
						}
						ob, err := cfr.Observation(s)
						if err != nil {
							return err
						}
						if err := emit(cfr.Example{Observation: ob, Target: target, Iteration: int32(cfg.iteration)}); err != nil {
							return err
						}
						rows.Add(1)
						a := p.Sample(rng)
						if a < 0 || legal&(1<<a) == 0 {
							return fmt.Errorf("self-play sampled an illegal action")
						}
						s, err = s.Next(grid[a])
						if err != nil {
							return err
						}
					}
					done.Add(1)
				}
				return nil
			})
			if err != nil {
				firstOnce.Do(func() { firstErr = err })
			}
		}(w)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	fmt.Printf("self-play tournaments=%d workers=%d rows=%d elapsed=%s\n", done.Load(), cfg.workers, rows.Load(), time.Since(start))
	return nil
}

func observationStreet(obs []byte) int {
	var o wire.Observation
	if err := proto.Unmarshal(obs, &o); err != nil || len(o.Globals) == 0 {
		return -1
	}
	return int(o.Globals[0])
}

func reachPostflop(ctx context.Context, s poker.State, seat int, table cfr.Table, rng *rand.Rand, c *cfr.Counters) (poker.State, bool, error) {
	for !s.Terminal() {
		if s.Actor == seat && s.Street >= 1 {
			return s, true, nil
		}
		p, err := table[s.Actor](ctx, s, nil)
		if err != nil {
			return s, false, err
		}
		grid, legal := s.Grid()
		a := p.Sample(rng)
		if a < 0 || legal&(1<<a) == 0 {
			return s, false, fmt.Errorf("range prefix sampled an illegal action")
		}
		c.Nodes.Add(1)
		s, err = s.NextInHand(grid[a])
		if err != nil {
			return s, false, err
		}
	}
	return s, false, nil
}

func sampleRivals(view poker.SearchView, rng *rand.Rand) [poker.Seats][2]poker.Card {
	var rivals [poker.Seats][2]poker.Card
	used := make(map[poker.Card]bool)
	hero := view.HeroHand()
	used[hero[0]], used[hero[1]] = true, true
	for _, c := range view.Board() {
		used[c] = true
	}
	live := view.LiveSeats()
	for seat := 0; seat < poker.Seats; seat++ {
		if seat == view.Hero() || live&(1<<seat) == 0 {
			continue
		}
		for k := 0; k < 2; k++ {
			for {
				c := poker.Card(rng.IntN(52))
				if !used[c] {
					used[c] = true
					rivals[seat][k] = c
					break
				}
			}
		}
	}
	rivals[view.Hero()] = hero
	return rivals
}

func prefixLogLikelihood(ctx context.Context, view poker.SearchView, table cfr.Table, hero int, rivals [poker.Seats][2]poker.Card) (float64, error) {
	logw := 0.0
	for _, step := range view.Prefix() {
		if step.Seat == hero {
			continue
		}
		p, err := table[step.Seat](ctx, step.WithHand(rivals[step.Seat]), nil)
		if err != nil {
			return 0, err
		}
		prob := step.Probability(p)
		if !(prob > 0) {
			return math.Inf(-1), nil
		}
		logw += math.Log(prob)
	}
	return logw, nil
}

func selectParticles(logw []float64, n int, rng *rand.Rand) []int {
	if n > len(logw) {
		n = len(logw)
	}
	if n <= 0 {
		return nil
	}
	max := math.Inf(-1)
	for _, w := range logw {
		if w > max {
			max = w
		}
	}
	weights := make([]float64, len(logw))
	total := 0.0
	for i, w := range logw {
		if math.IsInf(max, -1) {
			weights[i] = 1
		} else {
			weights[i] = math.Exp(w - max)
		}
		total += weights[i]
	}
	if total == 0 {
		for i := range weights {
			weights[i] = 1
		}
		total = float64(len(weights))
	}
	out := make([]int, 0, n)
	for k := 0; k < n; k++ {
		if total <= 0 {
			break
		}
		u := rng.Float64() * total
		pick := -1
		for i, w := range weights {
			if w <= 0 {
				continue
			}
			u -= w
			if u <= 0 {
				pick = i
				break
			}
		}
		if pick < 0 {
			for i, w := range weights {
				if w > 0 {
					pick = i
					break
				}
			}
		}
		if pick < 0 {
			break
		}
		out = append(out, pick)
		total -= weights[pick]
		weights[pick] = 0
	}
	return out
}

func emitRange(ctx context.Context, cfg collectConfig, st *stats, c *collector, merged *rolloutRows, target int, actions *cfr.TraversalActions, emit func(cfr.Example) error) error {
	st.success.Add(1)
	if cfg.telemetry != nil {
		cfg.telemetry.attempt(target)
		cfg.telemetry.record(target, actions)
	}
	st.mergeAdds.Add(int64(merged.adds))
	st.mergeUnique.Add(int64(merged.unique()))
	st.mergeMulti.Add(int64(merged.multi()))
	examples := merged.examples(cfg.iteration)
	street := -1
	if cfg.streetQuota != nil {
		street = cfg.streetQuota.pick()
	}
	keep := examples[:0]
	for _, e := range examples {
		if street >= 0 && observationStreet(e.Observation) != street {
			continue
		}
		if c.allow(e) {
			keep = append(keep, e)
		}
	}
	if cfg.streetQuota != nil {
		cfg.streetQuota.record(street, len(keep))
	}
	for _, e := range keep {
		if err := emit(e); err != nil {
			return err
		}
		st.rows.Add(1)
	}
	return nil
}

// residentMB reports the process RSS, which is what the host actually pays and
// is not visible from the Go heap alone.
func residentMB() int64 {
	data, err := os.ReadFile("/proc/self/statm")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(data))
	if len(fields) < 2 {
		return 0
	}
	pages, err := strconv.ParseInt(fields[1], 10, 64)
	if err != nil {
		return 0
	}
	return pages * int64(os.Getpagesize()) >> 20
}

// collectRange scores postflop decisions against a particle posterior over
// opponent hands, while keeping preflop rows from the ordinary traversal.
func collectRange(ctx context.Context, cfg collectConfig) error {
	if cfg.rangeParticles < 1 {
		return fmt.Errorf("range particles must be positive")
	}
	st := &stats{}
	c := newCollector(cfg.cap, st)
	var done atomic.Int64
	var selectedN, worldsN, worldErrN, treeErrN atomic.Int64
	start := time.Now()
	if cfg.api != nil {
		cfg.api.stage(cfg.run, cfg.iteration, "collect", "Hawk range roots", 0, cfg.hands)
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
				elapsed := time.Since(start)
				var m runtime.MemStats
				runtime.ReadMemStats(&m)
				fmt.Printf("progress attempts=%d roots=%d rows=%d aborted=%d elapsed=%s heap=%dMB rss=%dMB goroutines=%d\n",
					done.Load(), st.success.Load(), st.rows.Load(), st.aborted.Load(), elapsed,
					m.HeapAlloc>>20, residentMB(), runtime.NumGoroutine())
				if cfg.api != nil {
					cfg.api.status(hawkstore.Collect{Run: cfg.run, Iteration: cfg.iteration, Stage: "collect",
						Detail: "Hawk range roots", Done: int(done.Load()), Total: cfg.hands,
						Hands: done.Load(), Roots: st.success.Load(), Nodes: st.nodes.Load(), Rows: st.rows.Load(),
						Capped: st.capped.Load(), Aborted: st.aborted.Load(), BR: cfg.pool.brTables.Load(),
						BRSeats: cfg.pool.brDraws.Load(), BRPairs: cfg.pool.brPairs.Load(),
						BRNewest: cfg.pool.brNewest.Load(), BRPrevious: cfg.pool.brPrevious.Load(), BROlder: cfg.pool.brOlder.Load(),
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
					seed := poker.Seed(cfg.seed, uint64(cfg.iteration), uint64(wi), uint64(j), 1)
					hu := false
					if cfg.huMix > 0 {
						hu = rng.Float64() < cfg.huMix
					}
					seat := rng.IntN(poker.Seats)
					if hu {
						seat = rng.IntN(2)
					}
					target := targetHand(rng)
					table := cfg.pool.table(seat, rng)
					stack := 0
					if n := len(cfg.stackPool); n > 0 {
						stack = cfg.stackPool[rng.IntN(n)]
					}
					startState := poker.New(cfg.rules, seed)
					if stack > 0 {
						startState = poker.NewWithStack(cfg.rules, seed, stack)
					}
					if hu {
						pick := huStacks[rng.IntN(len(huStacks))]
						startState = poker.NewHeadsUp(cfg.rules, seed, pick[0], rng.IntN(3))
					}
					counts := &cfr.Counters{}
					var actions cfr.TraversalActions
					var baseRows []cfr.Example
					estBase, err := cfr.HandRegretRootFromRollout(ctx, cfg.rules, startState, seed, seat, cfg.iteration, target, table, serialFork, counts, &actions, 0, cfg.runouts,
						func(e cfr.Example) error {
							if observationStreet(e.Observation) == 0 {
								baseRows = append(baseRows, e)
							}
							return nil
						})
					if err != nil {
						if errors.Is(err, cfr.ErrFullRegretDepth) {
							st.aborted.Add(1)
							continue
						}
						return err
					}
					if !estBase.Reached {
						st.aborted.Add(1)
						continue
					}
					merged := newRolloutRows()
					for _, e := range baseRows {
						merged.add(e)
					}
					s, reached, err := cfr.RegretHandStart(ctx, startState, seed, seat, target, table, counts)
					if err != nil || !reached {
						st.nodes.Add(int64(counts.Nodes.Load()))
						st.leaves.Add(int64(counts.Examples.Load()))
						if merged.adds > 0 {
							if err := emitRange(ctx, cfg, st, c, merged, target, &actions, emit); err != nil {
								return err
							}
						} else {
							st.aborted.Add(1)
						}
						continue
					}
					post, ok, err := reachPostflop(ctx, s, seat, table, poker.RNG(poker.Seed(seed, 31, uint64(seat))), counts)
					if err != nil {
						return err
					}
					if !ok {
						st.nodes.Add(int64(counts.Nodes.Load()))
						st.leaves.Add(int64(counts.Examples.Load()))
						if merged.adds > 0 {
							if err := emitRange(ctx, cfg, st, c, merged, target, &actions, emit); err != nil {
								return err
							}
						} else {
							st.aborted.Add(1)
						}
						continue
					}
					view, err := post.SearchPublic()
					if err != nil {
						st.nodes.Add(int64(counts.Nodes.Load()))
						st.leaves.Add(int64(counts.Examples.Load()))
						if merged.adds > 0 {
							if err := emitRange(ctx, cfg, st, c, merged, target, &actions, emit); err != nil {
								return err
							}
						} else {
							st.aborted.Add(1)
						}
						continue
					}
					k := cfg.rangeParticles
					rivalsList := make([][poker.Seats][2]poker.Card, k)
					logw := make([]float64, k)
					// Particle zero is the deal that actually happened, as in the
					// reference particle filter.
					rivalsList[0] = trueRivals(post, view)
					for pi := 0; pi < k; pi++ {
						if pi > 0 {
							rivalsList[pi] = sampleRivals(view, poker.RNG(poker.Seed(seed, 41, uint64(pi))))
						}
						lw, err := prefixLogLikelihood(ctx, view, table, seat, rivalsList[pi])
						if err != nil {
							return err
						}
						logw[pi] = lw
					}
					selected := selectStratified(logw, cfg.rollouts, poker.RNG(poker.Seed(seed, 43, uint64(seat))))
					selectedN.Add(int64(len(selected)))
					worlds := 0
					for draw, idx := range selected {
						world, err := view.World(rivalsList[idx], poker.Seed(seed, 51, uint64(draw)))
						if err != nil {
							worldErrN.Add(1)
							continue
						}
						var rows []cfr.Example
						est, err := cfr.HandRegretRootAt(ctx, cfg.rules, world, seed, seat, cfg.iteration, target, table, serialFork, counts, &actions, draw, cfg.runouts,
							func(e cfr.Example) error {
								rows = append(rows, e)
								return nil
							})
						if err != nil {
							treeErrN.Add(1)
							if errors.Is(err, cfr.ErrFullRegretDepth) {
								continue
							}
							return err
						}
						if !est.Reached {
							continue
						}
						for _, e := range rows {
							merged.add(e)
						}
						worldsN.Add(1)
						worlds++
					}
					st.nodes.Add(int64(counts.Nodes.Load()))
					st.leaves.Add(int64(counts.Examples.Load()))
					if worlds == 0 && merged.adds == 0 {
						st.aborted.Add(1)
						continue
					}
					if err := emitRange(ctx, cfg, st, c, merged, target, &actions, emit); err != nil {
						return err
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
	fmt.Printf("range-particles=%d hands=%d workers=%d roots=%d rows=%d aborted=%d selected=%d worlds=%d world_err=%d tree_err=%d elapsed=%s\n",
		cfg.rangeParticles, cfg.hands, cfg.workers, st.success.Load(), st.rows.Load(), st.aborted.Load(),
		selectedN.Load(), worldsN.Load(), worldErrN.Load(), treeErrN.Load(), time.Since(start))
	return nil
}

func findBRs(dir string, limit int, exclude string) []string {
	if dir == "" || limit < 1 {
		return nil
	}
	if limit > 3 {
		limit = 3
	}
	var excludeSum [32]byte
	if exclude != "" {
		if data, err := os.ReadFile(exclude); err == nil {
			excludeSum = sha256.Sum256(data)
		}
	}
	matches, _ := filepath.Glob(filepath.Join(dir, "*.pt"))
	type entry struct {
		path string
		mod  time.Time
		sum  [32]byte
		iter int
	}
	entries := make([]entry, 0, len(matches))
	for _, path := range matches {
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		sum := sha256.Sum256(data)
		if exclude != "" && sum == excludeSum {
			continue
		}
		info, err := os.Stat(path)
		if err != nil {
			continue
		}
		iter := -1
		parts := strings.Split(strings.TrimSuffix(filepath.Base(path), ".pt"), "-")
		for i := len(parts) - 1; i >= 0; i-- {
			if n, err := strconv.Atoi(parts[i]); err == nil {
				iter = n
				break
			}
		}
		entries = append(entries, entry{path: path, mod: info.ModTime(), sum: sum, iter: iter})
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].iter != entries[j].iter {
			return entries[i].iter > entries[j].iter
		}
		return entries[i].mod.After(entries[j].mod)
	})
	out := make([]string, 0, limit)
	seen := make(map[[32]byte]bool)
	for _, item := range entries {
		if seen[item.sum] {
			continue
		}
		seen[item.sum] = true
		out = append(out, item.path)
		if len(out) >= limit {
			break
		}
	}
	return out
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
	// Optional heap profiling: the collector is long-lived and its resident set
	// has to stay bounded, so a live profile is the only way to tell a real
	// retention from GC drift.
	if addr := os.Getenv("HAWK_PPROF"); addr != "" {
		go func() {
			if err := http.ListenAndServe(addr, nil); err != nil {
				fmt.Fprintf(os.Stderr, "hawk-collect: pprof %v\n", err)
			}
		}()
	}
	var (
		python        = flag.String("python", "", "Python executable")
		model         = flag.String("model", "", "current V2 TorchScript policy")
		a2            = flag.String("a2", "", "A2-I236 baseline TorchScript policy")
		br            = flag.String("br", "", "optional BR TorchScript policy")
		hofDir        = flag.String("hof-dir", "", "directory with archived V2 bundles")
		hofLimit      = flag.Int("hof-limit", 3, "maximum number of Hall of Fame policies to load")
		out           = flag.String("out", "", "output directory for Parquet shards")
		opponents     = flag.String("opponents", "mixed", "opponent pool: mixed (65/25/10) or v2 (both opponents are --a2)")
		hands         = flag.Int("hands", 50000, "number of tournament roots")
		workers       = flag.Int("workers", 512, "concurrent roots")
		priceLanes    = flag.Int("price-lanes", 0, "concurrent world evaluations (0: same as workers)")
		iteration     = flag.Int("iteration", 1, "iteration number written into every row")
		seed          = flag.Uint64("seed", 424242, "master seed")
		capRows       = flag.Int("cap", 10, "maximum rows per info-state")
		device        = flag.String("device", "cuda", "policy server device")
		apiURL        = flag.String("api", "", "optional Hawk dashboard API")
		runID         = flag.String("run", "vr-hawk-v24", "Hawk run id")
		brTourn       = flag.Bool("br-tournament", false, "collect BR targets with tournament-win continuation")
		rollouts      = flag.Int("rollouts", 1, "paired opponent samples per root")
		runouts       = flag.Int("runouts", 1, "all-in board runouts per settlement")
		huMix         = flag.Float64("hu-mix", 0, "fraction of roots starting from inherited heads-up stacks")
		successful    = flag.Bool("successful-roots", false, "count only completed target-hand roots against --hands")
		selfPlay      = flag.Bool("self-play", false, "record every teacher decision in full tournaments")
		rangeParts    = flag.Int("range-particles", 0, "postflop opponent-card particles per target hand")
		br6           = flag.Bool("br6", false, "fixed argmax opponent; 70% greedy BR behavior with raw training priors")
		decisionRoots = flag.Int("decision-roots", 0, "training decisions plus tour-disjoint validation")
		reuseRows     = flag.String("reuse-decisions", "", "verified complete shards from an identical decision run")
		population    = flag.String("population", "", "frozen population archive for mixed tables")
		generation    = flag.Int("population-generation", 0, "frozen parent generation (0..4)")
		retainBR2     = flag.Bool("retain-br2", false, "retain BR2 in generation 3 or 4")
		retainBR1     = flag.Bool("retain-br1", false, "use BR1 if BR2 failed promotion in generation 2")
		rulesPath     = flag.String("rules", "config/spin3x4-vr.json", "tournament rules and blind schedule")
		bootstrap     = flag.Int("bootstrap-tours", 0, "record teacher decisions and WTA boundaries")
		riverExact    = flag.Int("river-exact", 0, "collect solved HU river targets instead of rollouts")
		riverIters    = flag.Int("river-iterations", 64, "CFR+ passes per solved river target")
		riverNodesN   = flag.Int("river-nodes", 256, "river tree node cap for solved targets")
		riverTauF     = flag.Float64("river-tau", 0.05, "temperature turning solved values into a target")
		riverInTarget = flag.Bool("river-in-target", false, "solve river decisions exactly inside the target walk")
		riverHands    = flag.Int("river-hands", 32, "hands solved per river subgame when using --river-in-target")
		riverEval     = flag.String("river-eval", "policy", "river continuation: policy (on-policy tree walk) or cfr (subgame equilibrium)")
		riverDepth    = flag.Int("river-depth", 6, "on-policy river walk depth before a check-down tail")
		wtaPath       = flag.String("wta-table", "", "win-probability table for terminal values")
		wtaNetPath    = flag.String("wta-net", "", "residual win-probability network evaluated per runout")
		streetQuotas  = flag.String("street-quotas", "", "target street mix in percent, e.g. 32,24,22,22")
		stackPoolFlag = flag.String("stack-pool", "", "comma separated starting stacks, e.g. 300,500")
		brDir         = flag.String("br-dir", "", "directory with ready BR checkpoints")
		brLimit       = flag.Int("br-limit", 3, "maximum BR checkpoints to load")
		criticPath    = flag.String("critic", "", "TorchScript advantage critic to blend into every target")
		currentShare  = flag.Float64("current-share", 0.60, "opponent seat probability for the current policy")
		brShare       = flag.Float64("br-share", 0.25, "opponent seat probability for the BR pool")
		hofShare      = flag.Float64("hof-share", 0.10, "opponent seat probability for Hall of Fame")
		brWeightsFlag = flag.String("br-weights", "0.5,0.3,0.2", "BR pool weights, newest first")
		poolSocket    = flag.String("pool-socket", "", "hawk-daemon socket serving every model from one process")
		criticW       = flag.Float64("critic-blend", 0.5, "weight of the critic against the rollout advantage")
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
	if *poolSocket == "" {
		*poolSocket = os.Getenv("HAWK_POOL_SOCKET")
	}
	if *poolSocket != "" {
		var perr error
		modelPool, perr = hawkpool.Dial(*poolSocket)
		if perr != nil {
			panic(perr)
		}
		defer modelPool.Close()
	}
	rules, err := poker.LoadRules(*rulesPath)
	if err != nil {
		panic(err)
	}
	rules.ExactBlindClock = true
	quota, qerr := newStreetQuota(*streetQuotas)
	if qerr != nil {
		panic(qerr)
	}
	if quota != nil {
		fmt.Fprintf(os.Stderr, "hawk-collect: street quotas %s\n", *streetQuotas)
	}
	var stackPool []int
	for _, part := range strings.Split(*stackPoolFlag, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		v, perr := strconv.Atoi(part)
		if perr != nil || v <= 0 {
			panic(fmt.Sprintf("invalid stack pool entry %q", part))
		}
		stackPool = append(stackPool, v)
	}
	if len(stackPool) > 0 {
		fmt.Fprintf(os.Stderr, "hawk-collect: starting stacks %v\n", stackPool)
	}
	var wtaTable *wta.Table
	if *wtaPath != "" {
		wtaTable, err = wta.Load(*wtaPath)
		if err != nil {
			panic(err)
		}
		cfr.SetWTA(wtaTable)
		fmt.Fprintf(os.Stderr, "hawk-collect: WTA terminal values from %s\n", *wtaPath)
	}
	var net *wta.Net
	if *wtaNetPath != "" {
		var nerr error
		net, nerr = wta.LoadNet(*wtaNetPath)
		if nerr != nil {
			panic(nerr)
		}
		cfr.SetWTANet(net, rules.TotalChips())
		fmt.Fprintf(os.Stderr, "hawk-collect: WTA residual network from %s\n", *wtaNetPath)
	}
	if *currentShare < 0 || *brShare < 0 || *hofShare < 0 || *currentShare+*brShare+*hofShare > 1.0001 {
		fmt.Fprintln(os.Stderr, "--current-share, --br-share and --hof-share must be non-negative and sum to at most one")
		os.Exit(2)
	}
	weights := brWeights
	for i, part := range strings.Split(*brWeightsFlag, ",") {
		if i >= 3 || strings.TrimSpace(part) == "" {
			break
		}
		v, perr := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if perr != nil || v < 0 {
			fmt.Fprintln(os.Stderr, "--br-weights must be three non-negative numbers")
			os.Exit(2)
		}
		weights[i] = v
	}

	makeAgent := func(path, name string) (*agent, error) {
		o, err := newOracle(*python, path, *device)
		if err != nil {
			return nil, err
		}
		b := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
		return &agent{name: name, broker: b, oracle: o}, nil
	}
	current, err := makeAgent(*model, "current")
	if err != nil {
		panic(err)
	}
	baseline, err := makeAgent(*a2, "a2")
	if err != nil {
		panic(err)
	}
	var brAgents []*agent
	var brPaths []string
	if *br != "" {
		a, err := makeAgent(*br, "br-current")
		if err != nil {
			panic(err)
		}
		brAgents = append(brAgents, a)
		brPaths = append(brPaths, *br)
	}
	brSlots := *brLimit
	if brSlots > 3 {
		brSlots = 3
	}
	if *br != "" && brSlots > 0 {
		brSlots--
	}
	for i, path := range findBRs(*brDir, brSlots, *br) {
		a, err := makeAgent(path, fmt.Sprintf("br-%d", i))
		if err != nil {
			panic(err)
		}
		brAgents = append(brAgents, a)
		brPaths = append(brPaths, path)
	}
	if len(brAgents) > 0 {
		fmt.Fprintf(os.Stderr, "br-pool models=%d paths=%v\n", len(brAgents), brPaths)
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
	p := &pool{current: current, a2: baseline, br: brAgents, hof: hof, bots: bots, fixedV2: *opponents == "v2",
		currentShare: *currentShare, brShare: *brShare, hofShare: *hofShare, brWeights: weights}
	d := decisionCollector{rules: rules, pool: p, net: net, seed: *seed, workers: *workers, particles: *rangeParts, runouts: *runouts, depth: *riverDepth}
	if *br6 {
		if !rules.Grid10 || !p.fixedV2 || *population != "" || (*bootstrap == 0 && *decisionRoots == 0) || *reuseRows != "" {
			panic("BR6 requires fresh Grid10 bootstrap or decision collection against fixed v2")
		}
		d.br6 = true
	}
	if *population != "" {
		if modelPool == nil || p.fixedV2 || (*bootstrap == 0 && *decisionRoots == 0) {
			panic("population requires shared daemon and mixed decision or bootstrap mode")
		}
		if *generation < 0 || *generation > 4 || (*retainBR1 && *generation != 2) ||
			(*retainBR2 && *generation < 3) || (*generation >= 3 && !rules.Grid10) {
			panic("invalid population generation")
		}
		d.generation = *generation
		d.retainBR1 = *retainBR1
		d.retainBR2 = *retainBR2
		profile, _, _ := d.populationProfile()
		d.population = map[string]*agent{"self": current, profile[1]: baseline}
		if *model == *a2 {
			d.population[profile[1]] = current
		}
		for _, name := range profile[2:] {
			a, err := makeAgent(filepath.Join(*population, name+".pt"), name)
			if err != nil {
				panic(err)
			}
			d.population[name] = a
		}
	}
	if *bootstrap != 0 {
		if *bootstrap < 1 || *decisionRoots != 0 || (!p.fixedV2 && d.population == nil) {
			panic("invalid bootstrap configuration")
		}
		if err := d.bootstrap(context.Background(), *out, *bootstrap); err != nil {
			panic(err)
		}
		return
	}
	if *decisionRoots != 0 {
		if *priceLanes < 0 || *priceLanes > 4096 {
			panic("price-lanes must be in 0..4096")
		}
		d.priceLanes = *priceLanes
		d.reuseRows = *reuseRows
		if (!p.fixedV2 && d.population == nil) || *decisionRoots < 100 || *rangeParts < 2 || *runouts < 1 || *riverDepth < 1 || net == nil || len(stackPool) > 0 || quota != nil {
			panic("decision roots require v2 or population, >=100 decisions, >=2 particles, positive runouts/depth and WTA; uses 500-stack and internal quotas")
		}
		if err := d.collect(context.Background(), *out, *decisionRoots); err != nil {
			panic(err)
		}
		return
	}
	api := newAPIClient(*apiURL, *runID)
	tm := newTelemetry()
	if *criticPath != "" {
		fmt.Fprintln(os.Stderr, "hawk-collect: --critic is ignored; set HAWK_TRAIN_CRITIC=1 so the trainer mixes it in memory")
	}
	if *riverInTarget {
		resolver, rerr := river.New(river.Config{Iterations: *riverIters, MaxNodes: *riverNodesN,
			MaxLikelihood: 16000, Workers: 4, Blend: 1, Hands: *riverHands, EvalDepth: *riverDepth})
		if rerr != nil {
			panic(rerr)
		}
		mode := *riverEval
		if mode != "policy" && mode != "cfr" {
			panic(fmt.Errorf("unknown --river-eval %q", mode))
		}
		cfr.SetRiverValues(func(state poker.State, seat int) ([poker.ActionCount]float64, bool) {
			var (
				values [poker.ActionCount]float64
				ok     bool
				err    error
			)
			if mode == "policy" {
				values, ok, err = resolver.Evaluate(context.Background(), state, current.cfrAgent(), current)
			} else {
				values, ok, err = resolver.SolveValues(context.Background(), state, current.cfrAgent(), current)
			}
			if err != nil || !ok {
				return [poker.ActionCount]float64{}, false
			}
			return values, true
		})
		fmt.Fprintf(os.Stderr, "hawk-collect: river %s in target, %d hands, depth %d\n", mode, *riverHands, *riverDepth)
	}
	_ = criticW
	if err := collect(context.Background(), collectConfig{
		rules: rules, pool: p, hands: *hands, workers: *workers, iteration: *iteration,
		seed: *seed, out: *out, cap: *capRows, telemetry: tm, api: api, run: *runID, brTournament: *brTourn,
		rollouts: *rollouts, runouts: *runouts, huMix: *huMix, successfulRoots: *successful, selfPlay: *selfPlay, rangeParticles: *rangeParts,
		riverExact: *riverExact, riverIterations: *riverIters, riverNodes: *riverNodesN, riverTau: *riverTauF,
		wtaTable:    wtaTable,
		streetQuota: quota,
		stackPool:   stackPool,
	}); err != nil {
		panic(err)
	}
}
