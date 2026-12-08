package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/protobuf/proto"
	"pokerlab/internal/batchbroker"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/wire"
)

type oracle struct {
	cmd                 *exec.Cmd
	in                  *bufio.Writer
	out                 *bufio.Scanner
	mu                  sync.Mutex
	cache               map[string][6]float32
	hits, sent, batches int
}

func newOracle(python, model string) (*oracle, error) {
	cmd := exec.Command(python, "-B", "-m", "neural_agent.vr.hawk_policy_server", model, "--device", "cuda")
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
func (o *oracle) Close() { _ = o.in.Flush(); _ = o.cmd.Process.Kill(); _ = o.cmd.Wait() }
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

type stats struct{ nodes, leaves, calls, rows, capped int }
type collector struct {
	mu   sync.Mutex
	w    *bufio.Writer
	seen map[[32]byte]int
	cap  int
	st   *stats
}

func (c *collector) flush() { c.mu.Lock(); defer c.mu.Unlock(); _ = c.w.Flush() }
func (c *collector) record(obs []byte, target [6]float32) {
	h := sha256.Sum256(obs)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.seen[h] >= c.cap {
		c.st.capped++
		return
	}
	c.seen[h]++
	b, _ := json.Marshal(struct {
		O string     `json:"o"`
		A [6]float32 `json:"a"`
	}{base64.StdEncoding.EncodeToString(obs), target})
	_, _ = c.w.Write(append(b, '\n'))
	c.st.rows++
}

// 0 is the current V2, 6 is A2 I236, 1..5 are scripted bots.
func probabilities(ctx context.Context, kind uint8, obs []byte, v2, a2 *batchbroker.Broker, bot *wire.Observation) ([6]float64, error) {
	if kind == 0 || kind == 6 {
		b := v2
		if kind == 6 {
			b = a2
		}
		res, e := b.Infer(ctx, batchbroker.Request{Observation: obs})
		if e != nil {
			return [6]float64{}, e
		}
		p := [6]float64{}
		for i, v := range res.Values {
			p[i] = float64(v)
		}
		return p, nil
	}
	d, e := vr.ScriptedBot(ctx, kind, bot)
	if e != nil {
		return [6]float64{}, e
	}
	p := [6]float64{}
	for i, v := range d {
		p[i] = v
	}
	return p, nil
}

func sample(ctx context.Context, s poker.State, kind uint8, v2, a2 *batchbroker.Broker, rng *rand.Rand, st *stats) (int, error) {
	o, e := proto.Marshal(s.Observation())
	if e != nil {
		return 0, e
	}
	p, e := probabilities(ctx, kind, o, v2, a2, s.Observation())
	if e != nil {
		return 0, e
	}
	st.calls++
	_, legal := s.Grid()
	var total float64
	d := vr.Distribution{}
	for i, v := range p {
		if legal&(1<<i) != 0 {
			d[i] = v
			total += v
		}
	}
	if total <= 0 {
		return 0, fmt.Errorf("empty policy")
	}
	for i := range d {
		d[i] /= total
	}
	return vr.Draw(d, legal, rng.Float64())
}

func external(ctx context.Context, s poker.State, types [poker.Seats]uint8, start [poker.Seats]int, v2, a2 *batchbroker.Broker, rng *rand.Rand, c *collector) (float64, error) {
	c.st.nodes++
	if s.Terminal() {
		c.st.leaves++
		return float64(s.Players[0].Stack-start[0]) / 1500, nil
	}
	grid, legal := s.Grid()
	if s.Actor == 0 {
		o, e := proto.Marshal(s.Observation())
		if e != nil {
			return 0, e
		}
		p, e := probabilities(ctx, 0, o, v2, a2, s.Observation())
		if e != nil {
			return 0, e
		}
		c.st.calls++
		var total float64
		sigma := [6]float64{}
		for i, v := range p {
			if legal&(1<<i) != 0 {
				sigma[i] = v
				total += v
			}
		}
		if total <= 0 {
			return 0, fmt.Errorf("empty traverser policy")
		}
		values := [6]float64{}
		mean := 0.
		for i := range grid {
			if legal&(1<<i) == 0 {
				continue
			}
			next, e := s.NextInHand(grid[i])
			if e != nil {
				return 0, e
			}
			v, e := external(ctx, next, types, start, v2, a2, rng, c)
			if e != nil {
				return 0, e
			}
			values[i] = v
			mean += sigma[i] / total * v
		}
		target := [6]float32{}
		for i := range grid {
			if legal&(1<<i) != 0 {
				target[i] = float32(values[i] - mean)
			}
		}
		c.record(o, target)
		return mean, nil
	}
	slot, e := sample(ctx, s, types[s.Actor], v2, a2, rng, c.st)
	if e != nil {
		return 0, e
	}
	next, e := s.NextInHand(grid[slot])
	if e != nil {
		return 0, e
	}
	return external(ctx, next, types, start, v2, a2, rng, c)
}

func playout(ctx context.Context, s poker.State, types [poker.Seats]uint8, v2, a2 *batchbroker.Broker, rng *rand.Rand, st *stats) (poker.State, error) {
	for !s.Terminal() {
		grid, _ := s.Grid()
		slot, e := sample(ctx, s, types[s.Actor], v2, a2, rng, st)
		if e != nil {
			return s, e
		}
		s, e = s.NextInHand(grid[slot])
		if e != nil {
			return s, e
		}
	}
	return s, nil
}

func main() {
	if len(os.Args) < 6 || len(os.Args) > 7 {
		fmt.Fprintln(os.Stderr, "usage: hawk-collect PY V2 A2 OUT [WORKERS]")
		os.Exit(2)
	}
	py, v2m, a2m, out := os.Args[1], os.Args[2], os.Args[3], os.Args[4]
	workers := 512
	if len(os.Args) == 7 {
		fmt.Sscan(os.Args[5], &workers)
	}
	if workers < 1 {
		workers = 1
	}
	rules, e := poker.LoadRules("config/spin3x4-vr.json")
	if e != nil {
		panic(e)
	}
	rules.ExactBlindClock = true
	o2, e := newOracle(py, v2m)
	if e != nil {
		panic(e)
	}
	defer o2.Close()
	oa, e := newOracle(py, a2m)
	if e != nil {
		panic(e)
	}
	defer oa.Close()
	b2 := batchbroker.New(o2, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
	defer b2.Close()
	ba := batchbroker.New(oa, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
	defer ba.Close()
	f, e := os.Create(out)
	if e != nil {
		panic(e)
	}
	w := bufio.NewWriterSize(f, 1<<20)
	defer f.Close()
	st := &stats{}
	c := &collector{w: w, seen: make(map[[32]byte]int), cap: 10, st: st}
	const hands = 20000
	var done atomic.Int64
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
				var m runtime.MemStats
				runtime.ReadMemStats(&m)
				fmt.Printf("progress hands=%d nodes=%d rows=%d capped=%d elapsed=%s heap=%dMB\n", done.Load(), st.nodes, st.rows, st.capped, time.Since(start), m.HeapAlloc>>20)
			}
		}
	}()
	var wg sync.WaitGroup
	for wi := 0; wi < workers; wi++ {
		wg.Add(1)
		go func(wi int) {
			defer wg.Done()
			rng := poker.RNG(poker.Seed(424242, uint64(wi), 7))
			var state poker.State
			var boundary poker.HandBoundary
			for {
				n := done.Add(1)
				if n > hands {
					return
				}
				if state.Players[0].Stack == 0 || boundary.Hand == 0 {
					boundary, state = poker.FirstTournamentHand(rules, poker.Seed(424242, uint64(wi), uint64(n), 1))
				}
				types := [poker.Seats]uint8{0, 0, 0}
				switch n % 100 {
				case 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89:
					types[1+int(rng.IntN(2))] = uint8(1 + rng.IntN(vr.ScriptedBots))
				case 90, 91, 92, 93, 94, 95, 96, 97, 98, 99:
					types[1+int(rng.IntN(2))] = 6
				}
				var stacks [poker.Seats]int
				for j := range stacks {
					stacks[j] = state.Players[j].Stack
				}
				if _, e := external(context.Background(), state, types, stacks, b2, ba, rng, c); e != nil {
					panic(e)
				}
				settled, e := playout(context.Background(), state, types, b2, ba, rng, st)
				if e != nil {
					panic(e)
				}
				boundary, state, e = settled.FollowingTournamentHand()
				if e != nil {
					panic(e)
				}
				if n%1000 == 0 {
					c.flush()
				}
			}
		}(wi)
	}
	wg.Wait()
	close(stop)
	if e := w.Flush(); e != nil {
		panic(e)
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	queries := o2.hits + o2.sent + oa.hits + oa.sent
	fmt.Printf("hands=%d workers=%d nodes=%d leaves=%d queries=%d batches=%d cache_hits=%d rows=%d capped=%d elapsed=%s heap=%dMB sys=%dMB\n", hands, workers, st.nodes, st.leaves, queries, o2.batches+oa.batches, o2.hits+oa.hits, st.rows, st.capped, time.Since(start), m.HeapAlloc>>20, m.Sys>>20)
	_ = runtime.MemStats{}
}
