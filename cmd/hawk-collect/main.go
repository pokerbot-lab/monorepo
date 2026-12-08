package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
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
	scanner := bufio.NewScanner(out)
	scanner.Buffer(make([]byte, 1<<20), 64<<20)
	return &oracle{cmd: cmd, in: bufio.NewWriterSize(in, 1<<20), out: scanner, cache: make(map[string][6]float32)}, nil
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
	if _, err := o.in.Write(append(b, '\n')); err != nil {
		return nil, err
	}
	if err := o.in.Flush(); err != nil {
		return nil, err
	}
	if !o.out.Scan() {
		return nil, fmt.Errorf("policy server closed")
	}
	var res struct {
		Rows  [][6]float32 `json:"rows"`
		Error string       `json:"error"`
	}
	if err := json.Unmarshal(o.out.Bytes(), &res); err != nil {
		return nil, err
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

func (c *collector) flush() {
	c.mu.Lock()
	defer c.mu.Unlock()
	_ = c.w.Flush()
}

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

func walk(ctx context.Context, s poker.State, traverser int, start [poker.Seats]int, rng *rand.Rand, broker *batchbroker.Broker, c *collector) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	c.st.nodes++
	if s.Terminal() {
		c.st.leaves++
		return float64(s.Players[traverser].Stack-start[traverser]) / 1500, nil
	}
	grid, legal := s.Grid()
	if s.Actor == traverser {
		obs, err := proto.Marshal(s.Observation())
		if err != nil {
			return 0, err
		}
		res, err := broker.Infer(ctx, batchbroker.Request{Key: string(obs), Observation: obs})
		if err != nil {
			return 0, err
		}
		c.st.calls++
		sigma := [6]float64{}
		var total float64
		for i, v := range res.Values {
			sigma[i] = float64(v)
			if legal&(1<<i) != 0 {
				total += sigma[i]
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
			next, err := s.NextInHand(grid[i])
			if err != nil {
				return 0, err
			}
			v, err := walk(ctx, next, traverser, start, rng, broker, c)
			if err != nil {
				return 0, err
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
		c.record(obs, target)
		return mean, nil
	}
	obs, err := proto.Marshal(s.Observation())
	if err != nil {
		return 0, err
	}
	res, err := broker.Infer(ctx, batchbroker.Request{Key: string(obs), Observation: obs})
	if err != nil {
		return 0, err
	}
	c.st.calls++
	p := [6]float64{}
	var total float64
	for i, v := range res.Values {
		p[i] = float64(v)
		if legal&(1<<i) != 0 {
			total += p[i]
		}
	}
	if total <= 0 {
		return 0, fmt.Errorf("empty opponent policy")
	}
	d := vr.Distribution{}
	for i := range d {
		d[i] = p[i] / total
	}
	slot, err := vr.Draw(d, legal, rng.Float64())
	if err != nil {
		return 0, err
	}
	next, err := s.NextInHand(grid[slot])
	if err != nil {
		return 0, err
	}
	return walk(ctx, next, traverser, start, rng, broker, c)
}

func main() {
	if len(os.Args) < 4 || len(os.Args) > 5 {
		fmt.Fprintln(os.Stderr, "usage: hawk-collect PYTHON MODEL OUT [WORKERS]")
		os.Exit(2)
	}
	python, model, out := os.Args[1], os.Args[2], os.Args[3]
	workers := 4096
	if len(os.Args) == 5 {
		fmt.Sscan(os.Args[4], &workers)
	}
	if workers < 1 {
		workers = 1
	}
	rules, err := poker.LoadRules("config/spin3x4-vr.json")
	if err != nil {
		panic(err)
	}
	rules.ExactBlindClock = true
	o, err := newOracle(python, model)
	if err != nil {
		panic(err)
	}
	defer o.Close()
	broker := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
	defer broker.Close()
	f, err := os.Create(out)
	if err != nil {
		panic(err)
	}
	w := bufio.NewWriterSize(f, 1<<20)
	defer f.Close()
	const hands = 20000
	if workers > hands {
		workers = hands
	}
	st := &stats{}
	c := &collector{w: w, seen: make(map[[32]byte]int), cap: 10, st: st}
	jobs := make(chan int)
	var wg sync.WaitGroup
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
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := poker.RNG(poker.Seed(424242, uint64(w), 7))
			for id := range jobs {
				s := poker.New(rules, poker.Seed(424242, uint64(w), uint64(id), 1))
				var stacks [poker.Seats]int
				for j := range stacks {
					stacks[j] = s.Players[j].Stack
				}
				if _, err := walk(context.Background(), s, 0, stacks, rng, broker, c); err != nil {
					panic(err)
				}
				if n := done.Add(1); n%1000 == 0 {
					c.flush()
				}
			}
		}(w)
	}
	for i := 0; i < hands; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	close(stop)
	if err := w.Flush(); err != nil {
		panic(err)
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	queries := o.hits + o.sent
	fmt.Printf("hands=%d workers=%d nodes=%d leaves=%d queries=%d batches=%d mean_batch=%.2f cache_hits=%d hit=%.1f%% rows=%d capped=%d elapsed=%s heap=%dMB sys=%dMB\n",
		hands, workers, st.nodes, st.leaves, queries, o.batches, float64(queries)/float64(max(1, o.batches)), o.hits,
		100*float64(o.hits)/float64(max(1, queries)), st.rows, st.capped, time.Since(start), m.HeapAlloc>>20, m.Sys>>20)
	_ = binary.LittleEndian
}
