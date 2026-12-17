package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"runtime"
	"sync"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/batchbroker"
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
	return &oracle{cmd: cmd, in: bufio.NewWriter(in), out: scanner, cache: make(map[string][poker.ActionCount]float32)}, nil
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
	req := struct {
		ID           int      `json:"id"`
		Observations []string `json:"observations"`
	}{o.sent, obs}
	b, _ := json.Marshal(req)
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
		Rows  [][poker.ActionCount]float32 `json:"rows"`
		Error string                       `json:"error"`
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

type stats struct{ nodes, leaves, calls int }

func walk(ctx context.Context, s poker.State, traverser int, start [poker.Seats]int, rng *rand.Rand, broker *batchbroker.Broker, st *stats) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	st.nodes++
	if s.Terminal() {
		st.leaves++
		return float64(s.Players[traverser].Stack-start[traverser]) / 1500, nil
	}
	grid, legal := s.Grid()
	if s.Actor == traverser {
		var sum float64
		n := 0
		for i := range grid {
			if legal&(1<<i) == 0 {
				continue
			}
			next, err := s.NextInHand(grid[i])
			if err != nil {
				return 0, err
			}
			v, err := walk(ctx, next, traverser, start, rng, broker, st)
			if err != nil {
				return 0, err
			}
			sum += v
			n++
		}
		if n == 0 {
			return 0, nil
		}
		return sum / float64(n), nil
	}
	raw, err := proto.Marshal(s.Observation())
	if err != nil {
		return 0, err
	}
	res, err := broker.Infer(ctx, batchbroker.Request{Key: string(raw), Observation: raw})
	if err != nil {
		return 0, err
	}
	st.calls++
	p := res.Values
	var total float64
	for _, v := range p {
		total += float64(v)
	}
	if total <= 0 {
		return 0, fmt.Errorf("empty policy")
	}
	d := vr.Distribution{}
	for i, v := range p {
		d[i] = float64(v) / total
	}
	slot, err := vr.Draw(d, legal, rng.Float64())
	if err != nil {
		return 0, err
	}
	next, err := s.NextInHand(grid[slot])
	if err != nil {
		return 0, err
	}
	return walk(ctx, next, traverser, start, rng, broker, st)
}

func main() {
	if len(os.Args) < 3 || len(os.Args) > 4 {
		fmt.Fprintln(os.Stderr, "usage: hawk-smoke-v2 PYTHON MODEL [WORKERS]")
		os.Exit(2)
	}
	python, model := os.Args[1], os.Args[2]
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
	broker := batchbroker.New(o, batchbroker.Config{BatchSize: 256, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond})
	defer broker.Close()
	const hands = 1000
	workers := 1000
	if len(os.Args) == 4 {
		fmt.Sscan(os.Args[3], &workers)
	}
	if workers < 1 {
		workers = 1
	}
	if workers > hands {
		workers = hands
	}
	jobs := make(chan int)
	var wg sync.WaitGroup
	var mu sync.Mutex
	total := stats{}
	start := time.Now()
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			local := stats{}
			rng := poker.RNG(poker.Seed(424242, uint64(w), 7))
			for id := range jobs {
				seed := poker.Seed(424242, uint64(w), uint64(id), 1)
				s := poker.New(rules, seed)
				var stacks [poker.Seats]int
				for j := range stacks {
					stacks[j] = s.Players[j].Stack
				}
				if _, err := walk(context.Background(), s, 0, stacks, rng, broker, &local); err != nil {
					panic(err)
				}
			}
			mu.Lock()
			total.nodes += local.nodes
			total.leaves += local.leaves
			total.calls += local.calls
			mu.Unlock()
		}(w)
	}
	for i := 0; i < hands; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	queries := o.hits + o.sent
	fmt.Printf("hands=%d workers=%d nodes=%d leaves=%d nodes_per_hand=%.1f policy_queries=%d batches=%d mean_batch=%.2f cache_hits=%d hit_rate=%.1f%% elapsed=%s heap=%dMB sys=%dMB\n",
		hands, workers, total.nodes, total.leaves, float64(total.nodes)/hands, queries, o.batches, float64(queries)/float64(max(1, o.batches)), o.hits,
		100*float64(o.hits)/float64(max(1, queries)), time.Since(start), m.HeapAlloc>>20, m.Sys>>20)
}
