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
	"time"

	"google.golang.org/protobuf/proto"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/wire"
)

type policy struct {
	cmd         *exec.Cmd
	in          *bufio.Writer
	out         *bufio.Scanner
	cache       map[string][6]float64
	hits, calls int
}

func newPolicy(python, model string) (*policy, error) {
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
	return &policy{cmd: cmd, in: bufio.NewWriter(in), out: bufio.NewScanner(out), cache: make(map[string][6]float64)}, nil
}

func (p *policy) close() { _ = p.in.Flush(); _ = p.cmd.Process.Kill(); _ = p.cmd.Wait() }

func (p *policy) probs(o *wire.Observation) ([6]float64, error) {
	raw, err := proto.Marshal(o)
	if err != nil {
		return [6]float64{}, err
	}
	key := base64.StdEncoding.EncodeToString(raw)
	if v, ok := p.cache[key]; ok {
		p.hits++
		return v, nil
	}
	p.calls++
	req := struct {
		ID           int      `json:"id"`
		Observations []string `json:"observations"`
	}{p.calls, []string{key}}
	b, _ := json.Marshal(req)
	if _, err := p.in.Write(append(b, '\n')); err != nil {
		return [6]float64{}, err
	}
	if err := p.in.Flush(); err != nil {
		return [6]float64{}, err
	}
	if !p.out.Scan() {
		return [6]float64{}, fmt.Errorf("policy server closed")
	}
	var res struct {
		ID    int          `json:"id"`
		Rows  [][6]float64 `json:"rows"`
		Error string       `json:"error"`
	}
	if err := json.Unmarshal(p.out.Bytes(), &res); err != nil {
		return [6]float64{}, err
	}
	if res.Error != "" || len(res.Rows) != 1 {
		return [6]float64{}, fmt.Errorf("policy server: %s", res.Error)
	}
	p.cache[key] = res.Rows[0]
	return res.Rows[0], nil
}

type stats struct{ nodes, leaves, calls int }

func walk(ctx context.Context, s poker.State, traverser int, start [poker.Seats]int, rng *rand.Rand, pol *policy, st *stats) (float64, error) {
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
			v, err := walk(ctx, next, traverser, start, rng, pol, st)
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
	p, err := pol.probs(s.Observation())
	if err != nil {
		return 0, err
	}
	st.calls++
	var total float64
	for _, v := range p {
		total += v
	}
	if total <= 0 {
		return 0, fmt.Errorf("empty policy distribution")
	}
	for i := range p {
		p[i] /= total
	}
	slot, err := vr.Draw(vr.Distribution(p), legal, rng.Float64())
	if err != nil {
		return 0, err
	}
	next, err := s.NextInHand(grid[slot])
	if err != nil {
		return 0, err
	}
	return walk(ctx, next, traverser, start, rng, pol, st)
}

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: hawk-smoke-v2 PYTHON MODEL")
		os.Exit(2)
	}
	python, model := os.Args[1], os.Args[2]
	rules, err := poker.LoadRules("config/spin3x4-vr.json")
	if err != nil {
		panic(err)
	}
	rules.ExactBlindClock = true
	pol, err := newPolicy(python, model)
	if err != nil {
		panic(err)
	}
	defer pol.close()
	const hands = 1000
	st := stats{}
	start := time.Now()
	boundary, state := poker.FirstTournamentHand(rules, poker.Seed(424242, 1))
	for i := 0; i < hands && boundary.Hand != 0; i++ {
		var stacks [poker.Seats]int
		for j := range stacks {
			stacks[j] = state.Players[j].Stack
		}
		if _, err := walk(context.Background(), state, 0, stacks, poker.RNG(poker.Seed(424242, uint64(i), 7)), pol, &st); err != nil {
			panic(err)
		}
		arng := poker.RNG(poker.Seed(424242, uint64(i), 8))
		for !state.Terminal() {
			grid, legal := state.Grid()
			var choices []int
			for j := range grid {
				if legal&(1<<j) != 0 {
					choices = append(choices, j)
				}
			}
			var nextErr error
			state, nextErr = state.NextInHand(grid[choices[arng.IntN(len(choices))]])
			if nextErr != nil {
				panic(nextErr)
			}
		}
		var err error
		boundary, state, err = state.FollowingTournamentHand()
		if err != nil {
			panic(err)
		}
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("hands=%d nodes=%d leaves=%d nodes_per_hand=%.1f policy_calls=%d cache_hits=%d hit_rate=%.1f%% elapsed=%s heap=%dMB sys=%dMB\n",
		hands, st.nodes, st.leaves, float64(st.nodes)/hands, st.calls, pol.hits,
		100*float64(pol.hits)/float64(max(1, pol.calls+pol.hits)), time.Since(start), m.HeapAlloc>>20, m.Sys>>20)
}
