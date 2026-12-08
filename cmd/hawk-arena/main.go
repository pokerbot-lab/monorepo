package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/protobuf/proto"
	"pokerlab/internal/batchbroker"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
)

type oracle struct {
	cmd   *exec.Cmd
	in    *bufio.Writer
	out   *bufio.Scanner
	mu    sync.Mutex
	cache map[string][6]float32
}

func newOracle(py, model string) (*oracle, error) {
	c := exec.Command(py, "-B", "-m", "neural_agent.vr.hawk_policy_server", model, "--device", "cuda")
	c.Stderr = os.Stderr
	in, e := c.StdinPipe()
	if e != nil {
		return nil, e
	}
	out, e := c.StdoutPipe()
	if e != nil {
		return nil, e
	}
	if e = c.Start(); e != nil {
		return nil, e
	}
	s := bufio.NewScanner(out)
	s.Buffer(make([]byte, 1<<20), 64<<20)
	return &oracle{cmd: c, in: bufio.NewWriterSize(in, 1<<20), out: s, cache: map[string][6]float32{}}, nil
}
func (o *oracle) close() { _ = o.in.Flush(); _ = o.cmd.Process.Kill(); _ = o.cmd.Wait() }
func (o *oracle) InferBatch(ctx context.Context, rs []batchbroker.Request) ([]batchbroker.Response, error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]batchbroker.Response, len(rs))
	var miss []int
	var obs []string
	for i, r := range rs {
		k := base64.StdEncoding.EncodeToString(r.Observation)
		if v, ok := o.cache[k]; ok {
			out[i].Values = v
			continue
		}
		miss = append(miss, i)
		obs = append(obs, k)
	}
	if len(obs) == 0 {
		return out, nil
	}
	b, _ := json.Marshal(struct {
		ID           int      `json:"id"`
		Observations []string `json:"observations"`
	}{len(obs), obs})
	if _, e := o.in.Write(append(b, '\n')); e != nil {
		return nil, e
	}
	if e := o.in.Flush(); e != nil {
		return nil, e
	}
	if !o.out.Scan() {
		return nil, fmt.Errorf("policy closed")
	}
	var res struct {
		Rows  [][6]float32 `json:"rows"`
		Error string       `json:"error"`
	}
	if e := json.Unmarshal(o.out.Bytes(), &res); e != nil {
		return nil, e
	}
	if res.Error != "" || len(res.Rows) != len(obs) {
		return nil, fmt.Errorf("policy: %s", res.Error)
	}
	for j, i := range miss {
		out[i].Values = res.Rows[j]
		o.cache[base64.StdEncoding.EncodeToString(rs[i].Observation)] = res.Rows[j]
	}
	return out, nil
}
func choose(ctx context.Context, s poker.State, b *batchbroker.Broker, rng *rand.Rand) (int, error) {
	o, e := proto.Marshal(s.Observation())
	if e != nil {
		return 0, e
	}
	res, e := b.Infer(ctx, batchbroker.Request{Observation: o})
	if e != nil {
		return 0, e
	}
	_, legal := s.Grid()
	var total float64
	d := vr.Distribution{}
	for i, v := range res.Values {
		if legal&(1<<i) != 0 {
			d[i] = float64(v)
			total += d[i]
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
func main() {
	var (
		python      = flag.String("python", "", "Python executable")
		challenger  = flag.String("challenger", "", "candidate TorchScript policy")
		opponent    = flag.String("opponent", "", "opponent TorchScript policy")
		tournaments = flag.Int("tournaments", 256, "number of tournaments")
		workers     = flag.Int("workers", 128, "concurrent tournaments")
		jsonOut     = flag.String("json", "", "optional JSON result path")
		label       = flag.String("label", "opponent", "result label")
	)
	flag.Parse()
	if *python == "" || *challenger == "" || *opponent == "" || *tournaments < 1 || *workers < 1 {
		fmt.Fprintln(os.Stderr, "usage: hawk-arena --python PY --challenger MODEL --opponent MODEL [--tournaments N] [--workers N] [--json PATH] [--label NAME]")
		os.Exit(2)
	}
	rules, e := poker.LoadRules("config/spin3x4-vr.json")
	if e != nil {
		panic(e)
	}
	rules.ExactBlindClock = true
	o2, e := newOracle(*python, *challenger)
	if e != nil {
		panic(e)
	}
	defer o2.close()
	oa, e := newOracle(*python, *opponent)
	if e != nil {
		panic(e)
	}
	defer oa.close()
	b2 := batchbroker.New(o2, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
	defer b2.Close()
	ba := batchbroker.New(oa, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
	defer ba.Close()
	var wins, huTournaments, huWins, threeMaxWins, totalHands atomic.Int64
	var profit atomic.Int64
	var wg sync.WaitGroup
	jobs := make(chan int)
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := poker.RNG(poker.Seed(9000, uint64(w)))
			for id := range jobs {
				boundary, state := poker.FirstTournamentHand(rules, poker.Seed(9000, uint64(w), uint64(id), 1))
				heroSeat := rng.IntN(poker.Seats)
				reachedHU := false
				hands := 0
				for boundary.Hand != 0 && hands < 1000 {
					if state.Active() == 2 {
						reachedHU = true
					}
					for !state.Terminal() {
						var slot int
						var er error
						if state.Actor == heroSeat {
							slot, er = choose(context.Background(), state, b2, rng)
						} else {
							slot, er = choose(context.Background(), state, ba, rng)
						}
						if er != nil {
							panic(er)
						}
						grid, _ := state.Grid()
						state, er = state.NextInHand(grid[slot])
						if er != nil {
							panic(er)
						}
					}
					var er error
					boundary, state, er = state.FollowingTournamentHand()
					if er != nil {
						panic(er)
					}
					hands++
				}
				totalHands.Add(int64(hands))
				if state.Winner() == heroSeat {
					wins.Add(1)
					if reachedHU {
						huWins.Add(1)
					} else {
						threeMaxWins.Add(1)
					}
				}
				if reachedHU {
					huTournaments.Add(1)
				}
				profit.Add(int64(state.Players[heroSeat].Stack - 500))
			}
		}(w)
	}
	for i := 0; i < *tournaments; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	winRate := float64(wins.Load()) / float64(*tournaments)
	bbPerHand := 0.0
	if n := totalHands.Load(); n > 0 {
		bbPerHand = float64(profit.Load()) / float64(n) / 20.0
	}
	roi := float64(profit.Load()) / float64(*tournaments*500)
	huRate := 0.0
	if n := huTournaments.Load(); n > 0 {
		huRate = float64(huWins.Load()) / float64(n)
	}
	result := map[string]any{
		"label": *label, "challenger": *challenger, "opponent": *opponent,
		"tournaments": *tournaments, "hands": totalHands.Load(),
		"wins": wins.Load(), "win_rate": winRate, "three_max_wins": threeMaxWins.Load(),
		"hu_tournaments": huTournaments.Load(), "hu_wins": huWins.Load(), "hu_win_rate": huRate,
		"profit_chips": profit.Load(), "roi": roi, "bb_per_hand": bbPerHand,
	}
	if *jsonOut != "" {
		data, _ := json.Marshal(result)
		if err := os.WriteFile(*jsonOut, data, 0o600); err != nil {
			panic(err)
		}
	}
	fmt.Printf("label=%s tournaments=%d v2_wins=%d win_rate=%.4f three_max_wins=%d hu_tournaments=%d hu_wins=%d hu_win_rate=%.4f v2_profit_chips=%d roi=%.4f bb_per_hand=%.6f\n",
		*label, *tournaments, wins.Load(), winRate, threeMaxWins.Load(), huTournaments.Load(), huWins.Load(), huRate, profit.Load(), roi, bbPerHand)
}
