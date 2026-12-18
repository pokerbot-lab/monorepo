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
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	river "github.com/pokerbot-lab/poker-core/solver"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/batchbroker"
	"pokerlab/internal/cfr"
	"pokerlab/internal/hawkpool"
	"pokerlab/internal/vr"
)

type oracle struct {
	cmd   *exec.Cmd
	in    *bufio.Writer
	out   *bufio.Scanner
	mu    sync.Mutex
	cache map[string][poker.ActionCount]float32
}

type inferenceServer interface {
	batchbroker.BatchOracle
	Close()
}

var modelPool *hawkpool.Pool

func newOracle(py, model string) (inferenceServer, error) {
	if modelPool != nil {
		return modelPool.Oracle(model), nil
	}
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
	return &oracle{cmd: c, in: bufio.NewWriterSize(in, 1<<20), out: s, cache: map[string][poker.ActionCount]float32{}}, nil
}
func (o *oracle) Close() { _ = o.in.Flush(); _ = o.cmd.Process.Kill(); _ = o.cmd.Wait() }

// InferBatch keeps one policy call within a bounded batch. A single huge
// batch can exhaust the server's GPU memory and used to abort the whole run;
// oversized batches are split and a failed chunk is retried in halves.
func (o *oracle) InferBatch(ctx context.Context, rs []batchbroker.Request) ([]batchbroker.Response, error) {
	const maxBatch = 1024
	if len(rs) > maxBatch {
		out := make([]batchbroker.Response, len(rs))
		for start := 0; start < len(rs); start += maxBatch {
			end := start + maxBatch
			if end > len(rs) {
				end = len(rs)
			}
			part, err := o.InferBatch(ctx, rs[start:end])
			if err != nil {
				return nil, err
			}
			copy(out[start:end], part)
		}
		return out, nil
	}
	out, err := o.inferBatch(ctx, rs)
	if err == nil {
		return out, nil
	}
	if len(rs) <= 1 {
		return nil, err
	}
	half := len(rs) / 2
	left, lerr := o.InferBatch(ctx, rs[:half])
	if lerr != nil {
		return nil, lerr
	}
	right, rerr := o.InferBatch(ctx, rs[half:])
	if rerr != nil {
		return nil, rerr
	}
	return append(left, right...), nil
}

func (o *oracle) inferBatch(ctx context.Context, rs []batchbroker.Request) ([]batchbroker.Response, error) {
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
		Rows  [][poker.ActionCount]float32 `json:"rows"`
		Error string                       `json:"error"`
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
		python       = flag.String("python", "", "Python executable")
		rulesPath    = flag.String("rules", "config/spin3x4-vr.json", "tournament rules and blind schedule")
		playerList   = flag.String("players", "", "comma-separated three policy paths")
		challenger   = flag.String("challenger", "", "candidate policy (when --players is absent)")
		opponent     = flag.String("opponent", "", "opponent policy (when --players is absent)")
		tournaments  = flag.Int("tournaments", 1000, "number of tournaments")
		workers      = flag.Int("workers", 128, "concurrent tournaments")
		seed         = flag.Uint64("seed", 9100, "master arena seed")
		jsonOut      = flag.String("json", "", "optional JSON result path")
		label        = flag.String("label", "set", "set label")
		lineup       = flag.String("lineup", "", "human-readable player composition")
		namesFlag    = flag.String("names", "", "comma-separated player names")
		huIter       = flag.Int("hu-search-iterations", 0, "CFR+ passes per HU river resolve; 0 disables river search")
		rtsWTA       = flag.String("rts-wta", "", "enable inference ROLLOUT for player zero with this WTA network")
		huNodes      = flag.Int("hu-search-nodes", 256, "river tree node cap")
		huLikely     = flag.Int("hu-search-likelihood-rows", 16000, "max blueprint likelihood rows per river resolve")
		huBlend      = flag.Float64("hu-search-blend", 0.5, "solver weight against the blueprint river strategy")
		huWorkers    = flag.Int("hu-search-workers", 8, "likelihood workers inside one river resolve")
		huParallel   = flag.Int("hu-search-parallel", 8, "concurrent river resolves across the arena")
		huSeat       = flag.Int("hu-search-seat", 0, "player index that gets river search; -1 for all")
		headsUp      = flag.Bool("heads-up", false, "play single heads-up matches instead of 3-max tournaments")
		equalHU      = flag.Bool("equal-hu", false, "split all chips equally in standalone HU")
		huBank       = flag.String("inherited-hu", "", "replay first HU boundaries from a 3-max JSONL bank")
		paired       = flag.Bool("paired", false, "play every seat rotation on each seed and retain grouped wins")
		argmaxMask   = flag.Uint("argmax-mask", 0, "player bits using greedy legal actions before seat rotation (1, 2, 4)")
		poolSocket   = flag.String("pool-socket", "", "hawk-daemon socket serving every model from one process")
		preflopPath  = flag.String("preflop-model", "", "policy used for the preflop street only")
		preflopSeat  = flag.Int("preflop-seat", 0, "player index that gets the preflop model")
		recordPath   = flag.String("record", "", "write tracked-seat trajectories (JSONL, .gz supported)")
		recordSeat   = flag.Int("record-seat", 0, "player index whose decisions are recorded")
		boundaryPath = flag.String("record-boundaries", "", "write pre-blind stacks per hand boundary with the winner")
		stackPoolA   = flag.String("stack-pool", "", "comma separated starting stacks, e.g. 300,500")
		seedByID     = flag.Bool("seed-by-id", false, "derive the hand seed from the tournament id only, so worker count does not change the sample")
	)
	flag.Parse()
	rotations := 3
	if *headsUp {
		rotations = 2
	}
	if *argmaxMask > 7 {
		panic("invalid argmax player mask")
	}
	if *paired {
		if *tournaments%rotations != 0 {
			panic("paired arena requires complete groups")
		}
		*seedByID = true
	}
	if *equalHU && !*headsUp {
		panic("--equal-hu requires --heads-up")
	}
	var paths []string
	for _, p := range strings.Split(*playerList, ",") {
		if p = strings.TrimSpace(p); p != "" {
			paths = append(paths, p)
		}
	}
	if len(paths) == 0 {
		if *challenger == "" || *opponent == "" {
			fmt.Fprintln(os.Stderr, "provide --players A,B,C or --challenger/--opponent")
			os.Exit(2)
		}
		paths = []string{*challenger, *opponent, *opponent}
	}
	if len(paths) != 3 || *python == "" || *tournaments < 1 || *workers < 1 {
		fmt.Fprintln(os.Stderr, "arena requires exactly three players, Python, tournaments and workers")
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
	rules, e := poker.LoadRules(*rulesPath)
	if e != nil {
		panic(e)
	}
	rules.ExactBlindClock = true
	var openings []poker.HandBoundary
	if *huBank != "" {
		if !*headsUp || *equalHU || *stackPoolA != "" {
			panic("inherited HU needs --heads-up without stack overrides")
		}
		openings, e = loadHU(*huBank, rules)
		if e != nil {
			panic(e)
		}
	}
	var stackPool []int
	for _, part := range strings.Split(*stackPoolA, ",") {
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
	resetStats(3)
	var bounds *boundaryRecorder
	if *boundaryPath != "" {
		var berr error
		bounds, berr = openBoundaries(*boundaryPath)
		if berr != nil {
			panic(berr)
		}
		defer bounds.close()
	}
	var rec *recorder
	if *recordPath != "" {
		var rerr error
		rec, rerr = openRecorder(*recordPath, *recordSeat)
		if rerr != nil {
			panic(rerr)
		}
		defer rec.close()
	}
	cache := map[string]inferenceServer{}
	agents := make([]inferenceServer, 0, 3)
	for _, path := range paths {
		o := cache[path]
		if o == nil {
			o, e = newOracle(*python, path)
			if e != nil {
				panic(e)
			}
			cache[path] = o
		}
		agents = append(agents, o)
	}
	defer func() {
		for _, o := range cache {
			o.Close()
		}
	}()
	brokers := make([]*batchbroker.Broker, 0, 3)
	for _, o := range agents {
		b := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
		brokers = append(brokers, b)
		defer b.Close()
	}
	clients := make([]*brokerClient, len(brokers))
	resolve := make([]cfr.Agent, len(brokers))
	for i, b := range brokers {
		clients[i] = &brokerClient{broker: b, server: agents[i]}
		resolve[i] = clients[i].act
	}
	if *preflopPath != "" && *preflopSeat >= 0 && *preflopSeat < len(clients) {
		if shared := cache[*preflopPath]; shared != nil {
			clients[*preflopSeat].preflop = &brokerClient{broker: brokers[0], server: shared}
		} else {
			o, perr := newOracle(*python, *preflopPath)
			if perr != nil {
				panic(perr)
			}
			b := batchbroker.New(o, batchbroker.Config{BatchSize: 2048, MaxInFlight: 2, FlushInterval: 2 * time.Millisecond, QueueSize: 2048})
			clients[*preflopSeat].preflop = &brokerClient{broker: b, server: o}
			defer b.Close()
		}
	}
	var rollout *arenaRollout
	if *rtsWTA != "" {
		if *huIter != 0 || *preflopPath != "" || len(stackPool) > 0 || !*paired || modelPool == nil {
			panic("RTS requires paired seats, standard stacks, one pool and no policy overrides")
		}
		rollout, e = newArenaRollout(*rtsWTA, rules, clients[0])
		if e != nil {
			panic(e)
		}
	}
	var resolver *river.Resolver
	if *huIter > 0 {
		resolver, e = river.New(river.Config{Iterations: *huIter, MaxNodes: *huNodes,
			MaxLikelihood: *huLikely, Workers: *huWorkers, Blend: *huBlend})
		if e != nil {
			panic(e)
		}
		tokens := make(chan struct{}, max(1, *huParallel))
		for i := range resolve {
			if *huSeat < 0 || i == *huSeat {
				resolve[i] = riverAgent(resolver, clients[i], tokens)
			}
		}
	}
	var wins, profit, hands [3]int64
	var invested [3]int64
	var grouped []int
	if *paired {
		grouped = make([]int, *tournaments/rotations)
	}
	var huTournaments, huWins, threeMaxWins int64
	var mu sync.Mutex
	var wg sync.WaitGroup
	jobs := make(chan int)
	for w := 0; w < *workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			rng := poker.RNG(poker.Seed(*seed, uint64(w)))
			for id := range jobs {
				tour := int64(w)<<32 | int64(id)
				group := id
				if *paired {
					group /= rotations
				}
				table := [3]cfr.Agent(resolve)
				if rollout != nil {
					table[0] = rollout.agent(poker.Seed(*seed, uint64(group), 3))
				}
				handSeed := poker.Seed(*seed, uint64(w), uint64(id), 1)
				if *seedByID {
					tour = int64(id)
					handSeed = poker.Seed(*seed, uint64(group), 1)
					rng = poker.RNG(poker.Seed(*seed, uint64(group), 2))
				}
				stack := rules.StartingStack
				if len(stackPool) > 0 {
					stack = stackPool[rng.IntN(len(stackPool))]
				}
				if *headsUp {
					huRules := rules
					huRules.StartingStack = stack
					first := stack
					if *equalHU {
						first = huRules.TotalChips() / 2
					}
					initial := [3]int{first, huRules.TotalChips() - first, 0}
					state := poker.NewHeadsUp(huRules, handSeed, first, 0)
					seatPlayer := [poker.Seats]int{id % 2, (id + 1) % 2, 2}
					if len(openings) > 0 {
						b := openings[group%len(openings)]
						initial = b.Stacks
						var err error
						state, err = b.Redeal(rules, b.Button, handSeed)
						if err != nil {
							panic(err)
						}
						seatPlayer = huRotation(b, id)
					}
					before := initial
					handCount := 0
					var tourRows [][12]int
					for state.Winner() == -1 && handCount < 1000 {
						tourRows = append(tourRows, [12]int{before[0], before[1], before[2], state.Button, state.Level, state.Clock,
							state.Hand, state.BigBlind(), state.NextBigBlind(), state.HandsToLevel(), state.HandsPerLevel(), state.StartStack()})
						trace := make([]traceAction, 0, 8)
						for !state.Terminal() {
							actor, street, toCall := state.Actor, state.Street, state.ToCall()
							slot, logp, er := chooseAgent(context.Background(), state, table[seatPlayer[actor]], rng, *argmaxMask&(1<<seatPlayer[actor]) != 0)
							if er != nil {
								panic(er)
							}
							if rec != nil {
								if ob, oerr := proto.Marshal(state.Observation()); oerr == nil {
									rec.decision(tour, seatPlayer[actor], street, ob, slot, logp)
								}
							}
							grid, _ := state.Grid()
							trace = append(trace, traceAction{seat: actor, street: street, kind: grid[slot].Kind, toCall: toCall})
							state, er = state.NextInHand(grid[slot])
							if er != nil {
								panic(er)
							}
						}
						recordHand(trace, before, seatPlayer, state, 2)
						if state.Winner() != -1 {
							break
						}
						var er error
						var b poker.HandBoundary
						if b, state, er = state.FollowingTournamentHand(); er != nil {
							panic(er)
						}
						before = b.Stacks
						handCount++
					}
					winner := state.Winner()
					var p0 int64
					for seat := range initial {
						if seatPlayer[seat] == 0 {
							p0 = int64(state.Players[seat].Stack - initial[seat])
						}
					}
					win0 := 0
					if winner >= 0 && seatPlayer[winner] == 0 {
						win0 = 1
					}
					rec.result(tour, float64(p0)/20, win0)
					bounds.tournament(tourRows, seatPlayer, winner)
					mu.Lock()
					if *paired {
						grouped[group] += win0
					}
					for seat := range initial {
						if initial[seat] == 0 {
							continue
						}
						hands[seatPlayer[seat]] += int64(handCount)
						invested[seatPlayer[seat]] += int64(initial[seat])
						profit[seatPlayer[seat]] += int64(state.Players[seat].Stack - initial[seat])
					}
					if winner >= 0 {
						wins[seatPlayer[winner]]++
					}
					mu.Unlock()
					continue
				}
				boundary, state := poker.FirstTournamentHandWithStack(rules, handSeed, stack)
				rot := id % 3
				var seatPlayer [poker.Seats]int
				for i := range paths {
					seatPlayer[(rot+i)%poker.Seats] = i
				}
				reachedHU := false
				handCount := 0
				var tourRows [][12]int
				for boundary.Hand != 0 && handCount < 1000 {
					if boundary.Active() == 2 {
						reachedHU = true
					}
					before := boundary.Stacks
					live := boundary.Active()
					tourRows = append(tourRows, [12]int{before[0], before[1], before[2], state.Button, state.Level, state.Clock,
						state.Hand, state.BigBlind(), state.NextBigBlind(), state.HandsToLevel(), state.HandsPerLevel(), state.StartStack()})
					trace := make([]traceAction, 0, 8)
					for !state.Terminal() {
						actor, street, toCall := state.Actor, state.Street, state.ToCall()
						slot, logp, er := chooseAgent(context.Background(), state, table[seatPlayer[actor]], rng, *argmaxMask&(1<<seatPlayer[actor]) != 0)
						if er != nil {
							panic(er)
						}
						if rec != nil {
							if ob, oerr := proto.Marshal(state.Observation()); oerr == nil {
								rec.decision(tour, seatPlayer[actor], street, ob, slot, logp)
							}
						}
						grid, _ := state.Grid()
						trace = append(trace, traceAction{seat: actor, street: street, kind: grid[slot].Kind, toCall: toCall})
						state, er = state.NextInHand(grid[slot])
						if er != nil {
							panic(er)
						}
					}
					recordHand(trace, before, seatPlayer, state, live)
					var er error
					boundary, state, er = state.FollowingTournamentHand()
					if er != nil {
						panic(er)
					}
					handCount++
				}
				winner := state.Winner()
				var p0 int64
				for seat := 0; seat < poker.Seats; seat++ {
					if seatPlayer[seat] == 0 {
						p0 = int64(state.Players[seat].Stack - stack)
						break
					}
				}
				win0 := 0
				if winner >= 0 && seatPlayer[winner] == 0 {
					win0 = 1
				}
				rec.result(tour, float64(p0)/20, win0)
				bounds.tournament(tourRows, seatPlayer, winner)
				mu.Lock()
				if *paired {
					grouped[group] += win0
				}
				for p := 0; p < 3; p++ {
					hands[p] += int64(handCount)
					invested[p] += int64(stack)
					for seat := 0; seat < poker.Seats; seat++ {
						if seatPlayer[seat] == p {
							profit[p] += int64(state.Players[seat].Stack - stack)
							break
						}
					}
				}
				if winner >= 0 {
					wins[seatPlayer[winner]]++
				}
				if reachedHU {
					huTournaments++
					if winner >= 0 && seatPlayer[winner] == 0 {
						huWins++
					}
				} else if winner >= 0 && seatPlayer[winner] == 0 {
					threeMaxWins++
				}
				mu.Unlock()
			}
		}(w)
	}
	for i := 0; i < *tournaments; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	if wins[0]+wins[1]+wins[2] != int64(*tournaments) || profit[0]+profit[1]+profit[2] != 0 {
		panic("incomplete tournament or nonzero chip balance")
	}
	roi := float64(profit[0]) / float64(invested[0])
	if *headsUp {
		huTournaments = int64(*tournaments)
		huWins = wins[0]
	}
	rate := func(i int) float64 { return float64(wins[i]) / float64(*tournaments) }
	bb := func(i int) float64 {
		if hands[i] == 0 {
			return 0
		}
		return float64(profit[i]) / float64(hands[i]) / 20.0
	}
	if *lineup == "" {
		*lineup = strings.Join(paths, " / ")
	}
	names := strings.Split(*namesFlag, ",")
	if len(names) != 3 {
		names = []string{filepath.Base(paths[0]), filepath.Base(paths[1]), filepath.Base(paths[2])}
	}
	players := make([]map[string]any, 0, 3)
	for i, path := range paths {
		players = append(players, map[string]any{
			"name": strings.TrimSpace(names[i]), "path": path, "wins": wins[i], "win_rate": rate(i),
			"profit_chips": profit[i], "hands": hands[i], "bb_per_hand": bb(i),
		})
	}
	if resolver != nil {
		fmt.Fprintf(os.Stderr, "hu-search %+v\n", resolver.Stats())
	}
	result := map[string]any{
		"rules_id": rules.ID,
		"label":    *label, "lineup": *lineup, "players": players,
		"tournaments": *tournaments, "hands": hands[0],
		"wins": wins[0], "win_rate": rate(0), "three_max_wins": threeMaxWins,
		"hu_tournaments": huTournaments, "hu_wins": huWins,
		"hu_win_rate": func() float64 {
			if huTournaments == 0 {
				return 0
			}
			return float64(huWins) / float64(huTournaments)
		}(),
		"profit_chips": profit[0], "roi": roi,
		"seed": *seed, "paired": *paired, "group_wins": grouped, "rotations": rotations, "argmax_mask": *argmaxMask,
		"heads_up": *headsUp, "equal_hu": *equalHU, "stack_pool": stackPool,
		"hu_bank":     *huBank,
		"bb_per_hand": bb(0),
	}
	if resolver != nil {
		result["hu_search"] = resolver.Stats()
	}
	if rollout != nil {
		result["rollout_wta"] = rollout.stats()
	}
	table := statsSnapshot(3)
	for i := range table {
		if len(names) > i {
			table[i].Player = i
		}
		if len(names) > i {
			fmt.Fprintf(os.Stderr, "stats %-10s hands=%6d bb=%+.4f vpip=%.3f pfr=%.3f 3bet=%.3f wtsd=%.3f sd_bb=%+.4f nsd_bb=%+.4f flop_fold=%.3f turn_fold=%.3f pre_share=%.3f pre_bb=%+.4f 3max_bb=%+.4f hu_bb=%+.4f\n",
				names[i], table[i].Hands, table[i].BBPerHand, table[i].VPIP, table[i].PFR, table[i].ThreeBet, table[i].WTSD,
				table[i].ShowdownBB, table[i].NonShowdownBB, table[i].FlopFoldToBet, table[i].TurnFoldToBet,
				table[i].PreflopShare, table[i].PreflopBB, table[i].ThreeMaxBB, table[i].HUBB)
		}
	}
	result["stats"] = table
	if *jsonOut != "" {
		data, _ := json.Marshal(result)
		if err := os.WriteFile(*jsonOut, data, 0o600); err != nil {
			panic(err)
		}
	}
	fmt.Printf("label=%s lineup=%q tournaments=%d v2_wins=%d win_rate=%.4f bb_per_hand=%.6f roi=%.4f\n",
		*label, *lineup, *tournaments, wins[0], rate(0), bb(0), roi)
}
