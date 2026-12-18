package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"sort"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/search"
	wta "github.com/pokerbot-lab/poker-core/value"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

type decisionCollector struct {
	br6                                bool
	priceLanes                         int
	reuseRows                          string
	retainBR1                          bool
	retainBR2                          bool
	generation                         int
	population                         map[string]*agent
	rules                              poker.Rules
	pool                               *pool
	net                                *wta.Net
	seed                               uint64
	workers, particles, runouts, depth int
}

type decision struct {
	s         poker.State
	tour, key uint64
	p         cfr.Distribution
	table     cfr.Table
	rivals    [2]string
}

type decisionRow struct {
	Obs    []byte           `json:"obs"`
	Tour   uint64           `json:"tour"`
	P      cfr.Distribution `json:"p"`
	Q      cfr.Distribution `json:"q"`
	AdvVar cfr.Distribution `json:"adv_var"`
	ESS    float64          `json:"ess"`
	Street int              `json:"street"`
	HU     bool             `json:"hu"`
	Rivals [2]string        `json:"rivals"`
}

// All decisions come from played trajectories. No action below a chosen
// decision becomes a training row just because its branch is large.
func (d decisionCollector) trajectory(ctx context.Context, id int) ([]decision, error) {
	seed := poker.Seed(d.seed, 2501, uint64(id))
	rng := poker.RNG(poker.Seed(seed, 90))
	seat := rng.IntN(3)
	s := poker.New(d.rules, seed)
	if id%5 == 0 {
		seat = rng.IntN(2)
		first := d.rules.StartingStack
		if rng.IntN(2) == 0 {
			first = d.rules.TotalChips() / 2
		}
		s = poker.NewHeadsUp(d.rules, seed, first, 0)
	}
	table, names := d.lineup(seat, rng)
	rivals := [2]string{names[(seat+1)%3], names[(seat+2)%3]}
	if id%5 == 0 {
		rivals = [2]string{names[1-seat], ""}
	}
	var out []decision
	for !s.Terminal() && s.Players[seat].Finish == 0 {
		p, play, err := d.behavior(ctx, s, seat, table)
		if err != nil {
			return nil, err
		}
		if s.Actor == seat {
			out = append(out, decision{s, seed, poker.Seed(seed, 91, uint64(len(out))), p, table, rivals})
		}
		grid, _ := s.Grid()
		s, err = s.Next(grid[play.Sample(rng)])
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Weight the joint hidden deal, including any player who folded. The
// observed deal is one posterior draw among prior proposals. Do not
// transform single-world advantages into policies before averaging.
func averageWorlds(row *decisionRow, mask uint16, logw []float64, qs []cfr.Distribution) error {
	hi := math.Inf(-1)
	for _, lw := range logw {
		hi = math.Max(hi, lw)
	}
	if math.IsInf(hi, -1) {
		return fmt.Errorf("zero prefix likelihood for actual deal")
	}
	var sum, sum2 float64
	for i, lw := range logw {
		w := math.Exp(lw - hi)
		sum += w
		sum2 += w * w
		var mean float64
		for j, x := range qs[i] {
			mean += row.P[j] * x
			row.Q[j] += w * x
		}
		for j, x := range qs[i] {
			if mask&(1<<j) != 0 {
				row.AdvVar[j] += w * (x - mean) * (x - mean)
			}
		}
	}
	row.ESS = sum * sum / sum2
	var mean float64
	for j := range row.Q {
		row.Q[j] /= sum
		mean += row.P[j] * row.Q[j]
	}
	for j, x := range row.Q {
		if mask&(1<<j) != 0 {
			row.AdvVar[j] = math.Max(0, row.AdvVar[j]/sum-(x-mean)*(x-mean))
		}
	}
	return nil
}

type pricingRoot struct {
	view poker.SearchView
	grid [poker.ActionCount]poker.Action
	mask uint16
	cost int
}

// River integration branches recursively. Start wide, deep trees first and
// distribute their worlds over the same bounded pool instead of leaving one
// worker to walk all particles of the last expensive root in each shard.
func (d decisionCollector) priceBatch(ctx context.Context, roots []decision, rows []decisionRow) error {
	work := make([]pricingRoot, len(roots))
	order := make([]int, 0, len(roots))
	for i, r := range roots {
		if rows[i].Obs != nil {
			continue // verified checkpoint
		}
		s := r.s
		v, err := s.SearchPublic()
		if err != nil {
			return err
		}
		obs, err := proto.Marshal(s.Observation())
		if err != nil {
			return err
		}
		rows[i] = decisionRow{Obs: obs, Tour: r.tour, P: r.p, Street: s.Street, HU: s.Active() == 2, Rivals: r.rivals}
		grid, mask := s.Grid()
		cost := 0
		if s.Street == 3 {
			cost = bits.OnesCount16(mask) * s.Active() * s.ChipsInPlay() / max(1, s.Pot())
		}
		work[i] = pricingRoot{v, grid, mask, cost}
		order = append(order, i)
	}
	if len(order) == 0 {
		return nil
	}
	sort.SliceStable(order, func(i, j int) bool { return work[order[i]].cost > work[order[j]].cost })
	n := d.particles
	logw := make([]float64, len(order)*n)
	qs := make([]cfr.Distribution, len(logw))
	lanes := d.priceLanes
	if lanes == 0 {
		lanes = max(1, d.workers)
	}
	err := cfr.Parallel(ctx, len(logw), lanes, func(ctx context.Context, job int) error {
		index, particle := order[job/n], job%n
		root, w := &roots[index], &work[index]
		key := poker.Seed(root.key, 93, uint64(particle))
		rivals := trueRivals(root.s, w.view)
		if particle > 0 {
			rivals = sampleRivals(w.view, poker.RNG(poker.Seed(key, 3)))
		}
		lw, err := prefixLogLikelihood(ctx, w.view, root.table, root.s.Actor, rivals)
		if err != nil {
			return err
		}
		logw[job] = lw
		if math.IsInf(lw, -1) {
			return nil
		}
		world, err := w.view.World(rivals, poker.Seed(key, 4))
		if err != nil {
			return err
		}
		for j, a := range w.grid {
			if w.mask&(1<<j) == 0 {
				continue
			}
			qs[job][j], err = search.WorldValue(ctx, world, a, key, root.table, d.net, d.runouts, d.depth)
			if err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return err
	}
	// Reduce in original particle order, independent of worker completion.
	for pos, index := range order {
		lo, hi := pos*n, (pos+1)*n
		if err := averageWorlds(&rows[index], work[index].mask, logw[lo:hi], qs[lo:hi]); err != nil {
			return err
		}
	}
	return nil
}

// Only use with the same frozen models, seeds, rules and pricing parameters.
// A different GPU batch shape can perturb a trajectory. Match by tournament,
// public decision and exact opponent seats, never by shard offset alone.
type rowKey struct {
	tour   uint64
	obs    string
	rivals [2]string
}

func readCheckpoints(dir string, particles int) (map[rowKey]decisionRow, error) {
	if dir == "" {
		return nil, nil
	}
	paths, err := filepath.Glob(filepath.Join(dir, "decisions-*.jsonl"))
	if err != nil || len(paths) == 0 {
		return nil, fmt.Errorf("no checkpoints in %s", dir)
	}
	cache := make(map[rowKey]decisionRow)
	for _, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		sc := bufio.NewScanner(bytes.NewReader(data))
		for sc.Scan() {
			var row decisionRow
			if err := json.Unmarshal(sc.Bytes(), &row); err != nil {
				return nil, err
			}
			key := rowKey{row.Tour, string(row.Obs), row.Rivals}
			if _, ok := cache[key]; ok || len(row.Obs) == 0 || row.ESS < 1-1e-8 || row.ESS > float64(particles)+1e-8 {
				return nil, fmt.Errorf("invalid or duplicate checkpoint in %s", path)
			}
			cache[key] = row
		}
		if err := sc.Err(); err != nil {
			return nil, err
		}
	}
	return cache, nil
}

// Cells 0..3 are 3-max, 4..7 HU. Validation is assigned before selection.
func quotas(n int) (out [16]int) {
	for split, size := range []int{n, n / 9} {
		at := 0
		for street, end := range []int{32, 56, 78, 100} {
			count := size*end/100 - at
			at += count
			hu := (count*44 + 50) / 100
			out[8*split+street] = count - hu
			out[8*split+4+street] = hu
		}
	}
	return
}

func (d decisionCollector) collect(ctx context.Context, dir string, n int) error {
	if err := os.MkdirAll(dir, 0750); err != nil {
		return err
	}
	start := time.Now()
	left := quotas(n)
	var cells [16][]decision
	var roots []decision
	rng := poker.RNG(poker.Seed(d.seed, 2502))
	for base := 0; len(roots) < n+n/9; base += 1024 {
		if base > 100*n {
			return fmt.Errorf("cannot fill quotas: %v", left)
		}
		tours := make([][]decision, 1024)
		err := cfr.Parallel(ctx, len(tours), d.workers, func(ctx context.Context, i int) error {
			rows, err := d.trajectory(ctx, base+i)
			tours[i] = rows
			return err
		})
		if err != nil {
			return err
		}
		for _, tour := range tours {
			for _, r := range tour {
				k := r.s.Street
				if r.s.Active() == 2 {
					k += 4
				}
				if r.tour%10 == 0 {
					k += 8
				}
				if left[k] > 0 {
					cells[k] = append(cells[k], r)
				}
			}
		}
		for k, c := range cells {
			rng.Shuffle(len(c), func(i, j int) { c[i], c[j] = c[j], c[i] })
			take := min(left[k], len(c))
			roots = append(roots, c[:take]...)
			left[k] -= take
			cells[k] = nil
		}
		fmt.Printf("tours=%d selected=%d left=%v elapsed=%s\n", base+len(tours), len(roots), left, time.Since(start))
	}
	rng.Shuffle(len(roots), func(i, j int) { roots[i], roots[j] = roots[j], roots[i] })
	if d.population != nil {
		// Group inference by unordered pair only after sampling. Training
		// samples uniformly from the full corpus, not sequential shards.
		key := func(r decision) string {
			a, b := r.rivals[0], r.rivals[1]
			if a > b {
				a, b = b, a
			}
			return a + ":" + b
		}
		sort.SliceStable(roots, func(i, j int) bool { return key(roots[i]) < key(roots[j]) })
	}
	cache, err := readCheckpoints(d.reuseRows, d.particles)
	if err != nil {
		return err
	}
	reused := 0
	for lo := 0; lo < len(roots); lo += 2048 {
		hi := min(lo+2048, len(roots))
		path := filepath.Join(dir, fmt.Sprintf("decisions-%06d.jsonl", lo))
		if _, err := os.Stat(path); err == nil {
			return fmt.Errorf("refusing to overwrite %s", path)
		}
		rows := make([]decisionRow, hi-lo)
		shardStart := time.Now()
		if len(cache) > 0 {
			for i, root := range roots[lo:hi] {
				obs, err := proto.Marshal(root.s.Observation())
				if err != nil {
					return err
				}
				key := rowKey{root.tour, string(obs), root.rivals}
				if row, ok := cache[key]; ok {
					for j, p := range root.p {
						if math.Abs(p-row.P[j]) > 1e-4 {
							return fmt.Errorf("checkpoint policy mismatch at %d", lo+i)
						}
					}
					rows[i] = row
					delete(cache, key)
					reused++
				}
			}
		}
		err := d.priceBatch(ctx, roots[lo:hi], rows)
		if err != nil {
			return err
		}
		f, err := os.Create(path + ".part")
		if err != nil {
			return err
		}
		b := bufio.NewWriter(f)
		enc := json.NewEncoder(b)
		var ess float64
		for _, r := range rows {
			if err = enc.Encode(r); err != nil {
				f.Close()
				return err
			}
			ess += r.ESS
		}
		err = b.Flush()
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
		if err = os.Rename(path+".part", path); err != nil {
			return err
		}
		fmt.Printf("priced=%d/%d ess=%.2f rss=%dMB elapsed=%s shard=%s reused=%d\n", hi, len(roots), ess/float64(len(rows)), residentMB(), time.Since(start), time.Since(shardStart), reused)
	}
	return nil
}
