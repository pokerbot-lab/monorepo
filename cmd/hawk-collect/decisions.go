package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math"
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
		p, err := table[s.Actor](ctx, s, nil)
		if err != nil {
			return nil, err
		}
		if s.Actor == seat {
			out = append(out, decision{s, seed, poker.Seed(seed, 91, uint64(len(out))), p, table, rivals})
		}
		grid, _ := s.Grid()
		s, err = s.Next(grid[p.Sample(rng)])
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Weight the joint hidden deal, including any player who folded. The
// observed deal is one posterior draw among prior proposals. Do not
// transform single-world advantages into policies before averaging.
func averageWorlds(row *decisionRow, mask uint8, logw []float64, qs []cfr.Distribution) error {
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

func (d decisionCollector) price(ctx context.Context, root decision) (decisionRow, error) {
	s := root.s
	row := decisionRow{Tour: root.tour, P: root.p, Street: s.Street, HU: s.Active() == 2}
	view, err := s.SearchPublic()
	if err != nil {
		return row, err
	}
	row.Obs, err = proto.Marshal(s.Observation())
	if err != nil {
		return row, err
	}
	grid, mask := s.Grid()
	logw := make([]float64, d.particles)
	qs := make([]cfr.Distribution, d.particles)
	for i := range qs {
		key := poker.Seed(root.key, 93, uint64(i))
		rivals := trueRivals(s, view)
		if i > 0 {
			rivals = sampleRivals(view, poker.RNG(poker.Seed(key, 3)))
		}
		logw[i], err = prefixLogLikelihood(ctx, view, root.table, s.Actor, rivals)
		if err != nil {
			return row, err
		}
		if math.IsInf(logw[i], -1) {
			continue
		}
		world, err := view.World(rivals, poker.Seed(key, 4))
		if err != nil {
			return row, err
		}
		for j, a := range grid {
			if mask&(1<<j) == 0 {
				continue
			}
			qs[i][j], err = search.WorldValue(ctx, world, a, key, root.table, d.net, d.runouts, d.depth)
			if err != nil {
				return row, err
			}
		}
	}
	err = averageWorlds(&row, mask, logw, qs)
	return row, err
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
	for lo := 0; lo < len(roots); lo += 2048 {
		hi := min(lo+2048, len(roots))
		path := filepath.Join(dir, fmt.Sprintf("decisions-%06d.jsonl", lo))
		if _, err := os.Stat(path); err == nil {
			return fmt.Errorf("refusing to overwrite %s", path)
		}
		rows := make([]decisionRow, hi-lo)
		err := cfr.Parallel(ctx, len(rows), d.workers, func(ctx context.Context, i int) error {
			row, err := d.price(ctx, roots[lo+i])
			row.Rivals = roots[lo+i].rivals
			rows[i] = row
			return err
		})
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
		fmt.Printf("priced=%d/%d ess=%.2f rss=%dMB elapsed=%s\n", hi, len(roots), ess/float64(len(rows)), residentMB(), time.Since(start))
	}
	return nil
}
