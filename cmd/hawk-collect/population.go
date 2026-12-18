package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

var populationNames = [...]string{"self", "Main0", "BR0", "R2", "R1", "BR87", "full97", "train40"}
var generationOne = [...]string{"self", "Main1", "BR1", "BR0", "R2", "R1", "BR87", "Main0", "full97", "train40"}

func (d decisionCollector) populationProfile() ([]string, []int, int) {
	if d.generation == 4 {
		if d.retainBR2 {
			return []string{"self", "Main4", "BR2", "BR1", "BR0", "R2", "R1", "BR87", "Main3", "Main2", "Main1", "Main0", "full97", "train40"},
				[]int{75, 150, 240, 246, 252, 258, 264, 270, 275, 280, 285, 290, 295}, 300
		}
		return []string{"self", "Main4", "BR5", "BR2", "BR1", "BR0", "R2", "R1", "BR87", "Main3", "Main2", "Main1", "Main0", "full97", "train40"},
			[]int{75, 150, 240, 245, 250, 255, 260, 265, 270, 275, 280, 285, 290, 295}, 300
	}
	if d.generation == 3 {
		// 25% self, 25% parent, 30% latest accepted BR and two 10% archives.
		if d.retainBR2 {
			return []string{"self", "Main3", "BR2", "BR1", "BR0", "R2", "R1", "BR87", "Main2", "Main1", "Main0", "full97", "train40"},
				[]int{25, 50, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98}, 100
		}
		return []string{"self", "Main3", "BR3", "BR2", "BR1", "BR0", "R2", "R1", "BR87", "Main2", "Main1", "Main0", "full97", "train40"},
			[]int{75, 150, 240, 245, 250, 255, 260, 265, 270, 276, 282, 288, 294}, 300
	}
	if d.generation == 2 {
		if d.retainBR1 {
			return []string{"self", "Main2", "BR1", "BR0", "R2", "R1", "BR87", "Main1", "Main0", "full97", "train40"},
				[]int{50, 100, 160, 165, 170, 175, 180, 185, 190, 195}, 200
		}
		return []string{"self", "Main2", "BR2", "BR1", "BR0", "R2", "R1", "BR87", "Main1", "Main0", "full97", "train40"},
			[]int{50, 100, 160, 164, 168, 172, 176, 180, 185, 190, 195}, 200
	}
	if d.generation == 1 {
		// Keep 25/25/30 for self/parent/latest BR. Split each 10% archive
		// bucket evenly, including both members of the previous generation.
		return generationOne[:], []int{150, 300, 480, 495, 510, 525, 540, 560, 580}, 600
	}
	return populationNames[:], []int{75, 150, 240, 250, 260, 270, 285}, 300
}

// Draw independently per opponent before dealing. Keep identities fixed
// through eliminations, posterior likelihoods and counterfactual continuations.
func (d decisionCollector) lineup(hero int, rng *rand.Rand) (cfr.Table, [3]string) {
	var names [3]string
	if d.population == nil {
		table := d.pool.table(hero, rng)
		if d.br6 {
			for seat, agent := range table {
				share := 1.0
				if seat == hero {
					share = heroGreedy
				}
				table[seat] = greedyAgent(agent, share)
			}
		}
		return table, names
	}
	var t cfr.Table
	profile, cuts, total := d.populationProfile()
	for seat := range t {
		idx := 0
		if seat != hero {
			x := rng.IntN(total)
			for _, cut := range cuts {
				if x < cut {
					break
				}
				idx++
			}
		}
		names[seat] = profile[idx]
		t[seat] = d.population[names[seat]].cfrAgent()
	}
	return t, names
}

type teacherTour struct {
	Seed       uint64             `json:"tour"`
	Names      [3]string          `json:"names"`
	Seats      [3]int             `json:"m"`
	Winner     int                `json:"w"`
	Boundaries [][12]int          `json:"b"`
	Obs        [][]byte           `json:"obs"`
	P          []cfr.Distribution `json:"p"`
}

func (d decisionCollector) teacherGame(ctx context.Context, id int) (teacherTour, error) {
	seed := poker.Seed(d.seed, 2601, uint64(id))
	rng := poker.RNG(poker.Seed(seed, 90))
	hero := rng.IntN(3)
	table, names := d.lineup(hero, rng)
	row := teacherTour{Seed: seed, Names: names}
	for i := range row.Seats {
		row.Seats[(hero+i)%3] = i
	}
	b, s := poker.FirstTournamentHand(d.rules, seed)
	for b.Hand != 0 {
		v := b.Stacks
		row.Boundaries = append(row.Boundaries, [12]int{v[0], v[1], v[2], b.Button, s.Level, b.Clock, b.Hand, s.BigBlind(), s.NextBigBlind(), s.HandsToLevel(), s.HandsPerLevel(), s.StartStack()})
		for !s.Terminal() {
			p, play, err := d.behavior(ctx, s, hero, table)
			if err != nil {
				return row, err
			}
			if s.Actor == hero {
				obs, err := proto.Marshal(s.Observation())
				if err != nil {
					return row, err
				}
				row.Obs = append(row.Obs, obs)
				row.P = append(row.P, p)
			}
			grid, _ := s.Grid()
			s, err = s.NextInHand(grid[play.Sample(rng)])
			if err != nil {
				return row, err
			}
		}
		var err error
		b, s, err = s.FollowingTournamentHand()
		if err != nil {
			return row, err
		}
	}
	row.Winner = s.Winner()
	if row.Winner < 0 {
		return row, fmt.Errorf("unfinished tour %d", seed)
	}
	return row, nil
}

func (d decisionCollector) bootstrap(ctx context.Context, path string, n int) error {
	f, err := os.OpenFile(path+".part", os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer f.Close()
	buf := bufio.NewWriter(f)
	enc := json.NewEncoder(buf)
	count := 0
	for lo := 0; lo < n; lo += 2048 {
		rows := make([]teacherTour, min(2048, n-lo))
		err = cfr.Parallel(ctx, len(rows), d.workers, func(ctx context.Context, i int) error {
			r, e := d.teacherGame(ctx, lo+i)
			rows[i] = r
			return e
		})
		if err != nil {
			return err
		}
		for _, r := range rows {
			if d.br6 {
				// WTA needs boundaries, seat mapping and winner only.
				count += len(r.Obs)
				r.Obs, r.P = nil, nil
			}
			if err = enc.Encode(r); err != nil {
				return err
			}
			count += len(r.Obs)
		}
		if err = buf.Flush(); err != nil {
			return err
		}
		fmt.Printf("bootstrap=%d/%d decisions=%d rss=%dMB\n", lo+len(rows), n, count, residentMB())
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(path+".part", path)
}
