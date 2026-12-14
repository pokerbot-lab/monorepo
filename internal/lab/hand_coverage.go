package lab

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log"
	"math/bits"
	"slices"
	"sync"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
)

type HandCoverageProfile struct {
	Name           string             `json:"profile"`
	AssignedMedian int                `json:"assigned_median"`
	ReachedMedian  int                `json:"reached_median"`
	BranchedMedian int                `json:"branched_median"`
	Hands          []HandCoverageBin  `json:"by_line_and_target"`
	Cells          []HandCoverageCell `json:"by_target_mode_position_depth"`
}

type HandCoverageBin struct {
	Line       int    `json:"line"`
	Target     int    `json:"target"`
	Assigned   uint64 `json:"assigned"`
	Missed     uint64 `json:"missed_prefix"`
	Reached    uint64 `json:"reached"`
	Branched   uint64 `json:"branched"`
	Aborted    uint64 `json:"aborted"`
	NoHero     uint64 `json:"completed_no_hero_decision"`
	OnlyForced uint64 `json:"completed_only_forced"`
	Rows       uint64 `json:"rows"`
	Nodes      uint64 `json:"nodes_including_prefix"`
	Leaves     uint64 `json:"settled_leaves"`
}

type HandCoverageCell struct {
	Target   int    `json:"target"`
	Mode     int    `json:"players"`
	Position string `json:"position"`
	Depth    string `json:"effective_stack_bb"`
	Rows     uint64 `json:"rows"`
	Multi    uint64 `json:"multi_action_rows"`
	Branched uint64 `json:"branched_roots_at_first_hero_branch"`
}

type handCoverageKey struct {
	target, mode    int
	position, depth string
}

func classifyCoverageRow(raw []byte) (handCoverageKey, int, bool, error) {
	var ob wire.Observation
	if err := proto.Unmarshal(raw, &ob); err != nil {
		return handCoverageKey{}, 0, false, err
	}
	g := ob.Globals
	if len(g) != 32 || g[7] <= 0 || (g[1] != 2 && g[1] != 3) || ob.Legal == 0 || ob.Legal >= 1<<poker.ActionCount {
		return handCoverageKey{}, 0, false, fmt.Errorf("invalid coverage observation")
	}
	position := "bb"
	switch {
	case g[12] == 0 && g[1] == 2:
		position = "btn_sb"
	case g[12] == 0:
		position = "btn"
	case g[13] == 0:
		position = "sb"
	}
	var largest int32
	for _, off := range []int{20, 24} {
		if g[off+3] >= 2 {
			largest = max(largest, g[off]+g[off+1])
		}
	}
	stack, bb := min(g[16]+g[17], largest), g[7]
	depth := "25+"
	switch {
	case stack < 5*bb:
		depth = "<5"
	case stack < 10*bb:
		depth = "5-<10"
	case stack < 15*bb:
		depth = "10-<15"
	case stack < 25*bb:
		depth = "15-<25"
	}
	return handCoverageKey{int(g[2]), int(g[1]), position, depth}, len(ob.History), bits.OnesCount32(ob.Legal) > 1, nil
}

func measureHandCoverage(ctx context.Context, o TournamentLengthOptions, lines int, name string,
	rootTable func(int, int) (rootPlan, cfr.Table), rules poker.Rules,
) (HandCoverageProfile, error) {
	p := HandCoverageProfile{Name: name}
	var mu sync.Mutex
	hands := make([][48]HandCoverageBin, lines)
	cells := make(map[handCoverageKey]HandCoverageCell)
	serial := func(ctx context.Context, n int, run cfr.Root, emit func(cfr.Example) error) error {
		for i := range n {
			if err := run(ctx, i, emit); err != nil {
				return err
			}
		}
		return nil
	}
	err := cfr.Parallel(ctx, lines*o.Roots, o.Workers, func(ctx context.Context, i int) error {
		line, n := i%lines, i/lines
		root, table := rootTable(line, n)
		target := cfr.MatchedHandTarget(root.seed, root.seat)
		counts := &cfr.Counters{}
		local := make(map[handCoverageKey][2]uint64)
		firstDepth := -1
		var first handCoverageKey
		out, err := cfr.HandRegretRoot(ctx, rules, root.seed, root.seat, 1, target, table, serial, counts, func(e cfr.Example) error {
			cell, depth, multi, err := classifyCoverageRow(e.Observation)
			if err != nil {
				return err
			}
			if cell.target != target {
				return fmt.Errorf("coverage row escaped target %d", target)
			}
			count := local[cell]
			count[0]++
			if multi {
				count[1]++
				if firstDepth == -1 || depth < firstDepth {
					firstDepth, first = depth, cell
				}
			}
			local[cell] = count
			return nil
		})
		aborted := errors.Is(err, cfr.ErrFullRegretDepth)
		if err != nil && !aborted {
			return err
		}
		mu.Lock()
		defer mu.Unlock()
		bin := &hands[line][target]
		bin.Line, bin.Target = line, target
		bin.Assigned++
		bin.Nodes += counts.Nodes.Load()
		if aborted {
			bin.Aborted++
			bin.Reached++
			return nil
		}
		if !out.Reached {
			bin.Missed++
			return nil
		}
		bin.Reached++
		bin.Leaves += out.SettledHands
		switch {
		case firstDepth >= 0:
			bin.Branched++
		case len(local) != 0:
			bin.OnlyForced++
		default:
			bin.NoHero++
		}
		for key, count := range local {
			bin.Rows += count[0]
			cell := cells[key]
			cell.Target, cell.Mode, cell.Position, cell.Depth = key.target, key.mode, key.position, key.depth
			cell.Rows += count[0]
			cell.Multi += count[1]
			if firstDepth >= 0 && key == first {
				cell.Branched++
			}
			cells[key] = cell
		}
		return nil
	})
	if err != nil {
		return p, err
	}
	var assigned, reached, branched [48]uint64
	for _, line := range hands {
		for h, bin := range line {
			if bin.Assigned != 0 {
				p.Hands = append(p.Hands, bin)
				assigned[h] += bin.Assigned
				reached[h] += bin.Reached
				branched[h] += bin.Branched
			}
		}
	}
	keys := make([]handCoverageKey, 0, len(cells))
	for key := range cells {
		keys = append(keys, key)
	}
	slices.SortFunc(keys, func(a, b handCoverageKey) int {
		return cmp.Or(cmp.Compare(a.target, b.target), cmp.Compare(a.mode, b.mode),
			cmp.Compare(a.position, b.position), cmp.Compare(a.depth, b.depth))
	})
	for _, key := range keys {
		p.Cells = append(p.Cells, cells[key])
	}
	p.AssignedMedian, p.ReachedMedian, p.BranchedMedian = coverageMedian(assigned[:]), coverageMedian(reached[:]), coverageMedian(branched[:])
	log.Printf("%s: target coverage medians assigned=%d reached=%d branched=%d", name, p.AssignedMedian, p.ReachedMedian, p.BranchedMedian)
	return p, nil
}

func coverageMedian(bins []uint64) int {
	var total, cum uint64
	for _, count := range bins {
		total += count
	}
	if total == 0 {
		return 0
	}
	for i, count := range bins {
		cum += count
		if cum*2 >= total {
			return i
		}
	}
	return 0
}
