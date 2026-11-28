package cfr

import (
	"context"
	"fmt"
	"math"

	"pokerlab/internal/poker"
)

type Lineup struct {
	Name     string
	Opponent [2]Agent
	HeadsUp  bool
	Start    func(poker.Rules, uint64, int) (poker.State, error)
	// Pairs, when supplied, freezes a balanced roster for 3-max blocks.
	// The candidate and control always see the same two agents.
	Pairs [][2]Agent
}

func Baselines() []Lineup {
	return []Lineup{
		{Name: "random 3-max", Opponent: [2]Agent{Random, Random}},
		{Name: "push/fold + pressure 3-max", Opponent: [2]Agent{Heuristic("pushfold"), Heuristic("pressure")}},
		{Name: "tight HU", Opponent: [2]Agent{Heuristic("tight")}, HeadsUp: true},
	}
}

type Score struct {
	Lineup       string      `json:"lineup"`
	HeadsUp      bool        `json:"heads_up"`
	Seeds        int         `json:"seed_blocks"`
	GamesPerSide int         `json:"games_per_side"`
	WinPct       float64     `json:"win_pct"`
	BaseWinPct   float64     `json:"base_win_pct"`
	DeltaPct     float64     `json:"delta_pct_points"`
	IntervalPct  *[2]float64 `json:"delta_pct_points_ci95,omitempty"`
	EV4          *float64    `json:"conditional_ev4_buyins,omitempty"`
	DeltaEV4     *float64    `json:"delta_ev4_buyins,omitempty"`
}

func Evaluate(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger, incumbent Agent, lineup Lineup,
) (Score, error) {
	return evaluate(ctx, rules, seed, seeds, workers, c,
		func(uint64, int) Agent { return challenger }, func(uint64, int) Agent { return incumbent }, lineup)
}

// EvaluateMixture plays a weighted mixture of frozen strategies, selecting
// one before any action and using it for the entire tournament.
func EvaluateMixture(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger []Snapshot, incumbent Agent, lineup Lineup,
) (Score, error) {
	if err := validateMixture(challenger); err != nil {
		return Score{}, err
	}
	return evaluate(ctx, rules, seed, seeds, workers, c, mixtureSelector(challenger),
		func(uint64, int) Agent { return incumbent }, lineup)
}

// EvaluateMixturePair couples each tournament's teacher draw using the same
// seed on both sides, without sharing a mutable RNG between the policies.
func EvaluateMixturePair(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger, incumbent []Snapshot, lineup Lineup,
) (Score, error) {
	if err := validateMixture(challenger); err != nil {
		return Score{}, fmt.Errorf("challenger mixture: %w", err)
	}
	if err := validateMixture(incumbent); err != nil {
		return Score{}, fmt.Errorf("control mixture: %w", err)
	}
	return evaluate(ctx, rules, seed, seeds, workers, c, mixtureSelector(challenger), mixtureSelector(incumbent), lineup)
}

func mixtureSelector(mix []Snapshot) func(uint64, int) Agent {
	return func(deal uint64, seat int) Agent {
		return sampleSnapshot(poker.RNG(poker.Seed(deal, 42, uint64(seat))), mix)
	}
}

func validateMixture(mix []Snapshot) error {
	if len(mix) == 0 {
		return fmt.Errorf("empty arena mixture")
	}
	var total int
	for _, s := range mix {
		if s.Agent == nil || s.Weight < 1 || s.Weight > math.MaxInt-total {
			return fmt.Errorf("invalid arena snapshot")
		}
		total += s.Weight
	}
	return nil
}

func (l Lineup) placements() int {
	if l.HeadsUp {
		return 2
	}
	return 3
}

func (l Lineup) deal(rules poker.Rules, seed uint64, i int) (poker.State, error) {
	if l.Start != nil {
		return l.Start(rules, seed, i)
	}
	if l.HeadsUp {
		// Equal and unequal stacks, independent of starts in 3-max.
		stack := rules.StartingStack * (2 + i%3) / 2
		return poker.NewHeadsUp(rules, seed, stack, min(3, len(rules.Levels)-1)), nil
	}
	return poker.New(rules, seed), nil
}

func (l Lineup) table(seat, block int) (t Table) {
	opponents := l.Opponent
	if len(l.Pairs) != 0 {
		opponents = l.Pairs[(block/2)%len(l.Pairs)]
	}
	if l.HeadsUp {
		t[(seat+1)%2] = opponents[0]
	} else {
		t[(seat+1)%3] = opponents[block%2]
		t[(seat+2)%3] = opponents[1-block%2]
	}
	return t
}

type pairedWins struct{ candidate, base int }

// ArenaOutcomes records the absolute winner in each hero rotation. HU uses
// only columns 0 and 1; its third column is -1. Keep the original seed
// blocks so two separately trained arms can be paired after weight expiry.
func ArenaOutcomes(ctx context.Context, rules poker.Rules, seed uint64, blocks, workers int, c *Counters,
	hero Agent, lineup Lineup,
) ([][3]int, error) {
	out := make([][3]int, blocks)
	err := Parallel(ctx, blocks, workers, func(ctx context.Context, i int) error {
		deal := poker.Seed(seed, 40, uint64(i))
		start, err := lineup.deal(rules, deal, i)
		if err != nil {
			return err
		}
		out[i] = [3]int{-1, -1, -1}
		for seat := range lineup.placements() {
			table := lineup.table(seat, i)
			table[seat] = hero
			end, err := Play(ctx, start, table, poker.Seed(deal, 41, uint64(seat)), c)
			if err != nil {
				return err
			}
			out[i][seat] = end.Winner()
		}
		c.Roots.Add(1)
		return nil
	})
	return out, err
}

// CompareArenaOutcomes pairs published winner rotations by shared seed block.
// Each outer element is a different line/lineup on those same blocks.
func CompareArenaOutcomes(name string, hu bool, candidate, baseline [][][3]int) (Score, error) {
	if len(candidate) == 0 || len(candidate) != len(baseline) || len(candidate[0]) < 2 {
		return Score{}, fmt.Errorf("no comparable frozen outcome blocks")
	}
	slots := 3
	if hu {
		slots = 2
	}
	out := make([]pairedWins, len(candidate[0]))
	for i, a := range candidate {
		b := baseline[i]
		if len(a) != len(out) || len(b) != len(out) {
			return Score{}, fmt.Errorf("paired outcomes use different block counts")
		}
		for n := range out {
			for h := range slots {
				if a[n][h] == h {
					out[n].candidate++
				}
				if b[n][h] == h {
					out[n].base++
				}
			}
		}
	}
	return summarizePaired(name, hu, slots*len(candidate), out), nil
}

// PairedArena retains the seed blocks so several fixed pairs/lineups can be
// summarized without treating repeated deals as independent observations.
type PairedArena struct {
	lineup Lineup
	seed   uint64
	blocks []pairedWins
}

func EvaluatePairedArena(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger, incumbent Agent, lineup Lineup,
) (PairedArena, error) {
	blocks, err := evaluateBlocks(ctx, rules, seed, seeds, workers, c,
		func(uint64, int) Agent { return challenger }, func(uint64, int) Agent { return incumbent }, lineup)
	return PairedArena{lineup, seed, blocks}, err
}

// EvaluatePolicyAgainstTeachers draws one frozen teacher per control
// tournament, matching the semantics of Strategy data generation.
func EvaluatePolicyAgainstTeachers(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int,
	c *Counters, policy Agent, teachers []Snapshot, lineup Lineup,
) (PairedArena, error) {
	if err := validateMixture(teachers); err != nil {
		return PairedArena{}, err
	}
	blocks, err := evaluateBlocks(ctx, rules, seed, seeds, workers, c,
		func(uint64, int) Agent { return policy }, mixtureSelector(teachers), lineup)
	return PairedArena{lineup, seed, blocks}, err
}

func (p PairedArena) Score() Score {
	return summarizeArena(p.lineup, p.blocks)
}

// CombinedArenaScore gives each pair and lineup equal weight within a mode.
// Combine first by seed block and calculate the interval on those sums.
func CombinedArenaScore(name string, pairs []PairedArena) (Score, error) {
	if len(pairs) == 0 || len(pairs[0].blocks) < 2 {
		return Score{}, fmt.Errorf("no compatible paired arena blocks")
	}
	first := pairs[0]
	blocks := make([]pairedWins, len(first.blocks))
	for _, pair := range pairs {
		if pair.seed != first.seed || pair.lineup.HeadsUp != first.lineup.HeadsUp || len(pair.blocks) != len(blocks) {
			return Score{}, fmt.Errorf("cannot combine different seeds, modes, or block counts")
		}
		for i, b := range pair.blocks {
			blocks[i].candidate += b.candidate
			blocks[i].base += b.base
		}
	}
	return summarizePaired(name, first.lineup.HeadsUp, first.lineup.placements()*len(pairs), blocks), nil
}

func evaluate(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger, incumbent func(deal uint64, seat int) Agent, lineup Lineup,
) (Score, error) {
	results, err := evaluateBlocks(ctx, rules, seed, seeds, workers, c, challenger, incumbent, lineup)
	if err != nil {
		return Score{}, err
	}
	return summarizeArena(lineup, results), nil
}

func evaluateBlocks(ctx context.Context, rules poker.Rules, seed uint64, seeds, workers int, c *Counters,
	challenger, incumbent func(deal uint64, seat int) Agent, lineup Lineup,
) ([]pairedWins, error) {
	results := make([]pairedWins, seeds)
	err := Parallel(ctx, seeds, workers, func(ctx context.Context, i int) error {
		d := poker.Seed(seed, 40, uint64(i))
		start, err := lineup.deal(rules, d, i)
		if err != nil {
			return err
		}
		for seat := range lineup.placements() {
			r := poker.Seed(d, 41, uint64(seat))
			table := lineup.table(seat, i)
			table[seat] = challenger(d, seat)
			s, err := Play(ctx, start, table, r, c)
			if err != nil {
				return err
			}
			if s.Winner() == seat {
				results[i].candidate++
			}
			table[seat] = incumbent(d, seat)
			s, err = Play(ctx, start, table, r, c)
			if err != nil {
				return err
			}
			if s.Winner() == seat {
				results[i].base++
			}
		}
		c.Roots.Add(1)
		return nil
	})
	return results, err
}

func summarizeArena(lineup Lineup, results []pairedWins) Score {
	return summarizePaired(lineup.Name, lineup.HeadsUp, lineup.placements(), results)
}

func summarizePaired(name string, headsUp bool, placements int, results []pairedWins) Score {
	seeds := len(results)
	s := Score{Lineup: name, HeadsUp: headsUp, Seeds: seeds, GamesPerSide: seeds * placements}
	var wins, baselineWins int
	for _, block := range results {
		wins += block.candidate
		baselineWins += block.base
	}
	s.WinPct = 100 * float64(wins) / float64(s.GamesPerSide)
	s.BaseWinPct = 100 * float64(baselineWins) / float64(s.GamesPerSide)
	s.DeltaPct = 100 * float64(wins-baselineWins) / float64(s.GamesPerSide)
	if seeds >= 2 {
		var ss float64
		for _, block := range results {
			d := float64(block.candidate-block.base)*100/float64(placements) - s.DeltaPct
			ss += d * d
		}
		half := 1.96 * math.Sqrt(ss/float64(seeds-1)/float64(seeds))
		s.IntervalPct = &[2]float64{s.DeltaPct - half, s.DeltaPct + half}
	}
	if !headsUp {
		ev := 4*s.WinPct/100 - 1
		delta := 4 * s.DeltaPct / 100
		s.EV4, s.DeltaEV4 = &ev, &delta
	}
	return s
}
