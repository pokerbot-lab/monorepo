package river

import (
	"context"
	"errors"
	"fmt"
	"math"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type AuditConfig struct {
	Roots, Replays, Workers, MaxLikelihood int
	Seed                                   uint64
}

func (c AuditConfig) Validate() error {
	if c.Roots < 1 || c.Roots > 4096 || c.Replays < 2 || c.Replays > 512 ||
		c.Workers < 1 || c.Workers > 32 || c.MaxLikelihood < 1 || c.MaxLikelihood > 100000 {
		return fmt.Errorf("invalid HU audit budgets")
	}
	return nil
}

type RangeAudit struct {
	Scored              int         `json:"scored_rivers"`
	BlueprintNLL        float64     `json:"blueprint_nll"`
	KnownOpponentNLL    float64     `json:"known_opponent_nll"`
	UniformNLL          float64     `json:"uniform_nll"`
	BlueprintZero       int         `json:"blueprint_zero_support"`
	KnownOpponentZero   int         `json:"known_opponent_zero_support"`
	BlueprintMinusKnown *[2]float64 `json:"blueprint_minus_known_ci95,omitempty"`
}

type LeafAudit struct {
	Boundaries         int     `json:"nonterminal_settlements"`
	ReplaysPerBoundary int     `json:"replays_per_settlement"`
	MeanChipShare      float64 `json:"mean_chip_share"`
	MeanRolloutWin     float64 `json:"mean_rollout_win"`
	ObservedRMSE       float64 `json:"observed_rmse"`
	NoiseAdjustedMSE   float64 `json:"noise_adjusted_mse"`
}

type AuditReport struct {
	Roots           int         `json:"starting_hands"`
	Reached         int         `json:"reached_river"`
	ExactEnds       int         `json:"terminal_on_river"`
	RangeBudgetSkip int         `json:"range_budget_skips"`
	Range           *RangeAudit `json:"range,omitempty"`
	Leaf            *LeafAudit  `json:"leaf,omitempty"`
}

type auditCase struct {
	reached, exactEnd, budgetSkip bool
	rangeScore                    *rangeScore
	leaf                          *leafScore
}

type rangeScore struct {
	blueprint, known         float64
	blueprintZero, knownZero bool
}

type leafScore struct{ share, win float64 }

// Audit plays the prefixes under the supplied frozen policies. Unlike a
// scripted river fixture, the reach of every recorded action is evidence.
// The actual opponent's cards are used only to score the finished forecast.
func Audit(ctx context.Context, rules poker.Rules, cfg AuditConfig, policy, opponent cfr.Agent, counts *cfr.Counters) (AuditReport, error) {
	if err := cfg.Validate(); err != nil {
		return AuditReport{}, err
	}
	cases := make([]auditCase, cfg.Roots)
	err := cfr.Parallel(ctx, cfg.Roots, min(8, cfg.Workers), func(ctx context.Context, i int) error {
		seed := poker.Seed(cfg.Seed, 1, uint64(i))
		focal := i % 2
		table := cfr.Table{opponent, opponent}
		table[focal] = policy
		total := poker.Seats * rules.StartingStack
		stack := total * [3]int{5, 6, 4}[i%3] / 10
		start := poker.NewHeadsUp(rules, seed, stack, min(2, len(rules.Levels)-1))
		s, err := cfr.PlayUntil(ctx, start, table, poker.Seed(seed, 2), counts, func(s poker.State) bool {
			return s.Hand != 1 || s.IsHeadsUpRiver()
		})
		if err != nil {
			return err
		}
		if s.Hand != 1 || !s.IsHeadsUpRiver() {
			counts.Roots.Add(1)
			return nil
		}
		item := &cases[i]
		item.reached = true
		item.rangeScore, item.budgetSkip, err = auditRange(ctx, s, focal, policy, opponent, cfg)
		if err != nil {
			return err
		}
		after, err := settleAudit(ctx, s, table, poker.Seed(seed, 3), counts)
		if err != nil {
			return err
		}
		if after.Winner() >= 0 {
			item.exactEnd = true
			counts.Games.Add(1)
		} else {
			var wins int
			for j := range cfg.Replays {
				round, err := after.Continue(poker.Seed(seed, 4, uint64(j)))
				if err != nil {
					return err
				}
				end, err := cfr.Play(ctx, round, table, poker.Seed(seed, 5, uint64(j)), counts)
				if err != nil {
					return err
				}
				if end.Winner() == focal {
					wins++
				}
			}
			item.leaf = &leafScore{after.ChipShare(focal), float64(wins) / float64(cfg.Replays)}
		}
		counts.Roots.Add(1)
		return nil
	})
	if err != nil {
		return AuditReport{}, err
	}
	return summarizeAudit(cases, cfg.Replays), nil
}

func auditRange(ctx context.Context, s poker.State, focal int, policy, opponent cfr.Agent, cfg AuditConfig) (*rangeScore, bool, error) {
	view, err := s.RiverPublic()
	if err != nil {
		return nil, false, err
	}
	rival := 0
	if s.Actor == focal {
		rival = 1
	}
	hands := handsOn(view.Board)
	actions := evidence(view.Prefix, 0)
	other := actions[:0]
	for _, a := range actions {
		if a.Player == rival {
			other = append(other, a)
		}
	}
	if len(hands)*len(other) > cfg.MaxLikelihood {
		return nil, true, nil
	}
	forecast := func(player cfr.Agent) ([]float64, error) {
		p, err := likelihood(ctx, player, hands, other, cfg.Workers)
		if errors.Is(err, errEmptyReach) {
			return nil, nil // Score a zero-support forecast, do not discard it.
		}
		return p[rival], err
	}
	assumed, err := forecast(policy)
	if err != nil {
		return nil, false, err
	}
	actualModel, err := forecast(opponent)
	if err != nil {
		return nil, false, err
	}
	labels, err := s.RiverAuditHoles()
	if err != nil {
		return nil, false, err
	}
	h, o := findHand(hands, labels[focal]), findHand(hands, labels[1-focal])
	if h < 0 || o < 0 || !compatible(hands[h], hands[o]) {
		return nil, false, fmt.Errorf("invalid hidden labels for audit river")
	}
	b := conditionalProb(hands, assumed, h, o)
	k := conditionalProb(hands, actualModel, h, o)
	nll := func(p float64) float64 { return -math.Log(max(1e-12, p)) }
	return &rangeScore{nll(b), nll(k), b == 0, k == 0}, false, nil
}

func findHand(hands []hand, cards [2]poker.Card) int {
	cards[0], cards[1] = min(cards[0], cards[1]), max(cards[0], cards[1])
	for i, h := range hands {
		if h.cards == cards {
			return i
		}
	}
	return -1
}

func conditionalProb(hands []hand, probabilities []float64, focal, rival int) float64 {
	if len(probabilities) == 0 || !compatible(hands[focal], hands[rival]) {
		return 0
	}
	var total float64
	for i, p := range probabilities {
		if compatible(hands[focal], hands[i]) {
			total += p
		}
	}
	if total == 0 {
		return 0
	}
	return probabilities[rival] / total
}

func settleAudit(ctx context.Context, s poker.State, table cfr.Table, seed uint64, counts *cfr.Counters) (*poker.HUAfterRiver, error) {
	rng := poker.RNG(seed)
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		counts.Nodes.Add(1)
		grid, mask := s.Grid()
		p, err := table[s.Actor](ctx, s, nil)
		if err != nil {
			return nil, err
		}
		i := p.Sample(rng)
		if i < 0 || mask&(1<<i) == 0 {
			return nil, fmt.Errorf("illegal policy sample at river audit")
		}
		before, after, err := s.AuditRiverAction(grid[i])
		if err != nil || after != nil {
			return after, err
		}
		s = before
	}
}

func summarizeAudit(cases []auditCase, replays int) AuditReport {
	out := AuditReport{Roots: len(cases)}
	r := RangeAudit{UniformNLL: math.Log(45 * 44 / 2)}
	l := LeafAudit{ReplaysPerBoundary: replays}
	var leafSquares, diffSquares, rolloutNoise float64
	for _, item := range cases {
		if item.reached {
			out.Reached++
		}
		if item.exactEnd {
			out.ExactEnds++
		}
		if item.budgetSkip {
			out.RangeBudgetSkip++
		}
		if x := item.rangeScore; x != nil {
			r.Scored++
			r.BlueprintNLL += x.blueprint
			r.KnownOpponentNLL += x.known
			if x.blueprintZero {
				r.BlueprintZero++
			}
			if x.knownZero {
				r.KnownOpponentZero++
			}
		}
		if x := item.leaf; x != nil {
			l.Boundaries++
			l.MeanChipShare += x.share
			l.MeanRolloutWin += x.win
			gap := x.share - x.win
			leafSquares += gap * gap
			rolloutNoise += x.win * (1 - x.win) / float64(replays-1)
		}
	}
	if r.Scored > 0 {
		n := float64(r.Scored)
		r.BlueprintNLL /= n
		r.KnownOpponentNLL /= n
		if r.Scored > 1 {
			delta := r.BlueprintNLL - r.KnownOpponentNLL
			for _, item := range cases {
				if x := item.rangeScore; x != nil {
					d := x.blueprint - x.known - delta
					diffSquares += d * d
				}
			}
			half := 1.96 * math.Sqrt(diffSquares/(n-1)/n)
			r.BlueprintMinusKnown = &[2]float64{delta - half, delta + half}
		}
		out.Range = &r
	}
	if l.Boundaries > 0 {
		n := float64(l.Boundaries)
		l.MeanChipShare /= n
		l.MeanRolloutWin /= n
		l.ObservedRMSE = math.Sqrt(leafSquares / n)
		l.NoiseAdjustedMSE = (leafSquares - rolloutNoise) / n
		out.Leaf = &l
	}
	return out
}
