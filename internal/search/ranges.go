package search

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"sort"
	"sync/atomic"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type combo struct {
	cards [2]poker.Card
	mask  uint64
}

type posterior struct {
	hands  []combo
	seats  []int
	first  []float64 // cumulative (joint marginal if two rivals)
	second []float64 // unnormalized likelihood after max-log scaling
}

func availableHands(view poker.SearchView) []combo {
	var blocked uint64
	for _, c := range append(view.Board(), view.HeroHand()[0], view.HeroHand()[1]) {
		blocked |= uint64(1) << c
	}
	var out []combo
	for a := poker.Card(0); a < 52; a++ {
		for b := a + 1; b < 52; b++ {
			mask := uint64(1)<<a | uint64(1)<<b
			if blocked&mask == 0 {
				out = append(out, combo{[2]poker.Card{a, b}, mask})
			}
		}
	}
	return out
}

func buildPosterior(ctx context.Context, v poker.SearchView, policy cfr.Agent, cfg Config) (posterior, int, string, error) {
	out := posterior{hands: availableHands(v)}
	for i := range poker.Seats {
		if i != v.Hero() && v.LiveSeats()&(1<<i) != 0 {
			out.seats = append(out.seats, i)
		}
	}
	var steps [poker.Seats][]poker.SearchStep
	var rows int
	for _, e := range v.Prefix() {
		if e.Seat != v.Hero() && bits.OnesCount8(e.Legal) > 1 {
			steps[e.Seat] = append(steps[e.Seat], e)
			rows += len(out.hands)
		}
	}
	if rows > cfg.MaxLikelihood {
		return out, 0, "likelihood_budget", nil
	}
	var calls atomic.Int64
	weights := make([][]float64, len(out.seats))
	for i, seat := range out.seats {
		w := make([]float64, len(out.hands))
		if len(steps[seat]) > 0 {
			err := cfr.Parallel(ctx, len(out.hands), cfg.Workers, func(ctx context.Context, j int) error {
				for _, e := range steps[seat] {
					if err := ctx.Err(); err != nil {
						return err
					}
					calls.Add(1)
					p, err := policy(ctx, e.WithHand(out.hands[j].cards), nil)
					if err != nil {
						return err
					}
					if x := p[e.Slot]; x >= 0 && x <= 1 {
						w[j] += math.Log(x)
					} else {
						return fmt.Errorf("invalid search likelihood")
					}
				}
				return nil
			})
			if err != nil {
				return out, int(calls.Load()), "", err
			}
		}
		hi := math.Inf(-1)
		for _, x := range w {
			hi = max(hi, x)
		}
		if math.IsInf(hi, -1) {
			return out, int(calls.Load()), "empty_range", nil
		}
		for j, x := range w {
			w[j] = math.Exp(x - hi)
		}
		weights[i] = w
	}
	if len(weights) == 2 {
		out.second = weights[1]
		// The first rival's marginal includes the compatible mass of the
		// second. Drawing first from its uncorrected range would bias 3-Max.
		for i, hand := range out.hands {
			if i%64 == 0 && ctx.Err() != nil {
				return out, int(calls.Load()), "", ctx.Err()
			}
			if weights[0][i] == 0 {
				continue
			}
			total := 0.0
			for j, other := range out.hands {
				if hand.mask&other.mask == 0 {
					total += out.second[j]
				}
			}
			weights[0][i] *= total
		}
	}
	out.first = weights[0]
	for i := 1; i < len(out.first); i++ {
		out.first[i] += out.first[i-1]
	}
	if out.first[len(out.first)-1] == 0 {
		return out, int(calls.Load()), "empty_range", nil
	}
	return out, rows, "", ctx.Err()
}

func drawCDF(cdf []float64, u float64) int {
	total := cdf[len(cdf)-1]
	x := min(u*total, math.Nextafter(total, 0))
	return sort.Search(len(cdf), func(i int) bool { return cdf[i] > x })
}

func (p posterior) deal(r *rand.Rand, work []float64) [poker.Seats][2]poker.Card {
	var out [poker.Seats][2]poker.Card
	a := p.hands[drawCDF(p.first, r.Float64())]
	out[p.seats[0]] = a.cards
	if len(p.seats) == 2 {
		total := 0.0
		for i, h := range p.hands {
			if h.mask&a.mask == 0 {
				total += p.second[i]
			}
			work[i] = total
		}
		out[p.seats[1]] = p.hands[drawCDF(work, r.Float64())].cards
	}
	return out
}
