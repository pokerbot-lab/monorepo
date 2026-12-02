package vr

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"

	"pokerlab/internal/poker"
)

var ErrTournamentLimit = errors.New("VR source tournament exceeded its limit")

// CollectTournament uses the same policy for every actor, without
// exploration. The collector returns only public openings, not training
// rows. Even hands settled by forced blinds contribute a public start.
func CollectTournament(ctx context.Context, rules poker.Rules, seed uint64, maxHands, maxActions int,
	policy Policy,
) ([]poker.HandBoundary, error) {
	if maxHands < 1 || maxActions < 1 || policy == nil {
		return nil, fmt.Errorf("invalid VR source tournament settings")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := rules.Validate(); err != nil {
		return nil, err
	}
	boundary, state := poker.FirstTournamentHand(rules, poker.Seed(seed, 1))
	rng := poker.RNG(poker.Seed(seed, 2))
	out := make([]poker.HandBoundary, 0, min(32, maxHands))
	actions := 0
	for boundary.Hand != 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if len(out) >= maxHands {
			return nil, ErrTournamentLimit
		}
		out = append(out, boundary)
		for !state.Terminal() {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if actions >= maxActions {
				return nil, ErrTournamentLimit
			}
			grid, legal := state.Grid()
			p, err := policy(ctx, state.Observation())
			if err != nil {
				return nil, err
			}
			if err := checkDistribution(p, legal); err != nil {
				return nil, err
			}
			state, err = state.NextInHand(grid[sample(p, rng.Float64())])
			if err != nil {
				return nil, err
			}
			actions++
		}
		var err error
		boundary, state, err = state.FollowingTournamentHand()
		if err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

type StartClass uint8

const (
	Natural StartClass = iota
	Short
	Deep
	InheritedHU
	startClasses
)

type ScheduledStart struct {
	Start
	Class     StartClass
	Requested StartClass
}

type reservoir struct {
	capacity int
	rng      *rand.Rand
	seen     int
	rows     []poker.HandBoundary
}

func (r *reservoir) add(b poker.HandBoundary) {
	r.seen++
	if len(r.rows) < r.capacity {
		r.rows = append(r.rows, b)
		return
	}
	i := r.rng.IntN(r.seen)
	if i < r.capacity {
		r.rows[i] = b
	}
}

// StartPool is fresh for each iteration. Add complete source tournaments
// serially in source-ID order, never in worker completion order.
type StartPool struct {
	rules      poker.Rules
	reservoirs [startClasses]reservoir
}

func NewStartPool(rules poker.Rules, seed uint64, naturalCapacity, protectedCapacity int) (*StartPool, error) {
	if err := rules.Validate(); err != nil {
		return nil, err
	}
	if rules.PlayersAtStart() != 3 || naturalCapacity < 1 || protectedCapacity < 1 {
		return nil, fmt.Errorf("3-Max source pool requires positive natural and protected capacity")
	}
	out := &StartPool{rules: rules}
	for k := range out.reservoirs {
		capacity := protectedCapacity
		if k == int(Natural) {
			capacity = naturalCapacity
		}
		out.reservoirs[k] = reservoir{capacity: capacity, rng: poker.RNG(poker.Seed(seed, uint64(k)))}
	}
	return out, nil
}

func (p *StartPool) Add(b poker.HandBoundary) error {
	if !b.Valid(p.rules, b.Button) {
		return fmt.Errorf("invalid public VR start")
	}
	p.reservoirs[Natural].add(b)
	if b.Active() == 2 {
		p.reservoirs[InheritedHU].add(b)
	}
	bb := b.Blinds(p.rules)[1]
	smallest, largest, second := p.rules.TotalChips(), 0, 0
	for _, s := range b.Stacks {
		if s == 0 {
			continue
		}
		smallest = min(smallest, s)
		if s > largest {
			largest, second = s, largest
		} else {
			second = max(second, s)
		}
	}
	if smallest <= 3*bb {
		p.reservoirs[Short].add(b)
	}
	if second >= 35*bb {
		p.reservoirs[Deep].add(b)
	}
	return nil
}

func (p *StartPool) Seen() (out [startClasses]int) {
	for i, r := range p.reservoirs {
		out[i] = r.seen
	}
	return out
}

// Schedule reuses public states only; every episode independently redeals.
// The protected budget is split evenly across the declared classes. Missing
// classes backfill from natural while retaining the requested class for logs.
func (p *StartPool) Schedule(count, protected int, seed uint64) ([]ScheduledStart, error) {
	if count < 1 || count > 1<<20 || protected < 0 || protected > count || len(p.reservoirs[Natural].rows) == 0 {
		return nil, fmt.Errorf("invalid VR start schedule")
	}
	var rngs [startClasses]*rand.Rand
	for i := range rngs {
		rngs[i] = poker.RNG(poker.Seed(seed, 1, uint64(i)))
	}
	var rotations [poker.Seats + 1]int
	for n := 2; n <= poker.Seats; n++ {
		rotations[n] = poker.RNG(poker.Seed(seed, 2, uint64(n))).IntN(n)
	}
	out := make([]ScheduledStart, count)
	nextClass := 0
	for i := range out {
		requested := Natural
		if int64(i+1)*int64(protected)/int64(count) != int64(i)*int64(protected)/int64(count) {
			requested = Short + StartClass(nextClass%int(startClasses-Short))
			nextClass++
		}
		class := requested
		if len(p.reservoirs[class].rows) == 0 {
			class = Natural
		}
		rows := p.reservoirs[class].rows
		b := rows[rngs[class].IntN(len(rows))]
		n := b.Active()
		focal := buttonRelativeLive(b, rotations[n]%n)
		rotations[n]++
		out[i] = ScheduledStart{Start{b, focal}, class, requested}
	}
	return out, nil
}

func buttonRelativeLive(b poker.HandBoundary, i int) int {
	for d := range poker.Seats {
		s := (b.Button + d) % poker.Seats
		if b.Stacks[s] > 0 {
			if i == 0 {
				return s
			}
			i--
		}
	}
	panic("validated hand boundary has fewer live seats than expected")
}
