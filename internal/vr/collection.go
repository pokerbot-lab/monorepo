package vr

import (
	"context"
	"errors"
	"fmt"
	"sync"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type Collection struct {
	Seed                                   uint64
	Iteration, Workers                     int
	MaxHands, MaxActions, MaxHandDecisions int
	League                                 SeatPolicy
	Bot                                    SeatPolicy
	Critic                                 LeagueBaseline
	Exploration                            [3]float64
	Archives                               int
	Bots                                   int
	BotPercent, ArchivePercent             int
	AdvantageISCap                         float64 // Optional cap in traverser labels, never in the value backup.
	ExactTerminal                          bool
}

func (c Collection) valid() bool {
	return c.Iteration > 0 && c.Workers > 0 && c.Workers <= 8192
}

// CollectSources merges only complete tournaments into a new start pool.
// Results are consumed in tournament index order, not completion order.
func (c Collection) CollectSources(ctx context.Context, rules poker.Rules, n, naturalCapacity, protectedCapacity int,
	policy Policy,
) (*StartPool, error) {
	if !c.valid() || n < 1 {
		return nil, fmt.Errorf("invalid VR source collection settings")
	}
	pool, err := NewStartPool(rules, poker.Seed(c.Seed, 9011, uint64(c.Iteration)), naturalCapacity, protectedCapacity)
	if err != nil {
		return nil, err
	}
	if c.League != nil {
		return pool, c.collectLeague(ctx, rules, n, pool)
	}
	err = ordered(ctx, n, c.Workers, func(ctx context.Context, i int) ([]poker.HandBoundary, error) {
		seed := poker.Seed(c.Seed, 9012, uint64(c.Iteration), uint64(i))
		return CollectTournament(ctx, rules, seed, c.MaxHands, c.MaxActions, policy)
	}, func(_ int, rows []poker.HandBoundary) error {
		for _, b := range rows {
			if err := pool.Add(b); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return pool, nil
}

func (c Collection) collectLeague(ctx context.Context, rules poker.Rules, n int, pool *StartPool) error {
	if c.Archives < 0 || c.Archives > 2 || c.Bots < 0 || c.Bots > ScriptedBots ||
		c.BotPercent < 0 || c.ArchivePercent < 0 || c.BotPercent+c.ArchivePercent > 100 {
		return fmt.Errorf("invalid league opponent population")
	}
	type source struct {
		hands  []poker.HandBoundary
		roster Roster
		bots   [poker.Seats]uint8
	}
	return ordered(ctx, n, c.Workers, func(ctx context.Context, i int) (source, error) {
		rng := poker.RNG(poker.Seed(c.Seed, 9015, uint64(c.Iteration), uint64(i)))
		roster := Roster{1, 2, 3}
		rng.Shuffle(len(roster), func(i, j int) { roster[i], roster[j] = roster[j], roster[i] })
		bots := [poker.Seats]uint8{}
		if c.BotPercent+c.ArchivePercent == 0 {
			if c.Archives != 0 && i%4 == 0 {
				roster[rng.IntN(poker.Seats)] = uint8(4 + rng.IntN(c.Archives))
			}
		} else {
			bucket := i % 100
			seat := rng.IntN(poker.Seats)
			selfEnd := 100 - c.BotPercent - c.ArchivePercent
			if bucket < selfEnd {
				// pure league self-play
			} else if bucket < selfEnd+c.BotPercent && c.Bots > 0 {
				roster[seat] = 4
				bots[seat] = uint8(1 + rng.IntN(c.Bots))
			} else if c.Archives > 0 {
				roster[seat] = uint8(4 + rng.IntN(c.Archives))
			}
		}
		seed := poker.Seed(c.Seed, 9012, uint64(c.Iteration), uint64(i))
		hands, err := collectTournament(ctx, rules, seed, c.MaxHands, c.MaxActions, func(ctx context.Context, s poker.State) (Distribution, error) {
			if bots[s.Actor] != 0 {
				return c.Bot(ctx, bots[s.Actor], s.Observation())
			}
			return c.League(ctx, roster[s.Actor], s.Observation())
		})
		return source{hands, roster, bots}, err
	}, func(_ int, rows source) error {
		for _, b := range rows.hands {
			if err := pool.addWithBots(b, rows.roster, rows.bots); err != nil {
				return err
			}
		}
		return nil
	})
}

// Episodes runs the supplied immutable shard slice, using its absolute
// offset for the deal/action seed. Output order survives concurrency and
// shard repartitioning. Callers must stage output and publish only on success.
func (c Collection) Episodes(ctx context.Context, rules poker.Rules, starts []ScheduledStart, offset int,
	epsilon float64, policy Policy, baseline Baseline, emit func(index int, episode Episode) error,
) error {
	if !c.valid() || offset < 0 || len(starts) == 0 || emit == nil {
		return fmt.Errorf("invalid VR episode collection settings")
	}
	return ordered(ctx, len(starts), c.Workers, func(ctx context.Context, i int) (Episode, error) {
		seed := poker.Seed(c.Seed, 9013, uint64(c.Iteration), uint64(offset)+uint64(i))
		start, eps := starts[i].Start, epsilon
		if c.League != nil {
			if !start.validRoster() {
				return Episode{}, fmt.Errorf("invalid league traverser")
			}
			id := start.Roster[start.Traverser]
			eps = c.Exploration[id-1]
		}
		ep, err := sampleEpisode(ctx, rules, start, seed, c.Iteration, c.MaxHandDecisions, eps,
			policy, baseline, c.League, c.Bot, c.Critic, c.AdvantageISCap, c.ExactTerminal)
		if errors.Is(err, ErrHandLimit) {
			// Count the scheduled attempt, but never replace it with a hand
			// selected for having shorter or more convenient play.
			return Episode{Aborted: true}, nil
		}
		return ep, err
	}, func(i int, ep Episode) error {
		return emit(offset+i, ep)
	})
}

// Keep at most one result window in memory. An invalid window is never
// emitted, even if some workers completed before its failed episode.
func ordered[T any](ctx context.Context, n, width int, work func(context.Context, int) (T, error),
	emit func(int, T) error,
) error {
	type result struct {
		value T
		err   error
	}
	window := make([]result, min(width, n))
	for start := 0; start < n; start += width {
		if err := ctx.Err(); err != nil {
			return err
		}
		batch := window[:min(width, n-start)]
		var workers sync.WaitGroup
		for j := range batch {
			workers.Go(func() {
				batch[j].value, batch[j].err = work(ctx, start+j)
			})
		}
		workers.Wait()
		if err := ctx.Err(); err != nil {
			return err
		}
		for j, r := range batch {
			if r.err != nil {
				return fmt.Errorf("VR root %d: %w", start+j, r.err)
			}
		}
		for j, r := range batch {
			if err := emit(start+j, r.value); err != nil {
				return err
			}
		}
		clear(batch)
	}
	return ctx.Err()
}
