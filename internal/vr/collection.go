package vr

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"pokerlab/internal/poker"
)

type Collection struct {
	Seed                                   uint64
	Iteration, Workers                     int
	MaxHands, MaxActions, MaxHandDecisions int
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
		ep, err := SampleEpisode(ctx, rules, starts[i].Start, seed, c.Iteration, c.MaxHandDecisions, epsilon, policy, baseline)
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
