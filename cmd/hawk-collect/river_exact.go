package main

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	river "github.com/pokerbot-lab/poker-core/solver"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/vr"
)

// collectRiverExact plays heads-up hands from inherited stacks until the tracked
// seat reaches a river decision, solves that subgame with the public-river CFR+
// solver, and writes the solved action distribution as the training target.
// This replaces the sampled rollout advantage on the river with an exact value.
func collectRiverExact(ctx context.Context, cfg collectConfig) error {
	st := &stats{}
	c := newCollector(cfg.cap, st)
	start := time.Now()
	resolver, err := river.New(river.Config{Iterations: cfg.riverIterations, MaxNodes: cfg.riverNodes,
		MaxLikelihood: 16000, Workers: 4, Blend: 1})
	if err != nil {
		return err
	}
	stop := make(chan struct{})
	go func() {
		t := time.NewTicker(5 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-stop:
				return
			case <-t.C:
				fmt.Printf("progress river_exact attempts=%d solved=%d rows=%d elapsed=%s\n",
					st.attempts.Load(), st.success.Load(), st.rows.Load(), time.Since(start))
			}
		}
	}()
	defer close(stop)

	perWorker := (cfg.hands + cfg.workers - 1) / cfg.workers
	var wg sync.WaitGroup
	var firstErr error
	var once sync.Once
	for wi := 0; wi < cfg.workers; wi++ {
		wg.Add(1)
		go func(wi int) {
			defer wg.Done()
			path := filepath.Join(cfg.out, fmt.Sprintf("worker-%05d.parquet", wi))
			budget := &cfr.DatasetBudget{Limit: 0}
			err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
				rng := poker.RNG(poker.Seed(cfg.seed, 91, uint64(wi)))
				produced := 0
				for produced < perWorker {
					if ctx.Err() != nil {
						return nil
					}
					attempt := st.attempts.Add(1)
					seed := poker.Seed(cfg.seed, 93, uint64(wi), uint64(attempt))
					seat := rng.IntN(2)
					pick := huStacks[rng.IntN(len(huStacks))]
					table := cfg.pool.table(seat, rng)
					blueprint := cfg.pool.current.cfrAgent()
					s := poker.NewHeadsUp(cfg.rules, seed, pick[0], rng.IntN(3))
					solved := false
					for !s.Terminal() {
						if s.Street == 3 && s.Actor == seat {
							target, ok, serr := resolver.SolveTarget(ctx, s, blueprint, cfg.pool.current, cfg.riverTau)
							if serr != nil {
								return serr
							}
							if ok {
								obs, merr := proto.Marshal(s.Observation())
								if merr != nil {
									return merr
								}
								converted := make([]float32, poker.ActionCount)
								for i, v := range target {
									converted[i] = float32(v)
								}
								example := cfr.Example{Observation: obs, Target: converted, Iteration: int32(cfg.iteration)}
								if c.allow(example) {
									if err := emit(example); err != nil {
										return err
									}
									st.rows.Add(1)
									st.success.Add(1)
									produced++
									solved = true
								}
							} else {
								st.aborted.Add(1)
							}
							break
						}
						grid, mask := s.Grid()
						d, derr := table[s.Actor](ctx, s, nil)
						if derr != nil {
							return derr
						}
						slot, derr := vr.Draw(vr.Distribution(d), mask, rng.Float64())
						if derr != nil {
							return derr
						}
						s, derr = s.NextInHand(grid[slot])
						if derr != nil {
							return derr
						}
					}
					if !solved {
						st.aborted.Add(1)
					}
				}
				return nil
			})
			if err != nil {
				once.Do(func() { firstErr = err })
			}
		}(wi)
	}
	wg.Wait()
	if firstErr != nil {
		return firstErr
	}
	fmt.Printf("river_exact solved=%d rows=%d attempts=%d elapsed=%s\n",
		st.success.Load(), st.rows.Load(), st.attempts.Load(), time.Since(start))
	return nil
}
