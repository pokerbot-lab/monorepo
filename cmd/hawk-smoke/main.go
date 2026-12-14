package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"runtime"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type stats struct{ nodes, leaves int }

func walk(ctx context.Context, s poker.State, traverser int, start [poker.Seats]int, rng *rand.Rand, st *stats) float64 {
	if err := ctx.Err(); err != nil {
		return 0
	}
	st.nodes++
	if s.Terminal() {
		st.leaves++
		return float64(s.Players[traverser].Stack-start[traverser]) / 1500
	}
	grid, legal := s.Grid()
	if s.Actor == traverser {
		var sum, n float64
		for i := range grid {
			if legal&(1<<i) == 0 {
				continue
			}
			next, err := s.NextInHand(grid[i])
			if err != nil {
				panic(err)
			}
			sum += walk(ctx, next, traverser, start, rng, st)
			n++
		}
		if n == 0 {
			return 0
		}
		return sum / n
	}
	var choices []int
	for i := range grid {
		if legal&(1<<i) != 0 {
			choices = append(choices, i)
		}
	}
	if len(choices) == 0 {
		return 0
	}
	i := choices[rng.IntN(len(choices))]
	next, err := s.NextInHand(grid[i])
	if err != nil {
		panic(err)
	}
	return walk(ctx, next, traverser, start, rng, st)
}

func main() {
	rules, err := poker.LoadRules("config/spin3x4-vr.json")
	if err != nil {
		panic(err)
	}
	rules.ExactBlindClock = true
	const hands = 1000
	st := stats{}
	start := time.Now()
	for i := 0; i < hands; i++ {
		s := poker.New(rules, poker.Seed(424242, uint64(i)))
		var stacks [poker.Seats]int
		for j := range stacks {
			stacks[j] = s.Players[j].Stack
		}
		walk(context.Background(), s, 0, stacks, poker.RNG(poker.Seed(424242, uint64(i), 7)), &st)
	}
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("hands=%d nodes=%d leaves=%d nodes_per_hand=%.1f elapsed=%s heap=%dMB sys=%dMB\n", hands, st.nodes, st.leaves, float64(st.nodes)/hands, time.Since(start), m.HeapAlloc>>20, m.Sys>>20)
}
