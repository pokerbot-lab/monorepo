package main

import (
	"math/rand/v2"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

func TestTargetHandIncludesSparseOpeningSlice(t *testing.T) {
	rng := poker.RNG(7)
	seen := map[int]int{}
	for i := 0; i < 100_000; i++ {
		h := targetHand(rng)
		if h < 1 || h > 24 {
			t.Fatalf("target hand %d outside [1,24]", h)
		}
		seen[h]++
	}
	if seen[1] < 2000 || seen[1] > 4000 {
		t.Fatalf("hand 1 = %d, want ~3000", seen[1])
	}
	for _, h := range []int{2, 5, 10, 24} {
		if seen[h] == 0 {
			t.Fatalf("target hand %d was never sampled", h)
		}
	}
}

func TestPoolDrawsSixtyTwentyFiveTenFive(t *testing.T) {
	current := &agent{name: "current"}
	a2 := &agent{name: "a2"}
	br := &agent{name: "br"}
	hof := []*agent{{name: "hof"}}
	bots := []*agent{{name: "nit-strict", bot: 1}, {name: "station-anypair", bot: 2}, {name: "maniac-push", bot: 3}, {name: "tag-20", bot: 6}}
	p := &pool{current: current, a2: a2, br: []*agent{br}, hof: hof, bots: bots}
	rng := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 100_000; i++ {
		p.table(rng.IntN(poker.Seats), rng)
	}
	brDraws, brTables, brPairs := p.brDraws.Load(), p.brTables.Load(), p.brPairs.Load()
	hofDraws, botDraws := p.hofDraws.Load(), p.botDraws.Load()
	if brDraws < 48_000 || brDraws > 52_000 {
		t.Fatalf("BR seat draws = %d, want ~50000", brDraws)
	}
	if brTables < 42_000 || brTables > 46_000 {
		t.Fatalf("BR tables = %d, want ~43750", brTables)
	}
	if brPairs < 5_500 || brPairs > 7_000 {
		t.Fatalf("BR pairs = %d, want ~6250", brPairs)
	}
	if hofDraws < 18_000 || hofDraws > 22_000 {
		t.Fatalf("HoF seat draws = %d, want ~20000", hofDraws)
	}
	if botDraws < 8_000 || botDraws > 12_000 {
		t.Fatalf("bot seat draws = %d, want ~10000", botDraws)
	}
}

func TestCollectorCapsIdenticalInfoStates(t *testing.T) {
	st := &stats{}
	c := newCollector(2, st)
	e := cfr.Example{Observation: []byte("same-info-state"), Target: []float32{1, 0, 0, 0, 0, 0}}
	if !c.allow(e) || !c.allow(e) {
		t.Fatal("first two rows must be accepted")
	}
	if c.allow(e) {
		t.Fatal("third row must be capped")
	}
	if st.capped.Load() != 1 {
		t.Fatalf("capped = %d, want 1", st.capped.Load())
	}
}

func TestPoolFixedV2HasNoSelfPlayDraws(t *testing.T) {
	p := &pool{current: &agent{name: "br"}, a2: &agent{name: "v2"}, fixedV2: true}
	rng := rand.New(rand.NewPCG(5, 6))
	for i := 0; i < 100; i++ {
		table := p.table(rng.IntN(poker.Seats), rng)
		for seat, a := range table {
			if a == nil {
				t.Fatalf("seat %d has no policy", seat)
			}
		}
	}
	if p.fixedDraws.Load() != 100 || p.brDraws.Load() != 0 || p.hofDraws.Load() != 0 {
		t.Fatalf("fixed=%d br=%d hof=%d", p.fixedDraws.Load(), p.brDraws.Load(), p.hofDraws.Load())
	}
}

func TestPoolFallsBackWhenOptionalModelsAreAbsent(t *testing.T) {
	p := &pool{current: &agent{name: "current"}, a2: &agent{name: "a2"}}
	rng := rand.New(rand.NewPCG(3, 4))
	for i := 0; i < 1000; i++ {
		table := p.table(rng.IntN(poker.Seats), rng)
		for seat, a := range table {
			if a == nil {
				t.Fatalf("seat %d has no policy", seat)
			}
		}
	}
	if p.brDraws.Load() != 0 || p.hofDraws.Load() != 0 || p.botDraws.Load() != 0 {
		t.Fatal("missing optional models must fall back without counting source draws")
	}
}
