package main

import (
	"math"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestPoolSamplesOpponentsIndependently(t *testing.T) {
	dummy := func(name string) *agent { return &agent{name: name} }
	p := &pool{
		current: dummy("current"),
		a2:      dummy("a2"),
		br:      []*agent{dummy("br0"), dummy("br1"), dummy("br2")},
		hof:     []*agent{dummy("hof0"), dummy("hof1")},
		bots:    []*agent{dummy("bot0"), dummy("bot1")},
	}
	rng := poker.RNG(12345)
	const tables = 100000
	for i := 0; i < tables; i++ {
		p.table(i%poker.Seats, rng)
	}
	near := func(name string, got, want float64) {
		t.Helper()
		if math.Abs(got-want)/want > 0.03 {
			t.Fatalf("%s = %.0f, want ~%.0f", name, got, want)
		}
	}
	near("br seats", float64(p.brDraws.Load()), 0.50*tables)
	near("br tables", float64(p.brTables.Load()), 0.4375*tables)
	near("br pairs", float64(p.brPairs.Load()), 0.0625*tables)
	near("hof seats", float64(p.hofDraws.Load()), 0.20*tables)
	near("bot seats", float64(p.botDraws.Load()), 0.10*tables)
	near("newest", float64(p.brNewest.Load()), 0.50*float64(p.brDraws.Load()))
	near("previous", float64(p.brPrevious.Load()), 0.30*float64(p.brDraws.Load()))
	near("older", float64(p.brOlder.Load()), 0.20*float64(p.brDraws.Load()))
}

func TestSampleBRNormalizesShortPool(t *testing.T) {
	dummy := func(name string) *agent { return &agent{name: name} }
	p := &pool{br: []*agent{dummy("br0"), dummy("br1")}}
	rng := poker.RNG(99)
	const draws = 100000
	var first int
	for i := 0; i < draws; i++ {
		if p.sampleBR(rng) == 0 {
			first++
		}
	}
	got := float64(first) / draws
	if math.Abs(got-0.625) > 0.01 {
		t.Fatalf("first BR share = %.4f, want 0.625", got)
	}
}
