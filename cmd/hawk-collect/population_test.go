package main

import (
	"context"
	"math"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestMain5Population(t *testing.T) {
	for _, retain := range []bool{true, false} {
		names, cuts, n := (decisionCollector{generation: 4, retainBR2: retain}).populationProfile()
		mass := map[string]int{}
		start := 0
		for i, end := range append(cuts, n) {
			mass[names[i]] = end - start
			start = end
		}
		if len(mass) != len(names) || mass["Main4"] != 75 || mass["self"] != 75 || mass["Main3"] != 5 ||
			(retain && (mass["BR2"] != 90 || mass["BR5"] != 0 || mass["BR1"] != 6)) ||
			(!retain && (mass["BR5"] != 90 || mass["BR2"] != 5)) {
			t.Fatal(mass)
		}
	}
}

func TestMain4Population(t *testing.T) {
	for _, retain := range []bool{true, false} {
		names, cuts, n := (decisionCollector{generation: 3, retainBR2: retain}).populationProfile()
		mass := map[string]int{}
		start := 0
		for i, end := range append(cuts, n) {
			mass[names[i]] = end - start
			start = end
		}
		latest, archives := "BR3", 6
		if retain {
			latest, archives = "BR2", 5
		}
		if len(mass) != len(names) || len(names) != len(cuts)+1 || mass["self"] != n/4 ||
			mass["Main3"] != n/4 || mass[latest] != 3*n/10 || (retain && mass["BR3"] != 0) ||
			mass["Main2"] != n/50 || mass["BR0"]*archives != n/10 {
			t.Fatal(mass)
		}
	}
}

func TestMain3Population(t *testing.T) {
	for _, retain := range []bool{false, true} {
		d := decisionCollector{generation: 2, retainBR1: retain}
		names, cuts, total := d.populationProfile()
		weights := map[string]int{}
		start := 0
		for i, end := range append(cuts, total) {
			weights[names[i]] = end - start
			start = end
		}
		want := map[string]int{"self": 50, "Main2": 50, "Main1": 5, "Main0": 5, "full97": 5, "train40": 5}
		if retain {
			want["BR1"] = 60
			for _, n := range []string{"BR0", "BR87", "R1", "R2"} {
				want[n] = 5
			}
		} else {
			want["BR2"] = 60
			for _, n := range []string{"BR1", "BR0", "BR87", "R1", "R2"} {
				want[n] = 4
			}
		}
		if !reflect.DeepEqual(weights, want) {
			t.Fatal(weights)
		}
	}
}

func TestGenerationOnePopulation(t *testing.T) {
	d := decisionCollector{generation: 1, population: map[string]*agent{}}
	want := map[string]float64{"self": .25, "Main1": .25, "BR1": .30, "BR0": .025, "R1": .025, "R2": .025, "BR87": .025, "Main0": 1. / 30, "full97": 1. / 30, "train40": 1. / 30}
	for name := range want {
		d.population[name] = &agent{bot: 2}
	}
	rng := poker.RNG(270001)
	count := map[string]int{}
	for i := range 60000 {
		_, names := d.lineup(i%3, rng)
		if names[i%3] != "self" {
			t.Fatal(names)
		}
		count[names[(i+1)%3]]++
		count[names[(i+2)%3]]++
	}
	for name, p := range want {
		if math.Abs(float64(count[name])/120000-p) > .005 {
			t.Fatal(count)
		}
	}
}

func TestPopulationGames(t *testing.T) {
	r, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	d := decisionCollector{rules: r, seed: 26000, population: map[string]*agent{}}
	for _, name := range populationNames {
		d.population[name] = &agent{bot: 2}
	}
	rng := poker.RNG(85)
	count := map[string]int{}
	pairs := 0
	for range 30000 {
		_, n := d.lineup(1, rng)
		if n[1] != "self" {
			t.Fatal(n)
		}
		count[n[0]]++
		count[n[2]]++
		if n[0] == "BR0" && n[2] == "BR0" {
			pairs++
		}
	}
	for i, w := range []float64{.25, .25, .30, 1. / 30, 1. / 30, 1. / 30, .05, .05} {
		if math.Abs(float64(count[populationNames[i]])/60000-w) > .008 {
			t.Fatal(count)
		}
	}
	if math.Abs(float64(pairs)/30000-.09) > .01 {
		t.Fatal(pairs)
	}
	for i := range 10 {
		a, e := d.teacherGame(context.Background(), i)
		b, err := d.teacherGame(context.Background(), i)
		if err != nil || e != nil || !reflect.DeepEqual(a, b) || len(a.P) == 0 || len(a.P) != len(a.Obs) || a.Winner < 0 {
			t.Fatal(e, err, i)
		}
		for _, s := range a.Boundaries {
			if s[0]+s[1]+s[2] != 1500 {
				t.Fatal(s)
			}
		}
	}
}
