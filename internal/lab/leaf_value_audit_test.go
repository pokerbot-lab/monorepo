package lab

import (
	"context"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

func TestMirrorOversamplingKeepsSeparateGeometryIndices(t *testing.T) {
	const roots, factor = 9, 8
	for _, split := range []int{valueShiftSplit, valueLearnedSplit} {
		if leafValueAttempts(split, roots, factor) != 2*roots {
			t.Fatal("oversampled opponents outside the mirror")
		}
	}
	for _, split := range []int{valueTrainSplit, valueCalSplit, valueMirrorSplit} {
		seen := map[[2]int]bool{}
		var hu, three, extra int
		for root := range leafValueAttempts(split, roots, factor) {
			seats, j, threeOnly := leafValueRoot(root, roots)
			key := [2]int{seats, j}
			if seen[key] {
				t.Fatalf("duplicate geometry seed for split %d: %v", split, key)
			}
			seen[key] = true
			if threeOnly {
				extra++
				if seats != 3 || j < roots {
					t.Fatalf("invalid extra root %v", key)
				}
			}
			if seats == 2 {
				hu++
			} else {
				three++
			}
		}
		if hu != roots || three != roots*factor || extra != roots*(factor-1) {
			t.Fatalf("unexpected attempts by geometry: %d %d %d", hu, three, extra)
		}
	}
}

func TestValueProfileMixtureIsSeededAndExcludesUnknownAgents(t *testing.T) {
	mark := func(slot int) cfr.Agent {
		return func(context.Context, poker.State, []byte) (p cfr.Distribution, err error) {
			p[slot] = 1
			return p, nil
		}
	}
	get := func(a cfr.Agent) int {
		p, _ := a(t.Context(), poker.State{}, nil)
		for i, v := range p {
			if v == 1 {
				return i
			}
		}
		t.Fatal("unexpected agent")
		return -1
	}
	main := mark(0)
	styles := []cfr.Agent{mark(1), mark(2), mark(3)}
	var counts [4]int
	for i := range 4096 {
		key := poker.Seed(1051, uint64(i))
		x, y := valueMixtureRoster(main, styles, key), valueMixtureRoster(main, styles, key)
		a, b := get(x[0]), get(x[1])
		if a != get(y[0]) || b != get(y[1]) || (a == 0) != (b == 0) || a >= len(counts) || b >= len(counts) {
			t.Fatalf("unstable or invalid mixture roster: %d %d", a, b)
		}
		counts[a]++
	}
	if counts[0] < 1850 || counts[0] > 2246 || counts[1] == 0 || counts[2] == 0 || counts[3] == 0 {
		t.Fatalf("wrong mixture support or density: %v", counts)
	}
	for i, want := range [3][2]int{{4, 4}, {4, 5}, {5, 5}} {
		for j := range 6 {
			pair := valueLearnedLineup(mark(4), mark(5), 3, 6*i+j)
			if got := [2]int{get(pair[0]), get(pair[1])}; got != want {
				t.Fatalf("lineup varied with seat within the block: %v vs %v", got, want)
			}
		}
	}
	for i, want := range []int{4, 5} {
		for j := range 6 {
			pair := valueLearnedLineup(mark(4), mark(5), 2, 6*i+j)
			if got := get(pair[0]); got != want || pair[1] != nil {
				t.Fatalf("HU opponent or seat varied within a stack/position block: got %d, want %d", got, want)
			}
		}
	}
}
