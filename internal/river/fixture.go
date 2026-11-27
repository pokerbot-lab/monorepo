package river

import (
	"fmt"

	"pokerlab/internal/poker"
)

// Fixture generates an independent held-out river start. Starting at a
// selected river, rather than collecting only the rivals' showdowns,
// guarantees coverage even for a tiny smoke test.
func Fixture(r poker.Rules, seed uint64, block int) (poker.State, error) {
	total := poker.Seats * r.StartingStack
	stack := total * [3]int{5, 4, 6}[block%3] / 10
	var level int
	for i, b := range r.Levels {
		if b[1]*5 > min(stack, total-stack) || b[1]*15 > total {
			break
		}
		level = i
	}
	s := poker.NewHeadsUp(r, seed, stack, level)
	acted := [3]bool{}
	for !s.Terminal() && s.Hand == 1 && !s.IsHeadsUpRiver() {
		grid, mask := s.Grid()
		a := grid[1]
		if !acted[s.Street] {
			if block%3 == 1 && s.Street == 0 && mask&(1<<2) != 0 {
				a = grid[2]
			}
			if block%3 == 2 && s.Street == 1 && mask&(1<<3) != 0 {
				a = grid[3]
			}
			acted[s.Street] = true
		}
		var err error
		s, err = s.Next(a)
		if err != nil {
			return poker.State{}, err
		}
	}
	if !s.IsHeadsUpRiver() || s.Hand != 1 {
		return poker.State{}, fmt.Errorf("blind profile cannot produce HU river fixture")
	}
	return s, nil
}
