package river

import (
	"context"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

// evalMinProbability drops negligible blueprint actions before the continuation
// walk, then renormalises. The reference V10 uses 1e-4.
const evalMinProbability = 1e-4

// evaluator walks the public river tree once under the current policies. Unlike
// the CFR solver it never improves a strategy: it answers "what is this action
// worth if both players keep playing as they do", which is the Q that an
// R-NaD target needs. CFR instead returns a local equilibrium, a different
// quantity that biases the target away from exploitability.
type evaluator struct {
	hands    []hand
	seats    [2]int
	hero     int
	agent    cfr.Agent
	maxDepth int
	maxNodes int
	nodes    int
	view     poker.RiverPublic
	root     [poker.ActionCount][]float64
}

// Evaluate returns the on-policy root action values of the acting hand in
// centered stack-share units.
func (r *Resolver) Evaluate(ctx context.Context, state poker.State, blueprint cfr.Agent) ([poker.ActionCount]float64, bool, error) {
	var out [poker.ActionCount]float64
	hands, heroIndex, reach, _, ok, err := r.riverRoot(ctx, state, blueprint)
	if err != nil || !ok {
		return out, false, err
	}
	view, err := state.RiverPublic()
	if err != nil {
		return out, false, nil
	}
	e := evaluator{
		hands: hands, seats: [2]int{state.Actor, state.LiveSeatAfter(state.Actor)},
		hero: heroIndex, agent: blueprint, maxDepth: r.cfg.evalDepth(),
		maxNodes: r.cfg.MaxNodes, view: view,
	}
	_, err = e.visit(ctx, state, 0, reach, true)
	if err != nil {
		return out, false, err
	}
	for a := 0; a < poker.ActionCount; a++ {
		if e.root[a] == nil {
			continue
		}
		out[a] = e.root[a][heroIndex]
	}
	return out, true, nil
}

func (c Config) evalDepth() int {
	if c.EvalDepth <= 0 {
		return 6
	}
	return c.EvalDepth
}

func (e *evaluator) visit(ctx context.Context, s poker.State, depth int, reach [2][]float64, root bool) ([2][]float64, error) {
	n := len(e.hands)
	e.nodes++
	if s.Terminal() || depth >= e.maxDepth || e.nodes > e.maxNodes {
		// Budget tail: no further raises, only check/call to showdown.
		for !s.Terminal() {
			grid, _ := s.Grid()
			next, err := s.NextPublic(grid[1])
			if err != nil {
				return [2][]float64{}, err
			}
			s = next
		}
		pay := e.view.Payoffs(s)
		out := [2][]float64{make([]float64, n), make([]float64, n)}
		terminalValues(e.hands, reach[1], out[0], pay[0])
		terminalValues(e.hands, reach[0], out[1], pay[1])
		return out, nil
	}
	p := 0
	if s.Actor == e.seats[1] {
		p = 1
	}
	grid, mask := s.Grid()
	sigma, err := e.strategy(ctx, s, p)
	if err != nil {
		return [2][]float64{}, err
	}
	out := [2][]float64{make([]float64, n), make([]float64, n)}
	for slot := 0; slot < poker.ActionCount; slot++ {
		if mask&(1<<slot) == 0 {
			continue
		}
		if !root && !e.anyAction(sigma, slot) {
			continue
		}
		next, err := s.NextPublic(grid[slot])
		if err != nil {
			return [2][]float64{}, err
		}
		childReach := [2][]float64{reach[0], reach[1]}
		nextReach := make([]float64, n)
		for i := range nextReach {
			nextReach[i] = reach[p][i] * sigma[i][slot]
		}
		childReach[p] = nextReach
		child, err := e.visit(ctx, next, depth+1, childReach, false)
		if err != nil {
			return [2][]float64{}, err
		}
		for i := 0; i < n; i++ {
			out[p][i] += sigma[i][slot] * child[p][i]
			out[1-p][i] += child[1-p][i]
		}
		if root {
			if e.root[slot] == nil {
				e.root[slot] = make([]float64, n)
			}
			copy(e.root[slot], child[p])
		}
	}
	return out, nil
}

// strategy queries the blueprint at one decision node. Only the opponent needs
// all 32 hands: the root Q belongs to the hero, and the hero's own reach never
// enters its own counterfactual value, so a hero node needs just the acting
// hand. Calls are sequential on purpose; 512 collection workers already keep
// the broker batch full, and one goroutine per node per root made the process
// allocate its way to several GB.
func (e *evaluator) strategy(ctx context.Context, s poker.State, player int) ([][poker.ActionCount]float64, error) {
	n := len(e.hands)
	sigma := make([][poker.ActionCount]float64, n)
	_, mask := s.Grid()
	first, last := 0, n
	if player == 0 {
		first, last = e.hero, e.hero+1
	}
	for i := first; i < last; i++ {
		p, err := e.agent(ctx, s.WithHole(e.hands[i].cards), nil)
		if err != nil {
			return nil, err
		}
		var total float64
		for slot := 0; slot < poker.ActionCount; slot++ {
			if mask&(1<<slot) == 0 {
				continue
			}
			prob := p[slot]
			if prob < evalMinProbability {
				prob = 0
			}
			sigma[i][slot] = prob
			total += prob
		}
		if total <= 0 {
			var k float64
			for slot := 0; slot < poker.ActionCount; slot++ {
				if mask&(1<<slot) != 0 {
					k++
				}
			}
			for slot := 0; slot < poker.ActionCount; slot++ {
				if mask&(1<<slot) != 0 {
					sigma[i][slot] = 1 / k
				}
			}
			continue
		}
		for slot := 0; slot < poker.ActionCount; slot++ {
			sigma[i][slot] /= total
		}
	}
	return sigma, nil
}

func (e *evaluator) anyAction(sigma [][poker.ActionCount]float64, slot int) bool {
	for i := range sigma {
		if sigma[i][slot] > 0 {
			return true
		}
	}
	return false
}
