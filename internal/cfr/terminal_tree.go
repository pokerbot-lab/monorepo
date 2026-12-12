package cfr

import (
	"context"
	"math"

	"errors"
	"fmt"
	"math/bits"
	"pokerlab/internal/wta"

	"pokerlab/internal/poker"
)

const DefaultFullRegretMaxHands = 512
const DefaultFullRegretMaxActions = 2048

var ErrFullRegretDepth = errors.New("full tournament path exceeded the depth guard")

// wtaTable, when set, replaces the chip-EV terminal value with the change in
// tournament win probability. A linear table reproduces chip EV exactly.
var wtaTable *wta.Table

// SetWTA installs the win-probability table for terminal values.
func SetWTA(t *wta.Table) { wtaTable = t }

// wtaNet, when set, prices terminals with the exported residual network: the
// win probability is evaluated per runout board, so button, level and clock all
// count. It takes precedence over the table.
var wtaNet *wta.Net
var wtaTotal int

// SetWTANet installs the residual network and the chips in play.
func SetWTANet(n *wta.Net, total int) { wtaNet, wtaTotal = n, total }

// RiverValues resolves a river decision into exact action values expressed as
// stack share utility (0.5 means winning the whole pot). The caller injects it
// so this package does not depend on the river solver.
type RiverValues func(state poker.State, seat int) ([poker.ActionCount]float64, bool)

var riverValues RiverValues

// SetRiverValues installs the exact river evaluator.
func SetRiverValues(f RiverValues) { riverValues = f }

type FullRegretLimits struct {
	Hands, Actions int
}

func (l FullRegretLimits) Valid() bool {
	return l.Hands >= 1 && l.Hands <= 8192 && l.Actions >= 1 && l.Actions <= 32768
}

// AtomicBranches runs a fixed, action-ordered fork. The coordinator stages
// rows and emits them only if every child succeeds. It must not reveal
// partial output if any child exceeds the depth guard.
type AtomicBranches func(context.Context, int, Root, func(Example) error) error

// TerminalRegretRoot uses a path-keyed opponent draw, identical for serial
// and parallel schedules. The shuffled cards belong to State and are not
// affected by how opponent draws or workers are scheduled.
func TerminalRegretRoot(ctx context.Context, rules poker.Rules, seed uint64, seat, iteration int, table Table,
	limits FullRegretLimits, fork AtomicBranches, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	if !limits.Valid() || fork == nil || seat < 0 || seat >= poker.Seats {
		return RootEstimate{}, fmt.Errorf("invalid terminal-tree traversal")
	}
	s := poker.New(rules, seed)
	stats := FullRegretStats{DealtHands: uint64(s.Hand)}
	walk := terminalWalk{seat: seat, iteration: int32(iteration), table: table, limits: limits, fork: fork, c: c}
	v, err := walk.visit(ctx, s, 0, poker.Seed(seed, 956, uint64(seat)), true, &stats, func(e Example) error {
		c.Examples.Add(1)
		return emit(e)
	})
	if err != nil {
		return RootEstimate{}, err
	}
	return RootEstimate{Reached: true, Value: v, FullRegret: &stats}, nil
}

// HandChipRegretRoot preserves the tournament distribution of starting
// stacks. The tree ends at settlement, before the next blinds; end stack
// and net chip gain give identical regret within this tree.
func HandChipRegretRoot(ctx context.Context, rules poker.Rules, seed uint64, seat, iteration int, table Table,
	mode LateRegretMode, fork AtomicBranches, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	if fork == nil || seat < 0 || seat >= poker.Seats {
		return RootEstimate{}, fmt.Errorf("invalid hand Chip-EV traversal")
	}
	var s poker.State
	var target int
	var reached bool
	var err error
	if mode == OrdinaryRegret {
		target = wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(seat))))
		s, err = reachRegretHand(ctx, poker.New(rules, seed), seat, target, table,
			poker.RNG(poker.Seed(seed, 20, uint64(seat))), c, nil)
		reached = err == nil && regretHandReached(s, seat, target)
	} else {
		s, target, reached, err = LateRegretStart(ctx, rules, seed, seat, mode, c)
	}
	out := RootEstimate{TargetHand: target}
	if err != nil || !reached {
		return out, err
	}
	return walkSettledHand(ctx, s, seed, seat, iteration, table, target, rules.TotalChips(), fork, c, nil, 0, 0, emit)
}

// HandRegretRoot expands one preselected target hand and scores settled chip shares.
func HandRegretRoot(ctx context.Context, rules poker.Rules, seed uint64, seat, iteration, target int, table Table,
	fork AtomicBranches, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	return HandRegretRootObserved(ctx, rules, seed, seat, iteration, target, table, fork, c, nil, emit)
}

// The caller merges the root's counters only when it succeeds; no action
// counts from a depth-aborted root escape into the shard receipt.
func HandRegretRootObserved(ctx context.Context, rules poker.Rules, seed uint64, seat, iteration, target int, table Table,
	fork AtomicBranches, c *Counters, actions *TraversalActions, emit func(Example) error,
) (RootEstimate, error) {
	return HandRegretRootRollout(ctx, rules, seed, seat, iteration, target, table, fork, c, actions, 0, 0, emit)
}

// HandRegretRootRollout is HandRegretRootObserved with paired opponent
// samples and cheap all-in runout averaging. Rollout changes only the
// opponent/runout streams, leaving the target hand's cards and public prefix
// identical so repeated observations can be averaged by the caller.
func HandRegretRootRollout(ctx context.Context, rules poker.Rules, seed uint64, seat, iteration, target int, table Table,
	fork AtomicBranches, c *Counters, actions *TraversalActions, rollout, runouts int, emit func(Example) error,
) (RootEstimate, error) {
	return HandRegretRootFromRollout(ctx, rules, poker.New(rules, seed), seed, seat, iteration, target, table,
		fork, c, actions, rollout, runouts, emit)
}

// HandRegretRootFromRollout is the same traversal from an explicit starting
// state, used for inherited heads-up stacks without replaying a full 3-max
// prefix.
func HandRegretRootFromRollout(ctx context.Context, rules poker.Rules, start poker.State, seed uint64, seat, iteration, target int, table Table,
	fork AtomicBranches, c *Counters, actions *TraversalActions, rollout, runouts int, emit func(Example) error,
) (RootEstimate, error) {
	out := RootEstimate{TargetHand: target}
	if fork == nil || seat < 0 || seat >= poker.Seats || target < 1 {
		return out, fmt.Errorf("invalid scheduled hand traversal")
	}
	var observe func(ObservedAction)
	var tree *ActionHistogram
	if actions != nil {
		observe = func(a ObservedAction) {
			h := &actions.PrefixOpponents
			if a.Seat == seat {
				h = &actions.PrefixHero
			}
			h.Add(a.Players, a.Street, a.ToCall, a.Slot)
		}
		tree = &actions.TreeOpponents
	}
	s, err := reachRegretHandObserved(ctx, start, seat, target, table,
		poker.RNG(poker.Seed(seed, 20, uint64(seat))), c, nil, observe)
	if err != nil || !regretHandReached(s, seat, target) {
		return out, err
	}
	return walkSettledHand(ctx, s, seed, seat, iteration, table, target, liveTotal(s), fork, c, tree, rollout, runouts, emit)
}

// RegretHandStart plays the prefix to the requested target hand and returns
// that hand's first decision state.
func RegretHandStart(ctx context.Context, start poker.State, seed uint64, seat, target int, table Table, c *Counters) (poker.State, bool, error) {
	s, err := reachRegretHandObserved(ctx, start, seat, target, table,
		poker.RNG(poker.Seed(seed, 20, uint64(seat))), c, nil, nil)
	return s, regretHandReached(s, seat, target), err
}

// HandRegretRootAt walks the rest of a target hand from an explicit decision.
// Stack+Paid is still the hand-start stack, so the terminal chip delta is
// directly comparable to a traversal that began at the hand start.
func HandRegretRootAt(ctx context.Context, rules poker.Rules, start poker.State, seed uint64, seat, iteration, target int, table Table,
	fork AtomicBranches, c *Counters, actions *TraversalActions, rollout, runouts int, emit func(Example) error,
) (RootEstimate, error) {
	if fork == nil || seat < 0 || seat >= poker.Seats || target < 1 || start.Hand != target {
		return RootEstimate{}, fmt.Errorf("invalid mid-hand traversal")
	}
	var tree *ActionHistogram
	if actions != nil {
		tree = &actions.TreeOpponents
	}
	return walkSettledHand(ctx, start, seed, seat, iteration, table, target, rules.TotalChips(), fork, c, tree, rollout, runouts, emit)
}

func walkSettledHand(ctx context.Context, s poker.State, seed uint64, seat, iteration int, table Table, target, chips int,
	fork AtomicBranches, c *Counters, actions *ActionHistogram, rollout, runouts int, emit func(Example) error,
) (RootEstimate, error) {
	out := RootEstimate{TargetHand: target}
	stats := FullRegretStats{}
	startStack := s.Players[seat].Stack + s.Players[seat].Paid
	walk := terminalWalk{seat: seat, iteration: int32(iteration), table: table,
		limits: FullRegretLimits{Hands: target, Actions: DefaultFullRegretMaxActions}, fork: fork, c: c,
		chipDenominator: float64(chips), chipStart: startStack, actions: actions,
		rollout: rollout, runouts: runouts, river: riverValues, wtaStart: s}
	key := poker.Seed(seed, 957, uint64(seat))
	if rollout != 0 {
		key = poker.Seed(key, 1957, uint64(rollout))
	}
	v, err := walk.visit(ctx, s, 0, key, fork != nil, &stats, func(e Example) error {
		c.Examples.Add(1)
		return emit(e)
	})
	if err == nil {
		out.Reached, out.Value, out.SettledHands = true, v, stats.SettledHands
	}
	return out, err
}

type terminalWalk struct {
	seat            int
	iteration       int32
	table           Table
	limits          FullRegretLimits
	fork            AtomicBranches
	c               *Counters
	chipDenominator float64
	chipStart       int
	actions         *ActionHistogram
	rollout         int
	runouts         int
	river           RiverValues
	wtaStart        poker.State
}

func (w terminalWalk) visit(ctx context.Context, s poker.State, depth int, key uint64, allowFork bool,
	stats *FullRegretStats, emit func(Example) error,
) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if s.Terminal() || s.Players[w.seat].Finish != 0 {
		if w.chipDenominator > 0 {
			stats.SettledHands++
			return float64(s.Players[w.seat].Stack-w.chipStart) / w.chipDenominator, nil
		}
		if s.Winner() == w.seat {
			stats.WinLeaves++
			return 1, nil
		}
		stats.LossLeaves++
		return 0, nil
	}
	if s.Hand > w.limits.Hands || depth >= w.limits.Actions {
		return 0, ErrFullRegretDepth
	}
	w.c.Nodes.Add(1)
	grid, legal := s.Grid()
	p, err := w.table[s.Actor](ctx, s, nil)
	if err != nil {
		return 0, err
	}
	if s.Actor != w.seat {
		a := treeOpponentSlot(p, key)
		if a < 0 || legal&(1<<a) == 0 {
			return 0, fmt.Errorf("empty or invalid opponent policy")
		}
		if w.actions != nil {
			w.actions.Add(s.Active(), s.Street, s.ToCall(), a)
		}
		return w.child(ctx, s, grid[a], depth, poker.Seed(key, 1, uint64(a)), a, allowFork, stats, emit)
	}
	// A solved river replaces the whole remaining subtree: the solver already
	// prices every action, so recursing would only add sampling noise and cost.
	if w.river != nil && s.Street == 3 && w.chipDenominator > 0 {
		if vals, ok := w.river(s, w.seat); ok {
			var q Distribution
			base := 0.5 - float64(w.chipStart)/w.chipDenominator
			for a := 0; a < poker.ActionCount; a++ {
				if legal&(1<<a) != 0 {
					q[a] = vals[a] + base
				}
			}
			return w.record(s, legal, p, q, stats, emit)
		}
	}
	if allowFork && bits.OnesCount8(legal) > 1 {
		return w.split(ctx, s, depth, key, grid, legal, p, stats, emit)
	}
	var q Distribution
	for a := range q {
		if legal&(1<<a) != 0 {
			v, err := w.child(ctx, s, grid[a], depth, key, a, allowFork, stats, emit)
			if err != nil {
				return 0, err
			}
			q[a] = v
		}
	}
	return w.record(s, legal, p, q, stats, emit)
}

func treeOpponentSlot(p Distribution, key uint64) int {
	u := float64(poker.Seed(key, 0)>>11) * (1.0 / (1 << 53))
	return p.sampleUnit(u)
}

// Keep closures and escaped branch arrays off the ordinary recursive path.
func (w terminalWalk) split(ctx context.Context, s poker.State, depth int, key uint64,
	grid [poker.ActionCount]poker.Action, legal uint8, p Distribution, stats *FullRegretStats, emit func(Example) error,
) (float64, error) {
	var q Distribution
	var actions [poker.ActionCount]int
	var used int
	for a := range q {
		if legal&(1<<a) != 0 {
			actions[used] = a
			used++
		}
	}
	var childStats [poker.ActionCount]FullRegretStats
	var childActions *[poker.ActionCount]ActionHistogram
	if w.actions != nil {
		childActions = new([poker.ActionCount]ActionHistogram)
	}
	err := w.fork(ctx, used, func(ctx context.Context, i int, emit func(Example) error) error {
		a := actions[i]
		child := w
		if childActions != nil {
			child.actions = &childActions[i]
		}
		v, err := child.child(ctx, s, grid[a], depth, key, a, false, &childStats[i], emit)
		q[a] = v
		return err
	}, emit)
	if err != nil {
		return 0, err
	}
	for i, st := range childStats[:used] {
		stats.Merge(st)
		if childActions != nil {
			w.actions.Merge(&childActions[i])
		}
	}
	return w.record(s, legal, p, q, stats, emit)
}

func (w terminalWalk) record(s poker.State, legal uint8, p, q Distribution,
	stats *FullRegretStats, emit func(Example) error,
) (float64, error) {
	mean, target := Regrets(q, p, legal)
	ob, err := Observation(s)
	if err != nil {
		return 0, err
	}
	stats.ExamplesByHand[RegretHandBand(s.Hand)]++
	stats.MaxLabelHand = max(stats.MaxLabelHand, uint64(s.Hand))
	return mean, emit(Example{Observation: ob, Target: target[:], Iteration: w.iteration})
}

// settledValue maps a finished hand to the learning target: chip EV, or the
// change in win probability when a WTA model is installed.
// liveTotal is the chips in play at this state, which differs between the 300
// and 500 chip pools.
func liveTotal(s poker.State) int {
	total := 0
	for i := range s.Players {
		total += s.Players[i].Stack + s.Players[i].Paid
	}
	return total
}

func (w terminalWalk) settledValue(final float64) float64 {
	if wtaNet != nil {
		return w.wtaDelta([][poker.Seats]int{{w.chipStart, 0, 0}}, final)
	}
	if wtaTable != nil {
		return wtaTable.Delta(w.chipStart, int(math.Round(final)))
	}
	return (final - float64(w.chipStart)) / w.chipDenominator
}

// wtaDelta averages the network over the runout stacks and subtracts the win
// probability of the hand start.
func (w terminalWalk) wtaDelta(stacks [][poker.Seats]int, final float64) float64 {
	total := int(w.chipDenominator)
	before := wtaNet.WinState(w.wtaStart, w.seat, total)
	if len(stacks) == 0 {
		return wtaNet.Win([3]int{w.chipStart, 0, 0}, w.wtaStart.Button, w.wtaStart.Level, w.wtaStart.Clock, w.seat, total) - before
	}
	var sum float64
	for _, row := range stacks {
		var v [3]int
		for i := range v {
			v[i] = row[i]
		}
		sum += wtaNet.Win(v, w.wtaStart.Button, w.wtaStart.Level, w.wtaStart.Clock, w.seat, total)
	}
	return sum/float64(len(stacks)) - before
}

func (w terminalWalk) child(ctx context.Context, s poker.State, move poker.Action, depth int, key uint64, a int,
	allowFork bool, stats *FullRegretStats, emit func(Example) error,
) (float64, error) {
	var n poker.State
	var err error
	if w.chipDenominator > 0 && wtaNet != nil {
		n, stacks, settled, err := s.NextInHandRunoutStacks(move, w.runouts, poker.Seed(key, 991, uint64(w.rollout)))
		if err == nil && settled {
			stats.SettledHands++
			return w.wtaDelta(stacks, 0), nil
		}
		_ = n
	}
	if w.chipDenominator > 0 {
		var avg float64
		var settled bool
		if s.Street == 2 {
			var boards int
			n, avg, settled, boards, err = s.NextInHandExactTurn(move, w.seat)
			if err == nil && settled && boards > 0 {
				stats.SettledHands++
				return w.settledValue(avg), nil
			}
		}
		if err == nil {
			n, avg, settled, err = s.NextInHandRunouts(move, w.seat, w.runouts, poker.Seed(key, 991, uint64(w.rollout)))
			if err == nil && settled {
				stats.SettledHands++
				return w.settledValue(avg), nil
			}
		}
	} else {
		n, err = s.Next(move)
	}
	if err != nil {
		return 0, err
	}
	stats.DealtHands += uint64(n.Hand - s.Hand)
	// Common random numbers: sibling hero actions keep the same key so shared
	// sampling noise cancels in the advantage differences.
	return w.visit(ctx, n, depth+1, key, allowFork, stats, emit)
}
