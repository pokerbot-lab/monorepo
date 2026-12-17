package cfr

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sync/atomic"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type Example struct {
	Observation []byte    `parquet:"observation"`
	Target      []float32 `parquet:"target,list"`
	Iteration   int32     `parquet:"iteration"`
}

type Counters struct {
	Nodes    atomic.Uint64
	Examples atomic.Uint64
	Roots    atomic.Uint64
	Shards   atomic.Uint64
	Games    atomic.Uint64
	Cuts     atomic.Uint64
}

func act(ctx context.Context, s poker.State, table Table, r *rand.Rand, c *Counters) (poker.State, error) {
	return actObserved(ctx, s, table, r, c, nil)
}

// ObservedAction contains only information available before/at a public
// action. In particular, no private cards or opponent policy are exposed.
type ObservedAction struct {
	Seat, Street, Players int
	Legal                 uint16
	Slot                  int
	ToCall                int
	Probabilities         Distribution
}

func actObserved(ctx context.Context, s poker.State, table Table, r *rand.Rand, c *Counters,
	observe func(ObservedAction),
) (poker.State, error) {
	if err := ctx.Err(); err != nil {
		return s, err
	}
	c.Nodes.Add(1)
	grid, mask := s.Grid()
	p, err := table[s.Actor](ctx, s, nil)
	if err != nil {
		return s, err
	}
	i := p.Sample(r)
	if i < 0 || mask&(1<<i) == 0 {
		return s, fmt.Errorf("agent sampled an invalid action")
	}
	if observe != nil {
		observe(ObservedAction{Seat: s.Actor, Street: s.Street, Players: s.Active(), Legal: mask, Slot: i,
			ToCall: s.ToCall(), Probabilities: p})
	}
	return s.Next(grid[i])
}

func Play(ctx context.Context, s poker.State, table Table, seed uint64, c *Counters) (poker.State, error) {
	return PlayUntil(ctx, s, table, seed, c, nil)
}

// PlayUntil returns the first state accepted by stop or a terminal state.
// This supports diagnostics without conditioning on any future outcome.
func PlayUntil(ctx context.Context, s poker.State, table Table, seed uint64, c *Counters,
	stop func(poker.State) bool,
) (poker.State, error) {
	return playObserved(ctx, s, table, seed, c, stop, nil)
}

// PlayObserved records each sampled action and its underlying distribution.
func PlayObserved(ctx context.Context, s poker.State, table Table, seed uint64, c *Counters, observe func(ObservedAction)) (poker.State, error) {
	return playObserved(ctx, s, table, seed, c, nil, observe)
}

func playObserved(ctx context.Context, s poker.State, table Table, seed uint64, c *Counters,
	stop func(poker.State) bool, observe func(ObservedAction),
) (poker.State, error) {
	r := poker.RNG(seed)
	var err error
	for !s.Terminal() {
		if stop != nil && stop(s) {
			return s, nil
		}
		s, err = actObserved(ctx, s, table, r, c, observe)
		if err != nil {
			return s, err
		}
	}
	c.Games.Add(1)
	return s, nil
}

// Continuation estimates the traverser's win probability at a new hand.
// Terminals and already-eliminated traversers never reach this callback.
type Continuation func(context.Context, poker.State, int, uint64, *Counters) (float64, error)

type RootEstimate struct {
	Reached      bool
	Value        float64
	TargetHand   int // Nonzero for the wide pre-sampled schedule.
	FullRegret   *FullRegretStats
	SettledHands uint64 // Only for a completed hand Chip-EV tree.
}

// FullRegretStats counts tree events, not independent games. A deal in two
// branches is a separate hand visit even if both use the same shuffled deck.
type FullRegretStats struct {
	ExamplesByHand [3]uint64 `json:"examples_by_hand_band"`
	MaxLabelHand   uint64    `json:"max_label_hand"`
	DealtHands     uint64    `json:"dealt_hand_visits"`
	WinLeaves      uint64    `json:"win_leaves"`
	LossLeaves     uint64    `json:"loss_leaves"`
	AbortedRoots   uint64    `json:"aborted_roots,omitempty"`
	SettledHands   uint64    `json:"-"`
}

func (s *FullRegretStats) Merge(other FullRegretStats) {
	for i, n := range other.ExamplesByHand {
		s.ExamplesByHand[i] += n
	}
	s.MaxLabelHand = max(s.MaxLabelHand, other.MaxLabelHand)
	s.DealtHands += other.DealtHands
	s.WinLeaves += other.WinLeaves
	s.LossLeaves += other.LossLeaves
	s.AbortedRoots += other.AbortedRoots
	s.SettledHands += other.SettledHands
}

func (s *FullRegretStats) Valid(roots, examples, nodes uint64) bool {
	if s == nil || roots == 0 || s.AbortedRoots > roots || nodes < examples {
		return false
	}
	completed := roots - s.AbortedRoots
	if completed == 0 {
		return examples == 0 && *s == (FullRegretStats{AbortedRoots: roots})
	}
	if s.DealtHands < completed || s.WinLeaves+s.LossLeaves < completed {
		return false
	}
	var rows uint64
	lastBand := -1
	for i, n := range s.ExamplesByHand {
		if n > examples-rows {
			return false
		}
		rows += n
		if n > 0 {
			lastBand = i
		}
	}
	if rows != examples || s.MaxLabelHand > s.DealtHands {
		return false
	}
	if examples == 0 {
		return s.MaxLabelHand == 0
	}
	return s.MaxLabelHand > 0 && lastBand == RegretHandBand(int(s.MaxLabelHand))
}

// RegretRoot chooses a hand index before observing the trajectory. Empty
// samples are allowed when the tournament/player does not reach it. From
// there it expands the traverser's actions within that hand. A nil
// continuation rolls forward under the same profile.
func RegretRoot(ctx context.Context, rules poker.Rules, seed uint64, traverser int, iteration int,
	profile Table, continuation Continuation, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	return RegretRootWithRollouts(ctx, rules, seed, traverser, iteration, profile, continuation, nil, c, emit)
}

func RegretRootWithRollouts(ctx context.Context, rules poker.Rules, seed uint64, traverser int, iteration int,
	profile Table, continuation Continuation, pool *RolloutPool, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	return RegretRootWithHandSchedule(ctx, rules, seed, traverser, iteration, profile, continuation, pool, false, c, emit)
}

// RegretRootWithHandSchedule optionally extends the support to later hands.
// Draw the target before observing any outcome; an unreachable root stays
// empty. Inside the chosen hand the same all-legal traversal is used.
func RegretRootWithHandSchedule(ctx context.Context, rules poker.Rules, seed uint64, traverser int, iteration int,
	profile Table, continuation Continuation, pool *RolloutPool, wide bool, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	return RegretRootScheduled(ctx, rules, seed, traverser, iteration, profile, continuation, pool,
		RegretSchedule{Wide: wide}, c, emit)
}

// RegretRootInLateStratum changes only the starting state distribution.
// From the target hand on it uses the normal profile and tournament payoff.
func RegretRootInLateStratum(ctx context.Context, rules poker.Rules, seed uint64, traverser, iteration int,
	profile Table, pool *RolloutPool, mode LateRegretMode, c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	if mode.Band() < 0 {
		return RootEstimate{}, fmt.Errorf("unknown late regret mode %d", mode)
	}
	return RegretRootScheduled(ctx, rules, seed, traverser, iteration, profile, nil, pool,
		RegretSchedule{Wide: true, LateMode: mode}, c, emit)
}

type RegretSchedule struct {
	Wide             bool
	LateMode         LateRegretMode
	CommonRolloutRNG bool
	FullTournament   bool
}

func RegretRootScheduled(ctx context.Context, rules poker.Rules, seed uint64, traverser, iteration int,
	profile Table, continuation Continuation, pool *RolloutPool, schedule RegretSchedule,
	c *Counters, emit func(Example) error,
) (RootEstimate, error) {
	mode := schedule.LateMode
	full := schedule.FullTournament
	if full && (schedule.Wide || mode != OrdinaryRegret || schedule.CommonRolloutRNG || continuation != nil) {
		return RootEstimate{}, fmt.Errorf("full tournament regret cannot use a hand schedule or a cutoff continuation")
	}
	if mode != OrdinaryRegret && (mode.Band() < 0 || !schedule.Wide || continuation != nil) {
		return RootEstimate{}, fmt.Errorf("invalid late regret schedule")
	}
	if schedule.CommonRolloutRNG && continuation != nil {
		return RootEstimate{}, fmt.Errorf("common action RNG requires tournament rollouts")
	}
	if continuation != nil {
		pool = nil // Value already uses one request per boundary instead of a rollout.
	}
	var start poker.State
	r := poker.RNG(poker.Seed(seed, 20, uint64(traverser)))
	target, chosen := 1, 0
	var reached bool
	var err error
	var fullStats *FullRegretStats
	if full {
		start = poker.New(rules, seed)
		reached = true
		fullStats = &FullRegretStats{DealtHands: uint64(start.Hand)}
		pool = nil // No cutoff rollouts to schedule.
	} else if mode != OrdinaryRegret {
		start, target, reached, err = LateRegretStart(ctx, rules, seed, traverser, mode, c)
		chosen = target
	} else {
		if schedule.Wide {
			target = wideRegretTarget(poker.RNG(poker.Seed(seed, 22, uint64(traverser))))
			chosen = target
		} else if r.IntN(2) == 0 {
			target += 1 + r.IntN(8)
		}
		start, err = reachRegretHand(ctx, poker.New(rules, seed), traverser, target, profile, r, c, nil)
		reached = err == nil && regretHandReached(start, traverser, target)
	}
	if err != nil {
		return RootEstimate{}, err
	}
	if !reached {
		return RootEstimate{TargetHand: chosen}, nil
	}

	// Each boundary creates its own RNG, never a concurrently shared object.
	// In the coupled arm all continuations under this root restart the same
	// stream. This keeps each rollout's marginal action sampling unchanged
	// without changing deals, the prefix or sampling inside the target hand.
	type path struct {
		state poker.State
		seed  uint64
	}
	win := func(s poker.State) float64 {
		if s.Winner() == traverser {
			return 1
		}
		return 0
	}
	describe := func(ctx context.Context, n path) (Node[path], error) {
		s := n.state
		if s.Terminal() || s.Players[traverser].Finish != 0 {
			v := win(s)
			if full {
				if v == 1 {
					fullStats.WinLeaves++
				} else {
					fullStats.LossLeaves++
				}
			}
			return Node[path]{Leaf: true, Value: v}, nil
		}
		if !full && s.Hand != target {
			c.Cuts.Add(1)
			if continuation != nil {
				v, err := continuation(ctx, s, traverser, n.seed, c)
				return Node[path]{Leaf: true, Value: v}, err
			}
			eval := func(ctx context.Context) (float64, error) {
				end, err := rolloutFor(ctx, s, profile, n.seed, traverser, c)
				return win(end), err
			}
			if pool != nil {
				return Node[path]{Leaf: true, resolve: eval}, nil
			}
			v, err := eval(ctx)
			return Node[path]{Leaf: true, Value: v}, err
		}
		c.Nodes.Add(1)
		grid, mask := s.Grid()
		p, err := profile[s.Actor](ctx, s, nil)
		return Node[path]{Actor: s.Actor, Legal: mask, Probability: p, Child: func(i int) (path, error) {
			next, err := s.Next(grid[i])
			if err != nil {
				return path{}, err
			}
			nextSeed := n.seed
			if full {
				fullStats.DealtHands += uint64(next.Hand - s.Hand)
			} else if !schedule.CommonRolloutRNG {
				nextSeed = poker.Seed(n.seed, uint64(i))
			}
			return path{next, nextSeed}, nil
		}}, err
	}
	prepare := func(n path) (func(Targets) error, error) {
		obs, err := Observation(n.state)
		if err != nil {
			return nil, err
		}
		return func(target Targets) error {
			c.Examples.Add(1)
			if full {
				fullStats.ExamplesByHand[RegretHandBand(n.state.Hand)]++
				fullStats.MaxLabelHand = max(fullStats.MaxLabelHand, uint64(n.state.Hand))
			}
			return emit(Example{Observation: obs, Target: target[:], Iteration: int32(iteration)})
		}, nil
	}
	root := path{start, poker.Seed(seed, 21)}
	if pool != nil {
		v, err := externalRollouts(ctx, root, traverser, r, pool, describe, prepare)
		return RootEstimate{Reached: true, Value: v, TargetHand: chosen}, err
	}
	v, err := External(ctx, root, traverser, r, describe, func(n path, target Targets) error {
		record, err := prepare(n)
		if err != nil {
			return err
		}
		return record(target)
	})
	if err != nil && full {
		// An interrupted full tree has no completion receipt.
		return RootEstimate{}, err
	}
	return RootEstimate{Reached: true, Value: v, TargetHand: chosen, FullRegret: fullStats}, err
}

func wideRegretTarget(r *rand.Rand) int {
	switch r.IntN(4) {
	case 0, 1:
		return 1
	case 2:
		return 2 + r.IntN(8)
	default:
		h := 10
		for r.IntN(10) != 0 {
			h++
		}
		return h
	}
}

func RegretHandBand(hand int) int {
	if hand == 1 {
		return 0
	}
	if hand < 10 {
		return 1
	}
	return 2
}

func rolloutFor(ctx context.Context, s poker.State, table Table, seed uint64, seat int, c *Counters) (poker.State, error) {
	r := poker.RNG(seed)
	var err error
	for !s.Terminal() && s.Players[seat].Finish == 0 {
		s, err = act(ctx, s, table, r, c)
		if err != nil {
			return s, err
		}
	}
	if s.Terminal() {
		c.Games.Add(1)
	}
	return s, nil
}

type Snapshot struct {
	Agent  Agent
	Weight int
}

// StrategyDecision is a training label before serialization/rounding. The
// visited trajectory is advanced by the teacher, never by an evaluator.
type StrategyDecision struct {
	Observation []byte
	Target      Distribution
	Legal       uint16
	Active      int
	Street      int
}

// StrategyRoot samples a teacher snapshot independently at the start for
// each seat. Fitting the visited full distributions approximates the average
// policy of that mixture; the snapshots never change mid-tournament.
func StrategyRoot(ctx context.Context, rules poker.Rules, seed uint64, snapshots []Snapshot,
	c *Counters, emit func(Example) error,
) error {
	return VisitStrategyRoot(ctx, rules, seed, snapshots, Table{}, -1, c, strategyEmitter(emit))
}

// FocalStrategyRoot distills one learner against fixed opponents. Only the
// focal seat contributes examples, not the archived opponents.
func FocalStrategyRoot(ctx context.Context, rules poker.Rules, seed uint64, snapshots []Snapshot,
	table Table, focal int, c *Counters, emit func(Example) error,
) error {
	return VisitStrategyRoot(ctx, rules, seed, snapshots, table, focal, c, strategyEmitter(emit))
}

func VisitStrategyRoot(ctx context.Context, rules poker.Rules, seed uint64, snapshots []Snapshot,
	table Table, focal int, c *Counters, visit func(StrategyDecision) error,
) error {
	return visitStrategyRoot(ctx, rules, seed, snapshots, table, focal, nil, c, visit)
}

// RelabeledFocalStrategyRoot preserves the original behavior trajectory,
// drawing the frozen snapshot before playing and relabeling its public
// observations with a single Advantage teacher. The label cannot act.
func RelabeledFocalStrategyRoot(ctx context.Context, rules poker.Rules, seed uint64, snapshots []Snapshot,
	table Table, focal int, label Agent, c *Counters, emit func(Example) error,
) error {
	return visitStrategyRoot(ctx, rules, seed, snapshots, table, focal, label, c, strategyEmitter(emit))
}

func visitStrategyRoot(ctx context.Context, rules poker.Rules, seed uint64, snapshots []Snapshot,
	table Table, focal int, label Agent, c *Counters, visit func(StrategyDecision) error,
) error {
	r := poker.RNG(poker.Seed(seed, 30))
	if focal < 0 {
		for i := range table {
			table[i] = sampleSnapshot(r, snapshots)
		}
	} else {
		table[focal] = sampleSnapshot(r, snapshots)
	}
	return distill(ctx, rules, seed, table, focal, label, r, c, visit)
}

func strategyEmitter(emit func(Example) error) func(StrategyDecision) error {
	return func(d StrategyDecision) error {
		var target Targets
		for i, v := range d.Target {
			target[i] = float32(v)
		}
		return emit(Example{Observation: d.Observation, Target: target[:], Iteration: 1})
	}
}

func sampleSnapshot(r *rand.Rand, snapshots []Snapshot) Agent {
	return snapshots[sampleSnapshotIndex(r, snapshots)].Agent
}

func sampleSnapshotIndex(r *rand.Rand, snapshots []Snapshot) int {
	total := 0
	for _, snapshot := range snapshots {
		total += snapshot.Weight
	}
	u := r.IntN(total)
	for i, snap := range snapshots {
		u -= snap.Weight
		if u < 0 {
			return i
		}
	}
	panic("invalid snapshot weights")
}

func distill(ctx context.Context, rules poker.Rules, seed uint64, table Table, focal int, label Agent, r *rand.Rand,
	c *Counters, visit func(StrategyDecision) error,
) error {
	s := poker.New(rules, seed)
	for !s.Terminal() {
		if err := ctx.Err(); err != nil {
			return err
		}
		if focal >= 0 && s.Actor != focal {
			var err error
			s, err = act(ctx, s, table, r, c)
			if err != nil {
				return err
			}
			continue
		}
		c.Nodes.Add(1)
		obs, err := Observation(s)
		if err != nil {
			return err
		}
		p, err := table[s.Actor](ctx, s, obs)
		if err != nil {
			return err
		}
		grid, mask := s.Grid()
		c.Examples.Add(1)
		target := p
		if label != nil {
			target, err = label(ctx, s, obs)
			if err != nil {
				return err
			}
		}
		if err := visit(StrategyDecision{Observation: obs, Target: target, Legal: mask, Active: s.Active(), Street: s.Street}); err != nil {
			return err
		}
		i := p.Sample(r)
		if i < 0 || mask&(1<<i) == 0 {
			return fmt.Errorf("teacher sampled an invalid action")
		}
		s, err = s.Next(grid[i])
		if err != nil {
			return err
		}
	}
	c.Games.Add(1)
	return nil
}
