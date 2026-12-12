package river

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"sync/atomic"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type Config struct {
	Iterations, MaxNodes, MaxLikelihood, Workers int
	Blend                                        float64
	// Hands caps the solved hand set (0 = every hand on the board). The
	// acting hand is always included, so a 32-hand subgame still prices the
	// decision it is asked about.
	Hands int
	// EvalDepth bounds the on-policy continuation walk (0 = 6). Deeper
	// decisions fall back to a check-down tail.
	EvalDepth int
}

type Stats struct {
	Eligible        uint64  `json:"eligible"`
	Resolved        uint64  `json:"resolved"`
	OffGrid         uint64  `json:"off_grid"`
	NodeLimit       uint64  `json:"node_limit"`
	QueryLimit      uint64  `json:"query_limit"`
	EmptyReach      uint64  `json:"empty_reach"`
	TreeNodes       uint64  `json:"resolved_tree_nodes"`
	LikelihoodRows  uint64  `json:"likelihood_rows"`
	MeanMillis      float64 `json:"mean_resolve_ms"`
	MeanRangeMillis float64 `json:"mean_likelihood_ms"`
	MeanSolveMillis float64 `json:"mean_cfr_ms"`
}

type Resolver struct {
	cfg                                                Config
	eligible, resolved, offGrid, nodeLimit, queryLimit atomic.Uint64
	emptyReach, treeNodes, likelihoodRows, totalNanos  atomic.Uint64
	rangeNanos, solveNanos                             atomic.Uint64
}

func New(cfg Config) (*Resolver, error) {
	if cfg.Iterations < 1 || cfg.Iterations > 512 || cfg.MaxNodes < 1 || cfg.MaxNodes > 4096 ||
		cfg.MaxLikelihood < 1 || cfg.MaxLikelihood > 100000 || cfg.Workers < 1 || cfg.Workers > 128 ||
		!(cfg.Blend > 0 && cfg.Blend <= 1) || cfg.Hands < 0 || cfg.Hands > 1081 ||
		cfg.EvalDepth < 0 || cfg.EvalDepth > 16 {
		return nil, fmt.Errorf("invalid HU river search budget or blend")
	}
	return &Resolver{cfg: cfg}, nil
}

var errEmptyReach = errors.New("observed prefix has no compatible blueprint reach")

// Agent wraps a frozen blueprint for the offline sandbox. allow can bound
// the experiment to a particular hand. Forced fallbacks always use the
// original, masked blueprint distribution.
func (r *Resolver) Agent(blueprint cfr.Agent, allow func(poker.State) bool) cfr.Agent {
	return r.agent(blueprint, nil, allow, 0)
}

// AgentBatch is Agent with a bulk blueprint: the range likelihood goes out as
// one batched call instead of one request per opponent hand.
func (r *Resolver) AgentBatch(blueprint cfr.Agent, batch cfr.BatchAgent, allow func(poker.State) bool) cfr.Agent {
	if batch == nil {
		return r.agent(blueprint, nil, allow, 0)
	}
	return r.agent(blueprint, batch, allow, 0)
}

// ScriptedAgent is only for known forced pre-river fixtures. Their actions
// are known interventions, not evidence about private hands.
func (r *Resolver) ScriptedAgent(blueprint cfr.Agent, allow func(poker.State) bool) cfr.Agent {
	return r.agent(blueprint, nil, allow, 3)
}

func (r *Resolver) agent(blueprint cfr.Agent, batch cfr.BatchAgent, allow func(poker.State) bool, minStreet int) cfr.Agent {
	return func(ctx context.Context, state poker.State, obs []byte) (cfr.Distribution, error) {
		base, err := blueprint(ctx, state, obs)
		if err != nil || !state.IsHeadsUpRiver() || (allow != nil && !allow(state)) {
			return base, err
		}
		_, legal := state.Grid()
		if bits.OnesCount8(legal) < 2 {
			return base, nil
		}
		r.eligible.Add(1)
		t0 := time.Now()
		view, err := state.RiverPublic()
		if errors.Is(err, poker.ErrRiverOffGrid) {
			r.offGrid.Add(1)
			return base, nil
		}
		if err != nil {
			return base, err
		}
		tree, err := view.Tree(r.cfg.MaxNodes)
		if errors.Is(err, poker.ErrRiverNodeLimit) {
			r.nodeLimit.Add(1)
			return base, nil
		}
		if err != nil {
			return base, err
		}
		hands := handsOn(view.Board)
		actions := evidence(view.Prefix, minStreet)
		rows := len(hands) * len(actions)
		if rows > r.cfg.MaxLikelihood {
			r.queryLimit.Add(1)
			return base, nil
		}
		r.likelihoodRows.Add(uint64(rows))
		tRange := time.Now()
		reach, err := likelihood(ctx, blueprint, batch, hands, actions, r.cfg.Workers)
		rangeTime := time.Since(tRange)
		if errors.Is(err, errEmptyReach) {
			r.emptyReach.Add(1)
			return base, nil
		}
		if err != nil {
			return base, err
		}
		// Solve once for the full public ranges; the acting player's real
		// cards select a row only after the public solve is complete.
		tSolve := time.Now()
		policies, err := solve(ctx, tree, hands, reach, r.cfg.Iterations)
		solveTime := time.Since(tSolve)
		if err != nil {
			return base, err
		}
		cards := state.OwnHole()
		cards[0], cards[1] = min(cards[0], cards[1]), max(cards[0], cards[1])
		for i, h := range hands {
			if h.cards != cards {
				continue
			}
			if reach[0][i] == 0 || !hasCompatible(h, hands, reach[1]) {
				r.emptyReach.Add(1)
				return base, nil
			}
			for a := range base {
				base[a] = (1-r.cfg.Blend)*base[a] + r.cfg.Blend*policies[i][a]
			}
			r.treeNodes.Add(uint64(len(tree)))
			r.totalNanos.Add(uint64(time.Since(t0)))
			r.rangeNanos.Add(uint64(rangeTime))
			r.solveNanos.Add(uint64(solveTime))
			r.resolved.Add(1)
			return base, nil
		}
		return base, fmt.Errorf("acting hand does not match public river board")
	}
}

func evidence(steps []poker.RiverStep, minStreet int) []poker.RiverStep {
	out := make([]poker.RiverStep, 0, len(steps))
	for _, step := range steps {
		if step.Street() >= minStreet && bits.OnesCount8(step.Legal) > 1 {
			out = append(out, step)
		}
	}
	return out
}

func likelihood(ctx context.Context, blueprint cfr.Agent, batch cfr.BatchAgent, hands []hand, actions []poker.RiverStep, workers int) ([2][]float64, error) {
	logs := [2][]float64{make([]float64, len(hands)), make([]float64, len(hands))}
	if len(actions) == 0 {
		for _, probabilities := range logs {
			for i := range probabilities {
				probabilities[i] = 1 / float64(len(hands))
			}
		}
		return logs, ctx.Err()
	}
	if batch != nil {
		states := make([]poker.State, 0, len(hands)*len(actions))
		index := make([][2]int, 0, len(hands)*len(actions))
		for i := range hands {
			for k, a := range actions {
				states = append(states, a.WithHand(hands[i].cards))
				index = append(index, [2]int{i, k})
			}
		}
		probs, err := batch.InferBatch(ctx, states)
		if err != nil {
			return logs, err
		}
		if len(probs) != len(states) {
			return logs, fmt.Errorf("batch blueprint returned %d rows for %d states", len(probs), len(states))
		}
		for j, p := range probs {
			i, k := index[j][0], index[j][1]
			a := actions[k]
			if prob := p[a.Slot]; prob >= 0 && prob <= 1 {
				logs[a.Player][i] += math.Log(prob)
			} else {
				return logs, fmt.Errorf("invalid blueprint likelihood")
			}
		}
	} else {
		err := cfr.Parallel(ctx, len(hands), workers, func(ctx context.Context, i int) error {
			for _, a := range actions {
				p, err := blueprint(ctx, a.WithHand(hands[i].cards), nil)
				if err != nil {
					return err
				}
				if prob := p[a.Slot]; prob >= 0 && prob <= 1 {
					logs[a.Player][i] += math.Log(prob)
				} else {
					return fmt.Errorf("invalid blueprint likelihood")
				}
			}
			return nil
		})
		if err != nil {
			return logs, err
		}
	}
	for _, range_ := range logs {
		hi := math.Inf(-1)
		for _, w := range range_ {
			hi = max(hi, w)
		}
		if math.IsInf(hi, -1) {
			return logs, errEmptyReach
		}
		var total float64
		for i, w := range range_ {
			range_[i] = math.Exp(w - hi)
			total += range_[i]
		}
		for i := range range_ {
			range_[i] /= total
		}
	}
	return logs, nil
}

func hasCompatible(h hand, hands []hand, opponent []float64) bool {
	for i, o := range hands {
		if opponent[i] > 0 && compatible(h, o) {
			return true
		}
	}
	return false
}

func (r *Resolver) Stats() Stats {
	out := Stats{Eligible: r.eligible.Load(), Resolved: r.resolved.Load(), OffGrid: r.offGrid.Load(),
		NodeLimit: r.nodeLimit.Load(), QueryLimit: r.queryLimit.Load(), EmptyReach: r.emptyReach.Load(),
		TreeNodes: r.treeNodes.Load(), LikelihoodRows: r.likelihoodRows.Load()}
	if out.Resolved > 0 {
		div := float64(out.Resolved) * float64(time.Millisecond)
		out.MeanMillis = float64(r.totalNanos.Load()) / div
		out.MeanRangeMillis = float64(r.rangeNanos.Load()) / div
		out.MeanSolveMillis = float64(r.solveNanos.Load()) / div
	}
	return out
}
