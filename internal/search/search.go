package search

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type Config struct {
	Worlds, Workers, MaxLikelihood, MaxDecisions int
	Tournament                                   bool
	Seed                                         uint64
	Timeout                                      time.Duration
	Blend                                        float64
}

func (c Config) Validate() error {
	if c.Worlds < 8 || c.Worlds > 256 || c.Workers < 1 || c.Workers > 128 ||
		c.MaxLikelihood < 1 || c.MaxLikelihood > 100000 || c.MaxDecisions < 1 || c.MaxDecisions > 1024 ||
		c.Timeout < 0 || !(c.Blend > 0 && c.Blend <= 1) {
		return fmt.Errorf("invalid rollout search configuration")
	}
	return nil
}

type Result struct {
	Policy         cfr.Distribution            `json:"policy"`
	Legal          uint8                       `json:"legal"`
	Chips          [poker.ActionCount]float64  `json:"chip_share"`
	Tournament     *[poker.ActionCount]float64 `json:"tournament_win,omitempty"`
	Best           int                         `json:"best_slot"`
	Gain           float64                     `json:"gain"`
	LowerGain      float64                     `json:"gain_lower_screen"`
	Changed        bool                        `json:"changed"`
	Fallback       string                      `json:"fallback,omitempty"`
	LikelihoodRows int                         `json:"likelihood_rows"`
	DecisionRows   int                         `json:"continuation_rows"`
	Worlds         int                         `json:"worlds"`
}

type sample struct {
	chips, win float64
	rows       int
}

var errDecisionBudget = errors.New("search continuation exceeds its decision budget")

// Evaluate expands every legal root action in the same sampled worlds.
// Beyond the root all actors follow the frozen policy. There is no
// maximization after observing a hypothetical opponent's private cards.
func Evaluate(ctx context.Context, view poker.SearchView, base cfr.Distribution, policy cfr.Agent, cfg Config) (Result, error) {
	return evaluateWithOpponent(ctx, view, base, policy, policy, cfg)
}

func evaluateWithOpponent(ctx context.Context, view poker.SearchView, base cfr.Distribution, hero, opponent cfr.Agent,
	cfg Config,
) (Result, error) {
	out := Result{Policy: base, Best: -1}
	if err := cfg.Validate(); err != nil {
		return out, err
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	grid, legal := view.Grid()
	out.Legal = legal
	if bits.OnesCount8(legal) < 2 {
		out.Fallback = "forced"
		return out, nil
	}
	if !validDistribution(base, legal) {
		return out, fmt.Errorf("invalid root Policy distribution")
	}
	parent := ctx
	if cfg.Timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, cfg.Timeout)
		defer cancel()
	}
	err := evaluate(ctx, view, base, hero, opponent, cfg, grid, &out)
	if parent.Err() != nil {
		return out, parent.Err()
	}
	if errors.Is(ctx.Err(), context.DeadlineExceeded) &&
		(err == nil || errors.Is(err, context.DeadlineExceeded)) {
		return Result{Policy: base, Legal: legal, Best: -1, Fallback: "deadline",
			LikelihoodRows: out.LikelihoodRows, DecisionRows: out.DecisionRows}, nil
	}
	if errors.Is(err, errDecisionBudget) {
		return Result{Policy: base, Legal: legal, Best: -1, Fallback: "decision_budget",
			LikelihoodRows: out.LikelihoodRows, DecisionRows: out.DecisionRows}, nil
	}
	return out, err
}

// EvaluateConsensus tests a fixed set of opponent hypotheses for every
// decision. It does not select or remember a model for an individual player.
// The likelihood and wall-clock budgets are shared across hypotheses.
func EvaluateConsensus(ctx context.Context, view poker.SearchView, base cfr.Distribution, hero cfr.Agent,
	opponents []cfr.Agent, cfg Config,
) (Result, error) {
	_, legal := view.Grid()
	out := Result{Policy: base, Legal: legal, Best: -1}
	if err := cfg.Validate(); err != nil {
		return out, err
	}
	if len(opponents) < 2 || len(opponents) > 4 || hero == nil {
		return out, fmt.Errorf("consensus search requires a hero Policy and two to four fixed hypotheses")
	}
	fallback := func(reason string) Result {
		out.Fallback, out.Best, out.Worlds, out.Changed = reason, -1, 0, false
		out.Policy = base
		return out
	}
	parent := ctx
	if cfg.Timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, cfg.Timeout)
		defer cancel()
	}
	limits := cfg
	limits.Timeout = 0
	var votes []Result
	for _, opponent := range opponents {
		if opponent == nil {
			return out, fmt.Errorf("missing opponent hypothesis")
		}
		if limits.MaxLikelihood <= 0 {
			return fallback("likelihood_budget"), nil
		}
		r, err := evaluateWithOpponent(ctx, view, base, hero, opponent, limits)
		out.LikelihoodRows += r.LikelihoodRows
		out.DecisionRows += r.DecisionRows
		if parent.Err() != nil {
			return out, parent.Err()
		}
		if errors.Is(ctx.Err(), context.DeadlineExceeded) {
			return fallback("deadline"), nil
		}
		if err != nil {
			return out, err
		}
		if r.Fallback != "" {
			return fallback(r.Fallback), nil
		}
		limits.MaxLikelihood -= r.LikelihoodRows
		out.Worlds += r.Worlds
		votes = append(votes, r)
	}
	if parent.Err() != nil {
		return out, parent.Err()
	}
	if errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return fallback("deadline"), nil
	}
	if !applyConsensus(&out, votes) {
		return fallback("no_consensus"), nil
	}
	return out, nil
}

func applyConsensus(out *Result, votes []Result) bool {
	first := votes[0]
	if !first.Changed {
		return false
	}
	gain, lower := first.Gain, first.LowerGain
	for _, v := range votes[1:] {
		if !v.Changed || v.Best != first.Best {
			return false
		}
		gain, lower = min(gain, v.Gain), min(lower, v.LowerGain)
	}
	out.Policy, out.Best, out.Changed = first.Policy, first.Best, true
	out.Gain, out.LowerGain = gain, lower
	return true
}

func validDistribution(d cfr.Distribution, legal uint8) bool {
	total := 0.0
	for i, p := range d {
		if !(p >= 0 && p <= 1) || (legal&(1<<i) == 0 && p != 0) {
			return false
		}
		total += p
	}
	return math.Abs(total-1) < 1e-6
}

func evaluate(ctx context.Context, view poker.SearchView, base cfr.Distribution, hero, opponent cfr.Agent, cfg Config,
	grid [poker.ActionCount]poker.Action, out *Result,
) error {
	p, rows, reason, err := buildPosterior(ctx, view, opponent, cfg)
	out.LikelihoodRows, out.Fallback = rows, reason
	if reason != "" || err != nil {
		return err
	}
	obs, err := cfr.Observation(view.Decision())
	if err != nil {
		return err
	}
	key := sha256.Sum256(obs)
	seed := poker.Seed(cfg.Seed, binary.LittleEndian.Uint64(key[:8]))
	worlds := make([]poker.State, cfg.Worlds)
	work := make([]float64, len(p.hands))
	for i := range worlds {
		if err := ctx.Err(); err != nil {
			return err
		}
		ws := poker.Seed(seed, 1, uint64(i))
		worlds[i], err = view.World(p.deal(poker.RNG(ws), work), poker.Seed(ws, 1))
		if err != nil {
			return err
		}
	}
	var slots []int
	for a := range grid {
		if out.Legal&(1<<a) != 0 {
			slots = append(slots, a)
		}
	}
	samples := make([][poker.ActionCount]sample, len(worlds))
	policy := func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
		if s.Actor == view.Hero() {
			return hero(ctx, s, obs)
		}
		return opponent(ctx, s, obs)
	}
	err = cfr.Parallel(ctx, len(worlds)*len(slots), cfg.Workers, func(ctx context.Context, job int) error {
		w, a := job/len(slots), slots[job%len(slots)]
		result, err := playBranch(ctx, worlds[w], grid[a], poker.Seed(seed, 2, uint64(w)), policy, cfg)
		samples[w][a] = result
		return err
	})
	for _, round := range samples {
		for _, a := range slots {
			out.DecisionRows += round[a].rows
		}
	}
	if err != nil {
		return err
	}
	out.Worlds = len(worlds)
	if cfg.Tournament {
		out.Tournament = new([poker.ActionCount]float64)
	}
	for _, a := range slots {
		for _, round := range samples {
			x := round[a]
			out.Chips[a] += x.chips / float64(len(worlds))
			if cfg.Tournament {
				out.Tournament[a] += x.win / float64(len(worlds))
			}
		}
		scores := out.Chips
		if cfg.Tournament {
			scores = *out.Tournament
		}
		if out.Best < 0 || scores[a] > scores[out.Best] {
			out.Best = a
		}
	}
	choose(base, cfg, samples, out)
	return nil
}

// select only when the sampled improvement over the base mixture survives
// a conservative paired screen. This is not a safety/strength guarantee
// against a different opponent strategy.
func choose(base cfr.Distribution, cfg Config, samples [][poker.ActionCount]sample, out *Result) {
	deltas := make([]float64, len(samples))
	for i, round := range samples {
		value := func(a int) float64 {
			if cfg.Tournament {
				return round[a].win
			}
			return round[a].chips
		}
		d := value(out.Best)
		for a, mass := range base {
			d -= mass * value(a)
		}
		deltas[i] = d
		out.Gain += d / float64(len(samples))
	}
	var variance float64
	for _, d := range deltas {
		variance += (d - out.Gain) * (d - out.Gain)
	}
	out.LowerGain = out.Gain - 2.64*math.Sqrt(variance/float64(len(samples)-1)/float64(len(samples)))
	if out.LowerGain <= 1e-8 || base[out.Best] >= 1-1e-12 {
		return
	}
	for a := range base {
		out.Policy[a] = (1 - cfg.Blend) * base[a]
	}
	out.Policy[out.Best] += cfg.Blend
	out.Changed = true
}

func chipShare(s poker.State, seat int) float64 {
	if s.Players[seat].Finish != 0 {
		if s.Winner() == seat {
			return 1
		}
		return 0
	}
	total := 0
	for _, p := range s.Players {
		total += p.Stack + p.Paid
	}
	p := s.Players[seat]
	return float64(p.Stack+p.Paid) / float64(total)
}

func playBranch(ctx context.Context, root poker.State, action poker.Action, seed uint64, policy cfr.Agent, cfg Config) (sample, error) {
	s, err := root.Next(action)
	if err != nil {
		return sample{}, err
	}
	rng := poker.RNG(seed)
	seat := root.Actor
	var out sample
	settled := false
	for {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		done := s.Terminal() || s.Players[seat].Finish != 0
		if !settled && (done || s.Hand != root.Hand) {
			out.chips = chipShare(s, seat)
			settled = true
		}
		if done {
			if s.Winner() == seat {
				out.win = 1
			}
			return out, nil
		}
		if settled && !cfg.Tournament {
			return out, nil
		}
		if out.rows >= cfg.MaxDecisions {
			return out, errDecisionBudget
		}
		grid, mask := s.Grid()
		out.rows++
		p, err := policy(ctx, s, nil)
		if err != nil {
			return out, err
		}
		if !validDistribution(p, mask) {
			return out, fmt.Errorf("invalid continuation Policy distribution")
		}
		a := p.Sample(rng)
		if a < 0 || mask&(1<<a) == 0 {
			return out, fmt.Errorf("search sampled an invalid action")
		}
		s, err = s.Next(grid[a])
		if err != nil {
			return out, err
		}
	}
}
