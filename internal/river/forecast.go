package river

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
)

type ForecastConfig struct {
	Replays, Workers, MaxLikelihood, MaxDecisions int
	Seed                                          uint64
	DecisionTimeout                               time.Duration
}

func (c ForecastConfig) validate() error {
	if c.Replays < 2 || c.Replays > 64 || c.Workers < 1 || c.Workers > 128 ||
		c.MaxLikelihood < 1 || c.MaxLikelihood > 100000 || c.MaxDecisions < 1 || c.MaxDecisions > 1024 ||
		c.DecisionTimeout < 0 {
		return fmt.Errorf("invalid real-time forecast budget")
	}
	return nil
}

type ActionForecast struct {
	ChipShare float64 `json:"chip_share"`
	Rollout   float64 `json:"rollout"`
}

type ClosingForecast struct {
	Fold           ActionForecast `json:"fold"`
	Call           ActionForecast `json:"call"`
	Showdown       [3]float64     `json:"showdown_lose_tie_win"`
	UniformCall    float64        `json:"uniform_range_call"`
	LikelihoodRows int            `json:"likelihood_rows"`
	SimulatedGames int            `json:"simulated_games"`
}

var errForecastBudget = errors.New("forecast continuation exceeded its decision budget")

// ForecastClosing uses only the public prefix/board and the hero's cards.
// It never reads the simulator's original opponent hand or future deck.
// The reason is nonempty when there is no forecast; caller keeps Policy.
func ForecastClosing(ctx context.Context, s poker.State, policy cfr.Agent, cfg ForecastConfig) (ClosingForecast, string, error) {
	if err := cfg.validate(); err != nil {
		return ClosingForecast{}, "", err
	}
	parent := ctx
	if cfg.DecisionTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(parent, cfg.DecisionTimeout)
		defer cancel()
	}
	out, reason, err := forecastClosing(ctx, s, policy, cfg)
	if parent.Err() == nil && errors.Is(ctx.Err(), context.DeadlineExceeded) &&
		(err == nil || errors.Is(err, ctx.Err())) {
		return ClosingForecast{}, "decision_deadline", nil
	}
	return out, reason, err
}

func forecastClosing(ctx context.Context, s poker.State, policy cfr.Agent, cfg ForecastConfig) (ClosingForecast, string, error) {
	if err := ctx.Err(); err != nil {
		return ClosingForecast{}, "", err
	}
	_, legal := s.Grid()
	if !s.IsHeadsUpRiver() || legal&3 != 3 {
		return ClosingForecast{}, "not_facing_river_bet", nil
	}
	view, err := s.RiverPublic()
	if errors.Is(err, poker.ErrRiverOffGrid) {
		return ClosingForecast{}, "off_grid", nil
	}
	if err != nil {
		return ClosingForecast{}, "", err
	}
	branches, closes, err := view.ClosingBranches()
	if err != nil {
		return ClosingForecast{}, "", err
	}
	if !closes {
		return ClosingForecast{}, "call_does_not_close", nil
	}
	hands := handsOn(view.Board)
	hero := findHand(hands, s.OwnHole())
	if hero < 0 {
		return ClosingForecast{}, "", fmt.Errorf("hero cards are inconsistent with the board")
	}
	steps := evidence(view.Prefix, 0)
	rival := steps[:0]
	for _, step := range steps {
		if step.Player == 1 {
			rival = append(rival, step)
		}
	}
	out := ClosingForecast{LikelihoodRows: len(hands) * len(rival)}
	if out.LikelihoodRows > cfg.MaxLikelihood {
		return out, "likelihood_budget", nil
	}
	range_, err := likelihood(ctx, policy, nil, hands, rival, cfg.Workers)
	if errors.Is(err, errEmptyReach) {
		return out, "empty_range", nil
	}
	if err != nil {
		return out, "", err
	}
	probs, ok := showdown(hands, hero, range_[1])
	if !ok {
		return out, "empty_range", nil
	}
	uniform, _ := showdown(hands, hero, nil)
	out.Showdown = probs

	obs, err := cfr.Observation(s)
	if err != nil {
		return out, "", err
	}
	key := sha256.Sum256(obs)
	seed := poker.Seed(cfg.Seed, binary.LittleEndian.Uint64(key[:8]))
	states := [4]poker.HUAfterRiver{branches.Fold, branches.Call[0], branches.Call[1], branches.Call[2]}
	values, games, err := forecastValues(ctx, states, branches.Seat, seed, policy, cfg)
	if errors.Is(err, errForecastBudget) {
		return out, "continuation_budget", nil
	}
	if err != nil {
		return out, "", err
	}
	out.Fold, out.SimulatedGames = values[0], games
	for outcome, p := range probs {
		v := values[outcome+1]
		out.Call.ChipShare += p * v.ChipShare
		out.Call.Rollout += p * v.Rollout
		out.UniformCall += uniform[outcome] * v.Rollout
	}
	out.Call.ChipShare = min(1, max(0, out.Call.ChipShare))
	out.Call.Rollout = min(1, max(0, out.Call.Rollout))
	out.UniformCall = min(1, max(0, out.UniformCall))
	return out, "", nil
}

func showdown(hands []hand, hero int, weights []float64) ([3]float64, bool) {
	var probs [3]float64
	h := hands[hero]
	for i, rival := range hands {
		if !compatible(h, rival) {
			continue
		}
		w := 1.0
		if weights != nil {
			w = weights[i]
		}
		switch {
		case h.rank > rival.rank:
			probs[poker.Win] += w
		case h.rank == rival.rank:
			probs[poker.Tie] += w
		default:
			probs[poker.Lose] += w
		}
	}
	total := probs[0] + probs[1] + probs[2]
	if total == 0 {
		return probs, false
	}
	for i := range probs {
		probs[i] /= total
	}
	return probs, true
}

func forecastValues(ctx context.Context, states [4]poker.HUAfterRiver, seat int, seed uint64,
	policy cfr.Agent, cfg ForecastConfig,
) ([4]ActionForecast, int, error) {
	var values [4]ActionForecast
	var toPlay []int
	for i, s := range states {
		// A terminal elimination is exact and consumes no rollout budget.
		values[i].ChipShare = s.ChipShare(seat)
		if s.Winner() >= 0 {
			if s.Winner() == seat {
				values[i].Rollout = 1
			}
		} else {
			toPlay = append(toPlay, i)
		}
	}
	wins := make([]bool, len(toPlay)*cfg.Replays)
	err := cfr.Parallel(ctx, len(wins), cfg.Workers, func(ctx context.Context, i int) error {
		round, replay := toPlay[i/cfg.Replays], uint64(i%cfg.Replays)
		start, err := states[round].Continue(poker.Seed(seed, 1, replay))
		if err != nil {
			return err
		}
		decisions := 0
		limited := func(ctx context.Context, state poker.State, obs []byte) (cfr.Distribution, error) {
			decisions++
			if decisions > cfg.MaxDecisions {
				return cfr.Distribution{}, errForecastBudget
			}
			return policy(ctx, state, obs)
		}
		end, err := cfr.Play(ctx, start, cfr.Table{limited, limited, limited},
			poker.Seed(seed, 2, replay), &cfr.Counters{})
		wins[i] = err == nil && end.Winner() == seat
		return err
	})
	if err != nil {
		return values, 0, err
	}
	// A small chip-share prior damps noise from the bounded search. It
	// never overrides an exact terminal result.
	const prior = 8
	for i, round := range toPlay {
		var winCount float64
		for _, win := range wins[i*cfg.Replays : (i+1)*cfg.Replays] {
			if win {
				winCount++
			}
		}
		values[round].Rollout = (winCount + prior*values[round].ChipShare) / float64(cfg.Replays+prior)
	}
	return values, len(wins), nil
}
