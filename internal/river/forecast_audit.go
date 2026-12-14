package river

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"github.com/pokerbot-lab/poker-core/solver"

	"pokerlab/internal/cfr"
)

type ForecastAuditConfig struct {
	Forecast            solver.ForecastConfig
	Roots, LabelReplays int
	Concurrent          int
	MaxHands            int
}

type ForecastAudit struct {
	Roots            int               `json:"roots"`
	FacingBet        int               `json:"hero_facing_river_bet"`
	Scored           int               `json:"scored"`
	Skipped          map[string]int    `json:"skipped,omitempty"`
	LabelReplays     int               `json:"independent_labels_per_action"`
	LikelihoodRows   int               `json:"likelihood_rows"`
	SimulatedGames   int               `json:"simulated_games"`
	P50Millis        float64           `json:"search_p50_ms,omitempty"`
	P95Millis        float64           `json:"search_p95_ms,omitempty"`
	Fold             *BrierAudit       `json:"fold,omitempty"`
	Call             *BrierAudit       `json:"call,omitempty"`
	UniformCallBrier *float64          `json:"uniform_range_call_brier,omitempty"`
	Examples         []ForecastExample `json:"example_forecasts,omitempty"`
}

type ForecastExample struct {
	Root     int                    `json:"root_index"`
	Hand     int                    `json:"hand"`
	Forecast solver.ClosingForecast `json:"forecast"`
}

type BrierAudit struct {
	ChipShare float64     `json:"chip_share_brier"`
	Rollout   float64     `json:"rollout_brier"`
	DeltaCI95 *[2]float64 `json:"rollout_minus_share_ci95,omitempty"`
}

type forecastCase struct {
	facing, scored bool
	reason         string
	hand           int
	latency        time.Duration
	forecast       solver.ClosingForecast
	pWin           [2]float64
}

func (cfg ForecastAuditConfig) Validate() error {
	if err := cfg.Forecast.Validate(); err != nil {
		return err
	}
	if cfg.Roots < 1 || cfg.Roots > 16384 || cfg.LabelReplays < 2 || cfg.LabelReplays > 128 ||
		cfg.Concurrent < 1 || cfg.Concurrent > 16 || cfg.MaxHands < 1 || cfg.MaxHands > 8 {
		return fmt.Errorf("invalid river forecast audit budget")
	}
	return nil
}

// AuditForecast collects organic river decisions, with no forced betting.
// The search assumes the blueprint for the opponent. The actual opponent
// and hidden simulator deal are available solely for building offline labels.
func AuditForecast(ctx context.Context, rules poker.Rules, cfg ForecastAuditConfig, policy, opponent cfr.Agent) (ForecastAudit, error) {
	if err := cfg.Validate(); err != nil {
		return ForecastAudit{}, err
	}
	cases := make([]forecastCase, cfg.Roots)
	err := cfr.Parallel(ctx, cfg.Roots, cfg.Concurrent, func(ctx context.Context, i int) error {
		seed := poker.Seed(cfg.Forecast.Seed, 30, uint64(i))
		focal := i % 2
		table := cfr.Table{opponent, opponent}
		table[focal] = policy
		stack := rules.TotalChips() * [3]int{5, 6, 4}[i%3] / 10
		start := poker.NewHeadsUp(rules, seed, stack, min(2, len(rules.Levels)-1))
		counts := &cfr.Counters{}
		eligible := func(s poker.State) bool {
			if !s.IsHeadsUpRiver() || s.Actor != focal {
				return false
			}
			_, mask := s.Grid()
			return mask&3 == 3
		}
		state, err := cfr.PlayUntil(ctx, start, table, poker.Seed(seed, 31), counts, func(s poker.State) bool {
			return s.Hand > cfg.MaxHands || eligible(s)
		})
		if err != nil || state.Hand > cfg.MaxHands || !eligible(state) {
			return err
		}
		x := &cases[i]
		x.facing = true
		x.hand = state.Hand
		t := time.Now()
		x.forecast, x.reason, err = solver.ForecastClosing(ctx, state, policy, cfg.Forecast)
		x.latency = time.Since(t)
		if err != nil || x.reason != "" {
			return err
		}
		grid, _ := state.Grid()
		for a := range x.pWin {
			// Labels can see the real opponent's dealt cards only here.
			_, after, err := state.AuditRiverAction(grid[a])
			if err != nil {
				return err
			}
			if after == nil {
				return fmt.Errorf("forecast action did not close the hand")
			}
			x.pWin[a], err = labelWin(ctx, *after, focal, table, poker.Seed(seed, 32), cfg.LabelReplays)
			if err != nil {
				return err
			}
		}
		x.scored = true
		return nil
	})
	if err != nil {
		return ForecastAudit{}, err
	}
	return summarizeForecast(cases, cfg.LabelReplays), nil
}

func labelWin(ctx context.Context, settlement poker.HUAfterRiver, focal int, table cfr.Table, seed uint64, replays int) (float64, error) {
	if winner := settlement.Winner(); winner >= 0 {
		if winner == focal {
			return 1, nil
		}
		return 0, nil
	}
	counts := &cfr.Counters{}
	var wins int
	for i := range replays {
		s, err := settlement.Continue(poker.Seed(seed, 1, uint64(i)))
		if err != nil {
			return 0, err
		}
		end, err := cfr.Play(ctx, s, table, poker.Seed(seed, 2, uint64(i)), counts)
		if err != nil {
			return 0, err
		}
		if end.Winner() == focal {
			wins++
		}
	}
	return float64(wins) / float64(replays), nil
}

// Mean loss against the independent binary labels, not squared error against
// their (noisy) average. The CI is paired by river decision, not by replay.
func brier(p, y float64) float64 { return p*p - 2*p*y + y }

func summarizeForecast(cases []forecastCase, replays int) ForecastAudit {
	out := ForecastAudit{Roots: len(cases), LabelReplays: replays}
	var summaries [2]BrierAudit
	var squares [2]float64
	var uniform float64
	var timings []time.Duration
	for root, x := range cases {
		if !x.facing {
			continue
		}
		out.FacingBet++
		if !x.scored {
			if out.Skipped == nil {
				out.Skipped = make(map[string]int)
			}
			out.Skipped[x.reason]++
			continue
		}
		out.Scored++
		if len(out.Examples) < 4 {
			out.Examples = append(out.Examples, ForecastExample{Root: root, Hand: x.hand, Forecast: x.forecast})
		}
		out.LikelihoodRows += x.forecast.LikelihoodRows
		out.SimulatedGames += x.forecast.SimulatedGames
		timings = append(timings, x.latency)
		for i, p := range [2]solver.ActionForecast{x.forecast.Fold, x.forecast.Call} {
			a, b := brier(p.ChipShare, x.pWin[i]), brier(p.Rollout, x.pWin[i])
			summaries[i].ChipShare += a
			summaries[i].Rollout += b
			squares[i] += (b - a) * (b - a)
		}
		uniform += brier(x.forecast.UniformCall, x.pWin[1])
	}
	if out.Scored == 0 {
		return out
	}
	slices.Sort(timings)
	out.P50Millis = float64(timings[(len(timings)-1)/2]) / float64(time.Millisecond)
	out.P95Millis = float64(timings[(95*len(timings)+99)/100-1]) / float64(time.Millisecond)
	n := float64(out.Scored)
	for i := range summaries {
		b := &summaries[i]
		b.ChipShare /= n
		b.Rollout /= n
		if n > 1 {
			delta := b.Rollout - b.ChipShare
			half := 1.96 * math.Sqrt(max(0, squares[i]-n*delta*delta)/(n-1)/n)
			b.DeltaCI95 = &[2]float64{delta - half, delta + half}
		}
	}
	uniform /= n
	out.Fold, out.Call, out.UniformCallBrier = &summaries[0], &summaries[1], &uniform
	return out
}
