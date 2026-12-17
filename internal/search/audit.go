package search

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"sort"
	"sync"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	rollout "github.com/pokerbot-lab/poker-core/search"

	"pokerlab/internal/cfr"
)

type AuditConfig struct {
	Search                     rollout.Config
	Street, MaxHands, Workers  int
	ForecastRoots, ArenaBlocks int
	Seed                       uint64
}

type Counts struct {
	Candidates int            `json:"candidates"`
	Estimated  int            `json:"estimated"`
	Changed    int            `json:"changed"`
	Fallbacks  map[string]int `json:"fallbacks,omitempty"`
	Likelihood int            `json:"likelihood_rows"`
	Rollout    int            `json:"continuation_rows"`
	P50Millis  float64        `json:"p50_ms"`
	P95Millis  float64        `json:"p95_ms"`
}

type ForecastAudit struct {
	Counts
	Labeled      int         `json:"labeled_roots"`
	LabeledMoves int         `json:"labeled_actions"`
	ChipBrier    float64     `json:"chip_share_brier"`
	RolloutBrier *float64    `json:"rollout_brier,omitempty"`
	RolloutDelta *[3]float64 `json:"rollout_minus_chip_brier_delta_ci95,omitempty"` // mean, lower, upper
}

type AuditReport struct {
	Lineup   string         `json:"lineup"`
	Forecast *ForecastAudit `json:"forecast,omitempty"`
	Play     *cfr.Score     `json:"play_vs_same_policy,omitempty"`
	Search   *Counts        `json:"play_search,omitempty"`
}

type meter struct {
	Counts
	mu    sync.Mutex
	times []time.Duration
}

func (m *meter) record(r rollout.Result, t time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Candidates++
	m.times = append(m.times, t)
	m.Likelihood += r.LikelihoodRows
	m.Rollout += r.DecisionRows
	if r.Fallback != "" {
		if m.Fallbacks == nil {
			m.Fallbacks = make(map[string]int)
		}
		m.Fallbacks[r.Fallback]++
		return
	}
	m.Estimated++
	if r.Changed {
		m.Changed++
	}
}

func (m *meter) finish() Counts {
	if len(m.times) > 0 {
		sort.Slice(m.times, func(i, j int) bool { return m.times[i] < m.times[j] })
		quantile := func(q float64) float64 {
			i := int(math.Ceil(q*float64(len(m.times)))) - 1
			return float64(m.times[i]) / float64(time.Millisecond)
		}
		m.P50Millis, m.P95Millis = quantile(.5), quantile(.95)
	}
	return m.Counts
}

func (o AuditConfig) Validate() error {
	if err := o.Search.Validate(); err != nil {
		return err
	}
	if o.Street < 0 || o.Street > 3 || o.MaxHands < 1 || o.MaxHands > 8 || o.Workers < 1 || o.Workers > 64 ||
		o.ForecastRoots < 0 || o.ForecastRoots > 8192 || o.ArenaBlocks < 0 || o.ArenaBlocks > 8192 ||
		o.ForecastRoots+o.ArenaBlocks == 0 {
		return fmt.Errorf("invalid offline search audit budget")
	}
	return nil
}

// Audit uses independent arenas for prediction and action substitution.
// The forecaster only gets SearchView; the labeler gets the simulated
// real deal later, under independent action randomness and the test lineup.
func Audit(ctx context.Context, rules poker.Rules, lineup cfr.Lineup, policy cfr.Agent, o AuditConfig) (AuditReport, error) {
	return AuditWithHypotheses(ctx, rules, lineup, policy, o, nil)
}

func AuditWithHypotheses(ctx context.Context, rules poker.Rules, lineup cfr.Lineup, policy cfr.Agent, o AuditConfig,
	hypotheses []cfr.Agent,
) (AuditReport, error) {
	out := AuditReport{Lineup: lineup.Name}
	if err := o.Validate(); err != nil {
		return out, err
	}
	if len(hypotheses) != 0 && (len(hypotheses) < 2 || len(hypotheses) > 4 || o.ForecastRoots != 0) {
		return out, fmt.Errorf("consensus search audit is arena-only and requires two to four fixed hypotheses")
	}
	eligible := func(s poker.State) bool {
		_, mask := s.Grid()
		return s.Street == o.Street && s.Hand <= o.MaxHands && !s.ActorHasActed() && bits.OnesCount16(mask) > 1
	}
	doSearch := func(ctx context.Context, s poker.State, base cfr.Distribution, m *meter, domain uint64) (rollout.Result, error) {
		t := time.Now()
		view, err := s.SearchPublic()
		if errors.Is(err, poker.ErrSearchOffGrid) {
			r := rollout.Result{Policy: base, Best: -1, Fallback: "off_grid"}
			m.record(r, time.Since(t))
			return r, nil
		}
		if err != nil {
			return rollout.Result{}, err
		}
		cfg := o.Search
		cfg.Seed = poker.Seed(cfg.Seed, domain)
		if cfg.Timeout > 0 {
			cfg.Timeout -= time.Since(t)
			if cfg.Timeout <= 0 {
				r := rollout.Result{Policy: base, Best: -1, Fallback: "deadline"}
				m.record(r, time.Since(t))
				return r, ctx.Err()
			}
		}
		var r rollout.Result
		if len(hypotheses) == 0 {
			r, err = rollout.Evaluate(ctx, view, base, policy, cfg)
		} else {
			r, err = rollout.EvaluateConsensus(ctx, view, base, policy, hypotheses, cfg)
		}
		if err == nil {
			m.record(r, time.Since(t))
		}
		return r, err
	}
	if o.ForecastRoots > 0 {
		var m meter
		type rootScore struct {
			actions    int
			chip, roll float64
		}
		results := make([]rootScore, o.ForecastRoots)
		err := cfr.Parallel(ctx, o.ForecastRoots, o.Workers, func(ctx context.Context, i int) error {
			key := poker.Seed(o.Seed, 801, uint64(i))
			seat := i % poker.Seats
			var start poker.State
			var table cfr.Table
			if lineup.HeadsUp {
				seat = i % 2
				start = poker.NewHeadsUp(rules, key, rules.StartingStack*(2+i%3)/2, min(3, len(rules.Levels)-1))
				table[1-seat] = lineup.Opponent[0]
			} else {
				start = poker.New(rules, key)
				table[(seat+1)%3], table[(seat+2)%3] = lineup.Opponent[i%2], lineup.Opponent[1-i%2]
			}
			table[seat] = policy
			root, err := cfr.PlayUntil(ctx, start, table, poker.Seed(key, 1), &cfr.Counters{}, func(s poker.State) bool {
				return s.Hand > o.MaxHands || s.Players[seat].Finish != 0 || s.Actor == seat && eligible(s)
			})
			if err != nil {
				return err
			}
			if root.Terminal() || root.Actor != seat || !eligible(root) {
				return nil
			}
			base, err := policy(ctx, root, nil)
			if err != nil {
				return err
			}
			r, err := doSearch(ctx, root, base, &m, 1)
			if err != nil || r.Fallback != "" {
				return err
			}
			f := func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
				return table[s.Actor](ctx, s, obs)
			}

			grid, mask := root.Grid()
			var score rootScore
			for a := range grid {
				if mask&(1<<a) == 0 {
					continue
				}
				label, complete, err := rollout.RolloutWin(ctx, root, grid[a], poker.Seed(key, 2), f, 1024)
				if err == nil && !complete {
					return nil // Skip all labels at this decision rather than select by action.
				}
				if err != nil {
					return err
				}
				d := r.Chips[a] - label
				score.chip += d * d
				if r.Tournament != nil {
					d = r.Tournament[a] - label
					score.roll += d * d
				}
				score.actions++
			}
			results[i] = score
			return nil
		})
		if err != nil {
			return out, err
		}
		f := &ForecastAudit{Counts: m.finish()}
		var chip, roll float64
		var differences []float64
		for _, s := range results {
			if s.actions == 0 {
				continue
			}
			c, r := s.chip/float64(s.actions), s.roll/float64(s.actions)
			chip, roll = chip+c, roll+r
			f.LabeledMoves += s.actions
			differences = append(differences, r-c)
		}
		f.Labeled = len(differences)
		if f.Labeled > 0 {
			n := float64(f.Labeled)
			f.ChipBrier = chip / n
			if o.Search.Tournament {
				b := roll / n
				f.RolloutBrier = &b
				if f.Labeled > 1 {
					d := (roll - chip) / n
					var total float64
					for _, x := range differences {
						total += (x - d) * (x - d)
					}
					half := 1.96 * math.Sqrt(total/(n-1)/n)
					f.RolloutDelta = &[3]float64{d, d - half, d + half}
				}
			}
		}
		out.Forecast = f
	}
	if o.ArenaBlocks > 0 {
		var m meter
		challenger := func(ctx context.Context, s poker.State, obs []byte) (cfr.Distribution, error) {
			base, err := policy(ctx, s, obs)
			if err != nil || !eligible(s) {
				return base, err
			}
			r, err := doSearch(ctx, s, base, &m, 2)
			return r.Policy, err
		}
		score, err := cfr.Evaluate(ctx, rules, poker.Seed(o.Seed, 802), o.ArenaBlocks, o.Workers,
			&cfr.Counters{}, challenger, policy, lineup)
		if err != nil {
			return out, err
		}
		stats := m.finish()
		out.Play, out.Search = &score, &stats
	}
	return out, nil
}
