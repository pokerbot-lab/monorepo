package lab

import (
	"context"
	"fmt"
	"log"
	"path/filepath"
	"slices"
	"sort"
	"sync/atomic"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

const maxLeagueSize = 5
const archiveSize = 10

func checkpointName(model *wire.Model) string {
	if model == nil {
		return "uniform-legal-v1"
	}
	return model.Id
}

// LeagueMember is a frozen average Policy. The archive is ranked only with
// absolute scores on the same anchor lineups and seeds, not by deltas versus
// a changing incumbent or by single mutual matchups.
type LeagueMember struct {
	Iteration int         `json:"iteration"`
	Model     *wire.Model `json:"model"`
	WorstWin  float64     `json:"worst_anchor_win_pct"`
	MeanWin   float64     `json:"mean_anchor_win_pct"`
}

type LeagueRegistry struct {
	Iteration   int            `json:"iteration"`
	Capacity    int            `json:"capacity"`
	IncumbentID string         `json:"incumbent_id,omitempty"`
	Active      []LeagueMember `json:"active"`
	Top         []LeagueMember `json:"top"`
}

type LeagueDraw struct {
	// 0 represents the current regret-matching strategy, not archive #0.
	Opponents [2]int `json:"opponent_iterations"`
	Roots     uint64 `json:"roots"`
}

type LeagueMatch struct {
	Opponents [2]int    `json:"opponent_iterations"`
	Score     cfr.Score `json:"score"`
}

type LeagueReport struct {
	Before        []LeagueMember `json:"before"`
	After         []LeagueMember `json:"after"`
	CurrentID     string         `json:"traverse_current_id"`
	DistillID     string         `json:"distill_current_id,omitempty"`
	BaselineID    string         `json:"arena_baseline_id"`
	RegretWindow  int            `json:"regret_replay_iterations"`
	TraverseDraws []LeagueDraw   `json:"traverse_draws"`
	DistillDraws  []LeagueDraw   `json:"distill_draws,omitempty"`
	Matches       []LeagueMatch  `json:"matches,omitempty"`
}

type leagueRoster struct {
	members      []LeagueMember
	agents       []cfr.Agent
	currentShare float64
}

func (r *run) roster(registry LeagueRegistry) leagueRoster {
	l := leagueRoster{members: slices.Clone(registry.Active), currentShare: r.options.LeagueCurrentShare}
	for _, m := range l.members {
		l.agents = append(l.agents, cfr.Network(r.batcher, m.Model))
	}
	return l
}

// table chooses both opponents independently with replacement, before any
// cards are observed. Each chosen policy is used throughout the root's
// prefix, all branches of its hand, and all continuations.
func (l leagueRoster) table(seed uint64, focal int, current *wire.Model, draws *leagueDraws) [poker.Seats]*wire.Model {
	rng := poker.RNG(poker.Seed(seed, 500))
	table := uniformTable(current)
	var pair [2]int
	for offset := 1; offset < poker.Seats; offset++ {
		seat := (focal + offset) % poker.Seats
		if len(l.members) > 0 && rng.Float64() >= l.currentShare {
			i := rng.IntN(len(l.members))
			table[seat] = l.members[i].Model
			pair[offset-1] = i + 1
		}
	}
	x, y := min(pair[0], pair[1]), max(pair[0], pair[1])
	draws[x][y].Add(1)
	return table
}

type leagueDraws [maxLeagueSize + 1][maxLeagueSize + 1]atomic.Uint64

func (l leagueRoster) summarize(draws *leagueDraws) []LeagueDraw {
	var out []LeagueDraw
	iteration := func(index int) int {
		if index == 0 {
			return 0
		}
		return l.members[index-1].Iteration
	}
	for i := 0; i <= len(l.members); i++ {
		for j := i; j <= len(l.members); j++ {
			n := draws[i][j].Load()
			if n > 0 {
				ids := [2]int{iteration(i), iteration(j)}
				out = append(out, LeagueDraw{[2]int{min(ids[0], ids[1]), max(ids[0], ids[1])}, n})
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i].Opponents, out[j].Opponents
		return a[0] < b[0] || a[0] == b[0] && a[1] < b[1]
	})
	return out
}

func leagueMember(iteration int, model *wire.Model, anchored []cfr.Score) (LeagueMember, error) {
	member := LeagueMember{Iteration: iteration, Model: model, WorstWin: 100}
	n := 0
	for _, s := range anchored {
		if s.HeadsUp {
			continue
		}
		member.WorstWin = min(member.WorstWin, s.WinPct)
		member.MeanWin += s.WinPct
		n++
	}
	if n == 0 {
		return LeagueMember{}, fmt.Errorf("no 3-max anchor scores for league checkpoint")
	}
	member.MeanWin /= float64(n)
	return member, nil
}

func (s LeagueRegistry) next(latest LeagueMember, incumbentID string) LeagueRegistry {
	// Use copies: past dashboard rows are snapshots and must not mutate
	// when the active roster or rankings change next iteration.
	all := make([]LeagueMember, 0, len(s.Active)+len(s.Top)+1)
	seen := make(map[string]bool)
	for _, members := range [][]LeagueMember{s.Top, s.Active, {latest}} {
		for _, m := range members {
			if id := m.Model.Id; !seen[id] {
				seen[id] = true
				all = append(all, m)
			}
		}
	}
	sort.Slice(all, func(i, j int) bool {
		a, b := all[i], all[j]
		if a.WorstWin != b.WorstWin {
			return a.WorstWin > b.WorstWin
		}
		if a.MeanWin != b.MeanWin {
			return a.MeanWin > b.MeanWin
		}
		return a.Iteration < b.Iteration
	})
	next := LeagueRegistry{Iteration: latest.Iteration, Capacity: s.Capacity, IncumbentID: incumbentID,
		Top: slices.Clone(all[:min(len(all), archiveSize)])}
	clear(seen)
	add := func(m LeagueMember) {
		if len(next.Active) < s.Capacity && !seen[m.Model.Id] {
			seen[m.Model.Id] = true
			next.Active = append(next.Active, m)
		}
	}
	for _, m := range all {
		if m.Model.Id == incumbentID {
			add(m)
			break
		}
	}
	// Keep an exploration slot for the newest evaluated model. This is
	// opponent eligibility only; it does not promote the candidate.
	add(latest)
	for _, m := range all {
		add(m)
	}
	return next
}

func (r *run) leagueArena(ctx context.Context, it int, l leagueRoster, candidate, previous cfr.Agent) ([]LeagueMatch, error) {
	var matches []LeagueMatch
	for i, a := range l.members {
		for j := i; j < len(l.members); j++ {
			b := l.members[j]
			var counts cfr.Counters
			ids := [2]int{a.Iteration, b.Iteration}
			agents := [2]cfr.Agent{l.agents[i], l.agents[j]}
			if ids[0] > ids[1] {
				ids[0], ids[1] = ids[1], ids[0]
				agents[0], agents[1] = agents[1], agents[0]
			}
			lineup := cfr.Lineup{Name: fmt.Sprintf("league #%d + #%d", ids[0], ids[1]), Opponent: agents}
			n := r.options.LeagueEvalSeeds
			r.monitor.Stage(it, "league-arena", lineup.Name, "seed blocks", n, &counts)
			score, err := cfr.Evaluate(ctx, r.rules, poker.Seed(r.options.Seed, 710), n, r.options.Workers,
				&counts, candidate, previous, lineup)
			if err != nil {
				return nil, err
			}
			matches = append(matches, LeagueMatch{ids, score})
			log.Printf("arena %s: %.1f%% vs %.1f%% (%+0.1f pp, %d games/side)", score.Lineup,
				score.WinPct, score.BaseWinPct, score.DeltaPct, score.GamesPerSide)
		}
	}
	return matches, nil
}

func (r *run) saveLeague(s LeagueRegistry) error {
	return writeJSON(filepath.Join(r.dir, "league.json"), s)
}
