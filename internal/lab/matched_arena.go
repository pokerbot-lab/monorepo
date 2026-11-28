package lab

import (
	"context"
	"fmt"
	"log"
	"math"
	"reflect"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

const matchedArenaProtocol = "matched-arms-raw-arena-v1"

type MatchedArenaOptions struct {
	RivalManifest  string `json:"rival_manifest"`
	RivalSHA       string `json:"rival_sha256"`
	RivalIteration int    `json:"rival_iteration"`
	Workers        int    `json:"workers"`
	Seed           uint64 `json:"seed"`
}

type matchedArenaSource struct {
	rival   *wire.Model
	objects *objectstore.Store
}

type MatchedArenaReport struct {
	Protocol           string             `json:"protocol"`
	Iteration          int                `json:"iteration"`
	Arm                string             `json:"arm"`
	Rival              string             `json:"rival_sha256"`
	Seed               uint64             `json:"seed"` // Actual seed after separating the generation.
	Blocks             int                `json:"seed_blocks"`
	Lines              []MatchedArenaLine `json:"lines"`
	BaselineRun        string             `json:"baseline_run,omitempty"`
	BaselineGeneration int                `json:"baseline_generation,omitempty"`
	Paired             []cfr.Score        `json:"paired_by_mode,omitempty"`
}

type MatchedArenaLine struct {
	Lineage        string               `json:"lineage"`
	Policy         string               `json:"policy_sha256"`
	BaselinePolicy string               `json:"baseline_policy_sha256,omitempty"`
	Lineups        []MatchedArenaLineup `json:"lineups"`
}

type MatchedArenaLineup struct {
	Name                 string     `json:"lineup"`
	HeadsUp              bool       `json:"heads_up"`
	Games                int        `json:"games"`
	WinPct               float64    `json:"win_pct"`
	Interval             [2]float64 `json:"win_pct_ci95"`
	WinnerBySeat         [][3]int   `json:"winner_by_block_and_hero_seat"`
	BaselineWinnerBySeat [][3]int   `json:"baseline_winner_by_block_and_hero_seat,omitempty"`
	Paired               *cfr.Score `json:"paired,omitempty"`
}

func prepareMatchedArena(ctx context.Context, o Options, rules poker.Rules) (*matchedArenaSource, error) {
	a := o.MatchedArena
	if a == nil {
		return nil, nil
	}
	ref, err := readPolicyAuditManifest(a.RivalManifest)
	if err != nil {
		return nil, fmt.Errorf("matched rival manifest: %w", err)
	}
	if !sameArenaRules(rules, ref.Rules) || ref.Options.ArtifactBucket == "" || a.RivalIteration > len(ref.Status.History) ||
		ref.Options.Seed == o.Seed || ref.Options.Seed == a.Seed {
		return nil, fmt.Errorf("matched rival must be independently trained under the same rules")
	}
	g := ref.Status.History[a.RivalIteration-1]
	rival := g.Policy.GetModel()
	if g.Iteration != a.RivalIteration || rival.GetHead() != "policy" || rival.GetId() != a.RivalSHA {
		return nil, fmt.Errorf("matched rival checkpoint failed its generation or SHA pin")
	}
	objects, err := verifyBenchModels(ctx, ref, []*wire.Model{rival})
	if err != nil {
		return nil, err
	}
	return &matchedArenaSource{rival, objects}, nil
}

func matchedArenaLineups(rival cfr.Agent) []cfr.Lineup {
	return []cfr.Lineup{
		{Name: "frozen Policy + pressure 3-max", Opponent: [2]cfr.Agent{rival, cfr.Heuristic("pressure")}},
		{Name: "push/fold + pressure 3-max", Opponent: [2]cfr.Agent{cfr.Heuristic("pushfold"), cfr.Heuristic("pressure")}},
		{Name: "frozen Policy HU", Opponent: [2]cfr.Agent{rival}, HeadsUp: true},
		{Name: "tight HU", Opponent: [2]cfr.Agent{cfr.Heuristic("tight")}, HeadsUp: true},
	}
}

func summarizeMatchedLineup(lineup cfr.Lineup, rows [][3]int) (MatchedArenaLineup, error) {
	slots := 3
	if lineup.HeadsUp {
		slots = 2
	}
	if len(rows) < 2 {
		return MatchedArenaLineup{}, fmt.Errorf("matched arena needs at least two blocks")
	}
	out := MatchedArenaLineup{Name: lineup.Name, HeadsUp: lineup.HeadsUp, Games: slots * len(rows), WinnerBySeat: rows}
	var sum, squares float64
	for _, block := range rows {
		wins := 0
		for seat, winner := range block {
			if seat >= slots {
				if winner != -1 {
					return out, fmt.Errorf("extra HU rotation")
				}
			} else if winner < 0 || winner >= slots {
				return out, fmt.Errorf("invalid matched arena winner")
			} else if winner == seat {
				wins++
			}
		}
		x := float64(wins) * 100 / float64(slots)
		sum += x
		squares += x * x
	}
	n := float64(len(rows))
	out.WinPct = sum / n
	half := 1.96 * math.Sqrt(max(0, squares-sum*sum/n)/(n-1)/n)
	out.Interval = [2]float64{max(0, out.WinPct-half), min(100, out.WinPct+half)}
	return out, nil
}

func (r *run) runMatchedArena(ctx context.Context, it int, pop *PopulationReport) error {
	a := r.options.MatchedArena
	warm := r.options.MatchedWarmStart
	report := &MatchedArenaReport{Protocol: matchedArenaProtocol, Iteration: it, Arm: r.options.MatchedHandLeaf,
		Rival: a.RivalSHA, Seed: poker.Seed(a.Seed, 954, uint64(it)), Blocks: r.options.EvalSeeds}
	multiplier := 1
	if warm != nil {
		report.BaselineRun, report.BaselineGeneration = warm.Run, warm.Generation
		multiplier = 2
	}
	b := neural.NewBatcher(ctx, auditBatchConfig(), r.hub.Infer)
	defer b.Close()
	lineups := matchedArenaLineups(cfr.Network(b, r.matchedArena.rival))
	counts := &cfr.Counters{}
	r.monitor.Stage(it, "matched-arena", "Независимая арена · парные блоки", "seed blocks", multiplier*len(pop.Candidates)*len(lineups)*report.Blocks, counts)
	for i, c := range pop.Candidates {
		m := c.Member
		line := MatchedArenaLine{Lineage: m.Lineage, Policy: m.Policy.GetModel().GetId()}
		var baseline *wire.Model
		if warm != nil {
			baseline = warm.Lines[i].Policy
			line.BaselinePolicy = baseline.GetId()
		}
		for _, lineup := range lineups {
			rows, err := cfr.ArenaOutcomes(ctx, r.rules, report.Seed, report.Blocks, a.Workers, counts,
				cfr.Network(b, m.Policy.GetModel()), lineup)
			if err != nil {
				return err
			}
			out, err := summarizeMatchedLineup(lineup, rows)
			if err != nil {
				return err
			}
			if baseline != nil {
				baseRows, err := cfr.ArenaOutcomes(ctx, r.rules, report.Seed, report.Blocks, a.Workers, counts,
					cfr.Network(b, baseline), lineup)
				if err != nil {
					return err
				}
				score, err := matchedPair(lineup, rows, baseRows)
				if err != nil {
					return err
				}
				out.BaselineWinnerBySeat, out.Paired = baseRows, &score
			}
			line.Lineups = append(line.Lineups, out)
		}
		report.Lines = append(report.Lines, line)
		log.Printf("matched arena G%d %s: %d lineups, %d shared seed blocks", it, m.Lineage, len(line.Lineups), report.Blocks)
	}
	if warm != nil {
		scores, err := matchedPairedByMode(report)
		if err != nil {
			return err
		}
		report.Paired = scores
	}
	pop.MatchedArena = report
	return nil
}

func validMatchedArena(o Options, it int, pop *PopulationReport) bool {
	report := pop.MatchedArena
	a := o.MatchedArena
	if a == nil || !fixedMilestone(it) {
		return report == nil
	}
	if report == nil || report.Protocol != matchedArenaProtocol || report.Iteration != it ||
		report.Arm != o.MatchedHandLeaf || report.Rival != a.RivalSHA || report.Seed != poker.Seed(a.Seed, 954, uint64(it)) ||
		report.Blocks != o.EvalSeeds || len(report.Lines) != len(pop.Candidates) {
		return false
	}
	warm := o.MatchedWarmStart
	if warm == nil && (report.BaselineRun != "" || report.BaselineGeneration != 0 || len(report.Paired) != 0) ||
		warm != nil && (report.BaselineRun != warm.Run || report.BaselineGeneration != warm.Generation) {
		return false
	}
	lineups := matchedArenaLineups(nil)
	for i, got := range report.Lines {
		c := pop.Candidates[i]
		if c == nil || c.Member == nil || got.Lineage != c.Member.Lineage ||
			got.Policy != c.Member.Policy.GetModel().GetId() || len(got.Lineups) != len(lineups) {
			return false
		}
		if warm == nil && got.BaselinePolicy != "" || warm != nil && got.BaselinePolicy != warm.Lines[i].Policy.GetId() {
			return false
		}
		for j, l := range got.Lineups {
			calc, err := summarizeMatchedLineup(lineups[j], l.WinnerBySeat)
			if err != nil || len(l.WinnerBySeat) != report.Blocks || l.Name != calc.Name || l.HeadsUp != calc.HeadsUp ||
				l.Games != calc.Games || l.WinPct != calc.WinPct || l.Interval != calc.Interval {
				return false
			}
			if warm == nil {
				if len(l.BaselineWinnerBySeat) != 0 || l.Paired != nil {
					return false
				}
			} else {
				score, err := matchedPair(lineups[j], l.WinnerBySeat, l.BaselineWinnerBySeat)
				if err != nil || l.Paired == nil || !reflect.DeepEqual(score, *l.Paired) {
					return false
				}
			}
		}
	}
	if warm != nil {
		pairs, err := matchedPairedByMode(report)
		return err == nil && reflect.DeepEqual(pairs, report.Paired)
	}
	return true
}

func matchedPair(l cfr.Lineup, rows, base [][3]int) (cfr.Score, error) {
	if _, err := summarizeMatchedLineup(l, base); err != nil {
		return cfr.Score{}, err
	}
	return cfr.CompareArenaOutcomes(l.Name, l.HeadsUp, [][][3]int{rows}, [][][3]int{base})
}

func matchedPairedByMode(report *MatchedArenaReport) ([]cfr.Score, error) {
	var out []cfr.Score
	for mode, name := range []string{"whole cohort 3-max", "whole cohort HU"} {
		hu := mode == 1
		var rows, base [][][3]int
		for _, line := range report.Lines {
			for _, l := range line.Lineups {
				if l.HeadsUp == hu {
					rows, base = append(rows, l.WinnerBySeat), append(base, l.BaselineWinnerBySeat)
				}
			}
		}
		s, err := cfr.CompareArenaOutcomes(name, hu, rows, base)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}
