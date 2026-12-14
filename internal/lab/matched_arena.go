package lab

import (
	"context"
	"fmt"
	"log"
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/objectstore"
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
	Protocol  string             `json:"protocol"`
	Iteration int                `json:"iteration"`
	Arm       string             `json:"arm"`
	Rival     string             `json:"rival_sha256"`
	Seed      uint64             `json:"seed"` // Actual seed after separating the generation.
	Blocks    int                `json:"seed_blocks"`
	Lines     []MatchedArenaLine `json:"lines"`
}

type MatchedArenaLine struct {
	Lineage string               `json:"lineage"`
	Policy  string               `json:"policy_sha256"`
	Lineups []MatchedArenaLineup `json:"lineups"`
}

type MatchedArenaLineup struct {
	Name         string     `json:"lineup"`
	HeadsUp      bool       `json:"heads_up"`
	Games        int        `json:"games"`
	WinPct       float64    `json:"win_pct"`
	Interval     [2]float64 `json:"win_pct_ci95"`
	WinnerBySeat [][3]int   `json:"winner_by_block_and_hero_seat"`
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
	report := &MatchedArenaReport{Protocol: matchedArenaProtocol, Iteration: it, Arm: r.options.MatchedHandLeaf,
		Rival: a.RivalSHA, Seed: poker.Seed(a.Seed, 954, uint64(it)), Blocks: r.options.EvalSeeds}
	b := neural.NewBatcher(ctx, auditBatchConfig(), r.hub.Infer)
	defer b.Close()
	lineups := matchedArenaLineups(cfr.Network(b, r.matchedArena.rival))
	counts := &cfr.Counters{}
	r.monitor.Stage(it, "matched-arena", "Независимая арена · парные блоки", "seed blocks", len(pop.Candidates)*len(lineups)*report.Blocks, counts)
	for _, c := range pop.Candidates {
		m := c.Member
		model := m.playModel()
		line := MatchedArenaLine{Lineage: m.Lineage, Policy: model.GetId()}
		for _, lineup := range lineups {
			rows, err := cfr.ArenaOutcomes(ctx, r.rules, report.Seed, report.Blocks, a.Workers, counts,
				cfr.Network(b, model), lineup)
			if err != nil {
				return err
			}
			out, err := summarizeMatchedLineup(lineup, rows)
			if err != nil {
				return err
			}
			line.Lineups = append(line.Lineups, out)
		}
		report.Lines = append(report.Lines, line)
		log.Printf("matched arena G%d %s: %d lineups, %d shared seed blocks", it, m.Lineage, len(line.Lineups), report.Blocks)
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
	lineups := matchedArenaLineups(nil)
	for i, got := range report.Lines {
		c := pop.Candidates[i]
		if c == nil || c.Member == nil || got.Lineage != c.Member.Lineage ||
			got.Policy != c.Member.playModel().GetId() || len(got.Lineups) != len(lineups) {
			return false
		}
		for j, l := range got.Lineups {
			calc, err := summarizeMatchedLineup(lineups[j], l.WinnerBySeat)
			if err != nil || len(l.WinnerBySeat) != report.Blocks || l.Name != calc.Name || l.HeadsUp != calc.HeadsUp ||
				l.Games != calc.Games || l.WinPct != calc.WinPct || l.Interval != calc.Interval {
				return false
			}
		}
	}
	return true
}
