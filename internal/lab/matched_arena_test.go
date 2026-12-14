package lab

import (
	"math"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestMatchedArenaRecordsSameRotationsAsPairedArena(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, lineup := range matchedArenaLineups(cfr.Random) {
		rows, err := cfr.ArenaOutcomes(t.Context(), rules, 31, 32, 1, &cfr.Counters{}, cfr.Random, lineup)
		if err != nil {
			t.Fatal(err)
		}
		many, err := cfr.ArenaOutcomes(t.Context(), rules, 31, 32, 4, &cfr.Counters{}, cfr.Random, lineup)
		if err != nil || !reflect.DeepEqual(rows, many) {
			t.Fatalf("raw arena changed with worker count: %v", err)
		}
		report, err := summarizeMatchedLineup(lineup, rows)
		if err != nil {
			t.Fatal(err)
		}
		pair, err := cfr.EvaluatePairedArena(t.Context(), rules, 31, 32, 4, &cfr.Counters{}, cfr.Random, cfr.Random, lineup)
		if err != nil || math.Abs(pair.Score().WinPct-report.WinPct) > 1e-10 {
			t.Fatalf("raw rotations differ from paired arena: %v", err)
		}
	}
}

func TestMatchedArenaIsRequiredOnlyAtPinnedMilestones(t *testing.T) {
	o := Options{MatchedHandLeaf: cfr.MatchedChip, EvalSeeds: 2,
		MatchedArena: &MatchedArenaOptions{RivalSHA: "fixture", Seed: 6}}
	member := &PopulationMember{Lineage: "line-00", Policy: &wire.Trained{Model: &wire.Model{Id: "candidate"}}}
	p := &PopulationReport{Candidates: []*PopulationCandidate{{Member: member}}}
	if validMatchedArena(o, 2, p) || !validMatchedArena(o, 1, p) {
		t.Fatal("milestone receipt was not enforced")
	}
	l := MatchedArenaLine{Lineage: member.Lineage, Policy: "candidate"}
	for _, lineup := range matchedArenaLineups(nil) {
		rows := [][3]int{{0, 0, 0}, {0, 0, 0}}
		if lineup.HeadsUp {
			rows[0][2], rows[1][2] = -1, -1
		}
		report, err := summarizeMatchedLineup(lineup, rows)
		if err != nil {
			t.Fatal(err)
		}
		l.Lineups = append(l.Lineups, report)
	}
	p.MatchedArena = &MatchedArenaReport{Protocol: matchedArenaProtocol, Iteration: 2, Arm: cfr.MatchedChip,
		Rival: "fixture", Seed: poker.Seed(6, 954, 2), Blocks: 2, Lines: []MatchedArenaLine{l}}
	if !validMatchedArena(o, 2, p) {
		t.Fatal("valid raw milestone report rejected")
	}
	p.MatchedArena.Lines[0].Lineups[2].WinnerBySeat[0][2] = 1
	if validMatchedArena(o, 2, p) {
		t.Fatal("accepted malformed HU rotation")
	}
}
