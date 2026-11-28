package lab

import (
	"fmt"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

func warmFixtureOptions() Options {
	o := Options{PopulationSize: 5, MatchedHandLeaf: cfr.MatchedRollout,
		MatchedArena:            &MatchedArenaOptions{RivalSHA: "fixture", Seed: 619},
		MatchedWarmStart:        &MatchedWarmStart{Run: "run-123", Generation: 8},
		PopulationAveragePolicy: true, EvalSeeds: 2}
	for i := range 5 {
		makeHead := func(head string, key int, clock, stable bool, profile string) *wire.Model {
			return &wire.Model{Id: fmt.Sprintf("%064x", i*3+key), Path: fmt.Sprintf("s3://fixture/line-%02d-%s", i, head),
				Head: head, ExactBlindClock: clock, StableAdvantageInference: stable, ProfileId: profile}
		}
		o.MatchedWarmStart.Lines = append(o.MatchedWarmStart.Lines, MatchedWarmLine{
			Lineage: fmt.Sprintf("line-%02d", i), Advantage: makeHead("advantage", 1, true, true, ""),
			Policy: makeHead("policy", 2, true, false, ""), Value: makeHead("value", 3, false, false, "value-profile"),
		})
	}
	return o
}

func TestWarmFoundersTransferOnlySameLineageWeights(t *testing.T) {
	o := warmFixtureOptions()
	if err := o.validatePinnedWarmStart(); err != nil {
		t.Fatal(err)
	}
	for i, p := range o.cohortFounders() {
		src := o.MatchedWarmStart.Lines[i]
		if p.Lineage != src.Lineage || p.Advantage.GetModel() != src.Advantage || p.Policy.GetModel() != src.Policy ||
			memberValue(p) != src.Value || len(p.Replay) != 0 || len(p.Strategy) != 0 || len(p.Stages) != 0 ||
			!o.hasCohortParent(1) {
			t.Fatalf("warm founder transferred data or changed owner: %+v", p)
		}
	}
	newAdv := &wire.Model{Id: "new"}
	teachers := o.cohortTeachers(nil, 0, newAdv)
	if len(teachers) != 1 || teachers[0].model != newAdv || teachers[0].weight != 1 {
		t.Fatal("warm-start Advantage became a historical Strategy teacher")
	}
	warmVersion := recoveryVersionFor(o)
	o.MatchedWarmStart.Lines[0].Policy = o.MatchedWarmStart.Lines[0].Advantage
	if err := o.validatePinnedWarmStart(); err == nil {
		t.Fatal("wrong head was accepted in the frozen source")
	}
	o.MatchedWarmStart = nil
	if recoveryVersionFor(o) == warmVersion || o.hasCohortParent(1) {
		t.Fatal("warm mode is not isolated from from-scratch rollout")
	}
}

func TestWarmArenaPinsBaselineAndRecomputesPairedContrasts(t *testing.T) {
	o := warmFixtureOptions()
	p := &PopulationReport{}
	a := &MatchedArenaReport{Protocol: matchedArenaProtocol, Iteration: 2, Arm: o.MatchedHandLeaf,
		Seed: poker.Seed(o.MatchedArena.Seed, 954, 2), Rival: o.MatchedArena.RivalSHA, Blocks: 2,
		BaselineRun: o.MatchedWarmStart.Run, BaselineGeneration: o.MatchedWarmStart.Generation}
	for i, src := range o.MatchedWarmStart.Lines {
		policy := &wire.Model{Id: fmt.Sprint(i)}
		p.Candidates = append(p.Candidates, &PopulationCandidate{Member: &PopulationMember{
			Lineage: src.Lineage, Policy: &wire.Trained{Model: policy},
		}})
		l := MatchedArenaLine{Lineage: src.Lineage, Policy: policy.Id, BaselinePolicy: src.Policy.Id}
		for _, lineup := range matchedArenaLineups(nil) {
			rows := [][3]int{{0, 1, 2}, {1, 0, 0}}
			base := [][3]int{{1, 0, 0}, {1, 0, 0}}
			if lineup.HeadsUp {
				rows[0][2], rows[1][2], base[0][2], base[1][2] = -1, -1, -1, -1
			}
			out, err := summarizeMatchedLineup(lineup, rows)
			if err != nil {
				t.Fatal(err)
			}
			score, err := matchedPair(lineup, rows, base)
			if err != nil {
				t.Fatal(err)
			}
			out.BaselineWinnerBySeat, out.Paired = base, &score
			l.Lineups = append(l.Lineups, out)
		}
		a.Lines = append(a.Lines, l)
	}
	scores, err := matchedPairedByMode(a)
	if err != nil || len(scores) != 2 || scores[0].DeltaPct != 50 || scores[1].DeltaPct != 50 {
		t.Fatalf("invalid seed-block pairing: %v %v", scores, err)
	}
	a.Paired, p.MatchedArena = scores, a
	if !validMatchedArena(o, 2, p) {
		t.Fatal("valid warm arena receipt rejected")
	}
	a.Lines[0].BaselinePolicy = o.MatchedWarmStart.Lines[1].Policy.Id
	if validMatchedArena(o, 2, p) {
		t.Fatal("borrowed baseline passed the check")
	}
}
