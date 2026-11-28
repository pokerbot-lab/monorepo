package lab

import (
	"crypto/sha256"
	"fmt"
	"path/filepath"
	"slices"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/ledger"
	"pokerlab/internal/wire"
)

func TestFixedPolicyAverageUsesOnlyOrderedVersionsOfItsSlot(t *testing.T) {
	var history []Generation
	for t := 1; t < 4; t++ {
		p := &PopulationReport{}
		for slot := range 2 {
			a := &wire.Model{Id: fmt.Sprintf("a-%d-%d", t, slot), Head: "advantage"}
			p.Candidates = append(p.Candidates, &PopulationCandidate{Member: &PopulationMember{Advantage: &wire.Trained{Model: a}}})
		}
		history = append(history, Generation{Iteration: t, Population: p})
	}
	current := &wire.Model{Id: "a-4-1", Head: "advantage"}
	a := describePopulationTeachers(fixedCohortTeachers(history, 1, current, true))
	if !slices.Equal(a, []FrozenTeacher{{"a-1-1", 1}, {"a-2-1", 2}, {"a-3-1", 3}, {"a-4-1", 4}}) {
		t.Fatalf("found a borrowed or unordered teacher: %v", a)
	}
	c := describePopulationTeachers(fixedCohortTeachers(history, 1, current, false))
	if !slices.Equal(c, []FrozenTeacher{{"a-4-1", 1}}) {
		t.Fatalf("changed the control teachers: %v", c)
	}
}

func TestFullTournamentRequiresItsOwnTraversalReceipt(t *testing.T) {
	o := Options{FullTournamentRegret: true, Roots: 2}
	s := DatasetStage{Roots: 2, Nodes: 20, Examples: 8,
		FullRegret: &cfr.FullRegretStats{ExamplesByHand: [3]uint64{5, 3, 0},
			MaxLabelHand: 2, DealtHands: 10, WinLeaves: 3, LossLeaves: 5}}
	if !s.validFixedRegret(o, 1) || s.validFixedRegret(Options{}, 1) {
		t.Fatal("full tournament receipt was not isolated from hand-targeted replay")
	}
	s.ContinuationLeaves = 1
	if s.validFixedRegret(o, 1) {
		t.Fatal("accepted a cutoff in a complete tournament")
	}
	s.ContinuationLeaves = 0
	s.FullRegret.ExamplesByHand[1]--
	if s.validFixedRegret(o, 1) || recoveryVersionFor(o) == recoveryVersionFor(Options{}) {
		t.Fatal("accepted inconsistent data or forgot to pin the recovery recipe")
	}
}

func TestNewFixedCohortDefaultsDoNotChangeLegacyOrResume(t *testing.T) {
	o := Options{PopulationFixedLines: true, PopulationSize: 5, Iterations: 8, PopulationValues: true,
		ValueRoots: 64, ValueValidationRoots: 16, Roots: 64, StrategyRoots: 64, DatasetMiB: 64, EvalSeeds: 16}
	old := o
	old.PopulationReplay = 8
	old.ApplyNewFixedCohortDefaults(map[string]bool{"full-tournament-regret": true})
	if old.FullTournamentRegret || old.guardedFullRegret() || old.PopulationReplay != 8 || old.validatePopulation() != nil {
		t.Fatal("explicit legacy selection did not keep its replay")
	}
	o.ApplyNewFixedCohortDefaults(nil)
	if o.FullTournamentRegret || o.guardedFullRegret() || !o.HandChipRegret || o.Roots != 2048 ||
		o.PopulationReplay != 2 || o.TraverseRootWorkers != 4 || !o.PopulationAveragePolicy ||
		o.validatePopulation() != nil || acceptableFullRegretAborts(o, 2, 8) || !acceptableFullRegretAborts(o, 1, 8) {
		t.Fatal("missing new recipe defaults or effective guard")
	}
}

func TestRetireOnlyCommittedRegretOutsideTheLatestWindow(t *testing.T) {
	dir := t.TempDir()
	o := Options{ExpireRegretPayloads: true}
	var history []Generation
	var spans []PopulationReplay
	for it := 1; it <= 4; it++ {
		id := memberID(it, "learner-00")
		path := filepath.Join(dir, fmt.Sprintf("%s-regret-%04d-00000-a0001.parquet", id, it))
		spans = append(spans, PopulationReplay{Generation: it, Rows: 100, Shards: []string{path}})
		g := Generation{Iteration: it, Population: &PopulationReport{Candidates: []*PopulationCandidate{
			{Member: &PopulationMember{ID: id, Replay: slices.Clone(spans[max(0, it-2):])}},
		}}}
		history = append(history, g)
	}
	expired, err := retiredRegretArtifacts(o, history, dir, nil)
	if err != nil || len(expired) != 2 ||
		!expired[filepath.Base(spans[0].Shards[0])] || !expired[filepath.Base(spans[1].Shards[0])] {
		t.Fatalf("incorrect retirement set: %v / %v", expired, err)
	}
	m := history[3].Population.Candidates[0].Member
	m.Replay[0] = spans[0]
	if _, err := retiredRegretArtifacts(o, history, dir, nil); err == nil {
		t.Fatal("would delete a path still referenced by the latest replay")
	}
}

func TestFixedCohortRejectsOtherSlotsAndUnorderedReplay(t *testing.T) {
	setup := runSetup{options: Options{
		PopulationSize: 2, Roots: 4, StrategyRoots: 4, ValueRoots: 2,
		ValueValidationRoots: 3, ShardSize: 2, Reservoir: 12,
	}, artifacts: map[string]ledger.Artifact{}}
	artifact := func(name string) ledger.Artifact {
		a := ledger.Artifact{Name: name, Digest: fmt.Sprintf("%x", sha256.Sum256([]byte(name)))}
		setup.artifacts[name] = a
		return a
	}
	pool := fixedFounders(setup.options.PopulationSize)
	roster := populationPolicies(pool)
	p := &PopulationReport{FixedCohort: true, Input: populationIDs(pool)}
	for i, parent := range pool {
		m := &PopulationMember{ID: memberID(1, fmt.Sprintf("learner-%02d", i)),
			Lineage: parent.Lineage, Parents: []string{parent.ID}, Origin: "fit"}
		head := func(head, profile string, seen int64) *wire.Trained {
			a := artifact(m.ID + "-" + head + "-0001-a0001.pt")
			return &wire.Trained{Model: &wire.Model{Id: a.Digest, Head: head, ProfileId: profile, Path: a.Name},
				Examples: min(seen, 12), Seen: seen}
		}
		shards := func(kind string, count int) (paths []string) {
			for j := range count {
				paths = append(paths, artifact(fmt.Sprintf("%s-%s-0001-%05d-a0001.parquet", m.ID, kind, j)).Name)
			}
			return paths
		}
		m.Replay = []PopulationReplay{{1, 20, shards("regret", 2)}}
		m.Strategy, m.StrategyRows = shards("strategy", 2), 12
		m.Advantage, m.Policy = head("advantage", "", 20), head("policy", "", 12)
		profile, err := populationValueProfile(setup.rules, m.Policy.Model, roster)
		if err != nil {
			t.Fatal(err)
		}
		m.Value = &ValueReport{Checkpoint: head("value", profile, 7), ProfileID: profile, Shards: shards("value", 1),
			Validation: ValueValidation{Tournaments: 3}}
		m.Stages = []DatasetStage{
			{Kind: "regret", Roots: 4, Examples: 20, RegretHands: &RegretHandStats{[3]uint64{2, 1, 1}, [3]uint64{2, 0, 0}, [3]uint64{20, 0, 0}}},
			{Kind: "strategy", Roots: 4, Examples: 12}, {Kind: "value", Roots: 2, Examples: 7},
		}
		p.Next = append(p.Next, m.ID)
		p.Candidates = append(p.Candidates, &PopulationCandidate{Member: m,
			TableDraws: populationDrawCounts(setup.options.Seed, 1, i, 4, roster),
			Teachers:   []FrozenTeacher{{m.Advantage.Model.Id, 1}}})
	}
	g := Generation{Iteration: 1, Continuation: "rollout", Population: p}
	if err := setup.validateFixedCohort(g, filepath.Base); err != nil {
		t.Fatalf("valid cohort rejected: %v", err)
	}
	a, b := p.Candidates[0].Member, p.Candidates[1].Member
	a.Policy, b.Policy = b.Policy, a.Policy
	for _, m := range []*PopulationMember{a, b} {
		profile, _ := populationValueProfile(setup.rules, m.Policy.Model, roster)
		m.Value.ProfileID, m.Value.Checkpoint.Model.ProfileId = profile, profile
	}
	if err := setup.validateFixedCohort(g, filepath.Base); err == nil {
		t.Fatal("accepted a same-version Policy from a different line")
	}
	a.Policy, b.Policy = b.Policy, a.Policy
	if err := setup.validateFixedCohort(g, filepath.Base); err == nil {
		t.Fatal("accepted a different policy's self-consistent Value profile")
	}
	for _, m := range []*PopulationMember{a, b} {
		profile, _ := populationValueProfile(setup.rules, m.Policy.Model, roster)
		m.Value.ProfileID, m.Value.Checkpoint.Model.ProfileId = profile, profile
	}
	shards := a.Replay[0].Shards
	shards[0], shards[1] = shards[1], shards[0]
	if err := setup.validateFixedCohort(g, filepath.Base); err == nil {
		t.Fatal("accepted a change to regret shard order")
	}
}

func TestCohortStabilityDistinguishesReplicatedLabelsFromTies(t *testing.T) {
	row := cohortProbeRow{mask: 3}
	row.reference[0], row.reference[1] = .75, .25
	row.single[0], row.single[1] = 1, 1
	row.split[0][0], row.split[0][1] = 1, 0
	row.split[1][0], row.split[1][1] = .5, .5
	v := row.split[1]
	var g CohortStabilityGroup
	best, _ := probeUniqueBest(v, row.mask)
	g.add(row, v, best, 0, .125)
	g.finish()
	if g.Rows != 1 || g.Clear != 1 || g.SingleUnique != 0 || g.ModelAgrees != 0 ||
		g.Previous != 0 || g.SplitClear != 1 || g.SplitConfirms != 0 || g.GapMean != .25 ||
		g.SplitConfirmCI == nil || g.SameAsPrevCI != nil {
		t.Fatalf("counted a tie as confirmation or instead of a missing unique decision: %+v", g)
	}
}
