package lab

import (
	"reflect"
	"slices"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestPopulationTablesPinFocalVersionAndSampleAllPairs(t *testing.T) {
	var slots []*wire.Model
	for i := range 5 {
		slots = append(slots, &wire.Model{Id: memberID(1, string(rune('a'+i))), Head: "policy"})
	}
	hero := &wire.Model{Id: "hero", Head: "advantage"}
	draws := populationDrawCounts(863, 4, 2, 9000, slots)
	var count int
	for _, v := range draws {
		if v[2] < 200 || v[2] > 525 {
			t.Fatalf("missing or implausibly skewed ordered opponent pair: %v", v)
		}
		count += v[2]
	}
	if count != 9000 {
		t.Fatalf("lost roots: %d", count)
	}
	for i := range 120 {
		a, x := populationRoot(863, 850, 4, 2, i, hero, slots)
		b, y := populationRoot(863, 850, 4, 2, i, nil, slots)
		if x != y || a.seed != b.seed || a.seat != i%poker.Seats || a.table[a.seat] != hero ||
			a.table[(a.seat+1)%poker.Seats] != slots[x[0]] || a.table[(a.seat+2)%poker.Seats] != slots[x[1]] {
			t.Fatalf("candidate choice or scheduler changed a frozen table: %+v %v", a, x)
		}
	}
}

func TestPopulationSelectionKeepsFailedChildrenOutAndUsesUniqueWeights(t *testing.T) {
	member := func(id string) *PopulationMember {
		return &PopulationMember{ID: id,
			Policy:    &wire.Trained{Model: &wire.Model{Id: id + "-policy", Head: "policy"}},
			Advantage: &wire.Trained{Model: &wire.Model{Id: id + "-advantage", Head: "advantage"}},
			Replay:    []PopulationReplay{{Generation: 1, Rows: 1, Shards: []string{id}}},
		}
	}
	pool := []*PopulationMember{member("elite"), member("reserve")}
	candidate, rejected := member("new"), member("failed-child")
	r := &PopulationReport{Input: populationIDs(pool), Next: []string{"elite", "new"}, Champion: "new",
		Candidates: []*PopulationCandidate{{Member: candidate}}, Births: []PopulationBirth{{Member: rejected}}}
	next, champion, err := r.resolve(pool)
	if err != nil || champion != candidate || !reflect.DeepEqual(next, []*PopulationMember{pool[0], candidate}) {
		t.Fatalf("unexpected resolution: %v %v %v", next, champion, err)
	}
	r.Next[1] = "failed-child"
	if _, _, err := r.resolve(pool); err == nil {
		t.Fatal("rejected child leaked into the next generation")
	}
	r.Next[1] = "new"
	candidate.Policy = pool[0].Policy
	if _, _, err := r.resolve(pool); err == nil {
		t.Fatal("duplicate Policy bytes occupied two population slots")
	}
}

func TestPopulationRankingAndChampionGateDiffer(t *testing.T) {
	candidate := func(id string, delta, lo, hi float64) *PopulationCandidate {
		return &PopulationCandidate{Member: &PopulationMember{ID: id},
			Results: []cfr.Score{{Seeds: 1024, DeltaPct: delta, IntervalPct: &[2]float64{lo, hi}}}}
	}
	a, b, c := candidate("clear-gain", 2, 1, 3), candidate("uncertain", 2, -1, 5), candidate("clear-loss", -4, -4.5, -3.5)
	if !populationAdmit(a.Results) || !populationAdmit(b.Results) || populationAdmit(c.Results) {
		t.Fatal("incorrect candidate admission")
	}
	if !populationPromote(a.Results) || populationPromote(b.Results) || populationPromote(c.Results) {
		t.Fatal("inconclusive result displaced the champion")
	}
	if got := rankPopulation([]*PopulationCandidate{c, b, a}); !slices.Equal(got, []*PopulationCandidate{a, b, c}) {
		t.Fatalf("nondeterministic population ranking: %v", got)
	}
}

func TestBreedingSelectionCannotDisplaceIncumbentOnOneBadLineup(t *testing.T) {
	row := func(pp, lo, hi float64) cfr.Score {
		return cfr.Score{Seeds: 1024, DeltaPct: pp, IntervalPct: &[2]float64{lo, hi}}
	}
	inc := BreedingDevelopment{"incumbent", []cfr.Score{row(0, 0, 0), row(0, 0, 0)}}
	unsafe := BreedingDevelopment{"higher_average", []cfr.Score{row(9, 7, 11), row(-2, -3, -1)}}
	adequate := BreedingDevelopment{"reliable", []cfr.Score{row(2, 1, 3), row(2, 1, 3)}}
	if got := chooseBreedingWinner(inc.Member, []BreedingDevelopment{inc, unsafe}); got != inc.Member {
		t.Fatalf("unsafe newborn replaced incumbent: %s", got)
	}
	if got := chooseBreedingWinner(inc.Member, []BreedingDevelopment{inc, unsafe, adequate}); got != adequate.Member {
		t.Fatalf("failed to admit a reliably better newborn: %s", got)
	}
}

func TestSoloTeacherFallbackUsesTheActualActiveParent(t *testing.T) {
	parent := &wire.Model{Id: "active-before-rejected-fit", Head: "advantage"}
	m := &PopulationMember{LabelTeacher: parent, Advantage: &wire.Trained{Model: &wire.Model{Id: "rejected-fit"}}}
	next := &wire.Model{Id: "new-advantage", Head: "advantage"}
	s := func(lo float64) []cfr.Score {
		return []cfr.Score{{Seeds: 512, IntervalPct: &[2]float64{lo, 4}}}
	}
	if populationTrainingModel(m) != parent || len(populationTeacherPlan(m.activeAdvantage(), next)) != 2 {
		t.Fatal("freshly fitted but rejected checkpoint displaced the active teacher")
	}
	if selectPopulationTeacher(m.activeAdvantage(), next, s(-1)) != parent {
		t.Fatal("unsupported proposal displaced the active teacher")
	}
	if selectPopulationTeacher(m.activeAdvantage(), next, s(1)) != next {
		t.Fatal("validated proposal was not selected")
	}
}
