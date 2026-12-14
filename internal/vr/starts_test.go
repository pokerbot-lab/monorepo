package vr

import (
	"errors"
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestPoolSelectionIsDeterministicAndBalancesLiveSeats(t *testing.T) {
	rules := testRules(t)
	boundaries := []poker.HandBoundary{
		{Hand: 1, Button: 2, Stacks: [3]int{500, 500, 500}},
		{Hand: 3, Button: 1, Clock: 50, Stacks: [3]int{20, 750, 730}},
		{Hand: 5, Button: 2, Clock: 90, Stacks: [3]int{0, 700, 800}},
	}
	build := func() []ScheduledStart {
		p, err := NewStartPool(rules, 17, 2, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range boundaries {
			if err := p.Add(b); err != nil {
				t.Fatal(err)
			}
		}
		out, err := p.Schedule(10000, 500, 54321)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	a, b := build(), build()
	if !reflect.DeepEqual(a, b) {
		t.Fatal("same sources and seed produced different schedules")
	}
	var selected [startClasses]int
	var seats [poker.Seats + 1][poker.Seats]int
	for _, row := range a {
		s := row.Boundary
		if !s.Valid(rules, row.Traverser) {
			t.Fatalf("scheduled an absent traverser: %+v", row)
		}
		selected[row.Class]++
		for j := range s.Active() {
			if row.Traverser == buttonRelativeLive(s, j) {
				seats[s.Active()][j]++
			}
		}
	}
	if selected[Natural] != 9500 || selected[Short]+selected[Deep]+selected[InheritedHU] != 500 ||
		selected[Short] == 0 || selected[Deep] == 0 || selected[InheritedHU] == 0 {
		t.Fatalf("wrong natural/protected mix: %v", selected)
	}
	for n := 2; n <= 3; n++ {
		row := seats[n]
		lo, hi := row[0], row[0]
		for _, k := range row[1:n] {
			lo, hi = min(lo, k), max(hi, k)
		}
		if hi-lo > 1 {
			t.Fatalf("unbalanced live positions (%d seats): %v", n, row)
		}
	}
}

func TestPoolDoesNotInventProtectedStarts(t *testing.T) {
	rules := testRules(t)
	p, err := NewStartPool(rules, 283, 16, 8)
	if err != nil {
		t.Fatal(err)
	}
	opening := poker.HandBoundary{Hand: 1, Button: 2, Stacks: [3]int{500, 500, 500}}
	if err := p.Add(opening); err != nil {
		t.Fatal(err)
	}
	rows, err := p.Schedule(100, 5, 921)
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range rows {
		if row.Class != Natural || row.Boundary != opening {
			t.Fatal("missing protected classes produced an artificial start")
		}
	}
	var backfills int
	for _, row := range rows {
		if row.Requested != row.Class {
			backfills++
		}
	}
	if backfills != 5 {
		t.Fatalf("did not account for all protected backfills: %d", backfills)
	}
}

func TestLeagueScheduleSealsExactQuotasWithoutChangingLiveRosters(t *testing.T) {
	rules := testRules(t)
	p, err := NewStartPool(rules, 17, 16, 16)
	if err != nil {
		t.Fatal(err)
	}
	openings := []sourceOpening{
		{poker.HandBoundary{Hand: 1, Button: 2, Stacks: [3]int{500, 500, 500}}, Roster{1, 2, 3}, [poker.Seats]uint8{}},
		{poker.HandBoundary{Hand: 2, Button: 0, Clock: 24, Stacks: [3]int{20, 750, 730}}, Roster{2, 1, 5}, [poker.Seats]uint8{}},
		{poker.HandBoundary{Hand: 5, Button: 1, Clock: 140, Stacks: [3]int{0, 800, 700}}, Roster{1, 3, 2}, [poker.Seats]uint8{}},
		{poker.HandBoundary{Hand: 32, Button: 0, Clock: 4800, Stacks: [3]int{5, 0, 1495}}, Roster{4, 2, 1}, [poker.Seats]uint8{}},
	}
	want := make(map[poker.HandBoundary]Roster)
	for _, row := range openings {
		if err := p.add(row.boundary, row.roster); err != nil {
			t.Fatal(err)
		}
		for i, chips := range row.boundary.Stacks {
			if chips == 0 {
				row.roster[i] = 0
			}
		}
		want[row.boundary] = row.roster
	}
	a, err := p.ScheduleLeague(80_000, 4_000, 89112)
	if err != nil {
		t.Fatal(err)
	}
	b, err := p.ScheduleLeague(80_000, 4_000, 89112)
	if err != nil || len(a) != 240_000 || !reflect.DeepEqual(a, b) {
		t.Fatalf("league start schedule must be deterministic and cover the full budget: %d / %v", len(a), err)
	}
	var requests [poker.Seats][startClasses]int
	var backfills [poker.Seats]int
	for _, row := range a {
		if !row.Boundary.Valid(rules, row.Traverser) || !row.validRoster() || want[row.Boundary] != row.Roster {
			t.Fatalf("start changed its public state or eligible roster: %+v", row)
		}
		learner := row.Roster[row.Traverser] - 1
		requests[learner][row.Requested]++
		if row.Requested != row.Class {
			if row.Class != Natural || learner != 2 || row.Requested == InheritedHU {
				t.Fatalf("unexpected protected fallback %+v", row)
			}
			backfills[learner]++
		}
	}
	for i, counts := range requests {
		if counts[Natural] != 76_000 || counts[Short]+counts[Deep]+counts[InheritedHU] != 4_000 {
			t.Fatalf("A%d requested %v", i+1, counts)
		}
		for _, n := range counts[Short:] {
			if n < 1333 || n > 1334 {
				t.Fatalf("A%d protected classes imbalanced: %v", i+1, counts)
			}
		}
	}
	if backfills[2] != requests[2][Short]+requests[2][Deep] {
		t.Fatalf("unavailable A3 classes were not counted as natural backfills: %v", backfills)
	}
}

func TestSourceCollectsPublicHandsWithoutPartialTournament(t *testing.T) {
	rules := testRules(t)
	a, err := CollectTournament(t.Context(), rules, 9138, 1024, 16384, alwaysCall)
	if err != nil {
		t.Fatal(err)
	}
	b, err := CollectTournament(t.Context(), rules, 9138, 1024, 16384, alwaysCall)
	if err != nil || !reflect.DeepEqual(a, b) || len(a) < 2 {
		t.Fatalf("source tournament should be reproducible: %v", err)
	}
	for i, row := range a {
		if row.Hand != i+1 || !row.Valid(rules, row.Button) {
			t.Fatalf("non-public or skipped start: %+v", row)
		}
	}
	out, err := CollectTournament(t.Context(), rules, 9138, 1, 16384, alwaysCall)
	if out != nil || !errors.Is(err, ErrTournamentLimit) {
		t.Fatalf("guard retained an incomplete source: %v, %v", out, err)
	}
}
