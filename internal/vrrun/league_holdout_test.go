package vrrun

import (
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/vr"
)

func TestHoldoutSelectsBeforeSeeingAnyPlayout(t *testing.T) {
	var schedule []vr.ScheduledStart
	for i := range 300 {
		schedule = append(schedule, vr.ScheduledStart{Start: vr.Start{
			Boundary: poker.HandBoundary{Hand: i + 1}, Traverser: i % 3, Roster: vr.Roster{1, 2, 3},
		}})
	}
	a, err := holdoutStarts(schedule, 25, 551)
	if err != nil {
		t.Fatal(err)
	}
	b, err := holdoutStarts(schedule, 25, 551)
	if err != nil || len(a) != 75 || !reflect.DeepEqual(a, b) {
		t.Fatalf("unstable holdout sample: %d / %v", len(a), err)
	}
	last := 0
	var counts [3]int
	for _, row := range a {
		if row.Boundary.Hand <= last || row != schedule[row.Boundary.Hand-1] {
			t.Fatalf("holdout inserted, changed or reordered a start: %+v", row)
		}
		last = row.Boundary.Hand
		counts[row.Traverser]++
	}
	if counts != [3]int{25, 25, 25} {
		t.Fatalf("wrong holdout quotas: %v", counts)
	}
}
