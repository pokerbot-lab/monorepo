package lab

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestLeagueOpponentDrawsUseReplacementAndPreserveFocalSeat(t *testing.T) {
	l := leagueRoster{
		members: []LeagueMember{{Iteration: 7, Model: &wire.Model{Id: "a"}},
			{Iteration: 3, Model: &wire.Model{Id: "b"}}},
		currentShare: 0.25,
	}
	current := &wire.Model{Id: "current"}
	draw := func(focalShift int) []LeagueDraw {
		var counts leagueDraws
		for i := range 4096 {
			focal := (i + focalShift) % poker.Seats
			table := l.table(uint64(i), focal, current, &counts)
			if table[focal] != current {
				t.Fatal("learner replaced with an archived opponent")
			}
		}
		return l.summarize(&counts)
	}
	rows := draw(0)
	if !reflect.DeepEqual(rows, draw(1)) {
		t.Fatal("opponent selection changed when the focal seat rotated")
	}
	var roots uint64
	var seen = make(map[[2]int]bool)
	for _, row := range rows {
		roots += row.Roots
		seen[row.Opponents] = true
	}
	if roots != 4096 || len(seen) != 6 || !seen[[2]int{0, 0}] || !seen[[2]int{7, 7}] || !seen[[2]int{3, 7}] {
		t.Fatalf("missing valid draws: %v", rows)
	}
	l.currentShare = 1
	if got := draw(0); len(got) != 1 || got[0] != (LeagueDraw{[2]int{0, 0}, 4096}) {
		t.Fatalf("self-play share not honored: %v", got)
	}
}

func TestLeagueArchiveKeepsIncumbentLatestAndStableRank(t *testing.T) {
	state := LeagueRegistry{Capacity: 3}
	incumbent := "policy-1"
	for i := 1; i <= 14; i++ {
		worst := float64(i)
		if i == 14 {
			worst = 0
		}
		member := LeagueMember{Iteration: i, Model: &wire.Model{Id: fmt.Sprintf("policy-%d", i)}, WorstWin: worst}
		old := state
		oldActive, oldTop := slices.Clone(state.Active), slices.Clone(state.Top)
		state = state.next(member, incumbent)
		if !reflect.DeepEqual(old.Active, oldActive) || !reflect.DeepEqual(old.Top, oldTop) {
			t.Fatal("publishing a generation mutated a past report")
		}
	}
	if len(state.Active) != 3 || state.Active[0].Iteration != 1 || state.Active[1].Iteration != 14 || state.Active[2].Iteration != 13 {
		t.Fatalf("expected protected incumbent, exploration slot and best remaining anchor score: %v", state.Active)
	}
	if len(state.Top) != archiveSize || state.Top[0].Iteration != 13 || state.Top[9].Iteration != 4 || state.IncumbentID != incumbent {
		t.Fatalf("unexpected ranked archive: %+v", state)
	}
}

func TestArchiveRanksAbsoluteAnchorScoresNotCurrentIncumbent(t *testing.T) {
	s := []cfr.Score{
		{WinPct: 35, BaseWinPct: 99, DeltaPct: -64},
		{WinPct: 25, BaseWinPct: 0, DeltaPct: 25},
		{HeadsUp: true, WinPct: 5},
	}
	got, err := leagueMember(1, &wire.Model{Id: "model"}, s)
	if err != nil || got.WorstWin != 25 || got.MeanWin != 30 {
		t.Fatalf("wrong archive score: %+v, %v", got, err)
	}
}
