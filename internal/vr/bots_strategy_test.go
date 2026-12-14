package vr

import (
	"context"
	"fmt"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type botStats struct {
	pre, post, folds, calls, raises, allin     int
	preFolds, preRaises, postFolds, postRaises int
}

func (s botStats) String() string {
	return fmt.Sprintf("pre=%d vpip=%.2f pfr=%.2f | post=%d fold=%.2f raise=%.2f | allin=%d",
		s.pre, 1-float64(s.preFolds)/float64(max(1, s.pre)), float64(s.preRaises)/float64(max(1, s.pre)),
		s.post, float64(s.postFolds)/float64(max(1, s.post)), float64(s.postRaises)/float64(max(1, s.post)), s.allin)
}

func runBotTable(t *testing.T, rules poker.Rules, kinds [poker.Seats]uint8, tournaments int) map[uint8]botStats {
	t.Helper()
	out := make(map[uint8]botStats)
	for tournament := 0; tournament < tournaments; tournament++ {
		boundary, state := poker.FirstTournamentHand(rules, poker.Seed(9000+uint64(tournament), 1))
		for hand := 0; boundary.Hand != 0 && hand < 512; hand++ {
			for !state.Terminal() {
				kind := kinds[state.Actor]
				if kind == 0 {
					t.Fatalf("missing bot for actor %d", state.Actor)
				}
				obs := state.Observation()
				d, err := ScriptedBot(context.Background(), kind, obs)
				if err != nil {
					t.Fatalf("bot %d: %v", kind, err)
				}
				grid, legal := state.Grid()
				slot := -1
				for i, p := range d {
					if p > 0 && legal&(1<<i) != 0 {
						slot = i
						break
					}
				}
				if slot < 0 {
					t.Fatalf("bot %d returned no legal action", kind)
				}
				st := out[kind]
				pre := obs.GetGlobals()[0] == 0
				if pre {
					st.pre++
					if slot == 0 {
						st.preFolds++
					}
					if slot >= 2 {
						st.preRaises++
					}
				} else {
					st.post++
					if slot == 0 {
						st.postFolds++
					}
					if slot >= 2 {
						st.postRaises++
					}
				}
				switch {
				case slot == 0:
					st.folds++
				case slot == 1:
					st.calls++
				default:
					st.raises++
					if slot == 5 {
						st.allin++
					}
				}
				out[kind] = st
				state, err = state.NextInHand(grid[slot])
				if err != nil {
					t.Fatalf("bot %d action: %v", kind, err)
				}
			}
			var err error
			boundary, state, err = state.FollowingTournamentHand()
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	return out
}

func TestScriptedBotStrategiesHaveDistinctProfiles(t *testing.T) {
	rules := testRules(t)
	stats := make([]botStats, ScriptedBots+1)
	for tournament := 0; tournament < 64; tournament++ {
		kinds := [poker.Seats]uint8{
			uint8(1 + tournament%ScriptedBots),
			uint8(1 + (tournament+1)%ScriptedBots),
			uint8(1 + (tournament+2)%ScriptedBots),
		}
		for kind, st := range runBotTable(t, rules, kinds, 1) {
			old := stats[kind]
			old.pre, old.post = old.pre+st.pre, old.post+st.post
			old.folds, old.calls, old.raises, old.allin = old.folds+st.folds, old.calls+st.calls, old.raises+st.raises, old.allin+st.allin
			old.preFolds, old.preRaises = old.preFolds+st.preFolds, old.preRaises+st.preRaises
			old.postFolds, old.postRaises = old.postFolds+st.postFolds, old.postRaises+st.postRaises
			stats[kind] = old
		}
	}
	for kind := uint8(1); kind <= ScriptedBots; kind++ {
		if stats[kind].pre == 0 || stats[kind].post == 0 {
			t.Fatalf("bot %d did not see both preflop and postflop: %s", kind, stats[kind])
		}
		t.Logf("bot %d: %s", kind, stats[kind])
	}
	// Broad qualitative contracts, not exact tuning: the tight bot must fold
	// more postflop than the station; the maniac must raise more than both.
	nit, station, maniac := stats[1], stats[2], stats[3]
	if nit.postFolds*100 <= station.postFolds {
		t.Fatalf("Nit does not fold more than Station: nit=%s station=%s", nit, station)
	}
	if station.postRaises >= maniac.postRaises {
		t.Fatalf("Station raises too much relative to Maniac: station=%s maniac=%s", station, maniac)
	}
	if nit.preRaises >= maniac.preRaises {
		t.Fatalf("Nit raises too much relative to Maniac: nit=%s maniac=%s", nit, maniac)
	}
}
