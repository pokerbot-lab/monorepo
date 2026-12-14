package main

import (
	"sync"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// Poker-stat instrumentation for arena diagnosis: where does a player leak
// chips, preflop or postflop, at showdown or without one.

type traceAction struct {
	seat   int
	street int
	kind   poker.Kind
	toCall int
}

type handStats struct {
	Hands, Profit                 int64
	VPIP, PFR, ThreeBet           int64
	ShowdownHands, ShowdownProfit int64
	NonShowdownProfit             int64
	FlopFaced, FlopFolded         int64
	TurnFaced, TurnFolded         int64
	PreflopHands, PreflopProfit   int64
	ThreeMaxHands, ThreeMaxProfit int64
	HUHands, HUProfit             int64
}

var (
	statsMu       sync.Mutex
	statsByPlayer []handStats
)

func resetStats(n int) { statsByPlayer = make([]handStats, n) }

// recordHand folds one finished hand into the per-player counters. seatPlayer
// maps seat to player index; seats beyond `live` belong to an absent player.
func recordHand(trace []traceAction, before [poker.Seats]int, seatPlayer [poker.Seats]int, after poker.State, live int) {
	if len(statsByPlayer) == 0 || len(trace) == 0 {
		return
	}
	showdown := trace[len(trace)-1].kind != poker.Fold
	endedPreflop := true
	for _, a := range trace {
		if a.street > 0 {
			endedPreflop = false
			break
		}
	}
	statsMu.Lock()
	defer statsMu.Unlock()
	// Seats are not fixed to players (the arena rotates them), so walk seats and
	// skip only seats that hold no chips both before and after the hand.
	for seat := 0; seat < poker.Seats; seat++ {
		if before[seat] == 0 && after.Players[seat].Stack == 0 {
			continue
		}
		p := seatPlayer[seat]
		if p < 0 || p >= len(statsByPlayer) {
			continue
		}
		profit := int64(after.Players[seat].Stack - before[seat])
		s := &statsByPlayer[p]
		s.Hands++
		s.Profit += profit
		if live <= 2 {
			s.HUHands++
			s.HUProfit += profit
		} else {
			s.ThreeMaxHands++
			s.ThreeMaxProfit += profit
		}
		if showdown {
			s.ShowdownHands++
			s.ShowdownProfit += profit
		} else {
			s.NonShowdownProfit += profit
		}
		if endedPreflop {
			s.PreflopHands++
			s.PreflopProfit += profit
		}
		priorRaises := 0
		voluntary := false
		pfr := false
		for _, a := range trace {
			if a.street != 0 {
				continue
			}
			if a.kind == poker.Raise {
				if seatPlayer[a.seat] == p {
					pfr = true
					voluntary = true
					if priorRaises > 0 {
						s.ThreeBet++
					}
				}
				priorRaises++
				continue
			}
			if seatPlayer[a.seat] == p && a.kind == poker.CheckCall && a.toCall > 0 {
				voluntary = true
			}
		}
		if voluntary {
			s.VPIP++
		}
		if pfr {
			s.PFR++
		}
		for _, a := range trace {
			if seatPlayer[a.seat] != p || a.toCall <= 0 {
				continue
			}
			switch a.street {
			case 1:
				s.FlopFaced++
				if a.kind == poker.Fold {
					s.FlopFolded++
				}
			case 2:
				s.TurnFaced++
				if a.kind == poker.Fold {
					s.TurnFolded++
				}
			}
		}
	}
}

type statsRow struct {
	Player        int     `json:"player"`
	Hands         int64   `json:"hands"`
	BBPerHand     float64 `json:"bb_per_hand"`
	VPIP          float64 `json:"vpip"`
	PFR           float64 `json:"pfr"`
	ThreeBet      float64 `json:"three_bet"`
	ShowdownHands int64   `json:"showdown_hands"`
	WTSD          float64 `json:"wtsd"`
	ShowdownBB    float64 `json:"showdown_bb_per_hand"`
	NonShowdownBB float64 `json:"nonshowdown_bb_per_hand"`
	FlopFoldToBet float64 `json:"flop_fold_to_bet"`
	TurnFoldToBet float64 `json:"turn_fold_to_bet"`
	PreflopShare  float64 `json:"preflop_hands_share"`
	PreflopBB     float64 `json:"preflop_bb_per_hand"`
	ThreeMaxBB    float64 `json:"threemax_bb_per_hand"`
	HUHands       int64   `json:"hu_hands"`
	HUBB          float64 `json:"hu_bb_per_hand"`
}

func statsSnapshot(n int) []statsRow {
	statsMu.Lock()
	defer statsMu.Unlock()
	out := make([]statsRow, 0, n)
	ratio := func(a, b int64) float64 {
		if b == 0 {
			return 0
		}
		return float64(a) / float64(b)
	}
	bb := func(chips int64, hands int64) float64 {
		if hands == 0 {
			return 0
		}
		return float64(chips) / float64(hands) / 20.0
	}
	for p := 0; p < n && p < len(statsByPlayer); p++ {
		s := statsByPlayer[p]
		out = append(out, statsRow{
			Player: p, Hands: s.Hands, BBPerHand: bb(s.Profit, s.Hands),
			VPIP: ratio(s.VPIP, s.Hands), PFR: ratio(s.PFR, s.Hands), ThreeBet: ratio(s.ThreeBet, s.Hands),
			ShowdownHands: s.ShowdownHands, WTSD: ratio(s.ShowdownHands, s.Hands),
			ShowdownBB:    bb(s.ShowdownProfit, s.ShowdownHands),
			NonShowdownBB: bb(s.NonShowdownProfit, s.Hands-s.ShowdownHands),
			FlopFoldToBet: ratio(s.FlopFolded, s.FlopFaced),
			TurnFoldToBet: ratio(s.TurnFolded, s.TurnFaced),
			PreflopShare:  ratio(s.PreflopHands, s.Hands),
			PreflopBB:     bb(s.PreflopProfit, s.PreflopHands),
			ThreeMaxBB:    bb(s.ThreeMaxProfit, s.ThreeMaxHands),
			HUHands:       s.HUHands, HUBB: bb(s.HUProfit, s.HUHands),
		})
	}
	return out
}
