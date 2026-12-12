package poker

import (
	"encoding/json"
	"fmt"
	"os"
)

const Seats = 3

type Rules struct {
	ID                  string   `json:"id"`
	StartingStack       int      `json:"starting_stack"`
	StartingPlayers     int      `json:"starting_players,omitempty"` // 0: historical 3-Max.
	LevelSeconds        int      `json:"level_seconds"`
	LevelHands          int      `json:"level_hands,omitempty"`
	HandOverheadSeconds int      `json:"hand_overhead_seconds"`
	ActionSeconds       int      `json:"action_seconds"`
	Levels              [][2]int `json:"levels"`
	ExactBlindClock     bool     `json:"exact_blind_clock,omitempty"`
}

func LoadRules(path string) (Rules, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return Rules{}, err
	}
	var r Rules
	if err := json.Unmarshal(b, &r); err != nil {
		return r, err
	}
	return r, r.Validate()
}

func (r Rules) Validate() error {
	if r.ID == "" || r.StartingStack <= 0 || r.StartingStack > 100000 ||
		r.StartingPlayers != 0 && r.StartingPlayers != 2 && r.StartingPlayers != Seats ||
		r.LevelSeconds < 0 || r.LevelHands < 0 || (r.LevelSeconds > 0) == (r.LevelHands > 0) ||
		r.HandOverheadSeconds <= 0 || r.ActionSeconds <= 0 || len(r.Levels) == 0 {
		return fmt.Errorf("invalid blind profile, stack, or virtual clock")
	}
	for i, b := range r.Levels {
		if b[0] <= 0 || b[1] < b[0] || b[1] > 300000 ||
			(i > 0 && (b[0] < r.Levels[i-1][0] || b[1] < r.Levels[i-1][1])) {
			return fmt.Errorf("invalid blinds at level %d", i+1)
		}
	}
	return nil
}

func (r Rules) PlayersAtStart() int {
	if r.StartingPlayers == 0 {
		return Seats
	}
	return r.StartingPlayers
}

func (r Rules) TotalChips() int { return r.PlayersAtStart() * r.StartingStack }

// BigBlind and the clock helpers expose what a WTA snapshot needs without
// leaking the private rules struct.
func (s State) BigBlind() int {
	if s.Level < 0 || s.Level >= len(s.rules.Levels) {
		return 0
	}
	return s.rules.Levels[s.Level][1]
}

func (s State) NextBigBlind() int {
	if s.Level+1 < len(s.rules.Levels) {
		return s.rules.Levels[s.Level+1][1]
	}
	return s.BigBlind()
}

func (s State) HandsToLevel() int {
	if s.rules.LevelHands > 0 {
		return s.rules.levelCountdown(s.Level, s.Hand, s.Clock)
	}
	// The clock counts seconds. The reference WTA reads hands rather than
	// seconds, so convert with a nominal hand: five seconds overhead plus
	// four actions.
	left := s.rules.levelCountdown(s.Level, s.Hand, s.Clock)
	per := s.rules.HandOverheadSeconds + 4*s.rules.ActionSeconds
	if per <= 0 {
		per = 1
	}
	return (left + per - 1) / per
}

func (s State) HandsPerLevel() int {
	if s.rules.LevelHands > 0 {
		return s.rules.LevelHands
	}
	per := s.rules.HandOverheadSeconds + 4*s.rules.ActionSeconds
	if per <= 0 {
		per = 1
	}
	return max(1, s.rules.LevelSeconds/per)
}
func (s State) StartStack() int {
	if s.startStack > 0 {
		return s.startStack
	}
	return s.rules.StartingStack
}
func (s State) ChipsInPlay() int { return s.rules.TotalChips() }

func (r Rules) levelAt(hand, clock int) int {
	if r.LevelHands > 0 {
		return min((hand-1)/r.LevelHands, len(r.Levels)-1)
	}
	return min(clock/r.LevelSeconds, len(r.Levels)-1)
}

func (r Rules) levelCountdown(level, hand, clock int) int {
	if level+1 >= len(r.Levels) {
		return 0
	}
	if r.LevelHands > 0 {
		return (level+1)*r.LevelHands - (hand - 1)
	}
	return max(0, (level+1)*r.LevelSeconds-clock)
}
