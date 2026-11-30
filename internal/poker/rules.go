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
