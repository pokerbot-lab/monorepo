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
	LevelSeconds        int      `json:"level_seconds"`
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
		r.LevelSeconds <= 0 || r.HandOverheadSeconds <= 0 || r.ActionSeconds <= 0 || len(r.Levels) == 0 {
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
