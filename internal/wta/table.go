// Package wta maps a seat's chip stack to its probability of winning a
// winner-take-all tournament. The analytic baseline is the stack share; the
// learned table is the measured deviation from it, which is where survival
// value (busting is absorbing) and skill effects live.
package wta

import (
	"encoding/json"
	"fmt"
	"os"
)

// Table holds a win probability for every chip count from 0 to Total.
type Table struct {
	Total int       `json:"total"`
	P     []float64 `json:"p"`
}

// Linear is the analytic stack-share baseline: P(win) = chips / total.
func Linear(total int) *Table {
	if total <= 0 {
		total = 1
	}
	p := make([]float64, total+1)
	for s := 0; s <= total; s++ {
		p[s] = float64(s) / float64(total)
	}
	return &Table{Total: total, P: p}
}

// Win is the probability of winning with the given chips. Counts outside the
// table clamp to the ends, which keeps callers safe for side pots and odd
// stacks.
func (t *Table) Win(chips int) float64 {
	if t == nil || len(t.P) == 0 {
		return 0
	}
	if chips <= 0 {
		return t.P[0]
	}
	if chips >= t.Total {
		return t.P[t.Total]
	}
	return t.P[chips]
}

// Delta is the change in win probability across a hand boundary. With a linear
// table it equals the chip share delta, so switching to WTA is a drop-in
// replacement for the chip-EV target.
func (t *Table) Delta(before, after int) float64 {
	return t.Win(after) - t.Win(before)
}

// Load reads a table exported by the boundary trainer.
func Load(path string) (*Table, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var t Table
	if err := json.Unmarshal(data, &t); err != nil {
		return nil, err
	}
	if t.Total <= 0 || len(t.P) != t.Total+1 {
		return nil, fmt.Errorf("wta table: total %d with %d probabilities", t.Total, len(t.P))
	}
	for i, v := range t.P {
		if v < 0 || v > 1 {
			return nil, fmt.Errorf("wta table: probability %f at %d", v, i)
		}
		if i > 0 && v < t.P[i-1] {
			return nil, fmt.Errorf("wta table: not monotone at %d", i)
		}
	}
	return &t, nil
}

// Save writes the table as JSON.
func (t *Table) Save(path string) error {
	data, err := json.Marshal(t)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
