package wta

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"pokerlab/internal/poker"
)

// Snapshot is everything the reference V9/V10 WTA net reads. Level and clock
// are quantised to hands-to-level, which the simulator knows exactly.
type Snapshot struct {
	Stacks            [3]int
	Button, Seat      int
	BB, NextBB        int
	HandsToLevel      int
	HandsPerLevel     int
	StartStack, Total int
}

func nextLive(stacks [3]int, from int) int {
	for j := 0; j < 3; j++ {
		i := (from + j) % 3
		if stacks[i] > 0 {
			return i
		}
	}
	return -1
}

// Features is the 25-value state vector the residual net consumes. It mirrors
// features() in neural_agent/vr/hawk_wta_train.py and the reference spin WTA
// feature table: shares, positions, depths in big blinds, bust thresholds,
// level transition, proxy hands-to-level and the current start stack.
func Features(s Snapshot) []float64 {
	total := s.Total
	if total <= 0 {
		total = 1
	}
	bbf := float64(max(1, s.BB))
	share := func(chips int) float64 {
		if chips <= 0 {
			return 0
		}
		return float64(chips) / float64(total)
	}
	live := 0
	for _, v := range s.Stacks {
		if v > 0 {
			live++
		}
	}
	hero := s.Stacks[s.Seat]
	if hero <= 0 {
		return make([]float64, 25)
	}
	s1 := nextLive(s.Stacks, s.Seat+1)
	s2 := -1
	if live >= 3 && s1 >= 0 {
		s2 = nextLive(s.Stacks, s1+1)
	}
	opp := func(seat int) int {
		if seat < 0 {
			return 0
		}
		return s.Stacks[seat]
	}
	v1, v2 := opp(s1), opp(s2)
	sb, bl := -1, -1
	if live == 2 {
		sb = s.Button
		bl = nextLive(s.Stacks, s.Button+1)
	} else if live >= 3 {
		sb = nextLive(s.Stacks, s.Button+1)
		bl = nextLive(s.Stacks, sb+1)
	}
	flag := func(v bool) float64 {
		if v {
			return 1
		}
		return 0
	}
	ratio := func(chips int) float64 { return float64(chips) / bbf }
	lg4 := func(chips int) float64 {
		if chips < 0 {
			chips = 0
		}
		return math.Log1p(float64(chips)) / 4
	}
	e := min(hero, max(v1, v2))
	minOpp := v1
	if live >= 3 {
		minOpp = min(v1, v2)
	}
	proxy := min(max(s.HandsToLevel, 1), 8)
	jump := 0.0
	if s.HandsToLevel == 0 {
		jump = 1
	}
	return []float64{
		share(hero), share(v1), share(v2),
		flag(live == 2),
		flag(s.Button == s.Seat), flag(sb == s.Seat), flag(bl == s.Seat),
		lg4(hero), min(ratio(hero), 45) / 45,
		lg4(v1), lg4(v2),
		flag(float64(hero) <= 0.5*bbf), flag(float64(hero) <= bbf),
		flag(float64(hero) <= 2*bbf), flag(float64(hero) <= 5*bbf),
		lg4(e),
		lg4(minOpp),
		bbf / float64(total),
		math.Log1p(float64(total)/bbf) / 6,
		float64(s.NextBB)/bbf - 1,
		float64(proxy) / 8,
		-0.25 + 0.5*jump,
		flag(s.StartStack == 500),
		share(hero),
		float64(abs(v1-v2)) / float64(total),
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

type layer struct {
	W [][]float64 `json:"w"`
	B []float64   `json:"b"`
}

// Net is the exported residual MLP: a small forward pass executed in Go, so the
// collector can price every terminal exactly instead of using a chip table.
type Net struct {
	layers []layer
	total  int
}

// LoadNet reads the JSON exported by the trainer, including the probe vectors
// used by the parity test.
func LoadNet(path string) (*Net, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc struct {
		Kind     string  `json:"kind"`
		Version  int     `json:"features_version"`
		Features int     `json:"features"`
		Layers   []layer `json:"layers"`
		Total    int     `json:"total"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, err
	}
	if doc.Kind != "residual-mlp" || doc.Version != 2 || doc.Features != 25 || len(doc.Layers) == 0 {
		return nil, fmt.Errorf("wta net: unexpected document (kind=%q version=%d features=%d layers=%d)",
			doc.Kind, doc.Version, doc.Features, len(doc.Layers))
	}
	for i, l := range doc.Layers {
		if len(l.W) == 0 || len(l.W) != len(l.B) {
			return nil, fmt.Errorf("wta net: layer %d is malformed", i)
		}
	}
	return &Net{layers: doc.Layers, total: doc.Total}, nil
}

func gelu(x float64) float64 {
	return 0.5 * x * (1 + math.Tanh(0.7978845608*(x+0.044715*x*x*x)))
}

// residual evaluates the MLP.
func (n *Net) residual(f []float64) float64 {
	cur := f
	for i, l := range n.layers {
		next := make([]float64, len(l.B))
		for j := range next {
			var sum float64
			for k, w := range l.W[j] {
				sum += w * cur[k]
			}
			next[j] = sum + l.B[j]
		}
		if i < len(n.layers)-1 {
			for j := range next {
				next[j] = gelu(next[j])
			}
		}
		cur = next
	}
	if len(cur) == 0 {
		return 0
	}
	return cur[0]
}

// Win is the win probability: analytic ICM in log-odds plus the learned
// residual.
func (n *Net) Win(s Snapshot) float64 {
	if s.Stacks[s.Seat] <= 0 {
		return 0
	}
	f := Features(s)
	share := math.Max(1e-6, math.Min(1-1e-6, f[0]))
	base := math.Log(share / (1 - share))
	return 1 / (1 + math.Exp(-(base + n.residual(f))))
}

// SnapshotFrom captures the current hand-start state for a hypothetical
// stack vector. The extra fields (next blind, hands to the level, start stack)
// come from the engine rather than the wire observation.
func SnapshotFrom(s poker.State, stacks [3]int, seat, total int) Snapshot {
	return Snapshot{
		Stacks: stacks, Button: s.Button, Seat: seat,
		BB: s.BigBlind(), NextBB: s.NextBigBlind(),
		HandsToLevel: s.HandsToLevel(), HandsPerLevel: s.HandsPerLevel(),
		StartStack: s.StartStack(), Total: total,
	}
}

// WinState is Win evaluated on a live poker state with the table total.
func (n *Net) WinState(s poker.State, seat, total int) float64 {
	var stacks [3]int
	for i := range s.Players {
		stacks[i] = s.Players[i].Stack
	}
	return n.Win(SnapshotFrom(s, stacks, seat, total))
}
