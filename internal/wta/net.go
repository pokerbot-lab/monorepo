package wta

import (
	"encoding/json"
	"fmt"
	"math"
	"os"

	"pokerlab/internal/poker"
)

// Features is the 25-value state vector the residual net consumes. It mirrors
// features() in neural_agent/vr/hawk_wta_train.py; TestFeaturesMatchTrainer
// locks the two implementations together.
func Features(stacks [3]int, button, level, clock, seat, total int) []float64 {
	if total <= 0 {
		total = 1
	}
	share := func(s int) float64 {
		if s <= 0 {
			return 0
		}
		return float64(s) / float64(total)
	}
	live := 0
	for _, s := range stacks {
		if s > 0 {
			live++
		}
	}
	hero := stacks[seat]
	oppHi, oppLo := stacks[(seat+1)%3], stacks[(seat+2)%3]
	if oppLo > oppHi {
		oppHi, oppLo = oppLo, oppHi
	}
	lg := func(s int) float64 {
		if s < 0 {
			s = 0
		}
		return math.Log1p(float64(s)) / 8.0
	}
	bb := 20.0
	flag := func(v bool) float64 {
		if v {
			return 1
		}
		return 0
	}
	return []float64{
		share(hero), share(stacks[(seat+1)%3]), share(stacks[(seat+2)%3]),
		lg(stacks[0]), lg(stacks[1]), lg(stacks[2]),
		lg(hero), lg(oppHi), lg(oppLo),
		float64(live) / 3.0, flag(live == 2),
		flag(button == seat), flag((button+1)%3 == seat), flag((button+2)%3 == seat),
		float64(level%16) / 16.0, flag(level > 0),
		float64(clock) / 600.0,
		math.Min(float64(hero)/bb, 100) / 100.0,
		math.Min(float64(oppHi)/bb, 100) / 100.0,
		math.Min(float64(oppLo)/bb, 100) / 100.0,
		float64(hero) / math.Max(1, float64(oppHi)),
		float64(hero-oppHi) / float64(total),
		flag(hero >= oppHi),
		flag(hero <= oppLo),
		float64(total) / 1500.0,
	}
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
		Features int     `json:"features"`
		Layers   []layer `json:"layers"`
		Total    int     `json:"total"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, err
	}
	if doc.Kind != "residual-mlp" || doc.Features != 25 || len(doc.Layers) == 0 {
		return nil, fmt.Errorf("wta net: unexpected document (kind=%q features=%d layers=%d)",
			doc.Kind, doc.Features, len(doc.Layers))
	}
	for i, l := range doc.Layers {
		if len(l.W) == 0 || len(l.W[0]) != len(l.B) {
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
func (n *Net) Win(stacks [3]int, button, level, clock, seat, total int) float64 {
	if stacks[seat] <= 0 {
		return 0
	}
	f := Features(stacks, button, level, clock, seat, total)
	share := math.Max(1e-6, math.Min(1-1e-6, f[0]))
	base := math.Log(share / (1 - share))
	return 1 / (1 + math.Exp(-(base + n.residual(f))))
}

// WinState is Win evaluated on a live poker state with the table total.
func (n *Net) WinState(s poker.State, seat, total int) float64 {
	var stacks [3]int
	for i := range s.Players {
		stacks[i] = s.Players[i].Stack
	}
	return n.Win(stacks, s.Button, s.Level, s.Clock, seat, total)
}
