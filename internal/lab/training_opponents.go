package lab

import (
	"sync/atomic"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
)

const trainingOpponentMethod = "training-opponent-overlay-v1"

func (o Options) hasTrainingOpponents(iteration int) bool {
	return o.TrainingOpponentShare > 0 && iteration >= max(1, o.TrainingOpponentStart)
}

type TrainingOpponentsReport struct {
	Method string                `json:"method"`
	Share  float64               `json:"opponent_seat_probability"`
	Roots  uint64                `json:"roots_with_scripted_opponents"`
	Seats  uint64                `json:"scripted_seats"`
	Styles []TrainingOpponentUse `json:"styles"`
}

type TrainingOpponentUse struct {
	ID    string `json:"id"`
	Seats uint64 `json:"seats"`
}

type trainingOpponentDraws struct {
	share float64
	roots atomic.Uint64
	seats [3]atomic.Uint64
}

func (d *trainingOpponentDraws) assign(seed uint64, focal int) []string {
	// 500 is the pre-existing league draw. Never advance that stream
	// when a scripted seat is chosen; the unmodified mixture still exists.
	rng := poker.RNG(poker.Seed(seed, 501))
	ids := cfr.TrainingOpponentIDs()
	var out [poker.Seats]string
	replaced := false
	for offset := 1; offset < poker.Seats; offset++ {
		if rng.Float64() >= d.share {
			continue
		}
		i := rng.IntN(len(ids))
		out[(focal+offset)%poker.Seats] = ids[i]
		d.seats[i].Add(1)
		replaced = true
	}
	if !replaced {
		return nil // In particular, omit the protobuf field in the control.
	}
	d.roots.Add(1)
	return out[:]
}

func (d *trainingOpponentDraws) report() *TrainingOpponentsReport {
	out := &TrainingOpponentsReport{Method: trainingOpponentMethod, Share: d.share, Roots: d.roots.Load()}
	for i, id := range cfr.TrainingOpponentIDs() {
		n := d.seats[i].Load()
		out.Seats += n
		out.Styles = append(out.Styles, TrainingOpponentUse{ID: id, Seats: n})
	}
	return out
}

func (r *TrainingOpponentsReport) valid(roots int, share float64) bool {
	ids := cfr.TrainingOpponentIDs()
	if r.Method != trainingOpponentMethod || r.Share != share || len(r.Styles) != len(ids) ||
		r.Roots > uint64(roots) || r.Seats < r.Roots || r.Seats > (poker.Seats-1)*r.Roots {
		return false
	}
	var n uint64
	for i, id := range ids {
		use := r.Styles[i]
		if use.ID != id || use.Seats > r.Seats {
			return false
		}
		n += use.Seats
	}
	return n == r.Seats
}
