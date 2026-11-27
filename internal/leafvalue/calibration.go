package leafvalue

import (
	"bytes"
	"fmt"
	"math"

	"pokerlab/internal/poker"
)

type Prediction struct {
	Example
	Raw [poker.Seats]float64
}

type Calibration struct {
	HeadsUpWeight  float64 `json:"heads_up_value_weight"`
	ThreeMaxWeight float64 `json:"three_max_value_weight"`
	HeadsUpRoots   int     `json:"heads_up_roots"`
	ThreeMaxRoots  int     `json:"three_max_roots"`
}

// Fit selects one mixture weight by Brier loss on the calibration split.
// Weight 0 means retain the chip-share baseline. Use a disjoint test split.
func Fit(rows []Prediction) (Calibration, error) {
	var num, den [poker.Seats + 1]float64
	var n [poker.Seats + 1]int
	for _, r := range rows {
		if err := r.validate(); err != nil {
			return Calibration{}, err
		}
		h := r.Active()
		for i, p := range r.Raw {
			c := r.Boundary.ChipShare[i]
			d := p - c
			num[h] += d * (r.frequency(i) - c)
			den[h] += d * d
		}
		n[h]++
	}
	if n[2] == 0 || n[3] == 0 {
		return Calibration{}, fmt.Errorf("calibration requires both HU and 3-Max continuation boundaries")
	}
	weight := func(h int) float64 {
		if den[h] == 0 {
			return 0
		}
		return max(0, min(1, num[h]/den[h]))
	}
	return Calibration{weight(2), weight(3), n[2], n[3]}, nil
}

func (r Prediction) validate() error {
	if r.Replays() < 1 || (r.Active() != 2 && r.Active() != 3) || r.Boundary.Live >= 1<<poker.Seats || r.Hero < 0 ||
		r.Hero >= poker.Seats || r.Boundary.Live&(1<<r.Hero) == 0 {
		return fmt.Errorf("invalid boundary label")
	}
	total, chips := 0.0, 0.0
	for i, v := range r.Raw {
		c := r.Boundary.ChipShare[i]
		if !(v >= 0 && v <= 1 && c >= 0 && c <= 1) || r.Wins[i] < 0 ||
			r.Boundary.Live&(1<<i) == 0 && (v != 0 || c != 0 || r.Wins[i] != 0) {
			return fmt.Errorf("invalid boundary prediction")
		}
		total += v
		chips += c
	}
	if math.Abs(total-1) > 1e-6 || math.Abs(chips-1) > 1e-6 {
		return fmt.Errorf("unnormalized boundary prediction")
	}
	return nil
}

func (r Prediction) frequency(seat int) float64 {
	return float64(r.Wins[seat]) / float64(r.Replays())
}

type Score struct {
	Boundaries      int         `json:"boundaries"`
	Labels          int         `json:"independent_continuations"`
	Chips           float64     `json:"chip_share_brier"`
	Raw             float64     `json:"raw_value_brier"`
	Calibrated      float64     `json:"calibrated_value_brier"`
	CalibratedDelta *[3]float64 `json:"calibrated_minus_chips_ci95,omitempty"`
	HeroChips       float64     `json:"hero_chip_share_brier"`
	HeroCalibrated  float64     `json:"hero_calibrated_value_brier"`
	HeroDelta       *[3]float64 `json:"hero_calibrated_minus_chips_ci95,omitempty"`
}

type Quality struct {
	Overall  Score `json:"overall"`
	HeadsUp  Score `json:"heads_up"`
	ThreeMax Score `json:"three_max"`
}

type errorsByRoot struct {
	chips, raw, calibrated, heroChips, heroCalibrated float64
	labels                                            int
}

func squaredOutcomeError(p, frequency float64) float64 {
	return p*p + frequency*(1-2*p)
}

func fittedValue(row Prediction, w Calibration, i int) float64 {
	alpha := w.ThreeMaxWeight
	if row.Active() == 2 {
		alpha = w.HeadsUpWeight
	}
	c := row.Boundary.ChipShare[i]
	return c + alpha*(row.Raw[i]-c)
}

func validFit(fit Calibration) bool {
	return fit.HeadsUpWeight >= 0 && fit.HeadsUpWeight <= 1 &&
		fit.ThreeMaxWeight >= 0 && fit.ThreeMaxWeight <= 1
}

func Measure(rows []Prediction, fit Calibration) (Quality, error) {
	if !validFit(fit) {
		return Quality{}, fmt.Errorf("invalid continuation calibration weight")
	}
	var groups [poker.Seats + 1][]errorsByRoot
	for _, row := range rows {
		if err := row.validate(); err != nil {
			return Quality{}, err
		}
		var e errorsByRoot
		e.labels = row.Replays()
		for i, raw := range row.Raw {
			c := row.Boundary.ChipShare[i]
			y := row.frequency(i)
			a := fittedValue(row, fit, i)
			sum := func(p float64) float64 { return squaredOutcomeError(p, y) }
			e.chips += sum(c)
			e.raw += sum(raw)
			e.calibrated += sum(a)
			if i == row.Hero {
				e.heroChips, e.heroCalibrated = sum(c), sum(a)
			}
		}
		groups[0] = append(groups[0], e)
		g := row.Active()
		groups[g] = append(groups[g], e)
	}
	return Quality{summarize(groups[0]), summarize(groups[2]), summarize(groups[3])}, nil
}

type PairedScore struct {
	Boundaries int         `json:"boundaries"`
	Delta      *[3]float64 `json:"candidate_minus_control_brier_ci95,omitempty"`
	Hero       *[3]float64 `json:"candidate_minus_control_hero_brier_ci95,omitempty"`
}

type PairedQuality struct {
	Overall  PairedScore `json:"overall"`
	HeadsUp  PairedScore `json:"heads_up"`
	ThreeMax PairedScore `json:"three_max"`
}

// Compare computes paired differences against the other fitted predictor,
// requiring the same public hypotheses and independent winner labels.
func Compare(candidate, control []Prediction, fit, baseline Calibration) (PairedQuality, error) {
	if len(candidate) != len(control) || !validFit(fit) || !validFit(baseline) {
		return PairedQuality{}, fmt.Errorf("invalid paired Value predictions")
	}
	var groups [poker.Seats + 1][]errorsByRoot
	for i, x := range candidate {
		y := control[i]
		if x.Hero != y.Hero || x.Wins != y.Wins || x.Boundary.Live != y.Boundary.Live ||
			x.Boundary.ChipShare != y.Boundary.ChipShare || !bytes.Equal(x.Boundary.Observation, y.Boundary.Observation) {
			return PairedQuality{}, fmt.Errorf("mispaired Value boundary or label at root %d", i)
		}
		if err := x.validate(); err != nil {
			return PairedQuality{}, err
		}
		if err := y.validate(); err != nil {
			return PairedQuality{}, err
		}
		var d errorsByRoot
		for seat := range poker.Seats {
			label := x.frequency(seat)
			a := squaredOutcomeError(fittedValue(x, fit, seat), label)
			b := squaredOutcomeError(fittedValue(y, baseline, seat), label)
			d.calibrated += a - b
			if seat == x.Hero {
				d.heroCalibrated = a - b
			}
		}
		groups[0] = append(groups[0], d)
		groups[x.Active()] = append(groups[x.Active()], d)
	}
	pair := func(group []errorsByRoot) PairedScore {
		s := summarize(group)
		return PairedScore{s.Boundaries, s.CalibratedDelta, s.HeroDelta}
	}
	return PairedQuality{pair(groups[0]), pair(groups[2]), pair(groups[3])}, nil
}

func summarize(rows []errorsByRoot) Score {
	out := Score{Boundaries: len(rows)}
	if len(rows) == 0 {
		return out
	}
	n := float64(len(rows))
	for _, r := range rows {
		out.Labels += r.labels
		out.Chips += r.chips / n
		out.Raw += r.raw / n
		out.Calibrated += r.calibrated / n
		out.HeroChips += r.heroChips / n
		out.HeroCalibrated += r.heroCalibrated / n
	}
	if len(rows) > 1 {
		d, h := out.Calibrated-out.Chips, out.HeroCalibrated-out.HeroChips
		var sq, sh float64
		for _, r := range rows {
			x, y := r.calibrated-r.chips-d, r.heroCalibrated-r.heroChips-h
			sq += x * x
			sh += y * y
		}
		ci := func(mean, squares float64) *[3]float64 {
			half := 1.96 * math.Sqrt(squares/(n-1)/n)
			return &[3]float64{mean, mean - half, mean + half}
		}
		out.CalibratedDelta, out.HeroDelta = ci(d, sq), ci(h, sh)
	}
	return out
}
