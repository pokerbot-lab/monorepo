package vr

import (
	"fmt"
	"math"
	"math/bits"

	"pokerlab/internal/poker"
)

type Values [poker.ActionCount]float64
type Distribution [poker.ActionCount]float64

const actionMask uint8 = 1<<poker.ActionCount - 1

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func checkValues(v Values, mask uint8) error {
	if mask == 0 || mask & ^actionMask != 0 {
		return fmt.Errorf("invalid action mask %06b", mask)
	}
	for a, x := range v {
		if mask&(1<<a) != 0 && !finite(x) {
			return fmt.Errorf("non-finite value on legal action %d", a)
		}
	}
	return nil
}

func checkDistribution(p Distribution, mask uint8) error {
	if mask == 0 || mask & ^actionMask != 0 {
		return fmt.Errorf("invalid action mask %06b", mask)
	}
	var sum float64
	for a, x := range p {
		if !finite(x) || x < 0 || x > 1 || mask&(1<<a) == 0 && x != 0 {
			return fmt.Errorf("invalid probability on action %d", a)
		}
		sum += x
	}
	if math.Abs(sum-1) > 1e-9 {
		return fmt.Errorf("probabilities sum to %g, expected one", sum)
	}
	return nil
}

func discount(iteration int, alpha float64) (float64, error) {
	if iteration < 1 || !finite(alpha) || alpha <= 0 {
		return 0, fmt.Errorf("invalid PDCFR+ iteration or discount exponent")
	}
	return 1 / (1 + math.Pow(float64(iteration-1), -alpha)), nil
}

// CumulativeTarget is used for both the R regression target (fresh
// estimated advantages) and predictive play (the previous r output).
// Negative targets survive regression; only the past R contribution clips.
func CumulativeTarget(previous, increment Values, mask uint8, iteration int, alpha float64) (Values, error) {
	d, err := discount(iteration, alpha)
	if err != nil {
		return Values{}, err
	}
	if err := checkValues(previous, mask); err != nil {
		return Values{}, err
	}
	if err := checkValues(increment, mask); err != nil {
		return Values{}, err
	}
	var out Values
	for a := range out {
		if mask&(1<<a) != 0 {
			out[a] = d*max(previous[a], 0) + increment[a]
		}
	}
	return out, checkValues(out, mask)
}

// RegretMatching falls back to the maximum signed score before clipping.
// Equal maxima split the mass, so zero-valued initial heads play uniformly.
func RegretMatching(scores Values, mask uint8) (Distribution, error) {
	var p Distribution
	if err := checkValues(scores, mask); err != nil {
		return p, err
	}
	best := math.Inf(-1)
	var ties int
	for a, x := range scores {
		if mask&(1<<a) == 0 {
			continue
		}
		if x > best {
			best, ties = x, 1
		} else if x == best {
			ties++
		}
	}
	if best <= 0 {
		for a, x := range scores {
			if mask&(1<<a) != 0 && x == best {
				p[a] = 1 / float64(ties)
			}
		}
		return p, nil
	}
	var sum float64
	for a, x := range scores {
		if mask&(1<<a) != 0 {
			p[a] = max(0, x) / best
			sum += p[a]
		}
	}
	for a := range p {
		p[a] /= sum
	}
	return p, nil
}

func behavior(p Distribution, mask uint8, epsilon float64) Distribution {
	uniform := epsilon / float64(bits.OnesCount8(mask))
	for a := range p {
		if mask&(1<<a) != 0 {
			p[a] = (1-epsilon)*p[a] + uniform
		}
	}
	return p
}

func sample(p Distribution, u float64) int {
	last := -1
	for a, x := range p {
		if x > 0 {
			last = a
			u -= x
			if u < 0 {
				return a
			}
		}
	}
	return last
}

// Draw samples a validated legal policy using a caller-owned random stream.
func Draw(p Distribution, legal uint8, u float64) (int, error) {
	if err := checkDistribution(p, legal); err != nil {
		return -1, err
	}
	if !finite(u) || u < 0 || u >= 1 {
		return -1, fmt.Errorf("invalid policy draw")
	}
	return sample(p, u), nil
}

// CorrectedValues backs up one sampled outcome. The baseline for each action
// is evaluated before sampling, including for actions never visited.
func CorrectedValues(base Values, sigma, xi Distribution, mask uint8, chosen int, child float64) (Values, float64, error) {
	return correctedValues(base, sigma, xi, mask, chosen, child, 0)
}

func correctedValues(base Values, sigma, xi Distribution, mask uint8, chosen int, child, importanceCap float64) (Values, float64, error) {
	if err := checkValues(base, mask); err != nil {
		return Values{}, 0, err
	}
	if err := checkDistribution(sigma, mask); err != nil {
		return Values{}, 0, err
	}
	if err := checkDistribution(xi, mask); err != nil {
		return Values{}, 0, err
	}
	if chosen < 0 || chosen >= poker.ActionCount || xi[chosen] <= 0 || !finite(child) {
		return Values{}, 0, fmt.Errorf("invalid sampled action or child value")
	}
	var mean float64
	for a := range base {
		if mask&(1<<a) == 0 {
			base[a] = 0
			continue
		}
		if sigma[a] > 0 && xi[a] == 0 {
			return Values{}, 0, fmt.Errorf("target action %d has no sampling support", a)
		}
		if a == chosen {
			if importanceCap > 0 && xi[a] < 1/importanceCap {
				base[a] += (child - base[a]) * importanceCap
			} else {
				base[a] += (child - base[a]) / xi[a]
			}
		}
		mean += sigma[a] * base[a]
	}
	if !finite(mean) {
		return Values{}, 0, fmt.Errorf("non-finite corrected state value")
	}
	return base, mean, checkValues(base, mask)
}

// CriticTarget evaluates the next actor's policy using the critic from the
// same beneficiary's perspective. No continuation can cross a settled hand.
func CriticTarget(reward float64, done bool, nextPolicy Distribution, nextQ Values, nextMask uint8) (float64, error) {
	if !finite(reward) {
		return 0, fmt.Errorf("non-finite reward")
	}
	if done {
		return reward, nil
	}
	if err := checkDistribution(nextPolicy, nextMask); err != nil {
		return 0, err
	}
	if err := checkValues(nextQ, nextMask); err != nil {
		return 0, err
	}
	target := reward
	for a, p := range nextPolicy {
		if p > 0 {
			target += p * nextQ[a]
		}
	}
	if !finite(target) {
		return 0, fmt.Errorf("non-finite critic target")
	}
	return target, nil
}
