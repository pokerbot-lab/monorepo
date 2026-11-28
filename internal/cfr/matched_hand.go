package cfr

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"

	"pokerlab/internal/poker"
	"pokerlab/internal/wire"
)

const (
	MatchedChip    = "chip"
	MatchedRollout = "rollout"
	MatchedValue   = "value"
)

func ValidMatchedHandLeaf(leaf string) bool {
	return leaf == MatchedChip || leaf == MatchedRollout || leaf == MatchedValue
}

func MatchedValueProfile(rules poker.Rules, hero *wire.Model, roster []*wire.Model) (string, error) {
	ids := make([]string, len(roster))
	for i, m := range roster {
		ids[i] = m.GetId()
	}
	raw, err := json.Marshal(struct {
		Method, Policy string
		Roster         []string
		Rules          poker.Rules
	}{"matched-hand-public-boundary-v1", hero.GetId(), ids, rules})
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(raw)), nil
}

// MatchedHandTarget is the proposed A/B/C schedule. It does not replace the
// legacy fixed-cohort schedule. The target follows only the root's RNG.
func MatchedHandTarget(deal uint64, hero int) int {
	return matchedHandTarget(poker.RNG(poker.Seed(deal, 22, uint64(hero))))
}

func matchedHandTarget(r interface{ IntN(int) int }) int {
	switch u := r.IntN(100); {
	case u < 40:
		return sampleHandWeights(r, 1, []int{13674, 6903, 4700, 3138, 2150, 1442}, 32007)
	case u < 48:
		return 7
	case u < 70:
		return 8
	case u < 90:
		return 9
	default:
		return sampleHandWeights(r, 10, []int{
			1841, 1593, 1430, 1205, 1066, 889, 829, 703, 625, 551,
			425, 411, 318, 286, 230, 214, 173, 171, 131, 109,
			89, 91, 67, 62, 39, 37, 25, 24, 18, 10,
			11, 15, 1, 2, 2, 2, 3, 2,
		}, 13700)
	}
}

func sampleHandWeights(r interface{ IntN(int) int }, first int, weights []int, total int) int {
	ticket := r.IntN(total)
	for i, weight := range weights {
		if ticket < weight {
			return first + i
		}
		ticket -= weight
	}
	panic("matched hand weights do not cover their range")
}

// SettledTournamentRollout plays an independent sampled continuation using
// a frozen Policy table. The counters cover continuation nodes only.
func SettledTournamentRollout(table Table, c *Counters) HandLeaf {
	return func(ctx context.Context, settled poker.State, hero int, key uint64) (float64, error) {
		next, value, exact, err := continuationFromSettledHand(settled, hero)
		if err != nil || exact {
			return value, err
		}
		c.Cuts.Add(1)
		end, err := PlayUntil(ctx, next, table, poker.Seed(key, 2), c, func(s poker.State) bool {
			return s.Players[hero].Finish != 0
		})
		if err == nil && end.Winner() == hero {
			return 1, nil
		}
		return 0, err
	}
}

// SettledBoundaryValue replaces a rollout with the frozen continuation's
// public winner prediction. The caller must bind the matching profile.
func SettledBoundaryValue(model BoundaryModel, counters ...*Counters) HandLeaf {
	return func(ctx context.Context, settled poker.State, hero int, key uint64) (float64, error) {
		next, value, exact, err := continuationFromSettledHand(settled, hero)
		if err != nil || exact {
			return value, err
		}
		if len(counters) != 0 {
			counters[0].Cuts.Add(1)
		}
		return model.Continuation(ctx, next, hero, key, nil)
	}
}

func continuationFromSettledHand(settled poker.State, hero int) (poker.State, float64, bool, error) {
	if settled.Players[hero].Finish != 0 || settled.Active() == 1 {
		if settled.Winner() == hero || settled.Players[hero].Finish == 0 {
			return settled, 1, true, nil
		}
		return settled, 0, true, nil
	}
	next, err := settled.ResumeAfterHand()
	if err != nil {
		return next, 0, false, err
	}
	if next.Winner() == hero {
		return next, 1, true, nil
	}
	return next, 0, next.Terminal() || next.Players[hero].Finish != 0, nil
}
