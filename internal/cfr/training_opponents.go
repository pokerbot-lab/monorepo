package cfr

import (
	"context"
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"
)

// These IDs are part of immutable traversal descriptors. A style change
// requires a new ID, not a silent edit of a persisted behavior.
func TrainingOpponentIDs() [3]string {
	return [3]string{"train-priced-defense-v1", "train-position-probe-v1", "train-short-initiative-v1"}
}

func TrainingOpponent(id string) Agent {
	for i, known := range TrainingOpponentIDs() {
		if id == known {
			return func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
				return trainingOpponentPolicy(s, i), nil
			}
		}
	}
	return nil
}

func trainingOpponentPolicy(s poker.State, style int) Distribution {
	_, legal := s.Grid()
	if legal == 0 {
		return Distribution{}
	}
	obs := s.Observation()
	card0, card1 := int(obs.Cards[0]-1), int(obs.Cards[1]-1)
	a, b := card0%13, card1%13
	// Smooth hand strength with a public-board adjustment, rather than
	// the hard card-score thresholds in the independent evaluation agents.
	strength := .045*float64(max(a, b)) + .020*float64(min(a, b))
	if a == b {
		strength += .23
	}
	if card0/13 == card1/13 {
		strength += .07
	}
	if max(a, b)-min(a, b) <= 2 {
		strength += .04
	}
	for _, c := range obs.Cards[2:] {
		if c != 0 && (int(c-1)%13 == a || int(c-1)%13 == b) {
			strength += .16
		}
	}
	edge := min(1, strength) - .5
	odds := float64(s.ToCall()) / float64(max(1, s.Pot()+s.ToCall()))
	bb := max(1, int(obs.Globals[7]))
	short := max(0, 1-float64(s.Players[s.Actor].Stack)/(15*float64(bb)))
	inPosition := 0.0
	if s.Actor == s.Button {
		inPosition = 1
	}
	var logits Distribution
	switch style {
	case 0: // Defend good prices and prefer calling over building big pots.
		logits = Distribution{7*odds - 6*edge, 1.5 + 2*edge - 2*odds, -1 + 5*edge, -1.7 + 4*edge, -2.4 + 5*edge, -3 + 7*edge}
	case 1: // Probe from position; favor intermediate bet sizes over jams.
		logits = Distribution{5*odds - 4*edge, .4 - odds, .3 + 3*edge, .7 + 2.3*inPosition + 4*edge,
			-.3 + inPosition + 5*edge, -2.4 + 7*edge}
	case 2: // Take the initiative with short stacks; size down when deep.
		logits = Distribution{5*odds - 4*edge, .6 + edge - odds, 1.0 - short + 4*edge, .2 + 4*edge,
			-.6 + 5*edge, -1.7 + 3.6*short + 7*edge}
	}
	var sum float64
	for i := range logits {
		if legal&(1<<i) == 0 {
			logits[i] = 0
			continue
		}
		logits[i] = math.Exp(logits[i])
		sum += logits[i]
	}
	for i := range logits {
		logits[i] /= sum
	}
	return logits
}
