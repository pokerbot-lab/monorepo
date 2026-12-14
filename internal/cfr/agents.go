package cfr

import (
	"context"
	"math"

	poker "github.com/pokerbot-lab/poker-core/game"
	corepolicy "github.com/pokerbot-lab/poker-core/policy"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type Agent = corepolicy.Agent
type Table = corepolicy.Table
type BatchAgent = corepolicy.BatchAgent

func Observation(s poker.State) ([]byte, error) { return corepolicy.Observation(s) }

func Network(b neural.Predictor, m *wire.Model) Agent {
	return func(ctx context.Context, s poker.State, obs []byte) (Distribution, error) {
		var err error
		if obs == nil || s.UsesExactBlindClock() != m.GetExactBlindClock() {
			obs, err = proto.Marshal(s.ObservationWithClock(m.GetExactBlindClock()))
			if err != nil {
				return Distribution{}, err
			}
		}
		values, err := b.Predict(ctx, m, obs)
		if err != nil {
			return Distribution{}, err
		}
		_, legal := s.Grid()
		return FromNetwork(values, legal, m.Head == "policy"), nil
	}
}

func Random(ctx context.Context, s poker.State, obs []byte) (Distribution, error) {
	return corepolicy.Random(ctx, s, obs)
}

// Heuristics are deliberately independent of the learned policies. They
// supply useful differences in style but are not strong external benchmarks.
func Heuristic(style string) Agent {
	return func(_ context.Context, s poker.State, _ []byte) (Distribution, error) {
		o := s.Observation()
		a, b := int(o.Cards[0]-1), int(o.Cards[1]-1)
		high, low := max(a%13, b%13), min(a%13, b%13)
		score := 0.48*float64(high) + 0.29*float64(low)
		if high == low {
			score += 3.5
		}
		if a/13 == b/13 {
			score += 0.7
		}
		if high-low <= 2 {
			score += 0.7
		}
		if s.Street != 0 {
			for _, c := range o.Cards[2:] {
				if c != 0 && (int(c-1)%13 == high || int(c-1)%13 == low) {
					score += 3
				}
			}
		}
		call := float64(s.ToCall())
		odds := call / math.Max(1, call+float64(s.Pot()))
		_, mask := s.Grid()
		action := 1
		switch style {
		case "pushfold":
			if score >= 8.2 && mask&(1<<5) != 0 && s.Street == 0 {
				action = 5
			} else if call > 0 && score < 6.9+3*odds {
				action = 0
			}
		case "pressure":
			if score >= 6 && mask&(1<<4) != 0 {
				action = 4
			} else if score >= 7 && mask&(1<<2) != 0 {
				action = 2
			} else if call > 0 && score < 3.4+5*odds {
				action = 0
			}
		default:
			if score >= 9 && mask&(1<<2) != 0 {
				action = 2
			} else if call > 0 && score < 4.5+6*odds {
				action = 0
			}
		}
		p := Uniform(mask)
		for i := range p {
			p[i] *= 0.05
		}
		p[action] += 0.95
		return p, nil
	}
}
