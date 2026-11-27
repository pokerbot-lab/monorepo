package cfr

import (
	"context"
	"fmt"

	"pokerlab/internal/neural"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

type Boundary struct {
	Observation []byte
	ChipShare   [poker.Seats]float64
	Live        uint8
}

func PublicBoundary(s poker.State) (Boundary, error) {
	obs, ok := s.Boundary()
	if !ok {
		return Boundary{}, fmt.Errorf("Value requires a fresh decision boundary, hand=%d", s.Hand)
	}
	var b Boundary
	var total int
	for seat, p := range s.Players {
		if p.Finish == 0 {
			i := s.RelativeSeat(seat)
			b.Live |= 1 << i
			n := p.Stack + p.Paid
			b.ChipShare[i] = float64(n)
			total += n
		}
	}
	for i := range b.ChipShare {
		b.ChipShare[i] /= float64(total)
	}
	var err error
	b.Observation, err = proto.Marshal(obs)
	return b, err
}

type BoundaryModel struct {
	batcher neural.Predictor
	model   *wire.Model
}

func BindBoundaryModel(b neural.Predictor, m *wire.Model, profileID string) (BoundaryModel, error) {
	if m.GetHead() != "value" || profileID == "" || m.GetProfileId() != profileID || m.GetExactBlindClock() {
		return BoundaryModel{}, fmt.Errorf("Value checkpoint does not match profile %q", profileID)
	}
	return BoundaryModel{b, m}, nil
}

func (m BoundaryModel) Predict(ctx context.Context, b Boundary) ([poker.Seats]float64, error) {
	logits, err := m.batcher.Predict(ctx, m.model, b.Observation)
	if err != nil {
		return [poker.Seats]float64{}, err
	}
	p := FromNetwork(logits, b.Live, true)
	return [poker.Seats]float64(p[:poker.Seats]), nil
}

func (m BoundaryModel) Continuation(ctx context.Context, s poker.State, seat int, _ uint64, _ *Counters) (float64, error) {
	b, err := PublicBoundary(s)
	if err != nil {
		return 0, err
	}
	p, err := m.Predict(ctx, b)
	return p[s.RelativeSeat(seat)], err
}

type ValueSample struct {
	Boundary
	Winner int
}

func (s ValueSample) Example() Example {
	var target Targets
	target[s.Winner] = 1
	return Example{Observation: s.Observation, Target: target[:], Iteration: 1}
}

// ValueRoot labels every visited continuation boundary of one unchanged
// self-play profile with that tournament's winner. Hand one is excluded:
// it's never evaluated as a continuation leaf.
func ValueRoot(ctx context.Context, rules poker.Rules, seed uint64, profile Table,
	c *Counters, emit func(ValueSample) error,
) error {
	s := poker.New(rules, seed)
	r := poker.RNG(poker.Seed(seed, 45))
	type opening struct {
		b     Boundary
		actor int
	}
	var boundaries []opening
	for !s.Terminal() {
		next, err := act(ctx, s, profile, r, c)
		if err != nil {
			return err
		}
		if next.Hand != s.Hand && !next.Terminal() {
			b, err := PublicBoundary(next)
			if err != nil {
				return err
			}
			boundaries = append(boundaries, opening{b, next.Actor})
		}
		s = next
	}
	c.Games.Add(1)
	for _, item := range boundaries {
		winner := (s.Winner() - item.actor + poker.Seats) % poker.Seats
		c.Examples.Add(1)
		if err := emit(ValueSample{item.b, winner}); err != nil {
			return err
		}
	}
	return nil
}

// Brier is the multiclass squared probability error, summed over seats.
func Brier(p [poker.Seats]float64, winner int) float64 {
	p[winner]--
	var sum float64
	for _, x := range p {
		sum += x * x
	}
	return sum
}
