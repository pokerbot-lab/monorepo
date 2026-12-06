package poker

import (
	"testing"

	"google.golang.org/protobuf/proto"
)

func TestBaselineViewIsPrivateToBeneficiary(t *testing.T) {
	rules, err := LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	rules.ExactBlindClock = true
	s := New(rules, 502)
	beneficiary := s.Actor
	for s.Street == 0 {
		s, err = s.NextInHand(Action{Kind: CheckCall})
		if err != nil {
			t.Fatal(err)
		}
	}
	if s.Actor == beneficiary {
		s, err = s.NextInHand(Action{Kind: CheckCall})
		if err != nil {
			t.Fatal(err)
		}
	}
	q, ok := s.BaselineObservation(beneficiary)
	actor, okActor := s.BaselineObservation(s.Actor)
	if !ok || !okActor || q.RelativeActor == 0 || q.RelativeActor != relativeSeat(beneficiary, s.Actor) ||
		actor.RelativeActor != 0 || !proto.Equal(actor.View, s.Observation()) {
		t.Fatal("baseline perspective or existing decision observation changed")
	}
	_, legal := s.Grid()
	if q.View.Legal != uint32(legal) || q.View.Globals[9] != int32(s.ToCall()) ||
		q.View.Globals[16] != int32(s.Players[beneficiary].Stack) || q.View.History[0] != 0 {
		t.Fatalf("mixed actor and beneficiary public fields: %+v", q.View)
	}
	gotCards := canonicalCards(s.holes[beneficiary], s.board[:3])
	for i := range gotCards {
		if q.View.Cards[i] != gotCards[i] {
			t.Fatal("critic received wrong private or public cards")
		}
	}
	other := s
	other.seed = ^s.seed
	for i := range Seats {
		if i != beneficiary {
			other.holes[i] = [2]Card{Card((int(s.holes[i][0]) + 3) % 52), Card((int(s.holes[i][1]) + 5) % 52)}
		}
	}
	other.board[3], other.board[4] = 18, 30
	got, ok := other.BaselineObservation(beneficiary)
	if !ok || q.RelativeActor != got.RelativeActor || !proto.Equal(got.View, q.View) {
		t.Fatal("critic view leaked hidden opponent cards, future cards or seed")
	}
	if _, ok := s.BaselineObservation(Seats); ok {
		t.Fatal("accepted a non-existent seat")
	}
	dead := s
	dead.Players[beneficiary].Finish = Seats
	if _, ok := dead.BaselineObservation(beneficiary); ok {
		t.Fatal("accepted a previously eliminated seat")
	}
}

func TestTournamentHandWalkMatchesOriginalEngine(t *testing.T) {
	r, err := LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	var forced, inherited bool
	for seed := uint64(1); seed <= 30; seed++ {
		old := New(r, seed)
		b, walked := FirstTournamentHand(r, seed)
		for b.Hand != 0 {
			if b.Hand != walked.Hand || !b.Valid(r, b.Button) {
				t.Fatalf("lost or invalid public opening: %+v", b)
			}
			inherited = inherited || b.Active() == 2
			forced = forced || walked.Terminal()
			for !walked.Terminal() {
				if walked.Hand != old.Hand || walked.Actor != old.Actor ||
					!proto.Equal(walked.Observation(), old.Observation()) {
					t.Fatalf("hand walk differs from original at seed %d, hand %d", seed, b.Hand)
				}
				a := Action{Kind: CheckCall}
				walked, err = walked.NextInHand(a)
				if err != nil {
					t.Fatal(err)
				}
				old, err = old.Next(a)
				if err != nil {
					t.Fatal(err)
				}
			}
			previous := b.Hand
			b, walked, err = walked.FollowingTournamentHand()
			if err != nil || b.Hand != 0 && b.Hand != previous+1 {
				t.Fatalf("skipped a hand after %d: %+v (%v)", previous, b, err)
			}
		}
		if walked.Winner() != old.Winner() || walked.Players != old.Players {
			t.Fatalf("different tournament settlement for seed %d", seed)
		}
	}
	if !forced || !inherited {
		t.Fatalf("did not exercise forced hands and inherited HU: %v / %v", forced, inherited)
	}
}
