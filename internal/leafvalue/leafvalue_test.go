package leafvalue

import (
	"bytes"
	"math"
	"reflect"
	"testing"

	"pokerlab/internal/cfr"
	"pokerlab/internal/poker"
	"pokerlab/internal/wire"

	"google.golang.org/protobuf/proto"
)

func TestSampleMakesFreshLabelsFromOnePublicBoundary(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, seats := range []int{2, 3} {
		found := false
		for i := range 20 {
			rng := poker.Seed(7813, uint64(i))
			form := [2]cfr.Agent{cfr.Random, cfr.Heuristic("tight")}
			a, foundHere, err := Sample(t.Context(), rules, cfr.Random, form, seats, i, 4, false, rng, &cfr.Counters{})
			if err != nil {
				t.Fatal(err)
			}
			if !foundHere {
				continue
			}
			found = true
			b, ok, err := Sample(t.Context(), rules, cfr.Random, form, seats, i, 4, false, rng, &cfr.Counters{})
			if err != nil || !ok || !reflect.DeepEqual(a, b) || a.Replays() != 4 || a.Boundary.Live&(1<<a.Hero) == 0 {
				t.Fatalf("independent replays are not reproducible: %+v %+v %v", a, b, err)
			}
			rows := 0
			if err := a.Emit(func(e cfr.Example) error {
				rows++
				var o wire.Observation
				if err := proto.Unmarshal(e.Observation, &o); err != nil || o.Legal != 0 || len(o.History) != 0 ||
					o.Globals[0] != 0 || !reflect.DeepEqual(o.Cards, make([]uint32, 7)) {
					t.Fatal("unsettled or hidden state in training data")
				}
				for slot, q := range e.Target {
					if q != 0 && (q != 1 || slot >= poker.Seats || a.Boundary.Live&(1<<slot) == 0) {
						t.Fatalf("invalid winner target %v", e.Target)
					}
				}
				return nil
			}); err != nil || rows != a.Replays() {
				t.Fatalf("expected one row per independently labeled continuation: %d %v", rows, err)
			}
			if seats == 3 {
				three, kept, err := Sample(t.Context(), rules, cfr.Random, form, seats, i, 4, true, rng, &cfr.Counters{})
				if err != nil || kept != (a.Active() == 3) || kept && !reflect.DeepEqual(three, a) {
					t.Fatalf("extra 3-Max starts were selected by something other than public geometry: %v %v", kept, err)
				}
			}
			break
		}
		if !found {
			t.Fatalf("no useful %d-seat fixture", seats)
		}
	}
}

func TestCalibrationMinimizesBrierSeparatelyAndClips(t *testing.T) {
	row := func(live uint8, chips, raw [poker.Seats]float64, wins [poker.Seats]int) Prediction {
		return Prediction{Example: Example{Boundary: cfr.Boundary{Live: live, ChipShare: chips}, Hero: 0, Wins: wins}, Raw: raw}
	}
	hu := row(3, [3]float64{.5, .5, 0}, [3]float64{.9, .1, 0}, [3]int{7, 3, 0})
	three := row(7, [3]float64{.4, .4, .2}, [3]float64{.55, .35, .10}, [3]int{1, 4, 5})
	fit, err := Fit([]Prediction{hu, three})
	if err != nil || math.Abs(fit.HeadsUpWeight-.5) > 1e-12 || fit.ThreeMaxWeight != 0 {
		t.Fatalf("unexpected calibration: %+v %v", fit, err)
	}
	q, err := Measure([]Prediction{hu, three}, fit)
	if err != nil || math.Abs(q.HeadsUp.Chips-.5) > 1e-12 || math.Abs(q.HeadsUp.Calibrated-.42) > 1e-12 ||
		math.Abs(q.HeadsUp.HeroCalibrated-.21) > 1e-12 || q.ThreeMax.Chips != q.ThreeMax.Calibrated ||
		q.Overall.Boundaries != 2 || q.Overall.Labels != 20 || q.Overall.CalibratedDelta == nil {
		t.Fatalf("invalid scoring by independent roots: %+v %v", q, err)
	}
	if _, err := Fit([]Prediction{hu}); err == nil {
		t.Fatal("accepted a calibration without 3-Max")
	}
	hu.Raw[2] = .1
	if _, err := Measure([]Prediction{hu}, fit); err == nil {
		t.Fatal("assigned win probability to an eliminated seat")
	}
}

func TestContinuationProfilesReusePublicInputs(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		t.Fatal(err)
	}
	controls := [2]cfr.Agent{cfr.Random, cfr.Random}
	mixed := [2]cfr.Agent{cfr.TrainingOpponent(cfr.TrainingOpponentIDs()[0]), cfr.Random}
	different := false
	for i := range 32 {
		seed := poker.Seed(4351, uint64(i))
		leaf, ok, err := Capture(t.Context(), rules, cfr.Random, controls, 2, i, false, seed, &cfr.Counters{})
		if err != nil {
			t.Fatal(err)
		}
		if !ok {
			continue
		}
		a, err := leaf.Label(t.Context(), cfr.Random, controls, 8, seed, &cfr.Counters{})
		if err != nil {
			t.Fatal(err)
		}
		b, err := leaf.Label(t.Context(), cfr.Random, mixed, 8, seed, &cfr.Counters{})
		if err != nil || a.Replays() != 8 || b.Replays() != 8 || a.Hero != b.Hero ||
			a.Boundary.Live != b.Boundary.Live || a.Boundary.ChipShare != b.Boundary.ChipShare ||
			!bytes.Equal(a.Boundary.Observation, b.Boundary.Observation) {
			t.Fatalf("profile altered shared root geometry: %+v vs %+v, %v", a, b, err)
		}
		different = different || a.Wins != b.Wins
	}
	if !different {
		t.Fatal("fixture did not exercise different continuation labels")
	}
}

func TestCompareUsesIdenticalHeldOutLabelsAndPairedDeltas(t *testing.T) {
	ex := Example{Boundary: cfr.Boundary{Live: 3, ChipShare: [3]float64{.5, .5}, Observation: []byte("root1")},
		Hero: 0, Wins: [3]int{8, 2}}
	as := []Prediction{{Example: ex, Raw: [3]float64{.8, .2}}, {Example: ex, Raw: [3]float64{.7, .3}}}
	bs := []Prediction{{Example: ex, Raw: [3]float64{.5, .5}}, {Example: ex, Raw: [3]float64{.4, .6}}}
	as[1].Boundary.Observation = []byte("root2")
	bs[1].Boundary.Observation = []byte("root2")
	fit := Calibration{HeadsUpWeight: 1}
	a, err := Measure(as, fit)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Measure(bs, fit)
	if err != nil {
		t.Fatal(err)
	}
	x, err := Compare(as, bs, fit, fit)
	if err != nil || x.HeadsUp.Delta == nil || x.HeadsUp.Hero == nil || x.ThreeMax.Boundaries != 0 ||
		math.Abs(x.HeadsUp.Delta[0]-(a.HeadsUp.Calibrated-b.HeadsUp.Calibrated)) > 1e-12 ||
		math.Abs(x.HeadsUp.Hero[0]-(a.HeadsUp.HeroCalibrated-b.HeadsUp.HeroCalibrated)) > 1e-12 ||
		x.HeadsUp.Hero[0] >= 0 {
		t.Fatalf("incorrect paired quality: %+v %v", x, err)
	}
	bs[1].Wins = [3]int{2, 8}
	if _, err := Compare(as, bs, fit, fit); err == nil {
		t.Fatal("paired result accepted different validation labels")
	}
	bs[1].Wins = as[1].Wins
	bs[1].Boundary.Observation = as[0].Boundary.Observation
	if _, err := Compare(as, bs, fit, fit); err == nil {
		t.Fatal("paired result accepted different validation states")
	}
}
