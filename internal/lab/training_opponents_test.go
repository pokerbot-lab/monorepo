package lab

import (
	"reflect"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/wire"
)

func TestTrainingOpponentAssignmentPinsStylesWithoutNeuralModelIDs(t *testing.T) {
	m := &wire.Model{Id: "original-pinned-model", Head: "advantage", Path: "/tmp/original.pt"}
	p := datasetPlan{root: func(i int) rootPlan {
		return rootPlan{poker.Seed(42, uint64(i)), i % poker.Seats, uniformTable(m)}
	}}
	control, _ := p.job("same", "regret", nil, 3, 0, 256)
	p.trainingOpponents = &trainingOpponentDraws{}
	zero, _ := p.job("same", "regret", nil, 3, 0, 256)
	if !proto.Equal(control, zero) {
		t.Fatal("zero share changed an immutable descriptor")
	}
	p.trainingOpponents = &trainingOpponentDraws{share: .30}
	job, models := p.job("same", "regret", nil, 3, 0, 256)
	got := p.trainingOpponents.report()
	if len(models) != 1 || models[m.Id] != m || !got.valid(256, .30) || got.Roots == 0 || got.Seats == 0 {
		t.Fatalf("invalid overlay report or neural sources: %+v", got)
	}
	for i, row := range job.Roots {
		if row.Seed != control.Roots[i].Seed || row.Seat != control.Roots[i].Seat || row.ModelIds[row.Seat] != m.Id {
			t.Fatal("overlay changed the root, focal seat or focal checkpoint")
		}
		for seat, id := range row.ModelIds {
			if len(row.TrainingOpponents) == 0 || row.TrainingOpponents[seat] == "" {
				if id != m.Id {
					t.Fatal("unmodified seat lost the underlying checkpoint")
				}
			} else if id != "" || int(row.Seat) == seat {
				t.Fatal("scripted agent exposed a model ID or occupied the focal seat")
			}
		}
	}
	p.trainingOpponents = &trainingOpponentDraws{share: .30}
	again, _ := p.job("same", "regret", nil, 3, 0, 256)
	if !proto.Equal(job, again) || !reflect.DeepEqual(got, p.trainingOpponents.report()) {
		t.Fatal("replay changed opponent draws or the report")
	}
}

func TestTrainingOpponentStartAndRecoveryVersion(t *testing.T) {
	o := Options{TrainingOpponentShare: .3, TrainingOpponentStart: 3}
	if o.hasTrainingOpponents(2) || !o.hasTrainingOpponents(3) || recoveryVersionFor(o) == recoveryVersion {
		t.Fatal("wrong start generation or v3 API could resume a v4 training plan")
	}
}
