package traverse

import (
	"context"
	"errors"
	"io"
	"reflect"
	"strings"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func scriptedJob(t *testing.T) *wire.TraverseJob {
	t.Helper()
	j := job(t)
	j.Kind, j.Shard, j.Teachers = "regret", "regret-0003-00000", nil
	j.Iteration = 3
	j.Roots = nil
	ids := cfr.TrainingOpponentIDs()
	for i := range 12 {
		seat := i % poker.Seats
		styles := make([]string, poker.Seats)
		styles[(seat+1)%poker.Seats] = ids[i%len(ids)]
		styles[(seat+2)%poker.Seats] = ids[(i+1)%len(ids)]
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seat: int32(seat), Seed: uint64(i), ModelIds: make([]string, poker.Seats),
			TrainingOpponents: styles})
	}
	return j
}

func TestScriptedTrainingDescriptorRejectsUnexpectedRoles(t *testing.T) {
	j := scriptedJob(t)
	for _, tc := range []struct {
		change func(*wire.TraverseJob)
		want   string
	}{
		{func(j *wire.TraverseJob) { j.Kind = "strategy" }, "require a regret rollout table"},
		{func(j *wire.TraverseJob) { j.Roots[0].TrainingOpponents[0] = cfr.TrainingOpponentIDs()[0] }, "focal seat"},
		{func(j *wire.TraverseJob) { j.Roots[0].ModelIds[1] = "other-checkpoint" }, "share a seat with a model"},
		{func(j *wire.TraverseJob) { j.Roots[0].TrainingOpponents[1] = "pressure" }, "unknown training opponent"},
	} {
		bad := proto.CloneOf(j)
		tc.change(bad)
		if _, err := Execute(t.Context(), bad, nil, func(cfr.Example) error { return nil }); err == nil ||
			!strings.Contains(err.Error(), tc.want) {
			t.Fatalf("wanted %q for invalid descriptor, got %v", tc.want, err)
		}
	}
}

func TestScriptedTrainingLeaseMatchesInlineExamples(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
	defer cancel()
	j := scriptedJob(t)
	var expected, got []cfr.Example
	want, err := Execute(ctx, j, nil, func(e cfr.Example) error { expected = append(expected, e); return nil })
	if err != nil || len(expected) == 0 {
		t.Fatalf("invalid fixture: %v", err)
	}
	s := NewScheduledServer(nil, 4, 16)
	client := pipe(t, s)
	done := make(chan error, 1)
	go func() {
		stats, err := s.Run(ctx, j, nil, func(e cfr.Example) error { got = append(got, e); return nil })
		if err == nil && (stats.GetParallelRollouts() == 0 || stats.GetNodes() != want.GetNodes() || stats.GetCuts() != want.GetCuts()) {
			err = errors.New("v4 rollout worker did not reproduce the offline training traversal")
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(got, expected) {
		t.Fatalf("lease changed scripted trajectory or output order: %v, rows %d/%d", err, len(got), len(expected))
	}
}

func TestV3TraverserIsRejectedOnlyForScriptedLeases(t *testing.T) {
	for _, scripted := range []bool{false, true} {
		ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
		s := NewScheduledServer(nil, 2, 2)
		client := pipe(t, s)
		j := scriptedJob(t)
		if !scripted {
			for _, r := range j.Roots {
				r.TrainingOpponents = nil
			}
		}
		done := make(chan error, 1)
		go func() {
			_, err := s.Run(ctx, j, nil, func(cfr.Example) error { return nil })
			done <- err
		}()
		stream, err := client.Connect(ctx)
		if err != nil {
			cancel()
			t.Fatal(err)
		}
		if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: parallelRolloutVersion}}); err != nil {
			cancel()
			t.Fatal(err)
		}
		cmd, err := stream.Recv()
		if scripted {
			if !errors.Is(err, io.EOF) {
				cancel()
				t.Fatalf("old worker was given a scripted job: %v", err)
			}
		} else {
			if err != nil || cmd.GetRolloutWorkers() != 2 || !proto.Equal(cmd.GetJob(), j) {
				cancel()
				t.Fatalf("ordinary v3 rollout no longer works: %v", err)
			}
			if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Completed{
				Completed: &wire.TraverseCounts{Roots: uint64(len(j.Roots))},
			}}); err != nil {
				cancel()
				t.Fatal(err)
			}
		}
		err = <-done
		cancel()
		if scripted && (err == nil || !strings.Contains(err.Error(), "require a v4 traverser")) || !scripted && err != nil {
			t.Fatalf("wrong compatibility check, scripted=%t: %v", scripted, err)
		}
	}
}
