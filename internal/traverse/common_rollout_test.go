package traverse

import (
	"bytes"
	"context"
	"errors"
	"io"
	"reflect"
	"testing"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func commonRNGJob(t *testing.T) *wire.TraverseJob {
	j := job(t)
	j.Kind, j.WideRegretHands, j.LateRegretCoverage, j.Teachers, j.Roots = "regret", true, true, nil, nil
	for i := range 32 {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(i + 101), Seat: int32(i % 3),
			ModelIds: []string{"", "", ""}, LateCoverageMode: int32(cfr.LateRegretStratum(i))})
	}
	return j
}

func TestCommonRolloutRNGOnlyChangesContinuationAndSurvivesLease(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
	defer cancel()
	j := commonRNGJob(t)
	var baseline, coupled, leased []cfr.Example
	before, err := Execute(ctx, j, nil, func(e cfr.Example) error { baseline = append(baseline, e); return nil })
	if err != nil {
		t.Fatal(err)
	}
	j.CommonRolloutRng = true
	after, err := Execute(ctx, j, nil, func(e cfr.Example) error { coupled = append(coupled, e); return nil })
	if err != nil {
		t.Fatal(err)
	}
	if !after.CommonRolloutRng || before.CommonRolloutRng || before.Cuts != after.Cuts || before.Cuts == 0 ||
		len(coupled) != len(baseline) || reflect.DeepEqual(coupled, baseline) {
		t.Fatalf("invalid matched rollout budgets or unchanged targets: %v / %v", before, after)
	}
	for i := range coupled {
		if coupled[i].Iteration != baseline[i].Iteration || !bytes.Equal(coupled[i].Observation, baseline[i].Observation) {
			t.Fatalf("expanded-hand row %d changed", i)
		}
	}

	s := NewScheduledServer(nil, 4, 12)
	client := pipe(t, s)
	done := make(chan error, 1)
	go func() {
		got, err := s.Run(ctx, j, nil, func(e cfr.Example) error { leased = append(leased, e); return nil })
		if err == nil && (!got.CommonRolloutRng || got.ParallelRollouts == 0 || got.Nodes != after.Nodes || got.Cuts != after.Cuts) {
			err = errors.New("v9 traversal changed the coupled rollout or did not run it in parallel")
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(leased, coupled) {
		t.Fatalf("leased row order or targets differ: %v", err)
	}
}

func TestV8WorkerCannotSilentlyIgnoreCommonRolloutRNG(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	s := NewServer(nil, 1)
	client := pipe(t, s)
	j := commonRNGJob(t)
	j.CommonRolloutRng = true
	done := make(chan error, 1)
	go func() {
		_, err := s.Run(ctx, j, nil, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: lateRegretVersion}}); err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("v8 was given a common-RNG lease: %v", err)
	}
	if err := <-done; err == nil || err.Error() != "common rollout RNG requires a v9 traverser; update the worker" {
		t.Fatalf("unexpected negotiation error: %v", err)
	}
}
