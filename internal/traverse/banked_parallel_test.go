package traverse

import (
	"context"
	"fmt"
	"os"
	"reflect"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	coreobs "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func bankedTreeFixture(t *testing.T, n int) (*wire.TraverseJob, map[string]*wire.Model) {
	t.Helper()
	j, models := chipTestJob(t, 2)
	j.BankedHandRegret = true
	j.Models = j.Models[1:]
	delete(models, "hero-advantage")
	for _, m := range j.Models {
		m.Head, m.StableAdvantageInference = "advantage", true
	}
	j.Roots = make([]*wire.TraverseRoot, n)
	for i := range n {
		hand := &wire.TraverseHandStart{Hand: uint32(1 + i%15), Clock: uint32(30 * (i % 15)), Stacks: []uint32{500, 600, 400}}
		if i%3 == 0 {
			hand.Stacks = []uint32{500, 0, 1000}
		}
		j.Roots[i] = &wire.TraverseRoot{Seed: poker.Seed(44, uint64(i)), Seat: 0, ModelIds: []string{"p0", "p1", "p2"}, BankedHand: hand}
	}
	return j, models
}

func TestBankedTreeLeaseUses64IndependentSlotsAndKeepsOrder(t *testing.T) {
	const trees = 64
	j, models := bankedTreeFixture(t, trees+4)
	var want, got []cfr.Example
	ref, err := ExecuteParallel(t.Context(), j, chipTestPredict, 4, 0, func(e cfr.Example) error {
		want = append(want, e)
		return nil
	})
	if err != nil || len(want) == 0 {
		t.Fatalf("legacy banked result: %v / %v", ref, err)
	}
	// The first query of every active tree waits for all 64 credits to be
	// in use. A worker that keeps doing one tree per shard cannot pass.
	gate := make(chan struct{})
	var calls atomic.Int64
	hold := neural.PredictFunc(func(ctx context.Context, m *wire.Model, obs []byte) (neural.Vector, error) {
		if n := calls.Add(1); n <= trees {
			if n == trees {
				close(gate)
			}
			select {
			case <-gate:
			case <-ctx.Done():
				return neural.Vector{}, ctx.Err()
			}
		}
		return chipTestPredict(ctx, m, obs)
	})
	s := NewBankedTreeServer(hold, 4, 0, trees, 2)
	client := pipe(t, s)
	ctx, cancel := context.WithTimeout(t.Context(), 8*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		stats, err := s.Run(ctx, j, models, func(e cfr.Example) error {
			got = append(got, e)
			return nil
		})
		if err == nil && !proto.Equal(ref, stats) {
			err = fmt.Errorf("parallel receipt differs: %v / %v", ref, stats)
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(want, got) || s.Stats().PeakInFlight != trees {
		t.Fatalf("changed the ordered output or exceeded credits: %d/%d rows, peak %d, %v",
			len(got), len(want), s.Stats().PeakInFlight, err)
	}
}

func TestParallelBankedDepthAbortDoesNotCountOrPublishRows(t *testing.T) {
	j, _ := bankedTreeFixture(t, 1)
	root := j.Roots[0]
	root.BankedHand = &wire.TraverseHandStart{Hand: 1, Stacks: []uint32{500, 500, 500}}
	// Fail at an opponent decision immediately after hero's all-in.
	// Earlier serial branches have already staged training observations.
	var calls atomic.Int64
	p := neural.PredictFunc(func(ctx context.Context, m *wire.Model, obs []byte) (neural.Vector, error) {
		calls.Add(1)
		var o coreobs.Observation
		if err := proto.Unmarshal(obs, &o); err != nil {
			return neural.Vector{}, err
		}
		if len(o.History) == 6 && o.History[3] == 500 {
			return neural.Vector{}, cfr.ErrFullRegretDepth
		}
		return chipTestPredict(ctx, m, obs)
	})
	counts, err := ExecuteScheduled(t.Context(), j, p, 4, 0, 64, func(cfr.Example) error {
		return fmt.Errorf("aborted tree leaked a row")
	})
	if err != nil || counts.GetExamples() != 0 || counts.GetRoots() != 1 ||
		counts.GetMatchedHand().GetAbortedRoots() != 1 || counts.GetMatchedHand().GetSettledLeaves() != 0 ||
		!reflect.DeepEqual(counts.GetBankedDecisionPlayers(), []uint32{0}) || calls.Load() <= 10 {
		t.Fatalf("incorrect atomic depth receipt: %v (%d calls), %v", counts, calls.Load(), err)
	}
	for _, n := range counts.TraversalActions.TreeOpponents {
		if n != 0 {
			t.Fatal("aborted tree leaked sampled actions")
		}
	}
}

func TestBankedTreeFullCapacity(t *testing.T) {
	if os.Getenv("POKERLAB_TEST_TREE_LOAD") != "1" {
		t.Skip("opt-in stress test for 8192 simultaneous inference requests")
	}
	const shards, trees = 128, 64
	j, models := bankedTreeFixture(t, trees)
	saturated := make(chan struct{})
	var calls atomic.Int64
	p := neural.PredictFunc(func(ctx context.Context, _ *wire.Model, _ []byte) (neural.Vector, error) {
		if calls.Add(1) == shards*trees {
			close(saturated)
		}
		<-ctx.Done()
		return neural.Vector{}, ctx.Err()
	})
	s := NewBankedTreeServer(p, 4, 0, trees, 2)
	client := pipe(t, s)
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	var wg sync.WaitGroup
	defer func() {
		cancel()
		wg.Wait()
	}()
	stopped := make(chan error, 2*shards)
	for range shards {
		wg.Go(func() {
			_, err := s.Run(ctx, j, models, func(cfr.Example) error { return fmt.Errorf("blocked tree emitted a row") })
			stopped <- err
		})
		wg.Go(func() { stopped <- WorkOnce(ctx, client) })
	}
	select {
	case <-saturated:
		if peak := s.Stats().PeakInFlight; peak != MaxActiveRoots {
			t.Fatalf("got %d simultaneous requests, want %d", peak, MaxActiveRoots)
		}
	case err := <-stopped:
		t.Fatalf("lease ended before reaching 8192 simultaneous requests: %v (peak %d)", err, s.Stats().PeakInFlight)
	case <-ctx.Done():
		t.Fatalf("could not reach 8192 simultaneous requests: %v (peak %d)", ctx.Err(), s.Stats().PeakInFlight)
	}
}
