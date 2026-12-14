package traverse

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func fullRegretJob(t *testing.T) *wire.TraverseJob {
	t.Helper()
	p, err := json.Marshal(poker.Rules{ID: "full-wire-tree", StartingStack: 5, LevelSeconds: 9,
		ActionSeconds: 1, HandOverheadSeconds: 1, Levels: [][2]int{{1, 2}, {2, 4}, {5, 10}, {15, 15}}})
	if err != nil {
		t.Fatal(err)
	}
	j := &wire.TraverseJob{Shard: "full-regret", Kind: "regret", RulesJson: p, Iteration: 2, FullTournamentRegret: true}
	for i := range 12 {
		j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: uint64(i + 1), Seat: int32(i % 3), ModelIds: []string{"", "", ""}})
	}
	return j
}

func TestFullRegretLeaseMatchesInline(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	j := fullRegretJob(t)
	var want, got []cfr.Example
	stats, err := Execute(ctx, j, nil, func(row cfr.Example) error { want = append(want, row); return nil })
	if err != nil || stats.GetFullRegret().GetMaxLabelHand() < 2 || stats.GetExamples() < sampleChunk {
		t.Fatalf("fixture did not visit a later hand: %v / %v", stats, err)
	}
	server := NewScheduledServer(nil, 8, 16)
	client := pipe(t, server)
	done := make(chan error, 1)
	go func() {
		s, err := server.Run(ctx, j, nil, func(row cfr.Example) error { got = append(got, row); return nil })
		if err == nil && !proto.Equal(s, stats) {
			err = errors.New("commit receipt changed on the wire")
		}
		done <- err
	}()
	if err := WorkOnce(ctx, client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(want, got) {
		t.Fatalf("the full lease changed the terminal targets or row order: %v", err)
	}
}

func TestGuardedFullRegretSchedulingKeepsExactRows(t *testing.T) {
	j := fullRegretJob(t)
	j.FullRegretMaxHands, j.FullRegretMaxActions = 512, 2048
	run := func(workers int) ([]cfr.Example, *wire.TraverseCounts) {
		t.Helper()
		var rows []cfr.Example
		s, err := ExecuteParallel(t.Context(), j, nil, workers, 0, func(e cfr.Example) error {
			rows = append(rows, e)
			return nil
		})
		if err != nil || s.GetFullRegret().GetMaxLabelHand() < 2 {
			t.Fatalf("invalid guarded fixture: %v / %v", s, err)
		}
		return rows, s
	}
	a, x := run(1)
	b, y := run(6)
	if !proto.Equal(x, y) || !reflect.DeepEqual(a, b) {
		t.Fatal("parallelism changed the regrets, row order or receipt")
	}
	j.FullRegretMaxActions = 1
	s, err := ExecuteParallel(t.Context(), j, nil, 4, 0, func(cfr.Example) error {
		return errors.New("an aborted root must not emit")
	})
	if err != nil || s.GetFullRegret().GetAbortedRoots() != uint64(len(j.Roots)) || s.GetExamples() != 0 {
		t.Fatalf("incomplete root reached replay: %v / %v", s, err)
	}
}

func TestAtomicForkOverlapsAndDiscardsSuccessfulSibling(t *testing.T) {
	ctx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	var started atomic.Int32
	ready := make(chan struct{})
	received := 0
	err := terminalBranches(2)(ctx, 2, func(ctx context.Context, i int, emit func(cfr.Example) error) error {
		if started.Add(1) == 2 {
			close(ready)
		}
		select {
		case <-ready:
		case <-ctx.Done():
			return ctx.Err()
		}
		if err := emit(cfr.Example{Observation: []byte{byte(i)}, Target: []float32{1}, Iteration: 1}); err != nil {
			return err
		}
		if i == 1 {
			return cfr.ErrFullRegretDepth
		}
		return nil
	}, func(cfr.Example) error { received++; return nil })
	if !errors.Is(err, cfr.ErrFullRegretDepth) || received != 0 || terminalScratch.Used() != 0 {
		t.Fatalf("root lost its atomic contract: %v / %d rows / %d bytes", err, received, terminalScratch.Used())
	}
}

func BenchmarkTerminalForkScheduling(b *testing.B) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		b.Fatal(err)
	}
	const seed = 2
	seat := poker.New(rules, seed).Actor
	limits := cfr.FullRegretLimits{Hands: 512, Actions: 2048}
	table := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	for _, workers := range []int{1, 4} {
		b.Run(fmt.Sprintf("workers_%d", workers), func(b *testing.B) {
			var nodes, completed uint64
			for b.Loop() {
				ctx, cancel := context.WithTimeout(b.Context(), 3*time.Second)
				c := &cfr.Counters{}
				root, err := cfr.TerminalRegretRoot(ctx, rules, seed, seat, 1, table, limits,
					terminalBranches(workers), c, func(cfr.Example) error { return nil })
				cancel()
				nodes += c.Nodes.Load()
				if err == nil && root.Reached {
					completed++
				} else if !errors.Is(err, context.DeadlineExceeded) {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(nodes)/float64(b.N), "visited-nodes/root")
			b.ReportMetric(float64(completed)/float64(b.N), "completed/root")
		})
	}
}

// This measures one real Spin tree without model calls or dataset I/O.
// The branch scheduler is the same bounded fan-out, but its sink discards
// rows; an incomplete tree cannot publish data.
func BenchmarkTerminalTreeCompute(b *testing.B) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		b.Fatal(err)
	}
	rules.ExactBlindClock = true
	const seed = 2
	limit := 5 * time.Minute
	if value := os.Getenv("POKERLAB_TREE_BENCH_TIMEOUT"); value != "" {
		limit, err = time.ParseDuration(value)
		if err != nil || limit <= 0 {
			b.Fatalf("invalid POKERLAB_TREE_BENCH_TIMEOUT %q", value)
		}
	}
	start := poker.New(rules, seed)
	seat := start.Actor
	table := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
	limits := cfr.FullRegretLimits{Hands: cfr.DefaultFullRegretMaxHands, Actions: cfr.DefaultFullRegretMaxActions}
	var nodes, discarded, completed, deadlines, depthAborts uint64
	var workers, peak atomic.Int32
	var rootBranches int
	for b.Loop() {
		ctx, cancel := context.WithTimeout(b.Context(), limit)
		c := &cfr.Counters{}
		var rows atomic.Uint64
		fork := func(ctx context.Context, n int, run cfr.Root, _ func(cfr.Example) error) error {
			rootBranches = n
			return cfr.Parallel(ctx, n, poker.ActionCount, func(ctx context.Context, i int) error {
				active := workers.Add(1)
				defer workers.Add(-1)
				for p := peak.Load(); active > p && !peak.CompareAndSwap(p, active); p = peak.Load() {
				}
				return run(ctx, i, func(cfr.Example) error { rows.Add(1); return nil })
			})
		}
		root, err := cfr.TerminalRegretRoot(ctx, rules, seed, seat, 1, table, limits, fork, c, func(cfr.Example) error {
			rows.Add(1)
			return nil
		})
		cancel()
		nodes += c.Nodes.Load()
		discarded += rows.Load()
		switch {
		case err == nil && root.FullRegret != nil:
			completed++
		case errors.Is(err, context.DeadlineExceeded) && root.FullRegret == nil:
			deadlines++
		case errors.Is(err, cfr.ErrFullRegretDepth) && root.FullRegret == nil:
			depthAborts++
		default:
			b.Fatalf("unexpected traversal result: %+v / %v", root, err)
		}
	}
	b.ReportMetric(float64(nodes)/float64(b.N), "visited-nodes/root")
	b.ReportMetric(float64(discarded)/float64(b.N), "discarded-rows/root")
	b.ReportMetric(float64(completed)/float64(b.N), "completed/root")
	b.ReportMetric(float64(deadlines)/float64(b.N), "timeouts/root")
	b.ReportMetric(float64(depthAborts)/float64(b.N), "depth-aborts/root")
	b.ReportMetric(float64(rootBranches), "top-branches")
	b.ReportMetric(float64(peak.Load()), "peak-workers")
}

func TestFullRegretFailureDoesNotPublishPartialShard(t *testing.T) {
	j := fullRegretJob(t)
	path := filepath.Join(t.TempDir(), "full.parquet")
	budget := &cfr.DatasetBudget{}
	stop := errors.New("canary stopped")
	var received int
	err := cfr.WriteShard(t.Context(), path, budget, func(emit func(cfr.Example) error) error {
		s, err := ExecuteParallel(t.Context(), j, nil, 8, 16, func(row cfr.Example) error {
			received++
			if received == 65 {
				return stop
			}
			return emit(row)
		})
		if s != nil {
			return errors.New("incomplete full tree produced a completion receipt")
		}
		return err
	})
	if !errors.Is(err, stop) || received != 65 || budget.Used() != 0 {
		t.Fatalf("invalid stop, row count or budget: %v, %d, %d", err, received, budget.Used())
	}
	if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("partial shard was published or path check failed: %v", err)
	}
}

func TestFullRegretRejectsCutoffsAndV9Workers(t *testing.T) {
	bad := fullRegretJob(t)
	bad.WideRegretHands = true
	if _, err := Execute(t.Context(), bad, nil, func(cfr.Example) error { return nil }); err == nil {
		t.Fatal("accepted a target-hand cutoff in full tournament mode")
	}

	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	server := NewServer(nil, 4)
	client := pipe(t, server)
	done := make(chan error, 1)
	j := fullRegretJob(t)
	go func() {
		_, err := server.Run(ctx, j, nil, func(cfr.Example) error { return nil })
		done <- err
	}()
	stream, err := client.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := stream.Send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Ready{Ready: commonRolloutVersion}}); err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Recv(); !errors.Is(err, io.EOF) {
		t.Fatalf("v9 interpreted v10's full-tree lease: %v", err)
	}
	if err := <-done; err == nil || err.Error() != "full tournament regret requires a v10 traverser; update the worker" {
		t.Fatalf("wrong negotiation error: %v", err)
	}
}
