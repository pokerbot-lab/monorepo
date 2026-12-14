package traverse

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"sync/atomic"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func TestHandChipLeaseKeepsRowsAndSettlement(t *testing.T) {
	j := fullRegretJob(t)
	j.FullTournamentRegret, j.HandChipRegret, j.WideRegretHands = false, true, true
	var want, got []cfr.Example
	a, err := Execute(t.Context(), j, nil, func(e cfr.Example) error { want = append(want, e); return nil })
	if err != nil || a.GetChipRegret().GetSettledLeaves() <= a.GetRoots() {
		t.Fatalf("invalid serial hand shard: %v / %v", a, err)
	}
	s := NewScheduledServer(nil, 6, 9)
	client := pipe(t, s)
	done := make(chan error, 1)
	go func() {
		b, err := s.Run(t.Context(), j, nil, func(e cfr.Example) error { got = append(got, e); return nil })
		if err == nil && !proto.Equal(a, b) {
			err = fmt.Errorf("inconsistent receipts: %v / %v", a, b)
		}
		done <- err
	}()
	if err := WorkOnce(t.Context(), client); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil || !reflect.DeepEqual(want, got) {
		t.Fatalf("parallel gRPC traversal changed labels or order: %v", err)
	}
}

// Same 10,240 attempts in five interleaved slots. CPU-only hot path; no
// managed artifact I/O or fit. The late schedule matches the new recipe.
func BenchmarkHandChipCohort(b *testing.B) {
	rules, err := poker.LoadRules("../../config/spin3x4.json")
	if err != nil {
		b.Fatal(err)
	}
	rules.ExactBlindClock = true
	raw, err := json.Marshal(rules)
	if err != nil {
		b.Fatal(err)
	}
	const slots, roots, span = 5, 2048, 32
	var jobs []*wire.TraverseJob
	for part := range roots / span {
		for slot := range slots {
			j := &wire.TraverseJob{Kind: "regret", Iteration: 1, RulesJson: raw, WideRegretHands: true,
				LateRegretCoverage: true, ExactBlindClock: true, HandChipRegret: true}
			for i := part * span; i < (part+1)*span; i++ {
				j.Roots = append(j.Roots, &wire.TraverseRoot{Seed: poker.Seed(790712333, 850, 1, uint64(slot), uint64(i), 2),
					Seat: int32(i % 3), ModelIds: []string{"", "", ""}, LateCoverageMode: int32(cfr.LateRegretStratum(i))})
			}
			jobs = append(jobs, j)
		}
	}
	for _, workers := range []int{1, 4, 16} {
		b.Run(fmt.Sprint(workers), func(b *testing.B) {
			var reached, nodes, rows atomic.Uint64
			for b.Loop() {
				err := cfr.Parallel(b.Context(), len(jobs), workers, func(ctx context.Context, i int) error {
					s, err := ExecuteParallel(ctx, jobs[i], nil, 4, 0, func(cfr.Example) error { return nil })
					if err == nil {
						for _, n := range s.RegretHandReached {
							reached.Add(n)
						}
						nodes.Add(s.Nodes)
						rows.Add(s.Examples)
					}
					return err
				})
				if err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(slots*roots, "attempts/cohort")
			b.ReportMetric(float64(reached.Load())/float64(b.N), "reached/cohort")
			b.ReportMetric(float64(nodes.Load())/float64(b.N), "nodes/cohort")
			b.ReportMetric(float64(rows.Load())/float64(b.N), "rows/cohort")
		})
	}
}
