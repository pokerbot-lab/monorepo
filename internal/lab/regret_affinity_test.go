package lab

import (
	"context"
	"slices"
	"testing"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

func TestRegretCohortsPreserveRootRolesAndUseOneDescriptorLayout(t *testing.T) {
	current := &wire.Model{Id: "current", Head: "advantage"}
	a := &wire.Model{Id: "a", Head: "policy"}
	b := &wire.Model{Id: "b", Head: "policy"}
	roots := make([]rootPlan, 14)
	for i := range roots {
		seat := i % poker.Seats
		left, right := a, b
		if i%2 == 0 {
			left, right = b, a
		}
		if i >= 12 {
			left, right = current, current
		}
		table := uniformTable(current)
		table[(seat+1)%poker.Seats], table[(seat+2)%poker.Seats] = left, right
		roots[i] = rootPlan{seed: uint64(i), seat: seat, table: table}
	}
	plan := datasetPlan{root: func(i int) rootPlan { return roots[i] }}
	grouped, control, info, err := regretCohorts(plan, len(roots), 2)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 3, 6, 1, 4, 2, 5}; !slices.Equal(control, want) || grouped.shardOrder != nil {
		t.Fatalf("unexpected admission schedules: %v %v", control, grouped.shardOrder)
	}
	wantCohorts := []RegretCohort{{"a", 6, 3}, {"b", 6, 3}, {"", 2, 1}}
	if !slices.Equal(info.Cohorts, wantCohorts) || len(info.RootOrderSHA256) != 64 {
		t.Fatalf("bad layout metadata: %+v", info)
	}
	wantSeeds := []int{1, 3, 5, 7, 9, 11, 0, 2, 4, 6, 8, 10, 12, 13}
	for i, seed := range wantSeeds {
		if root := grouped.root(i); root != roots[seed] {
			t.Fatalf("root %d: changed seed, seat or composition: %+v", i, root)
		}
	}
}

func TestRegretCohortsRejectASecondPolicyWithoutItsOwnShard(t *testing.T) {
	current := &wire.Model{Id: "current", Head: "advantage"}
	a := &wire.Model{Id: "a", Head: "policy"}
	b := &wire.Model{Id: "b", Head: "policy"}
	plan := datasetPlan{root: func(i int) rootPlan {
		table := uniformTable(current)
		table[1] = a
		if i == 0 {
			table[1] = b
		}
		return rootPlan{seed: uint64(i), table: table}
	}}
	if _, _, _, err := regretCohorts(plan, 8, 4); err == nil {
		t.Fatal("a cohort without any shard cannot participate in the admission comparison")
	}
}

func TestShardAdmissionChangesExecutionButNotParquetOrder(t *testing.T) {
	rules := poker.Rules{ID: "admission-test", StartingStack: 40, LevelSeconds: 2, HandOverheadSeconds: 1,
		ActionSeconds: 1, Levels: [][2]int{{1, 2}, {10, 20}, {40, 80}}}
	ids := []string{"a", "b", "c"}
	models := []*wire.Model{{Id: "a", Head: "advantage"}, {Id: "b", Head: "advantage"}, {Id: "c", Head: "advantage"}}
	root := func(i int) rootPlan { return rootPlan{uint64(i), i, uniformTable(models[i])} }
	run := func(order []int) (RegretFingerprint, []string) {
		t.Helper()
		var seen []string
		b := neural.NewBatcher(t.Context(), neural.Config{BatchSize: 1, QueueSize: 1, MaxWait: time.Millisecond},
			func(_ context.Context, model *wire.Model, rows [][]byte) ([]neural.Vector, error) {
				if len(seen) == 0 || seen[len(seen)-1] != model.Id {
					seen = append(seen, model.Id)
				}
				return make([]neural.Vector, len(rows)), nil
			})
		defer b.Close()
		r := &run{options: Options{Workers: 1, ShardSize: 1, Traverser: "inline", InferenceTimeline: order != nil},
			rules: rules, dir: t.TempDir(), batcher: b, monitor: NewMonitor("test", 1, b)}
		paths, err := r.shards(t.Context(), 1, "test", "regret", len(ids), datasetPlan{root: root, shardOrder: order})
		if err != nil {
			t.Fatal(err)
		}
		inf := r.datasetStages[0].Inference
		if order != nil {
			var rows uint64
			if inf.Timeline == nil || inf.Timeline.IntervalMS != 5000 {
				t.Fatalf("missing optional timeline: %+v", inf)
			}
			for _, slot := range inf.Timeline.Intervals {
				rows += slot.Queries
			}
			if rows == 0 || rows != inf.Queries {
				t.Fatalf("timeline counted %d rows, stage counted %d", rows, inf.Queries)
			}
		} else if inf.Timeline != nil {
			t.Fatal("ordinary run recorded a timeline without enabling it")
		}
		fp, err := fingerprintRegrets(t.Context(), paths)
		if err != nil || fp.Rows == 0 {
			t.Fatalf("bad fixture: %+v %v", fp, err)
		}
		return fp, seen
	}
	a, ordered := run(nil)
	b, permuted := run([]int{2, 0, 1})
	if !slices.Equal(ordered, ids) || !slices.Equal(permuted, []string{"c", "a", "b"}) {
		t.Fatalf("wrong execution order: %v, %v", ordered, permuted)
	}
	if a != b {
		t.Fatalf("admission order changed deterministic shard output: %+v %+v", a, b)
	}
}
