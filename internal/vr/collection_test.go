package vr

import (
	"encoding/json"
	"reflect"
	"testing"
)

func TestCollectionSurvivesWorkerCountAndShardPartitionChanges(t *testing.T) {
	rules := testRules(t)
	c := Collection{Seed: 121, Iteration: 3, Workers: 1, MaxHands: 1024, MaxActions: 16384, MaxHandDecisions: 128}
	once := func() []ScheduledStart {
		pool, err := c.CollectSources(t.Context(), rules, 6, 32, 8, alwaysCall)
		if err != nil {
			t.Fatal(err)
		}
		starts, err := pool.Schedule(60, 3, 9533)
		if err != nil {
			t.Fatal(err)
		}
		return starts
	}
	one := once()
	c.Workers = 7
	many := once()
	if !reflect.DeepEqual(one, many) {
		t.Fatal("source merge depends on worker count")
	}
	rows := func(shard int) []string {
		out := make([]string, 0, len(one))
		for i := 0; i < len(one); i += shard {
			err := c.Episodes(t.Context(), rules, one[i:min(i+shard, len(one))], i, .6, alwaysCall, nil,
				func(index int, ep Episode) error {
					if index != len(out) {
						t.Fatalf("out-of-order root: %d != %d", index, len(out))
					}
					// Observations and rows are serializable without exposing simulator state.
					data, err := json.Marshal(ep)
					out = append(out, string(data))
					return err
				})
			if err != nil {
				t.Fatal(err)
			}
		}
		return out
	}
	parallel := rows(13)
	c.Workers = 1
	if !reflect.DeepEqual(parallel, rows(len(one))) {
		t.Fatal("episode outputs changed with concurrency or shard bounds")
	}
}
