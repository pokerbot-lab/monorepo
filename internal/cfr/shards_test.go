package cfr

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/parquet-go/parquet-go"
)

func TestParquetShardsAndBudget(t *testing.T) {
	root := func(_ context.Context, i int, emit func(Example) error) error {
		return emit(Example{Observation: []byte{byte(i)}, Target: []float32{0, 0.5, -0.5, 0, 0, 0}, Iteration: 1})
	}
	dir := t.TempDir()
	q := &DatasetBudget{Limit: 1 << 20}
	var counts Counters
	paths, err := Shards(context.Background(), dir, "regret", 3, 2, 2, &counts, q, root)
	if err != nil || len(paths) != 2 {
		t.Fatalf("shards: %v, %v", paths, err)
	}
	var bytes int64
	for i, file := range paths {
		info, err := os.Stat(file)
		if err != nil {
			t.Fatal(err)
		}
		bytes += info.Size()
		rows, err := parquet.ReadFile[Example](file)
		if err != nil || len(rows) != 2-i {
			t.Fatalf("read shard %d: %d rows, %v", i, len(rows), err)
		}
		if rows[0].Observation[0] != byte(2*i) || rows[0].Target[1] != 0.5 {
			t.Fatal("corrupted example")
		}
	}
	if bytes != q.Used() || counts.Roots.Load() != 3 || counts.Shards.Load() != 2 {
		t.Fatal("incorrect shard accounting")
	}

	q = &DatasetBudget{Limit: 1}
	if _, err := Shards(context.Background(), dir, "over", 1, 1, 1, &Counters{}, q, root); err == nil {
		t.Fatal("accepted writes over budget")
	}
	if q.Used() != 0 {
		t.Fatal("failed shard counted toward committed bytes")
	}
	if files, _ := filepath.Glob(filepath.Join(dir, "*over*")); len(files) != 0 {
		t.Fatalf("failed shard leaked files: %v", files)
	}
}
