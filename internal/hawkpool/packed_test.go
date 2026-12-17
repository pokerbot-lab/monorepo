package hawkpool

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
	"time"

	"github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/batchbroker"
)

func testRows(t *testing.T, n int) []batchbroker.Request {
	t.Helper()
	r, err := game.LoadRules("../../config/spin3x4-live.json")
	if err != nil {
		t.Fatal(err)
	}
	r.Grid10 = true
	rows := make([]batchbroker.Request, n)
	for i := range rows {
		s := game.New(r, uint64(143+i))
		for range i % 11 {
			s, err = s.NextInHand(game.Action{Kind: game.CheckCall})
			if err != nil {
				t.Fatal(err)
			}
		}
		rows[i].Observation, err = proto.Marshal(s.Observation())
		if err != nil {
			t.Fatal(err)
		}
	}
	return rows
}

func TestPackedLayout(t *testing.T) {
	rows := testRows(t, 2)
	b, buf, err := pack([]string{string(rows[0].Observation), string(rows[1].Observation)})
	if err != nil {
		t.Fatal(err)
	}
	if b.Steps != 1 || b.Actions != 10 || len(buf) != 2*(56+48+144+1+10) ||
		binary.LittleEndian.Uint64(buf) != uint64(b.Cards[0]) ||
		binary.LittleEndian.Uint32(buf[2*(56+48)+7*4:]) != math.Float32bits(20) ||
		buf[len(buf)-22] != 1 || buf[len(buf)-21] != 0 || buf[len(buf)-11] != 1 {
		t.Fatal("incorrect tensor layout or mask")
	}
}

// Compare both transports through one daemon, forcing misses without reloading
// the policy. Include empty and padded histories and a split at 512 rows.
func TestPackedParity(t *testing.T) {
	model := os.Getenv("HAWK_BENCH_POLICY")
	if model == "" {
		t.Skip("set HAWK_BENCH_POLICY and HAWK_POOL_SOCKET")
	}
	p, err := Dial(os.Getenv("HAWK_POOL_SOCKET"))
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for _, n := range []int{1, 64, 128, 256, 512, 513} {
		rows := testRows(t, n)
		var ref []batchbroker.Response
		var times [2]time.Duration
		var delta float64
		repeats := 1
		if os.Getenv("HAWK_BENCH_TIMING") == "1" {
			repeats = 12
		}
		for it := 0; it <= repeats; it++ {
			for j := range 2 {
				k := (j + it) % 2
				p.packed = k == 1
				start := time.Now()
				res, err := p.Oracle(model).InferBatch(t.Context(), rows)
				if err != nil {
					t.Fatal(err)
				}
				if it != 0 {
					times[k] += time.Since(start)
				}
				if ref == nil {
					ref = res
				}
				for i, r := range res {
					for a, v := range r.Values {
						delta = max(delta, math.Abs(float64(v-ref[i].Values[a])))
					}
				}
			}
		}
		if !(delta < 1e-5) {
			t.Fatal(n, delta)
		}
		t.Logf("rows=%d json=%v packed=%v max_delta=%.3g", n, times[0]/time.Duration(repeats), times[1]/time.Duration(repeats), delta)
	}
}
