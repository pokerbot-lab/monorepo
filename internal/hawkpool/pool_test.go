package hawkpool

import (
	"bufio"
	"encoding/json"
	"net"
	"testing"

	"pokerlab/internal/batchbroker"
)

func TestDistinctParticleMisses(t *testing.T) {
	client, server := net.Pipe()
	defer client.Close()
	defer server.Close()
	p := &Pool{conn: client, r: bufio.NewReader(client)}
	o := p.Oracle("test")
	count := make(chan int, 2)
	go func() {
		dec := json.NewDecoder(server)
		enc := json.NewEncoder(server)
		for {
			var r request
			if dec.Decode(&r) != nil {
				return
			}
			count <- len(r.Obs)
			resp := response{}
			for _, key := range r.Obs {
				v := make([]float32, 10)
				v[9] = float32(key[0])
				resp.Rows = append(resp.Rows, v)
			}
			if enc.Encode(resp) != nil {
				return
			}
		}
	}()
	for _, tc := range []struct {
		keys, want string
		misses     int
	}{
		{"apapa", "YcYcY", 2}, {"pjpaj", "cacYa", 1},
	} {
		req := make([]batchbroker.Request, len(tc.keys))
		for i := range req {
			req[i].Observation = []byte{tc.keys[i]}
		}
		res, err := o.InferBatch(t.Context(), req)
		if err != nil {
			t.Fatal(err)
		}
		if n := <-count; n != tc.misses {
			t.Fatal(n)
		}
		for i, r := range res {
			if r.Values[9] != float32(tc.want[i]) {
				t.Fatal(i, r)
			}
		}
	}
}
