// Package hawkpool multiplexes many Hawk policy models over one Python
// process. Each model used to cost its own interpreter and CUDA context
// (~700 MB RSS), which added up quickly with a collector that draws from
// current, BR, Hall of Fame and critic checkpoints at once.
package hawkpool

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"sync"

	"github.com/pokerbot-lab/poker-core/abstraction"

	"pokerlab/internal/batchbroker"
)

// Pool is one connection to the shared hawk-daemon.
type Pool struct {
	mu     sync.Mutex
	conn   net.Conn
	r      *bufio.Reader
	seq    int
	packed bool
}

type request struct {
	ID    int      `json:"id"`
	Cmd   string   `json:"cmd"`
	Model string   `json:"model,omitempty"`
	Obs   []string `json:"observations,omitempty"`
	Args  []string `json:"args,omitempty"`
}

type response struct {
	ID    *int        `json:"id"`
	Rows  [][]float32 `json:"rows"`
	Error string      `json:"error"`
	OK    bool        `json:"ok"`
}

// Dial connects to a running hawk-daemon socket.
func Dial(socket string) (*Pool, error) {
	conn, err := net.Dial("unix", socket)
	if err != nil {
		return nil, err
	}
	return &Pool{conn: conn, r: bufio.NewReaderSize(conn, 1<<20), packed: os.Getenv("HAWK_POOL_PACKED") == "1"}, nil
}

func (p *Pool) do(req request, resp *response) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.seq++
	req.ID = p.seq
	body, err := json.Marshal(req)
	if err != nil {
		return err
	}
	if _, err := p.conn.Write(append(body, '\n')); err != nil {
		return err
	}
	line, err := p.r.ReadBytes('\n')
	if err != nil {
		return err
	}
	if err := json.Unmarshal(line, resp); err != nil {
		return err
	}
	if resp.Error != "" {
		return fmt.Errorf("hawk daemon: %s", resp.Error)
	}
	return nil
}

// Train runs a fit inside the daemon so weights stay in one process.
func (p *Pool) Train(args []string) error {
	var resp response
	return p.do(request{Cmd: "train", Args: args}, &resp)
}

// Critic runs the advantage-critic fit inside the daemon.
func (p *Pool) Critic(args []string) error {
	var resp response
	return p.do(request{Cmd: "critic", Args: args}, &resp)
}

func (p *Pool) Close() error { return p.conn.Close() }

// cacheLimit bounds the inference memo. The collector's states are almost all
// unique, so without a cap the map grows for the whole process: at ~1.4 KB per
// base64 key it reached several GB on a 150k-hand run. Clearing wholesale is
// cheaper than an LRU and only costs one wave of cache misses.
const cacheLimit = 1 << 16

// Oracle is a cached view of one model served by the pool. It mirrors the
// per-process oracle contract so batchbroker can drive it unchanged.
type Oracle struct {
	pool  *Pool
	model string
	mu    sync.Mutex
	cache map[string][abstraction.ActionCount]float32
}

// Oracle returns a cached inference view of model.
func (p *Pool) Oracle(model string) *Oracle {
	return &Oracle{pool: p, model: model, cache: map[string][abstraction.ActionCount]float32{}}
}

// Close drops this model from the daemon's resident set.
func (o *Oracle) Close() {
	o.mu.Lock()
	o.cache = map[string][abstraction.ActionCount]float32{}
	o.mu.Unlock()
}

// InferBatch resolves a batch of observations, reusing cached rows.
func (o *Oracle) InferBatch(ctx context.Context, reqs []batchbroker.Request) ([]batchbroker.Response, error) {
	out := make([]batchbroker.Response, len(reqs))
	o.mu.Lock()
	defer o.mu.Unlock()
	if len(o.cache) >= cacheLimit {
		o.cache = make(map[string][abstraction.ActionCount]float32, cacheLimit)
	}
	// Several particles can share a public observation (especially the
	// hero's hand on the river). Resolve each distinct miss only once.
	miss := make(map[string]int, len(reqs))
	indices := make([]int, len(reqs))
	obs := make([]string, 0, len(reqs))
	for i, r := range reqs {
		var key string
		if o.pool.packed {
			key = string(r.Observation)
		} else {
			key = base64.StdEncoding.EncodeToString(r.Observation)
		}
		if v, ok := o.cache[key]; ok {
			out[i].Values = v
			indices[i] = -1
			continue
		}
		if j, ok := miss[key]; ok {
			indices[i] = j
			continue
		}
		indices[i] = len(obs)
		miss[key] = len(obs)
		obs = append(obs, key)
	}
	if len(obs) == 0 {
		return out, nil
	}
	maxBatch := 1024
	if o.pool.packed {
		maxBatch = 512
	}
	for start := 0; start < len(obs); start += maxBatch {
		end := start + maxBatch
		if end > len(obs) {
			end = len(obs)
		}
		if o.pool.packed {
			values, err := o.pool.inferPacked(o.model, obs[start:end])
			if err != nil {
				return nil, err
			}
			for j, v := range values {
				o.cache[obs[start+j]] = v
			}
			continue
		}
		var resp response
		if err := o.pool.do(request{Cmd: "infer", Model: o.model, Obs: obs[start:end]}, &resp); err != nil {
			return nil, err
		}
		if len(resp.Rows) != end-start {
			return nil, fmt.Errorf("hawk daemon returned %d rows for %d observations", len(resp.Rows), end-start)
		}
		for j := start; j < end; j++ {
			var values [abstraction.ActionCount]float32
			if n := len(resp.Rows[j-start]); n != abstraction.LegacyActions && n != len(values) {
				return nil, fmt.Errorf("unexpected policy width: %d", n)
			}
			copy(values[:], resp.Rows[j-start])
			o.cache[obs[j]] = values
		}
	}
	for i, j := range indices {
		if j >= 0 {
			out[i].Values = o.cache[obs[j]]
		}
	}
	return out, nil
}
