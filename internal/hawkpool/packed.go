package hawkpool

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"

	"github.com/pokerbot-lab/poker-core/abstraction"
	"github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"
)

// The packed RPC keeps the JSON command header, then sends five contiguous
// little-endian tensors. Put the 8-byte tensors first for aligned GPU views.
func pack(keys []string) (observation.Batch, []byte, error) {
	rows := make([]*observation.Observation, len(keys))
	for i, key := range keys {
		rows[i] = new(observation.Observation)
		if err := proto.Unmarshal([]byte(key), rows[i]); err != nil {
			return observation.Batch{}, nil, err
		}
	}
	b, err := observation.Collate(rows)
	if err != nil {
		return b, nil, err
	}
	if b.Rows > 512 || b.Steps > 512 {
		return b, nil, fmt.Errorf("oversized packed batch: %dx%d", b.Rows, b.Steps)
	}
	body := make([]byte, 0, 8*(len(b.Cards)+len(b.Events))+4*len(b.Globals)+len(b.Padding)+len(b.Legal))
	for _, x := range []any{b.Cards, b.Events, b.Globals, b.Padding, b.Legal} {
		body, err = binary.Append(body, binary.LittleEndian, x)
		if err != nil {
			return b, nil, err
		}
	}
	return b, body, nil
}

func (p *Pool) inferPacked(model string, keys []string) ([][abstraction.ActionCount]float32, error) {
	// Prepare the next model's observations concurrently with GPU inference.
	b, body, err := pack(keys)
	if err != nil {
		return nil, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.seq++
	header, err := json.Marshal(map[string]any{"id": p.seq, "cmd": "infer_packed", "model": model,
		"n": b.Rows, "t": b.Steps, "a": b.Actions, "bytes": len(body)})
	if err != nil {
		return nil, err
	}
	if _, err = p.conn.Write(append(header, '\n')); err != nil {
		return nil, err
	}
	if _, err = p.conn.Write(body); err != nil {
		return nil, err
	}
	line, err := p.r.ReadBytes('\n')
	if err != nil {
		return nil, err
	}
	var reply struct {
		ID, Bytes int
		Error     string
	}
	if err = json.Unmarshal(line, &reply); err != nil {
		return nil, err
	}
	if reply.Error != "" {
		return nil, fmt.Errorf("packed inference: %s", reply.Error)
	}
	if reply.ID != p.seq || reply.Bytes != 4*b.Rows*b.Actions {
		return nil, fmt.Errorf("invalid packed reply: %+v", reply)
	}
	buf := make([]byte, reply.Bytes)
	if _, err = io.ReadFull(p.r, buf); err != nil {
		return nil, err
	}
	result := make([][abstraction.ActionCount]float32, b.Rows)
	for i := range result {
		for j := range b.Actions {
			result[i][j] = math.Float32frombits(binary.LittleEndian.Uint32(buf))
			buf = buf[4:]
		}
	}
	return result, nil
}
