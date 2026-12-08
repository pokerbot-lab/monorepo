package traverse

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

// inferenceStream serializes gRPC writes and gives each waiting root its own
// reply. There is exactly one reader on the underlying HTTP/2 stream.
type inferenceStream struct {
	ctx     context.Context
	stream  wire.Traverser_ConnectClient
	done    chan error
	next    atomic.Uint64
	sendMu  sync.Mutex
	mu      sync.Mutex
	waiting map[uint64]chan neural.Vector
}

func newInferenceStream(ctx context.Context, cancel context.CancelCauseFunc, stream wire.Traverser_ConnectClient) *inferenceStream {
	p := &inferenceStream{ctx: ctx, stream: stream, done: make(chan error, 1), waiting: make(map[uint64]chan neural.Vector)}
	go func() {
		err := p.receive()
		cancel(err)
		p.done <- err
	}()
	return p
}

func (p *inferenceStream) receive() error {
	for {
		msg, err := p.stream.Recv()
		if err != nil {
			return err
		}
		values, id := msg.GetPrediction().GetValues(), msg.GetRequestId()
		var v neural.Vector
		if id == 0 || len(values) != len(v) {
			return fmt.Errorf("invalid traversal prediction reply")
		}
		copy(v[:], values)
		p.mu.Lock()
		out := p.waiting[id]
		delete(p.waiting, id)
		p.mu.Unlock()
		if out == nil {
			return fmt.Errorf("prediction for unknown request %d", id)
		}
		out <- v
	}
}

func (p *inferenceStream) send(msg *wire.TraverseEvent) error {
	p.sendMu.Lock()
	defer p.sendMu.Unlock()
	if err := context.Cause(p.ctx); err != nil {
		return err
	}
	return p.stream.Send(msg)
}

func (p *inferenceStream) Predict(ctx context.Context, model *wire.Model, obs []byte) (neural.Vector, error) {
	if err := ctx.Err(); err != nil {
		return neural.Vector{}, err
	}
	id := p.next.Add(1)
	out := make(chan neural.Vector, 1)
	p.mu.Lock()
	p.waiting[id] = out
	p.mu.Unlock()
	defer func() {
		p.mu.Lock()
		delete(p.waiting, id)
		p.mu.Unlock()
	}()
	if err := p.send(&wire.TraverseEvent{Event: &wire.TraverseEvent_Inference{
		Inference: &wire.TraverseInference{ModelId: model.Id, Observation: obs, RequestId: id},
	}}); err != nil {
		return neural.Vector{}, err
	}
	select {
	case v := <-out:
		return v, nil
	case <-ctx.Done():
		return neural.Vector{}, context.Cause(ctx)
	case <-p.ctx.Done():
		return neural.Vector{}, context.Cause(p.ctx)
	}
}
