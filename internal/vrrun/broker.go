// Package vrrun orchestrates the isolated VR training protocol.
package vrrun

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"

	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

var errWorkerLost = errors.New("VR worker disconnected")

type Broker struct {
	vrwire.UnimplementedWorkerServer
	mu       sync.Mutex
	current  *Worker
	change   chan struct{}
	protocol string
}

func NewBroker() *Broker { return &Broker{change: make(chan struct{}), protocol: vr.Protocol} }

func NewAuditBroker() *Broker {
	return &Broker{change: make(chan struct{}), protocol: vr.Protocol + "-audit"}
}

type Worker struct {
	jobs                 chan job
	done                 <-chan struct{}
	next                 atomic.Uint64
	logicalBatch         bool
	coldStart            bool
	referenceFit         bool
	partitionedPi        bool
	advantagePrefix      bool
	onePass              bool
	advantageEpochs      bool
	advantageTail        bool
	league               bool
	rTargetCap           bool
	adamwDecayTransition bool
}

type job struct {
	ctx        context.Context
	request    *vrwire.Request
	progress   func(*vrwire.Progress)
	checkpoint func(*vrwire.Checkpoint) error
	returned   chan answer
}

type answer struct {
	event *vrwire.Event
	err   error
}

func (b *Broker) Wait(ctx context.Context) (*Worker, error) {
	for {
		b.mu.Lock()
		w, change := b.current, b.change
		b.mu.Unlock()
		if w != nil {
			return w, nil
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-change:
		}
	}
}

func (b *Broker) Connect(stream vrwire.Worker_ConnectServer) error {
	in := make(chan answer, 1)
	done := stream.Context().Done()
	go func() {
		for {
			e, err := stream.Recv()
			select {
			case in <- answer{e, err}:
			case <-done:
				return
			}
			if err != nil {
				return
			}
		}
	}()
	var logicalBatch, coldStart, referenceFit, partitionedPi, advantagePrefix, onePass, advantageEpochs, advantageTail, league, rTargetCap bool
	var adamwDecayTransition bool
	select {
	case a := <-in:
		if a.err != nil {
			return a.err
		}
		if a.event.GetReady() != b.protocol || a.event.GetId() != 0 {
			return status.Error(codes.FailedPrecondition, "incompatible VR worker")
		}
		logicalBatch = a.event.GetSupportsLogicalBatch()
		coldStart = a.event.GetSupportsColdStart()
		referenceFit = a.event.GetSupportsReferenceFit()
		partitionedPi = a.event.GetSupportsPartitionedPi()
		advantagePrefix = a.event.GetSupportsAdvantagePrefix()
		onePass = a.event.GetSupportsOnePass()
		advantageEpochs = a.event.GetSupportsAdvantageEpochs()
		advantageTail = a.event.GetSupportsAdvantageTail()
		league = a.event.GetSupportsLeague()
		rTargetCap = a.event.GetSupportsRTargetCap()
		adamwDecayTransition = a.event.GetSupportsAdamwDecayTransition()
	case <-done:
		return stream.Context().Err()
	}
	session, end := context.WithCancel(stream.Context())
	defer end()
	b.mu.Lock()
	if b.current != nil {
		b.mu.Unlock()
		return status.Error(codes.ResourceExhausted, "a VR worker is already connected")
	}
	w := &Worker{jobs: make(chan job), done: session.Done(), logicalBatch: logicalBatch,
		coldStart: coldStart, referenceFit: referenceFit, partitionedPi: partitionedPi, advantagePrefix: advantagePrefix,
		onePass: onePass, advantageEpochs: advantageEpochs, advantageTail: advantageTail, league: league,
		rTargetCap: rTargetCap, adamwDecayTransition: adamwDecayTransition}
	b.current = w
	close(b.change)
	b.change = make(chan struct{})
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		b.current = nil
		b.mu.Unlock()
	}()

	for {
		select {
		case <-session.Done():
			return session.Err()
		case a := <-in:
			if a.err != nil {
				return a.err
			}
			return status.Error(codes.InvalidArgument, "unexpected idle VR worker event")
		case j := <-w.jobs:
			a, broken := exchange(stream, in, j)
			j.returned <- a
			if broken {
				return status.Error(codes.Aborted, "VR worker stream ended during a job")
			}
		}
	}
}

func exchange(stream vrwire.Worker_ConnectServer, in <-chan answer, j job) (answer, bool) {
	fail := func(err error) (answer, bool) { return answer{err: err}, true }
	if err := j.ctx.Err(); err != nil {
		return answer{err: err}, false // Never dispatched.
	}
	if err := stream.Send(j.request); err != nil {
		return fail(errWorkerLost)
	}
	for {
		var a answer
		select {
		case <-j.ctx.Done():
			return fail(j.ctx.Err())
		case <-stream.Context().Done():
			return fail(errWorkerLost)
		case a = <-in:
		}
		if a.err != nil {
			return fail(errWorkerLost)
		}
		e := a.event
		if e.GetId() != j.request.GetId() {
			return fail(fmt.Errorf("mismatched VR worker job ID"))
		}
		switch v := e.Event.(type) {
		case *vrwire.Event_Progress:
			if j.progress == nil {
				return fail(fmt.Errorf("unexpected VR fit progress"))
			}
			j.progress(v.Progress)
		case *vrwire.Event_Checkpoint:
			if j.checkpoint == nil {
				return fail(fmt.Errorf("unexpected VR fit checkpoint"))
			}
			if err := j.checkpoint(v.Checkpoint); err != nil {
				return fail(err)
			}
			if err := stream.Send(&vrwire.Request{Id: e.Id, Job: &vrwire.Request_Ack{Ack: v.Checkpoint.Step}}); err != nil {
				return fail(errWorkerLost)
			}
		case *vrwire.Event_Error:
			return answer{err: fmt.Errorf("VR worker: %s", v.Error)}, false
		case *vrwire.Event_Result:
			if j.request.GetInfer() == nil {
				return a, false
			}
			return fail(fmt.Errorf("worker returned fit output to VR inference"))
		case *vrwire.Event_Predictions:
			if j.request.GetInfer() != nil {
				return a, false
			}
			return fail(fmt.Errorf("worker returned predictions to a VR artifact job"))
		default:
			return fail(fmt.Errorf("unexpected VR worker response"))
		}
	}
}

func (w *Worker) call(ctx context.Context, req *vrwire.Request, progress func(*vrwire.Progress),
	checkpoint func(*vrwire.Checkpoint) error,
) (*vrwire.Event, error) {
	req.Id = w.next.Add(1)
	j := job{ctx, req, progress, checkpoint, make(chan answer, 1)}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-w.done:
		return nil, errWorkerLost
	case w.jobs <- j:
	}
	select {
	case a := <-j.returned:
		return a.event, a.err
	case <-w.done:
		select {
		case a := <-j.returned:
			return a.event, a.err
		default:
			return nil, errWorkerLost
		}
	}
}
