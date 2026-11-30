package neural

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"

	"pokerlab/internal/wire"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type Hub struct {
	wire.UnimplementedNeuralServer
	mu         sync.Mutex
	changed    chan struct{}
	worker     *session
	checkpoint func(context.Context, string) (*wire.ArtifactLink, error)
}

type session struct {
	device                  string
	optimizerCheckpoints    bool
	policyInitialization    bool
	lineageInitialization   bool
	advantageOpeningQuota   bool
	advantageReplayCap      bool
	advantageThreeMaxReplay bool
	advantageFitCoverage    bool
	structuredAdvantage     bool
	advantageMicrobatches   bool
	policyLearningRate      bool
	exactBlindClock         bool
	stableAdvantage         bool
	tx                      chan *wire.Request
	done                    chan struct{}
	slot                    chan struct{}
	abort                   chan struct{}
	once                    sync.Once
	next                    atomic.Uint64
	mu                      sync.Mutex
	calls                   map[uint64]*call
}

type call struct {
	events chan *wire.Event
	done   <-chan struct{}
}

func NewHub() *Hub { return &Hub{changed: make(chan struct{})} }

// SetCheckpointSource is configured before starting the gRPC server.
func (h *Hub) SetCheckpointSource(source func(context.Context, string) (*wire.ArtifactLink, error)) {
	h.checkpoint = source
}

func (h *Hub) Connect(stream wire.Neural_ConnectServer) error {
	hello, err := stream.Recv()
	if err != nil {
		return err
	}
	if hello.GetReady() == "" || hello.GetId() != 0 {
		return status.Error(codes.InvalidArgument, "expected a worker readiness event")
	}
	s := &session{
		device: hello.GetReady(), tx: make(chan *wire.Request), done: make(chan struct{}),
		optimizerCheckpoints:    hello.GetSupportsOptimizerCheckpoints(),
		policyInitialization:    hello.GetSupportsPolicyInitialization(),
		lineageInitialization:   hello.GetSupportsLineageInitialization(),
		advantageOpeningQuota:   hello.GetSupportsAdvantageOpeningQuota(),
		advantageReplayCap:      hello.GetSupportsAdvantageReplayCap(),
		advantageThreeMaxReplay: hello.GetSupportsAdvantage_3MaxReplay(),
		advantageFitCoverage:    hello.GetSupportsAdvantageFitCoverage(),
		structuredAdvantage:     hello.GetSupportsStructuredAdvantage(),
		advantageMicrobatches:   hello.GetSupportsAdvantageMicrobatches(),
		policyLearningRate:      hello.GetSupportsPolicyLearningRate(),
		exactBlindClock:         hello.GetSupportsExactBlindClock(),
		stableAdvantage:         hello.GetSupportsStableAdvantageInference(),
		slot:                    make(chan struct{}, 1), abort: make(chan struct{}), calls: make(map[uint64]*call),
	}
	h.mu.Lock()
	if h.worker != nil {
		h.mu.Unlock()
		return status.Error(codes.AlreadyExists, "one neural worker at a time")
	}
	h.worker = s
	close(h.changed)
	h.mu.Unlock()
	defer func() {
		close(s.done)
		h.mu.Lock()
		h.worker, h.changed = nil, make(chan struct{})
		h.mu.Unlock()
	}()

	recvErr := make(chan error, 1)
	go func() {
		for {
			ev, err := stream.Recv()
			if err != nil {
				recvErr <- err
				return
			}
			s.mu.Lock()
			c := s.calls[ev.GetId()]
			s.mu.Unlock()
			if c != nil {
				select {
				case c.events <- ev:
				case <-c.done:
				case <-s.done:
				}
			}
		}
	}()
	for {
		select {
		case req := <-s.tx:
			if err := stream.Send(req); err != nil {
				return err
			}
		case err := <-recvErr:
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		case <-stream.Context().Done():
			return stream.Context().Err()
		case <-s.abort:
			return status.Error(codes.Unavailable, "training stream abandoned")
		}
	}
}

func (h *Hub) Wait(ctx context.Context) (string, error) {
	for {
		h.mu.Lock()
		s, changed := h.worker, h.changed
		h.mu.Unlock()
		if s != nil {
			return s.device, nil
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
}

func (s *session) send(ctx context.Context, req *wire.Request) error {
	select {
	case s.tx <- req:
		return nil
	case <-s.done:
		return fmt.Errorf("neural worker disconnected")
	case <-s.abort:
		return fmt.Errorf("neural worker stream abandoned")
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (h *Hub) request(ctx context.Context, req *wire.Request, progress func(*wire.Progress),
	checkpoint func(*wire.TrainingCheckpoint) error,
) (_ *wire.Event, err error) {
	h.mu.Lock()
	s := h.worker
	h.mu.Unlock()
	if s == nil {
		return nil, fmt.Errorf("no neural worker connected")
	}
	if checkpoint != nil && !s.optimizerCheckpoints {
		return nil, fmt.Errorf("neural worker does not support optimizer checkpoints; update the worker")
	}
	if req.GetTraining().GetPolicyInit() != nil && !s.policyInitialization {
		return nil, fmt.Errorf("neural worker does not support Policy initialization; update the worker")
	}
	if req.GetTraining().GetLineageParent() != nil && !s.lineageInitialization {
		return nil, fmt.Errorf("neural worker does not support continuing a lineage; update the worker")
	}
	if req.GetTraining().GetAdvantageOpeningQuota() > 0 && !s.advantageOpeningQuota {
		return nil, fmt.Errorf("neural worker does not support Advantage opening quotas; update the worker")
	}
	if req.GetTraining().GetAdvantageReplayCap() != nil && !s.advantageReplayCap {
		return nil, fmt.Errorf("neural worker does not support an Advantage replay cap; update the worker")
	}
	if req.GetTraining().GetAdvantage_3MaxReplay() && !s.advantageThreeMaxReplay {
		return nil, fmt.Errorf("neural worker does not support 3-Max Advantage replay; update the worker")
	}
	if req.GetTraining().GetAdvantageMicrobatches() != 0 && !s.advantageMicrobatches {
		return nil, fmt.Errorf("neural worker does not support Advantage gradient accumulation; update the worker")
	}
	if req.GetTraining().GetAdvantageFitCoverage() && !s.advantageFitCoverage {
		return nil, fmt.Errorf("neural worker does not support fit-wide Advantage replay coverage; update the worker")
	}
	if req.GetTraining().GetArchitecture() != "" && !s.structuredAdvantage {
		return nil, fmt.Errorf("neural worker does not support structured Advantage training; update the worker")
	}
	if req.GetTraining().GetPolicyLearningRate() != 0 && !s.policyLearningRate {
		return nil, fmt.Errorf("neural worker does not support Policy learning-rate overrides; update the worker")
	}
	if (req.GetTraining().GetExactBlindClock() || req.GetInference().GetModel().GetExactBlindClock()) && !s.exactBlindClock {
		return nil, fmt.Errorf("neural worker does not support obs-v2; update the worker")
	}
	if (req.GetTraining().GetStableAdvantageInference() || req.GetInference().GetModel().GetStableAdvantageInference()) && !s.stableAdvantage {
		return nil, fmt.Errorf("neural worker does not support stable Advantage inference; update the worker")
	}
	// The worker executes one job at a time. Keep ACKs on the same stream
	// without interleaving a second job while a training checkpoint is pending.
	select {
	case s.slot <- struct{}{}:
		defer func() { <-s.slot }()
	case <-s.done:
		return nil, fmt.Errorf("neural worker disconnected")
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	if checkpoint != nil {
		defer func() {
			if err != nil {
				s.once.Do(func() { close(s.abort) })
			}
		}()
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	req.Id = s.next.Add(1)
	c := &call{events: make(chan *wire.Event, 4), done: ctx.Done()}
	s.mu.Lock()
	s.calls[req.Id] = c
	s.mu.Unlock()
	defer func() {
		s.mu.Lock()
		delete(s.calls, req.Id)
		s.mu.Unlock()
	}()
	if err := s.send(ctx, req); err != nil {
		return nil, err
	}
	for {
		select {
		case ev := <-c.events:
			switch event := ev.GetEvent().(type) {
			case *wire.Event_Progress:
				if progress != nil {
					progress(event.Progress)
				}
			case *wire.Event_Error:
				return nil, fmt.Errorf("neural worker: %s", event.Error)
			case *wire.Event_TrainingCheckpoint:
				if checkpoint == nil {
					s.once.Do(func() { close(s.abort) })
					return nil, fmt.Errorf("unexpected optimizer checkpoint event")
				}
				if err := checkpoint(event.TrainingCheckpoint); err != nil {
					return nil, err
				}
				if err := s.send(ctx, &wire.Request{Id: req.Id,
					Job: &wire.Request_CheckpointAck{CheckpointAck: event.TrainingCheckpoint.GetStep()}}); err != nil {
					return nil, err
				}
			default:
				return ev, nil
			}
		case <-s.done:
			return nil, fmt.Errorf("neural worker disconnected")
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

func (h *Hub) Infer(ctx context.Context, model *wire.Model, observations [][]byte) ([]Vector, error) {
	input := &wire.Inference{Model: model, Observations: observations}
	if h.checkpoint != nil {
		link, err := h.checkpoint(ctx, model.Path)
		if err != nil {
			return nil, err
		}
		if link.GetSha256() != model.Id {
			return nil, fmt.Errorf("checkpoint object does not match model ID")
		}
		input.Checkpoint = link
	}
	ev, err := h.request(ctx, &wire.Request{
		Job: &wire.Request_Inference{Inference: input},
	}, nil, nil)
	if err != nil {
		return nil, err
	}
	response := ev.GetPredictions()
	if response == nil || len(response.Rows) != len(observations) {
		return nil, fmt.Errorf("prediction count mismatch")
	}
	out := make([]Vector, len(observations))
	for i, row := range response.Rows {
		if len(row.Values) != len(out[i]) {
			return nil, fmt.Errorf("prediction width mismatch")
		}
		copy(out[i][:], row.Values)
	}
	return out, nil
}

func (h *Hub) Train(ctx context.Context, job *wire.Training, progress func(*wire.Progress),
	checkpoint func(*wire.TrainingCheckpoint) error,
) (*wire.Trained, error) {
	ev, err := h.request(ctx, &wire.Request{Job: &wire.Request_Training{Training: job}}, progress, checkpoint)
	if err != nil {
		return nil, err
	}
	result := ev.GetTrained()
	id, parseErr := hex.DecodeString(result.GetModel().GetId())
	if result.GetModel().GetHead() != job.Head || result.GetModel().GetPath() != job.Output ||
		result.GetModel().GetProfileId() != job.GetProfileId() || parseErr != nil || len(id) != 32 ||
		result.GetModel().GetExactBlindClock() != job.GetExactBlindClock() ||
		result.GetModel().GetStableAdvantageInference() != job.GetStableAdvantageInference() ||
		result.GetLineageParentId() != job.GetLineageParent().GetId() ||
		result.GetPolicyLearningRate() != job.GetPolicyLearningRate() {
		return nil, fmt.Errorf("worker returned an invalid checkpoint")
	}
	return result, nil
}
