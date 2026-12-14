package traverse

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const Version = "pokerlab-traverser-v18"
const bankedHandVersion = "pokerlab-traverser-v17"
const directAdvantageVersion = "pokerlab-traverser-v16"
const matchedHandVersion = "pokerlab-traverser-v13"
const preChipOnlyVersion = "pokerlab-traverser-v14"
const chipOnlyVersion = "pokerlab-traverser-v15"
const handChipVersion = "pokerlab-traverser-v12"
const guardedFullVersion = "pokerlab-traverser-v11"
const fullTournamentVersion = "pokerlab-traverser-v10"
const commonRolloutVersion = "pokerlab-traverser-v9"
const lateRegretVersion = "pokerlab-traverser-v8"
const exactClockVersion = "pokerlab-traverser-v7"
const wideRegretVersion = "pokerlab-traverser-v6"
const soloLabelVersion = "pokerlab-traverser-v5"
const trainingOpponentVersion = "pokerlab-traverser-v4"
const parallelRolloutVersion = "pokerlab-traverser-v3"
const parallelRootVersion = "pokerlab-traverser-v2"
const legacyVersion = "pokerlab-traverser-v1"
const MessageLimit = 16 << 20
const sampleChunk = 64

var ErrDisconnected = errors.New("traverser stream lost before shard completion")

type update struct {
	rows  []*wire.TraverseExample
	stats *wire.TraverseCounts
	err   error
}

type lease struct {
	ctx         context.Context
	job         *wire.TraverseJob
	predict     neural.PredictFunc
	out         chan update
	workers     int
	rollouts    int
	bankedTrees int
}

type Server struct {
	wire.UnimplementedTraverserServer
	predict        neural.Predictor
	pending        chan lease
	slots          atomic.Int32
	leases         atomic.Uint64
	retries        atomic.Uint64
	inFlight       atomic.Int64
	peakInFlight   atomic.Int64
	rootWorkers    int
	rolloutWorkers int
	bankedTrees    int
	bankedFrom     int
	wait           time.Duration
}

type Stats struct {
	Streams      int32  `json:"streams"`
	Leases       uint64 `json:"leases"`
	Retries      uint64 `json:"retries"`
	InFlight     int64  `json:"inference_in_flight"`
	PeakInFlight int64  `json:"peak_inference_in_flight"`
}

func NewServer(predict neural.Predictor, rootWorkers int) *Server {
	return NewScheduledServer(predict, rootWorkers, 0)
}

func NewScheduledServer(predict neural.Predictor, rootWorkers, rolloutWorkers int) *Server {
	return &Server{predict: predict, pending: make(chan lease), wait: 45 * time.Second,
		rootWorkers: rootWorkers, rolloutWorkers: rolloutWorkers}
}

func NewBankedTreeServer(predict neural.Predictor, rootWorkers, rolloutWorkers, bankedTrees, from int) *Server {
	s := NewScheduledServer(predict, rootWorkers, rolloutWorkers)
	s.bankedTrees, s.bankedFrom = bankedTrees, from
	return s
}

func (s *Server) Stats() Stats {
	return Stats{Streams: s.slots.Load(), Leases: s.leases.Load(), Retries: s.retries.Load(),
		InFlight: s.inFlight.Load(), PeakInFlight: s.peakInFlight.Load()}
}

func (s *Server) Connect(stream wire.Traverser_ConnectServer) error {
	first, err := stream.Recv()
	if err != nil {
		return err
	}
	version := first.GetReady()
	protocol := protocolLevel(version)
	legacy := protocol == 1
	if protocol == 0 {
		return status.Error(codes.InvalidArgument, "unsupported traverser protocol")
	}
	s.slots.Add(1)
	defer s.slots.Add(-1)
	var l lease
	select {
	case l = <-s.pending:
	case <-stream.Context().Done():
		return stream.Context().Err()
	}
	s.leases.Add(1)
	if protocol < 18 && l.bankedTrees > 0 {
		err = fmt.Errorf("parallel banked trees require a v18 traverser; update the worker")
	} else if protocol < 17 && l.job.GetBankedHandRegret() {
		err = fmt.Errorf("banked hand regret requires a v17 traverser; update the worker")
	} else if protocol < 16 && usesDirectAdvantageRoster(l.job) {
		err = fmt.Errorf("direct Advantage regret requires a v16 traverser; update the worker")
	} else if l.job.GetMatchedHandLeaf() != "" && protocol < 13 {
		err = fmt.Errorf("matched hand regret requires a v13 traverser; update the worker")
	} else if l.job.GetHandChipRegret() && protocol < 12 {
		err = fmt.Errorf("hand Chip EV requires a v12 traverser; update the worker")
	} else if guardedFullRegret(l.job) && protocol < 11 {
		err = fmt.Errorf("guarded full tournament regret requires a v11 traverser; update the worker")
	} else if l.job.GetFullTournamentRegret() && protocol < 10 {
		err = fmt.Errorf("full tournament regret requires a v10 traverser; update the worker")
	} else if l.job.GetCommonRolloutRng() && protocol < 9 {
		err = fmt.Errorf("common rollout RNG requires a v9 traverser; update the worker")
	} else if usesLateRegretCoverage(l.job) && protocol < 8 {
		err = fmt.Errorf("late regret coverage requires a v8 traverser; update the worker")
	} else if usesExactBlindClock(l.job) && protocol < 7 {
		err = fmt.Errorf("obs-v2 requires a v7 traverser; update the worker")
	} else if l.job.GetWideRegretHands() && protocol < 6 {
		err = fmt.Errorf("wide regret hand sampling requires a v6 traverser; update the worker")
	} else if l.job.GetStrategyLabelModelId() != "" && protocol < 5 {
		err = fmt.Errorf("solo Strategy labels require a v5 traverser; update the worker")
	} else if usesTrainingOpponents(l.job) && protocol < 4 {
		err = fmt.Errorf("scripted training opponents require a v4 traverser; update the worker")
	} else if l.rollouts > 0 && protocol < 3 {
		err = fmt.Errorf("parallel rollouts require a v3 traverser; update the worker")
	} else if legacy && l.workers > 1 {
		err = fmt.Errorf("parallel roots require a v2 traverser; update the worker")
	} else {
		err = s.exchange(l, stream, legacy)
	}
	if err != nil {
		l.publish(update{err: err})
	}
	return nil
}

func protocolLevel(version string) int {
	for i, known := range [...]string{legacyVersion, parallelRootVersion, parallelRolloutVersion,
		trainingOpponentVersion, soloLabelVersion, wideRegretVersion, exactClockVersion, lateRegretVersion, commonRolloutVersion,
		fullTournamentVersion, guardedFullVersion, handChipVersion, matchedHandVersion, preChipOnlyVersion, chipOnlyVersion,
		directAdvantageVersion, bankedHandVersion, Version} {
		if version == known {
			return i + 1
		}
	}
	return 0
}

func usesExactBlindClock(j *wire.TraverseJob) bool {
	if j.GetExactBlindClock() {
		return true
	}
	for _, m := range j.GetModels() {
		if m.GetExactBlindClock() {
			return true
		}
	}
	return false
}

func usesLateRegretCoverage(j *wire.TraverseJob) bool {
	if j.GetLateRegretCoverage() {
		return true
	}
	for _, root := range j.GetRoots() {
		if root.GetLateCoverageMode() != 0 {
			return true
		}
	}
	return false
}

func (l lease) publish(u update) bool {
	select {
	case l.out <- u:
		return true
	case <-l.ctx.Done():
		return false
	}
}

type traverseFrame struct {
	event *wire.TraverseEvent
	err   error
}

type traverseReply struct {
	id     uint64
	values neural.Vector
	err    error
}

func (s *Server) exchange(l lease, stream wire.Traverser_ConnectServer, legacy bool) error {
	ctx, cancel := context.WithCancel(l.ctx)
	defer cancel()
	stop := context.AfterFunc(stream.Context(), cancel)
	defer stop()
	transport := func(err error) error { return fmt.Errorf("%w: %v", ErrDisconnected, err) }
	command := &wire.TraverseCommand{Command: &wire.TraverseCommand_Job{Job: l.job}}
	if !legacy {
		command.RootWorkers = int32(l.workers)
		command.RolloutWorkers = int32(l.rollouts)
		command.BankedTreeWorkers = int32(l.bankedTrees)
	}
	err := stream.Send(command)
	if err != nil {
		return transport(err)
	}
	frames := make(chan traverseFrame, 1)
	go func() {
		for ctx.Err() == nil {
			event, err := stream.Recv()
			select {
			case frames <- traverseFrame{event, err}:
			case <-ctx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()
	credit := l.workers + l.rollouts
	if l.bankedTrees > 0 {
		credit = l.bankedTrees
	}
	replies := make(chan traverseReply, credit)
	active := make(map[uint64]struct{})
	for {
		select {
		case <-ctx.Done():
			if stream.Context().Err() != nil {
				return transport(stream.Context().Err())
			}
			return ctx.Err()
		case reply := <-replies:
			delete(active, reply.id)
			if reply.err != nil {
				if stream.Context().Err() != nil {
					return transport(reply.err)
				}
				return fmt.Errorf("traverser inference: %w", reply.err)
			}
			if err := stream.Send(&wire.TraverseCommand{RequestId: reply.id, Command: &wire.TraverseCommand_Prediction{
				Prediction: &wire.Prediction{Values: reply.values[:]},
			}}); err != nil {
				return transport(err)
			}
		case frame := <-frames:
			if frame.err != nil {
				return transport(frame.err)
			}
			switch event := frame.event.GetEvent().(type) {
			case *wire.TraverseEvent_Inference:
				q := event.Inference
				id := q.GetRequestId()
				obs := q.GetObservation()
				if len(obs) == 0 || len(obs) > 1<<20 || (id == 0) != legacy {
					return fmt.Errorf("invalid inference request")
				}
				if _, exists := active[id]; exists || len(active) >= credit {
					return fmt.Errorf("inference exceeded lease credit or reused an active request ID")
				}
				active[id] = struct{}{}
				n := s.inFlight.Add(1)
				for highest := s.peakInFlight.Load(); n > highest && !s.peakInFlight.CompareAndSwap(highest, n); highest = s.peakInFlight.Load() {
				}
				go func() {
					defer s.inFlight.Add(-1)
					v, err := l.predict(ctx, &wire.Model{Id: q.GetModelId()}, obs)
					select {
					case replies <- traverseReply{id, v, err}:
					case <-ctx.Done():
					}
				}()
			case *wire.TraverseEvent_Examples:
				rows := event.Examples.GetRows()
				if len(rows) == 0 || len(rows) > sampleChunk {
					return fmt.Errorf("invalid example chunk")
				}
				if !l.publish(update{rows: rows}) {
					return l.ctx.Err()
				}
			case *wire.TraverseEvent_Completed:
				if event.Completed == nil || len(active) > 0 {
					return fmt.Errorf("missing completion counts or unfinished inference")
				}
				l.publish(update{stats: event.Completed})
				return nil
			case *wire.TraverseEvent_Error:
				return fmt.Errorf("traverser rejected shard %s: %s", l.job.Shard, event.Error)
			default:
				return fmt.Errorf("unexpected traverser message")
			}
		}
	}
}

// Run transfers rows to the API's staging writer. The receiver only sees
// counts after the last chunk has been consumed and a completion arrived.
func (s *Server) Run(ctx context.Context, job *wire.TraverseJob, models map[string]*wire.Model, emit func(cfr.Example) error) (*wire.TraverseCounts, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	l := lease{ctx: ctx, job: job, predict: ApprovedPredictor(s.predict, models), out: make(chan update, 2),
		workers: rootWorkersFor(job, s.rootWorkers), rollouts: rolloutWorkersFor(job, s.rolloutWorkers)}
	if job.GetBankedHandRegret() && int(job.GetIteration()) >= s.bankedFrom {
		l.bankedTrees = min(len(job.Roots), s.bankedTrees)
	}
	timer := time.NewTimer(s.wait)
	defer timer.Stop()
	select {
	case s.pending <- l:
	case <-timer.C:
		return nil, fmt.Errorf("no traversal stream available for %s", job.Shard)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	var received uint64
	for {
		select {
		case u := <-l.out:
			if u.err != nil {
				return nil, u.err
			}
			if u.stats != nil {
				if received != u.stats.Examples || u.stats.Roots != uint64(len(job.Roots)) || u.stats.CommonRolloutRng != job.CommonRolloutRng ||
					u.stats.ParallelRollouts > u.stats.Cuts || l.rollouts == 0 && u.stats.ParallelRollouts != 0 {
					return nil, fmt.Errorf("shard %q completion does not match streamed rows or roots", job.Shard)
				}
				if _, err := FullRegretReceipt(job.GetFullTournamentRegret(), u.stats); err != nil {
					return nil, fmt.Errorf("shard %q: %w", job.Shard, err)
				}
				if err := CheckChipRegretReceipt(job.GetHandChipRegret(), u.stats); err != nil {
					return nil, fmt.Errorf("shard %q: %w", job.Shard, err)
				}
				if err := CheckMatchedHandReceipt(job, u.stats); err != nil {
					return nil, fmt.Errorf("shard %q: %w", job.Shard, err)
				}
				if err := CheckBankedHandReceipt(job, u.stats); err != nil {
					return nil, fmt.Errorf("shard %q: %w", job.Shard, err)
				}
				if !guardedFullRegret(job) && u.stats.GetFullRegret().GetAbortedRoots() != 0 {
					return nil, fmt.Errorf("shard %q: unexpected aborted roots in unguarded recipe", job.Shard)
				}
				return u.stats, nil
			}
			for _, row := range u.rows {
				if len(row.GetObservation()) == 0 || len(row.GetTarget()) != poker.ActionCount || row.GetIteration() <= 0 {
					return nil, fmt.Errorf("invalid example in %q", job.Shard)
				}
				if err := emit(cfr.Example{Observation: row.Observation, Target: row.Target, Iteration: row.Iteration}); err != nil {
					return nil, err
				}
				received++
			}
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// Collect publishes one whole shard or retries it from its original descriptor.
// Every attempt has a fresh staging file; partial stream data is discarded.
func (s *Server) Collect(ctx context.Context, path string, budget *cfr.DatasetBudget, job *wire.TraverseJob, models map[string]*wire.Model, retries int) (*wire.TraverseCounts, error) {
	for attempt := 0; ; attempt++ {
		var counts *wire.TraverseCounts
		err := cfr.WriteShard(ctx, path, budget, func(emit func(cfr.Example) error) error {
			var err error
			counts, err = s.Run(ctx, job, models, emit)
			return err
		})
		if !errors.Is(err, ErrDisconnected) || attempt >= retries || ctx.Err() != nil {
			return counts, err
		}
		s.retries.Add(1)
	}
}
