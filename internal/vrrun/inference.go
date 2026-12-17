package vrrun

import (
	"context"
	"fmt"
	"math"
	"time"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

type query struct {
	data     []byte
	role     string
	relative int32 // -1 is an actor-only predictive observation.
	agent    int32
	lineup   int32
	response chan inferenceResult
}

type inferenceResult struct {
	values vr.Values
	err    error
}

func streamInference(ctx context.Context, w *Worker, batch, queue int, alpha float64) (vr.Policy, vr.Baseline) {
	infer := predictions(ctx, w, batch, queue, alpha)
	return func(ctx context.Context, obs *wire.Observation) (vr.Distribution, error) {
			v, err := infer(ctx, "predictive", obs, -1)
			if err != nil {
				return vr.Distribution{}, err
			}
			return vr.RegretMatching(v, uint16(obs.Legal))
		},
		func(ctx context.Context, o poker.BaselineView) (vr.Values, error) {
			return infer(ctx, "Q", o.View, o.RelativeActor)
		}
}

func predictions(ctx context.Context, w *Worker, batch, queue int, alpha float64) func(context.Context, string, *wire.Observation, int32) (vr.Values, error) {
	infer := routedPredictions(ctx, w, batch, queue, alpha)
	return func(ctx context.Context, role string, obs *wire.Observation, actor int32) (vr.Values, error) {
		return infer(ctx, role, obs, actor, 0, 0)
	}
}

func leagueInference(ctx context.Context, w *Worker, batch, queue int, alpha float64) (vr.SeatPolicy, vr.LeagueBaseline) {
	infer := routedPredictions(ctx, w, batch, queue, alpha)
	return func(ctx context.Context, agent uint8, obs *wire.Observation) (vr.Distribution, error) {
			v, err := infer(ctx, "predictive", obs, -1, int32(agent), 0)
			if err != nil {
				return vr.Distribution{}, err
			}
			return vr.RegretMatching(v, uint16(obs.Legal))
		}, func(ctx context.Context, lineup int32, o poker.BaselineView) (vr.Values, error) {
			return infer(ctx, "Q", o.View, o.RelativeActor, 0, lineup)
		}
}

func routedPredictions(ctx context.Context, w *Worker, batch, queue int, alpha float64) func(context.Context, string, *wire.Observation, int32, int32, int32) (vr.Values, error) {
	input := make(chan query, queue)
	go func() {
		for {
			var q query
			select {
			case q = <-input:
			case <-ctx.Done():
				return
			}
			// A short window coalesces inflight simulator requests, without
			// changing model results (worker uses fixed-size history buckets).
			qs := make([]query, 1, batch)
			qs[0] = q
			timer := time.NewTimer(time.Millisecond)
		window:
			for len(qs) < batch {
				select {
				case q = <-input:
					qs = append(qs, q)
				case <-timer.C:
					break window
				case <-ctx.Done():
					timer.Stop()
					return
				}
			}
			timer.Stop()
			type key struct {
				role  string
				agent int32
			}
			groups := make(map[key][]query, 2)
			var order []key
			for _, q := range qs {
				k := key{q.role, q.agent}
				if len(groups[k]) == 0 {
					order = append(order, k)
				}
				groups[k] = append(groups[k], q)
			}
			for _, k := range order {
				runBatch(ctx, w, k.role, alpha, groups[k])
			}
		}
	}()
	return func(callCtx context.Context, role string, obs *wire.Observation, actor, agent, lineup int32) (vr.Values, error) {
		if obs == nil {
			return vr.Values{}, fmt.Errorf("nil VR inference input")
		}
		data, err := proto.MarshalOptions{Deterministic: true}.Marshal(obs)
		if err != nil {
			return vr.Values{}, err
		}
		q := query{data, role, actor, agent, lineup, make(chan inferenceResult, 1)}
		select {
		case input <- q:
		case <-ctx.Done():
			return vr.Values{}, ctx.Err()
		case <-callCtx.Done():
			return vr.Values{}, callCtx.Err()
		}
		select {
		case a := <-q.response:
			return a.values, a.err
		case <-ctx.Done():
			return vr.Values{}, ctx.Err()
		case <-callCtx.Done():
			return vr.Values{}, callCtx.Err()
		}
	}
}

func runBatch(ctx context.Context, w *Worker, role string, alpha float64, qs []query) {
	if len(qs) == 0 {
		return
	}
	infer := &vrwire.Infer{Role: role, Alpha: alpha, Agent: qs[0].agent}
	for _, q := range qs {
		infer.Observations = append(infer.Observations, q.data)
		if q.relative >= 0 {
			infer.RelativeActors = append(infer.RelativeActors, q.relative)
		}
		if q.lineup != 0 {
			infer.Lineups = append(infer.Lineups, q.lineup)
		}
	}
	evt, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_Infer{Infer: infer}}, nil, nil)
	rows := evt.GetPredictions().GetRows()
	if err == nil && len(rows) != len(qs) {
		err = fmt.Errorf("wrong VR inference batch size")
	}
	for i, q := range qs {
		a := inferenceResult{err: err}
		if err == nil {
			values := rows[i].GetSlots()
			if len(values) != poker.ActionCount {
				a.err = fmt.Errorf("wrong VR action count")
			} else {
				for _, v := range values {
					if math.IsNaN(v) || math.IsInf(v, 0) {
						a.err = fmt.Errorf("non-finite VR worker prediction")
						break
					}
				}
				copy(a.values[:], values)
			}
		}
		q.response <- a
	}
}
