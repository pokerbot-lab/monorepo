package cfr

import (
	"context"
	"math/rand/v2"
	"sync"
	"sync/atomic"

	poker "github.com/pokerbot-lab/poker-core/game"
)

const rolloutPerRoot = 32
const reductionLimit = 64

// RolloutPool is a shared, bounded allowance for extra continuation
// goroutines. When full, the root uses its own slot instead of blocking
// every root on the pool. No continuations are dropped.
type RolloutPool struct {
	slots   chan struct{}
	started atomic.Uint64
}

func NewRolloutPool(workers int) *RolloutPool {
	if workers <= 0 {
		return nil
	}
	return &RolloutPool{slots: make(chan struct{}, workers)}
}

func (p *RolloutPool) Started() uint64 {
	if p == nil {
		return 0
	}
	return p.started.Load()
}

type rolloutGroup struct {
	ctx    context.Context
	cancel context.CancelCauseFunc
	pool   *RolloutPool
	local  chan struct{}
	wg     sync.WaitGroup
}

type deferredValue struct {
	value float64
	ready chan struct{} // nil for reductions, which run in postorder on the root goroutine.
}

type valueRef struct {
	value float64
	ref   *deferredValue
}

func (v valueRef) get(ctx context.Context) (float64, error) {
	if v.ref == nil {
		return v.value, context.Cause(ctx)
	}
	if v.ref.ready != nil {
		select {
		case <-v.ref.ready:
		case <-ctx.Done():
			return 0, context.Cause(ctx)
		}
	}
	return v.ref.value, context.Cause(ctx)
}

func (g *rolloutGroup) acquire() bool {
	select {
	case g.local <- struct{}{}:
	default:
		return false
	}
	select {
	case g.pool.slots <- struct{}{}:
		return true
	default:
		<-g.local
		return false
	}
}

func (g *rolloutGroup) resolve(eval func(context.Context) (float64, error)) (valueRef, error) {
	if !g.acquire() {
		value, err := eval(g.ctx)
		return valueRef{value: value}, err
	}
	r := &deferredValue{ready: make(chan struct{})}
	g.pool.started.Add(1)
	g.wg.Go(func() {
		defer func() {
			<-g.pool.slots
			<-g.local
			close(r.ready)
		}()
		value, err := eval(g.ctx)
		if err != nil {
			g.cancel(err)
			return
		}
		r.value = value
	})
	return valueRef{ref: r}, nil
}

type reduction struct {
	children [poker.ActionCount]valueRef
	policy   Distribution
	legal    uint16
	out      *deferredValue
	record   func(Targets) error
}

// externalRollouts advances the same tree RNG as External. Only the
// already seeded continuation leaves can run out of order. Reductions and
// training examples are replayed in the original postorder, in bounded
// chunks, without retaining the whole hand in memory.
func externalRollouts[S any](ctx context.Context, state S, seat int, random *rand.Rand, pool *RolloutPool,
	describe func(context.Context, S) (Node[S], error), prepare func(S) (func(Targets) error, error),
) (float64, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	g := rolloutGroup{ctx: ctx, cancel: cancel, pool: pool, local: make(chan struct{}, rolloutPerRoot)}
	defer func() {
		cancel(nil)
		g.wg.Wait()
	}()
	var pending []reduction
	flush := func() error {
		for _, op := range pending {
			var values Distribution
			for a, child := range op.children {
				v, err := child.get(ctx)
				if err != nil {
					return err
				}
				values[a] = v
			}
			value, targets := Regrets(values, op.policy, op.legal)
			op.out.value = value
			if err := op.record(targets); err != nil {
				return err
			}
		}
		clear(pending)
		pending = pending[:0]
		return nil
	}
	root, err := walkExternal(ctx, state, seat, random, describe, func(n Node[S]) (valueRef, error) {
		if n.resolve != nil {
			return g.resolve(n.resolve)
		}
		return valueRef{value: n.Value}, nil
	}, func(state S, n Node[S], children [poker.ActionCount]valueRef) (valueRef, error) {
		record, err := prepare(state)
		if err != nil {
			return valueRef{}, err
		}
		out := &deferredValue{}
		pending = append(pending, reduction{children, n.Probability, n.Legal, out, record})
		if len(pending) >= reductionLimit {
			err = flush()
		}
		return valueRef{ref: out}, err
	})
	if err != nil {
		if cause := context.Cause(ctx); cause != nil {
			return 0, cause
		}
		return 0, err
	}
	if err := flush(); err != nil {
		return 0, err
	}
	return root.get(ctx)
}
