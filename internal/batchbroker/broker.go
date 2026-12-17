package batchbroker

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sync"
	"sync/atomic"
	"time"

	"github.com/pokerbot-lab/poker-core/abstraction"
)

var ErrBrokerClosed = errors.New("batchbroker: closed")
var ErrBadOracle = errors.New("batchbroker: bad oracle response")

type Request struct {
	Key         string
	Observation []byte
}

type Response struct {
	Values [abstraction.ActionCount]float32
}

type BatchOracle interface {
	InferBatch(context.Context, []Request) ([]Response, error)
}

type Config struct {
	BatchSize, MaxInFlight, QueueSize int
	FlushInterval, RequestTimeout     time.Duration
}

func (c *Config) applyDefaults() {
	if c.BatchSize <= 0 {
		c.BatchSize = 512
	}
	if c.MaxInFlight <= 0 {
		c.MaxInFlight = 4
	}
	if c.FlushInterval <= 0 {
		c.FlushInterval = 2 * time.Millisecond
	}
	if c.RequestTimeout <= 0 {
		c.RequestTimeout = 2 * time.Second
	}
	if c.QueueSize <= 0 {
		c.QueueSize = c.BatchSize * c.MaxInFlight * 2
	}
}

type pending struct {
	req  Request
	resp chan result
}
type result struct {
	resp Response
	err  error
}

type Broker struct {
	oracle BatchOracle
	cfg    Config
	in     chan *pending
	sem    chan struct{}
	done   chan struct{}
	wg     sync.WaitGroup
	once   sync.Once
	sent   atomic.Int64
}

func New(oracle BatchOracle, cfg Config) *Broker {
	if oracle == nil {
		panic("batchbroker: nil oracle")
	}
	cfg.applyDefaults()
	b := &Broker{oracle: oracle, cfg: cfg, in: make(chan *pending, cfg.QueueSize), sem: make(chan struct{}, cfg.MaxInFlight), done: make(chan struct{})}
	b.wg.Add(1)
	go b.loop()
	return b
}

func (b *Broker) Infer(ctx context.Context, req Request) (Response, error) {
	p := &pending{req: req, resp: make(chan result, 1)}
	select {
	case b.in <- p:
	case <-b.done:
		return Response{}, ErrBrokerClosed
	case <-ctx.Done():
		return Response{}, ctx.Err()
	}
	select {
	case r := <-p.resp:
		return r.resp, r.err
	case <-b.done:
		return Response{}, ErrBrokerClosed
	case <-ctx.Done():
		return Response{}, ctx.Err()
	}
}

func (b *Broker) Close() { b.once.Do(func() { close(b.done); b.wg.Wait() }) }

func (b *Broker) loop() {
	defer b.wg.Done()
	for {
		var first *pending
		select {
		case <-b.done:
			return
		case first = <-b.in:
		}
		if first == nil {
			return
		}
		batch := []*pending{first}
		timer := time.NewTimer(b.cfg.FlushInterval)
		collecting := true
		for collecting && len(batch) < b.cfg.BatchSize {
			select {
			case <-b.done:
				timer.Stop()
				fail(batch, ErrBrokerClosed)
				return
			case p := <-b.in:
				if p == nil {
					collecting = false
					break
				}
				batch = append(batch, p)
			case <-timer.C:
				collecting = false
			}
		}
		timer.Stop()
		select {
		case b.sem <- struct{}{}:
		case <-b.done:
			fail(batch, ErrBrokerClosed)
			return
		}
		b.wg.Add(1)
		go func(batch []*pending) {
			defer b.wg.Done()
			defer func() { <-b.sem }()
			b.dispatch(batch)
		}(batch)
	}
}

func (b *Broker) dispatch(batch []*pending) {
	start := time.Now()
	reqs := make([]Request, len(batch))
	for i, p := range batch {
		reqs[i] = p.req
	}
	ctx, cancel := context.WithTimeout(context.Background(), b.cfg.RequestTimeout)
	defer cancel()
	resps, err := b.oracle.InferBatch(ctx, reqs)
	if err != nil {
		fail(batch, err)
		return
	}
	if len(resps) != len(batch) {
		fail(batch, fmt.Errorf("%w: got %d for %d", ErrBadOracle, len(resps), len(batch)))
		return
	}
	for i, p := range batch {
		p.resp <- result{resp: resps[i]}
	}
	if n := b.sent.Add(1); n%50 == 0 {
		log.Printf("batchbroker: batch=%d latency=%s", len(batch), time.Since(start))
	}
}

func fail(batch []*pending, err error) {
	for _, p := range batch {
		p.resp <- result{err: err}
	}
}
