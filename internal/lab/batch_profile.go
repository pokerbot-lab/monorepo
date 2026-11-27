package lab

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"log"
	"math"
	"slices"
	"time"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

const (
	maxBatchProfileRoots = 128
	maxTraceRows         = 256
	maxTraceBytes        = 256 << 10
	batchProfileRepeats  = 2
	batchProfileMethod   = "fixed-per-tournament-inference-replay:v1"
)

type inferenceRequest struct {
	model *wire.Model
	obs   []byte
}

type inferenceTrace struct {
	rows      []inferenceRequest
	bytes     int
	truncated bool
}

func (t *inferenceTrace) record(model *wire.Model, obs []byte) {
	if t.truncated {
		return
	}
	if len(t.rows) == maxTraceRows || len(obs) > maxTraceBytes-t.bytes {
		t.truncated = true
		return
	}
	t.rows = append(t.rows, inferenceRequest{model, slices.Clone(obs)})
	t.bytes += len(obs)
}

type tracePredictor struct {
	source neural.Predictor
	trace  *inferenceTrace
}

func (p tracePredictor) Predict(ctx context.Context, model *wire.Model, obs []byte) (neural.Vector, error) {
	p.trace.record(model, obs)
	return p.source.Predict(ctx, model, obs)
}

type BatchSample struct {
	Seconds          float64      `json:"seconds"`
	RequestsPerSec   float64      `json:"requests_per_second"`
	RequestP95MS     float64      `json:"request_p95_ms"`
	MaxAbsLogitDelta float64      `json:"max_abs_logit_delta"`
	Inference        neural.Stats `json:"inference"`
}

type BatchProfileCase struct {
	Workers          int           `json:"workers"`
	WaitNS           time.Duration `json:"batch_wait_ns"`
	MedianRPS        float64       `json:"median_requests_per_second"`
	MedianP95MS      float64       `json:"median_request_p95_ms"`
	MedianBatchSize  float64       `json:"median_batch_size"`
	MaxAbsLogitDelta float64       `json:"max_abs_logit_delta"`
	Samples          []BatchSample `json:"samples"`
}

type BatchProfile struct {
	Method      string             `json:"method"`
	TraceSHA256 string             `json:"trace_sha256"`
	Roots       int                `json:"captured_roots"`
	Nonempty    int                `json:"replayed_roots"`
	Truncated   int                `json:"truncated_roots"`
	Requests    int                `json:"requests"`
	Models      int                `json:"models"`
	BatchCap    int                `json:"batch_cap"`
	Cases       []BatchProfileCase `json:"cases"`
}

type inferenceReplay struct {
	traces  [][]inferenceRequest
	offsets []int
	warmup  []inferenceRequest
	rows    int
}

func prepareReplay(traces []inferenceTrace, report *BatchProfile) inferenceReplay {
	replay := inferenceReplay{}
	h := sha256.New()
	seen := make(map[[3]string]bool)
	write := func(data []byte) {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], uint32(len(data)))
		h.Write(b[:])
		h.Write(data)
	}
	for _, trace := range traces {
		if trace.truncated {
			report.Truncated++
		}
		if len(trace.rows) == 0 {
			continue
		}
		replay.traces = append(replay.traces, trace.rows)
		replay.offsets = append(replay.offsets, replay.rows)
		replay.rows += len(trace.rows)
		var length [4]byte
		binary.LittleEndian.PutUint32(length[:], uint32(len(trace.rows)))
		h.Write(length[:])
		for _, row := range trace.rows {
			key := [3]string{row.model.Id, row.model.Head, row.model.ProfileId}
			if !seen[key] {
				seen[key] = true
				replay.warmup = append(replay.warmup, row)
			}
			for _, field := range key {
				write([]byte(field))
			}
			write(row.obs)
		}
	}
	report.TraceSHA256 = hex.EncodeToString(h.Sum(nil))
	report.Requests, report.Models, report.Nonempty = replay.rows, len(seen), len(replay.traces)
	return replay
}

func batchCases(workers, roots int, wait time.Duration) []BatchProfileCase {
	base := min(workers, roots)
	double := min(2*base, roots, 1024)
	var result []BatchProfileCase
	seen := make(map[[2]int64]bool)
	for _, workers := range []int{base, double} {
		for _, w := range []time.Duration{wait, 250 * time.Microsecond, time.Millisecond} {
			key := [2]int64{int64(workers), int64(w)}
			if !seen[key] {
				seen[key] = true
				result = append(result, BatchProfileCase{Workers: workers, WaitNS: w})
			}
		}
	}
	return result
}

func (r *run) profileBatches(ctx context.Context, it int, traces []inferenceTrace) (*BatchProfile, error) {
	opt := r.options
	report := &BatchProfile{Method: batchProfileMethod, Roots: len(traces), BatchCap: opt.InferenceBatch}
	replay := prepareReplay(traces, report)
	if replay.rows == 0 {
		return nil, fmt.Errorf("batch profile captured no neural requests")
	}
	report.Cases = batchCases(opt.Workers, len(replay.traces), opt.BatchWait)
	log.Printf("batch profile: %d fixed requests, %d model versions, %d traces (%d truncated)",
		report.Requests, report.Models, report.Nonempty, report.Truncated)
	var reference []neural.Vector
	// First pass starts from the configured baseline. Reverse the second
	// pass so the first and last settings do not always run cold or late.
	for pass := range batchProfileRepeats {
		for i := range report.Cases {
			index := i
			if pass%2 != 0 {
				index = len(report.Cases) - 1 - i
			}
			c := &report.Cases[index]
			for _, sample := range replay.warmup {
				if _, err := r.hub.Infer(ctx, sample.model, [][]byte{sample.obs}); err != nil {
					return nil, err
				}
			}
			var counts cfr.Counters
			r.monitor.Stage(it, "batch-profile", fmt.Sprintf("%d workers, %s, pass %d", c.Workers, c.WaitNS, pass+1),
				"requests", replay.rows, &counts)
			cfg := opt.batcherConfig()
			cfg.CacheBytes, cfg.MaxWait, cfg.QueueSize = 0, c.WaitNS, max(cfg.BatchSize, c.Workers)
			sample, predictions, err := replay.measure(ctx, cfg, c.Workers, r.hub.Infer, &counts, reference)
			if err != nil {
				return nil, err
			}
			if reference == nil {
				reference = predictions
			}
			c.Samples = append(c.Samples, sample)
			c.MaxAbsLogitDelta = max(c.MaxAbsLogitDelta, sample.MaxAbsLogitDelta)
			log.Printf("batch profile %d workers / %s pass %d: %.0f rows/s; p95 %.2f ms; mean batch %.1f",
				c.Workers, c.WaitNS, pass+1, sample.RequestsPerSec, sample.RequestP95MS, sample.Inference.MeanBatchSize)
		}
	}
	for i := range report.Cases {
		c := &report.Cases[i]
		// With two repeats the median is their midpoint.
		for _, s := range c.Samples {
			c.MedianRPS += s.RequestsPerSec / batchProfileRepeats
			c.MedianP95MS += s.RequestP95MS / batchProfileRepeats
			c.MedianBatchSize += s.Inference.MeanBatchSize / batchProfileRepeats
		}
	}
	return report, nil
}

func (w inferenceReplay) measure(ctx context.Context, cfg neural.Config, workers int, infer neural.InferenceFunc,
	counts *cfr.Counters, reference []neural.Vector,
) (BatchSample, []neural.Vector, error) {
	b := neural.NewBatcher(ctx, cfg, infer)
	defer b.Close()
	var values []neural.Vector
	if reference == nil {
		values = make([]neural.Vector, w.rows)
	}
	deltaByRoot := make([]float64, len(w.traces))
	latency := make([]time.Duration, w.rows)
	started := time.Now()
	err := cfr.Parallel(ctx, len(w.traces), workers, func(ctx context.Context, i int) error {
		for k, row := range w.traces[i] {
			j := w.offsets[i] + k
			t := time.Now()
			v, err := b.Predict(ctx, row.model, row.obs)
			latency[j] = time.Since(t)
			if err != nil {
				return err
			}
			if reference == nil {
				values[j] = v
			} else {
				for a, x := range v {
					deltaByRoot[i] = max(deltaByRoot[i], math.Abs(float64(x)-float64(reference[j][a])))
				}
			}
			counts.Roots.Add(1)
		}
		return nil
	})
	elapsed := time.Since(started).Seconds()
	if err != nil {
		return BatchSample{}, nil, err
	}
	stats := b.Stats()
	if stats.Queries != uint64(w.rows) || stats.Hits != 0 || stats.Coalesced != 0 {
		return BatchSample{}, nil, fmt.Errorf("batch replay expected %d uncached requests, got %d queries", w.rows, stats.Queries)
	}
	slices.Sort(latency)
	p95 := latency[(95*len(latency)+99)/100-1]
	return BatchSample{Seconds: elapsed, RequestsPerSec: float64(w.rows) / elapsed,
		RequestP95MS: float64(p95) / float64(time.Millisecond), MaxAbsLogitDelta: slices.Max(deltaByRoot),
		Inference: stats}, values, nil
}
