package neural

import "time"

type batchKey struct {
	id, head, profile                string
	exactBlindClock, stableAdvantage bool
}

type pendingBatch struct {
	rows     []*flight
	bytes    int
	bypasses int
}

type modelQueue struct {
	batches []pendingBatch
}

func (q *modelQueue) add(f *flight, limit int) {
	size := len(f.observation) + 8
	if n := len(q.batches); n == 0 || len(q.batches[n-1].rows) == limit ||
		q.batches[n-1].bytes+size > maxBatchObservationBytes {
		q.batches = append(q.batches, pendingBatch{})
	}
	tail := &q.batches[len(q.batches)-1]
	tail.rows = append(tail.rows, f)
	tail.bytes += size
}

const maxBatchBypasses = 2

type batchDispatch struct {
	key       batchKey
	ready     bool
	deadline  time.Time
	displaced *pendingBatch
}

// Schedule the oldest eligible batch: full (also at a byte boundary), or
// expired. The optional priority can bypass an old partial batch only when
// a large batch is already eligible; it never adds an idle collection window.
func nextBatch(queues map[batchKey]*modelQueue, cfg Config, now time.Time) (out batchDispatch) {
	var oldest, oldestLarge *pendingBatch
	var largeKey batchKey
	var oldestSealed bool
	older := func(a, b *pendingBatch) bool {
		return b == nil || a.rows[0].created.Before(b.rows[0].created)
	}
	for id, q := range queues {
		head := &q.batches[0]
		due := head.rows[0].created.Add(cfg.MaxWait)
		sealed := len(head.rows) >= cfg.BatchSize || len(q.batches) > 1
		if sealed || !now.Before(due) {
			if older(head, oldest) {
				out.key, oldest, oldestSealed = id, head, sealed
			}
			if cfg.PreferLarge && len(head.rows) >= LargeBatchRows && older(head, oldestLarge) {
				largeKey, oldestLarge = id, head
			}
		} else if out.deadline.IsZero() || due.Before(out.deadline) {
			out.deadline = due
		}
	}
	out.ready = oldest != nil
	if oldestLarge != nil && !oldestSealed && len(oldest.rows) < LargeBatchRows &&
		oldest.bypasses < maxBatchBypasses {
		out.key, out.displaced = largeKey, oldest
	}
	return out
}
