package main

import (
	"fmt"
	"strconv"
	"strings"
	"sync"
)

// streetQuota steers the emitted row mix towards fixed street shares. Their V9
// runs 32/24/22/22 because a corpus dominated by river rows starves preflop.
// Each root emits only the currently scarcest street, which is how the mix is
// enforced when roots are hands rather than single states.
type streetQuota struct {
	mu    sync.Mutex
	share [4]float64
	count [4]int64
	total int64
}

// newStreetQuota parses "32,24,22,22" percentages. An empty spec or one that
// does not sum to 100 disables quotas.
func newStreetQuota(spec string) (*streetQuota, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, nil
	}
	parts := strings.Split(spec, ",")
	if len(parts) != 4 {
		return nil, fmt.Errorf("street quotas need four values: %q", spec)
	}
	q := &streetQuota{}
	var sum float64
	for i, part := range parts {
		v, err := strconv.ParseFloat(strings.TrimSpace(part), 64)
		if err != nil || v < 0 {
			return nil, fmt.Errorf("invalid street quota %q", part)
		}
		q.share[i] = v
		sum += v
	}
	if sum <= 0 {
		return nil, fmt.Errorf("street quotas must be positive")
	}
	for i := range q.share {
		q.share[i] /= sum
	}
	return q, nil
}

// pick returns the street furthest below its quota.
func (q *streetQuota) pick() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	best, bestDeficit := 0, -1.0
	next := float64(q.total + 1)
	for s := 0; s < 4; s++ {
		deficit := q.share[s]*next - float64(q.count[s])
		if deficit > bestDeficit {
			best, bestDeficit = s, deficit
		}
	}
	return best
}

// record accounts the rows actually emitted for the picked street.
func (q *streetQuota) record(street, rows int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if street < 0 || street > 3 {
		return
	}
	q.count[street] += int64(rows)
	q.total += int64(rows)
}
