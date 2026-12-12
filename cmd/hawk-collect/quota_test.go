package main

import (
	"math"
	"testing"
)

func TestStreetQuotaConvergesToShares(t *testing.T) {
	q, err := newStreetQuota("32,24,22,22")
	if err != nil {
		t.Fatal(err)
	}
	if q == nil {
		t.Fatal("quota not parsed")
	}
	var counts [4]int
	const rounds = 20000
	for i := 0; i < rounds; i++ {
		s := q.pick()
		counts[s]++
		q.record(s, 1)
	}
	for s := 0; s < 4; s++ {
		got := float64(counts[s]) / rounds
		if math.Abs(got-q.share[s]) > 0.01 {
			t.Fatalf("street %d share %.3f, want %.3f", s, got, q.share[s])
		}
	}
}

func TestStreetQuotaRejectsBadSpecs(t *testing.T) {
	for _, spec := range []string{"32,24,22", "a,b,c,d", "32,24,22,-1"} {
		if _, err := newStreetQuota(spec); err == nil {
			t.Fatalf("accepted invalid spec %q", spec)
		}
	}
	q, err := newStreetQuota("")
	if err != nil || q != nil {
		t.Fatalf("empty spec should disable quotas, got %v %v", q, err)
	}
}
