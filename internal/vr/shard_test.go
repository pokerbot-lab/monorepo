package vr

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"testing"

	"pokerlab/internal/poker"

	"github.com/parquet-go/parquet-go"
)

func TestSealedShardDistinguishesForcedFromDepthAbort(t *testing.T) {
	rules := testRules(t)
	starts := []ScheduledStart{
		{Start: Start{poker.HandBoundary{Hand: 1, Button: 0, Stacks: [3]int{500, 500, 500}}, 2}},
		{Start: Start{poker.HandBoundary{Hand: 32, Button: 1, Clock: 4800, Stacks: [3]int{0, 5, 1495}}, 1}, Requested: Deep},
	}
	c := Collection{Seed: 121, Iteration: 3, Workers: 2, MaxHandDecisions: 1}
	var data bytes.Buffer
	got, err := c.WriteShard(t.Context(), &data, rules, starts, 41, .6, alwaysCall, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got.Episodes != 2 || got.Aborted != 1 || got.Forced != 1 || got.Backfill != 1 || got.Decisions != 0 ||
		got.Bytes != int64(data.Len()) || got.SHA256 != fmt.Sprintf("%x", sha256.Sum256(data.Bytes())) {
		t.Fatalf("wrong sealed receipt: %+v", got)
	}
	f, err := parquet.OpenFile(bytes.NewReader(data.Bytes()), got.Bytes)
	if err != nil {
		t.Fatal(err)
	}
	r := parquet.NewGenericReader[HandRow](f)
	defer r.Close()
	rows := make([]HandRow, 2)
	if n, err := r.Read(rows); n != 2 || err != nil && err != io.EOF {
		t.Fatalf("failed to read both episode markers: %d / %v", n, err)
	}
	a, b := rows[0], rows[1]
	if a.Episode != 41 || a.Step != -1 || !a.Aborted || len(a.Payoff) != 0 || len(a.Observation) != 0 {
		t.Fatalf("depth abort leaked partial results: %+v", a)
	}
	if b.Episode != 42 || b.Step != -1 || b.Aborted || len(b.Payoff) != 3 || !closeTo(b.Payoff[1]+b.Payoff[2], 0) {
		t.Fatalf("did not preserve forced-hand settlement: %+v", b)
	}
}

func TestHandPayoffFromSidePotsAndTies(t *testing.T) {
	rules := testRules(t)
	b := poker.HandBoundary{Hand: 2, Button: 0, Clock: 33, Stacks: [3]int{125, 500, 875}}
	var sidePot, tie bool
	for seed := uint64(0); seed < 1000 && !(sidePot && tie); seed++ {
		s, err := b.Redeal(rules, 0, seed)
		if err != nil {
			t.Fatal(err)
		}
		for !s.Terminal() {
			grid, mask := s.Grid()
			slot := 1
			if mask&(1<<5) != 0 {
				slot = 5
			}
			s, err = s.NextInHand(grid[slot])
			if err != nil {
				t.Fatal(err)
			}
		}
		out, err := handPayoff(s, b, 1500)
		if err != nil || !closeTo(out[0]+out[1]+out[2], 0) {
			t.Fatalf("bad chip accounting: %v / %v", out, err)
		}
		// Seat 0 wins the 375 main pot, seat 1 wins the 750 side pot,
		// and seat 2 gets its uncalled 375 back.
		if s.Players[0].Stack == 375 && s.Players[1].Stack == 750 {
			sidePot = true
			if out != ([3]float64{250. / 1500, 250. / 1500, -500. / 1500}) {
				t.Fatalf("wrong delta across side pots: %v", out)
			}
		}
		// Board plays for everybody: main and side pots split and all
		// three stacks end up exactly where they started.
		if s.Players[0].Stack == 125 && s.Players[1].Stack == 500 && s.Players[2].Stack == 875 {
			tie = true
			if out != ([3]float64{}) {
				t.Fatalf("tie has nonzero reward: %v", out)
			}
		}
	}
	if !sidePot || !tie {
		t.Fatalf("fixtures did not cover both settlements: side pot=%v, tie=%v", sidePot, tie)
	}
}
