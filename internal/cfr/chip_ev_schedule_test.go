package cfr

import "testing"

type targetTickets struct {
	t     *testing.T
	draws [][2]int
}

func (r *targetTickets) IntN(n int) int {
	r.t.Helper()
	if len(r.draws) == 0 || r.draws[0][0] != n || r.draws[0][1] >= n {
		r.t.Fatalf("unexpected IntN(%d): %v", n, r.draws)
	}
	x := r.draws[0][1]
	r.draws = r.draws[1:]
	return x
}

func TestChipEVHandTargetBuckets(t *testing.T) {
	for _, tc := range []struct {
		draws [][2]int
		want  int
	}{
		{[][2]int{{100, 0}, {32007, 0}}, 1},
		{[][2]int{{100, 39}, {32007, 13674}}, 2},
		{[][2]int{{100, 39}, {32007, 32006}}, 6},
		{[][2]int{{100, 40}}, 7},
		{[][2]int{{100, 47}}, 7},
		{[][2]int{{100, 48}}, 8},
		{[][2]int{{100, 69}}, 8},
		{[][2]int{{100, 70}}, 9},
		{[][2]int{{100, 89}}, 9},
		{[][2]int{{100, 90}, {13700, 0}}, 10},
		{[][2]int{{100, 99}, {13700, 13699}}, 47},
	} {
		r := &targetTickets{t, tc.draws}
		if got := matchedHandTarget(r); got != tc.want || len(r.draws) != 0 {
			t.Fatalf("matched target %d, want %d", got, tc.want)
		}
	}
}
