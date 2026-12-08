package lab

import "testing"

func TestFollowerCoverageRangeBeforeFirstContinuationCommit(t *testing.T) {
	o := Options{ChipParent: &ChipParent{Generation: 25}, Iterations: 28}
	for _, tc := range []struct {
		source    string
		committed int
		first     int
		last      int
	}{
		{"live", 0, 26, 26},
		{"live", 26, 26, 27},
		{"live", 28, 27, 28},
		{"archive", 0, 26, 25},
		{"archive", 26, 26, 26},
	} {
		s := monitorLive{Status: Status{Source: tc.source}, Committed: tc.committed}
		first, last := followerCoverageRange(o, s)
		if first != tc.first || last != tc.last {
			t.Fatalf("%s committed=%d: got %d–%d, want %d–%d", tc.source, tc.committed, first, last, tc.first, tc.last)
		}
	}
}
