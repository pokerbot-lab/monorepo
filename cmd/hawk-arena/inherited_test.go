package main

import (
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func TestPairedInheritedHU(t *testing.T) {
	for empty := range 3 {
		b := poker.HandBoundary{Button: (empty + 1) % 3, Stacks: [3]int{500, 500, 500}}
		b.Stacks[empty] = 0
		b.Stacks[b.Button] = 1000
		a, c := huRotation(b, 42), huRotation(b, 43)
		if a[empty] != 2 || c[empty] != 2 || a[b.Button] != 0 || c[b.Button] != 1 || a[(empty+2)%3] != 1 || c[(empty+2)%3] != 0 {
			t.Fatal(a, c)
		}
	}
}
