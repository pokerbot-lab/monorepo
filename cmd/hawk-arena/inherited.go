package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"

	poker "github.com/pokerbot-lab/poker-core/game"
)

func loadHU(path string, rules poker.Rules) ([]poker.HandBoundary, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []poker.HandBoundary
	scan := bufio.NewScanner(f)
	scan.Buffer(nil, 1<<20)
	for scan.Scan() {
		var t boundaryTournament
		if err := json.Unmarshal(scan.Bytes(), &t); err != nil {
			return nil, err
		}
		for _, r := range t.B {
			b := poker.HandBoundary{Hand: r[6], Button: r[3], Clock: r[5], Stacks: [3]int{r[0], r[1], r[2]}}
			if b.Active() != 2 {
				continue
			}
			if !b.Valid(rules, b.Button) {
				return nil, fmt.Errorf("invalid HU boundary %+v", b)
			}
			out = append(out, b)
			break
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no HU openings in %s", path)
	}
	return out, scan.Err()
}

func huRotation(b poker.HandBoundary, id int) [3]int {
	var players [3]int
	for seat, stack := range b.Stacks {
		switch {
		case stack == 0:
			players[seat] = 2
		case seat == b.Button:
			players[seat] = id % 2
		default:
			players[seat] = (id + 1) % 2
		}
	}
	return players
}
