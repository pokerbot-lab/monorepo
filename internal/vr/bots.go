package vr

import (
	"context"
	"fmt"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
)

// Scripted opponents are public-information policies. They are deliberately
// weak and diverse; the league uses them as a population, never as a target.
const ScriptedBots = 6

// BotKind maps the stable arena/plan name to the scripted policy.
func BotKind(name string) (uint8, bool) {
	switch strings.TrimPrefix(name, "bot:") {
	case "nit-strict":
		return 1, true
	case "station-anypair":
		return 2, true
	case "maniac-push":
		return 3, true
	case "pf-standard":
		return 4, true
	case "gto-bluff":
		return 5, true
	case "tag-20":
		return 6, true
	default:
		return 0, false
	}
}

type BotPolicy func(context.Context, uint8, *wire.Observation) (Distribution, error)

func ScriptedBot(ctx context.Context, kind uint8, obs *wire.Observation) (Distribution, error) {
	if obs == nil || obs.GetLegal() == 0 || obs.GetLegal() > uint32(actionMask) || kind < 1 || kind > ScriptedBots {
		return Distribution{}, fmt.Errorf("invalid scripted opponent")
	}
	legal := uint16(obs.GetLegal())
	g := obs.GetGlobals()
	if len(g) < 28 || len(obs.GetCards()) < 2 {
		return Distribution{}, fmt.Errorf("incomplete scripted opponent observation")
	}
	preflop := g[0] == 0
	stack := g[16]
	toCall := g[9]
	pot := g[8]
	bb := g[7]
	if bb < 1 {
		bb = 1
	}
	score := preflopScore(obs.GetCards())
	strength, draw := boardStrength(obs.GetCards())
	eq := func() int {
		return int(botHash(obs) % 100)
	}
	raise := func(slots ...uint8) Distribution {
		for _, s := range slots {
			if legal&(1<<s) != 0 {
				return one(s)
			}
		}
		return fallback(legal)
	}
	call := func() Distribution {
		if legal&2 != 0 {
			return one(1)
		}
		return fallback(legal)
	}
	fold := func() Distribution { return fallback(legal) }
	ctx.Err()
	switch kind {
	case 1: // Nit-Strict
		r1, r2 := (obs.GetCards()[0]-1)%13, (obs.GetCards()[1]-1)%13
		premium := r1 == r2 && r1 >= 8 || (r1+r2 == 23 && min(r1, r2) == 11)
		if preflop {
			if premium {
				return raise(4, 3, 2, 5), nil
			}
			return fold(), nil
		}
		if strength >= 2 || draw >= 2 {
			if toCall == 0 {
				return call(), nil
			}
			if toCall*3 <= pot {
				return call(), nil
			}
		}
		return fold(), nil
	case 2: // Station-AnyPair
		pair := len(obs.GetCards()) >= 2 && obs.GetCards()[0]%13 == obs.GetCards()[1]%13
		if preflop {
			if pair {
				return call(), nil
			}
			return fold(), nil
		}
		if strength >= 1 || draw >= 1 {
			return call(), nil
		}
		return fold(), nil
	case 3: // Maniac-Push
		if preflop {
			if score >= 60 || eq() < 70 {
				return raise(5, 4, 3, 2), nil
			}
			return call(), nil
		}
		if eq() < 50 {
			return raise(5, 4, 3, 2), nil
		}
		return call(), nil
	case 4: // Push/Fold at 10bb
		if preflop && stack <= 10*bb {
			if score >= 72 {
				return raise(5, 4, 3, 2), nil
			}
			return fold(), nil
		}
		if preflop {
			if score >= 84 {
				return call(), nil
			}
			return fold(), nil
		}
		if strength >= 2 || draw >= 2 {
			return call(), nil
		}
		return fold(), nil
	default: // GTO-Bluff heuristic
		if preflop {
			if score >= 80 {
				return raise(3, 2, 4), nil
			}
			if score >= 55 {
				return call(), nil
			}
			return fold(), nil
		}
		if strength >= 3 || (strength >= 1 && draw >= 2) {
			return raise(4, 3, 5, 2), nil
		}
		if g[0] == 3 && eq() < 35 {
			return raise(4, 3, 2, 5), nil
		}
		if toCall*4 <= pot && strength >= 0 {
			return call(), nil
		}
		return fold(), nil
	}
}

func one(slot uint8) Distribution {
	var d Distribution
	d[slot] = 1
	return d
}

func fallback(legal uint16) Distribution {
	for slot := uint8(0); slot < poker.ActionCount; slot++ {
		if legal&(1<<slot) != 0 {
			return one(slot)
		}
	}
	return Distribution{}
}

func botHash(obs *wire.Observation) uint32 {
	h := uint32(2166136261)
	mix := func(v uint32) {
		h ^= v
		h *= 16777619
	}
	for _, c := range obs.GetCards() {
		mix(c)
	}
	for _, v := range obs.GetGlobals() {
		mix(uint32(v))
	}
	for _, v := range obs.GetHistory() {
		mix(uint32(v))
	}
	return h
}

func preflopScore(cards []uint32) int {
	if len(cards) < 2 {
		return 0
	}
	r1, r2 := (cards[0]-1)%13, (cards[1]-1)%13
	if r1 < r2 {
		r1, r2 = r2, r1
	}
	s1, s2 := (cards[0]-1)/13, (cards[1]-1)/13
	score := int(r1)*4 + int(r2)*2
	if r1 == r2 {
		score += 80
	}
	if s1 == s2 {
		score += 12
	}
	if r1-r2 == 1 || r1-r2 == 2 {
		score += 6
	}
	return score
}

// boardStrength returns made-hand and draw scores on the current board.
func boardStrength(cards []uint32) (made, draw int) {
	if len(cards) < 5 {
		return 0, 0
	}
	all := cards
	ranks := [13]int{}
	suits := [4]int{}
	for _, id := range all {
		if id == 0 {
			continue
		}
		ranks[(id-1)%13]++
		suits[(id-1)/13]++
	}
	for _, n := range ranks {
		if n >= 4 {
			made = 6
		} else if n == 3 && made < 4 {
			made = 4
		} else if n == 2 && made < 2 {
			made = 2
		}
	}
	for _, n := range suits {
		if n >= 5 {
			made = max(made, 5)
		} else if n == 4 {
			draw = max(draw, 2)
		}
	}
	// Any five-rank window with four occupied ranks is an open straight draw.
	for i := 0; i <= 8; i++ {
		n := 0
		for r := i; r < i+5; r++ {
			if ranks[r] > 0 {
				n++
			}
		}
		if n >= 4 {
			draw = max(draw, 2)
		}
		if n == 5 {
			made = max(made, 3)
		}
	}
	if made == 0 {
		// Top pair approximation, so weak bots do not fold every pair.
		for _, id := range cards[:2] {
			r := (id - 1) % 13
			if ranks[r] >= 2 {
				made = 1
			}
		}
	}
	return made, draw
}
