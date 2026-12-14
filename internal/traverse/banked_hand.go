package traverse

import (
	"fmt"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/wire"
)

func bankedBoundary(root *wire.TraverseRoot) (b poker.HandBoundary, allocated bool, err error) {
	v := root.GetBankedHand()
	b.Hand = int(v.GetHand())
	if b.Hand < 1 || b.Hand > cfr.MatchedLastHand || len(v.ProtoReflect().GetUnknown()) != 0 {
		return b, false, fmt.Errorf("invalid banked target")
	}
	b.Button, b.Clock = int(v.GetButton()), int(v.GetClock())
	if len(v.Stacks) == 0 && b.Clock == 0 && b.Button == 0 {
		return b, false, nil
	}
	if len(v.Stacks) != poker.Seats {
		return b, false, fmt.Errorf("invalid banked stacks")
	}
	for i, n := range v.Stacks {
		b.Stacks[i] = int(n)
	}
	return b, true, nil
}

// CheckBankedHandReceipt also works with a descriptor-less synthetic job for
// a read-only coverage scan. Leased jobs additionally pin every slot.
func CheckBankedHandReceipt(j *wire.TraverseJob, s *wire.TraverseCounts) error {
	targets, formats := s.GetBankedTargets(), s.GetBankedDecisionPlayers()
	if !j.GetBankedHandRegret() {
		if len(targets) != 0 || len(formats) != 0 {
			return fmt.Errorf("banked coverage on an ordinary job")
		}
		return nil
	}
	if uint64(len(targets)) != s.GetRoots() || len(formats) != len(targets) ||
		len(j.Roots) != 0 && len(j.Roots) != len(targets) || len(s.RegretHandRoots) != 3 || len(s.RegretHandReached) != 3 {
		return fmt.Errorf("banked coverage dimensions differ from quota slots")
	}
	var bands, useful [3]uint64
	for i, h := range targets {
		f := formats[i]
		if h == 0 || int(h) > cfr.MatchedLastHand || f != 0 && f != 2 && f != 3 {
			return fmt.Errorf("invalid banked coverage slot %d", i)
		}
		if len(j.Roots) > 0 {
			b, allocated, err := bankedBoundary(j.Roots[i])
			if err != nil || b.Hand != int(h) || f != 0 && (!allocated || int(f) != b.Active()) {
				return fmt.Errorf("banked coverage differs from assigned start in slot %d", i)
			}
		}
		k := cfr.RegretHandBand(int(h))
		bands[k]++
		if f != 0 {
			useful[k]++
		}
	}
	if bands != [3]uint64(s.RegretHandRoots) || useful[0]+useful[1]+useful[2] > s.Examples {
		return fmt.Errorf("banked coverage disagrees with totals")
	}
	for k, n := range useful {
		if n > s.RegretHandReached[k] {
			return fmt.Errorf("more useful banked trees than reached targets")
		}
	}
	return nil
}
