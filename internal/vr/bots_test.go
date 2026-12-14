package vr

import (
	"context"
	"testing"

	wire "github.com/pokerbot-lab/poker-core/observation"
)

func TestScriptedBotsAlwaysChooseALegalAction(t *testing.T) {
	g := make([]int32, 28)
	g[0], g[7], g[8], g[9], g[16] = 0, 20, 30, 10, 500
	o := &wire.Observation{Cards: []uint32{2, 7, 0, 0, 0, 0, 0}, Globals: g, Legal: 0b100111}
	for kind := uint8(1); kind <= ScriptedBots; kind++ {
		d, err := ScriptedBot(context.Background(), kind, o)
		if err != nil {
			t.Fatalf("bot %d: %v", kind, err)
		}
		var total float64
		for slot, p := range d {
			if p != 0 && o.GetLegal()&(1<<slot) == 0 {
				t.Fatalf("bot %d chose illegal slot %d", kind, slot)
			}
			total += p
		}
		if total != 1 {
			t.Fatalf("bot %d distribution sums to %v", kind, total)
		}
	}
}
