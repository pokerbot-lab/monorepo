package main

import (
	"testing"

	"pokerlab/internal/cfr"
)

func TestTelemetrySnapshotCarriesHandStreetAndActions(t *testing.T) {
	tm := newTelemetry()
	tm.attempt(5)
	var actions cfr.TraversalActions
	actions.TreeOpponents[1][1][2] = 3
	tm.record(5, &actions)
	targets, rows := tm.snapshot("run", 1)
	var found bool
	for _, x := range targets {
		if x.Hand == 5 {
			found = true
			if x.Attempts != 1 || x.StreetTrees[1] != 3 {
				t.Fatalf("target = %+v", x)
			}
		}
	}
	if !found {
		t.Fatal("hand 5 missing")
	}
	var action bool
	for _, row := range rows {
		if row.Decisions == 3 && row.Street == "flop" && row.Source == "tree-opponents" && row.Format == "3max" {
			action = true
		}
	}
	if !action {
		t.Fatalf("actions = %+v", rows)
	}
}
