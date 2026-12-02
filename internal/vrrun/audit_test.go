package vrrun

import (
	"reflect"
	"testing"

	"pokerlab/internal/poker"
)

func TestPairedAuditSeparatesFormatsAndIsScheduleIndependent(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	one, err := evaluate(t.Context(), rules, SnapshotID{}, SnapshotID{}, 96844, 64, 1, fixedGrid, fixedGrid)
	if err != nil {
		t.Fatal(err)
	}
	many, err := evaluate(t.Context(), rules, SnapshotID{}, SnapshotID{}, 96844, 64, 16, fixedGrid, fixedGrid)
	if err != nil || !reflect.DeepEqual(one, many) {
		t.Fatalf("audit depends on root scheduling: %v", err)
	}
	for i, name := range []string{"standalone-hu", "inherited-hu", "3-max"} {
		row := one.Formats[i]
		n := 2
		if i == 2 {
			n = 3
		}
		if row.Format != name || row.Tournaments != 64*n || row.Wins != 64 {
			t.Fatalf("self comparison must win exactly once per paired block: %+v", row)
		}
	}
}
