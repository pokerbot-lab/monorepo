package wta

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestLinearTableEqualsChipShare(t *testing.T) {
	table := Linear(1500)
	for _, chips := range []int{0, 1, 250, 500, 750, 1200, 1499, 1500} {
		want := float64(chips) / 1500
		if got := table.Win(chips); math.Abs(got-want) > 1e-12 {
			t.Fatalf("chips %d: WTA %.12f, chip share %.12f", chips, got, want)
		}
	}
	// The delta must equal the chip-share delta, so the target is unchanged
	// when the table is analytic.
	before, after := 500, 1100
	if got, want := table.Delta(before, after), float64(after-before)/1500; math.Abs(got-want) > 1e-12 {
		t.Fatalf("delta %.12f, chip share delta %.12f", got, want)
	}
}

func TestWinIsBoundedAndMonotone(t *testing.T) {
	table := Linear(1500)
	prev := -1.0
	for s := 0; s <= 1500; s += 5 {
		v := table.Win(s)
		if v < 0 || v > 1 {
			t.Fatalf("probability %f out of range at %d", v, s)
		}
		if v < prev {
			t.Fatalf("not monotone at %d", s)
		}
		prev = v
	}
	if table.Win(-100) != 0 || table.Win(5000) != 1 {
		t.Fatal("out-of-range chips are not clamped to the ends")
	}
}

func TestNonLinearTableCapturesSurvivalValue(t *testing.T) {
	// A table where doubling up is worth more than the linear share: this is
	// the ICM effect the learned table is supposed to encode.
	table := Linear(1500)
	for s := 0; s <= 750; s++ {
		table.P[s] = 0.5 * table.P[s]
	}
	for s := 751; s <= 1500; s++ {
		table.P[s] = 0.5 + 0.5*(float64(s)-751)/749
	}
	low := table.Delta(250, 500)
	high := table.Delta(1000, 1250)
	if math.Abs(low-high) < 1e-6 {
		t.Fatalf("non-linear table produced equal deltas: %f and %f", low, high)
	}
	if low <= 0 || high <= 0 {
		t.Fatal("gaining chips must increase win probability")
	}
}

func TestLoadRejectsBrokenTables(t *testing.T) {
	dir := t.TempDir()
	if err := Linear(100).Save(filepath.Join(dir, "ok.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(filepath.Join(dir, "ok.json")); err != nil {
		t.Fatalf("valid table rejected: %v", err)
	}
	bad := []byte(`{"total":10,"p":[0,0.1,0.05]}`)
	if err := writeFile(filepath.Join(dir, "bad.json"), bad); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(filepath.Join(dir, "bad.json")); err == nil {
		t.Fatal("table with a non-monotone curve was accepted")
	}
	short := []byte(`{"total":10,"p":[0,0.1]}`)
	if err := writeFile(filepath.Join(dir, "short.json"), short); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(filepath.Join(dir, "short.json")); err == nil {
		t.Fatal("table with the wrong length was accepted")
	}
}

func writeFile(path string, data []byte) error {
	return os.WriteFile(path, data, 0o644)
}
