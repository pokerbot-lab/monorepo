package vrrun

import (
	"encoding/json"
	"math"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/ledger"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

func TestHeadArenaIdentifiesItsRunAndNeverShowsReportsFromAnotherRun(t *testing.T) {
	const run = "vr-league-v17"
	dir := t.TempDir()
	h := HeadArenaHandler(run, dir)
	reports := func() []HeadAuditReport {
		t.Helper()
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("GET", "/reports", nil))
		if w.Code != 200 || w.Header().Get("X-Pokerlab-VR-Run") != run {
			t.Fatalf("wrong arena response: %d / %v", w.Code, w.Header())
		}
		var got []HeadAuditReport
		if err := json.Unmarshal(w.Body.Bytes(), &got); err != nil {
			t.Fatal(err)
		}
		return got
	}
	if got := reports(); len(got) != 0 {
		t.Fatalf("new run has reports before its first audit: %v", got)
	}
	report := HeadAuditReport{Protocol: HeadAuditProtocol, Run: "vr-league-other", Iteration: 17,
		Formats: make([]HeadFormat, 3)}
	if err := saveAudit(filepath.Join(dir, run+"-i00017-foreign.json"), report); err != nil {
		t.Fatal(err)
	}
	report.Run, report.Iteration, report.PolicyIteration = run, 1, 124
	if err := saveAudit(filepath.Join(dir, run+"-i00001.json"), report); err != nil {
		t.Fatal(err)
	}
	if got := reports(); len(got) != 1 || got[0].Iteration != 1 || got[0].PolicyIteration != 124 {
		t.Fatalf("expected only the v17 I1 report: %+v", got)
	}
}

func TestHeadArenaValidatesDynamicFitFromCommittedRows(t *testing.T) {
	p := freshEpochParent(17)
	sha := strings.Repeat("a", 64)
	g := Generation{Iteration: 2, Config: p,
		Shards:  []sealedShard{{Receipt: vr.ShardReceipt{Advantage: 12_000}}, {Receipt: vr.ShardReceipt{Advantage: 13_000}}},
		Weights: map[string]ledger.Artifact{"R": {Digest: sha}, "r": {Digest: sha}},
		Fits:    map[string]*vrwire.Result{}}
	for role, rows := range map[string]int64{"R": 25_000, "r": 25_000} {
		spec := budget(p.Recipe, role)
		epochs := p.AdvantageEpochs.forRole(role)
		steps, sampled := epochs*13, int64(epochs)*rows // ceil(25,000/2048) batches per epoch
		var order []string
		for range epochs {
			order = append(order, sha)
		}
		fit := &vrwire.Result{Sha256: sha, Steps: int32(steps), Sampled: sampled,
			Parameters: int64(spec.MinParameters), Eligible: rows, Examples: rows, Seen: rows,
			Batch: int32(p.AdvBatch), Microbatch: int32(p.MicroBatch), AdamSteps: int32(steps + 15), SelectionSha256: sha, AdvantageEpochSha256: order}
		g.Fits[role] = fit
		if err := validateHeadAuditFit(&g, role); err != nil {
			t.Fatalf("valid dynamic %s fit rejected: %v", role, err)
		}
		fit.Steps--
		if err := validateHeadAuditFit(&g, role); err == nil {
			t.Fatalf("accepted a truncated %s fit", role)
		}
		fit.Steps++
		fit.Sha256 = strings.Repeat("b", 64)
		if err := validateHeadAuditFit(&g, role); err == nil {
			t.Fatalf("accepted a mismatched %s archive digest", role)
		}
		fit.Sha256 = sha
	}

}

func TestPairedHeadArenaUsesIdenticalBlocks(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, tournament := range []bool{false, true} {
		opt := HeadAuditOptions{Seed: 9157, Blocks: 16, Workers: 4, Tournament: tournament}
		rows, err := compareHeads(t.Context(), rules, opt, fixedGrid, fixedGrid, fixedGrid)
		if err != nil {
			t.Fatal(err)
		}
		if len(rows) != 3 {
			t.Fatalf("want three distinct formats, got %+v", rows)
		}
		for i, row := range rows {
			seats := 2
			if i == 2 {
				seats = 3
			}
			if row.ROnly != row.Predictive || row.Difference != (HeadEstimate{}) ||
				row.Blocks != opt.Blocks || row.Games != opt.Blocks*seats {
				t.Fatalf("identical policies must tie with identical seeds: %+v", row)
			}
			neutral := 0.
			if tournament {
				neutral = 1 / float64(seats)
			}
			if math.Abs(row.ROnly.Mean-neutral) > 1e-12 {
				t.Fatalf("rotated positions with identical policies must be neutral: %+v", row)
			}
		}
	}
}
