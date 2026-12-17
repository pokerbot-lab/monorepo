package vrrun

import (
	"encoding/json"
	"math"
	"math/bits"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/vr"
)

func TestFixedPolicyProbeBank(t *testing.T) {
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	bank, err := buildProbeBank(t.Context(), rules)
	if err != nil {
		t.Fatal(err)
	}
	repeat, err := buildProbeBank(t.Context(), rules)
	if err != nil {
		t.Fatal(err)
	}
	if !shaRE.MatchString(bank.sha256) || repeat.sha256 != bank.sha256 {
		t.Fatalf("fixed probe set changed: %s vs %s", bank.sha256, repeat.sha256)
	}
	for format, streets := range bank.groups {
		for street, positions := range streets {
			if len(positions) != probePerStratum {
				t.Fatalf("%s street %d has %d positions, want %d", probeFormats[format], street, len(positions), probePerStratum)
			}
			for _, pos := range positions {
				var obs wire.Observation
				if err := proto.Unmarshal(pos.data, &obs); err != nil {
					t.Fatal(err)
				}
				seats := 2
				if probeFormats[format] == "3-max" {
					seats = 3
				}
				if obs.Globals[0] != int32(street) || obs.Globals[1] != int32(seats) ||
					!obs.ExactBlindClock || uint32(pos.mask) != obs.Legal || bits.OnesCount16(pos.mask) < 2 {
					t.Fatalf("incorrect %s probe position: %v", probeFormats[format], &obs)
				}
			}
		}
	}
}

func TestPolicyProbeDistinguishesClippingFromRawZero(t *testing.T) {
	var g policyProbeGroup
	for _, row := range [][3]vr.Values{
		{{-2, -1, math.NaN()}, {-3, -1, math.Inf(1)}, {-3, -1}}, // Ignore illegal slots; fallback picks 1.
		{{}, {}, {}},              // Truly all zero.
		{{4, 0}, {0, 2}, {2, 2}},  // Predictive is uniform but has positive scores.
		{{math.NaN(), 1}, {}, {}}, // Invalid legal score; counted separately.
	} {
		if err := g.observe(0b000011, row[0], row[1], row[2]); err != nil {
			t.Fatal(err)
		}
	}
	want := [3]probePolicyStats{
		{AllZero: 2, NoPositive: 2, Uniform: 2, Pure: 1, Mass: vr.Distribution{2, 1}},
		{AllZero: 1, NoPositive: 2, Uniform: 1, Pure: 2, Mass: vr.Distribution{.5, 2.5}},
		{AllZero: 1, NoPositive: 2, Uniform: 2, Pure: 1, Mass: vr.Distribution{1, 2}},
	}
	if g.Positions != 4 || g.NonFinite != 1 || g.Legal != [poker.ActionCount]int{4, 4} ||
		g.CumulativeZero != 1 || g.CumulativeMaxAbs != 4 || g.InstantMaxAbs != 3 ||
		g.Policies != want || g.MatchInstant != 2 || g.TVInstantSum != .5 {
		t.Fatalf("incorrect diagnostic stats: %+v", g)
	}
}

func TestAdminReadsMatchingPolicyProbeReports(t *testing.T) {
	dir := t.TempDir()
	run, sha := "vr-probe-test", strings.Repeat("a", 64)
	report := policyProbeReport{
		Protocol: policyProbeProtocol, Run: run, BankSHA: sha, CumulativeSHA: sha, InstantSHA: sha,
		Groups: make([]policyProbeGroup, 12),
	}
	for _, i := range []int{1, 10, 11} {
		report.Iteration, report.PolicyIteration = i, i+1
		if i == 11 {
			report.Run = "vr-other"
		}
		if err := saveAudit(policyReportPath(dir, run, i), report); err != nil {
			t.Fatal(err)
		}
	}
	m := NewMonitor(run, 10000)
	m.LoadPolicyReportsFrom(dir)
	rec := httptest.NewRecorder()
	m.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/policy-diagnostics", nil))
	var out []policyProbeReport
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if rec.Code != 200 || rec.Header().Get("Cache-Control") != "no-store" ||
		len(out) != 2 || out[0].Iteration != 10 || out[1].Iteration != 1 {
		t.Fatalf("incorrect probe report response: %s", rec.Body.String())
	}
}

func TestAdminReadsAllLeagueLearners(t *testing.T) {
	dir := t.TempDir()
	run, sha := "vr-league-probe-test", strings.Repeat("a", 64)
	for agent := 1; agent <= 3; agent++ {
		path := learnerPolicyReportPath(dir, run, 1, agent)
		report := policyProbeReport{Protocol: policyProbeProtocol, Run: run, Iteration: 1, PolicyIteration: 124, Agent: agent,
			BankSHA: sha, CumulativeSHA: sha, InstantSHA: sha, Groups: make([]policyProbeGroup, 12)}
		if err := saveAudit(path, report); err != nil {
			t.Fatal(err)
		}
	}
	out := readPolicyReports(dir, run)
	if len(out) != 3 || out[0].Agent != 3 || out[1].Agent != 2 || out[2].Agent != 1 || out[2].PolicyIteration != 124 {
		t.Fatalf("incorrect independent league diagnostics: %v", out)
	}
}
