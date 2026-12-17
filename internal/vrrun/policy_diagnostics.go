package vrrun

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/bits"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"
	wire "github.com/pokerbot-lab/poker-core/observation"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

const (
	policyProbeProtocol = "pokerlab-vr-policy-probe-v1"
	policyProbeSuffix   = "-policy-probe-v1.json"
	policyProbeSeed     = 20261202
	probePerStratum     = 256
	probeTolerance      = 1e-9
)

var probeFormats = [...]string{"standalone-hu", "inherited-hu", "3-max"}

type probePosition struct {
	data []byte
	mask uint16
}

type probeBank struct {
	sha256 string
	groups [len(probeFormats)][4][]probePosition
}

func buildProbeBank(ctx context.Context, rules poker.Rules) (*probeBank, error) {
	type reservoir struct {
		seen int
		rng  *rand.Rand
		rows []*wire.Observation
	}
	var pools [len(probeFormats)][4]reservoir
	for format := range pools {
		for street := range pools[format] {
			pools[format][street].rng = poker.RNG(poker.Seed(policyProbeSeed, 7501, uint64(format), uint64(street)))
		}
	}
	// All positions come from fixed-grid tournaments, not from routes chosen
	// by the model being measured. A folded seat is still part of the 3-Max
	// format until it has actually been eliminated from the tournament.
	for _, players := range []int{2, 3} {
		r := rules
		r.StartingPlayers = players
		policy := func(ctx context.Context, obs *wire.Observation) (vr.Distribution, error) {
			if bits.OnesCount32(obs.Legal) >= 2 {
				format := 0
				if players == 3 {
					format = int(obs.Globals[1]) - 1
				}
				p := &pools[format][obs.Globals[0]]
				p.seen++
				if len(p.rows) < probePerStratum {
					p.rows = append(p.rows, obs)
				} else if i := p.rng.IntN(p.seen); i < probePerStratum {
					p.rows[i] = obs
				}
			}
			return fixedGrid(ctx, obs)
		}
		for i := range 256 {
			seed := poker.Seed(policyProbeSeed, 7502, uint64(players), uint64(i))
			if _, err := vr.CollectTournament(ctx, r, seed, 8192, 65536, policy); err != nil {
				return nil, err
			}
		}
	}
	bank := &probeBank{}
	digest := sha256.New()
	for format, streets := range pools {
		for street, p := range streets {
			_, _ = digest.Write([]byte{byte(format), byte(street)})
			for _, obs := range p.rows {
				data, err := proto.MarshalOptions{Deterministic: true}.Marshal(obs)
				if err != nil {
					return nil, err
				}
				_, _ = digest.Write(binary.LittleEndian.AppendUint32(nil, uint32(len(data))))
				_, _ = digest.Write(data)
				bank.groups[format][street] = append(bank.groups[format][street], probePosition{data, uint16(obs.Legal)})
			}
		}
	}
	bank.sha256 = hex.EncodeToString(digest.Sum(nil))
	return bank, nil
}

type probePolicyStats struct {
	AllZero    int             `json:"all_zero"`
	NoPositive int             `json:"no_positive"`
	Uniform    int             `json:"uniform"`
	Pure       int             `json:"pure"`
	Mass       vr.Distribution `json:"mass"` // sums over valid positions, not observed action counts
}

type policyProbeGroup struct {
	Format           string                 `json:"format"`
	Street           int                    `json:"street"`
	Positions        int                    `json:"positions"`
	NonFinite        int                    `json:"non_finite"`
	Legal            [poker.ActionCount]int `json:"legal"`
	CumulativeZero   int                    `json:"cumulative_zero"`
	CumulativeMaxAbs float64                `json:"cumulative_max_abs"`
	InstantMaxAbs    float64                `json:"instant_max_abs"`
	Policies         [3]probePolicyStats    `json:"policies"` // R-only, r-only, R+r
	MatchInstant     int                    `json:"match_instant"`
	TVInstantSum     float64                `json:"tv_instant_sum"`
}

func (g *policyProbeGroup) observe(mask uint16, rawR, rawr, predictive vr.Values) error {
	n := bits.OnesCount16(mask)
	if n < 2 || mask>>poker.ActionCount != 0 {
		return fmt.Errorf("invalid action mask in VR policy probe")
	}
	g.Positions++
	for a := range g.Legal {
		if mask&(1<<a) != 0 {
			g.Legal[a]++
		}
	}
	var clipped vr.Values
	var R, r float64
	for a := range clipped {
		if mask&(1<<a) == 0 {
			continue
		}
		for _, x := range [...]float64{rawR[a], rawr[a], predictive[a]} {
			if math.IsNaN(x) || math.IsInf(x, 0) {
				g.NonFinite++
				return nil
			}
		}
		clipped[a] = max(rawR[a], 0)
		R, r = max(R, math.Abs(rawR[a])), max(r, math.Abs(rawr[a]))
	}
	if R == 0 {
		g.CumulativeZero++
	}
	g.CumulativeMaxAbs, g.InstantMaxAbs = max(g.CumulativeMaxAbs, R), max(g.InstantMaxAbs, r)
	var dist [3]vr.Distribution
	// The strictly positive discount on R⁺ cancels in R-only matching.
	for i, scores := range [...]vr.Values{clipped, rawr, predictive} {
		p, err := vr.RegretMatching(scores, mask)
		if err != nil {
			return err
		}
		dist[i] = p
		s := &g.Policies[i]
		zero, fallback, uniform, pure := true, true, true, false
		for a, prob := range p {
			if mask&(1<<a) == 0 {
				continue
			}
			zero = zero && scores[a] == 0
			fallback = fallback && scores[a] <= 0
			uniform = uniform && math.Abs(prob-1/float64(n)) <= probeTolerance
			pure = pure || prob >= 1-probeTolerance
			s.Mass[a] += prob
		}
		if zero {
			s.AllZero++
		}
		if fallback {
			s.NoPositive++
		}
		if uniform {
			s.Uniform++
		}
		if pure {
			s.Pure++
		}
	}
	var tv float64
	for a := range clipped {
		tv += .5 * math.Abs(dist[1][a]-dist[2][a])
	}
	g.TVInstantSum += tv
	if tv <= probeTolerance {
		g.MatchInstant++
	}
	return nil
}

type policyProbeReport struct {
	Protocol        string             `json:"protocol"`
	Run             string             `json:"run"`
	Iteration       int                `json:"iteration"`
	PolicyIteration int                `json:"policy_iteration"`
	BankSHA         string             `json:"bank_sha256"`
	CumulativeSHA   string             `json:"cumulative_sha256"`
	InstantSHA      string             `json:"instant_sha256"`
	Groups          []policyProbeGroup `json:"groups"`
	Agent           int                `json:"agent,omitempty"`
}

func inspectPolicy(ctx context.Context, w *Worker, run string, g *Generation, bank *probeBank, agent int) (policyProbeReport, error) {
	out := policyProbeReport{
		Protocol: policyProbeProtocol, Run: run, Iteration: g.Iteration, PolicyIteration: g.Iteration + g.Config.League.Offset + 1,
		BankSHA: bank.sha256, CumulativeSHA: g.Weights[learnerHead(agent, "R")].Digest, InstantSHA: g.Weights[learnerHead(agent, "r")].Digest, Agent: agent,
	}
	for format, streets := range bank.groups {
		for street, positions := range streets {
			row := policyProbeGroup{Format: probeFormats[format], Street: street}
			var predictions [3][]*vrwire.Values
			for i, role := range [...]string{"cumulative-raw", "instant-raw", "r-plus-r"} {
				if len(positions) == 0 {
					break
				}
				job := &vrwire.Infer{Role: role, Alpha: g.Config.Recipe.Alpha}
				for _, pos := range positions {
					job.Observations = append(job.Observations, pos.data)
				}
				evt, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_Infer{Infer: job}}, nil, nil)
				if err != nil {
					return out, fmt.Errorf("%s policy probe: %w", role, err)
				}
				predictions[i] = evt.GetPredictions().GetRows()
				if len(predictions[i]) != len(positions) {
					return out, fmt.Errorf("wrong VR policy probe batch size")
				}
			}
			for j, pos := range positions {
				var v [3]vr.Values
				for i, rows := range predictions {
					values := rows[j].GetSlots()
					if len(values) != poker.ActionCount {
						return out, fmt.Errorf("wrong VR policy probe action count")
					}
					copy(v[i][:], values)
				}
				if err := row.observe(pos.mask, v[0], v[1], v[2]); err != nil {
					return out, err
				}
			}
			out.Groups = append(out.Groups, row)
		}
	}
	return out, nil
}

func policyReportPath(dir, run string, iteration int) string {
	return learnerPolicyReportPath(dir, run, iteration, 0)
}

func learnerPolicyReportPath(dir, run string, iteration, agent int) string {
	return filepath.Join(dir, fmt.Sprintf("%s-i%05d%s%s", run, iteration, agentSuffix(agent), policyProbeSuffix))
}

func readPolicyReports(dir, run string) []policyProbeReport {
	out := []policyProbeReport{}
	if dir == "" {
		return out
	}
	entries, _ := os.ReadDir(dir)
	for i := len(entries) - 1; i >= 0 && len(out) < 48; i-- {
		e := entries[i]
		if !e.Type().IsRegular() {
			continue
		}
		name := e.Name()
		prefix, ok := strings.CutPrefix(name, run+"-i")
		digits, suffix := strings.CutSuffix(prefix, policyProbeSuffix)
		agent := 0
		if len(digits) == 8 && digits[5:7] == "-a" && digits[7] >= '1' && digits[7] <= '3' {
			agent = int(digits[7] - '0')
			digits = digits[:5]
		}
		if !ok || !suffix || len(digits) != 5 {
			continue
		}
		iteration, err := strconv.Atoi(digits)
		if err != nil || iteration < 1 || name != filepath.Base(learnerPolicyReportPath("", run, iteration, agent)) {
			continue
		}
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			continue
		}
		var row policyProbeReport
		err = json.NewDecoder(io.LimitReader(f, 65536)).Decode(&row)
		f.Close()
		if err == nil && row.Protocol == policyProbeProtocol && row.Run == run && row.Iteration == iteration && row.Agent == agent &&
			(row.PolicyIteration == iteration+1 || agent > 0 && row.PolicyIteration > iteration+1) && shaRE.MatchString(row.BankSHA) &&
			shaRE.MatchString(row.CumulativeSHA) && shaRE.MatchString(row.InstantSHA) && len(row.Groups) == len(probeFormats)*4 {
			out = append(out, row)
		}
	}
	return out
}
