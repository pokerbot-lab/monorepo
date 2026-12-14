package vrrun

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/vr"
)

type BundleArenaOptions struct {
	Directories []string
	Python      string
	Blocks      int
	Roots       int
	Threads     int
	Seed        uint64
}

type BundleArenaPlayer struct {
	Run             string       `json:"run"`
	Iteration       int          `json:"iteration"`
	Agent           int          `json:"agent,omitempty"`
	PolicyIteration int          `json:"policy_iteration"`
	SHA256          string       `json:"sha256"`
	WinsBySeat      [3]int       `json:"wins_by_seat"`
	WinRate         HeadEstimate `json:"win_rate"`
}

type bundleDifference struct {
	Left    int          `json:"left"` // Player indices; differences are left minus right.
	Right   int          `json:"right"`
	WinRate HeadEstimate `json:"win_rate_difference"`
}

type BundleArenaReport struct {
	Protocol    string               `json:"protocol"`
	Seed        uint64               `json:"seed"`
	Rules       poker.Rules          `json:"rules"`
	Blocks      int                  `json:"blocks"`
	Tournaments int                  `json:"tournaments"`
	Players     [3]BundleArenaPlayer `json:"players"`
	Paired      []bundleDifference   `json:"paired_differences"`
}

type bundleInput struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Model  string `json:"model"`
}

// auditPythonEnv keeps local analysis subprocesses off CUDA and removes
// coordinator credentials. Only the holdout scorer receives signed GETs.
func auditPythonEnv() []string {
	out := make([]string, 0, len(os.Environ())+3)
	for _, v := range os.Environ() {
		if !strings.HasPrefix(v, "POKERLAB_") && !strings.HasPrefix(v, "AWS_") &&
			!strings.HasPrefix(v, "PGPASSWORD=") && !strings.HasPrefix(v, "VR_POSTGRES_") &&
			!strings.HasPrefix(v, "VR_MINIO_") && !strings.HasPrefix(v, "CUDA_VISIBLE_DEVICES=") {
			out = append(out, v)
		}
	}
	return append(out, "CUDA_VISIBLE_DEVICES=", "PYTHONDONTWRITEBYTECODE=1")
}

// CompareBundles runs native exact-clock tournaments on three local immutable
// R/r exports. It never uses a Playground socket or a training broker.
func CompareBundles(ctx context.Context, opt BundleArenaOptions) (report BundleArenaReport, retErr error) {
	if len(opt.Directories) != 3 || opt.Python == "" || opt.Blocks < 2 || opt.Blocks > 10000 ||
		opt.Roots < 1 || opt.Roots > 256 || opt.Threads < 1 || opt.Threads > 8 {
		return report, fmt.Errorf("compare-bundles requires three VR exports and valid CPU/block limits")
	}
	report.Protocol, report.Seed, report.Blocks = "pokerlab-vr-bundle-arena-v1", opt.Seed, opt.Blocks
	inputs := make([]bundleInput, 0, 3)
	seen := make(map[string]bool)
	for i, path := range opt.Directories {
		f, err := os.Open(filepath.Join(path, "manifest.json"))
		if err != nil {
			return report, err
		}
		var seal playgroundSeal
		err = json.NewDecoder(io.LimitReader(f, 32768)).Decode(&seal)
		_ = f.Close()
		if err != nil {
			return report, err
		}
		var m playgroundIdentity
		if err := json.Unmarshal(seal.Model, &m); err != nil {
			return report, err
		}
		if !runIDPattern.MatchString(m.Run) || m.Iteration < 1 || m.Agent < 0 || m.Agent > 3 ||
			m.Observation != poker.ExactClockObservationVersion || m.Output != playgroundOutput ||
			!shaRE.MatchString(m.PlanSHA) || !shaRE.MatchString(m.CumulativeSHA) || !shaRE.MatchString(m.InstantSHA) ||
			m.Rules.LevelHands != 0 || LeagueProduction(0).Recipe.ValidateTrainingRules(m.Rules) != nil || seen[seal.SHA256] {
			return report, fmt.Errorf("invalid or duplicate VR export in %s", path)
		}
		if err := verifyPlaygroundExport(path, m.Run, m.Iteration, m.Agent, seal.Model); err != nil {
			return report, fmt.Errorf("%s: %w", path, err)
		}
		seen[seal.SHA256] = true
		if i == 0 {
			report.Rules = m.Rules
		} else if !reflect.DeepEqual(report.Rules, m.Rules) {
			return report, fmt.Errorf("exports do not have identical tournament rules")
		}
		inputs = append(inputs, bundleInput{filepath.Join(path, "model.pt"), seal.SHA256, string(seal.Model)})
		report.Players[i] = BundleArenaPlayer{Run: m.Run, Iteration: m.Iteration, Agent: m.Agent, PolicyIteration: m.PolicyIteration,
			SHA256: seal.SHA256}
	}
	cmd := exec.CommandContext(ctx, opt.Python, "-B", "-m", "neural_agent.vr.bundle_eval", fmt.Sprint(opt.Threads))
	cmd.Env, cmd.Stderr = auditPythonEnv(), os.Stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return report, err
	}
	defer in.Close()
	out, err := cmd.StdoutPipe()
	if err != nil {
		return report, err
	}
	defer out.Close()
	if err := cmd.Start(); err != nil {
		return report, err
	}
	defer func() {
		_ = in.Close()
		if err := cmd.Wait(); retErr == nil {
			retErr = err
		}
	}()
	req, res := json.NewEncoder(in), json.NewDecoder(out)
	if err := req.Encode(inputs); err != nil {
		return report, err
	}
	predict := func(model int, observations [][]byte) ([]vr.Distribution, error) {
		if err := req.Encode(struct {
			Model        int      `json:"model"`
			Observations [][]byte `json:"observations"`
		}{model, observations}); err != nil {
			return nil, err
		}
		var rows []vr.Distribution
		if err := res.Decode(&rows); err != nil {
			return nil, fmt.Errorf("read portable policy %d: %w", model+1, err)
		}
		return rows, nil
	}
	samples, seatWins, err := bundleGames(ctx, report.Rules, opt.Seed, opt.Blocks, opt.Roots, predict)
	if err != nil {
		return report, err
	}
	report.Tournaments = opt.Blocks * len(bundlePermutations)
	for i := range report.Players {
		report.Players[i].WinsBySeat, report.Players[i].WinRate = seatWins[i], headEstimate(samples[i])
		for j := range i {
			delta := make([]float64, opt.Blocks)
			for k, x := range samples[i] {
				delta[k] = x - samples[j][k]
			}
			report.Paired = append(report.Paired, bundleDifference{i, j, headEstimate(delta)})
		}
	}
	return report, nil
}

var bundlePermutations = [...][3]int{
	{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0},
}

// Keep independent games in a rolling CPU inference batch. Within a block
// the same tournament seed and per-physical-seat action streams are reused
// for all six permutations. Results are reduced by block, not by game.
func bundleGames(ctx context.Context, rules poker.Rules, seed uint64, blocks, roots int,
	predict func(int, [][]byte) ([]vr.Distribution, error),
) (samples [3][]float64, seatWins [3][3]int, _ error) {
	type game struct {
		state   poker.State
		rng     [3]*rand.Rand
		lineup  [3]int
		block   int
		actions int
		active  bool
	}
	const permutations = len(bundlePermutations)
	total := blocks * permutations
	for i := range samples {
		samples[i] = make([]float64, blocks)
	}
	games := make([]game, min(total, roots))
	next, finished := 0, 0
	for finished < total {
		if err := ctx.Err(); err != nil {
			return samples, seatWins, err
		}
		var observations [3][][]byte
		var assigned [3][]int
		for i := range games {
			g := &games[i]
			if !g.active {
				if next == total {
					continue
				}
				s := poker.Seed(seed, 61601, uint64(next/permutations))
				*g = game{state: poker.New(rules, poker.Seed(s, 1)), block: next / permutations,
					lineup: bundlePermutations[next%permutations], active: true}
				for seat := range g.rng {
					g.rng[seat] = poker.RNG(poker.Seed(s, 2, uint64(seat)))
				}
				next++
			}
			if g.actions >= 65536 || g.state.Hand > 8192 {
				return samples, seatWins, vr.ErrTournamentLimit
			}
			if g.state.Terminal() {
				return samples, seatWins, fmt.Errorf("3-Max tournament did not start")
			}
			raw, err := proto.Marshal(g.state.Observation())
			if err != nil {
				return samples, seatWins, err
			}
			m := g.lineup[g.state.Actor]
			observations[m] = append(observations[m], raw)
			assigned[m] = append(assigned[m], i)
		}
		before := finished
		for m, obs := range observations {
			if len(obs) == 0 {
				continue
			}
			rows, err := predict(m, obs)
			if err != nil || len(rows) != len(obs) {
				return samples, seatWins, fmt.Errorf("model %d: expected %d predictions, got %d: %v", m+1, len(obs), len(rows), err)
			}
			for j, row := range rows {
				g := &games[assigned[m][j]]
				grid, mask := g.state.Grid()
				var sum float64
				for _, p := range row {
					sum += p
				}
				if math.IsNaN(sum) || math.Abs(sum-1) > 1e-6 {
					return samples, seatWins, fmt.Errorf("invalid portable probability sum")
				}
				for i := range row {
					row[i] /= sum // f32 output rounding only.
				}
				slot, err := vr.Draw(row, mask, g.rng[g.state.Actor].Float64())
				if err != nil {
					return samples, seatWins, err
				}
				g.state, err = g.state.Next(grid[slot])
				if err != nil {
					return samples, seatWins, err
				}
				g.actions++
				if g.state.Terminal() {
					seat := g.state.Winner()
					if seat < 0 {
						return samples, seatWins, fmt.Errorf("3-Max tournament had no winner")
					}
					player := g.lineup[seat]
					samples[player][g.block]++
					seatWins[player][seat]++
					g.active = false
					finished++
				}
			}
		}
		if finished/768 != before/768 || finished == total {
			log.Printf("vr paired arena completed %d/%d tournaments", finished, total)
		}
	}
	for _, s := range samples {
		for i := range s {
			s[i] /= float64(permutations)
		}
	}
	return samples, seatWins, nil
}
