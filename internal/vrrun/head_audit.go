package vrrun

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"sync/atomic"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
	"pokerlab/internal/wire"

	"golang.org/x/sync/errgroup"
)

const HeadAuditProtocol = "pokerlab-vr-head-arena-v1"

type HeadAuditOptions struct {
	Run                        string
	Iteration, Blocks, Workers int
	Seed                       uint64
	Tournament                 bool
	Reference                  SnapshotID
}

type HeadEstimate struct {
	Mean float64    `json:"mean"`
	CI95 [2]float64 `json:"block_ci95"`
}

type HeadFormat struct {
	Format     string       `json:"format"`
	Blocks     int          `json:"blocks"`
	Games      int          `json:"games_per_policy"`
	ROnly      HeadEstimate `json:"r_only"`
	Predictive HeadEstimate `json:"r_plus_r"`
	Difference HeadEstimate `json:"r_plus_r_minus_r_only"`
}

type HeadAuditReport struct {
	Protocol        string       `json:"protocol"`
	Run             string       `json:"run"`
	Iteration       int          `json:"iteration"`
	PolicyIteration int          `json:"policy_iteration"`
	Seed            uint64       `json:"seed"`
	Metric          string       `json:"metric"`
	Reference       SnapshotID   `json:"reference"`
	CumulativeSHA   string       `json:"cumulative_sha256"`
	InstantSHA      string       `json:"instant_sha256"`
	Formats         []HeadFormat `json:"formats"`
}

// AuditHeads reads a committed pair and uses no Q, exploration or distillation.
// Both modes use the training regret matcher; the ablation substitutes r=0.
func AuditHeads(ctx context.Context, b *Broker, dsn, bucket string, opt HeadAuditOptions) (HeadAuditReport, error) {
	var out HeadAuditReport
	if b.protocol != vr.Protocol+"-audit" || !runIDPattern.MatchString(opt.Run) || opt.Iteration < 0 ||
		opt.Blocks < 2 || opt.Blocks > 100000 || opt.Workers < 1 || opt.Workers > 1024 ||
		(opt.Reference.Run != "") != (opt.Reference.Iteration > 0) {
		return out, fmt.Errorf("invalid VR head arena configuration")
	}
	row, data, err := ledger.ReadGeneration(ctx, dsn, opt.Run, vr.Protocol, opt.Iteration)
	if err != nil {
		return out, fmt.Errorf("read committed R/r: %w", err)
	}
	var g Generation
	var rules poker.Rules
	if err := json.Unmarshal(data, &g); err != nil {
		return out, err
	}
	if err := json.Unmarshal(row.Rules, &rules); err != nil {
		return out, err
	}
	want := opt.Iteration
	if want == 0 {
		want = row.Iteration
	}
	hash, err := descriptor(rules, g.Config)
	if err != nil || g.Iteration != want || g.PlanSHA != hash {
		return out, fmt.Errorf("unexpected committed R/r descriptor")
	}
	objects, err := objectstore.Open(ctx, opt.Run, bucket, false)
	if err != nil {
		return out, err
	}
	job := &vrwire.AuditLoad{}
	for _, role := range []string{"R", "r"} {
		a, fit, spec := g.Weights[role], g.Fits[role], budget(g.Config.Recipe, role)
		if !shaRE.MatchString(a.Digest) || fit.GetSha256() != a.Digest || fit.GetSteps() != int32(spec.Steps) ||
			fit.GetParameters() < int64(spec.MinParameters) || fit.GetParameters() > int64(spec.MaxParameters) {
			return out, fmt.Errorf("generation %d has no sealed %s fit", g.Iteration, role)
		}
		file, err := objects.VerifiedDownload(ctx, a)
		if err != nil {
			return out, err
		}
		job.AdvantageHeads = append(job.AdvantageHeads, &vrwire.Weights{
			Role: role, Iteration: int32(g.Iteration), Shape: head(spec), File: vrlink(file),
		})
	}
	ref := opt.Reference
	if ref.Run == "" {
		ref.Run = "fixed-grid-v1"
	} else {
		var model auditModel
		ref, model, _, err = snapshot(ctx, dsn, bucket, ref, false)
		if err != nil {
			return out, err
		}
		job.Reference = model.archive
	}
	w, err := b.Wait(ctx)
	if err != nil {
		return out, err
	}
	if _, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_AuditLoad{AuditLoad: job}}, nil, nil); err != nil {
		return out, err
	}
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	predict := predictions(ctx, w, min(opt.Workers, 128), opt.Workers, g.Config.Recipe.Alpha)
	policy := func(role string) vr.Policy {
		return func(ctx context.Context, obs *wire.Observation) (vr.Distribution, error) {
			scores, err := predict(ctx, role, obs, -1)
			if err != nil {
				return vr.Distribution{}, err
			}
			return vr.RegretMatching(scores, uint8(obs.Legal))
		}
	}
	opponent := fixedGrid
	if job.Reference != nil {
		opponent = func(ctx context.Context, obs *wire.Observation) (vr.Distribution, error) {
			scores, err := predict(ctx, "reference", obs, -1)
			return vr.Distribution(scores), err
		}
	}
	metric := "chips-per-hand"
	if opt.Tournament {
		metric = "win-rate"
	}
	out = HeadAuditReport{
		Protocol: HeadAuditProtocol, Run: opt.Run, Iteration: want, PolicyIteration: want + 1,
		Seed: opt.Seed, Metric: metric, Reference: ref, CumulativeSHA: g.Weights["R"].Digest,
		InstantSHA: g.Weights["r"].Digest,
	}
	out.Formats, err = compareHeads(ctx, rules, opt, policy("r-only"), policy("r-plus-r"), opponent)
	return out, err
}

func headBanks(ctx context.Context, r poker.Rules, seed uint64, tournament bool) ([3][]poker.HandBoundary, error) {
	var banks [3][]poker.HandBoundary
	if tournament {
		var err error
		banks[1], err = inheritedBank(ctx, r, seed)
		return banks, err
	}
	hu := r
	hu.StartingPlayers = 2
	for i := range 128 {
		for _, mode := range []int{0, 2} {
			rules, domain := r, uint64(4101)
			if mode == 0 {
				rules, domain = hu, 5401
			}
			hands, err := vr.CollectTournament(ctx, rules, poker.Seed(seed, domain, uint64(i)), 8192, 65536, fixedGrid)
			if err != nil {
				return banks, err
			}
			for _, h := range hands {
				k := mode
				if mode == 2 && h.Active() == 2 {
					k = 1
				}
				banks[k] = append(banks[k], h)
			}
		}
	}
	for _, set := range banks {
		if len(set) == 0 {
			return banks, fmt.Errorf("head arena has no fixed starts for a format")
		}
	}
	return banks, nil
}

func compareHeads(ctx context.Context, rules poker.Rules, opt HeadAuditOptions,
	rOnly, predictive, opponent vr.Policy,
) ([]HeadFormat, error) {
	bank, err := headBanks(ctx, rules, opt.Seed, opt.Tournament)
	if err != nil {
		return nil, err
	}
	var out []HeadFormat
	for mode, label := range []string{"standalone-hu", "inherited-hu", "3-max"} {
		r, n := rules, 2
		if mode == 0 {
			r.StartingPlayers = 2
		} else if mode == 2 {
			n = 3
		}
		x, y, d := make([]float64, opt.Blocks), make([]float64, opt.Blocks), make([]float64, opt.Blocks)
		group, active := errgroup.WithContext(ctx)
		var next atomic.Int64
		for range min(opt.Blocks, opt.Workers) {
			group.Go(func() error {
				for {
					i := int(next.Add(1)) - 1
					if i >= opt.Blocks {
						return nil
					}
					s := poker.Seed(opt.Seed, 4102, uint64(mode), uint64(i))
					var start poker.HandBoundary
					if len(bank[mode]) > 0 {
						start = bank[mode][poker.RNG(poker.Seed(s, 1)).IntN(len(bank[mode]))]
					}
					for seat := range poker.Seats {
						if start.Hand == 0 && seat >= n || start.Hand != 0 && start.Stacks[seat] <= 0 {
							continue
						}
						for j, hero := range []vr.Policy{rOnly, predictive} {
							value, err := headGame(active, r, s, start, seat, hero, opponent, opt.Tournament)
							if err != nil {
								return err
							}
							if j == 0 {
								x[i] += value
							} else {
								y[i] += value
							}
						}
					}
					x[i], y[i] = x[i]/float64(n), y[i]/float64(n)
					d[i] = y[i] - x[i]
				}
			})
		}
		if err := group.Wait(); err != nil {
			return nil, fmt.Errorf("%s head arena: %w", label, err)
		}
		out = append(out, HeadFormat{label, opt.Blocks, n * opt.Blocks,
			headEstimate(x), headEstimate(y), headEstimate(d)})
	}
	return out, nil
}

func headEstimate(samples []float64) HeadEstimate {
	var m, sum float64
	for i, x := range samples {
		diff := x - m
		m += diff / float64(i+1)
		sum += diff * (x - m)
	}
	width := 1.96 * math.Sqrt(max(0, sum)/float64(len(samples)-1)/float64(len(samples)))
	return HeadEstimate{m, [2]float64{m - width, m + width}}
}

func headGame(ctx context.Context, r poker.Rules, seed uint64, b poker.HandBoundary, seat int,
	hero, opponent vr.Policy, tournament bool,
) (float64, error) {
	if tournament {
		won, err := auditGame(ctx, r, seed, b, seat, hero, opponent)
		if won {
			return 1, err
		}
		return 0, err
	}
	state, err := b.Redeal(r, seat, poker.Seed(seed, 2))
	if err != nil {
		return 0, err
	}
	rng := [poker.Seats]func() float64{}
	for i := range rng {
		rng[i] = poker.RNG(poker.Seed(seed, 3, uint64(i))).Float64
	}
	for actions := 0; !state.Terminal(); actions++ {
		if ctx.Err() != nil {
			return 0, ctx.Err()
		}
		if actions >= 512 {
			return 0, vr.ErrHandLimit
		}
		actor, policy := state.Actor, opponent
		if actor == seat {
			policy = hero
		}
		dist, err := policy(ctx, state.Observation())
		if err != nil {
			return 0, err
		}
		grid, legal := state.Grid()
		a, err := vr.Draw(dist, legal, rng[actor]())
		if err != nil {
			return 0, err
		}
		state, err = state.NextInHand(grid[a])
		if err != nil {
			return 0, err
		}
	}
	return float64(state.Players[seat].Stack - b.Stacks[seat]), nil
}
