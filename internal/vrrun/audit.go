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

const AuditProtocol = "pokerlab-vr-snapshot-arena-v1"

type SnapshotID struct {
	Run       string `json:"run"`
	Iteration int    `json:"iteration"`
	SHA256    string `json:"sha256"`
}

type ArenaResult struct {
	Format      string     `json:"format"`
	Blocks      int        `json:"blocks"`
	Tournaments int        `json:"tournaments"`
	Wins        int        `json:"wins"`
	WinRate     float64    `json:"win_rate"`
	BlockCI95   [2]float64 `json:"block_ci95"`
}

type AuditReport struct {
	Protocol  string        `json:"protocol"`
	Seed      uint64        `json:"seed"`
	Candidate SnapshotID    `json:"candidate"`
	Reference SnapshotID    `json:"reference"`
	Formats   []ArenaResult `json:"formats"`
}

type auditModel struct {
	archive *vrwire.Link
	weights *vrwire.Weights
}

func snapshot(ctx context.Context, dsn, bucket string, id SnapshotID, live bool) (SnapshotID, auditModel, poker.Rules, error) {
	var r poker.Rules
	var model auditModel
	if !runIDPattern.MatchString(id.Run) || id.Iteration < 0 || !live && id.Iteration == 0 {
		return id, model, r, fmt.Errorf("invalid VR snapshot ID")
	}
	row, data, err := ledger.ReadGeneration(ctx, dsn, id.Run, vr.Protocol, id.Iteration)
	if err != nil {
		return id, model, r, fmt.Errorf("read committed VR snapshot: %w", err)
	}
	if err := json.Unmarshal(row.Rules, &r); err != nil {
		return id, model, r, err
	}
	var g Generation
	if err := json.Unmarshal(data, &g); err != nil {
		return id, model, r, err
	}
	if id.Iteration == 0 {
		id.Iteration = row.Iteration
	}
	if g.Iteration != id.Iteration {
		return id, model, r, fmt.Errorf("VR snapshot generation does not match the ledger")
	}
	a := g.Policy
	if a == nil && live {
		weight := g.Weights["Pi"]
		fit := g.Fits["Pi"]
		b := g.Config.Recipe.Pi
		if fit.GetSha256() != weight.Digest || b.Steps <= 0 ||
			fit.GetSteps() != int32(b.Steps) || fit.GetParameters() <= 0 {
			return id, model, r, fmt.Errorf("generation %d has no sealed Π fit", id.Iteration)
		}
		a = &weight
		model.weights = &vrwire.Weights{Role: "Pi", Iteration: int32(id.Iteration), Shape: head(b)}
	}
	if a == nil || !shaRE.MatchString(a.Digest) || id.SHA256 != "" && id.SHA256 != a.Digest {
		return id, model, r, fmt.Errorf("generation has no matching immutable VR policy snapshot")
	}
	objects, err := objectstore.Open(ctx, id.Run, bucket, false)
	if err != nil {
		return id, model, r, err
	}
	link, err := objects.VerifiedDownload(ctx, *a)
	if err != nil {
		return id, model, r, err
	}
	if model.weights == nil {
		model.archive = vrlink(link)
	} else {
		model.weights.File = vrlink(link)
	}
	id.SHA256 = a.Digest
	return id, model, r, nil
}

// Audit never opens a write connection to the ledger. Archives alone can
// play; it does not depend on either training models or archived replay.
func Audit(ctx context.Context, b *Broker, dsn, bucket string, candidate, reference SnapshotID,
	seed uint64, blocks, workers int,
) (AuditReport, error) {
	return audit(ctx, b, dsn, bucket, candidate, reference, seed, blocks, workers, false)
}

// AuditLive can also read a retained, committed Π without publishing an archive.
// No policy trained after the selected commit can enter the match.
func AuditLive(ctx context.Context, b *Broker, dsn, bucket string, candidate, reference SnapshotID,
	seed uint64, blocks, workers int,
) (AuditReport, error) {
	return audit(ctx, b, dsn, bucket, candidate, reference, seed, blocks, workers, true)
}

func audit(ctx context.Context, b *Broker, dsn, bucket string, candidate, reference SnapshotID,
	seed uint64, blocks, workers int, live bool,
) (AuditReport, error) {
	if b.protocol != vr.Protocol+"-audit" || blocks < 2 || blocks > 100000 || workers < 1 || workers > 1024 {
		return AuditReport{}, fmt.Errorf("invalid snapshot audit configuration")
	}
	candidate, c, rules, err := snapshot(ctx, dsn, bucket, candidate, live)
	if err != nil {
		return AuditReport{}, err
	}
	cfg := &vrwire.AuditLoad{Candidate: c.archive, CandidateWeights: c.weights}
	if reference.Run != "" {
		var ref auditModel
		reference, ref, _, err = snapshot(ctx, dsn, bucket, reference, false)
		if err != nil {
			return AuditReport{}, err
		}
		cfg.Reference = ref.archive
	} else {
		reference.Run = "fixed-grid-v1"
	}
	w, err := b.Wait(ctx)
	if err != nil {
		return AuditReport{}, err
	}
	if _, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_AuditLoad{AuditLoad: cfg}}, nil, nil); err != nil {
		return AuditReport{}, err
	}
	ctx, stop := context.WithCancel(ctx)
	defer stop()
	predict := predictions(ctx, w, min(workers, 128), workers, 0)
	policy := func(role string) vr.Policy {
		return func(ctx context.Context, o *wire.Observation) (vr.Distribution, error) {
			v, err := predict(ctx, role, o, -1)
			return vr.Distribution(v), err
		}
	}
	opponent := fixedGrid
	if cfg.Reference != nil {
		opponent = policy("reference")
	}
	return evaluate(ctx, rules, candidate, reference, seed, blocks, workers, policy("candidate"), opponent)
}

func fixedGrid(_ context.Context, o *wire.Observation) (vr.Distribution, error) {
	// Stationary non-neural reference, versioned and only used in evaluation.
	// Call/check with most of the mass, sometimes fold or use smaller raises.
	return vr.RegretMatching(vr.Values{2, 6, 2, 1, .5, .25}, uint8(o.GetLegal()))
}

func inheritedBank(ctx context.Context, rules poker.Rules, seed uint64) ([]poker.HandBoundary, error) {
	// Inherited stacks/clock are generated by a fixed policy independent of
	// both evaluated players. Do not select starts using match outcomes.
	var bank []poker.HandBoundary
	for i := range 128 {
		hands, err := vr.CollectTournament(ctx, rules, poker.Seed(seed, 4101, uint64(i)), 8192, 65536, fixedGrid)
		if err != nil {
			return nil, err
		}
		for _, h := range hands {
			if h.Active() == 2 {
				bank = append(bank, h)
			}
		}
	}
	if len(bank) == 0 {
		return nil, fmt.Errorf("reference HU bank has no natural heads-up start")
	}
	return bank, nil
}

func evaluate(ctx context.Context, rules poker.Rules, candidate, reference SnapshotID, seed uint64, blocks, workers int,
	hero, opponent vr.Policy,
) (AuditReport, error) {
	out := AuditReport{Protocol: AuditProtocol, Seed: seed, Candidate: candidate, Reference: reference}
	bank, err := inheritedBank(ctx, rules, seed)
	if err != nil {
		return out, err
	}
	for mode, label := range []string{"standalone-hu", "inherited-hu", "3-max"} {
		n := 2
		if mode == 2 {
			n = 3
		}
		r := rules
		if mode == 0 {
			r.StartingPlayers = 2
		}
		wins := make([]int, blocks)
		var next atomic.Int64
		group, ctx := errgroup.WithContext(ctx)
		for range min(workers, blocks) {
			group.Go(func() error {
				for {
					i := int(next.Add(1)) - 1
					if i >= blocks {
						return nil
					}
					s := poker.Seed(seed, 4102, uint64(mode), uint64(i))
					var seats []int
					var boundary poker.HandBoundary
					if mode == 1 {
						boundary = bank[poker.RNG(poker.Seed(s, 1)).IntN(len(bank))]
						for seat, chips := range boundary.Stacks {
							if chips > 0 {
								seats = append(seats, seat)
							}
						}
					} else {
						for seat := range n {
							seats = append(seats, seat)
						}
					}
					for _, seat := range seats {
						won, err := auditGame(ctx, r, s, boundary, seat, hero, opponent)
						if err != nil {
							return err
						}
						if won {
							wins[i]++
						}
					}
				}
			})
		}
		if err := group.Wait(); err != nil {
			return out, fmt.Errorf("%s evaluation: %w", label, err)
		}
		total := 0
		var sq float64
		for _, w := range wins {
			total += w
			value := float64(w) / float64(n)
			sq += value * value
		}
		rate := float64(total) / float64(n*blocks)
		se := math.Sqrt(max(0, sq-float64(blocks)*rate*rate) / float64(blocks-1) / float64(blocks))
		out.Formats = append(out.Formats, ArenaResult{Format: label, Blocks: blocks, Tournaments: n * blocks,
			Wins: total, WinRate: rate, BlockCI95: [2]float64{max(0, rate-1.96*se), min(1, rate+1.96*se)}})
	}
	return out, nil
}

func auditGame(ctx context.Context, rules poker.Rules, seed uint64, b poker.HandBoundary, seat int, hero, opp vr.Policy) (bool, error) {
	deal := poker.Seed(seed, 2)
	var state poker.State
	if b.Hand == 0 {
		state = poker.New(rules, deal)
	} else {
		var err error
		state, err = b.Redeal(rules, seat, deal)
		if err != nil {
			return false, err
		}
		if state.Terminal() {
			state, err = state.ResumeAfterHand()
			if err != nil {
				return false, err
			}
		}
	}
	rng := [poker.Seats]func() float64{}
	for i := range rng {
		rng[i] = poker.RNG(poker.Seed(seed, 3, uint64(i))).Float64
	}
	for actions := 0; !state.Terminal(); actions++ {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if state.Hand > b.Hand+8192 || actions >= 65536 {
			return false, vr.ErrTournamentLimit
		}
		actor, policy := state.Actor, opp
		if actor == seat {
			policy = hero
		}
		dist, err := policy(ctx, state.Observation())
		if err != nil {
			return false, err
		}
		grid, mask := state.Grid()
		slot, err := vr.Draw(dist, mask, rng[actor]())
		if err != nil {
			return false, err
		}
		state, err = state.Next(grid[slot])
		if err != nil {
			return false, err
		}
	}
	if state.Winner() < 0 {
		return false, fmt.Errorf("evaluation did not reach a tournament winner")
	}
	return state.Winner() == seat, nil
}
