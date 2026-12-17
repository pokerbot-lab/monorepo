package lab

import (
	"context"
	"fmt"
	"log"
	"math/bits"
	"sync"

	poker "github.com/pokerbot-lab/poker-core/game"

	"pokerlab/internal/cfr"
	"pokerlab/internal/neural"
	"pokerlab/internal/wire"
)

type TournamentLengthOptions struct {
	Run                 string `json:"run"`
	Iteration           int    `json:"frozen_iteration"`
	Roots               int    `json:"roots_per_lineage"`
	Workers             int    `json:"workers"`
	Seed                uint64 `json:"seed"`
	Python              string `json:"python"`
	Device              string `json:"requested_device"`
	MatchedHandCoverage bool   `json:"matched_hand_coverage,omitempty"`
}

type TournamentLengthReport struct {
	Protocol  string                    `json:"protocol"`
	Options   TournamentLengthOptions   `json:"options"`
	Rules     poker.Rules               `json:"rules"`
	Device    string                    `json:"worker_device"`
	Policy    []string                  `json:"frozen_policy_sha256_by_slot"`
	Advantage []string                  `json:"frozen_advantage_sha256_by_slot"`
	Profiles  []TournamentLengthProfile `json:"profiles"`
	Coverage  []HandCoverageProfile     `json:"hand_coverage,omitempty"`
}

type TournamentLengthProfile struct {
	Name        string                `json:"profile"`
	Tournaments int                   `json:"tournaments"`
	Mean        float64               `json:"mean_hands"`
	Median      int                   `json:"median_hands"`
	P90         int                   `json:"p90_hands"`
	P95         int                   `json:"p95_hands"`
	Max         int                   `json:"max_hands"`
	ThreeToSix  int                   `json:"finished_in_3_to_6_hands"`
	Hands       []TournamentLengthBin `json:"by_hand"`
	OldReach    float64               `json:"old_ordinary_schedule_heldout_expected_reach"`
	NewReach    float64               `json:"proposed_schedule_heldout_expected_reach"`
}

type TournamentLengthBin struct {
	Hand             int     `json:"hand"`
	End              int     `json:"tournaments_ending_here"`
	AtLeast          int     `json:"tournaments_playing_at_least_this_hand"`
	Live             int     `json:"trees_reachable_with_live_hero"`
	HeroVisited      int     `json:"tournaments_with_a_hero_decision"`
	HeroMultiVisited int     `json:"tournaments_with_a_multi_action_hero_decision"`
	Decisions        [2]int  `json:"hero_decisions_3max_hu"`
	Multi            [2]int  `json:"multi_action_hero_decisions_3max_hu"`
	ProposedWeight   float64 `json:"proposed_target_weight"`
	trainMulti       int
	holdLive         int
}

type lengthVisit struct {
	hand, mode int
	live       bool
	decisions  int
	multi      int
}

// Match the ordinary regret prefix's action RNG. The diagnostic never
// branches, uses no targeted late prefixes and never conditions on a winner.
func tournamentLength(ctx context.Context, start poker.State, seed uint64, seat int, table cfr.Table,
) (int, []lengthVisit, error) {
	var visits []lengthVisit
	end, err := cfr.PlayUntil(ctx, start, table, poker.Seed(seed, 20, uint64(seat)), &cfr.Counters{}, func(s poker.State) bool {
		if len(visits) == 0 || visits[len(visits)-1].hand != s.Hand {
			visits = append(visits, lengthVisit{hand: s.Hand, mode: 3 - s.Active(), live: s.Players[seat].Finish == 0})
		}
		if s.Actor == seat {
			_, legal := s.Grid()
			v := &visits[len(visits)-1]
			v.decisions++
			if bits.OnesCount16(legal) > 1 {
				v.multi++
			}
		}
		return false
	})
	return end.Hand, visits, err
}

func (p *TournamentLengthProfile) record(length int, visits []lengthVisit, heldout bool) {
	for len(p.Hands) < length {
		p.Hands = append(p.Hands, TournamentLengthBin{Hand: len(p.Hands) + 1})
	}
	p.Hands[length-1].End++
	for _, v := range visits {
		b := &p.Hands[v.hand-1]
		if v.live {
			b.Live++
			if heldout {
				b.holdLive++
			}
		}
		if v.decisions > 0 {
			b.HeroVisited++
		}
		if v.multi > 0 {
			b.HeroMultiVisited++
		}
		b.Decisions[v.mode] += v.decisions
		b.Multi[v.mode] += v.multi
		if !heldout {
			b.trainMulti += v.multi
		}
	}
}

func (p *TournamentLengthProfile) finish(heldout int) {
	totalMulti, totalHands := 0, 0
	for i := len(p.Hands) - 1; i >= 0; i-- {
		h := &p.Hands[i]
		h.AtLeast = h.End
		if i+1 < len(p.Hands) {
			h.AtLeast += p.Hands[i+1].AtLeast
		}
		totalMulti += h.trainMulti
	}
	cumulative := 0
	for i := range p.Hands {
		h := &p.Hands[i]
		cumulative += h.End
		totalHands += h.End * h.Hand
		if h.Hand >= 3 && h.Hand <= 6 {
			p.ThreeToSix += h.End
		}
		if p.Median == 0 && cumulative*2 >= p.Tournaments {
			p.Median = h.Hand
		}
		if p.P90 == 0 && cumulative*10 >= p.Tournaments*9 {
			p.P90 = h.Hand
		}
		if p.P95 == 0 && cumulative*20 >= p.Tournaments*19 {
			p.P95 = h.Hand
		}
		if totalMulti > 0 {
			h.ProposedWeight = float64(h.trainMulti) / float64(totalMulti)
		}
	}
	p.Mean = float64(totalHands) / float64(p.Tournaments)
	p.Max = len(p.Hands)
	late := .025
	for _, h := range p.Hands {
		var old float64
		switch {
		case h.Hand == 1:
			old = .5
		case h.Hand <= 9:
			old = .25 / 8
		default:
			old, late = late, late*.9
		}
		live := float64(h.holdLive) / float64(heldout)
		p.OldReach += old * live
		p.NewReach += h.ProposedWeight * live
	}
}

func AuditTournamentLength(ctx context.Context, o TournamentLengthOptions) (TournamentLengthReport, error) {
	out := TournamentLengthReport{Protocol: "frozen-prefix-hand-frequency-v1", Options: o}
	if o.Roots < 2 || o.Roots > 8192 || o.Roots%2 != 0 || o.Workers < 1 || o.Workers > 256 ||
		o.Python == "" || o.Seed == 0 {
		return out, fmt.Errorf("length audit needs even roots per line, a fresh seed and bounded workers")
	}
	setup, err := loadFixedPrefix(ctx, o.Run, o.Iteration)
	if err != nil {
		return out, err
	}
	if o.Seed == setup.options.Seed {
		return out, fmt.Errorf("length audit seed must be independent of training")
	}
	out.Rules = setup.rules
	cp := setup.history[len(setup.history)-1].Population.Candidates
	var roster, focal []*wire.Model
	for _, c := range cp {
		model := c.Member.playModel()
		roster = append(roster, model)
		focal = append(focal, c.Member.Advantage.Model)
		out.Policy = append(out.Policy, model.Id)
		out.Advantage = append(out.Advantage, c.Member.Advantage.Model.Id)
	}
	models := append(roster[:len(roster):len(roster)], focal...)
	total := len(cp) * o.Roots
	if err := cfr.Parallel(ctx, len(models), min(4, o.Workers), func(ctx context.Context, i int) error {
		m := models[i]
		return setup.objects.RegisterCheckpoint(ctx, m.Path, m.Id)
	}); err != nil {
		return out, err
	}
	modelTable := func(root rootPlan, batch *neural.Batcher) cfr.Table {
		table := cfr.Table{cfr.Random, cfr.Random, cfr.Random}
		if batch != nil {
			for seat, m := range root.table {
				table[seat] = cfr.Network(batch, m)
			}
		}
		return table
	}
	measure := func(name string, batch *neural.Batcher) error {
		if o.MatchedHandCoverage {
			out.Protocol = "matched-frozen-hand-coverage-v1"
			profile, err := measureHandCoverage(ctx, o, len(cp), name, func(line, n int) (rootPlan, cfr.Table) {
				root, _ := populationRoot(o.Seed, 850, o.Iteration, line, n, focal[line], roster)
				return root, modelTable(root, batch)
			}, setup.rules)
			if err == nil {
				out.Coverage = append(out.Coverage, profile)
			}
			return err
		}
		p := TournamentLengthProfile{Name: name, Tournaments: total}
		var mu sync.Mutex
		err := cfr.Parallel(ctx, total, o.Workers, func(ctx context.Context, i int) error {
			slot, n := i%len(cp), i/len(cp)
			root, _ := populationRoot(o.Seed, 958, o.Iteration, slot, n, focal[slot], roster)
			table := modelTable(root, batch)
			length, visits, err := tournamentLength(ctx, poker.New(setup.rules, root.seed), root.seed, root.seat, table)
			if err != nil {
				return err
			}
			mu.Lock()
			p.record(length, visits, n%2 == 1)
			mu.Unlock()
			return nil
		})
		if err != nil {
			return err
		}
		p.finish(total / 2)
		out.Profiles = append(out.Profiles, p)
		log.Printf("%s: %d tournaments, median %d hands, P90 %d, 3–6 hands %.2f%%",
			name, p.Tournaments, p.Median, p.P90, 100*float64(p.ThreeToSix)/float64(p.Tournaments))
		return nil
	}
	if err := measure("uniform founders", nil); err != nil {
		return out, err
	}
	hub := neural.NewHub()
	hub.SetCheckpointSource(setup.objects.Download)
	device, stop, err := startAuditWorker(ctx, hub, o.Python, o.Device, len(models))
	if err != nil {
		return out, err
	}
	defer stop()
	out.Device = device
	batch := neural.NewBatcher(ctx, auditBatchConfig(), hub.Infer)
	defer batch.Close()
	err = measure("frozen Advantage against frozen Policies", batch)
	return out, err
}
