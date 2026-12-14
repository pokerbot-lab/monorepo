package vrrun

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"os/exec"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/proto"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"
)

type LeagueHoldoutOptions struct {
	Run, Python, Scratch                string
	Iteration, Attempts, Roots, Threads int
	PilotAgent, PilotShardStride        int
	Seed                                uint64
}

type holdoutRow struct {
	Episode     int       `json:"episode"`
	Observation []byte    `json:"observation"`
	Target      vr.Values `json:"target"`
	Group       string    `json:"group"`
}

type learnerHoldout struct {
	ExactTerminal int               `json:"exact_terminal,omitempty"`
	Attempts      int               `json:"attempts"`
	Forced        int               `json:"forced"`
	Aborted       int               `json:"aborted"`
	Rows          []holdoutRow      `json:"rows"`
	Before        []*vrwire.Weights `json:"before"`
	After         []*vrwire.Weights `json:"after"`
}

type holdoutPilot struct {
	Agent             int             `json:"agent"`
	Seed              uint64          `json:"seed"`
	CarriedSteps      int32           `json:"carried_steps"`
	LearningRate      float64         `json:"learning_rate"`
	PriorLearningRate float64         `json:"prior_learning_rate,omitempty"`
	RTargetCap        float64         `json:"r_target_cap,omitempty"`
	AdamW             *vrwire.AdamW   `json:"adamw"`
	Shards            []*vrwire.Shard `json:"shards"`
}

type leagueHoldoutJob struct {
	Run        string            `json:"run"`
	Iteration  int               `json:"iteration"`
	PlanSHA    string            `json:"plan_sha256"`
	Schedule   string            `json:"schedule_sha256"`
	Seed       uint64            `json:"seed"`
	Offset     int               `json:"offset"`
	Alpha      float64           `json:"alpha"`
	Gamma      float64           `json:"gamma"`
	RTargetCap float64           `json:"r_target_cap,omitempty"`
	Learners   [3]learnerHoldout `json:"learners"`
	Pilot      *holdoutPilot     `json:"pilot,omitempty"`
}

// Sample each learner's sealed attempt schedule without looking at whether
// the learner acted. Keep original schedule order and reuse public state and
// frozen identities, never the training cards or action stream.
func holdoutStarts(schedule []vr.ScheduledStart, attempts int, seed uint64) ([]vr.ScheduledStart, error) {
	var index [3][]int
	var seen [3]int
	for i := range index {
		index[i] = make([]int, 0, attempts)
	}
	rng := poker.RNG(poker.Seed(seed, 62101))
	for i, start := range schedule {
		if start.Traverser < 0 || start.Traverser >= poker.Seats || !isLearner(int(start.Roster[start.Traverser])) {
			return nil, fmt.Errorf("sealed schedule has an invalid learner")
		}
		a := start.Roster[start.Traverser] - 1
		seen[a]++
		if len(index[a]) < attempts {
			index[a] = append(index[a], i)
		} else if slot := rng.IntN(seen[a]); slot < attempts {
			index[a][slot] = i
		}
	}
	order := make([]int, 0, 3*attempts)
	for _, i := range index {
		if len(i) != attempts {
			return nil, fmt.Errorf("sealed schedule has fewer than %d attempts for a learner", attempts)
		}
		order = append(order, i...)
	}
	slices.Sort(order)
	out := make([]vr.ScheduledStart, 0, len(order))
	for _, i := range order {
		out = append(out, schedule[i])
	}
	return out, nil
}

// LeagueHoldout compares pre/post heads on independent trajectories under
// the original iteration's exact frozen collection policy and critic.
// The coordinator only reads sealed data; validation has no write links.
func LeagueHoldout(ctx context.Context, dsn, bucket string, opt LeagueHoldoutOptions, out io.Writer) error {
	if !runIDPattern.MatchString(opt.Run) || opt.Iteration < 1 || opt.Attempts < 2 || opt.Attempts > 20000 ||
		opt.Roots < 1 || opt.Roots > 256 || opt.Threads < 1 || opt.Threads > 8 || opt.Python == "" ||
		opt.PilotAgent < 0 || opt.PilotAgent > 3 || opt.PilotAgent != 0 && opt.Iteration == 1 || opt.PilotShardStride < 1 {
		return fmt.Errorf("invalid league holdout settings")
	}
	read := func(t int) (Generation, poker.Rules, error) {
		var g Generation
		var rules poker.Rules
		row, data, err := ledger.ReadGeneration(ctx, dsn, opt.Run, vr.Protocol, t)
		if err != nil {
			return g, rules, err
		}
		if err := json.Unmarshal(row.Rules, &rules); err != nil {
			return g, rules, err
		}
		if err := json.Unmarshal(data, &g); err != nil {
			return g, rules, err
		}
		hash, err := descriptor(rules, g.Config)
		if err != nil || g.Iteration != t || g.PlanSHA != hash ||
			!leagueProfile(g.Config.Version) || g.Config.League.Offset < 1 {
			return g, rules, fmt.Errorf("missing sealed league descriptor for I%d", t)
		}
		return g, rules, nil
	}
	g, rules, err := read(opt.Iteration)
	if err != nil {
		return err
	}
	var prev Generation
	if opt.Iteration > 1 {
		prev, _, err = read(opt.Iteration - 1)
		if err != nil {
			return err
		}
	}
	p := g.Config
	if err := p.Recipe.ValidateTrainingRules(rules); err != nil {
		return err
	}
	objects, err := objectstore.Open(ctx, opt.Run, bucket, false)
	if err != nil {
		return err
	}
	s := store{objects: objects}
	var data bytes.Buffer
	if err := objects.StreamVerified(ctx, g.Schedule, &data); err != nil {
		return err
	}
	var schedule []vr.ScheduledStart
	if err := json.Unmarshal(data.Bytes(), &schedule); err != nil {
		return err
	}
	if len(schedule) != p.Recipe.Episodes {
		return fmt.Errorf("sealed schedule differs from the training budget")
	}
	starts, err := holdoutStarts(schedule, opt.Attempts, opt.Seed)
	if err != nil {
		return err
	}
	job := leagueHoldoutJob{Run: opt.Run, Iteration: g.Iteration, PlanSHA: g.PlanSHA, Schedule: g.Schedule.Digest,
		Seed: opt.Seed, Offset: p.League.Offset, Alpha: p.Recipe.Alpha, Gamma: p.Recipe.Gamma,
		RTargetCap: p.League.RTargetCap}

	log.Printf("vr holdout I%d: collecting %d independent attempts per learner", g.Iteration, opt.Attempts)
	err = withHoldoutWorker(ctx, opt, func(ctx context.Context, w *Worker) error {
		refs := p.League.collectionRefs(p, g.migrationInputs(prev), g.Iteration)
		weights, _, err := s.openLeagueRefs(ctx, refs)
		if err != nil {
			return err
		}
		freeze := &vrwire.Freeze{Iteration: int32(g.Iteration), LeagueOffset: int32(p.League.Offset), Weights: weights}
		if _, err := w.call(ctx, &vrwire.Request{Job: &vrwire.Request_Freeze{Freeze: freeze}}, nil, nil); err != nil {
			return err
		}
		c := vr.Collection{Seed: poker.Seed(opt.Seed, 62102, p.Seed), Iteration: g.Iteration, Workers: opt.Roots,
			MaxHandDecisions: p.MaxHandDecisions, Exploration: p.League.Exploration,
			ExactTerminal: p.Version >= leagueFeatureVersion, Bot: vr.ScriptedBot}
		// In v17, use the same frozen behavior but score both fits against
		// independent, uncapped advantages, not the clipped fit objective.
		c.League, c.Critic = leagueInference(ctx, w, min(opt.Roots, 128), opt.Roots, p.Recipe.Alpha)
		return c.Episodes(ctx, rules, starts, 0, p.Recipe.Epsilon, nil, nil, func(i int, ep vr.Episode) error {
			start := starts[i]
			a := &job.Learners[start.Roster[start.Traverser]-1]
			id := a.Attempts
			a.Attempts++
			a.ExactTerminal += ep.ExactTerminal
			if ep.Aborted {
				a.Aborted++
			} else if len(ep.Critic) == 0 {
				a.Forced++
			}
			group := "self"
			for _, bot := range start.Bots {
				if bot != 0 {
					group = "bots"
					break
				}
			}
			if group == "self" {
				for _, id := range start.Roster {
					if id >= 4 {
						group = "archives"
						break
					}
				}
			}
			for _, row := range ep.Advantage {
				raw, err := proto.Marshal(row.Observation)
				if err != nil {
					return err
				}
				a.Rows = append(a.Rows, holdoutRow{id, raw, row.Target, group})
			}
			if (i+1)%4096 == 0 || i+1 == len(starts) {
				log.Printf("vr holdout I%d: %d/%d attempts", g.Iteration, i+1, len(starts))
			}
			return nil
		})
	})
	if err != nil {
		return err
	}
	for i := range job.Learners {
		agent := i + 1
		a := &job.Learners[i]
		if len(a.Rows) == 0 || a.Attempts != opt.Attempts {
			return fmt.Errorf("invalid held-out coverage for A%d", agent)
		}
		for _, snap := range []*Generation{&prev, &g} {
			if snap == &prev && g.Iteration == 1 {
				links, _, err := s.openLeagueRefs(ctx, []leagueModelRef{
					p.League.predecessor(p, prev, 1, agent, "R"), p.League.predecessor(p, prev, 1, agent, "r"),
				})
				if err != nil {
					return err
				}
				a.Before = links
				continue
			}
			if err := checkAuditEpochs(snap, agent); err != nil {
				return err
			}
			var refs []leagueModelRef
			for _, role := range []string{"R", "r"} {
				if err := validateLearnerAuditFit(snap, role, agent); err != nil {
					return err
				}
				name := learnerHead(agent, role)
				a, shape := snap.Weights[name], snap.Config.learnerShape(role)
				if snap == &prev && len(g.Migrated) > 0 {
					a, shape = g.Migrated[name], p.learnerShape(role)
				}
				refs = append(refs, leagueModelRef{a, role, agent, snap.Iteration, shape})
			}
			networks, _, err := s.openLeagueRefs(ctx, refs)
			if err != nil {
				return err
			}
			if snap == &prev {
				a.Before = networks
			} else {
				a.After = networks
			}
		}
	}
	if agent := opt.PilotAgent; agent != 0 {
		var subset []sealedShard
		for i := 0; i < len(g.Shards); i += opt.PilotShardStride {
			subset = append(subset, g.Shards[i])
		}
		links, err := s.signedShards(ctx, subset)
		if err != nil {
			return err
		}
		job.Pilot = &holdoutPilot{Agent: agent, Seed: poker.Seed(p.Seed, 15101, uint64(agent)),
			CarriedSteps: prev.Fits[learnerHead(agent, "R")].GetAdamSteps(),
			LearningRate: p.Optimizer.rate("R"), RTargetCap: p.League.RTargetCap, AdamW: p.Optimizer.forRole("R"), Shards: links}
		if prev.Config.Optimizer.rate("R") != job.Pilot.LearningRate {
			job.Pilot.PriorLearningRate = prev.Config.Optimizer.rate("R")
		}
	}
	payload, err := json.Marshal(job)
	if err != nil {
		return err
	}
	cmd := exec.CommandContext(ctx, opt.Python, "-B", "-m", "neural_agent.vr.holdout_eval", fmt.Sprint(opt.Threads), opt.Scratch)
	cmd.Env, cmd.Stdin, cmd.Stdout, cmd.Stderr = auditPythonEnv(), bytes.NewReader(payload), out, os.Stderr
	return cmd.Run()
}

func withHoldoutWorker(ctx context.Context, opt LeagueHoldoutOptions, f func(context.Context, *Worker) error) error {
	dir, err := os.MkdirTemp(opt.Scratch, "vr-holdout-worker-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	defer ln.Close()
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(16<<20), grpc.MaxSendMsgSize(16<<20))
	defer srv.Stop()
	b := NewBroker()
	vrwire.RegisterWorkerServer(srv, b)
	go func() { _ = srv.Serve(ln) }()
	workerCtx, stop := context.WithCancel(ctx)
	defer stop()
	cmd := exec.CommandContext(workerCtx, opt.Python, "-B", "-m", "neural_agent.vr.worker",
		"--api", ln.Addr().String(), "--device", "cpu", "--threads", fmt.Sprint(opt.Threads), "--scratch", dir)
	cmd.Env, cmd.Stderr = auditPythonEnv(), os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
		stop()
	}()
	defer func() {
		srv.Stop()
		stop()
		<-done
	}()
	w, err := b.Wait(workerCtx)
	if err != nil {
		return err
	}
	if !w.league {
		return fmt.Errorf("holdout requires a league-aware CPU worker")
	}
	return f(workerCtx, w)
}
