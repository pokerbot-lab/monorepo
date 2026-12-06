package vrrun

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"pokerlab/internal/ledger"
	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrwire"

	"google.golang.org/grpc"
)

func TestLeagueWarmStartSignedAndExactRestart(t *testing.T) {
	dsn, python := os.Getenv("POKERLAB_VR_TEST_DSN"), os.Getenv("POKERLAB_VR_TEST_PYTHON")
	if dsn == "" || python == "" || !objectstore.Requested() {
		t.Skip("requires private PostgreSQL/MinIO and a PyTorch interpreter")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Minute)
	defer cancel()
	rules, err := poker.LoadRules("../../config/spin3x4-vr.json")
	if err != nil {
		t.Fatal(err)
	}
	const bucket = "pokerlab-vr-league-integration"
	base := fmt.Sprintf("vr-it-league-%d", time.Now().UnixNano())
	p := FreshEpochProduction(15501)
	p.Recipe.Iterations, p.Recipe.Episodes, p.Recipe.ProtectedStarts = 2, 220, 10
	p.Tournaments, p.ShardSize, p.OptimizerCheckpointEvery = 24, 100, 2
	p.AdvBatch, p.QBatch, p.PiBatch, p.MicroBatch = 64, 64, 64, 64
	p.Recipe.QCapacity, p.Recipe.PiCapacity = 256, 512
	small := vr.HeadBudget{Steps: 128, Width: 32, Blocks: 1, FFN: 64, MinParameters: 1, MaxParameters: 100000}
	p.Recipe.R, p.Recipe.Instant, p.Recipe.Q, p.Recipe.Pi = small, small, small, small
	rt := Runtime{Workers: 24, InferenceBatch: 24, Scratch: t.TempDir()}
	spawn := func(addr string, audit bool) (func(), <-chan error) {
		t.Helper()
		jobCtx, stop := context.WithCancel(ctx)
		args := []string{"-m", "neural_agent.vr.worker", "--api", addr, "--device", "cpu", "--scratch", rt.Scratch}
		if audit {
			args = append(args, "--audit-only")
		}
		cmd := exec.CommandContext(jobCtx, python, args...)
		cmd.Dir = "../.."
		for _, e := range os.Environ() {
			if !strings.HasPrefix(e, "POKERLAB_") {
				cmd.Env = append(cmd.Env, e)
			}
		}
		cmd.Env = append(cmd.Env, "PYTHONDONTWRITEBYTECODE=1")
		cmd.Stderr = os.Stderr
		if err := cmd.Start(); err != nil {
			stop()
			t.Fatal(err)
		}
		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()
		return stop, done
	}
	fixture := func(id string, plan Plan, cut bool) []Generation {
		t.Helper()
		rt := rt
		if plan.League.Offset > 0 && plan.League.AttemptsPerLearner == 0 {
			rt.LeagueAttempts = plan.Recipe.Episodes
		}
		if plan.Version == leagueClippedVersion {
			rt.LeagueInstantFrom = 2 // Also exercise the r decay transition with signed inputs.
		}
		b := NewBroker()
		var armed atomic.Bool
		armed.Store(cut)
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		server := grpc.NewServer(grpc.StreamInterceptor(func(a any, stream grpc.ServerStream, _ *grpc.StreamServerInfo, handler grpc.StreamHandler) error {
			return handler(a, cutAtAck{stream, &armed, 2})
		}))
		defer server.Stop()
		defer ln.Close()
		vrwire.RegisterWorkerServer(server, b)
		go func() { _ = server.Serve(ln) }()
		stop, done := spawn(ln.Addr().String(), false)
		defer stop()
		result := make(chan error, 1)
		go func() { result <- run(ctx, b, dsn, bucket, id, false, rules, plan, rt) }()
		if cut {
			select {
			case err := <-result:
				t.Fatalf("did not reconnect: %v", err)
			case <-done:
				if armed.Load() {
					t.Fatal("stream ended before the durable checkpoint")
				}
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			var again func()
			again, done = spawn(ln.Addr().String(), false)
			defer again()
		}
		select {
		case err := <-result:
			if err != nil {
				t.Fatal(err)
			}
		case err := <-done:
			t.Fatalf("worker stopped: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
		final := make([]Generation, plan.Recipe.Iterations)
		for i := range final {
			_, body, err := ledger.ReadGeneration(ctx, dsn, id, vr.Protocol, i+1)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(body, &final[i]); err != nil {
				t.Fatal(err)
			}
		}
		if cut {
			rt.League = true
			rt.LeagueAttempts = 0
			rt.LeagueInstantFrom = 0
			// This route must work using only the descriptor and copied
			// dependencies, not the original CLI parent arguments.
			if err := Run(ctx, b, dsn, bucket, id, true, rules, plan.Seed, rt); err != nil {
				t.Fatal(err)
			}
		}
		return final
	}
	source := fixture(base+"-parent", p, false)
	plan := p
	plan.Version = leagueVersion
	extra := 3*small.Width*small.Width + 7*small.Width
	plan.Recipe.Q.MinParameters += extra
	plan.Recipe.Q.MaxParameters += extra
	plan.League = LeaguePlan{
		OriginRun: base + "-parent", Offset: 2, Exploration: [3]float64{.1, .3, .5},
		Parent: [3]ledger.Artifact{source[1].Weights["R"], source[1].Weights["r"], source[1].Weights["Q"]},
		Opponents: [2]leagueOpponent{{1, [2]ledger.Artifact{source[0].Weights["R"], source[0].Weights["r"]}},
			{2, [2]ledger.Artifact{source[1].Weights["R"], source[1].Weights["r"]}}},
	}
	var id string
	var a []Generation
	for _, profile := range []Plan{plan, plan.rebaseLeague(), plan.clippedLeague()} {
		root := fmt.Sprintf("%s-v%d", base, profile.Version)
		id = root + "-cut"
		a = fixture(id, profile, true)
		b := fixture(root+"-continuous", profile, false)
		if a[0].Fits["A1-R"].GetResumed() != 2 {
			t.Fatalf("checkpoint not restored: %+v", a[0].Fits["A1-R"])
		}
		for j, g := range a {
			if len(g.Weights) != 7 || g.Policy != nil || g.Fits["Pi"] != nil || g.PiSeen == 0 || g.AdvantageSeen != 0 {
				t.Fatalf("unexpected league replay or weights at %d", g.Iteration)
			}
			var attempts [3]int
			for _, shard := range g.Shards {
				for i, n := range shard.Receipt.LearnerAttempts {
					attempts[i] += n
				}
			}
			quota := plan.Recipe.Episodes
			want := profile.withPerLearnerBudget()
			if profile.Version == leagueClippedVersion && j == 1 {
				want = want.withRetunedInstant()
			}
			if g.Config != want || attempts != [3]int{quota, quota, quota} {
				t.Fatalf("unsealed per-learner budget at I%d: %v", g.Iteration, attempts)
			}
			for _, name := range fittedRoles(profile) {
				if g.Weights[name].Digest != b[j].Weights[name].Digest {
					t.Errorf("v%d %s differs after restart at I%d", profile.Version, name, g.Iteration)
				}
				prior := int32(0)
				if j > 0 {
					prior = a[j-1].Fits[name].GetAdamSteps()
				}
				if fit := g.Fits[name]; fit.GetAdamSteps() != prior+fit.GetSteps() {
					t.Errorf("v%d %s did not carry exactly its local AdamW clock at I%d", profile.Version, name, g.Iteration)
				}
			}
			if g.Weights["A1-R"].Digest == g.Weights["A2-R"].Digest || g.Fits["Q"].AdamSteps < 1 {
				t.Fatalf("learners did not independently train at I%d", g.Iteration)
			}
		}
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	srv := grpc.NewServer()
	defer srv.Stop()
	audit := NewAuditBroker()
	vrwire.RegisterWorkerServer(srv, audit)
	go func() { _ = srv.Serve(ln) }()
	stop, _ := spawn(ln.Addr().String(), true)
	defer stop()
	for agent := 1; agent <= 3; agent++ {
		r, err := AuditHeads(ctx, audit, dsn, bucket, HeadAuditOptions{Run: id, Iteration: 2, Agent: agent, Seed: 77, Blocks: 4, Workers: 8})
		if err != nil || r.Agent != agent || r.PolicyIteration != 5 || len(r.Formats) != 3 || r.CumulativeSHA != a[1].Weights[learnerHead(agent, "R")].Digest {
			t.Fatalf("wrong independent league report for A%d: %+v / %v", agent, r, err)
		}
	}
	t.Chdir("../..") // As with the CLI, the private Python modules are loaded from the runtime root.
	var body bytes.Buffer
	if err := LeagueHoldout(ctx, dsn, bucket, LeagueHoldoutOptions{
		Run: id, Python: python, Scratch: rt.Scratch, Iteration: 1, Attempts: 24,
		Roots: 16, Threads: 1, PilotShardStride: 6, Seed: 19,
	}, &body); err != nil {
		t.Fatal(err)
	}
	type holdoutWeights struct {
		Before string `json:"before_sha256"`
		After  string `json:"after_sha256"`
	}
	var holdout struct {
		Clock    int    `json:"collection_clock"`
		Targets  string `json:"targets"`
		Learners []struct {
			Attempts int
			R        holdoutWeights `json:"R"`
			Instant  holdoutWeights `json:"r"`
		}
	}
	if err := json.Unmarshal(body.Bytes(), &holdout); err != nil || holdout.Clock != 3 ||
		holdout.Targets != "unclipped" || len(holdout.Learners) != 3 {
		t.Fatalf("invalid first-generation v17 holdout: %v / %s", err, body.String())
	}
	for i, m := range holdout.Learners {
		if m.Attempts != 24 ||
			m.R.Before != source[1].Weights["R"].Digest || m.R.After != a[0].Weights[learnerHead(i+1, "R")].Digest ||
			m.Instant.Before != source[1].Weights["r"].Digest || m.Instant.After != a[0].Weights[learnerHead(i+1, "r")].Digest {
			t.Fatalf("first-generation holdout did not use imported and fitted weights: %+v", m)
		}
	}
}
