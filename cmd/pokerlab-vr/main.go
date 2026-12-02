// Command pokerlab-vr is the independent entry point for the hand-local
// 3-Max VR recipe. It does not import the historical training coordinator.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"pokerlab/internal/objectstore"
	"pokerlab/internal/poker"
	"pokerlab/internal/vr"
	"pokerlab/internal/vrrun"
	"pokerlab/internal/vrwire"
	"pokerlab/internal/workertls"

	"google.golang.org/grpc"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(args []string, out io.Writer) error {
	const usage = "usage: pokerlab-vr {recipe|train|train-strategy|evaluate|watch-evaluations|evaluate-heads|watch-heads}"
	if len(args) == 0 {
		return errors.New(usage)
	}
	switch args[0] {
	case "train":
		return train(args[1:])
	case "train-strategy":
		return trainStrategy(args[1:], out)
	case "recipe":
		return recipe(args[1:], out)
	case "evaluate":
		return evaluate(args[1:], out)
	case "watch-evaluations":
		return watch(args[1:])
	case "evaluate-heads", "watch-heads":
		return headArena(args[1:], out, args[0] == "watch-heads")
	default:
		return errors.New(usage)
	}
}

func headArena(args []string, out io.Writer, watch bool) error {
	name := "evaluate-heads"
	if watch {
		name = "watch-heads"
	}
	f := flag.NewFlagSet("pokerlab-vr "+name, flag.ContinueOnError)
	opt := vrrun.HeadAuditOptions{}
	f.StringVar(&opt.Run, "run", "", "VR run with committed R/r weights")
	f.StringVar(&opt.Reference.Run, "reference-run", "", "optional archived Π reference run")
	f.IntVar(&opt.Reference.Iteration, "reference-iteration", 0, "optional archived Π reference iteration")
	f.StringVar(&opt.Reference.SHA256, "reference-sha256", "", "optional expected archive SHA-256")
	f.Uint64Var(&opt.Seed, "seed", 20261202, "holdout seed")
	f.IntVar(&opt.Workers, "roots", 96, "maximum simultaneous paired blocks")
	addr := f.String("worker", "127.0.0.1:8799", "audit-only gRPC worker broker")
	tls := workerFlags(f)
	w := vrrun.HeadWatch{}
	var admin *string
	if watch {
		f.IntVar(&w.From, "from", 0, "first iteration to measure (required)")
		f.IntVar(&w.Quick, "quick-blocks", 256, "paired one-hand blocks per format")
		f.IntVar(&w.Deep, "deep-blocks", 1024, "paired tournament blocks per format")
		f.IntVar(&w.Every, "deep-every", 10, "run full tournament comparisons every N iterations")
		f.StringVar(&w.Directory, "out", "", "directory for immutable head arena reports")
		admin = f.String("admin", "127.0.0.1:8800", "read-only head arena dashboard (empty disables)")
	} else {
		f.IntVar(&opt.Iteration, "iteration", 0, "committed iteration (0 selects latest)")
		f.IntVar(&opt.Blocks, "blocks", 256, "paired blocks per format")
		f.BoolVar(&opt.Tournament, "tournament", false, "measure full tournament win rate instead of one-hand chip EV")
	}
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 || opt.Run == "" || watch && (w.From < 1 || w.Directory == "") ||
		(opt.Reference.Run != "") != (opt.Reference.Iteration > 0) {
		return fmt.Errorf("invalid %s arguments", name)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	b := vrrun.NewAuditBroker()
	unbind, err := serveWorker(*addr, *tls, b, stop)
	if err != nil {
		return err
	}
	defer unbind()
	dsn, bucket := os.Getenv("POKERLAB_POSTGRES_DSN"), objectstore.Bucket()
	if !watch {
		report, err := vrrun.AuditHeads(ctx, b, dsn, bucket, opt)
		if err != nil {
			return err
		}
		enc := json.NewEncoder(out)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	if *admin != "" {
		if _, err := workertls.ValidateAddress(*admin, false, true); err != nil {
			return err
		}
		ln, err := net.Listen("tcp", *admin)
		if err != nil {
			return err
		}
		server := &http.Server{Handler: vrrun.HeadArenaHandler(opt.Run, w.Directory),
			ReadHeaderTimeout: 5 * time.Second, WriteTimeout: 10 * time.Second}
		defer server.Close()
		go func() {
			if err := server.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("VR head arena admin: %v", err)
				stop()
			}
		}()
		log.Printf("VR head arena admin at http://%s", ln.Addr())
	}
	w.Run, w.Workers, w.Seed, w.Reference = opt.Run, opt.Workers, opt.Seed, opt.Reference
	err = vrrun.WatchHeads(ctx, b, dsn, bucket, w)
	if ctx.Err() != nil {
		return nil
	}
	return err
}

func recipe(args []string, out io.Writer) error {
	f := flag.NewFlagSet("pokerlab-vr recipe", flag.ContinueOnError)
	path := f.String("rules", "config/spin3x4-vr.json", "public rules profile")
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 {
		return fmt.Errorf("unexpected positional argument %s", f.Arg(0))
	}
	rules, err := poker.LoadRules(*path)
	if err != nil {
		return err
	}
	plan := vrrun.ScaledTrainingProduction(20261201)
	recipe := plan.Recipe
	if err := recipe.ValidateTrainingRules(rules); err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(struct {
		Protocol    string      `json:"protocol"`
		Observation string      `json:"decision_observation"`
		Baseline    string      `json:"critic_observation"`
		Rules       poker.Rules `json:"rules"`
		Recipe      vr.Recipe   `json:"recipe"`
		Plan        vrrun.Plan  `json:"plan"`
	}{vr.Protocol, rules.ObservationSchema(), poker.BaselineObservationVersion, rules, recipe, plan})
}

func train(args []string) error {
	f := flag.NewFlagSet("pokerlab-vr train", flag.ContinueOnError)
	path := f.String("rules", "config/spin3x4-vr.json", "public rules profile")
	id := f.String("run", "", "VR run ID, starting with vr-")
	resume := f.Bool("resume", false, "resume an existing run, preserving its exact plan")
	seed := f.Uint64("seed", 20261201, "seed for both fresh run and resume")
	addr := f.String("worker", "127.0.0.1:8795", "VR gRPC broker address")
	workers := f.Int("roots", 128, "maximum simultaneous simulation roots")
	batch := f.Int("inference-batch", 128, "maximum observations per worker request")
	scratch := f.String("scratch", "", "coordinator-private temp directory")
	config := f.String("revision", "", "optional JSON config revision, read at committed iteration boundaries")
	admin := f.String("admin", "127.0.0.1:8796", "read-only web admin and Prometheus (numeric loopback; empty disables)")
	audits := f.String("audit-reports", "", "local directory with read-only VR evaluation reports")
	tls := workerFlags(f)
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 || *id == "" {
		return fmt.Errorf("train requires --run vr-... and no positional arguments")
	}
	rules, err := poker.LoadRules(*path)
	if err != nil {
		return err
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	b := vrrun.NewBroker()
	unbind, err := serveWorker(*addr, *tls, b, stop)
	if err != nil {
		return err
	}
	defer unbind()
	monitor := vrrun.NewMonitor(*id, vr.Spin4x().Iterations, *audits)
	monitor.LoadArchivesFrom(os.Getenv("POKERLAB_POSTGRES_DSN"))
	if *admin != "" {
		if _, err := workertls.ValidateAddress(*admin, false, true); err != nil {
			return fmt.Errorf("admin: %w", err)
		}
		ln, err := net.Listen("tcp", *admin)
		if err != nil {
			return err
		}
		httpSrv := &http.Server{Handler: monitor.Handler(), ReadHeaderTimeout: 5 * time.Second, WriteTimeout: 10 * time.Second}
		defer httpSrv.Close()
		go func() {
			if err := httpSrv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
				log.Printf("VR admin: %v", err)
			}
		}()
		log.Printf("VR admin at http://%s", ln.Addr())
	}
	return vrrun.Run(ctx, b, os.Getenv("POKERLAB_POSTGRES_DSN"), objectstore.Bucket(), *id, *resume,
		rules, *seed, vrrun.Runtime{Workers: *workers, InferenceBatch: *batch, Scratch: *scratch, Config: *config, Monitor: monitor})
}

func trainStrategy(args []string, out io.Writer) error {
	f := flag.NewFlagSet("pokerlab-vr train-strategy", flag.ContinueOnError)
	run := f.String("run", "", "source VR run")
	iteration := f.Int("iteration", 0, "source committed iteration (0 selects the latest); specify it on retry")
	addr := f.String("worker", "127.0.0.1:8798", "separate strategy fitting gRPC broker")
	scratch := f.String("scratch", "", "coordinator-private staging directory")
	tls := workerFlags(f)
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 || *run == "" || *iteration < 0 {
		return fmt.Errorf("train-strategy requires --run; --iteration defaults to the latest commit")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	b := vrrun.NewBroker()
	unbind, err := serveWorker(*addr, *tls, b, stop)
	if err != nil {
		return err
	}
	defer unbind()
	report, err := vrrun.TrainPolicy(ctx, b, os.Getenv("POKERLAB_POSTGRES_DSN"), objectstore.Bucket(), *run, *iteration, *scratch)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func workerFlags(f *flag.FlagSet) *workertls.Files {
	tls := new(workertls.Files)
	f.StringVar(&tls.CA, "tls-ca", "", "mTLS CA file")
	f.StringVar(&tls.Cert, "tls-cert", "", "mTLS server certificate")
	f.StringVar(&tls.Key, "tls-key", "", "mTLS server key")
	return tls
}

func serveWorker(addr string, tls workertls.Files, b *vrrun.Broker, stop context.CancelFunc) (func(), error) {
	if _, err := workertls.ValidateAddress(addr, tls.Enabled(), true); err != nil {
		return nil, err
	}
	opts, err := tls.ServerOptions()
	if err != nil {
		return nil, err
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, err
	}
	srv := grpc.NewServer(append(opts, grpc.MaxRecvMsgSize(16<<20), grpc.MaxSendMsgSize(16<<20))...)
	vrwire.RegisterWorkerServer(srv, b)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			log.Printf("VR worker server: %v", err)
			stop()
		}
	}()
	log.Printf("VR broker at %s", ln.Addr())
	return func() { srv.Stop(); _ = ln.Close() }, nil
}

func evaluate(args []string, out io.Writer) error {
	f := flag.NewFlagSet("pokerlab-vr evaluate", flag.ContinueOnError)
	c, ref := vrrun.SnapshotID{}, vrrun.SnapshotID{}
	f.StringVar(&c.Run, "run", "", "run containing the candidate archive")
	f.IntVar(&c.Iteration, "iteration", 0, "candidate iteration; defaults to latest with --live")
	f.StringVar(&c.SHA256, "sha256", "", "optional expected snapshot SHA-256")
	live := f.Bool("live", false, "also allow a retained, committed Π without an archive")
	f.StringVar(&ref.Run, "reference-run", "", "reference archive run; empty uses a fixed benchmark")
	f.IntVar(&ref.Iteration, "reference-iteration", 0, "archived reference iteration")
	f.StringVar(&ref.SHA256, "reference-sha256", "", "optional expected reference SHA-256")
	addr := f.String("worker", "127.0.0.1:8797", "separate audit gRPC broker")
	roots := f.Int("roots", 128, "maximum simultaneous evaluation blocks")
	blocks := f.Int("blocks", 1024, "paired seed blocks per format")
	seed := f.Uint64("seed", 20261202, "holdout seed")
	tls := workerFlags(f)
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 || c.Run == "" || c.Iteration < 0 || !*live && c.Iteration == 0 ||
		(ref.Run != "") != (ref.Iteration > 0) {
		return fmt.Errorf("evaluate requires a candidate run and iteration (or --live); specify both reference flags or omit them")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	b := vrrun.NewAuditBroker()
	closeWorker, err := serveWorker(*addr, *tls, b, stop)
	if err != nil {
		return err
	}
	defer closeWorker()
	audit := vrrun.Audit
	if *live {
		audit = vrrun.AuditLive
	}
	report, err := audit(ctx, b, os.Getenv("POKERLAB_POSTGRES_DSN"), objectstore.Bucket(), c, ref, *seed, *blocks, *roots)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return enc.Encode(report)
}

func watch(args []string) error {
	f := flag.NewFlagSet("pokerlab-vr watch-evaluations", flag.ContinueOnError)
	run := f.String("run", "", "VR run containing the archives")
	reports := f.String("out", "", "directory in which to publish immutable audit reports")
	addr := f.String("worker", "127.0.0.1:8797", "separate audit gRPC broker")
	roots := f.Int("roots", 128, "maximum simultaneous evaluation blocks")
	blocks := f.Int("blocks", 1024, "paired seed blocks per format per archive")
	seed := f.Uint64("seed", 20261202, "holdout seed")
	tls := workerFlags(f)
	if err := f.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if f.NArg() != 0 || *run == "" || *reports == "" {
		return fmt.Errorf("watch-evaluations requires --run and --out")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	b := vrrun.NewAuditBroker()
	closeWorker, err := serveWorker(*addr, *tls, b, stop)
	if err != nil {
		return err
	}
	defer closeWorker()
	err = vrrun.WatchAudits(ctx, b, os.Getenv("POKERLAB_POSTGRES_DSN"), objectstore.Bucket(), *run, *reports, *seed, *blocks, *roots)
	if ctx.Err() != nil {
		return nil
	}
	return err
}
