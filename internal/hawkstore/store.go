// Package hawkstore persists Hawk V24 pipeline state for the live PokerLab
// dashboard. It intentionally uses a small dedicated schema in the existing
// Postgres instance rather than the v17 ledger tables.
package hawkstore

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

const schema = `
CREATE SCHEMA IF NOT EXISTS hawk;
CREATE TABLE IF NOT EXISTS hawk.runs (
  run_id text PRIMARY KEY,
  iterations integer NOT NULL,
  seed bigint NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  status text NOT NULL DEFAULT 'running'
);
CREATE TABLE IF NOT EXISTS hawk.iterations (
  run_id text NOT NULL REFERENCES hawk.runs(run_id) ON DELETE CASCADE,
  iteration integer NOT NULL,
  stage text NOT NULL DEFAULT 'queued',
  detail text NOT NULL DEFAULT '',
  started_at timestamptz,
  finished_at timestamptz,
  hands bigint NOT NULL DEFAULT 0,
  roots bigint NOT NULL DEFAULT 0,
  done_roots bigint NOT NULL DEFAULT 0,
  total_roots bigint NOT NULL DEFAULT 0,
  nodes bigint NOT NULL DEFAULT 0,
  rows bigint NOT NULL DEFAULT 0,
  capped bigint NOT NULL DEFAULT 0,
  aborted bigint NOT NULL DEFAULT 0,
  br bigint NOT NULL DEFAULT 0,
  hof bigint NOT NULL DEFAULT 0,
  fixed_draws bigint NOT NULL DEFAULT 0,
  collect_seconds double precision NOT NULL DEFAULT 0,
  train_loss double precision,
  holdout_value double precision,
  holdout_entropy double precision,
  bundle_path text NOT NULL DEFAULT '',
  model_sha256 text NOT NULL DEFAULT '',
  parameters bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (run_id, iteration)
);
CREATE TABLE IF NOT EXISTS hawk.target_hands (
  run_id text NOT NULL,
  iteration integer NOT NULL,
  hand integer NOT NULL,
  attempts bigint NOT NULL DEFAULT 0,
  street_trees jsonb NOT NULL DEFAULT '[]',
  street_rows jsonb NOT NULL DEFAULT '[]',
  format_trees jsonb NOT NULL DEFAULT '[]',
  format_rows jsonb NOT NULL DEFAULT '[]',
  PRIMARY KEY (run_id, iteration, hand)
);
ALTER TABLE hawk.arena ADD COLUMN IF NOT EXISTS lineup text NOT NULL DEFAULT '';
ALTER TABLE hawk.arena ADD COLUMN IF NOT EXISTS players jsonb NOT NULL DEFAULT '[]';
ALTER TABLE hawk.iterations ADD COLUMN IF NOT EXISTS done_roots bigint NOT NULL DEFAULT 0;
ALTER TABLE hawk.iterations ADD COLUMN IF NOT EXISTS total_roots bigint NOT NULL DEFAULT 0;
ALTER TABLE hawk.target_hands ADD COLUMN IF NOT EXISTS format_trees jsonb NOT NULL DEFAULT '[]';
ALTER TABLE hawk.target_hands ADD COLUMN IF NOT EXISTS format_rows jsonb NOT NULL DEFAULT '[]';
CREATE TABLE IF NOT EXISTS hawk.actions (
  run_id text NOT NULL,
  iteration integer NOT NULL,
  format text NOT NULL,
  street text NOT NULL,
  source text NOT NULL,
  decisions bigint NOT NULL DEFAULT 0,
  actions jsonb NOT NULL DEFAULT '[]',
  opportunities jsonb NOT NULL DEFAULT '[]',
  PRIMARY KEY (run_id, iteration, format, street, source)
);
CREATE TABLE IF NOT EXISTS hawk.metrics (
  seq bigserial PRIMARY KEY,
  run_id text NOT NULL,
  iteration integer NOT NULL,
  head text NOT NULL,
  line text NOT NULL,
  step integer NOT NULL DEFAULT 0,
  steps integer NOT NULL DEFAULT 0,
  loss double precision,
  validation_loss double precision,
  accuracy double precision,
  entropy double precision NOT NULL DEFAULT 0,
  rows bigint NOT NULL DEFAULT 0,
  peak_allocated_bytes bigint NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS hawk.arena (
  run_id text NOT NULL,
  iteration integer NOT NULL,
  label text NOT NULL,
  lineup text NOT NULL DEFAULT '',
  players jsonb NOT NULL DEFAULT '[]',
  challenger text NOT NULL,
  opponent text NOT NULL,
  tournaments integer NOT NULL DEFAULT 0,
  hands bigint NOT NULL DEFAULT 0,
  wins bigint NOT NULL DEFAULT 0,
  win_rate double precision NOT NULL DEFAULT 0,
  three_max_wins bigint NOT NULL DEFAULT 0,
  hu_tournaments bigint NOT NULL DEFAULT 0,
  hu_wins bigint NOT NULL DEFAULT 0,
  hu_win_rate double precision NOT NULL DEFAULT 0,
  profit_chips bigint NOT NULL DEFAULT 0,
  roi double precision NOT NULL DEFAULT 0,
  bb_per_hand double precision NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, iteration, label)
);
ALTER TABLE hawk.metrics ADD COLUMN IF NOT EXISTS peak_allocated_bytes bigint NOT NULL DEFAULT 0;
ALTER TABLE hawk.metrics ADD COLUMN IF NOT EXISTS entropy double precision NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS hawk.models (
  run_id text NOT NULL,
  iteration integer NOT NULL,
  role text NOT NULL,
  path text NOT NULL,
  sha256 text NOT NULL DEFAULT '',
  parameters bigint NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (run_id, iteration, role)
);
`

type Store struct {
	mu   sync.Mutex
	conn *pgxpool.Pool
}

func Open(ctx context.Context, dsn string) (*Store, error) {
	if dsn == "" {
		return nil, fmt.Errorf("empty Postgres DSN")
	}
	pool, err := pgxpool.New(ctx, dsn)
	if err != nil {
		return nil, err
	}
	s := &Store{conn: pool}
	for _, stmt := range splitStatements(schema) {
		if _, err := pool.Exec(ctx, stmt); err != nil {
			pool.Close()
			return nil, fmt.Errorf("hawk schema: %w", err)
		}
	}
	return s, nil
}

func splitStatements(raw string) []string {
	var out []string
	start := 0
	for i := 0; i < len(raw); i++ {
		if raw[i] != ';' {
			continue
		}
		stmt := raw[start:i]
		if len(stmt) > 0 {
			out = append(out, stmt)
		}
		start = i + 1
	}
	if start < len(raw) && len(raw[start:]) > 0 {
		out = append(out, raw[start:])
	}
	return out
}

func (s *Store) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.conn.Close()
}

func (s *Store) EnsureRun(ctx context.Context, run string, iterations int, seed uint64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.runs(run_id,iterations,seed) VALUES($1,$2,$3)
		ON CONFLICT(run_id) DO UPDATE SET iterations=EXCLUDED.iterations`, run, iterations, int64(seed))
	return err
}

type Collect struct {
	Run        string  `json:"run"`
	Iteration  int     `json:"iteration"`
	Stage      string  `json:"stage"`
	Detail     string  `json:"detail"`
	Done       int     `json:"done"`
	Total      int     `json:"total"`
	Hands      int64   `json:"hands"`
	Roots      int64   `json:"roots"`
	Nodes      int64   `json:"nodes"`
	Rows       int64   `json:"rows"`
	Capped     int64   `json:"capped"`
	Aborted    int64   `json:"aborted"`
	BR         int64   `json:"br"`
	BRSeats    int64   `json:"br_seats"`
	BRPairs    int64   `json:"br_pairs"`
	BRNewest   int64   `json:"br_newest"`
	BRPrevious int64   `json:"br_previous"`
	BROlder    int64   `json:"br_older"`
	Hof        int64   `json:"hof"`
	Fixed      int64   `json:"fixed"`
	Elapsed    float64 `json:"elapsed_seconds"`
}

func (s *Store) StartIteration(ctx context.Context, run string, iteration int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.iterations(run_id,iteration,stage,started_at)
		VALUES($1,$2,'collect',now())
		ON CONFLICT(run_id,iteration) DO UPDATE SET stage='collect', started_at=now(), detail=''`, run, iteration)
	return err
}

func (s *Store) Stage(ctx context.Context, run string, iteration int, stage, detail string, done, total int) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `UPDATE hawk.iterations SET stage=$3, detail=$4, hands=GREATEST(hands,$5), finished_at=CASE WHEN $3 IN ('complete','failed') THEN now() ELSE finished_at END
		WHERE run_id=$1 AND iteration=$2`, run, iteration, stage, detail, done)
	_ = total
	return err
}

func (s *Store) Collect(ctx context.Context, c Collect) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.iterations(run_id,iteration,stage,detail,hands,roots,done_roots,total_roots,nodes,rows,capped,aborted,br,hof,fixed_draws,collect_seconds)
		VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)
		ON CONFLICT(run_id,iteration) DO UPDATE SET stage=EXCLUDED.stage,detail=EXCLUDED.detail,hands=EXCLUDED.hands,
		roots=EXCLUDED.roots,done_roots=EXCLUDED.done_roots,total_roots=EXCLUDED.total_roots,nodes=EXCLUDED.nodes,rows=EXCLUDED.rows,
		capped=EXCLUDED.capped,aborted=EXCLUDED.aborted,br=EXCLUDED.br,hof=EXCLUDED.hof,fixed_draws=EXCLUDED.fixed_draws,
		collect_seconds=EXCLUDED.collect_seconds`,
		c.Run, c.Iteration, c.Stage, c.Detail, c.Hands, c.Roots, c.Done, c.Total, c.Nodes, c.Rows, c.Capped, c.Aborted, c.BR, c.Hof, c.Fixed, c.Elapsed)
	return err
}

type Target struct {
	Run         string      `json:"run"`
	Iteration   int         `json:"iteration"`
	Hand        int         `json:"hand"`
	Attempts    int64       `json:"attempts"`
	StreetTrees [4]int64    `json:"street_trees"`
	StreetRows  [4]int64    `json:"street_rows"`
	FormatTrees [2][4]int64 `json:"format_trees"`
	FormatRows  [2][4]int64 `json:"format_rows"`
}

func (s *Store) Targets(ctx context.Context, run string, iteration int, rows []Target) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, r := range rows {
		trees, _ := json.Marshal(r.StreetTrees)
		streets, _ := json.Marshal(r.StreetRows)
		formatTrees, _ := json.Marshal(r.FormatTrees)
		formatRows, _ := json.Marshal(r.FormatRows)
		if _, err := s.conn.Exec(ctx, `INSERT INTO hawk.target_hands(run_id,iteration,hand,attempts,street_trees,street_rows,format_trees,format_rows)
			VALUES($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT(run_id,iteration,hand) DO UPDATE SET attempts=EXCLUDED.attempts,
			street_trees=EXCLUDED.street_trees,street_rows=EXCLUDED.street_rows,format_trees=EXCLUDED.format_trees,format_rows=EXCLUDED.format_rows`,
			run, iteration, r.Hand, r.Attempts, trees, streets, formatTrees, formatRows); err != nil {
			return err
		}
	}
	return nil
}

type Action struct {
	Run           string     `json:"run"`
	Iteration     int        `json:"iteration"`
	Format        string     `json:"format"`
	Street        string     `json:"street"`
	Source        string     `json:"source"`
	Decisions     int64      `json:"decisions"`
	Actions       [7]float64 `json:"actions"`
	Opportunities [7]int64   `json:"opportunities"`
}

func (s *Store) Actions(ctx context.Context, run string, iteration int, rows []Action) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, r := range rows {
		actions, _ := json.Marshal(r.Actions)
		opps, _ := json.Marshal(r.Opportunities)
		if _, err := s.conn.Exec(ctx, `INSERT INTO hawk.actions(run_id,iteration,format,street,source,decisions,actions,opportunities)
			VALUES($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT(run_id,iteration,format,street,source) DO UPDATE SET
			decisions=EXCLUDED.decisions, actions=EXCLUDED.actions, opportunities=EXCLUDED.opportunities`,
			run, iteration, r.Format, r.Street, r.Source, r.Decisions, actions, opps); err != nil {
			return err
		}
	}
	return nil
}

type Metric struct {
	Run            string  `json:"run"`
	Iteration      int     `json:"iteration"`
	Head           string  `json:"head"`
	Line           string  `json:"line"`
	Step           int     `json:"step"`
	Steps          int     `json:"steps"`
	Loss           float64 `json:"loss"`
	ValidationLoss float64 `json:"validation_loss"`
	Accuracy       float64 `json:"accuracy"`
	Entropy        float64 `json:"entropy"`
	Rows           int64   `json:"rows"`
	PeakAllocated  int64   `json:"peak_allocated_bytes"`
}

func (s *Store) Metric(ctx context.Context, m Metric) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.metrics(run_id,iteration,head,line,step,steps,loss,validation_loss,accuracy,entropy,rows,peak_allocated_bytes)
		VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)`, m.Run, m.Iteration, m.Head, m.Line, m.Step, m.Steps, m.Loss, m.ValidationLoss, m.Accuracy, m.Entropy, m.Rows, m.PeakAllocated)
	return err
}

type Model struct {
	Run        string `json:"run"`
	Iteration  int    `json:"iteration"`
	Role       string `json:"role"`
	Path       string `json:"path"`
	SHA256     string `json:"sha256"`
	Parameters int64  `json:"parameters"`
}

func (s *Store) Model(ctx context.Context, m Model) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.models(run_id,iteration,role,path,sha256,parameters)
		VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT(run_id,iteration,role) DO UPDATE SET path=EXCLUDED.path,
		sha256=EXCLUDED.sha256,parameters=EXCLUDED.parameters`, m.Run, m.Iteration, m.Role, m.Path, m.SHA256, m.Parameters)
	return err
}

type Iteration struct {
	Run            string     `json:"-"`
	Iteration      int        `json:"iteration"`
	Stage          string     `json:"stage"`
	Detail         string     `json:"detail"`
	Hands          int64      `json:"hands"`
	Roots          int64      `json:"roots"`
	DoneRoots      int64      `json:"done_roots"`
	TotalRoots     int64      `json:"total_roots"`
	Nodes          int64      `json:"nodes"`
	Rows           int64      `json:"rows"`
	Capped         int64      `json:"capped"`
	Aborted        int64      `json:"aborted"`
	BR             int64      `json:"br"`
	Hof            int64      `json:"hof"`
	Fixed          int64      `json:"fixed_draws"`
	CollectSeconds float64    `json:"collect_seconds"`
	TrainLoss      *float64   `json:"train_loss,omitempty"`
	HoldoutValue   *float64   `json:"holdout_value,omitempty"`
	HoldoutEntropy *float64   `json:"holdout_entropy,omitempty"`
	BundlePath     string     `json:"bundle_path,omitempty"`
	ModelSHA       string     `json:"model_sha256,omitempty"`
	Parameters     int64      `json:"parameters,omitempty"`
	StartedAt      *time.Time `json:"started_at,omitempty"`
	FinishedAt     *time.Time `json:"finished_at,omitempty"`
}

func (s *Store) Iterations(ctx context.Context, run string) ([]Iteration, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT iteration,stage,detail,hands,roots,done_roots,total_roots,nodes,rows,capped,aborted,br,hof,fixed_draws,
		collect_seconds,train_loss,holdout_value,holdout_entropy,bundle_path,model_sha256,parameters,started_at,finished_at
		FROM hawk.iterations WHERE run_id=$1 ORDER BY iteration`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Iteration
	for rows.Next() {
		var x Iteration
		if err := rows.Scan(&x.Iteration, &x.Stage, &x.Detail, &x.Hands, &x.Roots, &x.DoneRoots, &x.TotalRoots, &x.Nodes, &x.Rows, &x.Capped, &x.Aborted,
			&x.BR, &x.Hof, &x.Fixed, &x.CollectSeconds, &x.TrainLoss, &x.HoldoutValue, &x.HoldoutEntropy,
			&x.BundlePath, &x.ModelSHA, &x.Parameters, &x.StartedAt, &x.FinishedAt); err != nil {
			return nil, err
		}
		x.Run = run
		out = append(out, x)
	}
	return out, rows.Err()
}

type ArenaPlayer struct {
	Name        string  `json:"name"`
	Path        string  `json:"path"`
	Wins        int64   `json:"wins"`
	WinRate     float64 `json:"win_rate"`
	ProfitChips int64   `json:"profit_chips"`
	Hands       int64   `json:"hands"`
	BBPerHand   float64 `json:"bb_per_hand"`
}

type Arena struct {
	Run           string        `json:"run"`
	Iteration     int           `json:"iteration"`
	Label         string        `json:"label"`
	Lineup        string        `json:"lineup"`
	Players       []ArenaPlayer `json:"players"`
	Challenger    string        `json:"challenger"`
	Opponent      string        `json:"opponent"`
	Tournaments   int           `json:"tournaments"`
	Hands         int64         `json:"hands"`
	Wins          int64         `json:"wins"`
	WinRate       float64       `json:"win_rate"`
	ThreeMaxWins  int64         `json:"three_max_wins"`
	HUTournaments int64         `json:"hu_tournaments"`
	HUWins        int64         `json:"hu_wins"`
	HUWinRate     float64       `json:"hu_win_rate"`
	ProfitChips   int64         `json:"profit_chips"`
	ROI           float64       `json:"roi"`
	BBPerHand     float64       `json:"bb_per_hand"`
}

func (s *Store) Arena(ctx context.Context, a Arena) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `INSERT INTO hawk.arena(run_id,iteration,label,lineup,players,challenger,opponent,tournaments,hands,wins,win_rate,
	three_max_wins,hu_tournaments,hu_wins,hu_win_rate,profit_chips,roi,bb_per_hand)
	VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
	ON CONFLICT(run_id,iteration,label) DO UPDATE SET lineup=EXCLUDED.lineup,players=EXCLUDED.players,challenger=EXCLUDED.challenger,opponent=EXCLUDED.opponent,
	tournaments=EXCLUDED.tournaments,hands=EXCLUDED.hands,wins=EXCLUDED.wins,win_rate=EXCLUDED.win_rate,
	three_max_wins=EXCLUDED.three_max_wins,hu_tournaments=EXCLUDED.hu_tournaments,hu_wins=EXCLUDED.hu_wins,
	hu_win_rate=EXCLUDED.hu_win_rate,profit_chips=EXCLUDED.profit_chips,roi=EXCLUDED.roi,bb_per_hand=EXCLUDED.bb_per_hand`,
		a.Run, a.Iteration, a.Label, a.Lineup, mustJSON(a.Players), a.Challenger, a.Opponent, a.Tournaments, a.Hands, a.Wins, a.WinRate,
		a.ThreeMaxWins, a.HUTournaments, a.HUWins, a.HUWinRate, a.ProfitChips, a.ROI, a.BBPerHand)
	return err
}

func (s *Store) ArenaRows(ctx context.Context, run string) ([]Arena, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT iteration,label,lineup,players,challenger,opponent,tournaments,hands,wins,win_rate,three_max_wins,
	hu_tournaments,hu_wins,hu_win_rate,profit_chips,roi,bb_per_hand FROM hawk.arena WHERE run_id=$1 ORDER BY iteration,label`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Arena
	for rows.Next() {
		var x Arena
		var players []byte
		if err := rows.Scan(&x.Iteration, &x.Label, &x.Lineup, &players, &x.Challenger, &x.Opponent, &x.Tournaments, &x.Hands, &x.Wins, &x.WinRate,
			&x.ThreeMaxWins, &x.HUTournaments, &x.HUWins, &x.HUWinRate, &x.ProfitChips, &x.ROI, &x.BBPerHand); err != nil {
			return nil, err
		}
		_ = json.Unmarshal(players, &x.Players)
		x.Run = run
		out = append(out, x)
	}
	return out, rows.Err()
}

type RunInfo struct {
	Run        string    `json:"run_id"`
	Iterations int       `json:"iterations"`
	Seed       int64     `json:"seed"`
	CreatedAt  time.Time `json:"created_at"`
	Status     string    `json:"status"`
}

func (s *Store) Run(ctx context.Context, run string) (RunInfo, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out RunInfo
	err := s.conn.QueryRow(ctx, `SELECT run_id,iterations,seed,created_at,status FROM hawk.runs WHERE run_id=$1`, run).
		Scan(&out.Run, &out.Iterations, &out.Seed, &out.CreatedAt, &out.Status)
	return out, err
}

func (s *Store) Bundle(ctx context.Context, run string, iteration int, path, sha string, parameters int64) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, err := s.conn.Exec(ctx, `UPDATE hawk.iterations SET bundle_path=$3,model_sha256=$4,parameters=$5,stage='complete',finished_at=now()
		WHERE run_id=$1 AND iteration=$2`, run, iteration, path, sha, parameters)
	return err
}

func (s *Store) TargetRows(ctx context.Context, run string) ([]Target, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT iteration,hand,attempts,street_trees,street_rows,format_trees,format_rows FROM hawk.target_hands WHERE run_id=$1 ORDER BY iteration,hand`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Target
	for rows.Next() {
		var x Target
		var trees, streets, formatTrees, formatRows []byte
		if err := rows.Scan(&x.Iteration, &x.Hand, &x.Attempts, &trees, &streets, &formatTrees, &formatRows); err != nil {
			return nil, err
		}
		_ = json.Unmarshal(trees, &x.StreetTrees)
		_ = json.Unmarshal(streets, &x.StreetRows)
		_ = json.Unmarshal(formatTrees, &x.FormatTrees)
		_ = json.Unmarshal(formatRows, &x.FormatRows)
		x.Run = run
		out = append(out, x)
	}
	return out, rows.Err()
}

func (s *Store) ActionRows(ctx context.Context, run string) ([]Action, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT iteration,format,street,source,decisions,actions,opportunities FROM hawk.actions WHERE run_id=$1 ORDER BY iteration,format,street,source`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Action
	for rows.Next() {
		var x Action
		var acts, opps []byte
		if err := rows.Scan(&x.Iteration, &x.Format, &x.Street, &x.Source, &x.Decisions, &acts, &opps); err != nil {
			return nil, err
		}
		_ = json.Unmarshal(acts, &x.Actions)
		_ = json.Unmarshal(opps, &x.Opportunities)
		x.Run = run
		out = append(out, x)
	}
	return out, rows.Err()
}

type MetricRow struct {
	Seq            int64   `json:"seq"`
	Iteration      int     `json:"iteration"`
	Head           string  `json:"head"`
	Line           string  `json:"line"`
	Step           int     `json:"step"`
	Steps          int     `json:"steps"`
	Loss           float64 `json:"loss"`
	ValidationLoss float64 `json:"validation_loss"`
	Accuracy       float64 `json:"accuracy"`
	Entropy        float64 `json:"entropy"`
	Rows           int64   `json:"rows"`
	PeakAllocated  int64   `json:"peak_allocated_bytes"`
}

func (s *Store) MetricRows(ctx context.Context, run string) ([]MetricRow, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT seq,iteration,head,line,step,steps,COALESCE(loss,0),COALESCE(validation_loss,0),COALESCE(accuracy,0),entropy,rows,peak_allocated_bytes
		FROM hawk.metrics WHERE run_id=$1 ORDER BY seq`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []MetricRow
	for rows.Next() {
		var x MetricRow
		if err := rows.Scan(&x.Seq, &x.Iteration, &x.Head, &x.Line, &x.Step, &x.Steps, &x.Loss, &x.ValidationLoss, &x.Accuracy, &x.Entropy, &x.Rows, &x.PeakAllocated); err != nil {
			return nil, err
		}
		out = append(out, x)
	}
	return out, rows.Err()
}

func (s *Store) ModelRows(ctx context.Context, run string) ([]Model, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rows, err := s.conn.Query(ctx, `SELECT iteration,role,path,sha256,parameters FROM hawk.models WHERE run_id=$1 ORDER BY iteration,role`, run)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Model
	for rows.Next() {
		var x Model
		if err := rows.Scan(&x.Iteration, &x.Role, &x.Path, &x.SHA256, &x.Parameters); err != nil {
			return nil, err
		}
		x.Run = run
		out = append(out, x)
	}
	return out, rows.Err()
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}
