package ledger

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
)

//go:embed schema.sql
var schema string

const queryTimeout = 10 * time.Second

type Store struct {
	// One connection owns the run advisory lock and performs every database
	// operation. Do not transparently reconnect on lock/session loss.
	mu    sync.Mutex
	conn  *pgx.Conn
	runID string
}

type Run struct {
	ID, Version, Directory, State string
	Options, Rules                []byte
	Iteration                     int
	CreatedAt                     time.Time
}

type Artifact struct {
	Name, Digest string
	Bytes        int64
}

type Task struct {
	Key     string
	Attempt int
	Done    bool
	Artifact
	Result     []byte
	Checkpoint TrainingCheckpoint
}

type TrainingCheckpoint struct {
	Attempt  int   `json:"attempt"`
	Step     int32 `json:"step"`
	Artifact `json:"artifact"`
}

func Open(ctx context.Context, dsn string) (*Store, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return nil, fmt.Errorf("invalid POKERLAB_POSTGRES_DSN")
	}
	conn, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("open PokerLab Postgres: %w", err)
	}
	err = pgx.BeginFunc(ctx, conn, func(tx pgx.Tx) error {
		if _, err := tx.Exec(ctx, "SELECT pg_advisory_xact_lock(7842153401)"); err != nil {
			return err
		}
		_, err := tx.Exec(ctx, schema)
		return err
	})
	if err != nil {
		_ = conn.Close(context.Background())
		return nil, fmt.Errorf("initialize PokerLab ledger: %w", err)
	}
	return &Store{conn: conn}, nil
}

func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(context.Background(), queryTimeout)
	defer cancel()
	return s.conn.Close(ctx)
}

func (s *Store) Own(ctx context.Context, id string) error {
	return s.own(ctx, id, "pokerlab/run/"+id)
}

// OwnVRPolicy coordinates retries of one manual publication independently
// of the training writer. Its caller may only write manual task receipts.
func (s *Store) OwnVRPolicy(ctx context.Context, id string, iteration int) error {
	if iteration < 1 {
		return fmt.Errorf("invalid VR policy iteration")
	}
	return s.own(ctx, id, fmt.Sprintf("pokerlab/vr-policy/%s/%d", id, iteration))
}

func (s *Store) own(ctx context.Context, id, lock string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	if s.runID != "" || id == "" {
		return fmt.Errorf("ledger requires an unowned run ID")
	}
	var acquired bool
	err := s.conn.QueryRow(ctx, "SELECT pg_try_advisory_lock(hashtextextended($1::text, 0))", lock).Scan(&acquired)
	if err != nil {
		return err
	}
	if !acquired {
		return fmt.Errorf("ledger scope for %s is already owned by another API", id)
	}
	s.runID = id
	return nil
}

func (s *Store) NotifyVRPolicy(ctx context.Context, key string) error {
	return s.exec(ctx, `SELECT pg_notify('pokerlab_vr_archive', $1::text)
		WHERE EXISTS (SELECT 1 FROM pokerlab_tasks WHERE run_id=$1 AND task_key=$2 AND state='complete')`, s.runID, key)
}

// LockVRReplay serializes copying policy replay for a release with deletion
// of retired replay. It is never held while waiting for a worker or fitting.
func (s *Store) LockVRReplay(ctx context.Context) (func(), error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.runID == "" {
		return nil, fmt.Errorf("replay lock requires an owned run")
	}
	key := "pokerlab/vr-replay/" + s.runID
	if _, err := s.conn.Exec(ctx, "SELECT pg_advisory_lock(hashtextextended($1::text,0))", key); err != nil {
		return nil, err
	}
	return func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		ctx, cancel := context.WithTimeout(context.Background(), queryTimeout)
		defer cancel()
		_, _ = s.conn.Exec(ctx, "SELECT pg_advisory_unlock(hashtextextended($1::text,0))", key)
	}, nil
}

func (s *Store) Create(ctx context.Context, run Run) error {
	if s.runID == "" || run.ID != s.runID {
		return fmt.Errorf("run is not locked by this API")
	}
	return s.exec(ctx, `INSERT INTO pokerlab_runs (id, version, directory, options, rules, state)
		VALUES ($1, $2, $3, $4::jsonb, $5::jsonb, 'running')`,
		run.ID, run.Version, run.Directory, run.Options, run.Rules)
}

// CreateContinuation starts at a committed source iteration without
// importing its history or optimizer tasks. The destination payloads have
// already passed SHA checks. Recheck all source receipts atomically.
func (s *Store) CreateContinuation(ctx context.Context, run Run, source string, pins []Artifact, allowCommitted bool, students ...Artifact) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if run.ID == "" || run.ID != s.runID || run.ID == source || source == "" || run.Iteration < 1 || len(pins) == 0 {
		return fmt.Errorf("invalid continuation ledger commit")
	}
	data, err := json.Marshal(pins)
	if err != nil {
		return err
	}
	converted, err := json.Marshal(students)
	if err != nil {
		return err
	}
	for _, a := range students {
		if a.Name == "" || len(a.Digest) != 64 || a.Bytes <= 0 {
			return fmt.Errorf("invalid converted checkpoint receipt")
		}
	}
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	return pgx.BeginFunc(ctx, s.conn, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `INSERT INTO pokerlab_runs (id, version, directory, options, rules, state, iteration)
			SELECT $1,$2,$3,$4::jsonb,$5::jsonb,'running',$6::int
			FROM pokerlab_runs src WHERE src.id=$7 AND src.iteration=$6::int
			AND (src.state='complete' OR ($8::boolean AND src.state IN ('running', 'failed')))
			AND EXISTS (SELECT 1 FROM pokerlab_generations g WHERE g.run_id=src.id AND g.iteration=src.iteration)
			FOR SHARE OF src`,
			run.ID, run.Version, run.Directory, run.Options, run.Rules, run.Iteration, source, allowCommitted)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != 1 {
			return fmt.Errorf("source run no longer has the requested committed boundary at generation %d", run.Iteration)
		}
		tag, err = tx.Exec(ctx, `INSERT INTO pokerlab_tasks (run_id, task_key, kind, plan_hash, state, attempt, artifact, digest, bytes, result)
			SELECT $1,'parent/' || t.artifact,t.kind,t.digest,'complete',1,t.artifact,t.digest,t.bytes,'{}'::jsonb
			FROM pokerlab_tasks t JOIN jsonb_to_recordset($3::jsonb) AS p("Name" text,"Digest" text,"Bytes" bigint)
			ON t.artifact=p."Name" AND t.digest=p."Digest" AND t.bytes=p."Bytes"
			WHERE t.run_id=$2 AND t.state='complete'`, run.ID, source, data)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != int64(len(pins)) {
			return fmt.Errorf("source artifact receipts changed before continuation commit")
		}
		if len(students) != 0 {
			tag, err := tx.Exec(ctx, `INSERT INTO pokerlab_tasks (run_id, task_key, kind, plan_hash, state, attempt, artifact, digest, bytes, result)
				SELECT $1,'transfer/' || p."Name",'train',p."Digest",'complete',1,p."Name",p."Digest",p."Bytes",'{}'::jsonb
				FROM jsonb_to_recordset($2::jsonb) AS p("Name" text,"Digest" text,"Bytes" bigint)`, run.ID, converted)
			if err != nil {
				return err
			}
			if tag.RowsAffected() != int64(len(students)) {
				return fmt.Errorf("not all converted checkpoints reached the ledger")
			}
		}
		return nil
	})
}

// CreateFork publishes the run, copied artifact receipts, and complete
// prefix in one transaction. The caller holds the source run lock on a
// second connection and has verified the destination bytes.
func (s *Store) CreateFork(ctx context.Context, run Run, source string, names []string, history [][]byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if run.ID == "" || run.ID != s.runID || run.ID == source || len(names) == 0 || len(history) == 0 {
		return fmt.Errorf("invalid frozen prefix ledger commit")
	}
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	return pgx.BeginFunc(ctx, s.conn, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `INSERT INTO pokerlab_runs (id, version, directory, options, rules, state, iteration)
			SELECT $1, $2, $3, $4::jsonb, $5::jsonb, 'running', $6::int
			FROM pokerlab_runs WHERE id=$7 AND state='complete' AND iteration >= $6::int`,
			run.ID, run.Version, run.Directory, run.Options, run.Rules, len(history), source)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != 1 {
			return fmt.Errorf("source run no longer has the committed prefix")
		}
		tag, err = tx.Exec(ctx, `INSERT INTO pokerlab_tasks (run_id, task_key, kind, plan_hash, state, attempt,
				artifact, digest, bytes, result)
			SELECT $1, 'prefix/' || artifact, kind, digest, 'complete', 1, artifact, digest, bytes, '{}'::jsonb
			FROM pokerlab_tasks WHERE run_id=$2 AND state='complete' AND artifact=ANY($3::text[])`, run.ID, source, names)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != int64(len(names)) {
			return fmt.Errorf("committed source artifact set changed")
		}
		for i, generation := range history {
			if _, err := tx.Exec(ctx, `INSERT INTO pokerlab_generations (run_id, iteration, result)
				VALUES ($1, $2, $3::jsonb)`, run.ID, i+1, generation); err != nil {
				return err
			}
		}
		return nil
	})
}

func (s *Store) Load(ctx context.Context) (Run, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	r := Run{ID: s.runID}
	err := s.conn.QueryRow(ctx, `SELECT version, directory, options, rules, state, iteration, created_at
		FROM pokerlab_runs WHERE id=$1`, s.runID).Scan(&r.Version, &r.Directory, &r.Options, &r.Rules,
		&r.State, &r.Iteration, &r.CreatedAt)
	if errors.Is(err, pgx.ErrNoRows) {
		return Run{}, fmt.Errorf("unknown persisted run %q", s.runID)
	}
	return r, err
}

func (s *Store) SetState(ctx context.Context, state, message string) error {
	return s.exec(ctx, `UPDATE pokerlab_runs SET state=$2, error=$3, updated_at=now() WHERE id=$1`,
		s.runID, state, message)
}

// RegretPlanHashes reads all attempted cohort regret tasks, including any
// interrupted ones, before a resumed API admits a single new shard.
func (s *Store) RegretPlanHashes(ctx context.Context, generation int) (map[string]string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	rows, err := s.conn.Query(ctx, `SELECT task_key, plan_hash FROM pokerlab_tasks
		WHERE run_id=$1 AND kind='traverse' AND task_key LIKE $2`, s.runID,
		fmt.Sprintf("p%04d-learner-__-regret-%04d-%%", generation, generation))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := make(map[string]string)
	for rows.Next() {
		var key, hash string
		if err := rows.Scan(&key, &hash); err != nil {
			return nil, err
		}
		out[key] = hash
	}
	return out, rows.Err()
}

func (s *Store) Begin(ctx context.Context, key, kind, planHash string) (Task, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	t := Task{Key: key}
	var state string
	var checkpoint []byte
	err := s.conn.QueryRow(ctx, `INSERT INTO pokerlab_tasks (run_id, task_key, kind, plan_hash, state, attempt)
		VALUES ($1, $2, $3, $4, 'running', 1)
		ON CONFLICT (run_id, task_key) DO UPDATE SET
			state = CASE WHEN pokerlab_tasks.state='complete' THEN 'complete' ELSE 'running' END,
			attempt = CASE WHEN pokerlab_tasks.state='complete' THEN pokerlab_tasks.attempt ELSE pokerlab_tasks.attempt+1 END,
			error = '', updated_at = now()
		WHERE pokerlab_tasks.plan_hash=EXCLUDED.plan_hash AND pokerlab_tasks.kind=EXCLUDED.kind
		RETURNING attempt, state, coalesce(artifact,''), coalesce(digest,''), coalesce(bytes,0),
		          coalesce(result,'null'::jsonb), coalesce(training_checkpoint,'null'::jsonb)`, s.runID, key, kind, planHash).
		Scan(&t.Attempt, &state, &t.Artifact.Name, &t.Artifact.Digest, &t.Artifact.Bytes, &t.Result, &checkpoint)
	if errors.Is(err, pgx.ErrNoRows) {
		return Task{}, fmt.Errorf("persisted descriptor differs for task %q", key)
	}
	if err != nil {
		return Task{}, err
	}
	t.Done = state == "complete"
	return t, json.Unmarshal(checkpoint, &t.Checkpoint)
}

func (s *Store) SaveTrainingCheckpoint(ctx context.Context, t Task, cp TrainingCheckpoint) error {
	if cp.Attempt != t.Attempt || cp.Step <= 0 || cp.Name == "" || cp.Digest == "" || cp.Bytes <= 0 {
		return fmt.Errorf("invalid optimizer checkpoint metadata")
	}
	data, err := json.Marshal(cp)
	if err != nil {
		return err
	}
	return s.exec(ctx, `UPDATE pokerlab_tasks SET training_checkpoint=$4::jsonb, updated_at=now()
		WHERE run_id=$1 AND task_key=$2 AND attempt=$3 AND state='running' AND kind='train'
		  AND coalesce((training_checkpoint->>'step')::int,0)<$5`, s.runID, t.Key, t.Attempt, data, cp.Step)
}

func (s *Store) Complete(ctx context.Context, t Task, a Artifact, result []byte) error {
	return s.exec(ctx, `UPDATE pokerlab_tasks
		SET state='complete', artifact=$4, digest=$5, bytes=$6, result=$7::jsonb, training_checkpoint=NULL, updated_at=now()
		WHERE run_id=$1 AND task_key=$2 AND attempt=$3 AND state='running'`,
		s.runID, t.Key, t.Attempt, a.Name, a.Digest, a.Bytes, result)
}

func (s *Store) Fail(ctx context.Context, t Task, message string) error {
	return s.exec(ctx, `UPDATE pokerlab_tasks SET state='failed', error=$4, updated_at=now()
		WHERE run_id=$1 AND task_key=$2 AND attempt=$3 AND state='running'`,
		s.runID, t.Key, t.Attempt, message)
}

func (s *Store) Artifacts(ctx context.Context) ([]Artifact, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	rows, err := s.conn.Query(ctx, `SELECT artifact, digest, bytes
		FROM pokerlab_tasks WHERE run_id=$1 AND state='complete' ORDER BY task_key`, s.runID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) (Artifact, error) {
		var a Artifact
		err := row.Scan(&a.Name, &a.Digest, &a.Bytes)
		return a, err
	})
}

func (s *Store) Generations(ctx context.Context) ([][]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	rows, err := s.conn.Query(ctx, "SELECT result FROM pokerlab_generations WHERE run_id=$1 ORDER BY iteration", s.runID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(row pgx.CollectableRow) ([]byte, error) {
		var data []byte
		err := row.Scan(&data)
		return data, err
	})
}

func (s *Store) Publish(ctx context.Context, iteration int, result []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	return pgx.BeginFunc(ctx, s.conn, func(tx pgx.Tx) error {
		tag, err := tx.Exec(ctx, `UPDATE pokerlab_runs SET iteration=$2, updated_at=now()
			WHERE id=$1 AND iteration=$2::int-1 AND state='running'`, s.runID, iteration)
		if err != nil {
			return err
		}
		if tag.RowsAffected() != 1 {
			return fmt.Errorf("invalid generation transition to %d", iteration)
		}
		_, err = tx.Exec(ctx, `INSERT INTO pokerlab_generations (run_id, iteration, result)
			VALUES ($1, $2, $3::jsonb)`, s.runID, iteration, result)
		if err == nil && len(s.runID) > 3 && s.runID[:3] == "vr-" {
			// A notification is delivered only after this transaction commits.
			_, err = tx.Exec(ctx, `SELECT pg_notify('pokerlab_vr_archive', $1::text)
				WHERE $2::jsonb->'policy' IS NOT NULL`, s.runID, result)
		}
		return err
	})
}

// VRIterationPlan atomically freezes a new descriptor at the committed
// boundary. A restart always receives the original pending descriptor.
func (s *Store) VRIterationPlan(ctx context.Context, iteration int, makePlan func() ([]byte, error)) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	var raw []byte
	err := s.conn.QueryRow(ctx, `SELECT plan FROM pokerlab_vr_iteration_plans WHERE run_id=$1 AND iteration=$2`,
		s.runID, iteration).Scan(&raw)
	if !errors.Is(err, pgx.ErrNoRows) {
		return raw, err
	}
	raw, err = makePlan()
	if err != nil {
		return nil, err
	}
	err = s.conn.QueryRow(ctx, `INSERT INTO pokerlab_vr_iteration_plans (run_id, iteration, plan)
		SELECT id, $2::int, $3::jsonb FROM pokerlab_runs
		WHERE id=$1 AND state='running' AND iteration=$2::int-1 RETURNING plan`, s.runID, iteration, raw).Scan(&raw)
	return raw, err
}

func (s *Store) exec(ctx context.Context, sql string, args ...any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	tag, err := s.conn.Exec(ctx, sql, args...)
	if err == nil && tag.RowsAffected() != 1 {
		err = fmt.Errorf("ledger write affected %d rows (expected one)", tag.RowsAffected())
	}
	return err
}
