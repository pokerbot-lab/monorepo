package ledger

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
)

// WithVRArchiveNotifications registers before the caller reads the backlog.
// The connection does not acquire the run lock or write to the ledger.
func WithVRArchiveNotifications(ctx context.Context, dsn string, watch func(func(context.Context) (string, error)) error) error {
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return fmt.Errorf("invalid read-only PokerLab DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return err
	}
	defer c.Close(ctx)
	if _, err := c.Exec(ctx, `SET default_transaction_read_only = on`); err != nil {
		return err
	}
	if _, err := c.Exec(ctx, `LISTEN pokerlab_vr_archive`); err != nil {
		return err
	}
	return watch(func(ctx context.Context) (string, error) {
		n, err := c.WaitForNotification(ctx)
		if err != nil {
			return "", err
		}
		return n.Payload, nil
	})
}

type PolicyArchive struct {
	Iteration int
	SHA256    string
}

// Manual archives are separate sealed task receipts. The generation itself
// remains immutable and retains the original training descriptor.
const manualArchiveJoin = `LEFT JOIN pokerlab_tasks p ON p.run_id=g.run_id AND
	p.task_key='vr-manual-i' || lpad(g.iteration::text, 5, '0') || '-archive-policy'
	AND p.state='complete'`

func ReadVRArchives(ctx context.Context, dsn, id, version string) ([]PolicyArchive, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return nil, fmt.Errorf("invalid read-only PokerLab DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return nil, err
	}
	defer c.Close(ctx)
	var out []PolicyArchive
	err = pgx.BeginTxFunc(ctx, c, pgx.TxOptions{AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, `SELECT g.iteration, coalesce(g.result->'policy'->>'Digest', p.digest)
			FROM pokerlab_generations g JOIN pokerlab_runs r ON r.id=g.run_id `+manualArchiveJoin+`
			WHERE g.run_id=$1 AND r.version=$2 AND g.iteration<=r.iteration
				AND (g.result->'policy' IS NOT NULL OR p.artifact IS NOT NULL)
			ORDER BY g.iteration`, id, version)
		if err != nil {
			return err
		}
		out, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (PolicyArchive, error) {
			var a PolicyArchive
			err := row.Scan(&a.Iteration, &a.SHA256)
			return a, err
		})
		return err
	})
	return out, err
}

// ReadGeneration reads just one committed generation and its rules without
// locking the trainer, applying schema changes, or reading old shard tables.
// Iteration zero selects the latest committed generation in the same query.
func ReadGeneration(ctx context.Context, dsn, id, version string, iteration int) (Run, []byte, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	out := Run{ID: id, Version: version}
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return out, nil, fmt.Errorf("invalid read-only PokerLab DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return out, nil, err
	}
	defer c.Close(ctx)
	var body []byte
	err = pgx.BeginTxFunc(ctx, c, pgx.TxOptions{AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		return tx.QueryRow(ctx, `SELECT r.rules, r.options, r.state, r.iteration, r.created_at,
				CASE WHEN g.result->'policy' IS NOT NULL OR p.artifact IS NULL THEN g.result
				ELSE g.result || jsonb_build_object('policy', jsonb_build_object(
					'Name', p.artifact, 'Digest', p.digest, 'Bytes', p.bytes)) END
			FROM pokerlab_runs r JOIN pokerlab_generations g ON g.run_id=r.id `+manualArchiveJoin+`
			WHERE r.id=$1 AND r.version=$2 AND g.iteration=coalesce(nullif($3::int,0),r.iteration) AND g.iteration<=r.iteration`,
			id, version, iteration).Scan(&out.Rules, &out.Options, &out.State, &out.Iteration, &out.CreatedAt, &body)
	})
	return out, body, err
}

// ReadRunDescriptor also works before the first generation is committed.
func ReadRunDescriptor(ctx context.Context, dsn, id, version string) (Run, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	r := Run{ID: id, Version: version}
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return r, fmt.Errorf("invalid read-only PokerLab DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return r, err
	}
	defer c.Close(ctx)
	err = pgx.BeginTxFunc(ctx, c, pgx.TxOptions{AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		return tx.QueryRow(ctx, `SELECT options, rules, iteration, state FROM pokerlab_runs WHERE id=$1 AND version=$2`,
			id, version).Scan(&r.Options, &r.Rules, &r.Iteration, &r.State)
	})
	return r, err
}

// ReadRegretTasks reads sealed shard receipts, including those belonging to a
// generation still being fitted. It neither takes the run lock nor writes.
func ReadRegretTasks(ctx context.Context, dsn, id string, generation int) ([]Task, error) {
	return readTraversalTasks(ctx, dsn, id, fmt.Sprintf("p%04d-learner-__-regret-%04d-%%", generation, generation))
}

func ReadPrefixBankTask(ctx context.Context, dsn, id string, generation int) (Task, error) {
	tasks, err := readTraversalTasks(ctx, dsn, id, fmt.Sprintf("prefix-bank-%04d", generation))
	if err != nil {
		return Task{}, err
	}
	if len(tasks) != 1 {
		return Task{}, fmt.Errorf("generation %d has no sealed prefix bank", generation)
	}
	return tasks[0], nil
}

func readTraversalTasks(ctx context.Context, dsn, id, pattern string) ([]Task, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return nil, fmt.Errorf("invalid POKERLAB_POSTGRES_DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("open read-only PokerLab snapshot: %w", err)
	}
	defer c.Close(ctx)
	var tasks []Task
	err = pgx.BeginTxFunc(ctx, c, pgx.TxOptions{AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		rows, err := tx.Query(ctx, `SELECT task_key, artifact, digest, bytes, result FROM pokerlab_tasks
			WHERE run_id=$1 AND kind='traverse' AND state='complete'
			AND task_key LIKE $2 ORDER BY task_key`, id, pattern)
		if err != nil {
			return err
		}
		tasks, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (Task, error) {
			var task Task
			err := row.Scan(&task.Key, &task.Name, &task.Digest, &task.Bytes, &task.Result)
			return task, err
		})
		return err
	})
	return tasks, err
}

// ReadCommittedPrefix observes one atomic view without taking the training
// API's ownership lock or running schema initialization.
func ReadCommittedPrefix(ctx context.Context, dsn, id string, through int) (Run, [][]byte, []Artifact, error) {
	ctx, cancel := context.WithTimeout(ctx, queryTimeout)
	defer cancel()
	r := Run{ID: id}
	var history [][]byte
	var artifacts []Artifact
	cfg, err := pgx.ParseConfig(dsn)
	if err != nil {
		return r, nil, nil, fmt.Errorf("invalid POKERLAB_POSTGRES_DSN")
	}
	c, err := pgx.ConnectConfig(ctx, cfg)
	if err != nil {
		return r, nil, nil, fmt.Errorf("open read-only PokerLab snapshot: %w", err)
	}
	defer c.Close(ctx)
	err = pgx.BeginTxFunc(ctx, c, pgx.TxOptions{IsoLevel: pgx.RepeatableRead, AccessMode: pgx.ReadOnly}, func(tx pgx.Tx) error {
		err := tx.QueryRow(ctx, `SELECT version, directory, options, rules, state, iteration, created_at
			FROM pokerlab_runs WHERE id=$1`, id).Scan(&r.Version, &r.Directory, &r.Options, &r.Rules, &r.State, &r.Iteration, &r.CreatedAt)
		if err != nil {
			return err
		}
		if through < 1 || through > r.Iteration {
			return fmt.Errorf("only %d iterations of %s are committed", r.Iteration, id)
		}
		rows, err := tx.Query(ctx, `SELECT result FROM pokerlab_generations
			WHERE run_id=$1 AND iteration<=$2 ORDER BY iteration`, id, through)
		if err != nil {
			return err
		}
		history, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) ([]byte, error) {
			var data []byte
			err := row.Scan(&data)
			return data, err
		})
		if err != nil {
			return err
		}
		// A continuation starts after its imported boundary. The caller
		// validates contiguity against the committed options and receipts.
		rows, err = tx.Query(ctx, `SELECT artifact, digest, bytes FROM pokerlab_tasks
			WHERE run_id=$1 AND state='complete'`, id)
		if err != nil {
			return err
		}
		artifacts, err = pgx.CollectRows(rows, func(row pgx.CollectableRow) (Artifact, error) {
			var a Artifact
			err := row.Scan(&a.Name, &a.Digest, &a.Bytes)
			return a, err
		})
		return err
	})
	return r, history, artifacts, err
}
