package ledger

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
)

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
