package ledger

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
)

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
