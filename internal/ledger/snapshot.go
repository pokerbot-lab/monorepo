package ledger

import (
	"context"
	"fmt"

	"github.com/jackc/pgx/v5"
)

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
