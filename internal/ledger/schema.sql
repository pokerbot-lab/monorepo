CREATE TABLE IF NOT EXISTS pokerlab_runs (
    id text PRIMARY KEY,
    version text NOT NULL,
    directory text NOT NULL,
    options jsonb NOT NULL,
    rules jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('running', 'complete', 'failed')),
    iteration integer NOT NULL DEFAULT 0 CHECK (iteration >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    error text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS pokerlab_tasks (
    run_id text NOT NULL REFERENCES pokerlab_runs(id),
    task_key text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('traverse', 'train')),
    plan_hash text NOT NULL,
    state text NOT NULL CHECK (state IN ('running', 'complete', 'failed')),
    attempt integer NOT NULL CHECK (attempt >= 1),
    artifact text,
    digest text,
    bytes bigint,
    result jsonb,
    updated_at timestamptz NOT NULL DEFAULT now(),
    error text NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, task_key),
    CHECK (state <> 'complete' OR
        (artifact IS NOT NULL AND digest IS NOT NULL AND bytes IS NOT NULL AND bytes > 0 AND result IS NOT NULL))
);

ALTER TABLE pokerlab_tasks ADD COLUMN IF NOT EXISTS training_checkpoint jsonb;

CREATE TABLE IF NOT EXISTS pokerlab_generations (
    run_id text NOT NULL REFERENCES pokerlab_runs(id),
    iteration integer NOT NULL CHECK (iteration > 0),
    result jsonb NOT NULL,
    PRIMARY KEY (run_id, iteration)
);

CREATE TABLE IF NOT EXISTS pokerlab_vr_iteration_plans (
    run_id text NOT NULL REFERENCES pokerlab_runs(id),
    iteration integer NOT NULL CHECK (iteration > 0),
    plan jsonb NOT NULL,
    PRIMARY KEY (run_id, iteration)
);
