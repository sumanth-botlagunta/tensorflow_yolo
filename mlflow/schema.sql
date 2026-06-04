-- MLflow uses its own schema via Alembic migrations
-- Run: mlflow db upgrade postgresql://mlflow:mlflow@localhost:5432/mlflow

-- Custom metadata table for experiment tracking
CREATE TABLE IF NOT EXISTS training_runs (
    run_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    experiment_name VARCHAR(255) NOT NULL,
    mlflow_run_id   VARCHAR(255),
    model_variant   VARCHAR(10) NOT NULL,
    task_type       VARCHAR(50) NOT NULL,
    num_classes     INT NOT NULL,
    dataset_name    VARCHAR(255),
    num_train_samples BIGINT,
    start_time      TIMESTAMPTZ DEFAULT NOW(),
    end_time        TIMESTAMPTZ,
    status          VARCHAR(50) DEFAULT 'running',
    best_ap         FLOAT,
    best_epoch      INT,
    total_epochs    INT,
    checkpoint_path TEXT,
    params_yaml     TEXT,
    git_commit      VARCHAR(40),
    hostname        VARCHAR(255),
    gpu_model       VARCHAR(255),
    num_gpus        INT,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS epoch_metrics (
    id              BIGSERIAL PRIMARY KEY,
    run_id          UUID REFERENCES training_runs(run_id),
    epoch           INT NOT NULL,
    step            BIGINT,
    loss_total      FLOAT,
    loss_box        FLOAT,
    loss_cls        FLOAT,
    loss_dfl        FLOAT,
    loss_dist       FLOAT,
    loss_poly       FLOAT,
    ap              FLOAT,
    ap50            FLOAT,
    ap75            FLOAT,
    val_loss        FLOAT,
    val_ap          FLOAT,
    images_per_sec  FLOAT,
    gpu_util_pct    FLOAT,
    gpu_mem_gb      FLOAT,
    lr              FLOAT,
    recorded_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_epoch_metrics_run_epoch ON epoch_metrics(run_id, epoch);
CREATE INDEX IF NOT EXISTS idx_training_runs_experiment ON training_runs(experiment_name);
