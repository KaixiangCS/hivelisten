import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.config import load_config

RUNS_CSV = Path("reports/mlflow_runs.csv")
ARTIFACTS_DIR = Path("reports/mlflow_run_artifacts")
EXPORTED_ARTIFACTS = {"config.yaml", "data_validation.json"}


def prepare_export(runs):
    if runs.empty:
        raise ValueError("No MLflow runs were found. Run `make experiments` first.")
    if "run_id" not in runs.columns:
        raise ValueError("MLflow results do not contain run IDs.")

    frame = runs.copy()
    frame["run_name"] = frame.get("tags.mlflow.runName", "")
    fixed = ["run_id", "run_name", "status", "start_time", "end_time", "artifact_uri"]
    evidence_tags = [
        "tags.git_commit",
        "tags.git_dirty",
        "tags.dataset",
        "tags.dataset_record",
        "tags.labels_sha256",
    ]
    params = sorted(name for name in frame if name.startswith("params."))
    metrics = sorted(name for name in frame if name.startswith("metrics."))
    columns = [name for name in fixed + evidence_tags + params + metrics if name in frame.columns]
    return frame[columns].sort_values("start_time", na_position="last")


def export_selected_artifacts(client, run_id):
    """Copy small reproducibility artifacts from the local MLflow store into reports."""
    for artifact in client.list_artifacts(run_id):
        if artifact.is_dir:
            continue
        if Path(artifact.path).name not in EXPORTED_ARTIFACTS:
            continue
        local_path = Path(client.download_artifacts(run_id, artifact.path))
        destination = ARTIFACTS_DIR / run_id / Path(artifact.path).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, destination)


def main():
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    client = MlflowClient()
    experiment = client.get_experiment_by_name("hivelisten")
    if experiment is None:
        raise SystemExit("MLflow experiment 'hivelisten' not found. Run `make experiments` first.")

    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], max_results=1000)
    try:
        exported = prepare_export(runs)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    exported.to_csv(RUNS_CSV, index=False)
    for run_id in exported["run_id"]:
        export_selected_artifacts(client, run_id)

    print(f"Exported {len(exported)} MLflow runs to {RUNS_CSV}.")
    print(f"Copied run configs and validation reports to {ARTIFACTS_DIR} where available.")


if __name__ == "__main__":
    main()
