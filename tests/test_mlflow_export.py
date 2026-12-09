import mlflow
import pandas as pd
import pytest

from scripts import export_mlflow
from scripts.export_mlflow import prepare_export


def test_export_keeps_run_identity_parameters_metrics_and_dataset_tags():
    runs = pd.DataFrame([{
        "run_id": "abc123",
        "status": "FINISHED",
        "start_time": 2,
        "end_time": 3,
        "artifact_uri": "file:///tmp/mlruns/abc123",
        "tags.mlflow.runName": "e0_baseline",
        "tags.dataset": "NU-Hive",
        "tags.git_commit": "deadbeef",
        "params.model": "baseline",
        "metrics.test_on_Hive1_macro_f1": 0.8,
    }])

    exported = prepare_export(runs)

    assert exported.loc[0, "run_id"] == "abc123"
    assert exported.loc[0, "run_name"] == "e0_baseline"
    assert exported.loc[0, "params.model"] == "baseline"
    assert exported.loc[0, "metrics.test_on_Hive1_macro_f1"] == 0.8
    assert exported.loc[0, "tags.dataset"] == "NU-Hive"


def test_export_explains_when_no_runs_exist():
    with pytest.raises(ValueError, match="make experiments"):
        prepare_export(pd.DataFrame())


def test_export_writes_a_real_local_mlflow_run_and_its_config(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    monkeypatch.setattr(export_mlflow, "load_config", lambda: {"mlflow_uri": tracking_uri})
    monkeypatch.setattr(export_mlflow, "RUNS_CSV", tmp_path / "reports/mlflow_runs.csv")
    monkeypatch.setattr(export_mlflow, "ARTIFACTS_DIR", tmp_path / "reports/mlflow_run_artifacts")
    monkeypatch.chdir(tmp_path)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("hivelisten")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model: baseline\n")
    with mlflow.start_run(run_name="export-smoke") as run:
        mlflow.log_param("model", "baseline")
        mlflow.log_metric("test_macro_f1", 0.75)
        mlflow.log_artifact(str(config_path))
        run_id = run.info.run_id

    export_mlflow.main()

    result = pd.read_csv(export_mlflow.RUNS_CSV)
    assert result.loc[0, "run_id"] == run_id
    assert result.loc[0, "run_name"] == "export-smoke"
    exported_config = export_mlflow.ARTIFACTS_DIR / run_id / "config.yaml"
    assert exported_config.read_text() == "model: baseline\n"
