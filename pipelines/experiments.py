import hashlib
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np

from src.config import load_config
from src.models.baseline import predict_baseline, train_baseline
from src.models.train import load_data, predict_each, score, train_models


def run_direction(cfg, recipe, train_hives):
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_data(cfg, train_hives, recipe["mel_rows"], recipe["noisy_copies"])
    if recipe["model"] == "baseline":
        baseline = train_baseline(X_tr, y_tr)
        val_each = [predict_baseline(baseline, X_va)]
        test_each = [predict_baseline(baseline, X_te)]
    else:
        models = train_models(X_tr, y_tr, X_va, y_va, cfg)
        val_each = predict_each(models, X_va)
        test_each = predict_each(models, X_te)
    alone = [score(y_te, answer, cfg)["macro_f1"] for answer in test_each]
    test = score(y_te, np.mean(test_each, axis=0), cfg)
    val = score(y_va, np.mean(val_each, axis=0), cfg)
    return {"macro_f1": test["macro_f1"], "recall": test["recall"], "val_macro_f1": val["macro_f1"],
            "lowest_run": min(alone), "highest_run": max(alone)}


def main(names):
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment("hivelisten")
    labels_path = Path(cfg["labels_file"])
    labels_sha256 = hashlib.sha256(labels_path.read_bytes()).hexdigest() if labels_path.exists() else "unavailable"
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        git_commit, git_dirty = "unavailable", "unavailable"
    for name in names or cfg["experiments"]:
        recipe = cfg["experiments"][name]
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params(recipe)
            mlflow.log_params({k: cfg[k] for k in ["seeds", "epochs", "batch_size", "patience", "learning_rate"]})
            mlflow.set_tags({
                "dataset": "NU-Hive",
                "dataset_record": "Zenodo 2667806",
                "labels_sha256": labels_sha256,
                "git_commit": git_commit,
                "git_dirty": str(git_dirty).lower(),
            })
            mlflow.log_artifact("configs/config.yaml")
            if Path("reports/data_validation.json").exists():
                mlflow.log_artifact("reports/data_validation.json")
            for direction, train_hives in cfg["directions"].items():
                result = run_direction(cfg, recipe, train_hives)
                mlflow.log_metrics({direction + "_" + k: v for k, v in result.items()})
                print(name, "|", direction, "|", result)
        print(f"MLflow run: {name} | run_id={run.info.run_id} | git_commit={git_commit} | git_dirty={git_dirty}")


if __name__ == "__main__":
    main(sys.argv[1:])
