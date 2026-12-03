import json
import subprocess
from datetime import datetime
from pathlib import Path

import mlflow

from src.config import load_config
from src.models.cnn import combine
from src.models.train import load_data, score, train_models

FEATURE_KEYS = ["sample_rate", "clip_seconds", "n_fft", "hop_length", "n_mels", "mel_rows", "threshold",
                "min_level_db", "max_clipped_share"]

def main():
    cfg = load_config()
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_data(cfg, cfg["train_hives"], cfg["mel_rows"], cfg["noisy_copies"])
    model = combine(train_models(X_tr, y_tr, X_va, y_va, cfg))

    val = score(y_va, model.predict(X_va, verbose=0).ravel(), cfg)
    test = score(y_te, model.predict(X_te, verbose=0).ravel(), cfg)
    print("own hive (val):", val)
    print("unseen hive (test):", test)

    folder = Path(cfg["model_folder"]) / cfg["model_version"]
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "model.keras")
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    commit = git.stdout.strip()
    info = {
        "version": cfg["model_version"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "train_hives": cfg["train_hives"],
        "val": val,
        "test": test,
        "settings": {k: cfg[k] for k in FEATURE_KEYS},
    }
    (folder / "model_info.json").write_text(json.dumps(info, indent=2))

    mlflow.set_tracking_uri(cfg["mlflow_uri"])
    mlflow.set_experiment("hivelisten")
    with mlflow.start_run(run_name="shipped_model_" + cfg["model_version"]):
        mlflow.log_params(info["settings"])
        mlflow.log_params({"train_hives": cfg["train_hives"], "noisy_copies": cfg["noisy_copies"], "seeds": cfg["seeds"]})
        mlflow.log_metrics({"val_macro_f1": val["macro_f1"], "test_macro_f1": test["macro_f1"],
                            "test_recall": test["recall"]})
        mlflow.log_artifacts(str(folder))
    print("saved:", folder)


if __name__ == "__main__":
    main()