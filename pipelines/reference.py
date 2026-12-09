import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.models.train import load_data
from src.serving.predict import load_model

LIMIT_KEYS = ["monitor_window", "uncertain_band", "max_rejected_share", "max_error_share", "max_flagged_share", "max_latency_p95_ms",
              "max_level_shift_db", "max_uncertain_share", "min_recall"]


def main():
    cfg = load_config()
    folder = Path(cfg["model_folder"]) / cfg["model_version"]
    model, _ = load_model(folder)
    X_tr, _, X_va, _, _, _ = load_data(cfg, cfg["train_hives"], cfg["mel_rows"], False)
    levels = np.concatenate([X_tr, X_va]).mean(axis=(1, 2))
    scores = model.predict(X_va, verbose=0).ravel()
    low, high = cfg["uncertain_band"]
    reference = {
        "clips": len(levels),
        "level_db_mean": round(float(levels.mean()), 2),
        "level_db_std": round(float(levels.std()), 2),
        "absent_share": round(float((scores >= cfg["threshold"]).mean()), 3),
        "uncertain_share": round(float(((scores > low) & (scores < high)).mean()), 3),
        "limits": {k: cfg[k] for k in LIMIT_KEYS},
    }
    (folder / "reference.json").write_text(json.dumps(reference, indent=2))
    print(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main()
