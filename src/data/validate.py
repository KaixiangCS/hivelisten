import json
from pathlib import Path

from pandas.api.types import is_integer_dtype

from src.config import load_config
from src.data.manifest import build_manifest

COLUMNS = ["name", "folder", "hive", "sample_rate", "channels", "seconds", "path", "label"]


def check_manifest(manifest, cfg):
    missing = [c for c in COLUMNS if c not in manifest.columns]
    if missing:
        return {"checks": {"all columns are there": False}, "missing_columns": missing, "passed": False}

    labeled = manifest.dropna(subset=["label"])
    share = labeled.groupby("hive")["label"].apply(lambda s: (s == "missing queen").mean())
    low, high = cfg["class_share_range"]
    checks = {
        "all columns are there": True,
        "sample rate, channels and seconds are whole numbers":
            all(is_integer_dtype(manifest[c]) for c in ["sample_rate", "channels", "seconds"]),
        "no recording appears twice": manifest["name"].is_unique,
        "labels are only active or missing queen": set(labeled["label"]) <= {"active", "missing queen"},
        "few recordings have no label": manifest["label"].isna().mean() <= cfg["max_no_label_share"],
        "sample rate is not below ours": (manifest["sample_rate"] >= cfg["sample_rate"]).all(),
        "every recording is long enough for one clip": (manifest["seconds"] >= cfg["clip_seconds"]).all(),
        "both labels are balanced in every hive": share.between(low, high).all(),
    }
    checks = {name: bool(ok) for name, ok in checks.items()}
    return {
        "recordings": len(manifest),
        "without_label": manifest.loc[manifest["label"].isna(), "name"].tolist(),
        "checks": checks,
        "passed": all(checks.values()),
    }


def save_report(report, path="reports/data_validation.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    cfg = load_config()
    report = check_manifest(build_manifest(cfg), cfg)
    save_report(report)
    for name, ok in report["checks"].items():
        print("PASS" if ok else "FAIL", "|", name)
    print("without label:", report["without_label"])
    print("passed:", report["passed"])