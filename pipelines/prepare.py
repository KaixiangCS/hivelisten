from pathlib import Path

import numpy as np

from src.config import load_config
from src.data.clips import build_clips, split_groups
from src.data.manifest import build_manifest
from src.data.validate import check_manifest, save_report
from src.features.pictures import make_pictures


def main():
    cfg = load_config()
    out = Path(cfg["processed_folder"])
    out.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(cfg)
    report = check_manifest(manifest, cfg)
    save_report(report)
    if not report["passed"]:
        raise SystemExit("Data check failed. See reports/data_validation.json")
    print("data check passed |", len(manifest), "recordings")

    clips = build_clips(manifest, cfg)
    manifest.to_csv(out / "manifest.csv", index=False)
    clips.to_csv(out / "clips.csv", index=False)
    print(len(clips), "clips")

    pictures = make_pictures(clips, cfg)
    np.save(out / "pictures.npy", pictures)
    print("pictures saved |", pictures.shape)

    for hive in sorted(clips["hive"].unique()):
        train, val, test = split_groups(clips, [hive], cfg)
        noisy = make_pictures(clips[train], cfg, noisy=True)
        np.save(out / f"noisy_{hive}.npy", noisy)
        print("noisy copies saved |", hive, noisy.shape)


if __name__ == "__main__":
    main()