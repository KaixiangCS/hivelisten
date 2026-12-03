import pandas as pd

from src.config import load_config
from src.data.manifest import build_manifest


def build_clips(manifest, cfg):
    manifest = manifest.dropna(subset=["label"])
    rows = []
    for _, r in manifest.iterrows():
        for i in range(int(r["seconds"] // cfg["clip_seconds"])):
            rows.append({"name": r["name"], "start": i * cfg["clip_seconds"], "label": r["label"],
                         "hive": r["hive"], "path": r["path"]})
    clips = pd.DataFrame(rows)
    clips["hour"] = clips["name"].str[-8:-6].astype(int)
    clips["y"] = (clips["label"] == "missing queen").astype(int)
    return clips


def split_groups(clips, train_hives, cfg):
    own = clips["hive"].isin(train_hives).to_numpy()
    late = (clips["hour"] >= cfg["val_start_hour"]).to_numpy()
    return own & ~late, own & late, ~own


if __name__ == "__main__":
    cfg = load_config()
    clips = build_clips(build_manifest(cfg), cfg)
    print(len(clips), "clips")
    for hives in [["Hive1"], ["Hive3"]]:
        train, val, test = split_groups(clips, hives, cfg)
        print("learn from", hives, "|", train.sum(), val.sum(), test.sum())