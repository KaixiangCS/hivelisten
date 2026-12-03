from pathlib import Path

import pandas as pd
import soundfile as sf

from src.config import load_config


def build_manifest(cfg):
    rows = []
    for f in sorted(Path(cfg["audio_folder"]).rglob("*.wav")):
        info = sf.info(str(f))
        rows.append({
            "name": f.stem,
            "folder": f.parent.name,
            "hive": f.parent.name[:5],
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "seconds": round(info.frames / info.samplerate),
            "path": str(f),
        })
    audio = pd.DataFrame(rows)
    labels = pd.read_csv(cfg["labels_file"])
    manifest = audio.merge(labels, left_on="name", right_on="sample_name", how="left")
    return manifest.drop(columns="sample_name")


if __name__ == "__main__":
    manifest = build_manifest(load_config())
    print(len(manifest), "recordings")
    print(manifest.groupby(["folder", "label"], dropna=False).size())