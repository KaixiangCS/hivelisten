import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import soundfile as sf

from src.config import load_config
from src.features.pictures import load_sound

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def main(gain_db):
    cfg = load_config()
    clips = pd.read_csv(cfg["processed_folder"] + "/clips.csv")
    unseen = clips[~clips["hive"].isin(cfg["train_hives"]) & (clips["start"] == 0)]
    picked = pd.concat([unseen[unseen["label"] == label].iloc[::7] for label in ["active", "missing queen"]])
    picked = picked.sample(frac=1, random_state=0)

    for _, c in picked.iterrows():
        sound = load_sound(c["path"], 0, cfg) * 10 ** (gain_db / 20)
        buffer = io.BytesIO()
        sf.write(buffer, sound, cfg["sample_rate"], format="WAV", subtype="FLOAT")
        files = {"file": (c["name"] + ".wav", buffer.getvalue())}
        answer = requests.post(API_URL + "/predict", files=files, timeout=120).json()
        print(c["label"].ljust(14), "->", answer["prediction"], answer["score"])

    report = requests.get(API_URL + "/monitoring", timeout=60).json()
    name = "normal" if gain_db == 0 else "incident"
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/monitoring_{name}.json").write_text(json.dumps(report, indent=2))
    print("alerts:", [alert["signal"] for alert in report["alerts"]])


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0)