import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tensorflow import keras

from pipelines import prepare, train

ROOT = Path(__file__).parent.parent
RECORDINGS = [
    ("Hive3_14_07_2017", "NO_QueenBee", "missing queen", ["08", "10", "20"]),
    ("Hive3_28_07_2017", "QueenBee", "active", ["08", "10", "20"]),
    ("Hive1_31_05_2018", "NO_QueenBee", "missing queen", ["08"]),
    ("Hive1_12_06_2018", "QueenBee", "active", ["08"]),
]


def test_pipeline_from_audio_to_saved_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    lines = ["sample_name,label"]
    for folder, state, label, hours in RECORDINGS:
        (tmp_path / "data/audio" / folder).mkdir(parents=True)
        for hour in hours:
            name = f"{folder[:5]} {folder[6:]}_{state}____{hour}_00_00"
            sound = 0.1 * rng.normal(0, 1, 4 * 16000)
            sf.write(tmp_path / "data/audio" / folder / (name + ".wav"), sound, 16000)
            lines.append(name + "," + label)
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/raw/state_labels.csv").write_text("\n".join(lines) + "\n")

    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    cfg.update(clip_seconds=2, seeds=[0, 1], epochs=1)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/config.yaml").write_text(yaml.safe_dump(cfg))

    monkeypatch.chdir(tmp_path)
    prepare.main()
    train.main()

    assert Path("reports/data_validation.json").exists()
    info = json.loads(Path("models/v1/model_info.json").read_text())
    assert info["version"] == "v1"
    assert info["settings"]["mel_rows"] == cfg["mel_rows"]
    model = keras.models.load_model("models/v1/model.keras")
    pictures = np.load("data/processed/pictures.npy")[:2, : cfg["mel_rows"], :]
    assert model.predict(pictures, verbose=0).shape == (2, 1)