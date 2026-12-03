import json
from pathlib import Path

import soundfile as sf
from tensorflow import keras

from src.features.pictures import load_sound, make_picture
from src.monitoring.signals import measure, quality_flags


def load_model(folder):
    folder = Path(folder)
    info = json.loads((folder / "model_info.json").read_text())
    model = keras.models.load_model(folder / "model.keras", compile=False)
    return model, info


def predict_file(path, model, info):
    cfg = info["settings"]
    try:
        seconds = sf.info(str(path)).duration
    except RuntimeError:
        raise ValueError("This file could not be read as audio.") from None
    if seconds < cfg["clip_seconds"]:
        raise ValueError(f"The recording is {seconds:.0f} seconds long. It must be at least {cfg['clip_seconds']}.")

    sound = load_sound(path, 0, cfg)
    picture = make_picture(sound, cfg)
    signals = measure(sound, picture, cfg)
    score = float(model.predict(picture[None, : cfg["mel_rows"], :], verbose=0)[0, 0])
    return {
        "prediction": "queen absent" if score >= cfg["threshold"] else "queen present",
        "score": round(score, 4),
        "quality_flags": quality_flags(signals, cfg),
        "level_db": signals["level_db"],
        "clipped_share": signals["clipped_share"],
        "model_version": info["version"],
    }


if __name__ == "__main__":
    import sys

    model, info = load_model("models/v1")
    print(predict_file(sys.argv[1], model, info))