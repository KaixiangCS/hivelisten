import numpy as np


def measure(sound, picture, cfg):
    return {
        "level_db": round(float(picture[: cfg["mel_rows"]].mean()), 2),
        "clipped_share": round(float((np.abs(sound) >= 0.99).mean()), 4),
    }


def quality_flags(signals, cfg):
    flags = []
    if signals["level_db"] < cfg["min_level_db"]:
        flags.append("too_quiet")
    if signals["clipped_share"] > cfg["max_clipped_share"]:
        flags.append("clipping")
    return flags