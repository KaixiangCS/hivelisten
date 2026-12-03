import numpy as np

from src.config import load_config
from src.features.pictures import make_picture
from src.monitoring.signals import measure, quality_flags

CFG = dict(load_config(), clip_seconds=2)


def make_sound(strength):
    return (strength * np.random.default_rng(0).normal(0, 1, 32000)).astype("float32")


def flags_for(sound):
    return quality_flags(measure(sound, make_picture(sound, CFG), CFG), CFG)


def test_normal_sound_has_no_flags():
    assert flags_for(make_sound(0.05)) == []


def test_silence_is_flagged_as_too_quiet():
    assert flags_for(np.zeros(32000, dtype="float32")) == ["too_quiet"]


def test_overdriven_sound_is_flagged_as_clipping():
    sound = np.clip(make_sound(5.0), -1, 1)
    assert "clipping" in flags_for(sound)