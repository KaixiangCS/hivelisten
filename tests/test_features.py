import numpy as np
import soundfile as sf

from src.config import load_config
from src.features.pictures import add_noise, load_sound, make_picture

CFG = dict(load_config(), clip_seconds=2)
N = CFG["clip_seconds"] * CFG["sample_rate"]


def make_sound(seconds=2, rate=16000, seed=0):
    return (0.1 * np.random.default_rng(seed).normal(0, 1, seconds * rate)).astype("float32")


def test_load_sound_gives_one_channel_at_our_rate(tmp_path):
    stereo = np.stack([make_sound(3, 44100), make_sound(3, 44100, seed=1)], axis=1)
    sf.write(tmp_path / "clip.wav", stereo, 44100)
    sound = load_sound(tmp_path / "clip.wav", 0, CFG)
    assert sound.shape == (N,)


def test_short_sound_is_filled_to_full_length(tmp_path):
    sf.write(tmp_path / "short.wav", make_sound(1), 16000)
    sound = load_sound(tmp_path / "short.wav", 0, CFG)
    assert sound.shape == (N,)
    assert (sound[16000:] == 0).all()


def test_picture_has_the_expected_shape():
    picture = make_picture(make_sound(), CFG)
    assert picture.shape == (CFG["n_mels"], 1 + N // CFG["hop_length"])
    assert np.isfinite(picture).all()


def test_louder_sound_shifts_every_cell_equally():
    sound = make_sound()
    difference = make_picture(sound * 2, CFG) - make_picture(sound, CFG)
    assert np.allclose(difference, 6.02, atol=0.01)


def test_noise_is_the_same_for_the_same_seed():
    sound = make_sound()
    first = add_noise(sound, np.random.default_rng(0), CFG)
    second = add_noise(sound, np.random.default_rng(0), CFG)
    assert np.array_equal(first, second)
    assert first.shape == sound.shape
    assert not np.array_equal(first, sound)