import librosa
import numpy as np

from src.config import load_config
from src.data.clips import build_clips
from src.data.manifest import build_manifest


def load_sound(path, start, cfg):
    sound, _ = librosa.load(path, sr=cfg["sample_rate"], mono=True, offset=start, duration=cfg["clip_seconds"])
    return librosa.util.fix_length(sound, size=cfg["clip_seconds"] * cfg["sample_rate"])


def add_noise(sound, rng, cfg):
    sound = sound * 10 ** (rng.uniform(-cfg["gain_db"], cfg["gain_db"]) / 20)
    noise = rng.normal(0, 1, len(sound)).astype("float32")
    low, high = cfg["noise_db"]
    noise = noise * np.sqrt((sound ** 2).mean()) * 10 ** (-rng.uniform(low, high) / 20)
    return sound + noise


def make_picture(sound, cfg):
    mel = librosa.feature.melspectrogram(y=sound, sr=cfg["sample_rate"], n_fft=cfg["n_fft"],
                                         hop_length=cfg["hop_length"], n_mels=cfg["n_mels"])
    return librosa.power_to_db(mel)


def make_pictures(clips, cfg, noisy=False):
    rng = np.random.default_rng(cfg["noise_seed"])
    pictures = []
    for _, c in clips.iterrows():
        sound = load_sound(c["path"], c["start"], cfg)
        if noisy:
            sound = add_noise(sound, rng, cfg)
        pictures.append(make_picture(sound, cfg))
    return np.array(pictures, dtype="float32")


if __name__ == "__main__":
    cfg = load_config()
    clips = build_clips(build_manifest(cfg), cfg)
    pictures = make_pictures(clips.iloc[:3], cfg)
    noisy = make_pictures(clips.iloc[:3], cfg, noisy=True)
    print(pictures.shape, noisy.shape)
    print(round(float(pictures.mean()), 2), round(float(noisy.mean()), 2))