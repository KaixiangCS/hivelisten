import numpy as np

from src.config import load_config
from src.models.cnn import build_cnn, combine
from src.models.train import score

CFG = load_config()


def make_pictures(n=8, seed=0):
    return np.random.default_rng(seed).normal(-40, 10, (n, 21, 64)).astype("float32")


def test_cnn_gives_one_number_between_0_and_1():
    pictures = make_pictures()
    answer = build_cnn(pictures, 0, CFG).predict(pictures, verbose=0)
    assert answer.shape == (8, 1)
    assert ((answer >= 0) & (answer <= 1)).all()


def test_combined_model_is_the_average_of_its_models():
    pictures = make_pictures()
    models = [build_cnn(pictures, seed, CFG) for seed in [0, 1]]
    each = [m.predict(pictures, verbose=0) for m in models]
    together = combine(models).predict(pictures, verbose=0)
    assert np.allclose(together, np.mean(each, axis=0), atol=1e-6)


def test_score_uses_the_threshold():
    y = np.array([0, 0, 1, 1])
    assert score(y, np.array([0.1, 0.4, 0.6, 0.9]), CFG) == {"macro_f1": 1.0, "recall": 1.0}
    assert score(y, np.array([0.1, 0.4, 0.4, 0.9]), CFG)["recall"] == 0.5