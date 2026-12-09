import json

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from pipelines.reference import LIMIT_KEYS
from src.config import load_config
from src.models.cnn import build_cnn, combine
from src.serving import app as serving
from src.serving.predict import load_model, predict_file

SETTINGS = dict(load_config(), clip_seconds=2)


@pytest.fixture
def model_folder(tmp_path):
    pictures = np.random.default_rng(0).normal(-40, 10, (8, SETTINGS["mel_rows"], 63)).astype("float32")
    combine([build_cnn(pictures, 0, SETTINGS)]).save(tmp_path / "model.keras")
    (tmp_path / "model_info.json").write_text(json.dumps({"version": "test", "settings": SETTINGS}))
    return tmp_path


def write_sound(path, seconds, strength=0.05):
    sound = strength * np.random.default_rng(0).normal(0, 1, seconds * 16000)
    sf.write(path, sound, 16000)
    return path


def test_good_clip_gets_an_answer(model_folder, tmp_path):
    model, info = load_model(model_folder)
    result = predict_file(write_sound(tmp_path / "clip.wav", 3), model, info)
    assert result["prediction"] in ["queen absent", "queen present"]
    assert 0 <= result["score"] <= 1
    assert result["quality_flags"] == []
    assert result["model_version"] == "test"


def test_short_clip_is_rejected(model_folder, tmp_path):
    model, info = load_model(model_folder)
    with pytest.raises(ValueError, match="at least"):
        predict_file(write_sound(tmp_path / "short.wav", 1), model, info)


def test_file_that_is_not_audio_is_rejected(model_folder, tmp_path):
    model, info = load_model(model_folder)
    (tmp_path / "notes.wav").write_text("this is not audio")
    with pytest.raises(ValueError, match="could not be read"):
        predict_file(tmp_path / "notes.wav", model, info)


def test_silent_clip_is_flagged(model_folder, tmp_path):
    model, info = load_model(model_folder)
    result = predict_file(write_sound(tmp_path / "silent.wav", 3, strength=0), model, info)
    assert result["quality_flags"] == ["too_quiet"]


@pytest.fixture
def client(model_folder, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_FOLDER", str(model_folder))
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "requests.jsonl"))
    serving.loaded.clear()
    return TestClient(serving.app)


def last_log_row(tmp_path):
    return json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[-1])


def test_health_reports_the_model_version(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}


def test_upload_gets_an_answer_and_is_logged(client, tmp_path):
    path = write_sound(tmp_path / "clip.wav", 3)
    with path.open("rb") as f:
        response = client.post("/predict", files={"file": ("clip.wav", f, "audio/wav")})
    assert response.status_code == 200
    assert response.json()["prediction"] in ["queen absent", "queen present"]
    assert last_log_row(tmp_path)["status"] == "ok"


def test_bad_upload_gets_a_clear_error_and_is_logged(client, tmp_path):
    response = client.post("/predict", files={"file": ("notes.wav", b"this is not audio", "audio/wav")})
    assert response.status_code == 422
    assert "could not be read" in response.json()["detail"]
    assert last_log_row(tmp_path)["status"] == "rejected"

def test_monitoring_gives_a_report(client, model_folder, tmp_path):
    reference = {"level_db_mean": -30.0, "limits": {key: SETTINGS[key] for key in LIMIT_KEYS}}
    (model_folder / "reference.json").write_text(json.dumps(reference))
    path = write_sound(tmp_path / "clip.wav", 3)
    with path.open("rb") as f:
        client.post("/predict", files={"file": ("clip.wav", f, "audio/wav")})
    client.post("/predict", files={"file": ("notes.wav", b"this is not audio", "audio/wav")})
    report = client.get("/monitoring").json()
    assert report["requests"] == 2
    assert report["rejected_share"] == 0.5
    assert "rejected_share" in [alert["signal"] for alert in report["alerts"]]

def test_empty_upload_is_rejected(client, tmp_path):
    response = client.post("/predict", files={"file": ("empty.wav", b"", "audio/wav")})
    assert response.status_code == 422
    assert "empty" in response.json()["detail"]
    assert last_log_row(tmp_path)["status"] == "rejected"


def test_oversized_upload_is_rejected(client, tmp_path, monkeypatch):
    monkeypatch.setattr(serving, "MAX_UPLOAD_BYTES", 8)
    response = client.post("/predict", files={"file": ("large.wav", b"123456789", "audio/wav")})
    assert response.status_code == 413
    assert last_log_row(tmp_path)["status"] == "rejected"
