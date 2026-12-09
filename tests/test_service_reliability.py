import json

import pytest
from fastapi.testclient import TestClient

from src.serving import app as serving


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(serving, 'loaded', {})
    monkeypatch.setenv('LOG_FILE', str(tmp_path / 'requests.jsonl'))
    monkeypatch.setattr(serving, 'load_model', lambda folder: (object(), {'version': 'test'}))
    return TestClient(serving.app), tmp_path / 'requests.jsonl'


def fail(*args):
    raise RuntimeError('internal failure')


def test_readiness_failure(service, monkeypatch):
    client, _ = service
    monkeypatch.setattr(serving, 'load_model', fail)
    assert client.get('/health').status_code == 503


def test_prediction_failure_is_logged(service, monkeypatch):
    client, log = service
    monkeypatch.setattr(serving, 'predict_file', fail)
    response = client.post('/predict', files={'file': ('clip.wav', b'audio')})
    assert response.status_code == 500
    assert 'internal failure' not in response.text
    assert json.loads(log.read_text())['status'] == 'error'


def test_upload_limits(service, monkeypatch):
    client, log = service
    monkeypatch.setattr(serving, 'MAX_UPLOAD_BYTES', 4)
    assert client.post('/predict', files={'file': ('empty.wav', b'')}).status_code == 422
    assert client.post('/predict', files={'file': ('large.wav', b'12345')}).status_code == 413
    assert all(json.loads(line)['status'] == 'rejected' for line in log.read_text().splitlines())


def test_hive3_recording_size_is_within_upload_limit():
    # Reported Hive 3 archive/audio file is 104,857,644 bytes (100 MiB + 44 bytes).
    assert 104_857_644 <= serving.MAX_UPLOAD_BYTES


def test_mock_prediction_success(service, monkeypatch):
    client, log = service
    monkeypatch.setattr(serving, 'predict_file', lambda *args: {'prediction': 'queen present'})
    response = client.post('/predict', files={'file': ('clip.wav', b'audio')})
    assert response.status_code == 200
    assert response.json()['latency_ms'] >= 0
    assert json.loads(log.read_text())['status'] == 'ok'
