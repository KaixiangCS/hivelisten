from pathlib import Path

from streamlit.testing.v1 import AppTest

UI = str(Path(__file__).parent.parent / "src/serving/ui.py")


class FakeHealth:
    def raise_for_status(self):
        pass

    def json(self):
        return {"status": "ok", "model_version": "test"}


def test_page_says_so_when_the_backend_is_down(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")
    page = AppTest.from_file(UI, default_timeout=30).run()
    assert "not reachable" in page.error[0].value


def test_page_shows_the_answer_and_the_quality_flag(monkeypatch):
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: FakeHealth())
    page = AppTest.from_file(UI, default_timeout=30)
    page.session_state["answer"] = ("clip.wav", 200, {"prediction": "queen absent", "score": 0.99,
                                                      "quality_flags": ["too_quiet"]})
    page.run()
    assert "Queen absent" in page.warning[0].value
    assert "too quiet" in page.warning[1].value


def test_page_shows_the_error_for_a_refused_file(monkeypatch):
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: FakeHealth())
    page = AppTest.from_file(UI, default_timeout=30)
    page.session_state["answer"] = ("notes.txt", 422, {"detail": "This file could not be read as audio."})
    page.run()
    assert "could not be read" in page.error[0].value