from src.monitoring.report import build_report

REFERENCE = {
    "level_db_mean": -30.0,
    "limits": {"monitor_window": 40, "uncertain_band": [0.3, 0.7], "max_rejected_share": 0.1,
               "max_error_share": 0.05,
               "max_flagged_share": 0.1, "max_latency_p95_ms": 2000, "max_level_shift_db": 6,
               "max_uncertain_share": 0.2, "min_recall": 0.85},
}


def ok_row(score, level_db=-30.0, file="clip.wav"):
    return {"status": "ok", "file": file, "score": score, "level_db": level_db, "latency_ms": 50,
            "quality_flags": [], "prediction": "queen absent" if score >= 0.5 else "queen present"}


def signals(report):
    return [alert["signal"] for alert in report["alerts"]]


def test_normal_requests_raise_no_alert():
    rows = [ok_row(0.05), ok_row(0.95)] * 10
    report = build_report(rows, REFERENCE)
    assert report["alerts"] == []
    assert report["absent_share"] == 0.5


def test_loud_recordings_raise_the_level_alert():
    rows = [ok_row(0.05, level_db=-16.0), ok_row(0.95, level_db=-16.0)] * 10
    assert signals(build_report(rows, REFERENCE)) == ["level_shift_db"]


def test_many_refused_files_raise_an_alert():
    rows = [ok_row(0.05)] * 8 + [{"status": "rejected", "file": "notes.txt"}] * 2
    assert signals(build_report(rows, REFERENCE)) == ["rejected_share"]


def test_only_the_recent_requests_count():
    old = [ok_row(0.05, level_db=-10.0)] * 50
    recent = [ok_row(0.05)] * 40
    assert build_report(old + recent, REFERENCE)["alerts"] == []


def test_labels_give_recall_and_its_alert():
    rows = [ok_row(0.9, file="a.wav"), ok_row(0.1, file="b.wav"), ok_row(0.1, file="c.wav")]
    labels = {"a": "missing queen", "b": "missing queen", "c": "active"}
    report = build_report(rows, REFERENCE, labels)
    assert report["recall"] == 0.5
    assert "recall" in signals(report)

def test_service_errors_are_distinct_from_rejected_uploads():
    rows = [ok_row(0.05), {'status': 'error'}, {'status': 'rejected'}]
    report = build_report(rows, REFERENCE)
    assert report['error_share'] == 0.333
    assert report['rejected_share'] == 0.333


def test_high_service_error_share_raises_an_actionable_alert():
    rows = [ok_row(0.05)] * 18 + [{'status': 'error'}] * 2
    report = build_report(rows, REFERENCE)
    alert = next(item for item in report['alerts'] if item['signal'] == 'error_share')
    assert alert['value'] == 0.1
    assert alert['limit'] == 0.05
    assert 'server logs' in alert['action']
