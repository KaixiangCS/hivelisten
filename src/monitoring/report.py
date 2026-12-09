from pathlib import Path

import numpy as np

RULES = [
    ("rejected_share", "max_rejected_share",
     "Many files are refused. Check what is being uploaded and the recorder's file format."),
    ("error_share", "max_error_share",
     "Many requests failed. Check model availability, server logs, and deployment health."),
    ("flagged_share", "max_flagged_share",
     "Many recordings are silent or clipped. Check the microphone and ask for new recordings."),
    ("latency_p95_ms", "max_latency_p95_ms",
     "Answers are slow. Check the load on the server."),
    ("level_shift_db", "max_level_shift_db",
     "Loudness is far from the training recordings. Check the recorder gain. Do not trust the answers until fixed."),
    ("uncertain_share", "max_uncertain_share",
     "Many scores are close to the line. Compare with hive inspections and plan a retrain."),
]


def build_report(rows, reference, labels=None):
    limits = reference["limits"]
    rows = rows[-limits["monitor_window"]:]
    ok = [r for r in rows if r["status"] == "ok"]
    report = {"requests": len(rows), "answered": len(ok), "alerts": []}
    if rows:
        report["rejected_share"] = round(sum(r["status"] == "rejected" for r in rows) / len(rows), 3)
        report["error_share"] = round(sum(r["status"] == "error" for r in rows) / len(rows), 3)
    if ok:
        scores = np.array([r["score"] for r in ok])
        low, high = limits["uncertain_band"]
        report["flagged_share"] = round(float(np.mean([bool(r["quality_flags"]) for r in ok])), 3)
        report["latency_p95_ms"] = round(float(np.percentile([r["latency_ms"] for r in ok], 95)))
        report["level_shift_db"] = round(float(np.mean([r["level_db"] for r in ok]) - reference["level_db_mean"]), 2)
        report["absent_share"] = round(float(np.mean([r["prediction"] == "queen absent" for r in ok])), 3)
        report["uncertain_share"] = round(float(((scores > low) & (scores < high)).mean()), 3)

    for signal, limit, action in RULES:
        if signal in report and abs(report[signal]) > limits[limit]:
            report["alerts"].append({"signal": signal, "value": report[signal], "limit": limits[limit],
                                     "action": action})

    truly_absent = [r for r in ok if (labels or {}).get(Path(r["file"]).stem) == "missing queen"]
    if truly_absent:
        report["labeled_absent"] = len(truly_absent)
        report["recall"] = round(float(np.mean([r["prediction"] == "queen absent" for r in truly_absent])), 3)
        if report["recall"] < limits["min_recall"]:
            report["alerts"].append({"signal": "recall", "value": report["recall"], "limit": limits["min_recall"],
                                     "action": "The model misses hives without a queen. Roll back or retrain."})
    return report
