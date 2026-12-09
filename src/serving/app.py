import csv
import json
import logging
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile

from src.monitoring.report import build_report

logger = logging.getLogger(__name__)


def load_model(folder):
    from src.serving.predict import load_model as load
    return load(folder)


def predict_file(path, model, info):
    from src.serving.predict import predict_file as predict_audio
    return predict_audio(path, model, info)


app = FastAPI(title="HiveListen")
loaded = {}
model_lock = Lock()
log_lock = Lock()
# Allow recordings slightly larger than 100 MiB (including the 104,857,644-byte
# Hive 3 source file) while keeping a bounded upload size.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024


def get_model():
    with model_lock:
        if not loaded:
            loaded["model"], loaded["info"] = load_model(os.environ.get("MODEL_FOLDER", "models/v1"))
    return loaded["model"], loaded["info"]


def write_log(row):
    path = Path(os.environ.get("LOG_FILE", "logs/requests.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with log_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@app.get("/health")
def health():
    try:
        _, info = get_model()
    except Exception:
        logger.exception("Model readiness check failed")
        raise HTTPException(status_code=503, detail="Model is unavailable.") from None
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(file: UploadFile):
    start = time.perf_counter()
    row = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "file": file.filename or "upload"}
    try:
        with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "clip.wav").suffix) as tmp:
            total = 0
            while chunk := file.file.read(CHUNK_BYTES):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Recording exceeds the 200 MiB upload limit.")
                tmp.write(chunk)
            if total == 0:
                raise HTTPException(status_code=422, detail="The uploaded file is empty.")
            tmp.flush()
            try:
                model, info = get_model()
            except Exception:
                logger.exception("Model loading failed")
                raise HTTPException(status_code=503, detail="Model is unavailable.") from None
            result = predict_file(tmp.name, model, info)
    except ValueError as error:
        write_log({**row, "status": "rejected", "reason": str(error)})
        raise HTTPException(status_code=422, detail=str(error)) from None
    except HTTPException as error:
        write_log({**row, "status": "error" if error.status_code >= 500 else "rejected", "reason": error.detail})
        raise
    except Exception:
        logger.exception("Prediction failed")
        write_log({**row, "status": "error", "reason": "Prediction failed"})
        raise HTTPException(status_code=500, detail="Prediction failed. Please try again.") from None
    finally:
        file.file.close()
    result["latency_ms"] = round((time.perf_counter() - start) * 1000)
    write_log({**row, "status": "ok", **result})
    return result


@app.get("/monitoring")
def monitoring():
    folder = Path(os.environ.get("MODEL_FOLDER", "models/v1"))
    reference = json.loads((folder / "reference.json").read_text())
    log = Path(os.environ.get("LOG_FILE", "logs/requests.jsonl"))
    with log_lock:
        lines = log.read_text().splitlines() if log.exists() else []
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
            if isinstance(row, dict) and row.get("status") in {"ok", "rejected", "error"}:
                rows.append(row)
        except json.JSONDecodeError:
            logger.warning("Skipping malformed request log entry")
    labels = {}
    labels_file = Path(os.environ.get("LABELS_FILE", "data/raw/state_labels.csv"))
    if labels_file.exists():
        with labels_file.open() as f:
            labels = {row["sample_name"]: row["label"] for row in csv.DictReader(f)}
    report = build_report(rows, reference, labels)
    recent = [r for r in rows[-reference["limits"]["monitor_window"]:] if r["status"] == "ok"]
    report["recent_level_db"] = [r["level_db"] for r in recent]
    report["recent_score"] = [r["score"] for r in recent]
    report["reference"] = reference
    return report
