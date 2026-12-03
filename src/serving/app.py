import json
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from src.serving.predict import load_model, predict_file

app = FastAPI(title="HiveListen")
loaded = {}


def get_model():
    if not loaded:
        loaded["model"], loaded["info"] = load_model(os.environ.get("MODEL_FOLDER", "models/v1"))
    return loaded["model"], loaded["info"]


def write_log(row):
    path = Path(os.environ.get("LOG_FILE", "logs/requests.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


@app.get("/health")
def health():
    _, info = get_model()
    return {"status": "ok", "model_version": info["version"]}


@app.post("/predict")
def predict(file: UploadFile):
    model, info = get_model()
    start = time.time()
    row = {"time": datetime.now().isoformat(timespec="seconds"), "file": file.filename}
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "clip.wav").suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp.flush()
        try:
            result = predict_file(tmp.name, model, info)
        except ValueError as error:
            write_log({**row, "status": "rejected", "reason": str(error)})
            raise HTTPException(status_code=422, detail=str(error)) from None
    result["latency_ms"] = round((time.time() - start) * 1000)
    write_log({**row, "status": "ok", **result})
    return result