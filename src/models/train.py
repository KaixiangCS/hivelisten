import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from tensorflow import keras

from src.config import load_config
from src.data.clips import split_groups
from src.models.cnn import build_cnn


def load_data(cfg, train_hives, mel_rows, noisy_copies):
    folder = cfg["processed_folder"]
    clips = pd.read_csv(folder + "/clips.csv")
    y = clips["y"].to_numpy()
    X = np.load(folder + "/pictures.npy", mmap_mode="r")[:, :mel_rows, :]
    train, val, test = split_groups(clips, train_hives, cfg)
    X_tr, y_tr = X[train], y[train]
    if noisy_copies:
        copies = [np.load(f"{folder}/noisy_{hive}.npy", mmap_mode="r")[:, :mel_rows, :] for hive in train_hives]
        X_tr = np.concatenate([X_tr] + copies)
        y_tr = np.concatenate([y_tr, y_tr])
    return X_tr, y_tr, X[val], y[val], X[test], y[test]


def train_models(X_tr, y_tr, X_va, y_va, cfg):
    models = []
    for seed in cfg["seeds"]:
        cnn = build_cnn(X_tr, seed, cfg)
        stop = keras.callbacks.EarlyStopping(patience=cfg["patience"], restore_best_weights=True)
        hist = cnn.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=cfg["epochs"],
                       batch_size=cfg["batch_size"], verbose=0, callbacks=[stop])
        print("random start", seed, "| passes", len(hist.history["loss"]))
        models.append(cnn)
    return models


def predict_each(models, X):
    return [m.predict(X, verbose=0).ravel() for m in models]


def score(y_true, answer, cfg):
    guess = (answer >= cfg["threshold"]).astype(int)
    return {"macro_f1": round(f1_score(y_true, guess, average="macro"), 3),
            "recall": round(recall_score(y_true, guess), 3)}


if __name__ == "__main__":
    cfg = load_config()
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_data(cfg, ["Hive3"], cfg["mel_rows"], True)
    models = train_models(X_tr, y_tr, X_va, y_va, cfg)
    each = predict_each(models, X_te)
    print("each alone:", [score(y_te, a, cfg)["macro_f1"] for a in each])
    print("the 5 averaged:", score(y_te, np.mean(each, axis=0), cfg))