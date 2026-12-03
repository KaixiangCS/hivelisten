import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def summaries(pictures):
    rows = []
    for picture in pictures:
        m = librosa.feature.mfcc(S=picture, n_mfcc=20)
        rows.append(np.concatenate([m.mean(axis=1), m.std(axis=1)]))
    return np.array(rows)


def train_baseline(X_tr, y_tr):
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=0))
    return baseline.fit(summaries(X_tr), y_tr)


def predict_baseline(baseline, X):
    return baseline.predict_proba(summaries(X))[:, 1]