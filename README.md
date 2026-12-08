# HiveListen

Queen-state recognition from beehive audio. Course project for DTI 6302, Machine Learning Operations.

Team: Kaixiang Zhang and Xinrui Du.

## 1. The problem

A beekeeper checks for the queen by opening the hive. That takes time and disturbs the colony. HiveListen takes a recording made inside a hive and says whether the queen seems to be present or absent. It is an inspection aid: it points to the hives that deserve a closer look. The beekeeper confirms the queen's state by inspection.

| | |
|---|---|
| Users | Beekeepers and apiary researchers |
| ML task | Binary classification |
| Unit of prediction | One 60 second clip of hive audio |
| Target | 1 = queen absent, 0 = queen present |
| Main metric | Macro-F1 on a hive the model has never heard |
| Second metric | Recall for queen absent (a missed queenless hive is the costly mistake) |
| Model target | Beat the simple baseline on the unseen hive in both directions, with recall of at least 0.85 |
| Service target | 95 of 100 answers in under 2 seconds |

## 2. Architecture

![Architecture: training and experiments on the left, an uploaded clip on the right](reports/figures/flow_detail.png)

The left side is training. The recordings are cut into 60 second clips, turned into pictures, and used for the experiments E0 to E5. The winner, E4, is trained on Hive 3 and saved. The right side is the app. An uploaded clip is checked, turned into a picture by the same code as in training, and sent to the saved model through `/predict`. Every request is logged, and `/monitoring` turns the log into a report with alerts.

Training runs offline from the command line. Serving is two containers: a FastAPI backend and a Streamlit upload page. The same file, `src/features/pictures.py`, turns sound into pictures for training and for serving, so the two cannot drift apart. GitHub Actions runs the style check and the tests on every push.

## 3. Setup

Needs Python 3.11 and `make`. Docker is only needed for section 8.

```
make setup
```

This creates `.venv` and installs the pinned packages from `requirements.txt`.

## 4. Data

Dataset: NU-Hive, "Audio-Based identification of Beehive states: The dataset", Zenodo record 2667806, licence CC BY 4.0. Two hives, each recorded on one day with a queen and one day without.

```
make data
```

This downloads the four archives, the label file and the documentation (23.1 GB) into `data/raw`, checks every file against the MD5 checksum published by Zenodo, and unpacks the audio into `data/audio` with `bsdtar`. It is safe to run again: finished files are skipped.

What the audit found:

- 576 recordings of about 10 minutes, 144 per hive-day.
- 573 have a label. Three recordings of Hive 1 (31 May 2018) have none and are dropped.
- Hive 1 is recorded at 32,000 samples per second and Hive 3 at 44,100, both in stereo. Everything is converted to one channel at 16,000.
- The classes are balanced: about half of each hive is "missing queen".

## 5. The training pipeline

```
make prepare
```

About 6 minutes. It lists the recordings, runs the data checks, cuts 60 second clips, makes the pictures and saves them in `data/processed`.

- **Data checks.** Eight checks run before anything else: the expected columns and number types, no duplicate recordings, only the two known labels, at most 2% unlabeled, sample rate not below ours, every recording long enough for one clip, and both labels between 40% and 60% in every hive. The result is saved in `reports/data_validation.json`. If a check fails, the pipeline stops.
- **Clips.** Each recording is cut into whole 60 second clips. The leftover is dropped. This gives 5,134 clips.
- **Pictures.** Each clip becomes a log-Mel picture of 64 rows by 1,876 columns (`n_fft` 1024, `hop_length` 512).
- **Split and leakage.** The split is by hive. Train is one hive before 19:00, validation is the same hive from 19:00, and the test set is the other hive. All clips of one recording stay in one group, and a test enforces this. Hive names and file names are never model inputs.

Every setting is in `configs/config.yaml`. No number is typed in the code.

## 6. Experiments

```
make experiments
make mlflow
```

The first command runs the five experiments in both directions and records the settings, the scores and the settings file in MLflow. It takes about 2 hours on a laptop CPU. The second opens the MLflow page on port 5000.

Each CNN experiment trains 5 models with 5 random starts and averages their answers. Scores are macro-F1 on the hive the model did not learn from.

| Experiment | What changes | Test on Hive 3 | Test on Hive 1 |
|---|---|---|---|
| E0 baseline | MFCC summary and logistic regression | 0.627 | 0.376 |
| E1 CNN | Small CNN on the full picture | 0.524 | 0.386 |
| E2 noisy copies | E1 plus copies with volume change and hiss | 0.595 | 0.415 |
| E3 low pitches | E1 on the lowest 35 rows (below about 2,000 Hz) | 0.689 | 0.473 |
| E4 lower pitches, noisy copies | Lowest 21 rows (below about 1,000 Hz) plus noisy copies | 0.881 | 0.954 |

What we learned:

- On its own hive every model scores about 0.99 to 1.0, so validation cannot separate them. The unseen hive is the real test.
- A plain CNN loses to the baseline on an unseen hive. It learns what one recording day sounds like, not what a missing queen sounds like.
- The two hives differ in loudness and in the high pitches. Removing the pitches above about 1,000 Hz and training with noisy copies made the model carry over.
- A smaller CNN with batch normalisation (E5, in the notebook only) scored 0.885 and 0.866 and was not steadier, so it was not chosen.

**The shipped model** is the E4 recipe, trained on Hive 3. Hive 1 is kept completely untouched and plays the role of a new hive in the field.

```
make train
make reference
```

`make train` takes about 5 minutes. It saves `models/v1/model.keras`, which holds the 5 CNNs combined into one model, and `models/v1/model_info.json` with the version, the git commit, the scores and the picture settings. `make reference` saves what normal input looks like, and the alert limits, in `models/v1/reference.json`.

On the unseen Hive 1 the shipped model has a macro-F1 of 0.954 and a recall of 0.968. The other direction gave 0.881, so a new hive should be expected around that range, not at 0.954.

The pipeline gives exactly the same numbers as the exploration notebook, for all five experiments in both directions.

## 7. The service

```
make serve
make ui
```

The backend runs on port 8000 and the upload page on port 8501. FastAPI also makes its own page at `http://127.0.0.1:8000/docs`.

| Address | What it does |
|---|---|
| `GET /health` | Says the service is up and which model version it runs |
| `POST /predict` | Takes one audio file and returns the answer |
| `GET /monitoring` | Returns the monitoring report for the recent requests |

**Input.** One audio file (wav, flac, ogg or mp3) of at least 60 seconds. The first 60 seconds are used.

**Example request and answer.**

```
curl -F "file=@data/audio/Hive1_31_05_2018/Hive1 31_05_2018_NO_QueenBee____00_00_00.wav" http://127.0.0.1:8000/predict
```

```json
{"prediction": "queen absent", "score": 0.9937, "quality_flags": [], "level_db": -31.85,
 "clipped_share": 0.0, "model_version": "v1", "latency_ms": 66}
```

`score` is the model's score for "queen absent". The line is at 0.5. `quality_flags` can hold `too_quiet` or `clipping`. A flagged clip still gets an answer, with a warning that it may not be reliable.

**Invalid input.** A file that is not audio, or a recording under 60 seconds, is refused with code 422 and a clear message:

```json
{"detail": "This file could not be read as audio."}
```

**Same preprocessing as training.** The service reads its picture settings from `models/v1/model_info.json`, the file saved with the model, and calls the same functions as the training pipeline. For the same clip, the service and the pipeline give the same score.

## 8. Docker

```
make docker
```

This builds one image and starts two containers: `api` on port 8000 and `ui` on port 8501. The model is inside the image, so no data and no training are needed to run the app. The request log is kept in the local `logs` folder. No secrets are used anywhere in this project.

## 9. Monitoring

Every request is logged in `logs/requests.jsonl`: the time, the file name, the answer, the score, the two sound measurements, the flags and how long it took. Refused files are logged too. The audio itself is never stored.

There are two levels.

**At every upload.** Bad files are refused. Nearly silent or clipped recordings are flagged.

**In the report, over the last 40 requests.** `GET /monitoring` compares the recent requests with the reference saved at training time.

| Signal | About | Alert when | What to do |
|---|---|---|---|
| Refused files | Input | over 10% | Check what is uploaded and the recorder's file format |
| Silent or clipped | Input | over 10% | Check the microphone, ask for new recordings |
| Loudness against the training hive | Input | more than 6 dB away | Check the recorder gain, do not trust the answers until fixed |
| Slow answers (95th percentile) | Service | over 2,000 ms | Check the load on the server |
| Share of "queen absent" answers | Model | shown only | Judge against what is known about the hives |
| Uncertain scores (0.3 to 0.7) | Model | over 20% | Compare with inspections, plan a retrain |
| Recall, once true labels arrive | Model | under 0.85 | Roll back or retrain |

The 6 dB limit matches the training: the noisy copies covered volume changes of up to 6 dB.

**When labels are late.** In real use the truth only arrives when the beekeeper opens the hive. Until then, loudness, uncertain scores and the share of "queen absent" answers can still be watched. Recall is added when labels arrive.

**The staged problem.**

```
make simulate
make incident
```

Both send the same 42 recordings from the unseen Hive 1 to the running service. `make incident` sends them 12 dB louder, as if the recorder gain had been turned up. The two reports are saved in `reports/`.

| | Normal | 12 dB louder |
|---|---|---|
| Loudness against normal | 1.98 dB | 13.98 dB (alert) |
| Uncertain scores | 0.10 | 0.25 (alert) |
| Share of "queen absent" answers | 0.50 | 0.25 |
| Recall | 1.00 | 0.53 (alert) |
| Refused, flagged | 0, 0 | 0, 0 |

The service answered every file without an error, but it missed about half of the hives without a queen. The loudness and uncertainty alerts fire without any labels. The recall alert confirms the damage once the labels are known.

## 10. Tests and CI

```
make test
make lint
```

33 tests. They use made-up sound and a tiny model, so they need no dataset. They cover the data checks, the clip cutting and the leakage rule, the picture code, the CNN and the combined model, the predict function with its invalid inputs, the web service, the upload page, the monitoring report, and one end-to-end test that runs the real pipeline from audio files to a saved model.

`.github/workflows/ci.yml` runs `make lint` (ruff) and `make test` (pytest) on every push.

## 11. Versioning

- **Code and settings:** git. All settings are in `configs/config.yaml`.
- **Data:** the Zenodo record number and the MD5 checksums in `scripts/download_data.sh`. The prepared data is rebuilt from the raw data by `make prepare`.
- **Model:** the version in the settings (`model_version`), the folder `models/v1`, and `model_info.json`, which records the git commit, the training hive, the scores and the picture settings.
- **Experiments:** MLflow records the settings, the scores and a copy of the settings file for every run.
- **Seeds:** the random starts and the noise seed are fixed in the settings. Results were identical between the notebook and the pipeline on the same machine. Other hardware or package versions may change them slightly.

## 12. Limitations

- Two hives only. This cannot show that the model works on hives in general.
- Within a hive, the queen state is the same as the recording day. A model can learn the day, not the queen. Testing on the other hive reduces this risk but does not remove it.
- The design (which pitches to keep, noisy copies) was chosen by looking at the unseen hive scores, so those scores are optimistic. Validation could not choose, because every model scores about 1.0 on its own hive.
- The model still depends on loudness. It was trained for volume changes of up to 6 dB, and at 12 dB it misses about half of the queenless hives.
- No field validation with beekeepers has been done.

The project report discusses these in detail.

## 13. Credits

**Dataset.** Ines Nolasco, Alessandro Terenzi, Stefania Cecchi, Simone Orcioni, Helen L. Bear and Emmanouil Benetos. "Audio-Based identification of Beehive states: The dataset". Zenodo, 2019. DOI 10.5281/zenodo.2667806. Licence CC BY 4.0.

**AI assistance.** An AI assistant (Claude) was used to help me pop up idea when trying to optimize the model to perform better than the baseline. It also helped to make the tests, some debuggings and refine the code style and review my code since my code cant pass the linter.

**Libraries.** TensorFlow and Keras, librosa, scikit-learn, MLflow, FastAPI, Streamlit, pytest and ruff.
