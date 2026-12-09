# HiveListen: An End-to-End MLOps Project

**Course:** DTI 6302 – Machine Learning Operations

**Team:** Kaixiang Zhang and Xinrui Du

**Project:** Queen-state screening from beehive audio

## Executive summary

HiveListen is a prototype that analyzes a 60-second recording from inside a beehive and estimates whether the queen is present. The intended user is a beekeeper or apiary researcher deciding which colonies may need an inspection. The output is an inspection aid; it does not replace opening the hive or expert judgment.

The project implements a workflow from public audio data through validation, preprocessing, model comparison, artifact packaging, online inference, and monitoring. A logistic-regression MFCC baseline is compared with four CNN variants. The selected E4 recipe uses low-frequency log-Mel features and noisy training copies. A FastAPI service and Streamlit upload page expose the packaged model. Request-level checks, quality flags, health reporting, and an injected gain-shift scenario demonstrate operational safeguards.

The strongest result is not a claim of broad field accuracy. The public NU-Hive dataset contains only two hives. Cross-hive results helped select the final recipe, so they are exploratory and may be optimistic. A third, independent apiary is needed for an unbiased estimate of performance on a new hive.

## 1. Problem, users, and success criteria

Finding a queen by inspection takes beekeeper time and disturbs the colony. HiveListen tests whether audio can provide a low-effort screening signal that helps prioritize inspections. The supervised task is binary classification of one 60-second audio segment:

- **User:** Beekeepers and apiary researchers.
- **Target:** `missing queen` (positive class) versus `active` (queen present).
- **Prediction unit:** One 60-second clip derived from a longer hive recording.
- **Primary model metric:** Macro-F1, so performance on both classes contributes equally.
- **Risk-sensitive model metric:** Recall for queen-absent recordings, since a missed queenless colony could delay inspection.
- **Operational goal:** 95 of 100 responses under two seconds in the local service target.

The non-ML alternative is regular hive inspection. A simple ML reference is logistic regression on summarized MFCC features. Audio classification is a plausible screening tool because the target condition changes colony sound, but the available data is too limited to establish a reliable field product. The system therefore returns a preliminary signal and explicitly asks the beekeeper to confirm by inspection.

## 2. Data and quality controls

The project uses the [NU-Hive dataset on Zenodo](https://zenodo.org/records/2667806), released under CC BY 4.0. The dataset contains raw stereo audio from two hives and a separate state-label file. The README records the data source, label mapping, file checksums, and download/unpack commands. The source data is about 23.1 GB, so it is downloaded by script rather than committed to the repository.

The audit in `notebooks/01_data_audit.ipynb` and `reports/data_validation.json` reports 576 hive recordings, of which 573 have labels; three unlabeled recordings are excluded. The two hives use different sample rates (32 kHz and 44.1 kHz). Preprocessing converts audio to mono at 16 kHz before creating clips and features. The data validator checks the expected schema and types, duplicate recordings, known labels, missing-label share, sample rate, recording length, and per-hive class balance.

Each recording is split into whole 60-second clips; the final partial segment is dropped. The documented total is 5,134 clips. All clips from a source recording stay in the same group. Training and validation use different time blocks from the training hive; cross-hive evaluation holds out the other hive. Hive names and file names are not model inputs.

There is a material limitation: each hive's queen state is aligned with recording day, so hive, date, recorder, and environmental conditions may be confounded with the label. Grouping by hive reduces clip-level leakage, but two hives cannot establish generalization across apiaries. In addition, the cross-hive scores were examined when choosing the feature recipe. They are selection-exposed estimates rather than an untouched final test. This project reports that limitation instead of presenting the scores as guaranteed field performance.

## 3. Models, experiments, and selection

The baseline uses summarized MFCC features and logistic regression. The CNN receives a log-Mel representation built by the shared feature function in `src/features/pictures.py`. Each CNN experiment trains five random starts; predictions are averaged. Settings and seeds are parameterized in `configs/config.yaml`. MLflow records the experiment parameters and metrics.

| Experiment | Change | Macro-F1: train Hive 1, evaluate Hive 3 | Macro-F1: train Hive 3, evaluate Hive 1 |
|---|---|---:|---:|
| E0 | MFCC summary + logistic regression baseline | 0.627 | 0.376 |
| E1 | Small CNN on full log-Mel image | 0.524 | 0.386 |
| E2 | E1 with gain and hiss augmentation | 0.595 | 0.415 |
| E3 | CNN using 35 lowest-frequency rows | 0.689 | 0.473 |
| E4 | CNN using 21 lowest-frequency rows plus augmentation | 0.881 | 0.954 |

The E4 recipe was selected because it outperformed the baseline in both cross-hive directions in the reported experiments. The results suggest that higher-frequency information and recording-specific loudness may have obscured the useful signal, while gain/noise augmentation improved transfer between the two recorded hives. These are observations from this dataset, not causal findings about all colonies.

The shipped artifact is the E4 ensemble trained on Hive 3. The reported Hive 1 result is macro-F1 0.954 and queen-absent recall 0.968; the reverse-direction macro-F1 is 0.881. Since these results participated in design selection, the project treats them as exploratory. A future evaluation should lock the complete pipeline first and then test on a new hive collected with a different recorder or apiary.

## 4. Reproducible training and artifact lineage

The project separates exploration from the command-line training path. A new user can install the pinned Python 3.11 dependencies, download data, validate and prepare it, run experiments, and train the packaged model with the commands in the README and Makefile. The main commands are `make setup`, `make data`, `make prepare`, `make experiments`, `make train`, `make reference`, `make test`, and `make lint`.

The preprocessing function is shared between training and serving. Model metadata under `models/v1/model_info.json` records the version, training hive, scores, and feature settings. `models/v1/reference.json` stores the training reference statistics and monitoring thresholds. The configuration file records feature settings, split rules, experiment variants, random seeds, and alert limits. The data itself is reproducible from the Zenodo record and published MD5 values; prepared files can be rebuilt from the downloaded raw data.

The notebook is used for auditing and exploration, not as the only way to train the model. `pipelines/prepare.py`, `pipelines/experiments.py`, `pipelines/train.py`, and `pipelines/reference.py` provide repeatable command-line steps. This keeps the core workflow executable without relying on a manually ordered sequence of notebook cells. Each MLflow run records its recipe/training parameters, both cross-hive metric sets, dataset record and label-file SHA-256, Git commit/working-tree state, the configuration file, and (when available) the data-validation report. Run IDs are printed at completion.

The local MLflow database is excluded from Git. After the full experiment run, `make export-experiments` exports actual run IDs, parameters, metrics, and artifact locations to `reports/mlflow_runs.csv`, and copies each run's configuration and validation artifacts under `reports/mlflow_run_artifacts/`. This review environment does not contain the raw NU-Hive data, so those actual experiment records still need to be generated by the team; no run IDs or results have been invented.

## 5. Deployment design and prediction contract

The serving path consists of a FastAPI backend and Streamlit upload UI. Docker Compose starts both services, persists request logs locally, and waits for the API health check before starting the UI. The packaged model is included in the image, so a serving demonstration does not require downloading the training dataset or retraining.

The API exposes `GET /health`, `POST /predict`, and `GET /monitoring`. The prediction endpoint accepts one audio upload, uses the first 60 seconds, applies the same audio-to-feature transformation as training, and returns the predicted state, score, quality flags, sound measurements, model version, and latency. It rejects empty/invalid or too-short audio with HTTP 422. Uploads over 200 MiB receive HTTP 413. If model loading fails, the service returns HTTP 503; unexpected prediction failures return HTTP 500 without exposing internal exception details.

The UI checks backend readiness, shows the model version, accepts WAV/FLAC/OGG/MP3 uploads, displays prediction and quality warnings, and presents the output as an inspection aid. It handles service errors and timeouts. Logs store request metadata and prediction results, not the raw audio. The implementation includes an in-process lock for log writes and model loading; a multi-worker deployment would need a shared logging/coordination mechanism.

The 200 MiB check bounds the temporary copy written by the endpoint, but FastAPI's multipart parser processes the request before the endpoint reads it. A production ingress should impose a request-body limit as well. This limitation is documented and is not represented as complete upstream denial-of-service protection. The limit accepts the reported 104,857,644-byte Hive 3 file that exceeded the previous 100 MiB limit.

## 6. Monitoring and injected incident

Monitoring summarizes a recent request window. It includes rejected-upload share, server-error share, audio quality flags, p95 latency, loudness shift from the training reference, uncertain-score share, and queen-absent prediction share. When matching inspection labels are available, it calculates queen-absent recall. Initial thresholds and corresponding actions are defined in configuration. For example, excess rejected inputs prompt a format/device check; a loudness shift prompts recorder-gain investigation and caution with predictions; degraded recall prompts rollback or retraining review.

The staged incident increases evaluation audio gain by 12 dB before inference. In the recorded example, the service remained available and answered all requests, while the loudness shift reached 13.98 dB, uncertainty rose to 0.25, and recall fell to 0.526. This illustrates why service availability alone does not establish model health. Input-proxy signals can detect the shift before labels arrive; recall becomes available only after inspection labels are matched to logged requests.

The incident response is to pause reliance on the affected predictions, check recorder gain and audio capture, collect confirmation from hive inspections, and decide whether to roll back or retrain only after reviewing labeled outcomes. Monitoring alerts support investigation; they do not automatically diagnose drift or prove a root cause.

## 7. Engineering, tests, and CI

The repository separates data, feature, model, serving, monitoring, and pipeline modules. Automated tests cover schema/data checks, grouped clip handling, feature creation, model output, prediction and invalid input, service routes, UI behavior, monitoring metrics, and a training smoke test from synthetic audio to a saved model. GitHub Actions installs the pinned environment and runs Ruff and pytest on pushes and pull requests.

The reviewed reliability changes add chunked upload copying and size checks, explicit handling for empty uploads and inference/model errors, request timestamps in UTC, monotonic latency timing, safer UI error handling, API readiness health checks in Compose, distinct rejected/error monitoring shares, and targeted tests. A server-error alert threshold is documented as an initial threshold that should be tuned with observed deployment data.

In the isolated Python 3.11 environment used for this review, the full suite passed (44 tests) and Ruff passed after two lint corrections. A smoke test loaded the packaged `v1` model, returned HTTP 200 from `/health`, accepted a generated 60-second WAV through `/predict` (HTTP 200, 592 ms on this machine), and returned a `/monitoring` report (HTTP 200). The generated audio triggered loudness and uncertainty alerts, as expected for audio unlike the training reference. This verifies the packaged-model API path but is not a field recording evaluation. Docker Compose could not be built in that review environment because Docker was unavailable; the team should run the documented container smoke test before final submission and record its result.

## 8. Limitations, ethics, and next steps

The two-hive dataset is too small and too narrow to establish deployment performance. Recording-day and hive effects may be confounded with queen state. The selected experiment has selection exposure to cross-hive evaluation. The injected gain-shift example is useful for operational demonstration but does not cover seasonal, geographic, microphone, colony-health, or background-noise shifts. No field trial with beekeepers has been completed.

Accordingly, the output should not be used as a definitive diagnosis or as a reason to skip normal inspections. A false “queen present” answer could delay attention to a queenless colony; a false “queen absent” answer could prompt unnecessary inspection. The UI communicates that the result is preliminary and the beekeeper confirms through inspection. Future work should collect labeled recordings from additional apiaries and devices, pre-register the model-selection procedure, evaluate on a truly untouched hive, monitor subgroup/slice performance where metadata permits, and validate alert thresholds with users.

## 9. Individual contributions and AI-use disclosure

- **Kaixiang Zhang:** Built the initial repository and implemented dataset acquisition/audit, preprocessing, baseline and CNN experiments, model selection, packaged model, and the initial serving/monitoring system.
- **Xinrui Du:** Contributed operational hardening of the service and UI, upload/error handling, API readiness in Docker Compose, server-error monitoring, related tests, and the operations report.
- **Shared responsibility:** Both members should review the final code and report, verify the demonstration, and be prepared to explain the design and limitations. Confirm this contribution statement together before submission if the division of work differs from the actual work performed.

**AI tools:** Claude assisted with model-optimization ideas, test drafting, debugging, and style review. OpenAI Codex assisted with review and implementation of serving-reliability changes and related tests. Team members reviewed the changes and remain responsible for the submitted code, analysis, and claims.

## References

1. Nolasco, I., Terenzi, A., Cecchi, S., Orcioni, S., Bear, H. L., and Benetos, E. *Audio-Based identification of Beehive states: The dataset*. Zenodo, 2019. [https://doi.org/10.5281/zenodo.2667806](https://doi.org/10.5281/zenodo.2667806). Dataset licence: CC BY 4.0.
2. HiveListen source repository and implementation evidence: [https://github.com/KaixiangCS/hivelisten](https://github.com/KaixiangCS/hivelisten).
