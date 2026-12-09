# HiveListen operations report

## Scope of this contribution

The repository already contained HiveListen's training workflow, packaged model, FastAPI endpoint, Streamlit interface, and basic monitoring. This contribution hardens the existing serving path and records the operational work separately from the end-to-end project report in `reports/HiveListen_Final_Report.pdf`.

## Serving and reliability changes

- Read uploads in 1 MiB chunks and stop writing the temporary prediction file after 200 MiB. This accepts the reported 104,857,644-byte Hive 3 file while retaining a bounded upload size.
- Return 422 for empty or invalid audio, 413 for oversized uploads, 503 when model loading is unavailable, and a generic 500 for unexpected inference errors.
- Keep stack traces in server logs while returning a generic message to the caller for unexpected failures.
- Write UTC timestamps and calculate latency with a monotonic timer.
- Make the Streamlit page handle unavailable health checks, request timeouts, invalid JSON, and service errors; reject files above the UI limit before sending.
- Add an API health check to Docker Compose and wait for the API to become healthy before starting the UI.

The application-level size check occurs after multipart parsing. A production ingress must also cap request-body size. Locks protect model loading and log writes within one process; multi-worker deployments need shared logging and coordination.

## Monitoring changes

Monitoring now reports server-error share separately from rejected-upload share and skips malformed JSONL records. Server errors above an initial 5% threshold trigger an actionable alert to check model availability, service logs, and deployment health. This threshold is a starting point and should be reviewed with deployment data. The monitor does not claim that input or prediction proxies establish model accuracy; recall is calculated only when matching inspection labels are available.

## Verification

Using Python 3.11.18 and the pinned project dependencies in an isolated environment:

- `make test` passed: 45 tests.
- `make lint` passed: Ruff reported no issues.
- The end-to-end test exercises synthetic audio through preparation/training to a saved test model; serving tests exercise valid and invalid requests, and UI tests cover expected error and result states.
- A separate smoke test loaded the packaged `v1` model: `/health`, a generated 60-second WAV prediction, and `/monitoring` all returned HTTP 200. Prediction latency was 592 ms on the review machine; synthetic audio correctly triggered loudness/uncertainty warnings.

Docker Compose was verified afterwards on a machine with Docker: both containers built and started, the API health check passed, the upload page responded, and real Hive 1 recordings returned the expected predictions. A first run found that a 104,857,644-byte Hive 3 recording was refused by the earlier 100 MiB limit. After the limit was raised to 200 MiB, a second run accepted that recording and the largest one in the dataset. The MLflow run records are exported to `reports/mlflow_runs.csv`.

## Contribution and AI disclosure

Xinrui Du contributed the serving/UI reliability changes, upload/error handling, service-error monitoring, targeted tests, and this operations report. OpenAI Codex assisted with code review and implementation; the team reviewed the resulting changes and is responsible for the submitted code and claims. The model-development AI assistance is documented in the main README and project report.
