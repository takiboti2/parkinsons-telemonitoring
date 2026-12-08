# Operational and development reference

Start with the [README](../README.md) for the short deployment guide.
This document retains the expanded setup variants, architecture, development
commands, and operational limitations. Commands run from the repository root,
not from this document's directory.

Predict `motor_UPDRS` with scikit-learn's `LinearRegression`. The baseline uses
`age`, `sex`, and `test_time`; the candidate adds 16 voice features. Exclude
`total_UPDRS` and use `subject#` only for patient-disjoint evaluation.

**Status:** dependencies, hooks, notebook Git tools, DVC preparation, reusable model
pipelines, MLflow-tracked experimentation, a local persistent MLflow setup, CI,
the authenticated FastAPI service, and Streamlit/Evidently monitoring are implemented.
Docker/Compose configuration and its CI smoke job are provided; container runtime
verification still requires a Docker-capable runner.
This is not a clinical diagnostic service.

For assessment on Windows or Linux, start with the
[Docker Compose setup](#docker-compose-deployment). Choose either fresh UCI data or
an existing prepared snapshot; both paths have PowerShell and Bash commands.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.13:

**Bash and PowerShell** (identical commands):

```text
uv python install 3.13
uv sync --frozen
uv run --frozen pre-commit install
```

All commands below run from the repository root unless stated otherwise.
Shell-neutral `text` command blocks work in both Bash and PowerShell. Separate
blocks are provided where environment variables, paths, or HTTP syntax differ.
Native training/API/bootstrap and the full test suite require Linux/POSIX;
Windows users run those services through Docker Desktop, not native PowerShell.

Versions are pinned in `pyproject.toml` and `uv.lock`. Keep pandas at 2.3.3 for the
current Evidently version. Regenerate the requirements export after dependency changes:

**Bash and PowerShell:**

```text
uv export --frozen --all-groups --no-hashes --no-emit-project --output-file requirements.txt
```

## Dataset

The raw file is `data/raw/parkinsons_updrs.csv`; see the
[data dictionary](data-dictionary.md) for its source and columns.

DVC's default `localstorage` remote is a sibling directory, `../parkinsons-dvc-storage`
from the repository root. Its URL in `.dvc/config` is relative to that config file.
Ensure the populated remote is available, then retrieve data:

**Bash and PowerShell:**

```text
uv run --frozen dvc pull
uv run --frozen dvc status
uv run --frozen dvc status --cloud
```

For a different local location, use the actual populated remote path:

**Bash:**

```bash
uv run --frozen dvc remote modify --local localstorage url /absolute/path/to/parkinsons-dvc-storage
uv run --frozen dvc pull
```

**PowerShell:**

```powershell
uv run --frozen dvc remote modify --local localstorage url "C:\path\to\parkinsons-dvc-storage"
uv run --frozen dvc pull
```

The override is ignored by Git. A new machine needs a copy of the populated remote;
Git contains only the dataset pointer. Back up the remote separately. Keep raw data
unchanged during processing and write derived data to `data/processed/`.

### Prepare train/test data

After `uv sync --frozen` and retrieving the raw dataset (Bash or PowerShell):

```text
uv run --frozen dvc repro prepare
```

For an existing complete prepared snapshot, skip this command to preserve its
split; see [path 2B](#2b-existing-data-reuse-cleaned-patient-disjoint-split-files).

`params.yaml` controls the patient split seed, test fraction, grouped validation
fold count, and descriptive IQR multiplier. Preparation exports `train.csv`,
`test.csv`, patient/fold assignments, cleaning events, a validation summary, and
a checksum manifest under `data/processed/`. The raw CSV is never modified.
Files use the versioned snake_case mapping in `src/parkinsons_ml/schema.py`.
Preparation reads the raw CSV directly with `pandas.read_csv`, preserving literal
tokens and the header row for validation before naming columns. Cleaning,
deduplication, clipping, splits, statistics, and exports operate on DataFrames.
Truncated records are dropped and audited; unparseable CSV syntax or extra fields
stop preparation rather than risking silently skipped data.
`train` is the development pool for grouped validation and refitting; `test` is
reserved for final assessment, never tuning or promotion.

Schema errors stop preparation. Invalid rows and duplicate copies are dropped
with warnings and audited reasons; missing predictors are retained. Negative
finite `test_time` is clipped to zero as an explicit project policy, not a source
correction. Extreme-value flags are descriptive only, using train-derived bounds.
Duplicate removal compares complete raw records before clipping or excluding
`total_UPDRS`. Distinct measurements that become identical in the export are retained
through training and grouped validation, with one prediction/weight per measurement.
Training still checks artifact hashes, patient assignments, and partition/fold counts;
appending a row without consistent preparation metadata is rejected.
See the [processing policy](data-dictionary.md#project-processing-policy).

Configuration, validation, processing, and staging failures leave existing outputs
untouched. All artifacts are written to a temporary directory before publication.
The final step removes the old processed directory and renames the staged directory
into place. This replacement is not atomic: interruption during it can leave
outputs missing or incomplete. Treat those outputs as unavailable and rerun
preparation, or restore a version available in the DVC cache/remote. There is no persistent backup or
automatic rollback/recovery mechanism; the checksum manifest remains for lineage.

Failures write diagnostics to `documents/reports/prepare-failure.json`; an older
failure report is historical, not the status of a later successful run. Successful
status is recorded in the published validation summary, but after a publication
error an old summary alone is not evidence of complete outputs. Preparation is a
single-writer operation: do not run it concurrently or consume outputs during it.

`parkinsons_ml.training.build_pipeline(features)` accepts a nonempty ordered list
or tuple of unique canonical names from `CANDIDATE_FEATURES`. It defaults to
`BASELINE_FEATURES`; the old `"baseline"`/`"candidate"` string arguments are not
accepted. For example:

```python
from parkinsons_ml.schema import BASELINE_FEATURES, CANDIDATE_FEATURES
from parkinsons_ml.training import build_pipeline

baseline = build_pipeline(BASELINE_FEATURES)
candidate = build_pipeline(CANDIDATE_FEATURES)
custom = build_pipeline(["ppe", "sex", "age"])
```

The unfitted pipeline rejects duplicates, sorts selected names alphabetically,
snapshots the canonical tuple, and excludes unselected columns. Lists containing
the same names in different orders therefore build the same feature configuration;
incoming DataFrame column order does not matter either. Only selected predictors
are required at fit and prediction time. Selected time is zero-clipped, selected sex uses most-frequent
imputation, and other selected features use median imputation before
`LinearRegression`. Fit only on training partitions; an entirely missing selected
fitting feature is rejected. Rebuild the pipeline to change its selection rather
than changing the selector alone with `set_params`.
Rebuild/refit pipelines created under the previous caller-order behaviour before
reusing them with the new transformer; their fitted coefficients may expect a
different feature order.
Preparation does not contact MLflow; experimentation logs its reports and
manifest along with the complete model pipeline.

To upload generated datasets (writes to the configured data remote):

**Bash and PowerShell:**

```text
uv run --frozen dvc push
```

Review `dvc.lock` alongside code and parameters before committing. The data remote
and any populated cache must be backed up separately.

## Training and experimentation

For native Linux development, start MLflow as described below, then run from the
repository root in Bash:

```bash
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
uv run --frozen python -m parkinsons_ml.training
```

From a PowerShell-managed Docker deployment, use the authenticated `/train`
request in [FastAPI service](#fastapi-service) instead. Do not run the native
training CLI on Windows or mix host and Compose promotion namespaces.

An explicit HTTP/HTTPS URI is required; no filesystem fallback is used. Plain HTTP
is accepted only for `localhost` or loopback IP addresses (including IPv6 `::1`);
remote hosts require HTTPS and appropriately configured server access control, except
for the explicit single-host Compose exception documented below.
Tracking and model loading use that same server. The CLI prints a JSON result with
parent and child run IDs, model URIs, validation metrics, identities, the winner,
and a separate promotion decision.
`--params` and `--data` override the parameter file and prepared directory.
Do not run comparisons concurrently within one process, with preparation, or
inside an existing MLflow run. Separate single-host processes can train independently;
their registry promotion operations coordinate only when they open the same local
guard file, described under [Automatic champion promotion](#automatic-champion-promotion).

The implementation is split by responsibility:

| Module | Responsibility |
| --- | --- |
| `src/parkinsons_ml/training.py` | Feature validation, serialized `FeaturePreparation`, pipeline construction |
| `src/parkinsons_ml/experimentation.py` | Configuration, prepared snapshot validation, grouped evaluation, metrics, result types |
| `src/parkinsons_ml/tracking.py` | MLflow orchestration, artifacts, lineage, repository checks, CLI |
| `src/parkinsons_ml/promotion.py` | Registry eligibility, immutable-version validation, guarded alias updates and rollback |
| `src/parkinsons_ml/inference.py` | Champion resolution, input validation, prediction and required inference logging |
| `src/parkinsons_ml/api.py` | API settings, authentication, bounded schemas, routes and busy responses |
| `src/parkinsons_ml/monitoring.py` | Bounded compatible inference cohorts, Evidently reports, monitoring audit artifacts |
| `src/parkinsons_ml/dashboard.py` | Streamlit controls, provenance, quality/drift displays, saved reports and promotion history |
| `src/parkinsons_ml/provenance.py` | Hash-verified source-layout image provenance |
| `src/parkinsons_ml/deployment.py` | Offline bundle verification and idempotent one-shot bootstrap |

For Python callers, use the owning modules directly:

```python
from pathlib import Path

from parkinsons_ml.experimentation import training_config
from parkinsons_ml.tracking import run_experiment

config = training_config({"experiment_name": "motor-updrs-training"})
result = run_experiment(config, Path("data/processed"), "http://127.0.0.1:5000")
```

The previous `training.training_config()` and `training.run_experiment()` entry
points remain as thin delegates, as does the documented training command.
`python -m parkinsons_ml.tracking` also invokes the CLI. The transformer retains
its `parkinsons_ml.training.FeaturePreparation` import path for saved models.
Pipeline construction and evaluation do not import MLflow; tracking is the outer layer.

Before deserializing a model for promotion or serving, the application compares its
bundled `parkinsons_ml/__init__.py`, `schema.py`, and `training.py` byte-for-byte with
the running package. Python may otherwise resolve an already-imported preprocessing
class instead of the bundled implementation, silently changing an unchanged model.
Missing or different source fails closed; matching older bundles remain supported
without new metadata. This conservative check also rejects comment-only changes in
those files. Keep serving the matching application revision until a compatible model
is trained and activated under the existing promotion rules; retraining alone does
not guarantee activation if the old champion is retained. Substantive policy changes
require versioning and a reviewed migration, not bypassing the promotion gate.
Restart local services after code changes and extend the checked dependency set if
new application modules become part of preprocessing.
Unrelated dashboard/API changes do not by themselves invalidate model compatibility.
These checks apply to the application's guarded loaders, not arbitrary direct calls
to `mlflow.sklearn.load_model`. Artifacts/writers remain trusted and dependencies must
still use the locked environment; source matching is not a deserialization sandbox.

Experimentation requires the approved **source layout**, not an arbitrary installed
wheel. Local development requires Git and its own checkout's `src/parkinsons_ml/`,
alongside `uv.lock` and `pyproject.toml`. Docker images retain this layout but validate
the explicit build-provenance manifest instead of requiring Git history. These
requirements are checked before MLflow run creation, independently of the caller's
working directory; missing Git metadata is never silently ignored.

`params.yaml` always adds the baseline and full candidate. Optional configurations
extend them, for example:

```yaml
train:
  experiment_name: motor-updrs-training
  promotion:
    enabled: true
    registered_model_name: motor-updrs
  extra_feature_sets:
    voice_subset: [jitter, ppe]
```

Names must be lowercase identifiers (letters, digits, `_`, `-`, starting with a
letter; at most 64 characters). Reserved names, duplicate YAML keys, duplicate
features, unknown features/keys, and canonically redundant selections are rejected.
Training settings do not invalidate DVC's preparation stage.

The loop verifies artifact checksums, schema/policy, summary counts, patient
assignments, and saved folds before fitting. It snapshots training inputs with
pandas and **never opens `test.csv`**, including for checksum verification. Invalid
inputs fail rather than being cleaned again or triggering preparation.

Selection uses pooled, measurement-weighted out-of-fold MAE on identical saved
patient folds. Exact ties prefer baseline, then fewer features, then name.
Per-fold/pooled MAE, RMSE, R², fold means/population standard deviations, and
counts are logged. Undefined R² is `null` with a reason in reports and is omitted
from scalar metrics. Fold R² means/standard deviations are null if any fold R²
is undefined; pooled R² is calculated independently.

One parent comparison run contains one child per configuration. Every child
refits on all train data, logs and reload-verifies a complete pipeline, and saves
selected-feature-only signatures/examples, identifier-free prediction artifacts,
and a checksummed pre-imputation monitoring reference. The parent records
preparation/audit metadata separately, code/dependency hashes, Git revision/dirty
status or image-build provenance, comparison results, and selection. It does not upload the full training
table or arbitrary working-tree files.

Required fit, prediction, logging, artifact upload, or reload errors fail the
comparison; completed children can remain for diagnosis but cannot yield a partial
winner. MLflow context managers mark failed runs when the server is reachable;
an outage can leave remote status uncertain. There is no training retry/resume.
Final-test assessment remains a separate operation and never drives promotion.

### Automatic champion promotion

The repository's `params.yaml` enables promotion to the registered model
`motor-updrs`, using the fixed **`champion`** alias. If the `promotion` block is
omitted, promotion defaults to disabled for compatibility with programmatic callers
and older parameter files. Set `enabled: false` for experimentation without registry changes.
The current file compares 17 configurations, including the baseline/full candidate,
individual voice families, and age-plus-time combinations of two voice families.

After the entire comparison has finished successfully:

1. Resolve the incumbent champion and read authoritative completed-run metadata.
2. Promote the first valid winner when no champion exists. Otherwise require
   **strictly lower pooled `oof_mae`** with matching dataset, split, schema,
   preparation-policy, and evaluation-policy identities. Exact ties retain the
   incumbent. Missing or incompatible provenance rejects automatic promotion.
3. Register only an eligible winner. Load its exact registry version, verify the
   pipeline/signature/features, and compare predictions with its saved refit artifact.
4. Record the intended previous/new versions, update `champion`, and read back
   the alias. Before compensating a failed update, persist a rollback request on
   its audit run, then restore the previous alias; failed bootstrap removes the
   new alias instead. Older versions remain available.

Each completed registry assessment has a separate MLflow run tagged `purpose=champion-promotion`, with
the comparison run ID, registered model name, policy version, and `decision.json`.
The returned `promotion` object reports `promoted`, `retained`, `rejected`,
`disabled`, or `failed`, along with available version IDs, scores, and confirmation status.
Disabled promotion and failure to acquire the guard do not create an audit run.
A promotion failure does not mark the completed training comparison failed; inspect
the separate promotion result rather than assuming training success means deployment.

The guard is the local file `<source-root>/storage/mlflow/promotion.lock`; it covers
registry work, not model fitting. It is an OS file lock, not a distributed lock:
it coordinates only processes that open the same physical file on a local filesystem.
All automatic promotion writers must therefore use the same checkout/worktree and
lock namespace on one host. Separate checkouts, worktrees, and Compose projects have
different files and do not coordinate. A host CLI uses
`<checkout>/storage/mlflow/promotion.lock`; Compose bootstrap and API share the
`promotion-lock` named volume mounted at `/app/storage/mlflow/promotion.lock`. That
volume is not the host checkout directory even on the same Docker host, so Compose
and host CLI promotion are separate namespaces. Use one automatic-promotion writer
namespace at a time: the Compose stack or host CLI training, not both concurrently.
Mixed host/Compose or cross-host automatic promotion is unsupported; do not place
the guard on network storage or rely on it across hosts. External/manual registry
writers also do not honor this lock; unexpected alias changes are not overwritten
and require operator review.

Promotion and bootstrap reconciliation wait up to five seconds to acquire the guard,
so short shared readiness reads do not spuriously prevent promotion. Another writer
may also finish within that budget; eligibility is assessed only after acquisition.
Inference/readiness readers remain nonblocking and report unavailable during an
exclusive update. A promotion that exhausts the budget returns `promotion_busy`
without creating an audit or changing aliases. Only lock acquisition is retried,
not training, MLflow requests, or alias mutations.

If rollback cannot be confirmed, the registry retains a `pending_promotion_run_id`
tag referencing the audit intent. Before the next automatic promotion, the code
reconciles that one operation: preserve a fully audited success, or roll back an
interrupted update. A durable `rollback_requested=true` audit tag takes precedence
over completion state while the model's pending marker remains: a lost completion
response or interruption after alias restoration must not strand recovery. The tag is separate from the
mutable completion state and remains as compensation evidence. If recording rollback
cannot be acknowledged, do not compensate or overwrite the audit; leave the pending
marker for reconciliation to determine whether to preserve the committed success
or finish rollback. Reconciliation also records this request before compensating.
Already-inconsistent older records without rollback evidence still require manual review.
An unresolved or inconsistent intent blocks another automatic
update. Do not clear the marker merely to bypass a failure; first verify the alias
and recorded old/new versions. There is no queue, scheduler, second deployment
pointer, additional database, or general workflow-recovery framework.

The alias is the only deployment selection. The API resolves it once per prediction
batch and loads that exact version, without an application model cache. Registered
artifacts and writers must be trusted.

## FastAPI service

### One-time API key setup

Generate a random key once (the command prints a secret; do not screenshot its output):

**Bash and PowerShell:**

```text
uv run --frozen python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Add the result to the repository-root `.env` using your editor, preserving any
existing entries:

```dotenv
PARKINSONS_API_KEY=<paste-the-generated-key-here>
```

On Linux/macOS, also restrict the file's permissions (do not run `chmod` in PowerShell):

```bash
chmod 600 .env
```

`.env` is Git-ignored and excluded from Docker images. Reuse this key; do not
regenerate it every time you start the service. There is no default key, and missing
or shorter-than-32-character keys prevent API startup.

Both Compose and locally launched FastAPI use this file. FastAPI looks specifically
at the repository root, independent of the caller's working directory, and ignores
Compose-only entries. Environment variables override file values; unset a previously
exported `PARKINSONS_API_KEY` if you intend to use the file's value.

### Start locally

Start MLflow first in its own terminal. In another terminal, set the connection and
start **one worker**; the key comes from `.env`. This native startup is Linux/Bash
only. For Windows/PowerShell use the Docker setup, which starts all three services.

```bash
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
export MLFLOW_HTTP_REQUEST_MAX_RETRIES=0
export MLFLOW_HTTP_REQUEST_TIMEOUT=10
uv run --frozen uvicorn parkinsons_ml.api:create_app --factory \
  --host 127.0.0.1 --port 8000 --workers 1
```

Keep that key private and reuse it for client requests. The service requires an
explicit MLflow URI and API key. Dotenv loading configures the API's own settings;
MLflow SDK options such as timeouts/retries must still be exported as above.
Plain HTTP MLflow URIs
are restricted to loopback by default, as with CLI training. Do not expose the API publicly
without HTTPS and appropriate deployment controls. CORS is not enabled.

Open <http://127.0.0.1:8000/docs> for Swagger schemas and a full-feature prediction
example. Paste the saved key once into **Authorize** for the `X-API-Key` header.

| Endpoint | Authentication | Behavior |
| --- | --- | --- |
| `POST /train` | API key | Synchronously run the server's configured comparison and promotion policy |
| `POST /predict` | API key | Predict one bounded batch with the current immutable champion version |
| `GET /health/live` | None | Lightweight process check; no MLflow calls |
| `GET /health/ready` | None | Check champion registry metadata in one bounded probe; does not download artifacts |

The application reads repository-owned `params.yaml` once when it starts; restart
after changing settings or feature selections. Prepared data comes from the fixed
`data/processed/` directory. Clients cannot override paths, feature selections,
registered model names, aliases, or model URIs. Startup never trains automatically,
and a missing champion leaves prediction/readiness unavailable while training remains usable.
An unconfirmed promotion intent likewise blocks prediction and readiness until a later
promotion reconciles it; the service never serves a transient alias.

For curl examples, load the saved key into a shell variable once per client terminal
(from the repository root). This uses the dotenv parser already installed with
`pydantic-settings`; it does not execute the file as a shell script:

```bash
PARKINSONS_API_KEY="$(uv run --frozen python -c 'from dotenv import dotenv_values; print(dotenv_values(".env")["PARKINSONS_API_KEY"])')"
```

**PowerShell**, for the same `.env` used by Compose:

```powershell
$key = @'
from dotenv import dotenv_values
print(dotenv_values(".env")["PARKINSONS_API_KEY"])
'@ | uv run --frozen python -
if ($LASTEXITCODE -ne 0) { throw "Could not read the API key." }
$headers = @{"X-API-Key" = $key.Trim()}
```

If you deliberately supplied an environment override to the server, use that key
instead. Run training with an empty JSON request:

```bash
curl --fail-with-body http://127.0.0.1:8000/train \
  -H "X-API-Key: $PARKINSONS_API_KEY" -H 'Content-Type: application/json' -d '{}'
```

**PowerShell:**

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/train -Headers $headers -ContentType "application/json" -Body '{}' -TimeoutSec 600
```

The response contains the normal comparison result and a separate `promotion`
outcome. Completed training returns success even when promotion is retained,
rejected, or fails; inspect that field before assuming the champion changed.
Do not automatically retry a timed-out training request: first inspect MLflow,
because the original comparison may have completed.

Submit canonical predictor names, for example all 19 predictors so the same
client payload remains valid when the champion's selected subset changes:

```bash
curl --fail-with-body http://127.0.0.1:8000/predict \
  -H "X-API-Key: $PARKINSONS_API_KEY" -H 'Content-Type: application/json' -d '{
    "records": [{
      "age": 65, "sex": 0, "test_time": 10,
      "jitter": 0.004, "jitter_abs": 0.00003, "jitter_rap": 0.002,
      "jitter_ppq5": 0.002, "jitter_ddp": 0.006,
      "shimmer": 0.03, "shimmer_db": 0.3, "shimmer_apq3": 0.02,
      "shimmer_apq5": 0.02, "shimmer_apq11": 0.025, "shimmer_dda": 0.06,
      "nhr": 0.02, "hnr": 20, "rpde": 0.5, "dfa": 0.65, "ppe": 0.2
    }]
  }'
```

For real requests, replace the illustrative measurements above with development
observations; do not generate synthetic demonstration traffic. In **PowerShell**,
use the development-row client inside Compose rather than shell-quoting JSON:

```powershell
docker compose exec -T api python -m parkinsons_ml.predict_rows --start-row 1 --end-row 50
```

The same container command works in Bash. It reads development predictors only
and uses the key already passed to the container; no target or identifier is sent.

Every record must contain all selected features. Explicit `null` values are
allowed for learned imputation, but omitted selected fields are rejected. Additional
canonical predictors are validated and discarded if unused. Strings, booleans,
nonfinite/unrepresentable numbers, invalid sex/age encodings, targets, subject IDs,
and unknown keys are rejected. Time is zero-clipped using the pipeline's policy.
No measurements are silently dropped; predictions retain request order.

For native Linux/Bash, submit a range of existing **development** records instead
of hand-writing JSON (Windows/PowerShell uses the container command above):

```bash
uv run --frozen python -m parkinsons_ml.predict_rows --start-row 1 --end-row 50
uv run --frozen python -m parkinsons_ml.predict_rows --start-row 51 --end-row 100
uv run --frozen python -m parkinsons_ml.predict_rows --start-row 101 --end-row 150
```

Row numbers are **1-based and inclusive**, excluding the CSV header. The command
reads only `data/processed/train.csv`, never the held-out `test.csv`, and sends only
canonical predictors to `http://127.0.0.1:8000/predict`. It reads the saved key from
the root `.env` (environment takes precedence), prints the response, and does not
retry failed requests. Invalid/out-of-range selections and batches over 1000 rows
are rejected without submitting a partial batch. A lower server-configured limit
still applies. Each successful call creates real MLflow inference artifacts; refresh
the dashboard window to include them. These are development-data smoke requests,
not evidence of production performance or an independent drift evaluation.

The default limit is 1,000 records; `PARKINSONS_MAX_BATCH_SIZE` can lower it to any
integer from 1 to 1,000. Actual POST body bytes, including chunked bodies, are capped
at 1 MiB before JSON parsing. Authentication happens first, so unauthenticated
requests are rejected without reading their bodies. Responses are `401` for invalid
keys, `408` for a stalled upload, `413` for oversized bodies, `422` for invalid inputs,
`409` when another operation is busy,
`503` for unavailable champion/MLflow dependencies, and `500` for invalid model
artifacts or unexpected internal failures. Error responses do not echo request data
or internal tracebacks.

One nonblocking in-process guard serializes training and prediction; overlapping
operations fail immediately rather than queueing. Health endpoints remain available:
liveness does no I/O, and readiness allows one probe at a time with a three-second
response deadline so a stalled registry cannot exhaust request workers.
That deadline does not cancel the underlying SDK call. Shutdown does not wait in
the event loop, but Python still waits for a running probe thread before process
exit. Keep the MLflow network timeout/retry settings above; use a service supervisor's
termination deadline if a hard shutdown bound is required. No hard process-exit
deadline is enforced by the API itself.
Use one worker/replica: the guard does not coordinate multiple API workers. Champion
reads share the existing promotion file lock, which protects registry updates among
processes using that same lock file. Compose API and bootstrap share the
`promotion-lock` volume; a host CLI uses a separate lock and does not coordinate
with them (see [Automatic champion promotion](#automatic-champion-promotion)).
No background jobs, automatic request retries, or model cache are added. MLflow SDK
network retry/timeout behavior follows its environment settings; the startup example
uses zero retries and a ten-second per-request timeout, not a total training deadline.

Each successful prediction response contains a request ID, inference run ID,
registered model name, exact version, and predictions. One MLflow run per valid
batch is tagged `purpose=inference`, with model/training/reference identities,
batch size, timing, selected clipped **pre-imputation** inputs (`inputs.csv`), and
row-aligned outputs (`predictions.csv`). Unused predictors, headers, and API keys
are not saved. These artifacts are not anonymous merely because subject IDs are absent.
Required logging must finish before a successful response; failed operations are
marked failed where MLflow is reachable. Readiness checks registry availability,
not artifact integrity or spare capacity; a ready service can still report busy or
an artifact-loading error on a prediction request.

## Streamlit monitoring dashboard

Start MLflow and the API first and create actual prediction batches through `/predict`.
The dashboard reads MLflow directly; it does not train, serve predictions, or need the
API key. For native Linux development, start it in another Bash terminal:

```bash
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
export MLFLOW_HTTP_REQUEST_MAX_RETRIES=0
export MLFLOW_HTTP_REQUEST_TIMEOUT=10
uv run --frozen streamlit run src/parkinsons_ml/dashboard.py \
  --server.address 127.0.0.1 --server.port 8501
```

For Windows/PowerShell, Compose starts the dashboard automatically; open
<http://127.0.0.1:8501> after the health checks in the Docker setup.

Open <http://127.0.0.1:8501>. Tracking settings come from the environment without
dotenv loading; the registered model name comes from `params.yaml`. Keep the dashboard
local: it has no separate authentication and can display sensitive measurements and
write monitoring reports. External deployment requires access controls and TLS.

Select an immutable model version (champion by default), then **Refresh window**.
The selector lists up to 100 recent versions plus the independently resolved champion,
so an older champion remains available even when it falls outside that history.
The default lookback is 24 hours, adjustable to 1–168 hours. A fixed UTC cutoff
selects completed inference runs in the selected training experiment. At most 100
recent batches are scanned, using bounded pagination; at most 10,000 rows are
included, always as whole batches. The dashboard shows the actual included time
range, incompatible-batch count, and truncation. A busy model's traffic can consume
the scan limit before older traffic for another model version is reached.

Only batches with matching model version, training/reference run, dataset/split,
schema/policy/evaluation identities, feature selection, and representation are combined.
CSV record widths are checked before parsing; missing/extra fields cannot be silently
padded or interpreted as an index. Inputs and predictions are checked for row alignment
and valid values. The reference
is the selected model's saved **development-data** reference; its checksum and
metadata are verified. Corrupt compatible artifacts block reporting rather than
being silently skipped. Artifact files are limited to 8 MiB before parsing.
Neither the dashboard nor monitoring reads `test.csv` or loads a serialized model.

**Generate and save report** runs Evidently and creates a separate MLflow run tagged
`purpose=monitoring`. Normal refreshes, widget reruns, and opening saved reports do
not create runs. Reports contain a cohort/window manifest with exact batch IDs and
checksums, a quality/drift summary, and Evidently JSON/HTML when drift is evaluable.
Required uploads must complete before success is displayed. Raw input CSVs are not
duplicated into monitoring runs. Saved reports remain readable after restart.
HTML is offered as a download, not embedded in the dashboard.
Report policy `development-reference-drift-v2` binds the summary to the exact window
manifest with a deterministic SHA-256 digest. Before saving or opening, validation
checks row/sample counts, cohort feature coverage, unavailable-feature reasons,
finite quality statistics and nonnegative drift scores, shares within `[0, 1]`,
and consistent per-feature/dataset decisions at the configured thresholds.
Ready/partial reports must evaluate exactly the available features; empty/insufficient
reports cannot claim drift results. These are consistency checks, not authentication:
the window digest does not checksum summary or Evidently JSON/HTML contents, and
the artifact store/writers must remain trusted. Older unbound reports remain in
MLflow but are not accepted or listed by this reader; generate a new report with
the current policy.

Monitoring uses selected, clipped **pre-imputation** inputs. Missingness and
distributions are reported separately from drift. Numerical features use normalized
Wasserstein distance; `sex`, when selected, uses Jensen–Shannon distance. Both use
a fixed 0.1 threshold; a drift signal requires at least 50% of evaluated features.
Each feature needs at least 50 nonmissing rows in both datasets. Constant numerical
reference columns and insufficient/all-missing columns are marked unavailable.
Partial reports identify the unevaluated features; a low drift share is not proof
that those features are stable. Methods, thresholds, library version, and sample
requirements are saved with each report.

The dashboard also shows recent prediction summaries, model provenance, pending
promotions, promotion decisions/reasons, and saved reports. Measurement previews are
opt-in and capped at 100 rows. Empty/insufficient windows are explicit, not “no drift.”
Current performance is unavailable because inference batches have no ground-truth
labels. Drift is a distribution signal, not evidence of performance degradation;
repeated patient measurements and population changes can affect it. Nothing in
monitoring triggers retraining or promotion. Synthetic stable/shifted/missing-data
fixtures exist **only in tests**, never as demonstration traffic.

## Docker Compose deployment

Requires Docker Engine with Compose v2.24 or newer. Stop any local
services already using ports 5000, 8000, and 8501. The stack uses three long-running
services (MLflow, one-worker FastAPI, Streamlit) and a one-shot bootstrap task.
No Airflow, external database, object store, or scheduler is added.
On Windows, use Docker Desktop with **Linux containers**. Application services run
inside Linux containers; native Windows training/API/bootstrap is not supported.
Host-side bundle creation is supported on Windows and does not import the POSIX
promotion lock (`fcntl` is part of Unix Python, not a package to install with pip).

### 1. Get the source and tools (both data paths)

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), and
Docker/Compose; start Docker Desktop on Windows. Internet access is needed for
dependencies/images and, for path A, UCI. No host MLflow server is needed.
Use PowerShell on Windows, not `cmd.exe`.

Use a Git clone, not just an extracted submission ZIP: image lineage requires a
real commit ID. If `.git` is missing, clone into a new directory rather than
initializing a repository or inventing a SHA. To assess a particular submission,
check out its supplied commit before installing dependencies.

**Bash:**

```bash
git clone https://github.com/takiboti2/parkinsons-telemonitoring.git
cd parkinsons-telemonitoring
uv python install 3.13
uv sync --frozen
docker compose version
```

**PowerShell:**

```powershell
git clone https://github.com/takiboti2/parkinsons-telemonitoring.git
Set-Location parkinsons-telemonitoring
uv python install 3.13
uv sync --frozen
docker compose version
```

Stop if any command fails. All following steps use this repository root.

### 2A. Fresh data: download the pinned original from UCI

Choose this path if you have no prepared snapshot, or only `train.csv`/`test.csv`
without their companion metadata. If the canonical raw CSV is already present,
leave it unchanged: these commands skip downloading it.

**Bash:**

```bash
uv run --frozen python - <<'PY'
import hashlib, io, json, pathlib, urllib.request, zipfile
pin = json.loads(pathlib.Path("documents/data-bundle.json").read_text())
raw = pathlib.Path("data/raw/parkinsons_updrs.csv")
if not raw.exists():
    with urllib.request.urlopen(pin["download_url"], timeout=60) as response:
        archive = response.read(5 * 1024 * 1024)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        payload = bundle.read(pin["archive_member"])
    assert len(payload) == pin["size"]
    assert hashlib.sha256(payload).hexdigest() == pin["sha256"]
    assert hashlib.md5(payload, usedforsecurity=False).hexdigest() == pin["dvc_md5"]
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("xb") as output:
        output.write(payload)
PY
```

**PowerShell:**

```powershell
@'
import hashlib, io, json, pathlib, urllib.request, zipfile
pin = json.loads(pathlib.Path("documents/data-bundle.json").read_text())
raw = pathlib.Path("data/raw/parkinsons_updrs.csv")
if not raw.exists():
    with urllib.request.urlopen(pin["download_url"], timeout=60) as response:
        archive = response.read(5 * 1024 * 1024)
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        payload = bundle.read(pin["archive_member"])
    assert len(payload) == pin["size"]
    assert hashlib.sha256(payload).hexdigest() == pin["sha256"]
    assert hashlib.md5(payload, usedforsecurity=False).hexdigest() == pin["dvc_md5"]
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("xb") as output:
        output.write(payload)
'@ | uv run --frozen python -
if ($LASTEXITCODE -ne 0) { throw "Dataset download/verification failed." }
```

Then create the offline bundle, **in either shell**:

```text
uv run --frozen python -m parkinsons_ml.deployment bundle --directory ./data-bundle
```

Stop on failure. Bundle creation rechecks size, SHA-256 and DVC MD5, rejects
symlinks, and refuses an existing destination. Do not delete raw data or an existing
bundle just to rerun this command; reuse a valid supplied bundle instead.
Continue at step 3. Docker bootstrap will prepare the split files automatically;
no separate host `dvc repro` is necessary.

### 2B. Existing data: reuse cleaned, patient-disjoint split files

**Two CSV files alone are not a supported training snapshot.** Obtain the complete,
matching `data/processed/` export from the provider or DVC:

```text
train.csv
test.csv
manifest.json
split_assignments.csv
validation_summary.json
cleaning_events.csv
```

The manifest binds development data, cleaning reports and patient/fold assignments.
Do not fabricate metadata, concatenate the CSVs, resplit patients, or use `test.csv`
as training/prediction/monitoring traffic. If only the two CSVs are available, keep
them for inspection and use path 2A to reproduce the project's validated snapshot.
Regeneration is not reuse of an externally supplied split.

For a new Docker installation you **also need the verified raw-data bundle**:
obtain `data-bundle/` from the provider, or create it from the pinned raw CSV using
step 2A. The current bootstrap requires original-data lineage even when prepared
files are supplied; it cannot start from `train.csv` and `test.csv` alone.
No UCI download is needed if the provider supplies the bundle and complete snapshot.
An existing populated Compose installation already retains its data; skip import
and preserve its volumes.

Keep the complete snapshot in its supplied directory. After building the image in
step 4, import it once using step 5B. Merely copying files into the host checkout's
`data/processed/` does **not** populate Docker's `app-data` volume.

For native Linux development instead of Docker, place the complete snapshot at
`data/processed/`, or restore it from an available DVC remote as described in
[Dataset](#dataset). Skip `dvc repro prepare` if you intend to reuse the existing
split. The training snapshot loader validates consumed artifacts without opening
`test.csv`.

### 3. Save an API key (both data paths)

**Bash and PowerShell:**

```text
uv run --frozen python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Paste the result into the repository-root `.env` using an editor, preserving any
existing entries:

```dotenv
PARKINSONS_API_KEY=<paste-the-generated-key-here>
```

Do not screenshot/share the secret or regenerate it on each startup.
On Bash/Linux, restrict file permissions with `chmod 600 .env`; do not run `chmod`
in PowerShell. Remove stale environment overrides if you want to use the file:

**Bash:** `unset PARKINSONS_API_KEY`

**PowerShell:** `Remove-Item Env:PARKINSONS_API_KEY -ErrorAction SilentlyContinue`

Compose reads `.env` and passes the key only to the API container. There is no
default key or authentication bypass. The file is Git-ignored and not baked into
the image.

### 4. Set build variables and build (both data paths)

Use a clean committed checkout. These commands do not commit changes. Preserve any
work before proceeding; do not discard it to satisfy the clean-check requirement.
Keep this terminal open, or set these variables again in each new terminal.
If you use an isolated Compose project, set the same `COMPOSE_PROJECT_NAME` for
every command; do not switch projects midway.

**Bash:**

```bash
test -z "$(git status --porcelain)" || { echo "Use a clean checkout"; exit 1; }
export SOURCE_REVISION="$(git rev-parse HEAD)"
export DATA_BUNDLE_DIR="$(pwd)/data-bundle"
docker compose config --quiet
docker compose build
```

**PowerShell:**

```powershell
if (git status --porcelain) { throw "Use a clean checkout." }
$env:SOURCE_REVISION = (git rev-parse HEAD).Trim()
$env:DATA_BUNDLE_DIR = (Resolve-Path ./data-bundle).Path
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw "Compose configuration failed." }
docker compose build
if ($LASTEXITCODE -ne 0) { throw "Image build failed." }
```

Both data paths need the `data-bundle` directory (not a ZIP). Its only files are
`parkinsons_updrs.csv` and `manifest.json`. Bootstrap verifies these against
`documents/data-bundle.json` and DVC metadata, not merely the supplied manifest.
Files must be readable by container UID 10001. Override `DATA_BUNDLE_DIR` with the
absolute path if your supplied bundle is elsewhere.

### 5A. Start with fresh UCI data

After step 4, **Bash and PowerShell**:

```text
docker compose up --wait --wait-timeout 600
```

For the fresh-data path, steps 4 and 5A can instead build/start together with
`docker compose up --build --wait --wait-timeout 600` after configuring the variables.
Bootstrap installs verified raw data, prepares the development/test split, and
trains the first champion. Continue at step 6.

### 5B. Import an existing prepared snapshot, then start

Only for a **new, unused `app-data` volume**, after step 4 and before first startup.
Replace the example source path with the directory containing all six files from
step 2B. Do not import into a running/populated stack or delete its data to force
an import. The copy deliberately refuses an existing destination.

**Bash:**

```bash
prepared="/absolute/path/to/supplied/processed"
docker compose run --rm --no-deps -T --volume "${prepared}:/prepared:ro" bootstrap python - <<'PY'
from pathlib import Path
import shutil
from parkinsons_ml.experimentation import load_training_snapshot
source = Path("/prepared")
assert (source / "test.csv").is_file(), "Complete snapshot required"
load_training_snapshot(source)
shutil.copytree(source, "/app/data/processed")
PY
```

**PowerShell:**

```powershell
$prepared = (Resolve-Path "C:\path\to\supplied\processed").Path
@'
from pathlib import Path
import shutil
from parkinsons_ml.experimentation import load_training_snapshot
source = Path("/prepared")
assert (source / "test.csv").is_file(), "Complete snapshot required"
load_training_snapshot(source)
shutil.copytree(source, "/app/data/processed")
'@ | docker compose run --rm --no-deps -T --volume "${prepared}:/prepared:ro" bootstrap python -
if ($LASTEXITCODE -ne 0) { throw "Prepared snapshot import failed; do not start deployment." }
```

This runs snapshot validation inside Linux, then copies the directory into the
named volume. `test.csv` is copied as an opaque held-out artifact, not read for
training validation. A failed/interrupted copy may leave partial output: stop and
investigate rather than overwriting it or treating it as valid.

After a successful import, **Bash and PowerShell**:

```text
docker compose up --wait --wait-timeout 600
```

Bootstrap verifies raw lineage and preparation parameters against `params.yaml`,
reuses the existing prepared snapshot without resplitting, and trains only if no
champion exists. An incompatible snapshot fails closed; do not change its manifest
to bypass checks.

### 6. Verify, use, restart, and stop (both data paths)

**Bash and PowerShell:**

```text
docker compose ps -a
docker compose logs --no-color bootstrap
```

Bootstrap must exit successfully before API/dashboard startup; first training may
take several minutes. Do not run a separate host training/API process against the
same registry. Check health from the host:

**Bash:**

```bash
curl --fail http://127.0.0.1:5000/health
curl --fail http://127.0.0.1:8000/health/ready
curl --fail http://127.0.0.1:8501/_stcore/health
```

**PowerShell:**

```powershell
Invoke-WebRequest http://127.0.0.1:5000/health
Invoke-WebRequest http://127.0.0.1:8000/health/ready
Invoke-WebRequest http://127.0.0.1:8501/_stcore/health
```

Open MLflow at <http://127.0.0.1:5000>, Swagger at
<http://127.0.0.1:8000/docs>, and Streamlit at <http://127.0.0.1:8501>.
In Swagger use **Authorize** with the saved key. The dashboard starts with no
inference traffic. Use the [API examples](#fastapi-service) or development-row
client below; such traffic is not independent performance/drift evidence.

For development-row requests without a host copy of `train.csv`, run the client
inside the API container, where the validated volume and key are available.
**Bash and PowerShell**:

```text
docker compose exec -T api python -m parkinsons_ml.predict_rows --start-row 1 --end-row 50
```

For later terminals, restore the step-4 revision/bundle variables first. Routine
operations use identical commands in **Bash and PowerShell**:

```text
docker compose logs --no-color
docker compose restart api dashboard
docker compose down
docker compose up -d --wait --wait-timeout 600
```

Run these individually as needed, not as a mandatory shutdown/start sequence.
`down` without `--volumes` retains models, datasets and reports. Do not use
`down --volumes` unless deliberately destroying that isolated installation.
For a new source revision, repeat step 4 and startup; do not repeat snapshot import.

`--wait` recognizes bootstrap's `service_completed_successfully` dependencies: it
requires a successful exit, not a running bootstrap process. A failed bootstrap
blocks API/dashboard startup. Do not replace it with `compose run` and expect that
one-off container to satisfy the dependency on the regular bootstrap service.

Inspection and cleanup (`docker compose ps`, `logs`, `down`) do not require exported
credentials or build variables. The default image tag is `local` and the default
bundle path is `./data-bundle`; these are convenience defaults, not production build
identities. Building without a full `SOURCE_REVISION` fails provenance generation,
and starting the API without a valid key fails settings validation (no default key).
If the stack used a nondefault image tag, export that revision again for commands
that create or recreate containers.

The Python 3.13 and uv base images are pinned by version and digest. The shared image
uses `uv sync --frozen --no-dev`, excludes Git history, raw data, local storage,
notebooks, credentials and host environments, and runs as a non-root user with a
read-only root filesystem. API keys are supplied at runtime, never baked into an
image. Keep environment files out of Git; Docker administrators can inspect container
environment values.

To rotate the key, replace only its entry in `.env`, then recreate the API container.
**Bash and PowerShell:**

```text
docker compose up -d --no-deps --force-recreate api
```

For a locally launched API, restart Uvicorn instead. Update Swagger/clients too;
the old key stops working after restart. Remove any stale environment override
before rotation. Key changes do not require rebuilding the image.

Training retains checkout validation for local development. Images instead include
`build-provenance.json`, generated from the actual packaged source, dependency,
configuration and dataset-metadata hashes, including Docker/Compose configuration.
Validation recursively checks Python source, including extra subpackage files,
before training; MLflow records `source=image-build`,
`build_revision`, and those hashes. The revision is declared build metadata, not a
cryptographic attestation that Git verified the image. Build only from reviewed,
clean source and trusted CI; never manufacture a fake Git checkout. CI requires a
clean checkout and compares every packaged manifest hash against the declared Git
commit before startup. Local checkouts (including Git worktrees) prefer Git lineage
even if a stale, Git-ignored `build-provenance.json` is present.

The Compose-only setting `PARKINSONS_HTTP_MLFLOW_HOSTS=mlflow:5000` allows exactly
that HTTP authority. Arbitrary remote hosts, other ports, IP ranges and wildcard
allowlists remain disallowed; the default outside Docker is still loopback-only
HTTP. This relaxation is only for the single-host Compose network.
The application uses a normal bridge network, not an `internal: true` network, so
Docker Desktop can publish the service ports to the host. Containers can make
outbound connections; this network is not an egress-isolation boundary.
Published ports bind to `127.0.0.1`; MLflow and the dashboard have no public-access
authentication. External access requires a separately reviewed TLS/access-control setup.

Bootstrap waits for MLflow with bounded retries, verifies/prepares the pinned data,
and reconciles pending promotion intents under this Compose project's promotion
lock. It trains only when there is no champion and validates the immutable champion
before finishing, including matching its dataset/split identities to the prepared
development snapshot.
An existing champion is preserved; startup does not automatically retrain or replace
it. Existing prepared data is checksum/configuration validated and reused without
re-reading `test.csv`. Corrupt, partial, or incompatible existing outputs fail startup
rather than being silently discarded. Stop the stack and investigate before manually
replacing persistent data or changing dataset/configuration identities.
Bootstrap logs the current startup phase and fixed operator-safe error messages;
arbitrary exception text, filesystem paths and SDK credentials are not echoed.

After bootstrap succeeds:
- MLflow: <http://127.0.0.1:5000>
- API docs: <http://127.0.0.1:8000/docs>
- Dashboard: <http://127.0.0.1:8501>

If upgrading from the internal-network configuration, recreate the network and
containers using the existing image and the same `SOURCE_REVISION`/bundle settings:

**Bash and PowerShell:**

```text
docker compose down
docker compose up -d --no-build --wait --wait-timeout 600
docker compose ps
```

Check host access with `curl --fail --connect-timeout 5 http://127.0.0.1:8000/health/live`
in Bash, or `Invoke-WebRequest http://127.0.0.1:8000/health/live` in PowerShell.

Do **not** add `--volumes`: named volumes retain datasets, MLflow metadata/artifacts,
and promotion state. `restart` or container recreation alone does not replace the
existing network. A healthy container is not proof of host access: `docker compose ps`
must show mappings such as `127.0.0.1:8000->8000/tcp`, not just `8000/tcp`.
Subsequent image builds package the updated Compose configuration into provenance.

Use the saved API key for requests. Bootstrap does not create prediction
traffic; the dashboard initially has an empty inference window. Synthetic inputs
remain confined to tests, including the isolated CI smoke test.

### Persistence, shutdown, and verification

Named volumes persist MLflow SQLite metadata/artifacts, raw/prepared application
data, and the shared promotion lock separately. Only MLflow accesses its database
volume; API/bootstrap coordinate through the lock volume, not SQLite internals.
The `promotion-lock` volume is scoped to this Compose project and is not the host
checkout's `storage/mlflow/` directory. Do not run host CLI and Compose automatic
promotion concurrently, and do not attempt to bridge their locks by pointing one
process at the other's file; use a single writer namespace.
Use `docker compose down` without `--volumes` to preserve state. The configured
30-second stop grace period is the supervisor's hard stop bound after termination;
interrupted promotion remains subject to the existing durable reconciliation policy.
Long-running services use `restart: unless-stopped`; bootstrap does not automatically
restart. Docker restart policies restart exited processes, not merely unhealthy ones,
and do not reapply Compose startup dependencies after a daemon restart. Prediction
still fails closed for pending promotions; rerun bootstrap to reconcile an interrupted
promotion before expecting readiness.

For a consistent backup, stop the entire stack so neither predictions, dashboard
reports, bootstrap nor training can write. Back up all named volumes together,
including the database and artifact directory, plus the data bundle and source
revision. Restart after copying; test restoration into an isolated Compose project.
Do not copy a live SQLite database independently from its artifacts.

CI caches the raw payload keyed by the Git pin and revalidates its size/SHA-256 on
every use. A cache miss still requires UCI availability; there is no fallback to
different data. CI builds/starts the stack in one Compose command from empty volumes,
checks the published MLflow/API/dashboard endpoints, and calls authenticated `/train`
and `/predict` through the host port. It verifies completed comparisons, model reloads,
promotion outcomes, request/prediction artifacts, and saved monitoring reports, then
reruns bootstrap and checks restart persistence. Retention on repeated training is a
normal success, not evidence that the process failed. A passing Python test suite alone
does not establish that image builds or Compose startup work; verify the hosted
container smoke job on a Docker-capable runner.

## MLflow tracking server

For native Linux/Bash, start the pinned server from the repository root in a
dedicated terminal. Windows/PowerShell uses the Compose setup instead; it starts
the same server inside a Linux container without running this shell script.

```bash
./scripts/start_mlflow.sh
```

The Bash script creates storage directories, runs the frozen uv environment, and
resolves all paths relative to the repository even when invoked from elsewhere.
Stop any server already using port 5000 before starting another instance.

Both tracking and registry metadata are explicitly routed to the same SQLite
database, overriding `MLFLOW_REGISTRY_STORE_URI`. The launcher rejects nonempty
`MLFLOW_READ_REPLICA_BACKEND_STORE_URI`, `MLFLOW_ARTIFACTS_ONLY`, and
`MLFLOW_ARTIFACTS_PRESIGNED_ONLY` settings; unset them first (including explicit
`false` values). Other environment settings are retained.

For isolated tests or another local store, only storage and port are configurable:

```bash
PARKINSONS_MLFLOW_STORAGE_DIR=/absolute/path/to/mlflow-test \
PARKINSONS_MLFLOW_PORT=5001 ./scripts/start_mlflow.sh
```

Relative storage paths resolve against the repository root. Changing the directory
selects a different database/artifact store; changing the port requires updating
client URIs. Only the default `storage/mlflow/` location is automatically Git-ignored.

Open <http://127.0.0.1:5000>. When working through Remote SSH, forward port 5000
instead of exposing the server publicly. This command runs in the foreground;
stop with Ctrl+C and rerun it to restart against the same persistent store. It is
not a boot-time service. No authentication is configured: keep it localhost-only.

`storage/mlflow/mlflow.db` contains run/registry metadata and
`storage/mlflow/artifacts/` contains models and reports. Both are ignored by Git
and are separate from DVC datasets. Absolute paths prevent working-directory
changes from selecting a different store. Keep both locations together; for a
simple consistent backup, stop the server and copy the entire `storage/mlflow/`
directory before restarting. Do not back up just the database or just artifacts,
or edit MLflow's internal tables.

In each native Linux/Bash client terminal, configure the same HTTP server explicitly:

```bash
export MLFLOW_TRACKING_URI="http://127.0.0.1:5000"
export MLFLOW_REGISTRY_URI="$MLFLOW_TRACKING_URI"
```

These exports apply to that shell; the training CLI and dashboard do not automatically
load `.env` (unlike API settings and Compose). Training
requires an explicit tracking URI and uses that same server for model loading;
there is no untracked-training/local-store fallback.

HTTP artifact serving means clients do not need a shared artifact-directory mount.
New experiments should have `mlflow-artifacts:/...` locations, not server-local
`file:` paths. Changing server options does not rewrite existing experiments'
artifact locations. This setup uses one SQLite-backed server and one worker;
multi-host deployment and high concurrency are outside the project scope.

The default test suite includes real HTTP integration tests for both project
pipelines, artifact bytes, model registry versions, fresh-process model loading,
restart persistence, and failure behavior. They start isolated temporary MLflow
servers through the same launcher with isolated storage/ports; they do not use
port 5000 or modify this development store. Run the full `uv run --frozen pytest`
for the normal quality gate, including
the 95% whole-project coverage requirement. Localhost subprocess/network
access is required. The tests use separate client/server working directories and
verify HTTP routing; they do not constitute a container mount-isolation test.

## Notebooks

Commit `.ipynb` files; nbstripout clears outputs on commit. Review and restage hook
changes. Configure nbdime once per clone for local notebook diffs and merges:

**Bash and PowerShell:**

```text
git config --local diff.jupyternotebook.command 'uv run --frozen git-nbdiffdriver diff'
git config --local merge.jupyternotebook.driver 'uv run --frozen git-nbmergedriver merge %O %A %B %L %P'
```

## Checks

**Linux/Bash** (full runtime/integration suite):

```bash
uv run --frozen pytest
uv run --frozen pre-commit run --all-files
uv pip check --python .venv/bin/python
```

**Windows/PowerShell** (host-side portability check only):

```powershell
uv run --frozen pytest --noconftest --no-cov tests/test_bundle_portability.py
uv pip check --python .venv/Scripts/python.exe
```

This focused Windows check is not a replacement for the full Linux coverage gate
or the Docker build/start checks in step 6.

Pytest enforces 95% coverage over `src/` and tests. Hooks format/lint Python, check
source and test types, strip notebook outputs, and check file hygiene. Stage new files before
running `--all-files`; review and restage automatic fixes.

### Continuous integration

`.github/workflows/ci.yml` runs these jobs on pull requests, pushes to `main`,
and manual dispatch:

- **Quality gates:** Python 3.13 and pinned uv/actions check lockfile consistency,
  frozen installation, dependency compatibility, requirements export, all pre-commit
  hooks, and the full pytest suite with the 95% source/test coverage gate.
- **Container smoke test:** builds/starts the real stack, exercises the published API
  and MLflow pipelines, checks inference/monitoring artifacts and restart persistence,
  and removes only its isolated test project's containers/volumes.
- **Windows bundle preparation:** checks host-side bundle creation and checksum
  rejection without importing POSIX locking or application services. It does not
  claim native Windows runtime support; the full coverage gate runs on Ubuntu.

Hook fixes or a stale export fail CI; the workflow does not commit fixes. Pytest uses
generated data and temporary MLflow servers. Container tests use the pinned UCI bundle
for training and synthetic prediction fixtures only inside that isolated test stack.
None of these jobs uses the development store or requires project credentials; CI generates
and masks its own API key. The container job needs Docker, image/package registries,
and UCI on a data-cache miss.

After successful GitHub runs, configure the repository's `main` branch
protection/ruleset to require both **Quality gates** and **Container smoke test** before merging.
The workflow file alone does not enable that enforcement. A manual dispatch is
available after the workflow exists on the default branch. For a first feature
branch, open a pull request to exercise it before merging.

## Project documents

- [Implementation plan](implementation-plan.md): remaining work and acceptance criteria.
- [AGENTS.md](../AGENTS.md): development rules.

## AI disclaimer

AI assistance has been used for planning, configuration, dependency compatibility
checks, and test implementation.

The used AI model was GPT-Sol 6.1 through an opencode harness, with some changes made by DeepSeek V4.1 Flash Free
when GPT was out of tokens.

The basic workflow used during the making of the project:

1) Iterated through a detailed implementation plan with the agent
2) composed AGENTS.md with code quality, implementation rules the agent should follow
loop, for every step in the implementation plan:
  3) Make planning agent give a detailed plan on the given feature
  4) Review the plan, suggest changes, iterate
  5) Make Build agent implement the changes
  6) Review output of the Build agent, both by me and a review agent
  7) Make changes, iterate, commit functional states manually, never by the agent


This was my first time using AI coding agents at this scale. Before I was mainly hand-coding projects
to build good fundamentals, and only used ai to research about what I was learning, suggest resources, fix bugs,
or a helper function here or there. I wanted to use this project as an opportunity to gain experience in ai-assisted
coding, given it was encouraged inside the project description.
