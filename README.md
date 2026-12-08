# Parkinson's Telemonitoring

Predict `motor_UPDRS` with scikit-learn `LinearRegression`, patient-disjoint
evaluation, MLflow tracking, an authenticated FastAPI API, and Streamlit/Evidently
monitoring. This is a semester project, **not a clinical diagnostic service**.

## 1. Prerequisites and source

Install **Git**, [uv](https://docs.astral.sh/uv/getting-started/installation/),
and **Docker with Compose ≥2.24**. On Windows, start Docker Desktop in **Linux
container** mode and use PowerShell, not `cmd.exe`. Leave ports 5000, 8000 and
8501 free; do not stop another user's services without permission.

Use a Git clone, not just an extracted submission ZIP: image provenance needs a
real commit. Check out the supplied revision if assessing a particular submission.

**Bash:**

```bash
git clone https://github.com/takiboti2/parkinsons-telemonitoring.git
cd parkinsons-telemonitoring
uv python install 3.13
uv sync --frozen
```

**PowerShell:**

```powershell
git clone https://github.com/takiboti2/parkinsons-telemonitoring.git
Set-Location parkinsons-telemonitoring
uv python install 3.13
uv sync --frozen
```

Stop if any command fails. Run subsequent commands from this repository root.
Application services run inside Linux containers; native Windows
training/API/bootstrap is unsupported. Host-side bundle preparation works on Windows.

## 2. Choose your data path

### A. Fresh download from UCI

Follow the [Bash or PowerShell download commands](documents/operations-reference.md#2a-fresh-data-download-the-pinned-original-from-uci).
They obtain the original dataset using the committed URL and verify its size,
SHA-256 and DVC MD5 before writing `data/raw/parkinsons_updrs.csv`.
An existing raw file is preserved.

Then create the offline bundle (**same command in Bash and PowerShell**):

```text
uv run --frozen python -m parkinsons_ml.deployment bundle --directory ./data-bundle
```

If you already have the canonical raw CSV, skip the download. If a trusted provider
supplies a valid `data-bundle/`, skip bundle creation too. Bundle creation refuses
to overwrite an existing destination; do not delete data just to rerun it.

Continue at step 3. Docker prepares the cleaned data and patient-disjoint splits.

### B. Existing cleaned and split files

To reuse a split, obtain the **complete matching prepared directory**:

```text
train.csv
test.csv
manifest.json
split_assignments.csv
validation_summary.json
cleaning_events.csv
```

**`train.csv` and `test.csv` alone are insufficient.** Ask the provider for the
companion metadata, or use path A to regenerate a validated snapshot. Do not invent
metadata, concatenate the CSVs, or resplit them.

A new Docker installation also requires the verified raw-data `data-bundle/`
from the provider or path A. The current bootstrap validates original-data lineage
even when prepared files are supplied. With both supplied, no UCI download is needed.

Continue through steps 3–4, then use the prepared-data startup in step 5.
Do not rerun preparation if you intend to preserve the supplied split.

## 3. Save an API key

**Bash and PowerShell:**

```text
uv run --frozen python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Paste the result into a repository-root `.env` file using an editor, preserving any
existing entries:

```dotenv
PARKINSONS_API_KEY=<paste-the-generated-key-here>
```

Keep it private and reuse it. On Linux/Bash, run `chmod 600 .env`; do not run
`chmod` in PowerShell. `.env` is ignored by Git and excluded from the image.
If you previously exported the key, remove that override to use `.env`:

- **Bash:** `unset PARKINSONS_API_KEY`
- **PowerShell:** `Remove-Item Env:PARKINSONS_API_KEY -ErrorAction SilentlyContinue`

## 4. Configure the build

Use a clean committed checkout; preserve pending work rather than discarding it.
These commands do not commit anything. Keep the same terminal for startup.

**Bash:**

```bash
test -z "$(git status --porcelain)" || { echo "Use a clean checkout"; exit 1; }
export SOURCE_REVISION="$(git rev-parse HEAD)"
export DATA_BUNDLE_DIR="$(pwd)/data-bundle"
docker compose config --quiet
```

**PowerShell:**

```powershell
if (git status --porcelain) { throw "Use a clean checkout." }
$env:SOURCE_REVISION = (git rev-parse HEAD).Trim()
$env:DATA_BUNDLE_DIR = (Resolve-Path ./data-bundle).Path
docker compose config --quiet
if ($LASTEXITCODE -ne 0) { throw "Compose configuration failed." }
```

Use your supplied bundle's absolute path if it is elsewhere. Never invent a
revision. In a new terminal, set these variables again before recreating containers.

## 5. Start

**Fresh data — Bash and PowerShell:**

```text
docker compose up --build --wait --wait-timeout 600
```

**Existing complete prepared snapshot:** build with `docker compose build`, then
follow the [one-time Bash/PowerShell snapshot import](documents/operations-reference.md#5b-import-an-existing-prepared-snapshot-then-start)
into a **new, unused** application volume before running
`docker compose up --wait --wait-timeout 600`. Host `data/processed/` is not
automatically mounted into Docker. Do not import over an existing installation.

Bootstrap verifies data, prepares it only if absent, and trains only if no champion
exists. First startup may take several minutes. A failed bootstrap blocks the API
and dashboard; inspect the logs rather than bypassing validation.

## 6. Verify and use

**Bash and PowerShell:**

```text
docker compose ps -a
docker compose logs --no-color bootstrap
```

Bootstrap should have exited successfully; the three services should be healthy.

| Service | Address |
| --- | --- |
| MLflow runs/models | http://127.0.0.1:5000 |
| API / Swagger | http://127.0.0.1:8000/docs |
| Streamlit dashboard | http://127.0.0.1:8501 |

Check API readiness:

**Bash:** `curl --fail http://127.0.0.1:8000/health/ready`

**PowerShell:** `Invoke-WebRequest http://127.0.0.1:8000/health/ready`

In Swagger, select **Authorize** and enter your saved API key. `POST /train`
runs a comparison; inspect its separate promotion result. Do not automatically
retry a timed-out training request.

The dashboard initially has no prediction traffic. Submit development rows
without manually constructing a request (**Bash and PowerShell**):

```text
docker compose exec -T api python -m parkinsons_ml.predict_rows --start-row 1 --end-row 50
```

The client sends predictors only and uses the container's API key. MLflow records
the predictions; the dashboard can generate/save monitoring reports.
This development traffic is **not independent performance or drift evidence**.
Never use `test.csv` for tuning, promotion, prediction traffic, or monitoring.

## Restart, stop, and troubleshoot

Use these individually as needed; they work in **Bash and PowerShell**:

```text
docker compose logs --no-color
docker compose restart api dashboard
docker compose down
docker compose up -d --wait --wait-timeout 600
```

`down` preserves named volumes. **Do not add `--volumes`** unless deliberately
destroying that installation. For a new source revision, repeat steps 4–5 without
reimporting prepared data.

Keep one API worker/replica. Host CLI and Compose use different physical promotion
locks: do not run automatic promotion from both against the same registry.
Ports are localhost-only; MLflow/dashboard are not publicly authenticated.

## Development and further documentation

- [Operational/development reference](documents/operations-reference.md):
  native Linux setup, DVC, model/evaluation policy, API examples, monitoring,
  promotion recovery, backups, checks/CI, and the AI-assistance disclosure.
- [Data dictionary and processing policy](documents/data-dictionary.md).
- [Remaining implementation work](documents/implementation-plan.md).
- [Development rules](AGENTS.md).

**Linux/Bash full checks:**

```bash
uv run --frozen pytest
uv run --frozen pre-commit run --all-files
```

**Windows/PowerShell host-side check:**

```powershell
uv run --frozen pytest --noconftest --no-cov tests/test_bundle_portability.py
```

The Windows check does not replace Linux's 95% coverage gate or actual Docker
build/start verification.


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
