# Implementation plan

## 1. Establish the application foundation

- The installable `src/parkinsons_ml/` package includes data, training, API,
  monitoring/dashboard, build provenance and bootstrap modules.
- Typed API settings cover MLflow, API authentication, and batch limits; data/parameter
  paths remain server-owned. Add monitoring configuration only as needed.
- GitHub Actions covers hooks, tests, coverage, lock/export consistency, dependency
  compatibility, and container deployment checks. Verify hosted runs and require
  both Quality gates and Container smoke test before merging.

## 2. Reproducible data preparation

The single `prepare` stage, canonical schema, cleaning audit, train/test assignments,
grouped folds, descriptive extreme flags, and staged artifact publication are implemented.
Training now logs preparation reports/identities and selected-feature monitoring
references. See README for commands and the data dictionary for policy. Remaining:

- Review and commit DVC metadata with code; publish data to the approved remote and
  verify empty-cache recovery whenever dataset or preparation identities change.

## 3. Start MLflow as the authoritative store

- Localhost MLflow setup with persistent SQLite metadata and HTTP-served local
  artifacts is documented in README. Real HTTP artifact/model round-trip,
  registry, restart, and failure integration tests cover the existing pipelines.
- The dashboard uses MLflow directly; Compose persists the same SQLite/artifact
  storage design in named volumes. Verify deployed persistence through the smoke job.
- Use MLflow for training records, model registry, inference batches, and monitoring
  reports. Do not introduce a separate audit database or monitoring API.
- Tag records with their purpose, dataset/schema identity, and relevant timestamps
  so training, inference, and monitoring runs can be queried separately.

## 4. Integrate the shared experimentation function

The synchronous `tracking.run_experiment` implements saved-fold comparison,
pooled out-of-fold selection, all-configuration refits, HTTP MLflow logging/reload
checks, and typed results. `experimentation` owns evaluation and `training` owns
pipeline construction. See README for the module boundaries, CLI, and policy.

- Deployment bootstrap and `/train` reuse this function directly, without invoking the CLI.
- Git-free source-layout images now validate build provenance. Installed wheels
  without the approved layout/provenance remain unsupported.
- Implement a separate final-test assessment operation; keep test data out of
  experimentation, tuning, and promotion decisions.
- Capture genuine development-system run evidence when running real-data experiments;
  integration tests use generated datasets and temporary tracking servers.

## 5. Integrate champion selection with serving

Automatic strict-MAE promotion, immutable registry validation, a promotion-only
single-host guard, alias rollback, and limited interrupted-update reconciliation
are implemented. See README for configuration, audit records, and limitations.

- Prediction resolves `champion` once per batch and loads that exact version.
  Add an immutable-version cache only if measured latency requires it; keep the alias
  as the sole deployment pointer.
- The dashboard exposes saved promotion decisions separately from training results.
- Capture genuine operational evidence and document reviewed manual alias changes
  without bypassing unresolved promotion intents or comparability checks.

## 6. Expose training and logged prediction through FastAPI

Authenticated synchronous training/prediction, bounded bodies/batches, the single-worker
busy guard, health endpoints, Swagger examples, immutable champion loading, and
required inference logging are implemented. See README for startup, contracts, and limitations.

- Capture genuine development-system API request/training/prediction evidence.
- Compose CI checks published API health, authentication, training, and prediction.

## 7. Build monitoring directly from MLflow

Bounded MLflow cohort loading, verified pre-imputation development references,
on-demand Evidently reporting, required report persistence, and the thin Streamlit
dashboard are implemented. See README for startup, limits, and interpretation.
Synthetic data is confined to tests; no demonstration generator or traffic is added.

- Capture genuine dashboard/monitoring evidence using actual completed inference runs.
- Compose checks dashboard health and binds its published port to localhost;
  public access would require separately reviewed authentication/TLS controls.
- Performance monitoring remains unavailable until a suitable ground-truth label
  collection/join policy is specified. Never infer performance loss or trigger
  promotion from drift alone.

## 8. Make deployment reproducible with Compose

Pinned shared images, three services, one-shot bootstrap, verified offline bundle
delivery, hash-bound image provenance, scoped Compose HTTP routing, persistent volumes,
health dependencies and a container smoke CI job are implemented. See README for
setup, trust boundaries and consistent manual backups. Remaining:

- Verify image builds, one-command empty-volume startup, published endpoint access,
  and restart preservation on a Docker-capable runner. Python/HTTP tests alone
  are not substitutes for a passing hosted container smoke job.
- Capture genuine running-system evidence after the deployed services have been verified.

## 9. Verify and document the operational system

Behavioral tests cover preparation/leakage, serialization, promotion rejection/recovery,
API contracts, required logging, monitoring, and the development-row client. Real HTTP
integration tests verify repeated `/train` retention and persisted inference/report
artifacts. Existing gates cover all source/tests at 95% minimum coverage, strict
Pyright, Flake8, and formatting without broad suppressions.

The Compose smoke job builds/starts in one command, exercises authenticated `/train`
and `/predict` through published ports, validates completed runs/model artifacts and
promotion outcomes, and checks inference/report persistence after restart. README
documents current setup, both CI jobs, dataset provenance, AI assistance, and material
limitations; `AGENTS.md` remains the development-rules reference.

Remaining verification/manual work:

- Run final quality gates and obtain passing hosted results for both CI jobs at the
  reviewed revision; enable required checks through GitHub branch rules.
- Verify DVC metadata/remote recovery and version identities without discarding the
  working data or sending final-test data through prediction/monitoring.
- Capture genuine MLflow, API, Docker, Streamlit/Evidently, and test/coverage screenshots
  under `screenshots/`, and provide the preprocessed export with version identities.
  Screenshot capture and submission-package preparation are outside this code change.
