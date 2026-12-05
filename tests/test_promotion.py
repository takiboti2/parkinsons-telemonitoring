"""Promotion contracts and failure boundaries independent of server availability."""

import json
from collections.abc import Callable
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, RESOURCE_DOES_NOT_EXIST
from mlflow.tracking import MlflowClient

from parkinsons_ml import artifacts, inference, promotion, tracking
from parkinsons_ml.experimentation import (
    ComparisonResult,
    ConfigurationResult,
    Metrics,
    PromotionConfig,
    PromotionResult,
    TrainConfig,
    training_config,
)
from parkinsons_ml.training import build_pipeline


@pytest.fixture
def comparison() -> ComparisonResult:
    child = ConfigurationResult(
        "baseline", ("age", "sex", "test_time"), "child", "models:/m-example", Metrics(1.0, 1.0, 0.0, None)
    )
    return ComparisonResult("parent", (child,), child, "dataset", "split")


@pytest.mark.parametrize(
    "settings",
    [
        None,
        [],
        {"enabled": "true"},
        {"enabled": 1},
        {"unknown": True},
        {"registered_model_name": ""},
        {"registered_model_name": "a/b"},
    ],
)
def test_invalid_promotion_config(settings: object) -> None:
    with pytest.raises(ValueError):
        training_config({"experiment_name": "test", "promotion": settings})


def test_promotion_config_defaults() -> None:
    assert not training_config({"experiment_name": "test"}).promotion.enabled
    config = training_config({"experiment_name": "test", "promotion": {"enabled": True}})
    assert config.promotion == PromotionConfig(True, "motor-updrs")
    with pytest.raises(ValueError, match="validated PromotionConfig"):
        TrainConfig("test", config.feature_sets, cast(PromotionConfig, {}))


def test_disabled_and_busy_do_not_touch_registry(
    comparison: ComparisonResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(promotion, "PROMOTION_LOCK_TIMEOUT", 0.0)
    client = cast(MlflowClient, MagicMock(spec=MlflowClient))
    assert promotion.promote_winner(client, comparison, PromotionConfig(), tmp_path / "lock").decision == "disabled"
    assert not cast(MagicMock, client).mock_calls
    with promotion.promotion_lock(tmp_path / "lock"):
        result = promotion.promote_winner(client, comparison, PromotionConfig(True), tmp_path / "lock")
        assert result.reason == "promotion_busy"
    assert not cast(MagicMock, client).mock_calls
    # Exception teardown must release the guard for a subsequent process/operation.
    with pytest.raises(RuntimeError):
        with promotion.promotion_lock(tmp_path / "lock"):
            raise RuntimeError("aborted")
    with promotion.promotion_lock(tmp_path / "lock"):
        pass


def test_promotion_waits_for_readiness_reader(
    comparison: ComparisonResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = tmp_path / "promotion.lock"
    monkeypatch.setattr(tracking, "PROMOTION_LOCK", lock)
    reading, release_reader, waiting = Event(), Event(), Event()
    reader = MagicMock(spec=MlflowClient)
    reader.get_registered_model.return_value.tags = {}
    reader.get_registered_model.return_value.aliases = {"champion": "1"}
    reader.get_model_version.return_value.status = "READY"

    def get_model(name: str) -> object:
        reading.set()
        if not release_reader.wait(timeout=5):
            raise TimeoutError("Test reader was not released")
        return reader.get_registered_model.return_value

    reader.get_registered_model.side_effect = get_model
    writer = MagicMock(spec=MlflowClient)
    writer.get_registered_model.return_value.tags = {}
    sleep = time.sleep

    def observe_wait(delay: float) -> None:
        waiting.set()
        sleep(delay)

    def assess(
        client: MlflowClient,
        result: ComparisonResult,
        config: PromotionConfig,
        initial: PromotionResult,
    ) -> PromotionResult:
        # The writer must own the exclusive guard before eligibility/registry work.
        with pytest.raises(BlockingIOError):
            with promotion.promotion_lock(lock, shared=True):
                pytest.fail("A reader entered during exclusive promotion")
        return PromotionResult("retained", "assessed_after_reader", config.registered_model_name)

    monkeypatch.setattr(promotion.time, "sleep", observe_wait)
    monkeypatch.setattr(promotion, "promote_locked", assess)
    with ThreadPoolExecutor(max_workers=2) as workers:
        ready = workers.submit(inference.resolve_champion, reader, "motor-updrs")
        try:
            assert reading.wait(timeout=5)
            promoting = workers.submit(
                promotion.promote_winner,
                writer,
                comparison,
                PromotionConfig(True),
                lock,
            )
            assert waiting.wait(timeout=5)
            assert not promoting.done()
            writer.get_registered_model.assert_not_called()
        finally:
            release_reader.set()
        assert ready.result(timeout=5).status == "READY"
        result = promoting.result(timeout=5)
    assert result.decision == "retained" and result.reason == "assessed_after_reader"
    writer.get_registered_model.assert_called_once_with("motor-updrs")


@pytest.mark.parametrize("shared", [False, True])
def test_promotion_deadline_preserves_registry_and_releases_lock(
    shared: bool,
    comparison: ComparisonResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = tmp_path / "promotion.lock"
    monkeypatch.setattr(promotion, "PROMOTION_LOCK_TIMEOUT", 0.05)
    client = MagicMock(spec=MlflowClient)
    with ThreadPoolExecutor(max_workers=1) as workers:
        with promotion.promotion_lock(lock, shared=shared):
            pending = workers.submit(promotion.promote_winner, client, comparison, PromotionConfig(True), lock)
            result = pending.result(timeout=2)
    assert result.decision == "failed" and result.reason == "promotion_busy" and result.run_id is None
    assert not client.mock_calls
    with promotion.promotion_lock(lock):
        pass


@pytest.mark.parametrize("timeout", [-1.0, float("inf"), float("nan")])
def test_invalid_lock_deadline_is_rejected(tmp_path: Path, timeout: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        with promotion.promotion_lock(tmp_path / "promotion.lock", timeout=timeout):
            pytest.fail("An invalid timeout must not acquire the guard")


def test_promotion_does_not_enter_registry_after_acquisition_deadline(
    comparison: ComparisonResult,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0

    def oversleep(delay: float) -> None:
        nonlocal now
        now = promotion.PROMOTION_LOCK_TIMEOUT + 1

    # Simulate the process being descheduled across its deadline. The lock would
    # be available on a second attempt, but promotion must not start late.
    acquire = MagicMock(side_effect=[BlockingIOError(), None])
    monkeypatch.setattr(promotion.fcntl, "flock", acquire)
    monkeypatch.setattr(promotion.time, "monotonic", lambda: now)
    monkeypatch.setattr(promotion.time, "sleep", oversleep)
    client = MagicMock(spec=MlflowClient)
    result = promotion.promote_winner(client, comparison, PromotionConfig(True), tmp_path / "promotion.lock")
    assert result.reason == "promotion_busy" and result.run_id is None
    assert acquire.call_count == 1
    assert not client.mock_calls


def test_missing_champion_is_not_an_outage() -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.side_effect = MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
    assert promotion.champion_version(client, "model") is None
    promotion.reconcile(client, "model")
    client.get_registered_model.side_effect = MlflowException("outage", error_code=INTERNAL_ERROR)
    with pytest.raises(MlflowException):
        promotion.champion_version(client, "model")
    with pytest.raises(MlflowException):
        promotion.reconcile(client, "model")


@pytest.mark.parametrize(
    "problem",
    [
        "unfinished_child",
        "no_parent",
        "unfinished_parent",
        "not_winner",
        "missing_identity",
        "mismatched_identity",
        "missing_score",
        "nan",
        "negative",
    ],
)
def test_invalid_authoritative_evaluation(problem: str) -> None:
    client = MagicMock(spec=MlflowClient)
    tags = {key: key for key in promotion.IDENTITIES}
    child = MagicMock()
    child.info.status = "FINISHED"
    child.data.tags = {**tags, "mlflow.parentRunId": "parent"}
    child.data.params = {"features": '["age"]'}
    child.data.metrics = {"oof_mae": 1.0}
    parent = MagicMock()
    parent.info.status = "FINISHED"
    parent.data.tags = {**tags, "winner_run_id": "child"}
    if problem == "unfinished_child":
        child.info.status = "FAILED"
    elif problem == "no_parent":
        del child.data.tags["mlflow.parentRunId"]
    elif problem == "unfinished_parent":
        parent.info.status = "RUNNING"
    elif problem == "not_winner":
        parent.data.tags["winner_run_id"] = "other"
    elif problem == "missing_identity":
        del child.data.tags["dataset_id"]
    elif problem == "mismatched_identity":
        parent.data.tags["split_id"] = "different"
    elif problem == "missing_score":
        child.data.metrics = {}
    else:
        child.data.metrics["oof_mae"] = np.nan if problem == "nan" else -1.0
    client.get_run.side_effect = {"child": child, "parent": parent}.__getitem__
    with pytest.raises(ValueError):
        promotion.evaluation_record(client, "child")


def test_unresolved_intent_blocks_new_work(
    comparison: ComparisonResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = cast(MlflowClient, MagicMock(spec=MlflowClient))

    def broken(client: MlflowClient, name: str) -> None:
        raise ConnectionError("unreachable")

    monkeypatch.setattr(promotion, "reconcile", broken)
    result = promotion.promote_winner(client, comparison, PromotionConfig(True), tmp_path / "lock")
    assert not result.confirmed and result.decision == "failed"
    assert not cast(MagicMock, client).mock_calls


def test_unavailable_audit_does_not_claim_promotion(comparison: ComparisonResult, tmp_path: Path) -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.tags = {}
    client.get_run.side_effect = ConnectionError("unreachable")
    result = promotion.promote_winner(client, comparison, PromotionConfig(True), tmp_path / "lock")
    assert result.decision == "failed" and result.run_id is None
    client.set_registered_model_alias.assert_not_called()


def test_lock_filesystem_failure_is_reported(comparison: ComparisonResult, tmp_path: Path) -> None:
    client = cast(MlflowClient, MagicMock(spec=MlflowClient))
    occupied = tmp_path / "file"
    occupied.write_text("not a directory")
    result = promotion.promote_winner(client, comparison, PromotionConfig(True), occupied / "lock")
    assert result.decision == "failed" and "FileExistsError" in result.reason


@pytest.mark.parametrize("old,new", [(None, "bad"), ("bad", "2"), ("0", "2"), (None, "0")])
def test_invalid_recovery_record_stays_blocked(old: str | None, new: str, tmp_path: Path) -> None:

    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.tags = {promotion.PENDING: "audit"}
    intent = tmp_path / "intent.json"
    intent.write_text(json.dumps({"registered_model_name": "model", "previous_version": old, "candidate_version": new}))
    client.download_artifacts.return_value = str(intent)
    with pytest.raises(ValueError, match="Invalid outstanding"):
        promotion.reconcile(client, "model")
    client.delete_registered_model_tag.assert_not_called()


def test_external_alias_is_never_overwritten() -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.aliases = {"champion": "external"}
    with pytest.raises(RuntimeError, match="outside"):
        promotion.restore_alias(client, "model", "1", "2")
    client.set_registered_model_alias.assert_not_called()
    client.delete_registered_model_alias.assert_not_called()


def test_uncertain_audit_remains_pending() -> None:
    client = MagicMock(spec=MlflowClient)
    result = PromotionResult("failed", "rollback_unconfirmed", "model", run_id="audit", confirmed=False)
    promotion.finish(client, result)
    client.set_tag.assert_any_call("audit", "state", "pending")


@pytest.mark.parametrize(
    "problem",
    [
        "none",
        "not_pipeline",
        "selection",
        "signature",
        "checksum",
        "columns",
        "refit_columns",
        "missing_predictions",
        "nonfinite",
        "wrong_predictions",
    ],
)
def test_immutable_version_validation(
    problem: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_code: Callable[[Path], None],
) -> None:
    client = MagicMock(spec=MlflowClient)
    inputs = pd.DataFrame({"age": [50.0, 60.0, 70.0]})
    pipeline = build_pipeline(("age",))
    pipeline.fit(inputs, [1.0, 2.0, 3.0])
    expected = pd.DataFrame({"prediction": pipeline.predict(inputs)})
    if problem == "columns":
        inputs = inputs.rename(columns={"age": "motor_updrs"})
    elif problem == "refit_columns":
        expected = expected.rename(columns={"prediction": "other"})
    elif problem == "missing_predictions":
        expected = expected.iloc[:1]
    elif problem == "nonfinite":
        expected["prediction"] = np.nan
    elif problem == "wrong_predictions":
        expected["prediction"] += 1
    reference = tmp_path / "reference.csv"
    predictions = tmp_path / "refit.csv"
    identity = tmp_path / "identity.json"
    inputs.to_csv(reference, index=False)
    expected.to_csv(predictions, index=False)
    identity.write_text(
        json.dumps({"sha256": "bad" if problem == "checksum" else promotion.digest(reference.read_bytes())})
    )
    paths = {
        "monitoring/reference.csv": str(reference),
        "monitoring/identity.json": str(identity),
        "predictions/refit.csv": str(predictions),
    }

    downloads: list[Path] = []

    def download(run_id: str, path: str, directory: str) -> str:
        assert Path(directory).is_dir()
        local = Path(directory) / Path(path).name
        local.write_bytes(Path(paths[path]).read_bytes())
        return str(local)

    client.download_artifacts.side_effect = download

    def load(uri: str) -> object:
        sys.path.insert(0, str(Path(uri) / "code"))
        return None if problem == "not_pipeline" else pipeline

    info = MagicMock()
    info.flavors = {"sklearn": {"code": "code"}}
    info.signature.inputs.input_names.return_value = ["sex"] if problem == "signature" else ["age"]

    def model_info(uri: str) -> object:
        return info

    def download_model(*, artifact_uri: str, dst_path: str) -> str:
        assert artifact_uri == "models:/model/1"
        downloads.append(Path(dst_path))
        model_code(Path(dst_path))
        return dst_path

    monkeypatch.setattr(promotion, "download_artifacts", download_model)
    monkeypatch.setattr(promotion, "load_model", load)
    monkeypatch.setattr(artifacts.Model, "load", model_info)
    record = promotion.EvaluationRecord(1.0, {}, ("sex",) if problem == "selection" else ("age",))
    previous_path = list(sys.path)
    if problem == "none":
        promotion.validate_version(client, "model", "1", "run", record)
    else:
        with pytest.raises((ValueError, AssertionError)):
            promotion.validate_version(client, "model", "1", "run", record)
    assert sys.path == previous_path and all(not path.exists() for path in downloads)


def test_rollback_must_verify_restoration() -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.aliases = {"champion": "2"}
    with pytest.raises(RuntimeError, match="Rollback could not be confirmed"):
        promotion.restore_alias(client, "model", "1", "2")


@pytest.mark.parametrize("current", ["1", "3"])
def test_completed_intent_disagreement_is_not_cleared(tmp_path: Path, current: str) -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.tags = {promotion.PENDING: "audit"}
    client.get_registered_model.return_value.aliases = {"champion": current}
    client.get_run.return_value.data.tags = {"state": "complete", "decision": "promoted"}
    path = tmp_path / "intent.json"
    path.write_text(json.dumps({"registered_model_name": "model", "previous_version": "1", "candidate_version": "2"}))
    client.download_artifacts.return_value = str(path)
    with pytest.raises(RuntimeError, match="disagrees"):
        promotion.reconcile(client, "model")
    client.delete_registered_model_tag.assert_not_called()


def test_reconciliation_requires_durable_rollback_request(tmp_path: Path) -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_registered_model.return_value.tags = {promotion.PENDING: "audit"}
    client.get_registered_model.return_value.aliases = {"champion": "2"}
    client.get_run.return_value.data.tags = {"state": "pending", "decision": "promoted"}
    intent = tmp_path / "intent.json"
    intent.write_text(json.dumps({"registered_model_name": "model", "previous_version": "1", "candidate_version": "2"}))
    client.download_artifacts.return_value = str(intent)
    client.set_tag.side_effect = ConnectionError("rollback intent was not acknowledged")
    with pytest.raises(ConnectionError):
        promotion.reconcile(client, "model")
    client.set_tag.assert_called_once_with("audit", promotion.ROLLBACK_REQUESTED, "true")
    client.set_registered_model_alias.assert_not_called()
    client.delete_registered_model_alias.assert_not_called()
    client.log_dict.assert_not_called()
    client.delete_registered_model_tag.assert_not_called()


@pytest.mark.parametrize("old", [None, "1"])
def test_requested_rollback_overrides_partially_rewritten_complete_audit(tmp_path: Path, old: str | None) -> None:
    client = MagicMock(spec=MlflowClient)
    aliases = {"champion": "2"}
    client.get_registered_model.return_value.tags = {promotion.PENDING: "audit"}
    client.get_registered_model.return_value.aliases = aliases
    client.get_run.return_value.data.tags = {
        "state": "complete",
        "decision": "failed",
        promotion.ROLLBACK_REQUESTED: "true",
    }
    intent = tmp_path / "intent.json"
    intent.write_text(json.dumps({"registered_model_name": "model", "previous_version": old, "candidate_version": "2"}))
    client.download_artifacts.return_value = str(intent)

    def set_alias(name: str, alias: str, version: str) -> None:
        aliases[alias] = version

    def delete_alias(name: str, alias: str) -> None:
        aliases.pop(alias)

    client.set_registered_model_alias.side_effect = set_alias
    client.delete_registered_model_alias.side_effect = delete_alias
    promotion.reconcile(client, "model")
    assert aliases.get("champion") == old
    client.set_terminated.assert_called_once_with("audit", "FAILED")
    client.set_tag.assert_any_call("audit", "state", "complete")
    client.delete_registered_model_tag.assert_called_once_with("model", promotion.PENDING)
