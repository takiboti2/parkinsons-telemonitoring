"""Host-side bundle creation must not load Linux-only application services."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("corrupt", [False, True])
def test_bundle_cli_without_runtime_imports(tmp_path: Path, corrupt: bool) -> None:
    root = tmp_path / "submission with spaces"
    raw = root / "data/raw/parkinsons_updrs.csv"
    raw.parent.mkdir(parents=True)
    (root / "documents").mkdir()
    payload = b"synthetic test data\n"
    metadata = {
        "format_version": 1,
        "filename": raw.name,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "dvc_md5": hashlib.md5(payload, usedforsecurity=False).hexdigest(),
    }
    (root / "documents/data-bundle.json").write_text(json.dumps(metadata))
    (root / "data/raw/parkinsons_updrs.csv.dvc").write_text(
        f"outs:\n- md5: {metadata['dvc_md5']}\n  size: {len(payload)}\n"
    )
    raw.write_bytes(b"x" * len(payload) if corrupt else payload)
    script = """
import importlib.abc
import pathlib
import sys

class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"fcntl", "mlflow", "pandas", "sklearn"} or fullname in {
            "parkinsons_ml.inference", "parkinsons_ml.promotion",
            "parkinsons_ml.tracking", "parkinsons_ml.experimentation", "parkinsons_ml.data",
        }:
            raise AssertionError("Bundle imported runtime dependency: " + fullname)

sys.meta_path.insert(0, NoRuntime())
from parkinsons_ml import deployment
deployment.ROOT = pathlib.Path(sys.argv[1])
sys.argv = ["deployment", "bundle", "--directory", str(deployment.ROOT / "data-bundle")]
deployment.main()
"""
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script, str(root)], env=environment, capture_output=True, text=True, timeout=30
    )
    bundle = root / "data-bundle"
    if corrupt:
        assert result.returncode == 1, result.stderr
        assert "checksum" in result.stderr
        assert not bundle.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (bundle / raw.name).read_bytes() == payload
        assert json.loads((bundle / "manifest.json").read_bytes()) == metadata
