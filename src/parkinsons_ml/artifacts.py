"""Scoped local files and import paths for serialized model operations."""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from mlflow.models import Model


def validate_preprocessing_source(directory: str) -> Model:
    """Reject bundled custom preprocessing that differs from the serving package.

    MLflow adds bundled code to sys.path, but Python may already have imported
    these modules. Matching their source is required before deserialization;
    signature/schema checks alone cannot establish implementation compatibility.
    """
    root = Path(directory).resolve()
    metadata = Model.load(str(root / "MLmodel"))
    if metadata.flavors.get("sklearn", {}).get("code") != "code":
        raise ValueError("Model must bundle its preprocessing source in the approved code layout")
    # This is the current custom-preprocessing dependency set; extend it if
    # training/schema start importing additional application implementation modules.
    for name in ("__init__.py", "schema.py", "training.py"):
        bundled = (root / "code/parkinsons_ml" / name).resolve()
        if not bundled.is_relative_to(root):
            raise ValueError("Model preprocessing source escapes the downloaded artifact")
        if bundled.read_bytes() != (Path(__file__).resolve().parent / name).read_bytes():
            raise ValueError("Model preprocessing source differs from the running application; retrain before serving")
    return metadata


@contextmanager
def artifact_workspace() -> Generator[str]:
    """Clean downloads and SDK-added paths; callers must serialize model operations."""
    previous_path = list(sys.path)
    with TemporaryDirectory(prefix="parkinsons-artifacts-") as directory:
        try:
            yield directory
        finally:
            # Keep code/files alive through prediction, then remove their import
            # paths before deleting files. This does not sandbox deserialization.
            sys.path[:] = previous_path
