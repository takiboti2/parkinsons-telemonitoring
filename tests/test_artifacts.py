"""Bundled preprocessing source compatibility before model deserialization."""

from collections.abc import Callable
from pathlib import Path

import pytest
from mlflow.models import Model

from parkinsons_ml.artifacts import validate_preprocessing_source


@pytest.mark.parametrize(
    "problem",
    ["none", "training", "schema", "package", "missing", "missing_layout", "wrong_layout", "outside", "unrelated"],
)
def test_preprocessing_source_contract(
    tmp_path: Path,
    model_code: Callable[[Path], None],
    problem: str,
) -> None:
    root = tmp_path / "model"
    model_code(root)
    metadata = Model(flavors={"sklearn": {"code": "code"}})
    metadata.save(str(root / "MLmodel"))
    bundle = root / "code/parkinsons_ml"
    if problem in {"training", "schema", "package"}:
        name = "__init__.py" if problem == "package" else f"{problem}.py"
        with (bundle / name).open("a") as stream:
            stream.write("\n# changed implementation revision\n")
    elif problem == "missing":
        (bundle / "schema.py").unlink()
    elif problem in {"missing_layout", "wrong_layout"}:
        metadata.flavors["sklearn"] = {} if problem == "missing_layout" else {"code": "../outside"}
        metadata.save(str(root / "MLmodel"))
    elif problem == "outside":
        source = bundle / "schema.py"
        outside = tmp_path / "outside.py"
        outside.write_bytes(source.read_bytes())
        source.unlink()
        source.symlink_to(outside)
    elif problem == "unrelated":
        (bundle / "dashboard.py").write_text("# dashboard changes do not change preprocessing\n")
    if problem in {"none", "unrelated"}:
        assert validate_preprocessing_source(str(root)).flavors["sklearn"]["code"] == "code"
    else:
        with pytest.raises((ValueError, OSError)):
            validate_preprocessing_source(str(root))
