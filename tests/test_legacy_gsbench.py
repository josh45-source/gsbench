"""The final gsbench release (legacy/gsbench) re-exports genopick with a deprecation warning."""

import os
import re
import subprocess
import sys
from pathlib import Path

import genopick

LEGACY = Path(__file__).resolve().parents[1] / "legacy" / "gsbench"


def _run(code: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(LEGACY / "src")}
    return subprocess.run(
        [sys.executable, *args, "-c", code] if code else [sys.executable, *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _pyproject_value(key: str) -> str:
    text = (LEGACY / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(rf'^{key} = "([^"]+)"', text, re.MULTILINE).group(1)


def test_import_warns_and_reexports_genopick():
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import gsbench\n"
        "import genopick, genopick.models, genopick.models.gblup\n"
        "from gsbench.models import GBLUP\n"
        "import gsbench.models.gblup\n"
        "from gsbench.cli import app\n"
        "assert any(w.category is FutureWarning and 'genopick' in str(w.message) for w in caught)\n"
        "assert gsbench.models is genopick.models\n"
        "assert GBLUP is genopick.models.GBLUP\n"
        "assert gsbench.models.gblup is genopick.models.gblup\n"
        "assert app is genopick.cli.app\n"
        "print(gsbench.__version__)\n"
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == _pyproject_value("version")


def test_python_m_gsbench_cli_runs_genopick():
    proc = _run("", "-m", "gsbench.cli", "list-models")
    assert proc.returncode == 0, proc.stderr
    assert "deprecated" in proc.stderr
    assert "GBLUP" in proc.stdout


def test_metadata_points_at_genopick():
    text = (LEGACY / "pyproject.toml").read_text(encoding="utf-8")
    assert _pyproject_value("name") == "gsbench"
    major, minor = genopick.__version__.split(".")[:2]
    assert f'"genopick>={major}.{minor}.0"' in text
    assert 'gsbench = "genopick.cli:gsbench_alias"' in text
    assert "moved to genopick" in (LEGACY / "README.md").read_text(encoding="utf-8")
