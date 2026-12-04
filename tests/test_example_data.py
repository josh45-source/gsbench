from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from genopick.cli import _DATA_DIR

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "simulate_example_data.py"


def test_simulation_script_reproduces_bundled_data(tmp_path):
    runpy.run_path(str(_SCRIPT))["main"](tmp_path)
    # Compare parsed values, not bytes: git may convert line endings on checkout.
    for name in ("example_geno.csv", "example_pheno.csv"):
        regenerated = pd.read_csv(tmp_path / name, index_col=0)
        bundled = pd.read_csv(_DATA_DIR / name, index_col=0)
        pd.testing.assert_frame_equal(regenerated, bundled, check_exact=True)


def test_bundled_data_has_ld_structure():
    X = pd.read_csv(_DATA_DIR / "example_geno.csv", index_col=0).to_numpy(float)
    freq = X.mean(axis=0) / 2
    common = np.minimum(freq, 1 - freq) >= 0.05

    def mean_r2(offset):
        pairs = [
            (j, j + offset)
            for j in range(X.shape[1] - offset)
            if j // 200 == (j + offset) // 200 and common[j] and common[j + offset]
        ]
        return np.mean([np.corrcoef(X[:, a], X[:, b])[0, 1] ** 2 for a, b in pairs])

    # Strong LD between neighbours that decays with distance.
    assert mean_r2(1) > 0.3
    assert mean_r2(50) < 0.05


def test_bundled_files_are_small():
    for name in ("example_geno.csv", "example_pheno.csv"):
        assert (_DATA_DIR / name).stat().st_size < 2 * 1024 * 1024
