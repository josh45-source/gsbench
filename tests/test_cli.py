from __future__ import annotations

import pandas as pd
import pytest
from typer.testing import CliRunner

from genopick.cli import _DATA_DIR, app

runner = CliRunner()


class TestBundledExampleData:
    def test_example_geno_shape(self):
        df = pd.read_csv(_DATA_DIR / "example_geno.csv", index_col=0)
        assert df.shape == (400, 2000)

    def test_example_pheno_shape_and_columns(self):
        df = pd.read_csv(_DATA_DIR / "example_pheno.csv", index_col=0)
        assert df.shape == (400, 2)
        assert set(df.columns) == {"yield", "height"}


class TestExampleCommand:
    def test_copies_files_to_output_dir(self, tmp_path):
        result = runner.invoke(app, ["example", "--output", str(tmp_path)])

        assert result.exit_code == 0
        assert (tmp_path / "example_geno.csv").exists()
        assert (tmp_path / "example_pheno.csv").exists()

    def test_copied_files_match_bundled_data(self, tmp_path):
        runner.invoke(app, ["example", "--output", str(tmp_path)])

        original = (_DATA_DIR / "example_geno.csv").read_bytes()
        copied = (tmp_path / "example_geno.csv").read_bytes()
        assert original == copied

    def test_prints_benchmark_command(self, tmp_path):
        result = runner.invoke(app, ["example", "--output", str(tmp_path)])

        assert "genopick run" in result.stdout
        assert "--trait yield" in result.stdout


class TestListModelsCommand:
    def test_lists_all_registered_models(self):
        result = runner.invoke(app, ["list-models"])

        assert result.exit_code == 0
        for abbreviation in ("GBLUP", "BRR", "BL", "RKHS", "RF", "XGB", "LGBM"):
            assert abbreviation in result.stdout

    def test_marks_bl_experimental_and_brr_as_alias(self):
        result = runner.invoke(app, ["list-models"], env={"COLUMNS": "200"})

        assert result.exit_code == 0
        lines = {line.split()[1]: line for line in result.stdout.splitlines() if "│" in line}
        assert "Experimental" in lines["BL"]
        assert "Alias for GBLUP" in lines["BRR"]


class TestRunCommandEndToEnd:
    def test_run_on_example_data_produces_report(self, tmp_path):
        output_dir = tmp_path / "report_out"
        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                "--models",
                "GBLUP",
                "--folds",
                "3",
                "--output",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert (output_dir / "report.html").exists()
        assert (output_dir / "summary.csv").exists()
        assert (output_dir / "plots").is_dir()


class TestRunNumericMatrix:
    def test_run_with_numeric_matrix_aligns_by_order(self, tmp_path):
        import numpy as np

        geno = pd.read_csv(_DATA_DIR / "example_geno.csv", index_col=0)
        numeric_path = tmp_path / "geno_numeric.csv"
        np.savetxt(numeric_path, geno.to_numpy(), delimiter=",", fmt="%d")
        output_dir = tmp_path / "out"

        result = runner.invoke(
            app,
            [
                "run",
                str(numeric_path),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                "--models",
                "GBLUP",
                "--folds",
                "3",
                "--output",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "400 samples x 2000 markers" in result.stdout
        assert (output_dir / "report.html").exists()


class TestRunSkippedModelWarning:
    def test_warns_when_requested_model_is_not_installed(self, tmp_path, monkeypatch):
        import genopick.models as models

        monkeypatch.setitem(models._INSTALLED, "XGB", False)
        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                "--models",
                "GBLUP,XGB",
                "--folds",
                "3",
                "--output",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Skipping model(s) XGB" in result.stdout
        assert "genopick[full]" in result.stdout


class TestRunInvalidChoices:
    @pytest.mark.parametrize(
        "option, value",
        [("--impute", "mode"), ("--scale", "minmax"), ("--format", "vcf")],
    )
    def test_invalid_choice_is_a_usage_error(self, tmp_path, option, value):
        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                option,
                value,
                "--output",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 2
        assert not isinstance(result.exception, ValueError)
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize(
        "option, value",
        [("--impute", "median"), ("--scale", "standardize"), ("--format", "csv")],
    )
    def test_valid_choice_is_accepted(self, tmp_path, option, value):
        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                "--models",
                "BRR",
                "--folds",
                "3",
                option,
                value,
                "--output",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 0, result.stdout


class TestRunRepeats:
    def test_run_with_repeats_reports_all_folds(self, tmp_path):
        output_dir = tmp_path / "out"
        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(_DATA_DIR / "example_pheno.csv"),
                "--trait",
                "yield",
                "--models",
                "BRR",
                "--folds",
                "3",
                "--repeats",
                "2",
                "--output",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0, result.stdout
        html = (output_dir / "report.html").read_text(encoding="utf-8")
        assert "Folds: 6" in html
        assert (output_dir / "plots" / "predicted_vs_observed.png").exists()


def _run_example(tmp_path, *extra):
    return runner.invoke(
        app,
        [
            "run",
            str(_DATA_DIR / "example_geno.csv"),
            str(_DATA_DIR / "example_pheno.csv"),
            "--trait",
            "yield",
            "--models",
            "GBLUP",
            "--folds",
            "3",
            "--output",
            str(tmp_path / "out"),
            *extra,
        ],
    )


class TestRunAllMarkersFiltered:
    def test_clean_error_when_maf_filter_removes_every_marker(self, tmp_path):
        # MAF can never exceed 0.5, so --maf 0.6 removes every marker.
        result = _run_example(tmp_path, "--maf", "0.6")

        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Error: All 2000 markers were removed" in result.stdout
        assert not (tmp_path / "out").exists()


class TestRunNaNTrait:
    def test_samples_with_nan_trait_are_dropped(self, tmp_path):
        pheno = pd.read_csv(_DATA_DIR / "example_pheno.csv", index_col=0)
        pheno.iloc[::10, pheno.columns.get_loc("yield")] = float("nan")
        pheno_path = tmp_path / "pheno_nan.csv"
        pheno.to_csv(pheno_path)

        result = runner.invoke(
            app,
            [
                "run",
                str(_DATA_DIR / "example_geno.csv"),
                str(pheno_path),
                "--trait",
                "yield",
                "--models",
                "GBLUP",
                "--folds",
                "3",
                "--output",
                str(tmp_path / "out"),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "360 samples x 2000 markers" in result.stdout


class TestRunSeedReproducibility:
    def test_same_seed_gives_identical_summary(self, tmp_path):
        import csv

        rows = []
        for name in ("a", "b"):
            out = tmp_path / name
            result = runner.invoke(
                app,
                [
                    "run",
                    str(_DATA_DIR / "example_geno.csv"),
                    str(_DATA_DIR / "example_pheno.csv"),
                    "--trait",
                    "yield",
                    "--models",
                    "GBLUP,BRR",
                    "--folds",
                    "3",
                    "--repeats",
                    "2",
                    "--seed",
                    "123",
                    "--output",
                    str(out),
                ],
            )
            assert result.exit_code == 0, result.stdout
            with open(out / "summary.csv", newline="") as fh:
                # Drop the wall-clock time column, which legitimately varies.
                rows.append([row[:-1] for row in csv.reader(fh)])

        assert rows[0] == rows[1]


class TestVersion:
    def test_package_version_matches_installed_metadata(self):
        from importlib.metadata import version

        import genopick

        assert genopick.__version__ == version("genopick")


class TestGsbenchAlias:
    """The deprecated `gsbench` command warns, then behaves exactly like `genopick`."""

    def test_entry_point_is_registered(self):
        from importlib.metadata import entry_points

        scripts = {ep.name: ep.value for ep in entry_points(group="console_scripts")}
        assert scripts["genopick"] == "genopick.cli:app"
        assert scripts["gsbench"] == "genopick.cli:gsbench_alias"

    def test_warns_and_runs_genopick(self):
        import subprocess
        import sys

        code = (
            "import sys; sys.argv = ['gsbench', 'list-models']; "
            "from genopick.cli import gsbench_alias; gsbench_alias()"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        assert "deprecated" in proc.stderr and "genopick" in proc.stderr
        assert "GBLUP" in proc.stdout
