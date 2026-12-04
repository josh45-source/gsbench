from __future__ import annotations

import numpy as np
import pytest

from genopick.io import align_data, read_genotype, read_phenotype

SAMPLES = [f"S{i}" for i in range(1, 6)]
MARKERS = [f"m{i}" for i in range(1, 11)]


class TestReadGenotype:
    def test_csv_auto(self, genotype_csv, genotype_array):
        result = read_genotype(genotype_csv)
        assert result["samples"] == SAMPLES
        assert result["markers"] == MARKERS
        assert result["X"].shape == (5, 10)
        np.testing.assert_array_equal(result["X"], genotype_array)

    def test_csv_explicit_format(self, genotype_csv, genotype_array):
        result = read_genotype(genotype_csv, format="csv")
        np.testing.assert_array_equal(result["X"], genotype_array)

    def test_tsv_auto(self, genotype_tsv, genotype_array):
        result = read_genotype(genotype_tsv)
        assert result["samples"] == SAMPLES
        assert result["markers"] == MARKERS
        np.testing.assert_array_equal(result["X"], genotype_array)

    def test_numeric_matrix_orientation_autodetect(self, genotype_numeric_matrix):
        path, arr = genotype_numeric_matrix
        result = read_genotype(path)
        # arr is 10 markers x 5 samples; expect transposition to samples x markers.
        assert result["X"].shape == (5, 10)
        np.testing.assert_array_equal(result["X"], arr.T)
        assert result["samples"] == [f"sample_{i}" for i in range(5)]
        assert result["markers"] == [f"marker_{i}" for i in range(10)]

    def test_hapmap_auto(self, genotype_hapmap):
        result = read_genotype(genotype_hapmap)
        assert result["samples"] == SAMPLES
        assert result["markers"] == ["m1", "m2"]
        assert result["X"].shape == (5, 2)

        expected = np.array(
            [
                [0, 0],
                [1, 1],
                [2, 2],
                [0, 0],
                [np.nan, 1],
            ]
        )
        np.testing.assert_array_equal(result["X"], expected)

    def test_unknown_format_raises(self, genotype_csv):
        with pytest.raises(ValueError):
            read_genotype(genotype_csv, format="bogus")


class TestReadPhenotype:
    def test_all_numeric_columns(self, phenotype_csv, phenotype_values):
        df = read_phenotype(phenotype_csv)
        assert list(df.index) == SAMPLES
        assert set(df.columns) == {"yield", "height"}
        np.testing.assert_allclose(df["yield"].to_numpy(), phenotype_values)

    def test_specific_trait(self, phenotype_csv, phenotype_values):
        df = read_phenotype(phenotype_csv, trait="yield")
        assert list(df.columns) == ["yield"]
        np.testing.assert_allclose(df["yield"].to_numpy(), phenotype_values)

    def test_missing_trait_raises(self, phenotype_csv):
        with pytest.raises(KeyError):
            read_phenotype(phenotype_csv, trait="nonexistent")


class TestAlignData:
    def test_drops_missing_phenotype_samples(
        self, genotype_csv, genotype_array, phenotype_csv_with_missing
    ):
        geno_dict = read_genotype(genotype_csv)
        pheno_df = read_phenotype(phenotype_csv_with_missing)

        X, y, sample_ids = align_data(geno_dict, pheno_df, "yield")

        # S2 and S5 have missing "yield" values and should be dropped.
        assert sample_ids == ["S1", "S3", "S4"]
        np.testing.assert_allclose(y, [10.5, 9.8, 11.1])
        np.testing.assert_array_equal(X, genotype_array[[0, 2, 3], :])

    def test_missing_trait_raises(self, genotype_csv, phenotype_csv):
        geno_dict = read_genotype(genotype_csv)
        pheno_df = read_phenotype(phenotype_csv)
        with pytest.raises(KeyError):
            align_data(geno_dict, pheno_df, "nonexistent")

    def test_no_overlap_raises(self, genotype_csv, tmp_path):
        import pandas as pd

        geno_dict = read_genotype(genotype_csv)
        other_df = pd.DataFrame({"yield": [1.0, 2.0]}, index=["X1", "X2"])
        with pytest.raises(ValueError):
            align_data(geno_dict, other_df, "yield")


class TestAlignNumericMatrixByOrder:
    def test_rows_matched_to_phenotype_by_order(self, genotype_numeric_matrix, phenotype_csv):
        path, arr = genotype_numeric_matrix
        geno_dict = read_genotype(path)
        pheno_df = read_phenotype(phenotype_csv)

        X, y, sample_ids = align_data(geno_dict, pheno_df, "yield")

        assert sample_ids == SAMPLES
        np.testing.assert_array_equal(X, arr.T)
        np.testing.assert_allclose(y, pheno_df["yield"].to_numpy())

    def test_missing_phenotypes_drop_matching_rows(
        self, genotype_numeric_matrix, phenotype_csv_with_missing
    ):
        path, arr = genotype_numeric_matrix
        geno_dict = read_genotype(path)
        pheno_df = read_phenotype(phenotype_csv_with_missing)

        X, y, sample_ids = align_data(geno_dict, pheno_df, "yield")

        assert sample_ids == ["S1", "S3", "S4"]
        np.testing.assert_array_equal(X, arr.T[[0, 2, 3], :])
        np.testing.assert_allclose(y, [10.5, 9.8, 11.1])

    def test_sample_count_mismatch_raises(self, genotype_numeric_matrix):
        import pandas as pd

        path, _ = genotype_numeric_matrix
        geno_dict = read_genotype(path)
        pheno_df = pd.DataFrame({"yield": [1.0, 2.0, 3.0]}, index=["A", "B", "C"])

        with pytest.raises(ValueError, match="by order"):
            align_data(geno_dict, pheno_df, "yield")


class TestAlignDuplicateIds:
    def test_duplicate_phenotype_ids_raise(self, genotype_csv):
        import pandas as pd

        geno_dict = read_genotype(genotype_csv)
        pheno_df = pd.DataFrame(
            {"yield": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            index=["S1", "S2", "S2", "S3", "S4", "S5"],
        )
        with pytest.raises(ValueError, match="Duplicate sample IDs in phenotype data.*S2"):
            align_data(geno_dict, pheno_df, "yield")

    def test_duplicate_genotype_ids_raise(self, phenotype_csv, genotype_array):
        geno_dict = {
            "X": genotype_array,
            "samples": ["S1", "S2", "S3", "S1", "S5"],
            "markers": MARKERS,
        }
        pheno_df = read_phenotype(phenotype_csv)
        with pytest.raises(ValueError, match="Duplicate sample IDs in genotype data.*S1"):
            align_data(geno_dict, pheno_df, "yield")

    def test_duplicate_ids_read_from_file_raise(self, genotype_csv, tmp_path):
        path = tmp_path / "pheno_dup.csv"
        path.write_text("sample,yield\nS1,1.0\nS2,2.0\nS1,3.0\n")
        geno_dict = read_genotype(genotype_csv)
        with pytest.raises(ValueError, match="Duplicate"):
            align_data(geno_dict, read_phenotype(path), "yield")

    def test_numeric_matrix_allows_repeated_phenotype_ids(self, genotype_numeric_matrix):
        # Rows are matched by position, so IDs are labels only.
        import pandas as pd

        path, arr = genotype_numeric_matrix
        pheno_df = pd.DataFrame({"yield": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=list("AABCD"))
        X, y, sample_ids = align_data(read_genotype(path), pheno_df, "yield")
        np.testing.assert_array_equal(X, arr.T)
        np.testing.assert_allclose(y, [1.0, 2.0, 3.0, 4.0, 5.0])


class TestAlignPhenotypeLayout:
    def test_shuffled_phenotype_order_follows_genotype_order(
        self, genotype_csv, genotype_array, phenotype_csv, phenotype_values
    ):
        geno_dict = read_genotype(genotype_csv)
        pheno_df = read_phenotype(phenotype_csv)
        shuffled = pheno_df.sample(frac=1.0, random_state=3)
        assert list(shuffled.index) != SAMPLES

        X, y, sample_ids = align_data(geno_dict, shuffled, "yield")

        assert sample_ids == SAMPLES
        np.testing.assert_array_equal(X, genotype_array)
        np.testing.assert_allclose(y, phenotype_values)

    def test_genotyped_samples_without_phenotype_are_dropped(
        self, genotype_csv, genotype_array, phenotype_csv, phenotype_values
    ):
        geno_dict = read_genotype(genotype_csv)
        pheno_df = read_phenotype(phenotype_csv).drop(index=["S2", "S4"])

        X, y, sample_ids = align_data(geno_dict, pheno_df, "yield")

        assert sample_ids == ["S1", "S3", "S5"]
        np.testing.assert_array_equal(X, genotype_array[[0, 2, 4], :])
        np.testing.assert_allclose(y, [phenotype_values[i] for i in (0, 2, 4)])

    def test_phenotyped_samples_without_genotype_are_ignored(
        self, genotype_csv, genotype_array, phenotype_values
    ):
        import pandas as pd

        geno_dict = read_genotype(genotype_csv)
        pheno_df = pd.DataFrame(
            {"yield": [99.0, *phenotype_values, 98.0]}, index=["X0", *SAMPLES, "X9"]
        )

        X, y, sample_ids = align_data(geno_dict, pheno_df, "yield")

        assert sample_ids == SAMPLES
        np.testing.assert_array_equal(X, genotype_array)
        np.testing.assert_allclose(y, phenotype_values)


class TestNaNTrait:
    @pytest.mark.parametrize("token", ["NA", "nan", "", "NaN"])
    def test_missing_value_tokens_are_dropped(self, genotype_csv, genotype_array, tmp_path, token):
        path = tmp_path / "pheno_nan.csv"
        path.write_text(f"sample,yield\nS1,1.5\nS2,{token}\nS3,2.5\nS4,3.5\nS5,{token}\n")

        X, y, sample_ids = align_data(read_genotype(genotype_csv), read_phenotype(path), "yield")

        assert sample_ids == ["S1", "S3", "S4"]
        np.testing.assert_allclose(y, [1.5, 2.5, 3.5])
        np.testing.assert_array_equal(X, genotype_array[[0, 2, 3], :])
        assert not np.isnan(y).any()

    def test_all_nan_trait_raises(self, genotype_csv, tmp_path):
        path = tmp_path / "pheno_all_nan.csv"
        path.write_text("sample,yield\nS1,NA\nS2,NA\nS3,NA\nS4,NA\nS5,NA\n")

        with pytest.raises(ValueError, match="non-missing phenotype"):
            align_data(read_genotype(genotype_csv), read_phenotype(path), "yield")
