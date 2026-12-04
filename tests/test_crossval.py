from __future__ import annotations

import numpy as np
import pytest

from genopick.crossval import BenchmarkResult, CVResult, benchmark, cross_validate
from genopick.models.bayesian import BayesianRidge
from genopick.models.gblup import GBLUP


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(1)
    n_samples, n_markers = 30, 15
    X = rng.integers(0, 3, size=(n_samples, n_markers)).astype(float)
    true_beta = rng.normal(size=n_markers)
    y = X @ true_beta + rng.normal(scale=0.1, size=n_samples)
    return X, y


class TestCrossValidate:
    def test_correct_number_of_folds(self, regression_data):
        X, y = regression_data
        result = cross_validate(X, y, BayesianRidge(), n_folds=5, n_repeats=1, verbose=False)

        assert isinstance(result, CVResult)
        assert len(result.per_fold_metrics) == 5
        assert result.model_name == BayesianRidge.name
        assert result.model_abbreviation == BayesianRidge.abbreviation

    def test_repeated_folds_multiply_fold_count(self, regression_data):
        X, y = regression_data
        result = cross_validate(X, y, BayesianRidge(), n_folds=5, n_repeats=2, verbose=False)
        assert len(result.per_fold_metrics) == 10

    def test_predictions_cover_all_samples_exactly_once(self, regression_data):
        X, y = regression_data
        result = cross_validate(X, y, BayesianRidge(), n_folds=5, n_repeats=1, verbose=False)
        assert set(result.predictions.keys()) == set(range(len(y)))

    def test_mean_metrics_has_all_expected_keys(self, regression_data):
        X, y = regression_data
        result = cross_validate(X, y, GBLUP(), n_folds=3, n_repeats=1, verbose=False)
        expected_keys = {"r", "r2", "rmse", "mae", "bias", "slope", "spearman", "nrmse"}
        assert expected_keys.issubset(result.mean_metrics.keys())
        assert result.total_time_seconds >= 0.0


class _FitCounterModel:
    """Predicts (number of fits so far) + 0.001 * first marker, so every
    fold's predictions are distinct (and not constant) and the expected
    per-sample average across repeats can be computed exactly."""

    name = "Fit counter"
    abbreviation = "FC"

    def __init__(self):
        self.n_fits = 0

    def fit(self, X, y):
        self.n_fits += 1
        return self

    def predict(self, X):
        return self.n_fits + 0.001 * np.asarray(X)[:, 0]


class TestRepeatedPredictions:
    def test_predictions_are_averaged_across_repeats(self, regression_data):
        from sklearn.model_selection import RepeatedKFold

        X, y = regression_data
        n_folds, n_repeats, seed = 5, 3, 42
        result = cross_validate(
            X,
            y,
            _FitCounterModel(),
            n_folds=n_folds,
            n_repeats=n_repeats,
            random_state=seed,
            verbose=False,
        )

        per_sample = {i: [] for i in range(len(y))}
        splitter = RepeatedKFold(n_splits=n_folds, n_repeats=n_repeats, random_state=seed)
        for fold_number, (_, test_idx) in enumerate(splitter.split(X), start=1):
            for idx in test_idx:
                per_sample[idx].append(float(fold_number))

        assert set(result.predictions) == set(range(len(y)))
        for idx, (true_val, pred_val) in result.predictions.items():
            assert len(per_sample[idx]) == n_repeats
            assert true_val == pytest.approx(y[idx])
            expected = np.mean(per_sample[idx]) + 0.001 * X[idx, 0]
            assert pred_val == pytest.approx(expected)

    def test_single_repeat_predictions_unchanged(self, regression_data):
        X, y = regression_data
        result = cross_validate(X, y, _FitCounterModel(), n_folds=5, verbose=False)
        fold_numbers = {round(p[1]) for p in result.predictions.values()}
        assert fold_numbers == {1, 2, 3, 4, 5}
        for idx, (_, pred_val) in result.predictions.items():
            assert pred_val - round(pred_val) == pytest.approx(0.001 * X[idx, 0])


class TestBenchmark:
    def test_runs_multiple_models_and_returns_results(self, regression_data):
        X, y = regression_data
        models = [BayesianRidge(), GBLUP()]
        result = benchmark(X, y, models, n_folds=3, n_repeats=1, verbose=False)

        assert isinstance(result, BenchmarkResult)
        assert len(result.results) == 2

        abbrs = {r.model_abbreviation for r in result.results}
        assert abbrs == {"BRR", "GBLUP"}
        for cv_result in result.results:
            assert isinstance(cv_result, CVResult)
            assert len(cv_result.per_fold_metrics) == 3


class _SplitRecorder:
    """Records which samples each fold trains and tests on. Column 0 of X
    holds the sample index, so the recorded indices come from what
    cross_validate actually passes to the model."""

    name = "Split recorder"
    abbreviation = "REC"

    def __init__(self):
        self.train_sets = []
        self.test_sets = []

    def fit(self, X, y):
        self.train_sets.append(np.asarray(X)[:, 0].astype(int))
        return self

    def predict(self, X):
        idx = np.asarray(X)[:, 0].astype(int)
        self.test_sets.append(idx)
        return idx + 0.5


def _indexed_data(n_samples=23, n_markers=4, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.arange(n_samples), rng.normal(size=(n_samples, n_markers))])
    y = rng.normal(size=n_samples)
    return X, y


class TestFoldStructure:
    @pytest.mark.parametrize("n_folds, n_repeats", [(5, 1), (4, 3)])
    def test_folds_are_disjoint_and_cover_every_sample_once_per_repeat(
        self, n_folds, n_repeats
    ):
        X, y = _indexed_data()
        n = len(y)
        model = _SplitRecorder()
        cross_validate(X, y, model, n_folds=n_folds, n_repeats=n_repeats, verbose=False)

        assert len(model.test_sets) == n_folds * n_repeats
        for train, test in zip(model.train_sets, model.test_sets):
            assert set(train).isdisjoint(test)
            assert set(train) | set(test) == set(range(n))

        for r in range(n_repeats):
            repeat_tests = model.test_sets[r * n_folds : (r + 1) * n_folds]
            combined = np.concatenate(repeat_tests)
            # Disjoint within a repeat, and every sample predicted exactly once.
            assert len(combined) == n
            assert sorted(combined) == list(range(n))

        counts = np.bincount(np.concatenate(model.test_sets), minlength=n)
        assert (counts == n_repeats).all()

    def test_every_sample_has_one_stored_prediction(self):
        X, y = _indexed_data()
        result = cross_validate(X, y, _SplitRecorder(), n_folds=4, n_repeats=3, verbose=False)

        assert sorted(result.predictions) == list(range(len(y)))
        for idx, (_, pred) in result.predictions.items():
            assert pred == pytest.approx(idx + 0.5)


class TestSeedReproducibility:
    @pytest.mark.parametrize("n_repeats", [1, 2])
    def test_same_seed_gives_identical_results(self, regression_data, n_repeats):
        from genopick.models.ensemble import RFModel

        X, y = regression_data
        runs = [
            benchmark(
                X,
                y,
                [GBLUP(), BayesianRidge(), RFModel(n_estimators=20)],
                n_folds=3,
                n_repeats=n_repeats,
                random_state=7,
                verbose=False,
            )
            for _ in range(2)
        ]

        for first, second in zip(runs[0].results, runs[1].results):
            assert first.per_fold_metrics == second.per_fold_metrics
            assert first.mean_metrics == second.mean_metrics
            assert first.predictions == second.predictions

    def test_same_seed_gives_identical_splits(self):
        X, y = _indexed_data()
        a, b = _SplitRecorder(), _SplitRecorder()
        cross_validate(X, y, a, n_folds=5, random_state=11, verbose=False)
        cross_validate(X, y, b, n_folds=5, random_state=11, verbose=False)
        for test_a, test_b in zip(a.test_sets, b.test_sets):
            np.testing.assert_array_equal(test_a, test_b)

    def test_different_seed_gives_different_splits(self):
        X, y = _indexed_data()
        a, b = _SplitRecorder(), _SplitRecorder()
        cross_validate(X, y, a, n_folds=5, random_state=11, verbose=False)
        cross_validate(X, y, b, n_folds=5, random_state=12, verbose=False)
        assert any(
            not np.array_equal(test_a, test_b) for test_a, test_b in zip(a.test_sets, b.test_sets)
        )
