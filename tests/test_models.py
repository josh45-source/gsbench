from __future__ import annotations

import numpy as np
import pytest

from genopick.models import AVAILABLE_MODELS, get_models
from genopick.models.base import GSModel
from genopick.models.bayesian import BayesianRidge
from genopick.models.gblup import GBLUP
from genopick.models.rkhs import RKHS, _median_heuristic_gamma


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(20, 50)).astype(float)
    y = rng.normal(size=20)
    return X, y


@pytest.fixture
def offset_trait_data():
    """Marker/phenotype data shaped like a real trait: many markers, a
    large non-zero mean (e.g. a yield trait around 190). This is the shape
    of data that hid the GBLUP/RKHS mean-centering bug: toy_data's y is
    already ~N(0, 1), so a model with no intercept can't help but look
    fine on it.
    """
    rng = np.random.default_rng(1)
    n_samples, n_markers = 60, 300
    X = rng.integers(0, 3, size=(n_samples, n_markers)).astype(float)
    true_effects = rng.normal(scale=0.5, size=n_markers)
    y = 190.0 + X @ true_effects + rng.normal(scale=5.0, size=n_samples)
    return X, y


class TestGSModelBase:
    def test_cannot_instantiate_abstract_class(self):
        with pytest.raises(TypeError):
            GSModel()


class TestAllModels:
    @pytest.mark.parametrize("abbreviation", list(AVAILABLE_MODELS.keys()))
    def test_fit_predict_shape(self, abbreviation, toy_data):
        model_list = get_models([abbreviation])
        if not model_list:
            pytest.skip(f"{abbreviation} not installed")
        model = model_list[0]
        X, y = toy_data

        fitted = model.fit(X, y)
        assert fitted is model

        preds = model.predict(X)
        assert isinstance(preds, np.ndarray)
        assert preds.shape == (20,)
        assert np.all(np.isfinite(preds))
        assert isinstance(model.get_params(), dict)


class TestGBLUPScale:
    """Regression tests for the GBLUP mean-centering bug: KernelRidge has no
    fit_intercept, so a non-zero-mean y produced predictions clustered near
    0 (RMSE ~190 on a trait with mean ~190) even though the correlation
    looked fine. GBLUP predictions should land on the same scale as BRR's.

    These tests use a fixed alpha so they check intercept handling only. On
    this fixture (iid markers, n=60, no relatedness) the genetic and residual
    variances are not identifiable, and REML correctly shrinks predictions
    to near-flat; REML itself is tested in TestREML.
    """

    def test_gblup_and_brr_predictions_have_similar_scale(self, offset_trait_data):
        X, y = offset_trait_data

        gblup = GBLUP(alpha=1.0).fit(X, y)
        brr = BayesianRidge().fit(X, y)

        gblup_preds = gblup.predict(X)
        brr_preds = brr.predict(X)

        # Both models see the same data; their prediction means should be
        # in the same ballpark as each other and as y itself (the bug
        # produced GBLUP predictions clustered near 0 for a trait with
        # mean ~190). Note: we don't compare standard deviations directly
        # against BRR, since Bayesian shrinkage can legitimately produce
        # near-flat predictions in a small-n/large-p regime -- that's a
        # regularization choice, not a scale bug.
        assert gblup_preds.mean() == pytest.approx(brr_preds.mean(), abs=3 * y.std())
        assert gblup_preds.mean() == pytest.approx(y.mean(), abs=3 * y.std())
        # GBLUP's own spread should be a reasonable fraction of y's spread,
        # not collapsed to ~0 (a different failure mode) or blown up.
        assert 0.01 * y.std() < gblup_preds.std() < 10 * y.std()

    def test_gblup_rmse_is_not_orders_of_magnitude_off(self, offset_trait_data):
        X, y = offset_trait_data
        gblup = GBLUP(alpha=1.0).fit(X, y)
        preds = gblup.predict(X)
        rmse = np.sqrt(np.mean((preds - y) ** 2))
        # A correctly-scaled fit should have in-sample RMSE well below the
        # trait's own standard deviation; the old bug gave RMSE ~= y.mean().
        assert rmse < y.std()


class TestREML:
    def test_profile_likelihood_matches_brute_force(self):
        from genopick.models._reml import reml_log_likelihood

        rng = np.random.default_rng(0)
        n, p = 40, 80
        X = rng.integers(0, 3, size=(n, p)).astype(float)
        Z = X - X.mean(axis=0)
        K = Z @ Z.T / p
        y = 3.0 + Z @ rng.normal(scale=0.3, size=p) + rng.normal(size=n)
        one = np.ones(n)

        def brute_force(delta):
            # REML log-likelihood with s_g profiled out, from the textbook formula.
            H = K + delta * np.eye(n)
            H_inv = np.linalg.inv(H)
            P = H_inv - np.outer(H_inv @ one, one @ H_inv) / (one @ H_inv @ one)
            s_g = y @ P @ y / (n - 1)
            return -0.5 * (
                (n - 1) * np.log(s_g) + np.linalg.slogdet(H)[1] + np.log(one @ H_inv @ one)
            )

        deltas = [0.05, 0.3, 1.0, 3.0, 10.0]
        diffs = [brute_force(d) - reml_log_likelihood(K, y, d) for d in deltas]
        # Equal up to an additive constant that does not depend on delta.
        np.testing.assert_allclose(diffs, diffs[0], atol=1e-8)

    def test_recovers_known_heritability(self):
        from genopick.models._reml import reml_variance_ratio

        estimates = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            n, p = 400, 1000
            X = rng.binomial(2, rng.uniform(0.1, 0.5, size=p), size=(n, p)).astype(float)
            Z = X - X.mean(axis=0)
            g = Z @ rng.normal(size=p)
            y = 10.0 + g / g.std() + rng.normal(size=n)  # h2 = 0.5
            estimates.append(reml_variance_ratio(Z @ Z.T / p, y).h2)
        assert np.mean(estimates) == pytest.approx(0.5, abs=0.07)

    def test_gblup_and_brr_give_the_same_predictions(self, offset_trait_data):
        X, y = offset_trait_data
        X_train, y_train, X_test = X[:45], y[:45], X[45:]
        gblup = GBLUP().fit(X_train, y_train)
        brr = BayesianRidge().fit(X_train, y_train)
        np.testing.assert_allclose(gblup.predict(X_test), brr.predict(X_test), rtol=1e-6)

    def test_brr_does_not_interpolate_when_markers_outnumber_samples(self):
        # scikit-learn's BayesianRidge converged to a near-zero noise variance
        # here and reproduced the training phenotypes almost exactly.
        rng = np.random.default_rng(3)
        n, p = 80, 500
        X = rng.binomial(2, 0.3, size=(n, p)).astype(float)
        y = 5.0 + 0.1 * (X[:, :5] @ rng.normal(size=5)) + rng.normal(size=n)
        brr = BayesianRidge().fit(X, y)
        in_sample_r2 = 1 - np.sum((brr.predict(X) - y) ** 2) / np.sum((y - y.mean()) ** 2)
        assert in_sample_r2 < 0.9

    @pytest.mark.parametrize("model_cls", [GBLUP, BayesianRidge, RKHS])
    def test_fixed_alpha_is_used_as_given(self, model_cls, toy_data):
        X, y = toy_data
        model = model_cls(alpha=2.5).fit(X, y)
        assert model.get_params()["alpha"] == 2.5

    @pytest.mark.parametrize("model_cls", [GBLUP, BayesianRidge, RKHS])
    def test_default_alpha_is_estimated_per_fit(self, model_cls, offset_trait_data):
        X, y = offset_trait_data
        a = model_cls().fit(X[:40], y[:40]).get_params()["alpha"]
        b = model_cls().fit(X[20:], y[20:]).get_params()["alpha"]
        assert a > 0 and b > 0
        assert a != b


class TestRKHSGamma:
    """Regression tests for the RKHS default gamma grid: a fixed absolute
    grid like [0.001, 0.01, 0.1, 1.0] only makes sense for low-dimensional
    data. With thousands of markers, squared distances are large enough
    that all but the smallest of those values collapse the RBF kernel to
    (near) the identity matrix, leaving nothing to generalize from.
    """

    def test_median_heuristic_gamma_is_positive_and_finite(self, offset_trait_data):
        X, _ = offset_trait_data
        gamma = _median_heuristic_gamma(X)
        assert gamma > 0
        assert np.isfinite(gamma)

    def test_median_heuristic_scales_down_with_more_markers(self):
        rng = np.random.default_rng(2)
        X_small = rng.integers(0, 3, size=(40, 20)).astype(float)
        X_large = rng.integers(0, 3, size=(40, 4000)).astype(float)

        gamma_small = _median_heuristic_gamma(X_small)
        gamma_large = _median_heuristic_gamma(X_large)

        # More markers -> larger squared distances -> smaller gamma needed
        # to avoid kernel collapse. The old fixed grid's smallest value
        # (0.001) is already too large for ~4000 markers.
        assert gamma_large < gamma_small
        assert gamma_large < 0.001

    def test_rkhs_fitted_gamma_is_data_adaptive_not_fixed_grid(self, offset_trait_data):
        X, y = offset_trait_data
        rkhs = RKHS().fit(X, y)
        fitted_gamma = rkhs.get_params()["gamma"]
        # The fitted gamma should be of the same order of magnitude as the
        # median heuristic for this data, not one of the old fixed values
        # (0.001, 0.01, 0.1, 1.0), which are far too large here.
        base_gamma = _median_heuristic_gamma(X)
        assert 0.01 * base_gamma <= fitted_gamma <= 10 * base_gamma

    def test_rkhs_predictions_have_similar_scale_to_brr(self, offset_trait_data):
        X, y = offset_trait_data
        rkhs = RKHS().fit(X, y)
        brr = BayesianRidge().fit(X, y)

        rkhs_preds = rkhs.predict(X)
        brr_preds = brr.predict(X)

        assert rkhs_preds.mean() == pytest.approx(brr_preds.mean(), abs=3 * y.std())


class TestGetModels:
    def test_all_returns_installed_models(self):
        models = get_models("all")
        assert len(models) >= 5
        for model in models:
            assert isinstance(model, GSModel)

    def test_explicit_list(self):
        models = get_models(["GBLUP", "RF"])
        abbrs = {m.abbreviation for m in models}
        assert abbrs == {"GBLUP", "RF"}

    def test_bl_is_labelled_as_ard_not_lasso(self):
        from sklearn.linear_model import ARDRegression

        (model,) = get_models(["BL"])
        assert model.name == "Bayesian ARD (sparse)"
        assert isinstance(model._model, ARDRegression)

    def test_explicit_uninstalled_model_warns_and_is_skipped(self, monkeypatch):
        import genopick.models as models

        monkeypatch.setitem(models._INSTALLED, "XGB", False)
        with pytest.warns(UserWarning, match="XGB"):
            result = get_models(["GBLUP", "XGB"])
        assert [m.abbreviation for m in result] == ["GBLUP"]

    def test_all_skips_uninstalled_models_without_warning(self, monkeypatch):
        import warnings

        import genopick.models as models

        monkeypatch.setitem(models._INSTALLED, "XGB", False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = get_models("all")
        assert "XGB" not in {m.abbreviation for m in result}

    def test_brr_is_not_in_the_default_list(self):
        assert "BRR" not in AVAILABLE_MODELS
        assert "BRR" not in {m.abbreviation for m in get_models("all")}

    def test_brr_is_an_alias_for_gblup(self):
        from genopick.models import GBLUP

        with pytest.warns(UserWarning, match="BRR is an alias for GBLUP"):
            (model,) = get_models(["BRR"])
        assert isinstance(model, GBLUP)

    def test_alias_and_target_together_run_once(self):
        with pytest.warns(UserWarning, match="alias"):
            result = get_models(["GBLUP", "BRR", "RF"])
        assert [m.abbreviation for m in result] == ["GBLUP", "RF"]

    def test_unknown_abbreviation_raises(self):
        with pytest.raises(ValueError):
            get_models(["NOT_A_MODEL"])


class _BrokenNativeLibFinder:
    """Meta-path finder that makes importing given modules raise OSError,
    the way xgboost/lightgbm fail when their native library (libomp) is
    missing even though the Python package is installed."""

    def __init__(self, names):
        self.names = set(names)

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.names:
            raise OSError(f"Library not loaded: libomp.dylib (needed by {fullname})")
        return None


class TestOptionalDependencies:
    @pytest.fixture
    def broken_boosting_libs(self, monkeypatch):
        import importlib
        import sys

        import genopick.models
        import genopick.models.ensemble

        for name in list(sys.modules):
            if name.split(".")[0] in {"xgboost", "lightgbm"}:
                monkeypatch.delitem(sys.modules, name)
        finder = _BrokenNativeLibFinder({"xgboost", "lightgbm"})
        sys.meta_path.insert(0, finder)
        try:
            importlib.reload(genopick.models.ensemble)
            yield importlib.reload(genopick.models)
        finally:
            sys.meta_path.remove(finder)
            monkeypatch.undo()
            importlib.reload(genopick.models.ensemble)
            importlib.reload(genopick.models)

    def test_broken_native_library_marks_model_unavailable(self, broken_boosting_libs):
        models = broken_boosting_libs
        available = models.get_available_models()
        assert "XGB" not in available
        assert "LGBM" not in available
        assert {"GBLUP", "BL", "RKHS", "RF"}.issubset(available)
        assert {m.abbreviation for m in models.get_models("all")} == {
            "GBLUP",
            "BL",
            "RKHS",
            "RF",
        }


class TestGBLUPExampleAccuracy:
    """Pins GBLUP's cross-validated accuracy on the bundled example data
    (default preprocessing, 5 folds, seed 42). Observed: r = 0.466,
    Spearman = 0.442, rmse = 0.799 (trait SD 0.900), slope = 1.02 (REML
    shrinkage gives calibrated predictions). The band absorbs floating-point and
    library-version noise but catches a real change in GBLUP or the
    pipeline."""

    def test_cv_accuracy_on_example_data_within_band(self):
        from genopick.cli import _DATA_DIR
        from genopick.crossval import cross_validate
        from genopick.io import align_data, read_genotype, read_phenotype
        from genopick.preprocess import preprocess_pipeline

        geno = read_genotype(_DATA_DIR / "example_geno.csv")
        pheno = read_phenotype(_DATA_DIR / "example_pheno.csv")
        X, y, _ = align_data(geno, pheno, "yield")
        X = preprocess_pipeline(X, geno["markers"])["X_processed"]

        result = cross_validate(X, y, GBLUP(), n_folds=5, random_state=42, verbose=False)

        assert len(result.per_fold_metrics) == 5
        assert result.mean_metrics["r"] == pytest.approx(0.466, abs=0.03)
        assert result.mean_metrics["spearman"] == pytest.approx(0.442, abs=0.03)
        assert result.mean_metrics["rmse"] == pytest.approx(0.799, abs=0.02)
        assert 0.85 <= result.mean_metrics["slope"] <= 1.2
        # Not worse than always predicting the training mean.
        assert result.mean_metrics["rmse"] <= y.std() * 1.01


class TestGBLUPvsBRROnExample:
    def test_out_of_fold_predictions_agree(self):
        from genopick.cli import _DATA_DIR
        from genopick.crossval import cross_validate
        from genopick.io import align_data, read_genotype, read_phenotype
        from genopick.preprocess import preprocess_pipeline

        geno = read_genotype(_DATA_DIR / "example_geno.csv")
        pheno = read_phenotype(_DATA_DIR / "example_pheno.csv")
        for trait in ("yield", "height"):
            X, y, _ = align_data(geno, pheno, trait)
            X = preprocess_pipeline(X, geno["markers"])["X_processed"]
            preds = []
            for model in (GBLUP(), BayesianRidge()):
                result = cross_validate(X, y, model, n_folds=5, random_state=42, verbose=False)
                preds.append([result.predictions[i][1] for i in range(len(y))])
            assert np.corrcoef(preds[0], preds[1])[0, 1] > 0.9, trait


class TestRandomForest:
    def test_uses_all_cores_by_default(self):
        from genopick.models.ensemble import RFModel

        assert RFModel().get_params()["n_jobs"] == -1

    def test_parallel_fit_matches_single_core(self, toy_data):
        from genopick.models.ensemble import RFModel

        X, y = toy_data
        parallel = RFModel(n_estimators=50).fit(X, y).predict(X)
        serial = RFModel(n_estimators=50, n_jobs=1).fit(X, y).predict(X)
        np.testing.assert_array_equal(parallel, serial)

    def test_parallel_runs_are_bit_identical(self, toy_data):
        from genopick.models.ensemble import RFModel

        X, y = toy_data
        runs = [RFModel(n_estimators=200).fit(X, y).predict(X) for _ in range(3)]
        for run in runs[1:]:
            np.testing.assert_array_equal(run, runs[0])
