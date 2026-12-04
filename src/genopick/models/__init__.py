"""Genomic selection model registry."""

from __future__ import annotations

import warnings

from genopick.models.base import GSModel
from genopick.models.bayesian import BayesLasso, BayesianRidge
from genopick.models.ensemble import HAS_LIGHTGBM, HAS_XGBOOST, LightGBMModel, RFModel, XGBoostModel
from genopick.models.gblup import GBLUP
from genopick.models.rkhs import RKHS

AVAILABLE_MODELS: dict = {
    "GBLUP": GBLUP,
    "BL": BayesLasso,
    "RKHS": RKHS,
    "RF": RFModel,
    "XGB": XGBoostModel,
    "LGBM": LightGBMModel,
}

# Old abbreviations that now run another model. BRR (RR-BLUP with REML
# shrinkage) is the marker-effect form of GBLUP and gives identical
# predictions, so it is not benchmarked separately.
MODEL_ALIASES: dict = {
    "BRR": "GBLUP",
}

# One-line notes shown by `genopick list-models`.
MODEL_NOTES: dict = {
    "BL": "Experimental: tends to overfit (slope < 1, negative r2)",
    "BRR": "Alias for GBLUP: the same model, identical predictions",
}

_INSTALLED = {
    "GBLUP": True,
    "BL": True,
    "RKHS": True,
    "RF": True,
    "XGB": HAS_XGBOOST,
    "LGBM": HAS_LIGHTGBM,
}


def get_models(names="all") -> list:
    """Instantiate genomic selection models by abbreviation.

    "all" returns every installed model; otherwise pass a list of
    abbreviations, e.g. ["GBLUP", "RF", "XGB"]. Abbreviations whose
    optional dependency isn't installed are skipped: silently for "all",
    with a UserWarning when they were requested explicitly. An alias (see
    MODEL_ALIASES) runs its target model, with a UserWarning; a model
    requested twice runs once.
    """
    if names == "all":
        abbreviations = list(AVAILABLE_MODELS.keys())
    else:
        requested = list(names)
        unknown = [
            abbr for abbr in requested if abbr not in AVAILABLE_MODELS and abbr not in MODEL_ALIASES
        ]
        if unknown:
            raise ValueError(f"Unknown model abbreviation(s): {unknown}")
        for abbr in requested:
            if abbr in MODEL_ALIASES:
                warnings.warn(
                    f"{abbr} is an alias for {MODEL_ALIASES[abbr]} (the same model, identical "
                    f"predictions); running {MODEL_ALIASES[abbr]}.",
                    UserWarning,
                    stacklevel=2,
                )
        abbreviations = list(dict.fromkeys(MODEL_ALIASES.get(abbr, abbr) for abbr in requested))
        missing = [abbr for abbr in abbreviations if not _INSTALLED.get(abbr, True)]
        if missing:
            warnings.warn(
                f"Skipping model(s) {', '.join(missing)}: optional dependency not installed. "
                "Install with 'pip install genopick[full]'.",
                UserWarning,
                stacklevel=2,
            )

    return [AVAILABLE_MODELS[abbr]() for abbr in abbreviations if _INSTALLED.get(abbr, True)]


def get_available_models() -> list:
    """Return the abbreviations of models whose dependencies are installed."""
    return [abbr for abbr, installed in _INSTALLED.items() if installed]


__all__ = [
    "GSModel",
    "AVAILABLE_MODELS",
    "MODEL_ALIASES",
    "MODEL_NOTES",
    "get_models",
    "get_available_models",
    "GBLUP",
    "BayesianRidge",
    "BayesLasso",
    "RKHS",
    "RFModel",
    "XGBoostModel",
    "LightGBMModel",
]
