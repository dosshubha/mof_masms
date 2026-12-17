import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t
from itertools import product
from sklearn.linear_model import LinearRegression
#from tof import calc_tof #make sure to uncomment this and have the tof.py from navicat volcanic in the path

# ============================================================
# input 
# ============================================================

TARGETS = ["INT3", "TS1", "INT5", "TS2"]
FEATURES = ["INT2_FECB", "INT4_FEOF"]

TEMPERATURE = 463.15
DGR = -151.1
COEFF = [0, 0, 0, 1, 0, 0, 1]

ALPHA = 0.05


# ============================================================
# fit models
# ============================================================

def fit_bvlr_models(df):

    models = {}

    for target in TARGETS:

        sub = df[FEATURES + [target]].dropna()

        X = sub[FEATURES].to_numpy(dtype=float)
        y = sub[target].to_numpy(dtype=float)

        n = len(y)
        p = 3  # intercept + two descriptors

        if n <= p:
            raise ValueError(
                f"Not enough observations for {target}: n={n}"
            )

        X_design = np.column_stack([np.ones(n), X])

        if np.linalg.matrix_rank(X_design) < p:
            raise ValueError(
                f"Rank-deficient design matrix for {target}"
            )

        model = LinearRegression().fit(X, y)

        residuals = y - model.predict(X)

        # Residual standard error, using n-p degrees of freedom
        s2 = np.sum(residuals**2) / (n - p)

        models[target] = {
            "model": model,
            "n": n,
            "p": p,
            "s": np.sqrt(s2),
            "xtx_inv": np.linalg.inv(
                X_design.T @ X_design
            ),
        }

    return models


# ============================================================
# calculate prediction intervals
# ============================================================

def energy_prediction_intervals(
    models, fecb, feof, alpha=0.05
):

    x = np.array([[fecb, feof]], dtype=float)
    x0 = np.array([1.0, fecb, feof], dtype=float)

    results = {}

    for target in TARGETS:

        info = models[target]

        mean = float(info["model"].predict(x)[0])

        # Leverage of the new descriptor position
        h0 = float(x0 @ info["xtx_inv"] @ x0)

        # Standard error of prediction
        se_pred = info["s"] * np.sqrt(1.0 + h0)

        # Student-t multiplier
        tcrit = t.ppf(
            1.0 - alpha / 2.0,
            df=info["n"] - info["p"]
        )

        delta = tcrit * se_pred

        results[target] = {
            "mean": mean,
            "low": mean - delta,
            "high": mean + delta,
            "half_width": delta,
            "leverage": h0,
        }

    return results


# ============================================================
# 4. calculate tof from profile --referenced to specific value
# ============================================================

def calculate_logtof(
    fecb, feof, energies,
    dGr=DGR, temperature=TEMPERATURE
):
    ref_tof = -2.3813555196090186 ## put the reference value
    profile = np.array([
        0.0,
        fecb,
        energies["INT3"],
        energies["TS1"],
        feof,
        energies["INT5"],
        energies["TS2"]
    ], dtype=float)

    try:
        tof = calc_tof(
            profile,
            dGr,
            temperature,
            COEFF,
            exact=True
        )[0]

        if not np.isfinite(tof) or tof <= 0:
            return np.nan

        return np.log10(tof) -ref_tof

    except (ValueError, OverflowError, FloatingPointError):
        return np.nan


# ============================================================
# 5. MIN-MAX UNCERTAINTY PROPAGATION
# ============================================================

def tof_minmax(
    models, fecb, feof,
    alpha=ALPHA
):

    intervals = energy_prediction_intervals(
        models, fecb, feof, alpha
    )

    # Central prediction
    central_energies = {
        target: intervals[target]["mean"]
        for target in TARGETS
    }

    logtof_central = calculate_logtof(
        fecb, feof, central_energies
    )

    # All 2^4 = 16 lower/upper combinations
    corner_values = []

    for choices in product(["low", "high"], repeat=4):

        energies = {
            target: intervals[target][choice]
            for target, choice in zip(TARGETS, choices)
        }

        logtof = calculate_logtof(
            fecb, feof, energies
        )

        if np.isfinite(logtof):
            corner_values.append(logtof)

    if not corner_values:
        return {
            "logTOF_central": logtof_central,
            "logTOF_min": np.nan,
            "logTOF_max": np.nan,
            "uncertainty_width_logTOF": np.nan,
            "n_valid_corners": 0
        }

    corner_values = np.asarray(corner_values)

    return {
        "logTOF_central": logtof_central,
        "logTOF_min": np.min(corner_values),
        "logTOF_max": np.max(corner_values),
        "uncertainty_width_logTOF":
            np.max(corner_values) - np.min(corner_values),
        "n_valid_corners": len(corner_values)
    }


