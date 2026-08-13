"""Curve deformation primitives + PCA factor shocks.

Two shock families:
  1. Stylized: parallel, steepener/flattener (bull/bear), twist, butterfly.
  2. PCA factor shocks: level (PC1), slope (PC2), curvature (PC3) calibrated
     on synthetic historical-style covariance (loadings hand-tuned to match
     empirical Treasury PCA literature: PC1 ~ flat, PC2 ~ linear in tenor,
     PC3 ~ hump at the belly).
"""

from __future__ import annotations

import numpy as np

from curve import YieldCurve


# ---- Stylized shocks ----

def parallel(curve: YieldCurve, bp: float) -> YieldCurve:
    return curve.shift(bp)


def _linear_shock(tenors, short_bp, long_bp):
    t = tenors
    w = (t - t.min()) / (t.max() - t.min())
    return short_bp * (1 - w) + long_bp * w


def bull_steepener(curve: YieldCurve, magnitude_bp: float = 25) -> YieldCurve:
    """Short end rallies more than long end. Front -magnitude, long -magnitude/3."""
    return curve.shift(_linear_shock(curve.tenors, -magnitude_bp, -magnitude_bp / 3))


def bear_steepener(curve: YieldCurve, magnitude_bp: float = 25) -> YieldCurve:
    """Long end sells off more than short end."""
    return curve.shift(_linear_shock(curve.tenors, magnitude_bp / 3, magnitude_bp))


def bull_flattener(curve: YieldCurve, magnitude_bp: float = 25) -> YieldCurve:
    """Long end rallies more than short end."""
    return curve.shift(_linear_shock(curve.tenors, -magnitude_bp / 3, -magnitude_bp))


def bear_flattener(curve: YieldCurve, magnitude_bp: float = 25) -> YieldCurve:
    """Short end sells off more than long end."""
    return curve.shift(_linear_shock(curve.tenors, magnitude_bp, magnitude_bp / 3))


def twist(curve: YieldCurve, short_bp: float, long_bp: float, pivot: float = 5.0) -> YieldCurve:
    """Pivot-based twist: short tenors get short_bp, long tenors get long_bp,
    with smooth transition through pivot."""
    t = curve.tenors
    # logistic transition around pivot
    w = 1.0 / (1.0 + np.exp(-(t - pivot)))
    shocks = short_bp * (1 - w) + long_bp * w
    return curve.shift(shocks)


def butterfly(curve: YieldCurve, wing_bp: float, belly_bp: float, belly_tenor: float = 5.0) -> YieldCurve:
    """Belly moves one way (belly_bp), wings the other (wing_bp).
    Weight is gaussian around belly_tenor in log-tenor space."""
    t = curve.tenors
    log_dist = np.log(t / belly_tenor)
    w = np.exp(-(log_dist ** 2) / 0.5)
    shocks = belly_bp * w + wing_bp * (1 - w)
    return curve.shift(shocks)


# ---- PCA factor shocks ----
#
# Loadings calibrated from typical USD Treasury PCA results.
# Daily curve-change vols (bp): PC1≈6, PC2≈3, PC3≈1.5. Multiply by sqrt(252)
# for annual ≈ 95, 48, 24 bp.

PCA_TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])

# PC1: roughly uniform, slight tilt to belly
PC1_LOADING = np.array([0.30, 0.31, 0.32, 0.33, 0.34, 0.34, 0.33, 0.32, 0.30, 0.28])
# PC2: monotonic slope, sign flips around 5y
PC2_LOADING = np.array([-0.45, -0.40, -0.32, -0.20, -0.10, 0.05, 0.18, 0.30, 0.42, 0.45])
# PC3: hump at belly, opposite sign at wings
PC3_LOADING = np.array([0.30, 0.25, 0.10, -0.15, -0.30, -0.40, -0.25, -0.05, 0.30, 0.40])

# Daily vols (bp) — these are FALLBACK defaults, overwritten by calibrate()
# once empirical PCA has been fit on real Treasury history (see pca_fit.py).
PCA_VOLS_DAILY = np.array([6.0, 3.0, 1.5])

# Annualized vols (bp), trading-day convention
PCA_VOLS_ANNUAL = PCA_VOLS_DAILY * np.sqrt(252)

# Provenance flag so callers can report whether factors are empirical or stylized
CALIBRATION = "hand-tuned (fallback)"


def calibrate(model):
    """Overwrite the module's PCA factors from a fitted pca_fit.PCAModel so that
    every downstream tool (shocks, decomposition, Monte-Carlo VaR) runs on
    empirically-calibrated factors instead of the hand-tuned defaults."""
    global PCA_TENORS, PC1_LOADING, PC2_LOADING, PC3_LOADING
    global PCA_VOLS_DAILY, PCA_VOLS_ANNUAL, CALIBRATION
    PCA_TENORS = np.asarray(model.tenors, dtype=float)
    PC1_LOADING = np.asarray(model.loadings[0], dtype=float)
    PC2_LOADING = np.asarray(model.loadings[1], dtype=float)
    PC3_LOADING = np.asarray(model.loadings[2], dtype=float)
    PCA_VOLS_DAILY = np.asarray(model.vols_daily[:3], dtype=float)
    PCA_VOLS_ANNUAL = PCA_VOLS_DAILY * np.sqrt(252)
    CALIBRATION = f"empirical PCA {model.date_start}..{model.date_end} (n={model.n_obs})"


def pca_shock(curve: YieldCurve, pc1_sigma: float = 0.0, pc2_sigma: float = 0.0,
              pc3_sigma: float = 0.0, horizon: str = "daily") -> YieldCurve:
    """Apply PCA factor shock in units of sigmas.
    horizon: 'daily' or 'annual' — picks which vol scale to use."""
    vols = PCA_VOLS_DAILY if horizon == "daily" else PCA_VOLS_ANNUAL
    # Interpolate loadings onto curve's tenor grid
    l1 = np.interp(curve.tenors, PCA_TENORS, PC1_LOADING)
    l2 = np.interp(curve.tenors, PCA_TENORS, PC2_LOADING)
    l3 = np.interp(curve.tenors, PCA_TENORS, PC3_LOADING)
    shock_bp = pc1_sigma * vols[0] * l1 + pc2_sigma * vols[1] * l2 + pc3_sigma * vols[2] * l3
    return curve.shift(shock_bp)


def pca_explain(curve_before: YieldCurve, curve_after: YieldCurve, horizon: str = "daily"):
    """Decompose an arbitrary curve move into PC1/PC2/PC3 sigmas (least-squares)."""
    delta_bp = (curve_after.yields - curve_before.yields) * 100  # to bp
    L = np.column_stack([
        np.interp(curve_before.tenors, PCA_TENORS, PC1_LOADING),
        np.interp(curve_before.tenors, PCA_TENORS, PC2_LOADING),
        np.interp(curve_before.tenors, PCA_TENORS, PC3_LOADING),
    ])
    vols = PCA_VOLS_DAILY if horizon == "daily" else PCA_VOLS_ANNUAL
    # solve L @ (sigmas * vols) = delta_bp
    coefs, *_ = np.linalg.lstsq(L, delta_bp, rcond=None)
    sigmas = coefs / vols
    residual_bp = delta_bp - L @ (sigmas * vols)
    var_total = np.var(delta_bp)
    var_resid = np.var(residual_bp)
    r2 = 1 - var_resid / var_total if var_total > 0 else 1.0
    return {"pc1": sigmas[0], "pc2": sigmas[1], "pc3": sigmas[2],
            "r2": r2, "residual_bp": residual_bp}
