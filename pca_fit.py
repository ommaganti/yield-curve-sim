"""Empirical PCA calibration of the yield-curve factor model.

Fits principal components on the daily curve-change panel (real Treasury data
from data.py). The first three PCs are the textbook level / slope / curvature
factors. We extract:

  - loadings (eigenvectors) on the standard tenor grid
  - factor vols (sqrt of eigenvalues) in bp/day
  - share of variance explained

These replace the hand-tuned numbers previously hard-coded in shocks.py, so the
whole simulator (shocks, PCA decomposition, Monte-Carlo VaR) is calibrated to
real history. Sign convention is fixed so PC1 loads positive (a rate rise),
PC2 is a steepener (long-end positive), and PC3 is a positive-belly hump.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import data


@dataclass
class PCAModel:
    tenors: np.ndarray
    loadings: np.ndarray      # (n_factors, n_tenors), unit eigenvectors
    vols_daily: np.ndarray    # (n_factors,) bp/day
    var_explained: np.ndarray # (n_factors,) fraction
    mean_change: np.ndarray   # (n_tenors,) mean daily change bp (drift)
    n_obs: int
    date_start: str
    date_end: str

    @property
    def vols_annual(self):
        return self.vols_daily * np.sqrt(252)


def _orient(loading, target):
    """Flip eigenvector sign so it correlates positively with a target shape."""
    return loading if np.dot(loading, target) >= 0 else -loading


def fit(history=None, years=None, n_factors=3) -> PCAModel:
    if history is None:
        # Resolved here, not in the signature: a default argument is evaluated
        # once at import, which would pin the window to the year of first import.
        history = data.load_history(years if years is not None else data.default_years())
    tenors = data.STD_TENORS
    changes = data.curve_change_panel(history, tenors)  # (n_days, n_tenors) bp

    mean_change = changes.mean(axis=0)
    demeaned = changes - mean_change

    # Covariance + eigendecomposition (symmetric -> eigh)
    cov = np.cov(demeaned, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    total_var = eigvals.sum()
    loadings = []
    vols = []
    var_exp = []

    # orientation targets: level=flat, slope=linear in tenor, curvature=hump
    t = tenors
    targets = [
        np.ones_like(t),                                   # PC1 level
        (t - t.mean()) / t.std(),                          # PC2 slope
        -np.exp(-((np.log(t) - np.log(5)) ** 2) / 0.5) + 0.4,  # PC3 curvature(belly)
    ]
    for k in range(n_factors):
        vec = eigvecs[:, k]
        if k < len(targets):
            vec = _orient(vec, targets[k])
        loadings.append(vec)
        vols.append(np.sqrt(max(eigvals[k], 0.0)))  # eigenvalue is variance in bp^2
        var_exp.append(eigvals[k] / total_var)

    return PCAModel(
        tenors=tenors.copy(),
        loadings=np.array(loadings),
        vols_daily=np.array(vols),
        var_explained=np.array(var_exp),
        mean_change=mean_change,
        n_obs=len(changes),
        date_start=str(history.index[0].date()),
        date_end=str(history.index[-1].date()),
    )


def summary(model: PCAModel) -> str:
    lines = []
    lines.append(f"Empirical PCA — {model.n_obs} daily changes, "
                 f"{model.date_start} to {model.date_end}")
    names = ["PC1 (level)", "PC2 (slope)", "PC3 (curvature)"]
    lines.append(f"  {'factor':<16} {'vol bp/d':>9} {'vol bp/y':>9} {'var%':>7} {'cum%':>7}")
    cum = 0.0
    for i in range(len(model.vols_daily)):
        cum += model.var_explained[i]
        nm = names[i] if i < len(names) else f"PC{i+1}"
        lines.append(f"  {nm:<16} {model.vols_daily[i]:>9.2f} "
                     f"{model.vols_annual[i]:>9.1f} "
                     f"{model.var_explained[i]*100:>6.1f}% {cum*100:>6.1f}%")
    return "\n".join(lines)


def loadings_table(model: PCAModel) -> str:
    lines = ["  tenor   PC1     PC2     PC3"]
    for j, t in enumerate(model.tenors):
        lines.append(f"  {t:>5.2f}  {model.loadings[0][j]:>+6.3f}  "
                     f"{model.loadings[1][j]:>+6.3f}  {model.loadings[2][j]:>+6.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    m = fit()
    print(summary(m))
    print()
    print(loadings_table(m))
