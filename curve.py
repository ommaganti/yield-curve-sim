"""Yield curve representation, interpolation, and Nelson-Siegel-Svensson fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

# Synthetic US Treasury par curve (approx late-May 2026, post-normalization)
# Tenors in years, yields in percent.
BASE_TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
BASE_YIELDS = np.array([4.30, 4.20, 4.10, 4.00, 4.00, 4.05, 4.15, 4.30, 4.60, 4.55])


@dataclass
class YieldCurve:
    tenors: np.ndarray  # years
    yields: np.ndarray  # percent

    def __post_init__(self):
        self.tenors = np.asarray(self.tenors, dtype=float)
        self.yields = np.asarray(self.yields, dtype=float)
        self._spline = CubicSpline(self.tenors, self.yields, extrapolate=True)

    def y(self, t):
        """Interpolated yield (percent) at tenor t (years). Accepts scalar or array."""
        t = np.asarray(t, dtype=float)
        return self._spline(np.clip(t, self.tenors.min(), self.tenors.max()))

    def shift(self, delta_bp) -> "YieldCurve":
        """Return a new curve shifted by delta_bp at each tenor (basis points)."""
        delta_bp = np.asarray(delta_bp, dtype=float)
        if delta_bp.ndim == 0:
            delta_bp = np.full_like(self.tenors, float(delta_bp))
        return YieldCurve(self.tenors.copy(), self.yields + delta_bp / 100.0)

    def discount(self, t, freq=2):
        """Discount factor at tenor t. Uses semi-annual compounding by default to
        match US Treasury par-yield quotation convention. For a desk-grade tool
        you'd bootstrap zeros from par; here we treat the par curve as the zero
        curve (small error for a smooth curve, lets modified ≈ effective duration)."""
        y = self.y(t) / 100.0
        t = np.asarray(t, dtype=float)
        return (1 + y / freq) ** (-freq * t)

    def copy(self) -> "YieldCurve":
        return YieldCurve(self.tenors.copy(), self.yields.copy())


# ---- Nelson-Siegel-Svensson ----

def nss(t, beta0, beta1, beta2, beta3, tau1, tau2):
    """Nelson-Siegel-Svensson functional form. t in years, returns yield in %."""
    t = np.maximum(np.asarray(t, dtype=float), 1e-8)
    a = (1 - np.exp(-t / tau1)) / (t / tau1)
    b = a - np.exp(-t / tau1)
    c = (1 - np.exp(-t / tau2)) / (t / tau2) - np.exp(-t / tau2)
    return beta0 + beta1 * a + beta2 * b + beta3 * c


def fit_nss(curve: YieldCurve):
    """Fit NSS parameters to a curve. Returns dict of fitted params.

    Uses bounded least-squares (trf) with several tau seedings and keeps the
    best fit. Bounds keep betas in a sane percent range and taus positive, which
    prevents the degenerate local minima a plain LM solve can fall into on
    upward-sloping curves."""
    keys = ["beta0", "beta1", "beta2", "beta3", "tau1", "tau2"]

    def resid(p):
        b0, b1, b2, b3, t1, t2 = p
        return nss(curve.tenors, b0, b1, b2, b3, t1, t2) - curve.yields

    lo = [-30, -30, -30, -30, 0.05, 0.05]
    hi = [30, 30, 30, 30, 30, 30]
    long_y = float(curve.yields[-1])
    slope = float(curve.yields[0] - curve.yields[-1])

    best, best_cost = None, np.inf
    for t1 in (0.5, 1.5, 3.0):
        for t2 in (5.0, 10.0, 20.0):
            x0 = np.array([long_y, slope, 0.0, 0.0, t1, t2])
            x0 = np.clip(x0, lo, hi)
            try:
                sol = least_squares(resid, x0, bounds=(lo, hi),
                                    method="trf", max_nfev=5000)
            except Exception:
                continue
            if sol.cost < best_cost:
                best_cost, best = sol.cost, sol.x
    if best is None:  # fallback
        best = np.array([long_y, slope, 0.0, 0.0, 2.0, 8.0])
    return dict(zip(keys, best))


def curve_from_nss(params, tenors=None):
    """Build a YieldCurve from NSS parameters."""
    if tenors is None:
        tenors = BASE_TENORS
    y = nss(tenors, **params)
    return YieldCurve(tenors, y)


def base_curve() -> YieldCurve:
    return YieldCurve(BASE_TENORS.copy(), BASE_YIELDS.copy())
