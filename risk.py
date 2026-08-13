"""Monte Carlo VaR / Expected Shortfall via PCA factor sampling.

The three PCA factors (level/slope/curvature) are taken as independent normals
with the daily vols calibrated in shocks.py. Each draw produces a curve shock;
we revalue the portfolio and collect the P&L distribution. VaR/ES are read off
the empirical quantiles.

Independence of PCs is the standard simplifying assumption — by construction
principal components are uncorrelated, so this is internally consistent with the
factor model (though real residual/fat-tail structure is ignored).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from curve import YieldCurve
from portfolio import Portfolio
import shocks


@dataclass
class VaRResult:
    horizon_days: int
    n_sims: int
    mean_pnl: float
    std_pnl: float
    var95: float          # loss number, positive = loss
    var99: float
    es95: float           # expected shortfall (avg loss beyond VaR)
    es99: float
    worst: float
    best: float
    pnl_samples: np.ndarray

    def summary_lines(self, mv: float):
        def pct(x):
            return f"{x/mv*100:+.3f}%" if mv else ""
        return [
            f"  Horizon              : {self.horizon_days}-day  ({self.n_sims:,} sims)",
            f"  Mean P&L             : ${self.mean_pnl:>+14,.0f}  {pct(self.mean_pnl)}",
            f"  Std dev              : ${self.std_pnl:>14,.0f}",
            f"  95% VaR (loss)       : ${self.var95:>14,.0f}  {pct(-self.var95)}",
            f"  99% VaR (loss)       : ${self.var99:>14,.0f}  {pct(-self.var99)}",
            f"  95% Expected Shortf. : ${self.es95:>14,.0f}  {pct(-self.es95)}",
            f"  99% Expected Shortf. : ${self.es99:>14,.0f}  {pct(-self.es99)}",
            f"  Worst draw           : ${self.worst:>+14,.0f}  {pct(self.worst)}",
            f"  Best draw            : ${self.best:>+14,.0f}  {pct(self.best)}",
        ]


def sample_curves(base: YieldCurve, n_sims: int, horizon_days: int = 1,
                  seed: int | None = 42):
    """Generate n_sims shocked curves from the PCA factor model.
    Factor shock over `horizon_days` scales daily vol by sqrt(horizon)."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(horizon_days)
    # draw standard-normal factor sigmas
    z = rng.standard_normal((n_sims, 3)) * scale
    vols = shocks.PCA_VOLS_DAILY
    l1 = np.interp(base.tenors, shocks.PCA_TENORS, shocks.PC1_LOADING)
    l2 = np.interp(base.tenors, shocks.PCA_TENORS, shocks.PC2_LOADING)
    l3 = np.interp(base.tenors, shocks.PCA_TENORS, shocks.PC3_LOADING)
    # shock matrix: (n_sims, n_tenors) in bp
    shock_bp = (z[:, [0]] * vols[0] * l1
                + z[:, [1]] * vols[1] * l2
                + z[:, [2]] * vols[2] * l3)
    return shock_bp


def monte_carlo_var(portfolio: Portfolio, base: YieldCurve, n_sims: int = 5000,
                    horizon_days: int = 1, seed: int | None = 42) -> VaRResult:
    mv0 = portfolio.market_value(base)
    shock_bp = sample_curves(base, n_sims, horizon_days, seed)

    pnl = np.empty(n_sims)
    for i in range(n_sims):
        shocked = base.shift(shock_bp[i])
        pnl[i] = portfolio.market_value(shocked) - mv0

    pnl_sorted = np.sort(pnl)
    # VaR as positive loss number
    var95 = -np.quantile(pnl, 0.05)
    var99 = -np.quantile(pnl, 0.01)
    # ES = mean of the tail beyond VaR
    tail95 = pnl[pnl <= -var95]
    tail99 = pnl[pnl <= -var99]
    es95 = -tail95.mean() if len(tail95) else var95
    es99 = -tail99.mean() if len(tail99) else var99

    return VaRResult(
        horizon_days=horizon_days,
        n_sims=n_sims,
        mean_pnl=float(pnl.mean()),
        std_pnl=float(pnl.std()),
        var95=float(var95),
        var99=float(var99),
        es95=float(es95),
        es99=float(es99),
        worst=float(pnl_sorted[0]),
        best=float(pnl_sorted[-1]),
        pnl_samples=pnl,
    )


def parametric_var(portfolio: Portfolio, base: YieldCurve,
                   horizon_days: int = 1) -> dict:
    """Closed-form delta-normal VaR cross-check using DV01 and factor vols.
    Treats portfolio P&L as linear in the three factors."""
    mv0 = portfolio.market_value(base)
    # bump each factor by +1 daily sigma, measure P&L sensitivity
    sens = []
    for i in range(3):
        sig = [0, 0, 0]
        sig[i] = 1.0
        up = shocks.pca_shock(base, sig[0], sig[1], sig[2], horizon="daily")
        sens.append(portfolio.market_value(up) - mv0)  # $ per 1 daily sigma
    sens = np.array(sens)
    # factors independent unit-variance -> portfolio variance = sum of squares
    sigma_pnl = np.sqrt(np.sum(sens ** 2)) * np.sqrt(horizon_days)
    return {
        "sigma_pnl": float(sigma_pnl),
        "var95": float(1.645 * sigma_pnl),
        "var99": float(2.326 * sigma_pnl),
        "factor_sens": sens,  # $ P&L per +1σ of [PC1, PC2, PC3]
    }
