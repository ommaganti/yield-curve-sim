"""VaR backtesting against realized history.

Takes a portfolio and the real daily curve-change panel, computes the realized
1-day P&L the portfolio *would* have experienced on each historical day, and
checks how often losses breached the model's VaR. Includes:

  - exception count vs expected
  - Kupiec Proportion-Of-Failures (POF) likelihood-ratio test
  - Basel "traffic light" zone (green/yellow/red)

This is the model-validation step a risk desk runs before trusting a VaR number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

import data
from curve import YieldCurve
from portfolio import Portfolio


@dataclass
class BacktestResult:
    confidence: float
    n_days: int
    exceptions: int
    expected_exceptions: float
    exception_rate: float
    kupiec_lr: float
    kupiec_pvalue: float
    var_used: float
    zone: str            # Basel traffic light
    realized_pnl: np.ndarray

    def lines(self):
        return [
            f"  Confidence           : {self.confidence*100:.0f}%",
            f"  Backtest days        : {self.n_days:,}",
            f"  VaR threshold (loss) : ${self.var_used:,.0f}",
            f"  Exceptions           : {self.exceptions}  "
            f"(expected {self.expected_exceptions:.1f})",
            f"  Exception rate       : {self.exception_rate*100:.2f}%  "
            f"(target {(1-self.confidence)*100:.0f}%)",
            f"  Kupiec POF LR        : {self.kupiec_lr:.3f}  "
            f"(p={self.kupiec_pvalue:.3f})",
            f"  Kupiec verdict       : "
            f"{'model OK' if self.kupiec_pvalue > 0.05 else 'REJECT at 5%'}",
            f"  Basel traffic light  : {self.zone}",
        ]


def realized_pnl(portfolio: Portfolio, base: YieldCurve, change_panel: np.ndarray,
                 tenors=None) -> np.ndarray:
    """Apply each historical daily curve change to today's curve, revalue, and
    record P&L. Uses the actual realized shocks — a true out-of-sample-style test
    of the VaR number against history."""
    if tenors is None:
        tenors = data.STD_TENORS
    mv0 = portfolio.market_value(base)
    pnl = np.empty(len(change_panel))
    for i, dy_bp in enumerate(change_panel):
        shocked = base.shift(dy_bp)
        pnl[i] = portfolio.market_value(shocked) - mv0
    return pnl


def kupiec_pof(exceptions: int, n: int, confidence: float):
    """Kupiec proportion-of-failures likelihood-ratio test.
    H0: the true exception probability equals 1 - confidence."""
    p = 1 - confidence
    x = exceptions
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    else:
        phat = x / n
        # guard against phat=1
        phat = min(max(phat, 1e-12), 1 - 1e-12)
        lr = -2 * (np.log((1 - p) ** (n - x) * p ** x)
                   - np.log((1 - phat) ** (n - x) * phat ** x))
    pvalue = 1 - stats.chi2.cdf(lr, df=1)
    return float(lr), float(pvalue)


def basel_zone(exceptions: int, n: int, confidence: float) -> str:
    """Basel traffic-light, scaled to a 250-day-equivalent exception count."""
    if confidence < 0.985:  # traffic light is defined for 99%
        return "n/a (99% only)"
    scaled = exceptions * (250 / n) if n else 0
    if scaled <= 4:
        return "GREEN"
    elif scaled <= 9:
        return "YELLOW"
    return "RED"


def backtest_var(portfolio: Portfolio, base: YieldCurve, var_loss: float,
                 change_panel: np.ndarray, confidence: float) -> BacktestResult:
    pnl = realized_pnl(portfolio, base, change_panel)
    n = len(pnl)
    exceptions = int(np.sum(pnl < -var_loss))
    expected = n * (1 - confidence)
    lr, pval = kupiec_pof(exceptions, n, confidence)
    zone = basel_zone(exceptions, n, confidence)
    return BacktestResult(
        confidence=confidence,
        n_days=n,
        exceptions=exceptions,
        expected_exceptions=expected,
        exception_rate=exceptions / n if n else 0.0,
        kupiec_lr=lr,
        kupiec_pvalue=pval,
        var_used=var_loss,
        zone=zone,
        realized_pnl=pnl,
    )
