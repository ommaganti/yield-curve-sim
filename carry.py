"""Carry, rolldown, and full holding-period return decomposition.

Total HPR ≈ yield income + rolldown + curve_pnl + convexity_adj

  - yield income: coupon + reinvestment over the holding period
  - rolldown: P&L from the bond sliding down a *static* curve as it ages
  - curve_pnl: linear duration-based P&L from observed curve change
  - convexity_adj: second-order correction for the curve change
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bond import Bond
from curve import YieldCurve


@dataclass
class ReturnDecomp:
    total: float
    yield_income: float
    rolldown: float
    curve_pnl: float
    convexity_adj: float
    unexplained: float

    def as_dict(self):
        return {
            "total": self.total,
            "yield_income": self.yield_income,
            "rolldown": self.rolldown,
            "curve_pnl": self.curve_pnl,
            "convexity_adj": self.convexity_adj,
            "unexplained": self.unexplained,
        }


def decompose_return(bond: Bond, curve_now: YieldCurve, curve_then: YieldCurve,
                     horizon_years: float) -> ReturnDecomp:
    """Decompose a bond's holding-period return per 100 face."""
    p0 = bond.price(curve_now)

    # 1) Yield income: coupons received in the window. Ignore reinvestment for
    #    simplicity (small effect at short horizons).
    times, cf = bond.cashflows()
    coupons_in_window = float(np.sum(cf[times <= horizon_years] *
                                     (times[times <= horizon_years] > 0)))
    # subtract face redemption if maturity falls in window (handled separately)
    if times[-1] <= horizon_years:
        coupons_in_window -= bond.face

    # 2) Rolldown: price the *same* bond aged by horizon_years against the
    #    *unchanged* curve. New maturity = old - horizon.
    aged_maturity = bond.maturity - horizon_years
    if aged_maturity <= 0:
        rolldown = bond.face - p0  # matured at par
        curve_pnl = 0.0
        convexity_adj = 0.0
        total = coupons_in_window + rolldown
        return ReturnDecomp(total, coupons_in_window, rolldown, 0, 0, 0)

    aged_bond = Bond(coupon=bond.coupon, maturity=aged_maturity,
                     face=bond.face, freq=bond.freq)
    p_rolled_static = aged_bond.price(curve_now)
    rolldown = p_rolled_static - p0

    # 3) Curve P&L: revalue aged bond on the *new* curve, subtract static-curve price.
    p_rolled_actual = aged_bond.price(curve_then)
    curve_change_pnl = p_rolled_actual - p_rolled_static

    # 4) Split curve P&L into duration (linear) and convexity (quadratic).
    #    Use the aged bond's effective duration/convexity at the *starting*
    #    curve to attribute the move.
    mod_dur = aged_bond.effective_duration(curve_now)
    conv = aged_bond.effective_convexity(curve_now)
    # average yield change (bp) — approximate parallel-equivalent shift
    delta_y_bp = float(np.mean(curve_then.yields - curve_now.yields)) * 100
    delta_y = delta_y_bp / 10000.0
    duration_pnl = -mod_dur * delta_y * p_rolled_static
    convexity_pnl = 0.5 * conv * (delta_y ** 2) * p_rolled_static

    # Whatever the linear+quadratic terms don't catch (non-parallel residual)
    unexplained = curve_change_pnl - duration_pnl - convexity_pnl

    total = coupons_in_window + rolldown + curve_change_pnl
    return ReturnDecomp(
        total=total,
        yield_income=coupons_in_window,
        rolldown=rolldown,
        curve_pnl=duration_pnl,
        convexity_adj=convexity_pnl,
        unexplained=unexplained,
    )
