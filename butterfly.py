"""Butterfly trade construction.

Given three bonds (short wing / belly / long wing), compute weights for:
  - 50/50 cash-neutral fly (equal notional in each wing, twice in belly)
  - DV01-neutral fly (wings hedge the belly's DV01 exactly)

Convention: 'long the belly' fly = +belly notional, -wing notionals.
Returns notionals (face) per $1mm of belly.
"""

from __future__ import annotations

from dataclasses import dataclass

from bond import Bond
from curve import YieldCurve


@dataclass
class FlyWeights:
    short_wing_notional: float
    belly_notional: float
    long_wing_notional: float
    belly_dv01: float
    short_wing_dv01_contrib: float
    long_wing_dv01_contrib: float
    net_dv01: float
    description: str


def cash_neutral_fly(short_wing: Bond, belly: Bond, long_wing: Bond,
                     curve: YieldCurve, belly_notional: float = 1_000_000) -> FlyWeights:
    """50/50 wings: split belly notional equally between the two wings."""
    wing_each = belly_notional / 2
    bd = belly.dv01(curve) * belly_notional / 100.0
    sw = -short_wing.dv01(curve) * wing_each / 100.0
    lw = -long_wing.dv01(curve) * wing_each / 100.0
    return FlyWeights(
        short_wing_notional=-wing_each,
        belly_notional=belly_notional,
        long_wing_notional=-wing_each,
        belly_dv01=bd,
        short_wing_dv01_contrib=sw,
        long_wing_dv01_contrib=lw,
        net_dv01=bd + sw + lw,
        description="50/50 cash-neutral",
    )


def dv01_neutral_fly(short_wing: Bond, belly: Bond, long_wing: Bond,
                     curve: YieldCurve, belly_notional: float = 1_000_000) -> FlyWeights:
    """Wings split belly's DV01 to keep total DV01 = 0 AND keep wing DV01s equal.

    System:
      sw_dv01 * N_sw + lw_dv01 * N_lw = belly_dv01 * N_belly  (DV01-neutral)
      sw_dv01 * N_sw = lw_dv01 * N_lw                          (equal wing risk)
    => each wing hedges half the belly DV01.
    """
    belly_dv_per_100 = belly.dv01(curve)
    sw_dv_per_100 = short_wing.dv01(curve)
    lw_dv_per_100 = long_wing.dv01(curve)

    belly_total_dv01 = belly_dv_per_100 * belly_notional / 100.0
    half = belly_total_dv01 / 2

    n_sw = half / sw_dv_per_100 * 100.0
    n_lw = half / lw_dv_per_100 * 100.0

    return FlyWeights(
        short_wing_notional=-n_sw,
        belly_notional=belly_notional,
        long_wing_notional=-n_lw,
        belly_dv01=belly_total_dv01,
        short_wing_dv01_contrib=-half,
        long_wing_dv01_contrib=-half,
        net_dv01=0.0,
        description="DV01-neutral (equal wing risk)",
    )


def fly_pnl(weights: FlyWeights, short_wing: Bond, belly: Bond, long_wing: Bond,
            base: YieldCurve, shocked: YieldCurve) -> float:
    """Mark-to-market P&L of a fly under a scenario."""
    def mv(bond, notional, curve):
        return bond.price(curve) * notional / 100.0

    mv0 = (mv(short_wing, weights.short_wing_notional, base)
           + mv(belly, weights.belly_notional, base)
           + mv(long_wing, weights.long_wing_notional, base))
    mv1 = (mv(short_wing, weights.short_wing_notional, shocked)
           + mv(belly, weights.belly_notional, shocked)
           + mv(long_wing, weights.long_wing_notional, shocked))
    return mv1 - mv0
