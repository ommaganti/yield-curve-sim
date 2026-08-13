"""Historical curve-move scenarios.

Each scenario is a dict {tenor_years: bp_change} describing the cumulative
curve shift over the named episode. Applied to whatever curve you pass in,
not the historical starting curve — so the question is "what if this same
shape of move happened from today?"

Sources: Treasury daily par yields (treasury.gov, FRED DGS series).
Numbers are rounded to nearest 5bp.
"""

from __future__ import annotations

import numpy as np

from curve import YieldCurve


# tenor -> bp shift
HISTORICAL_MOVES = {
    "Taper Tantrum (May-Sep 2013)": {
        # Bernanke's "tapering" comments. Bear steepener.
        # 2y +35, 5y +110, 10y +130, 30y +110
        0.25: +5, 0.5: +5, 1: +10, 2: +35, 3: +70, 5: +110,
        7: +125, 10: +130, 20: +120, 30: +110,
    },
    "GFC Flight-to-Quality (Sep-Dec 2008)": {
        # Massive bull flattener as Fed cut and long-end rallied.
        # 2y -200, 5y -180, 10y -150, 30y -100
        0.25: -350, 0.5: -300, 1: -240, 2: -200, 3: -190, 5: -180,
        7: -165, 10: -150, 20: -120, 30: -100,
    },
    "COVID Shock (Feb-Mar 2020)": {
        # Front-end collapsed to zero, long end rallied less. Bull steepener
        # in absolute terms but extreme front-end dislocation.
        0.25: -150, 0.5: -145, 1: -135, 2: -120, 3: -110, 5: -95,
        7: -85, 10: -75, 20: -55, 30: -50,
    },
    "2022 Hiking Cycle (Jan-Oct 2022)": {
        # Fastest hiking cycle in 40 years. Massive bear flattener.
        # 2y +400, 10y +260, 30y +180
        0.25: +375, 0.5: +400, 1: +420, 2: +400, 3: +375, 5: +320,
        7: +290, 10: +260, 20: +210, 30: +180,
    },
    "SVB / Banking Stress (Mar 2023)": {
        # Sharp bull steepener over ~2 weeks as front-end repriced rate cuts.
        # 2y -100, 5y -70, 10y -45, 30y -30
        0.25: -50, 0.5: -75, 1: -90, 2: -100, 3: -85, 5: -70,
        7: -55, 10: -45, 20: -35, 30: -30,
    },
    "Fed Pivot (Oct-Dec 2023)": {
        # Bull steepener-ish: long end rallied hard as inflation cooled.
        0.25: -10, 0.5: -15, 1: -25, 2: -75, 3: -85, 5: -95,
        7: -100, 10: -100, 20: -90, 30: -85,
    },
}


def apply_historical(base: YieldCurve, name: str) -> YieldCurve:
    """Apply a named historical move to `base` by interpolating the bp shifts
    onto the base curve's tenor grid."""
    if name not in HISTORICAL_MOVES:
        raise KeyError(f"Unknown scenario: {name}. Options: {list(HISTORICAL_MOVES)}")
    move = HISTORICAL_MOVES[name]
    src_t = np.array(sorted(move.keys()))
    src_bp = np.array([move[t] for t in src_t])
    shifts_bp = np.interp(base.tenors, src_t, src_bp)
    return base.shift(shifts_bp)


def all_historical_scenarios(base: YieldCurve) -> dict[str, YieldCurve]:
    return {name: apply_historical(base, name) for name in HISTORICAL_MOVES}
