"""Bond pricing and risk analytics.

Uses full curve revaluation for effective duration / DV01 / convexity, so the
numbers stay meaningful under non-parallel deformations. The analytical
(YTM-based) duration is also exposed for sanity-checking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from curve import YieldCurve
from shocks import parallel

# Standard KRD buckets (years). Bumps are triangular tents that fall to zero
# at the neighbouring buckets, so summing all KRDs reproduces a parallel shift.
KRD_BUCKETS = np.array([0.5, 2.0, 5.0, 10.0, 20.0, 30.0])


@dataclass
class Bond:
    coupon: float       # annual coupon rate, decimal (0.04 = 4%)
    maturity: float     # years
    face: float = 100.0
    freq: int = 2       # coupons per year (2 = semiannual)

    def cashflows(self):
        n = int(round(self.maturity * self.freq))
        times = np.arange(1, n + 1) / self.freq
        cf = np.full(n, self.coupon * self.face / self.freq)
        cf[-1] += self.face
        return times, cf

    # ---- pricing ----

    def price(self, curve: YieldCurve) -> float:
        """Price by discounting each cashflow at the curve's zero rate for its tenor."""
        times, cf = self.cashflows()
        return float(np.sum(cf * curve.discount(times)))

    def ytm(self, curve: YieldCurve) -> float:
        """Single yield that reprices the bond off its discounted-cashflow price."""
        p = self.price(curve)
        times, cf = self.cashflows()

        def f(y):
            df = 1.0 / (1.0 + y / self.freq) ** (times * self.freq)
            return float(np.sum(cf * df) - p)

        return brentq(f, 1e-4, 0.50)

    # ---- analytical (single-yield) duration / convexity ----

    def macaulay_duration(self, curve: YieldCurve) -> float:
        y = self.ytm(curve)
        times, cf = self.cashflows()
        df = 1.0 / (1.0 + y / self.freq) ** (times * self.freq)
        pv = cf * df
        return float(np.sum(times * pv) / np.sum(pv))

    def modified_duration(self, curve: YieldCurve) -> float:
        y = self.ytm(curve)
        return self.macaulay_duration(curve) / (1.0 + y / self.freq)

    def analytical_convexity(self, curve: YieldCurve) -> float:
        y = self.ytm(curve)
        times, cf = self.cashflows()
        df = 1.0 / (1.0 + y / self.freq) ** (times * self.freq)
        pv = cf * df
        weight = times * (times + 1.0 / self.freq)
        return float(np.sum(weight * pv) / (np.sum(pv) * (1 + y / self.freq) ** 2))

    # ---- effective (full revaluation) risk ----

    def effective_duration(self, curve: YieldCurve, bump_bp: float = 1.0) -> float:
        p0 = self.price(curve)
        p_up = self.price(parallel(curve, bump_bp))
        p_dn = self.price(parallel(curve, -bump_bp))
        return float((p_dn - p_up) / (2 * p0 * bump_bp / 10000.0))

    def effective_convexity(self, curve: YieldCurve, bump_bp: float = 1.0) -> float:
        p0 = self.price(curve)
        p_up = self.price(parallel(curve, bump_bp))
        p_dn = self.price(parallel(curve, -bump_bp))
        return float((p_up + p_dn - 2 * p0) / (p0 * (bump_bp / 10000.0) ** 2))

    def dv01(self, curve: YieldCurve) -> float:
        """Dollar value of a 1 bp parallel down move (positive number)."""
        p0 = self.price(curve)
        p_dn = self.price(parallel(curve, -1.0))
        return float(p_dn - p0)

    # ---- key rate durations ----

    def key_rate_durations(self, curve: YieldCurve, buckets=None, bump_bp: float = 1.0):
        """Triangular bumps centred on each bucket, zero at neighbouring buckets.
        Returns dict {bucket_years: KRD}. Sum of KRDs ~= effective duration."""
        if buckets is None:
            buckets = KRD_BUCKETS
        buckets = np.asarray(buckets, dtype=float)
        p0 = self.price(curve)
        result = {}
        for i, kt in enumerate(buckets):
            lo = buckets[i - 1] if i > 0 else 0.0
            hi = buckets[i + 1] if i < len(buckets) - 1 else buckets[-1] * 1.5

            tent = np.zeros_like(curve.tenors)
            for j, t in enumerate(curve.tenors):
                if lo < t <= kt:
                    tent[j] = (t - lo) / (kt - lo) if kt > lo else 0.0
                elif kt < t < hi:
                    tent[j] = (hi - t) / (hi - kt) if hi > kt else 0.0
                elif t == kt:
                    tent[j] = 1.0
            shocks = tent * bump_bp
            p_up = self.price(curve.shift(shocks))
            p_dn = self.price(curve.shift(-shocks))
            krd = (p_dn - p_up) / (2 * p0 * bump_bp / 10000.0)
            result[float(kt)] = float(krd)
        return result

    def __repr__(self):
        return f"Bond({self.coupon*100:.2f}% {self.maturity:g}y)"
