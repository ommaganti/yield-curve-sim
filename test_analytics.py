"""Pytest suite for the yield-curve toolkit.

Mirrors validate.py as proper unit tests so the project has a real CI-style
test target:  pytest -q
"""

import numpy as np
import pytest

from bond import Bond
from butterfly import dv01_neutral_fly, cash_neutral_fly, fly_pnl
from curve import base_curve, fit_nss, nss
import portfolio as pf
import risk
import shocks


@pytest.fixture(scope="module")
def base():
    return base_curve()


@pytest.fixture(scope="module")
def b10():
    return Bond(coupon=0.0430, maturity=10)


# ---- pricing ----

def test_par_bond_prices_near_par(base, b10):
    assert abs(b10.price(base) - 100) < 1.0


def test_ytm_round_trip(base, b10):
    p = b10.price(base)
    y = b10.ytm(base)
    times, cf = b10.cashflows()
    df = 1 / (1 + y / b10.freq) ** (times * b10.freq)
    assert abs(float(np.sum(cf * df)) - p) < 1e-6


# ---- duration / convexity ----

def test_modified_approx_effective_duration(base, b10):
    assert abs(b10.modified_duration(base) - b10.effective_duration(base)) < 0.05


def test_krd_sum_equals_effective_duration(base, b10):
    krd_sum = sum(b10.key_rate_durations(base).values())
    assert abs(krd_sum - b10.effective_duration(base)) < 0.05


def test_dv01_matches_price_times_duration(base, b10):
    implied = b10.price(base) * b10.modified_duration(base) * 1e-4
    assert abs(b10.dv01(base) - implied) / b10.dv01(base) < 0.005


def test_convexity_positive_and_beneficial(base, b10):
    assert b10.effective_convexity(base) > 0
    p0 = b10.price(base)
    p_up = b10.price(shocks.parallel(base, 25))
    p_dn = b10.price(shocks.parallel(base, -25))
    assert (p_up + p_dn) / 2 - p0 > 0


# ---- butterfly ----

def test_dv01_neutral_fly_is_neutral(base):
    b2, b5, b10 = Bond(0.04, 2), Bond(0.0405, 5), Bond(0.043, 10)
    dn = dv01_neutral_fly(b2, b5, b10, base, belly_notional=10_000_000)
    assert abs(dn.net_dv01) < 1e-6
    pnl = fly_pnl(dn, b2, b5, b10, base, shocks.parallel(base, 10))
    assert abs(pnl) < 5000  # parallel move ~ flat for DV01-neutral fly


def test_cash_neutral_fly_has_parallel_exposure(base):
    b2, b5, b10 = Bond(0.04, 2), Bond(0.0405, 5), Bond(0.043, 10)
    cn = cash_neutral_fly(b2, b5, b10, base, belly_notional=10_000_000)
    pnl = fly_pnl(cn, b2, b5, b10, base, shocks.parallel(base, 10))
    assert abs(pnl) > 1000


# ---- curve / shocks ----

def test_nss_fit_residual_small(base):
    p = fit_nss(base)
    resid = nss(base.tenors, **p) - base.yields
    assert float(np.sqrt(np.mean(resid ** 2))) < 0.05


def test_parallel_shock_round_trips(base):
    rt = shocks.parallel(shocks.parallel(base, 25), -25)
    assert np.allclose(rt.yields, base.yields, atol=1e-12)


def test_bear_steepener_increases_slope(base):
    bs = shocks.bear_steepener(base, 50)
    assert (bs.y(10) - bs.y(2)) > (base.y(10) - base.y(2))


def test_pca_shock_symmetric(base):
    up = shocks.pca_shock(base, pc1_sigma=+1)
    dn = shocks.pca_shock(base, pc1_sigma=-1)
    assert np.allclose((up.yields + dn.yields) / 2, base.yields, atol=1e-10)


def test_pca_decomposition_round_trip(base):
    sh = shocks.pca_shock(base, pc1_sigma=2.5, pc2_sigma=-1.5, pc3_sigma=0.8)
    d = shocks.pca_explain(base, sh)
    assert abs(d["pc1"] - 2.5) < 0.15
    assert abs(d["pc2"] + 1.5) < 0.10
    assert abs(d["pc3"] - 0.8) < 0.06


# ---- VaR ----

def test_var_ordering_and_es(base):
    mc = risk.monte_carlo_var(pf.bullet(), base, n_sims=4000, horizon_days=1)
    assert mc.var99 > mc.var95
    assert mc.es95 >= mc.var95 and mc.es99 >= mc.var99


def test_mc_matches_parametric_var(base):
    p = pf.bullet()
    mc = risk.monte_carlo_var(p, base, n_sims=8000, horizon_days=1)
    pm = risk.parametric_var(p, base, horizon_days=1)
    assert abs(mc.var95 - pm["var95"]) / pm["var95"] < 0.15


def test_sqrt_time_scaling(base):
    p = pf.bullet()
    mc1 = risk.monte_carlo_var(p, base, n_sims=8000, horizon_days=1)
    mc10 = risk.monte_carlo_var(p, base, n_sims=8000, horizon_days=10)
    assert abs(mc10.var95 / mc1.var95 - np.sqrt(10)) < 0.6
