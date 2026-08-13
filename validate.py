"""Independent validation of the simulator's math.

Each check has a tolerance; the script prints PASS/FAIL and exits nonzero if
anything fails. Useful as a smoke test after edits.
"""

from __future__ import annotations

import sys

import numpy as np

from bond import Bond, KRD_BUCKETS
from butterfly import dv01_neutral_fly, cash_neutral_fly, fly_pnl
from curve import base_curve, fit_nss, nss
import portfolio as pf
import risk
import shocks


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
results = []


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"  [{status}] {name}  {detail}")
    results.append(condition)
    return condition


def main():
    base = base_curve()
    b10 = Bond(coupon=0.0430, maturity=10)
    b5 = Bond(coupon=0.0405, maturity=5)
    b2 = Bond(coupon=0.0400, maturity=2)
    b30 = Bond(coupon=0.0455, maturity=30)

    print("\n=== 1. Bond pricing sanity ===")
    # Par bond priced ~at par when coupon ≈ YTM
    p10 = b10.price(base)
    check("10y 4.30% coupon prices near par", abs(p10 - 100) < 1.0,
          f"price={p10:.4f}")
    # YTM round-trip
    ytm = b10.ytm(base)
    df = 1 / (1 + ytm/2) ** (np.arange(1, 21))
    cf = np.full(20, 4.30/2); cf[-1] += 100
    reprice = float(np.sum(cf * df))
    check("YTM round-trips to price", abs(reprice - p10) < 1e-6,
          f"diff={abs(reprice-p10):.2e}")

    print("\n=== 2. Duration consistency ===")
    md = b10.modified_duration(base)
    ed = b10.effective_duration(base)
    check("Modified ≈ effective duration (within par-as-zero approximation)",
          abs(md - ed) < 0.05, f"mod={md:.4f}, eff={ed:.4f}")

    # KRDs should sum approximately to effective duration
    krds = b10.key_rate_durations(base)
    krd_sum = sum(krds.values())
    check("Sum of KRDs ≈ effective duration",
          abs(krd_sum - ed) < 0.05, f"sum={krd_sum:.4f}, eff={ed:.4f}")

    print("\n=== 3. DV01 consistency ===")
    dv01 = b10.dv01(base)
    # DV01 ≈ price × mod_duration × 0.0001
    dv01_implied = p10 * md * 1e-4
    check("DV01 ≈ price × ModDur × 1bp",
          abs(dv01 - dv01_implied) / dv01 < 0.005,
          f"effective={dv01:.6f}, implied={dv01_implied:.6f}")

    print("\n=== 4. Convexity sign + magnitude ===")
    conv = b10.effective_convexity(base)
    check("Convexity is positive (vanilla bond)", conv > 0,
          f"convexity={conv:.4f}")
    # Convexity benefit: a +25bp / -25bp parallel shift should have asymmetric P&L
    p_up = b10.price(shocks.parallel(base, 25))
    p_dn = b10.price(shocks.parallel(base, -25))
    asym = (p_up + p_dn) / 2 - p10  # positive = convexity benefit
    check("Symmetric ±25bp shift shows positive convexity benefit",
          asym > 0, f"½(P+ + P-) - P0 = {asym:+.5f}")

    print("\n=== 5. Butterfly DV01 neutrality ===")
    dn = dv01_neutral_fly(b2, b5, b10, base, belly_notional=10_000_000)
    cn = cash_neutral_fly(b2, b5, b10, base, belly_notional=10_000_000)
    check("DV01-neutral fly has net DV01 = 0 by construction",
          abs(dn.net_dv01) < 1e-6, f"net={dn.net_dv01:.6f}")
    # P&L under pure parallel shift should be ~0 for DV01-neutral, nonzero for cash-neutral
    par_up = shocks.parallel(base, 10)
    pnl_dn = fly_pnl(dn, b2, b5, b10, base, par_up)
    pnl_cn = fly_pnl(cn, b2, b5, b10, base, par_up)
    # parallel pnl should scale roughly with net DV01 * 10bp
    expected_cn = -cn.net_dv01 * 10  # rough order of magnitude
    check("DV01-neutral fly: |P&L| under 10bp parallel < $5k on $10mm belly",
          abs(pnl_dn) < 5000, f"P&L={pnl_dn:+.2f}")
    check("Cash-neutral fly: P&L under 10bp parallel is materially nonzero",
          abs(pnl_cn) > 1000, f"P&L={pnl_cn:+.2f} (vs expected ~${expected_cn:+.0f})")

    print("\n=== 6. NSS fit quality ===")
    p = fit_nss(base)
    resid = nss(base.tenors, **p) - base.yields
    rms = float(np.sqrt(np.mean(resid**2)))
    check("NSS RMS residual < 5bp", rms < 0.05, f"RMS={rms*100:.2f}bp")

    print("\n=== 7. PCA shock symmetry ===")
    up = shocks.pca_shock(base, pc1_sigma=+1)
    dn = shocks.pca_shock(base, pc1_sigma=-1)
    avg = (up.yields + dn.yields) / 2
    check("PCA ±1σ symmetric around base", np.allclose(avg, base.yields, atol=1e-10),
          f"max dev = {np.max(np.abs(avg - base.yields)):.2e}")

    # Round-trip: shock then explain should recover the sigma
    sh = shocks.pca_shock(base, pc1_sigma=2.5, pc2_sigma=-1.5, pc3_sigma=0.8, horizon="daily")
    d = shocks.pca_explain(base, sh, horizon="daily")
    check("PCA shock round-trip recovers σ within 5%",
          abs(d["pc1"] - 2.5) < 0.13 and abs(d["pc2"] + 1.5) < 0.08
          and abs(d["pc3"] - 0.8) < 0.05,
          f"recovered: PC1={d['pc1']:.3f}, PC2={d['pc2']:.3f}, PC3={d['pc3']:.3f}")

    print("\n=== 8. Shock arithmetic ===")
    # Parallel +25 then -25 should return to base
    rt = shocks.parallel(shocks.parallel(base, 25), -25)
    check("Parallel +25 then -25 round-trips",
          np.allclose(rt.yields, base.yields, atol=1e-12),
          f"max dev = {np.max(np.abs(rt.yields - base.yields)):.2e}")

    # Steepener should make 2s10s steeper
    bs = shocks.bear_steepener(base, 50)
    base_2s10s = base.y(10) - base.y(2)
    bs_2s10s = bs.y(10) - bs.y(2)
    check("Bear steepener increases 2s10s slope",
          bs_2s10s > base_2s10s,
          f"base 2s10s={base_2s10s*100:.0f}bp -> steepened={bs_2s10s*100:.0f}bp")

    print("\n=== 9. Monte Carlo VaR sanity ===")
    bullet = pf.bullet()
    mc = risk.monte_carlo_var(bullet, base, n_sims=5000, horizon_days=1)
    pm = risk.parametric_var(bullet, base, horizon_days=1)
    check("99% VaR > 95% VaR (deeper tail is worse)",
          mc.var99 > mc.var95, f"95%=${mc.var95:,.0f}, 99%=${mc.var99:,.0f}")
    check("ES >= VaR at each level",
          mc.es95 >= mc.var95 and mc.es99 >= mc.var99,
          f"ES95=${mc.es95:,.0f}>=VaR95, ES99=${mc.es99:,.0f}>=VaR99")
    # MC and parametric VaR should agree within ~15% (model is near-linear)
    rel = abs(mc.var95 - pm["var95"]) / pm["var95"]
    check("MC 95% VaR ≈ parametric within 15%", rel < 0.15,
          f"MC=${mc.var95:,.0f}, param=${pm['var95']:,.0f}, rel={rel:.1%}")
    # 10-day VaR ≈ sqrt(10) * 1-day VaR (square-root-of-time)
    mc10 = risk.monte_carlo_var(bullet, base, n_sims=5000, horizon_days=10)
    ratio = mc10.var95 / mc.var95
    check("10-day VaR ≈ √10 × 1-day VaR", abs(ratio - np.sqrt(10)) < 0.5,
          f"ratio={ratio:.2f} vs √10={np.sqrt(10):.2f}")

    # ---- summary ----
    n_pass = sum(results)
    n_total = len(results)
    print(f"\n{'-'*40}")
    print(f"  {n_pass}/{n_total} checks passed")
    print(f"{'-'*40}")
    sys.exit(0 if n_pass == n_total else 1)


if __name__ == "__main__":
    main()
