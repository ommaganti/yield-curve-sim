"""Yield-curve deformation simulator — end-to-end demo.

Run:
    python main.py                 # full demo with plots
    python main.py --no-plot       # text output only
    python main.py --scenario steepener --magnitude 50

The text output is desk-style: scenarios down rows, P&L / sensitivities across.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bond import Bond, KRD_BUCKETS
from butterfly import cash_neutral_fly, dv01_neutral_fly, fly_pnl
from carry import decompose_return
from curve import base_curve, fit_nss, nss
import backtest
import data
import export
import historical
import pca_fit
import portfolio as pf
import risk
import shocks


# ---- Scenario library ----

def build_scenarios(base, magnitude_bp=25):
    return {
        "Parallel +25":     shocks.parallel(base, +magnitude_bp),
        "Parallel -25":     shocks.parallel(base, -magnitude_bp),
        "Bull steepener":   shocks.bull_steepener(base, magnitude_bp),
        "Bear steepener":   shocks.bear_steepener(base, magnitude_bp),
        "Bull flattener":   shocks.bull_flattener(base, magnitude_bp),
        "Bear flattener":   shocks.bear_flattener(base, magnitude_bp),
        "Twist (+short/-long)": shocks.twist(base, +magnitude_bp, -magnitude_bp),
        "Belly cheapens (fly)": shocks.butterfly(base, wing_bp=-magnitude_bp/2,
                                                  belly_bp=+magnitude_bp, belly_tenor=5),
        "Belly richens (fly)":  shocks.butterfly(base, wing_bp=+magnitude_bp/2,
                                                  belly_bp=-magnitude_bp, belly_tenor=5),
        "PCA +1σ level":    shocks.pca_shock(base, pc1_sigma=1, horizon="daily"),
        "PCA +1σ slope":    shocks.pca_shock(base, pc2_sigma=1, horizon="daily"),
        "PCA +1σ curvature": shocks.pca_shock(base, pc3_sigma=1, horizon="daily"),
        "PCA +2σ stress":   shocks.pca_shock(base, pc1_sigma=2, pc2_sigma=-1,
                                             pc3_sigma=1, horizon="daily"),
    }


# ---- Pretty-printers ----

def print_curve(base, title="Base curve"):
    print(f"\n{title}")
    print(f"  {'Tenor':>8} {'Yield %':>10}")
    for t, y in zip(base.tenors, base.yields):
        print(f"  {t:>7.2f}y {y:>9.3f}%")


def print_bond_analytics(bond, curve):
    print(f"\nBond analytics — {bond}")
    print(f"  Price (per 100 face) : {bond.price(curve):>10.4f}")
    print(f"  YTM                  : {bond.ytm(curve)*100:>10.4f} %")
    print(f"  Macaulay duration    : {bond.macaulay_duration(curve):>10.4f} yr")
    print(f"  Modified duration    : {bond.modified_duration(curve):>10.4f} yr")
    print(f"  Effective duration   : {bond.effective_duration(curve):>10.4f} yr")
    print(f"  DV01 (per 100 face)  : {bond.dv01(curve):>10.6f}")
    print(f"  Effective convexity  : {bond.effective_convexity(curve):>10.4f}")
    print(f"  Key Rate Durations:")
    for k, v in bond.key_rate_durations(curve).items():
        bar = "#" * max(0, int(v * 4))
        print(f"     {k:>5.2f}y : {v:>+7.4f}  {bar}")


def print_scenario_table(portfolio, base, scenarios):
    mv0 = portfolio.market_value(base)
    print(f"\nScenario P&L — {portfolio.name}  (MV ${mv0:,.0f})")
    print(f"  {'Scenario':<26} {'P&L ($)':>14} {'Return %':>10}")
    print(f"  {'-'*26} {'-'*14} {'-'*10}")
    res = portfolio.scenario_pnl(base, scenarios)
    for name, r in res.items():
        print(f"  {name:<26} {r['pnl']:>+14,.0f} {r['return_pct']:>+9.3f}%")


def print_portfolio_summary(portfolio, base):
    print(f"\nPortfolio summary — {portfolio.name}")
    print(f"  Market value         : ${portfolio.market_value(base):>15,.0f}")
    print(f"  DV01                 : ${portfolio.dv01(base):>15,.0f}")
    print(f"  Effective duration   : {portfolio.effective_duration(base):>15.4f} yr")
    print(f"  Effective convexity  : {portfolio.effective_convexity(base):>15.4f}")
    print(f"  Key Rate Durations:")
    for k, v in portfolio.key_rate_durations(base).items():
        bar = "#" * max(0, int(v * 4))
        print(f"     {k:>5.2f}y : {v:>+7.4f}  {bar}")


def print_var_table(portfolios, base, n_sims=5000):
    print("\n" + "=" * 60)
    print(f"MONTE CARLO VaR / EXPECTED SHORTFALL  (PCA factor sampling)")
    print("=" * 60)
    for p in portfolios:
        mv = p.market_value(base)
        print(f"\n{p.name}  (MV ${mv:,.0f})")
        for h in (1, 10):
            res = risk.monte_carlo_var(p, base, n_sims=n_sims, horizon_days=h)
            for line in res.summary_lines(mv):
                print(line)
            print()
        # parametric cross-check at 1-day
        pm = risk.parametric_var(p, base, horizon_days=1)
        mc1 = risk.monte_carlo_var(p, base, n_sims=n_sims, horizon_days=1)
        print(f"  Cross-check (1-day 95% VaR):  MC ${mc1.var95:,.0f}  vs  "
              f"parametric ${pm['var95']:,.0f}")
        print(f"  Factor sensitivities ($/+1σ): "
              f"PC1={pm['factor_sens'][0]:+,.0f}  "
              f"PC2={pm['factor_sens'][1]:+,.0f}  "
              f"PC3={pm['factor_sens'][2]:+,.0f}")


def print_backtest(portfolios, base, history, n_sims=5000):
    if history is None:
        print("\n[backtest] skipped — no historical panel available.")
        return
    change_panel = data.curve_change_panel(history)
    print("\n" + "=" * 60)
    print("VaR BACKTEST vs REALIZED HISTORY  (Kupiec POF + Basel light)")
    print("=" * 60)
    for p in portfolios:
        print(f"\n{p.name}")
        for conf in (0.95, 0.99):
            mc = risk.monte_carlo_var(p, base, n_sims=n_sims, horizon_days=1)
            var_loss = mc.var95 if conf == 0.95 else mc.var99
            bt = backtest.backtest_var(p, base, var_loss, change_panel, conf)
            for line in bt.lines():
                print(line)
            print()


def print_fly_comparison(base):
    sw = Bond(coupon=0.0400, maturity=2)
    bl = Bond(coupon=0.0405, maturity=5)
    lw = Bond(coupon=0.0430, maturity=10)
    cn = cash_neutral_fly(sw, bl, lw, base, belly_notional=10_000_000)
    dn = dv01_neutral_fly(sw, bl, lw, base, belly_notional=10_000_000)

    print("\n2s5s10s Butterfly — long belly, short wings")
    print(f"  {'Construction':<24} {'2y notl':>14} {'5y notl':>14} {'10y notl':>14} {'Net DV01':>10}")
    for w, label in [(cn, "50/50 cash-neutral"), (dn, "DV01-neutral")]:
        print(f"  {label:<24} {w.short_wing_notional:>+14,.0f} {w.belly_notional:>+14,.0f} "
              f"{w.long_wing_notional:>+14,.0f} {w.net_dv01:>+10,.2f}")

    # P&L under a belly-cheapen shock
    shocked = shocks.butterfly(base, wing_bp=-10, belly_bp=+20, belly_tenor=5)
    print(f"  P&L under +20bp belly / -10bp wings:")
    print(f"     50/50 cash-neutral : ${fly_pnl(cn, sw, bl, lw, base, shocked):>+12,.0f}")
    print(f"     DV01-neutral       : ${fly_pnl(dn, sw, bl, lw, base, shocked):>+12,.0f}")
    print("  (DV01-neutral isolates the belly's relative move; cash-neutral still has parallel exposure.)")


def print_carry_table(bonds, base, horizon_years, future_curve):
    print(f"\nCarry & rolldown — {horizon_years*12:.0f}-month horizon")
    print(f"  Assumed terminal curve = +10bp parallel from base (illustrative)")
    print(f"  {'Bond':<14} {'Total':>9} {'Income':>9} {'Rolldown':>10} {'CurvePnL':>10} {'Convex':>9}")
    for b in bonds:
        d = decompose_return(b, base, future_curve, horizon_years)
        print(f"  {repr(b):<14} {d.total:>+9.3f} {d.yield_income:>+9.3f} "
              f"{d.rolldown:>+10.3f} {d.curve_pnl:>+10.3f} {d.convexity_adj:>+9.3f}")


# ---- Plots ----

def plot_everything(base, scenarios, portfolios, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1) Curve overlays
    fig, ax = plt.subplots(figsize=(10, 6))
    t_grid = np.linspace(base.tenors.min(), base.tenors.max(), 200)
    ax.plot(t_grid, base.y(t_grid), "k-", lw=2.5, label="Base", zorder=5)
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(scenarios)))
    for (name, sc), c in zip(scenarios.items(), cmap):
        ax.plot(t_grid, sc.y(t_grid), color=c, lw=1, alpha=0.8, label=name)
    ax.set_xlabel("Tenor (years)")
    ax.set_ylabel("Yield (%)")
    ax.set_title("Yield curve under deformation scenarios")
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "01_curves.png", dpi=120)
    plt.close(fig)

    # 2) Scenario P&L bars by portfolio
    fig, axes = plt.subplots(1, len(portfolios), figsize=(6 * len(portfolios), 6), sharey=False)
    if len(portfolios) == 1:
        axes = [axes]
    for ax, p in zip(axes, portfolios):
        res = p.scenario_pnl(base, scenarios)
        names = list(res.keys())
        pnls = [res[n]["pnl"] for n in names]
        colors = ["#2ca02c" if v >= 0 else "#d62728" for v in pnls]
        ax.barh(names, pnls, color=colors)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("P&L ($)")
        ax.set_title(f"{p.name}  (MV ${p.market_value(base):,.0f})")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "02_pnl_by_scenario.png", dpi=120)
    plt.close(fig)

    # 3) KRD profile comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.8 / len(portfolios)
    x = np.arange(len(KRD_BUCKETS))
    for i, p in enumerate(portfolios):
        krds = p.key_rate_durations(base)
        vals = [krds[float(b)] for b in KRD_BUCKETS]
        ax.bar(x + i * width, vals, width, label=p.name)
    ax.set_xticks(x + width * (len(portfolios) - 1) / 2)
    ax.set_xticklabels([f"{b:g}y" for b in KRD_BUCKETS])
    ax.set_ylabel("Key Rate Duration (yr per bp)")
    ax.set_title("Key Rate Duration profile")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "03_krd_profile.png", dpi=120)
    plt.close(fig)

    # 4) PCA factor loadings
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(shocks.PCA_TENORS, shocks.PC1_LOADING, "o-", label="PC1 (level)")
    ax.plot(shocks.PCA_TENORS, shocks.PC2_LOADING, "s-", label="PC2 (slope)")
    ax.plot(shocks.PCA_TENORS, shocks.PC3_LOADING, "^-", label="PC3 (curvature)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Tenor (years)")
    ax.set_ylabel("Loading")
    ax.set_title("PCA factor loadings (calibrated to USD Treasury empirical PCA)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "04_pca_loadings.png", dpi=120)
    plt.close(fig)

    # 5) Monte Carlo P&L distribution with VaR/ES markers
    fig, axes = plt.subplots(1, len(portfolios), figsize=(6 * len(portfolios), 5),
                             sharey=False)
    if len(portfolios) == 1:
        axes = [axes]
    for ax, p in zip(axes, portfolios):
        res = risk.monte_carlo_var(p, base, n_sims=5000, horizon_days=1)
        ax.hist(res.pnl_samples, bins=60, color="#4c72b0", alpha=0.8)
        ax.axvline(-res.var95, color="#dd8452", lw=2, label=f"95% VaR ${res.var95:,.0f}")
        ax.axvline(-res.var99, color="#c44e52", lw=2, label=f"99% VaR ${res.var99:,.0f}")
        ax.axvline(-res.es99, color="#c44e52", lw=1.2, ls="--",
                   label=f"99% ES ${res.es99:,.0f}")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("1-day P&L ($)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"{p.name}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Monte Carlo 1-day P&L distribution (PCA factor sampling, 5k draws)")
    fig.tight_layout()
    fig.savefig(outdir / "05_var_distribution.png", dpi=120)
    plt.close(fig)

    print(f"\n[plots] wrote 5 figures to {outdir.resolve()}/")


# ---- Driver ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--magnitude", type=float, default=25,
                    help="Shock magnitude in bp (default 25)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--sims", type=int, default=5000,
                    help="Monte Carlo simulation count (default 5000)")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--live", action="store_true",
                    help="Use the latest real Treasury curve as the base")
    args = ap.parse_args()

    # ---- Calibrate PCA factors on real Treasury history ----
    history = None
    pca_model = None
    try:
        history = data.load_history(data.default_years())
        pca_model = pca_fit.fit(history)
        shocks.calibrate(pca_model)
        print("=" * 60)
        print(pca_fit.summary(pca_model))
        print("=" * 60)
    except Exception as e:
        print(f"[warn] empirical PCA unavailable ({e}); using hand-tuned factors.")

    # Base curve: synthetic default, or latest real curve with --live
    if args.live and history is not None:
        t, y, asof = data.latest_curve(history)
        from curve import YieldCurve
        base = YieldCurve(t, y)
        print_curve(base, title=f"Base US Treasury curve (LIVE, {asof.date()})")
    else:
        base = base_curve()
        print_curve(base, title="Base US Treasury curve (synthetic, 2026-05-28)")
    print(f"\nPCA factor source: {shocks.CALIBRATION}")

    # NSS fit sanity check
    nss_p = fit_nss(base)
    print("\nNelson-Siegel-Svensson fit:")
    for k, v in nss_p.items():
        print(f"  {k} = {v:+.4f}")
    fit_resid = nss(base.tenors, **nss_p) - base.yields
    print(f"  RMS residual: {np.sqrt(np.mean(fit_resid**2)):.4f} %")

    # Single-bond analytics
    bench_bonds = [
        Bond(coupon=0.0400, maturity=2),
        Bond(coupon=0.0405, maturity=5),
        Bond(coupon=0.0430, maturity=10),
        Bond(coupon=0.0455, maturity=30),
    ]
    print_bond_analytics(bench_bonds[2], base)  # show 10y in detail

    # Portfolios
    portfolios = [pf.bullet(), pf.barbell(), pf.ladder()]
    for p in portfolios:
        print_portfolio_summary(p, base)

    # Stylized scenarios
    scenarios = build_scenarios(base, magnitude_bp=args.magnitude)
    for p in portfolios:
        print_scenario_table(p, base, scenarios)

    # Historical scenarios — overlay on the current curve
    hist_scenarios = historical.all_historical_scenarios(base)
    print("\n" + "=" * 60)
    print("HISTORICAL SCENARIO REPLAY  (move shape applied to today's curve)")
    print("=" * 60)
    for p in portfolios:
        print_scenario_table(p, base, hist_scenarios)

    # Monte Carlo VaR / ES
    print_var_table(portfolios, base, n_sims=args.sims)

    # Backtest VaR against realized history
    print_backtest(portfolios, base, history, n_sims=args.sims)

    # Butterfly trade
    print_fly_comparison(base)

    # Carry & rolldown — illustrate with assumed +10bp parallel terminal
    horizon = 0.5  # 6 months
    future = shocks.parallel(base, 10)
    print_carry_table(bench_bonds, base, horizon, future)

    # PCA decomposition example: explain a bear-steepener as PCA factors
    bs = shocks.bear_steepener(base, 50)
    decomp_d = shocks.pca_explain(base, bs, horizon="daily")
    decomp_a = shocks.pca_explain(base, bs, horizon="annual")
    print("\nPCA decomposition of a 50bp bear steepener:")
    print(f"  {'factor':<18} {'daily σ':>10} {'annual σ':>10}")
    print(f"  {'PC1 (level)':<18} {decomp_d['pc1']:>+10.3f} {decomp_a['pc1']:>+10.3f}")
    print(f"  {'PC2 (slope)':<18} {decomp_d['pc2']:>+10.3f} {decomp_a['pc2']:>+10.3f}")
    print(f"  {'PC3 (curvature)':<18} {decomp_d['pc3']:>+10.3f} {decomp_a['pc3']:>+10.3f}")
    print(f"  R² = {decomp_d['r2']:.4f}  (a 50bp move is ~0.5σ annually but many σ daily)")

    # CSV export
    all_scenarios = {**scenarios, **hist_scenarios}
    out = Path(args.outdir)
    export.export_scenario_pnl(portfolios, base, all_scenarios, out / "scenario_pnl.csv")
    export.export_krd_profile(portfolios, base, out / "krd_profile.csv")
    export.export_curves(base, all_scenarios, out / "curves.csv")
    print(f"\n[csv] wrote 3 CSVs to {out.resolve()}/")

    if not args.no_plot:
        plot_everything(base, all_scenarios, portfolios, args.outdir)


if __name__ == "__main__":
    main()
