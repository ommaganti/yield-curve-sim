"""CSV export of scenario tables and analytics."""

from __future__ import annotations

import csv
from pathlib import Path

from bond import KRD_BUCKETS
from curve import YieldCurve


def export_scenario_pnl(portfolios, base: YieldCurve, scenarios, out_path: Path):
    """Wide CSV: rows = scenarios, columns = portfolios (P&L and return %)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    portfolio_results = [(p, p.scenario_pnl(base, scenarios)) for p in portfolios]
    scenario_names = list(scenarios.keys())

    header = ["scenario"]
    for p, _ in portfolio_results:
        header += [f"{p.name} P&L ($)", f"{p.name} Return %"]

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for sn in scenario_names:
            row = [sn]
            for _, res in portfolio_results:
                row += [f"{res[sn]['pnl']:.2f}", f"{res[sn]['return_pct']:.4f}"]
            w.writerow(row)
    return out_path


def export_krd_profile(portfolios, base: YieldCurve, out_path: Path):
    """Rows = portfolios, columns = KRD buckets."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["portfolio", "MV", "DV01", "EffDuration", "EffConvexity"]
                   + [f"KRD_{b:g}y" for b in KRD_BUCKETS])
        for p in portfolios:
            krds = p.key_rate_durations(base)
            row = [p.name, f"{p.market_value(base):.2f}", f"{p.dv01(base):.2f}",
                   f"{p.effective_duration(base):.4f}",
                   f"{p.effective_convexity(base):.4f}"]
            row += [f"{krds[float(b)]:.4f}" for b in KRD_BUCKETS]
            w.writerow(row)
    return out_path


def export_curves(base: YieldCurve, scenarios, out_path: Path):
    """Wide CSV: rows = tenors, columns = scenario yields."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tenor_yr", "base"] + list(scenarios.keys()))
        for i, t in enumerate(base.tenors):
            row = [t, f"{base.yields[i]:.4f}"]
            for name, sc in scenarios.items():
                row.append(f"{sc.yields[i]:.4f}")
            w.writerow(row)
    return out_path
