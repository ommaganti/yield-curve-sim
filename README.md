# Yield-Curve Deformation Simulator & Fixed-Income Risk Engine

A Python toolkit for simulating non-parallel yield-curve moves and measuring
their impact on bond portfolios. The factor model is **calibrated on a rolling
window of real U.S. Treasury data** (2019 → present, refreshed on every run),
and the Value-at-Risk output is **backtested against realized history** with the
Kupiec test and the Basel traffic-light framework.

Built to go beyond "plot some curves": it reproduces the analytics a rates desk
actually uses — duration/DV01/convexity, key-rate durations, PCA factor shocks,
carry & rolldown decomposition, DV01-neutral butterfly construction, Monte-Carlo
VaR/ES, and model validation.

---

## Highlights

- **Empirically-calibrated PCA factor model.** Principal components fit on ~1,900
  daily Treasury curve changes (2019 → present). The first three factors —
  level / slope / curvature — explain **~96%** of curve variance, matching the
  fixed-income literature.
- **VaR that passes its backtest.** 95% 1-day VaR realizes a 4.75% exception rate
  (target 5%, Kupiec p = 0.62); 99% VaR lands in the **GREEN** Basel zone.
- **Real market data, no API key.** Pulls daily par yields straight from the U.S.
  Treasury public feed, with a local cache for offline use.
- **Validated analytics.** 16-test `pytest` suite covering pricing, duration
  identities, convexity, fly neutrality, and VaR scaling.

## Empirical PCA

The calibration window is rolling — it runs from 2019 through the current year,
so these figures refresh as new data lands. Representative output (window
2019-01-02 → 2026-08-14, n = 1,905):

```
factor            vol bp/d  vol bp/y    var%    cum%
PC1 (level)          15.14     240.4   80.2%   80.2%
PC2 (slope)           5.72      90.7   11.4%   91.7%
PC3 (curvature)       3.58      56.9    4.5%   96.2%
```

PC1 loads positive at every tenor (a rate level shift); PC2 flips sign around the
5y (a steepener/flattener); PC3 is a belly hump (butterfly). These replace any
hand-tuned assumptions — every downstream shock, scenario, and VaR number is
driven by the fitted factors.

## VaR backtest (realized P&L vs model VaR)

Run over the same rolling window; the figures below are from the 1,749-day
window as of 2025 year-end and will drift as history extends.

| Portfolio | Conf. | VaR (loss) | Exceptions | Expected | Kupiec p | Basel |
|-----------|-------|-----------:|-----------:|---------:|---------:|:-----:|
| Bullet 10y | 95% | $77,916 | 83 | 87.5 | 0.62 | — |
| Bullet 10y | 99% | $110,861 | 24 | 17.5 | 0.14 | GREEN |
| Barbell 2y/30y | 99% | $75,230 | 24 | 17.5 | 0.14 | GREEN |

## What it computes

| Capability | Module |
|------------|--------|
| Cubic-spline curve, Nelson-Siegel-Svensson fit | `curve.py` |
| Bond pricing, YTM, Macaulay/Modified/Effective duration, DV01, convexity, **Key-Rate Durations** | `bond.py` |
| Stylized shocks (parallel, bull/bear steepener & flattener, twist, butterfly) + **PCA factor shocks** | `shocks.py` |
| Portfolio aggregation + **bullet / barbell / ladder** presets | `portfolio.py` |
| Scenario P&L tables | `portfolio.py` |
| **Carry & rolldown** return decomposition | `carry.py` |
| **DV01-neutral vs cash-neutral butterfly** weighting | `butterfly.py` |
| **Historical scenario replay** (Taper Tantrum, GFC, COVID, 2022 hikes, SVB, Fed pivot) | `historical.py` |
| **Monte-Carlo VaR / Expected Shortfall** (+ parametric cross-check) | `risk.py` |
| Real Treasury data ingestion + caching | `data.py` |
| **Empirical PCA calibration** | `pca_fit.py` |
| **VaR backtesting** (Kupiec POF, Basel traffic light) | `backtest.py` |
| CSV export of scenarios / KRDs / curves | `export.py` |

## Quick start

```bash
pip install -r requirements.txt

# Full run: calibrate PCA on real data, print all analytics, write plots + CSVs
python main.py

# Use the latest real Treasury curve as the base
python main.py --live

# Text only, bigger shock, more MC paths
python main.py --no-plot --magnitude 50 --sims 20000

# Run the test suite
pytest -q

# Interactive dashboard: shock sliders with live curve + KRD updates
streamlit run app.py
```

## Outputs

Running `main.py` writes to `figures/`:

- `01_curves.png` — curve overlays under every deformation scenario
- `02_pnl_by_scenario.png` — P&L bars per portfolio (stylized + historical)
- `03_krd_profile.png` — key-rate-duration profiles (bullet vs barbell vs ladder)
- `04_pca_loadings.png` — fitted PCA factor loadings
- `05_var_distribution.png` — Monte-Carlo P&L histograms with VaR/ES markers
- `scenario_pnl.csv`, `krd_profile.csv`, `curves.csv`

## Methodology notes

- **Discounting** uses the par curve as the zero curve with semi-annual
  compounding (Treasury convention), which makes modified ≈ effective duration to
  within the par-as-zero approximation. A production system would bootstrap zeros.
- **PCA** is fit on *demeaned daily curve changes*; eigenvectors are sign-oriented
  to the conventional level/slope/curvature shapes. Factors are treated as
  independent normals for Monte-Carlo (consistent with PCA orthogonality).
- **Backtest** applies each realized historical daily curve change to the current
  curve and revalues — a clean test of the VaR number against history. The Kupiec
  POF likelihood-ratio test checks the exception frequency; the Basel traffic
  light scales exceptions to a 250-day-equivalent count.

## Limitations / possible extensions

- Factor model assumes Gaussian, independent PCs — no fat tails or stochastic vol.
  A Student-t or filtered-historical-simulation VaR would capture tail risk better.
- Par-as-zero discounting; a real engine would bootstrap a zero/OIS curve.
- Could add forward curves + breakevens and option-adjusted measures.
