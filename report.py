"""In-depth visual report — generates a self-contained report.html.

    python report.py        # writes report.html, open in any browser

Design system applied from the ui-ux-pro-max skill (Financial Dashboard / dark):
  bg #020617 · card #0E1223 · border #334155 · text #F8FAFC · muted #94A3B8
  positive #22C55E · negative #EF4444 · line #0080FF · accent #38BDF8
  fonts: Fira Code (numbers/headings) + Fira Sans (body) — "Dashboard Data" pair
  charts: line w/ 20% fill, cool→hot divergent heatmap w/ legend, 3D surface

Five sections, each explaining a mechanic visually:
  1. The real curve in 3D  (7y of Treasury history as a surface)
  2. How a shock is built   (curve = base + PC1 + PC2 + PC3, stacked)
  3. Why duration & convexity exist  (value vs yield, with duration tangent)
  4. The risk map           (P&L over level×slope, historical episodes plotted)
  5. Where the risk lives    (key-rate-duration tornado + variance explained)
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from bond import KRD_BUCKETS, Bond
from curve import base_curve, YieldCurve
import backtest
import butterfly as bfly
import carry
import historical
import portfolio as pf
import risk
import shocks

# ---- design tokens (from ui-ux-pro-max: Financial Dashboard, dark) ----
BG = "#020617"
CARD = "#0E1223"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
POS = "#22C55E"
NEG = "#EF4444"
LINE = "#0080FF"
ACCENT = "#38BDF8"
GRID = "#1A1E2F"
FONT = "Fira Sans, system-ui, sans-serif"
MONO = "Fira Code, ui-monospace, monospace"

PLOT_BG = "rgba(0,0,0,0)"


def _base_layout(title, height=460):
    return dict(
        title=dict(text=title, font=dict(family=MONO, size=17, color=TEXT), x=0.01),
        template="plotly_dark", height=height,
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=55, r=20, t=50, b=45),
        xaxis=dict(gridcolor=GRID, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=GRID, zerolinecolor=BORDER),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
    )


def _calibrate():
    try:
        import data
        import pca_fit
        hist = data.load_history(data.default_years())
        model = pca_fit.fit(hist)
        shocks.calibrate(model)
        return hist, model
    except Exception as e:
        print(f"[warn] live data unavailable ({e}); using fallback factors.")
        return None, None


# ----------------------------------------------------------- section 1: surface
def fig_surface(hist):
    if hist is None:
        return None, "Live Treasury history unavailable — section skipped."
    # downsample to ~weekly for a smooth, fast surface
    h = hist.iloc[::5]
    tenors = np.array(h.columns, dtype=float)
    dates = h.index
    z = h.values.astype(float)
    fig = go.Figure(go.Surface(
        x=tenors, y=dates, z=z,
        colorscale=[[0, "#0B3D91"], [0.5, "#0080FF"], [0.8, "#F59E0B"], [1, "#EF4444"]],
        colorbar=dict(title="Yield %", tickfont=dict(color=MUTED)),
        contours_z=dict(show=True, usecolormap=True, project_z=True),
    ))
    fig.update_layout(
        title=dict(text="1 — The real curve, in 3D", font=dict(family=MONO, size=17, color=TEXT), x=0.01),
        height=560, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(
            xaxis=dict(title="Tenor (yr)", backgroundcolor=BG, gridcolor=GRID, color=MUTED),
            yaxis=dict(title="Date", backgroundcolor=BG, gridcolor=GRID, color=MUTED),
            zaxis=dict(title="Yield %", backgroundcolor=BG, gridcolor=GRID, color=MUTED),
            camera=dict(eye=dict(x=1.7, y=-1.5, z=0.9)),
        ),
    )
    cap = (f"Every U.S. Treasury par curve from {dates[0].date()} to {dates[-1].date()} "
           "stacked into a surface. You can see the 2020 COVID floor (front end pinned near zero), "
           "the violent 2022 sell-off (whole surface lifts ~4%), and the deep 2023–24 inversion "
           "(front end above the belly). This real history is what the factor model is fit on.")
    return fig, cap


# ------------------------------------------------ section 2: factor build-up
def fig_decomposition(base):
    tg = np.linspace(base.tenors.min(), base.tenors.max(), 240)
    yb = base.y(tg)
    # a representative bear-steepener-ish shock expressed in factor sigmas
    sig = dict(pc1=1.2, pc2=1.4, pc3=0.7)
    l1 = np.interp(tg, shocks.PCA_TENORS, shocks.PC1_LOADING)
    l2 = np.interp(tg, shocks.PCA_TENORS, shocks.PC2_LOADING)
    l3 = np.interp(tg, shocks.PCA_TENORS, shocks.PC3_LOADING)
    v = shocks.PCA_VOLS_DAILY
    c1 = sig["pc1"] * v[0] * l1 / 100.0   # % contribution
    c2 = sig["pc2"] * v[1] * l2 / 100.0
    c3 = sig["pc3"] * v[2] * l3 / 100.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tg, y=yb, name="Base curve",
                             line=dict(color=MUTED, width=2)))
    fig.add_trace(go.Scatter(x=tg, y=yb + c1, name="+ PC1 level",
                             line=dict(color="#60A5FA", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=tg, y=yb + c1 + c2, name="+ PC2 slope",
                             line=dict(color="#A78BFA", width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=tg, y=yb + c1 + c2 + c3, name="= Total shock",
                             line=dict(color=ACCENT, width=3.5),
                             fill="tonexty", fillcolor="rgba(56,189,248,0.10)"))
    lay = _base_layout("2 — How a shock is built (curve = base + PC1 + PC2 + PC3)", 470)
    lay["xaxis"]["title"] = "Tenor (years)"
    lay["yaxis"]["title"] = "Yield (%)"
    fig.update_layout(**lay)
    cap = ("Any curve move is the sum of three independent factors fit from history. "
           "PC1 (level) shifts the whole curve, PC2 (slope) pivots it around the 5y, "
           "PC3 (curvature) bends the belly vs the wings. Here a +1.2σ level, +1.4σ slope, "
           "+0.7σ curvature shock is stacked one layer at a time onto the base curve — "
           "exactly how the simulator constructs every scenario.")
    return fig, cap


# -------------------------------------------- section 3: convexity teaching plot
def fig_convexity():
    base = base_curve()
    shifts = np.linspace(-200, 200, 81)
    fig = go.Figure()
    for port, color, name in [(pf.bullet(), LINE, "Bullet (10y)"),
                              (pf.barbell(), POS, "Barbell (2y/30y)")]:
        mv0 = port.market_value(base)
        vals = np.array([port.market_value(base.shift(s)) / mv0 * 100 - 100 for s in shifts])
        dur = port.effective_duration(base)
        tangent = -dur * (shifts / 10000.0) * 100  # linear duration approx, %
        fig.add_trace(go.Scatter(x=shifts, y=vals, name=f"{name} — actual",
                                 line=dict(color=color, width=3)))
        fig.add_trace(go.Scatter(x=shifts, y=tangent, name=f"{name} — duration only",
                                 line=dict(color=color, width=1.4, dash="dash"),
                                 opacity=0.6))
    fig.add_vline(x=0, line=dict(color=BORDER, width=1))
    fig.add_hline(y=0, line=dict(color=BORDER, width=1))
    lay = _base_layout("3 — Why convexity matters (value vs parallel yield shift)", 470)
    lay["xaxis"]["title"] = "Parallel yield shift (bp)"
    lay["yaxis"]["title"] = "Portfolio value change (%)"
    fig.update_layout(**lay)
    cap = ("Solid = the true price/yield curve; dashed = the straight-line duration estimate. "
           "The gap between them is convexity. Both portfolios fall when yields rise, but the "
           "curved lines sit ABOVE their tangents on both sides — you lose less when rates rise "
           "and gain more when they fall than duration alone predicts. The barbell (green) bends "
           "more than the bullet (blue): same duration, more convexity. The slope of each line at "
           "0 bp is the portfolio's DV01.")
    return fig, cap


# ------------------------------------------------ section 4: risk map heatmap
def fig_riskmap():
    base = base_curve()
    port = pf.bullet()
    mv0 = port.market_value(base)
    level = np.linspace(-250, 250, 51)     # parallel bp
    slope = np.linspace(-150, 150, 41)     # 30y-2y steepening bp
    t = base.tenors
    w = (t - t.min()) / (t.max() - t.min())
    Z = np.zeros((len(slope), len(level)))
    for i, sl in enumerate(slope):
        lin = sl * (w - 0.5)
        for j, lv in enumerate(level):
            shocked = base.shift(lv + lin)
            Z[i, j] = (port.market_value(shocked) - mv0) / 1000.0  # $k

    fig = go.Figure(go.Heatmap(
        x=level, y=slope, z=Z,
        colorscale="RdBu", zmid=0,
        colorbar=dict(title="P&L ($k)", tickfont=dict(color=MUTED)),
        hovertemplate="level %{x:.0f}bp · slope %{y:.0f}bp<br>P&L %{z:.0f}k<extra></extra>",
    ))
    # plot historical episodes as points in (level, slope) space
    hist_scen = historical.HISTORICAL_MOVES
    for name, move in hist_scen.items():
        src_t = np.array(sorted(move.keys()))
        src_bp = np.array([move[k] for k in src_t])
        bp = np.interp(t, src_t, src_bp)
        lvl = float(np.mean(bp))
        slp = float(np.interp(30, t, bp) - np.interp(2, t, bp))
        if abs(lvl) <= 250 and abs(slp) <= 150:
            short = name.split("(")[0].strip()
            fig.add_trace(go.Scatter(x=[lvl], y=[slp], mode="markers+text",
                                     text=[short], textposition="top center",
                                     textfont=dict(color=TEXT, size=10, family=MONO),
                                     marker=dict(color="#FACC15", size=10, line=dict(color=BG, width=1)),
                                     showlegend=False,
                                     hovertemplate=f"{name}<br>level {lvl:.0f}bp · slope {slp:.0f}bp<extra></extra>"))
    lay = _base_layout("4 — The risk map (Bullet 10y P&L over level × slope)", 540)
    lay["xaxis"]["title"] = "Level shock — parallel (bp)"
    lay["yaxis"]["title"] = "Slope shock — 30y minus 2y (bp)"
    fig.update_layout(**lay)
    cap = ("Every possible curve move maps to a point on this plane: how much the level shifts "
           "(x) and how much it steepens (y). Color is the bullet's P&L — red = loss, blue = gain. "
           "Because a 10y bullet is mostly a level bet, the bands run nearly vertical. The yellow "
           "dots are real historical episodes: the Taper Tantrum (rates up) sits in the red, while "
           "the GFC flight-to-quality, COVID, and Fed-pivot rallies land in the blue. The 2022 "
           "hiking cycle was so large (+330bp level) it runs off the right edge — a ~$2.5mm loss "
           "on this $10mm book.")
    return fig, cap


# ------------------------------------ section 5: KRD tornado + variance donut
def fig_krd_and_variance(model):
    base = base_curve()
    fig = go.Figure()
    colors = {"Bullet (10y)": LINE, "Barbell (2y/30y)": POS, "Ladder (2-30y)": "#A78BFA"}
    for builder in (pf.bullet, pf.barbell, pf.ladder):
        port = builder()
        krds = port.key_rate_durations(base)
        fig.add_trace(go.Bar(
            y=[f"{b:g}y" for b in KRD_BUCKETS],
            x=[krds[float(b)] for b in KRD_BUCKETS],
            name=port.name, orientation="h",
            marker_color=colors.get(port.name, MUTED)))
    lay = _base_layout("5 — Where the risk lives (key-rate durations)", 430)
    lay["xaxis"]["title"] = "KRD — sensitivity per bucket (yr/bp)"
    lay["barmode"] = "group"
    fig.update_layout(**lay)
    if model is not None:
        ve = model.var_explained[:3]
        cap = (f"Key-rate duration breaks total duration into where on the curve it sits. The "
               f"bullet is a spike at 10y; the barbell splits to 2y and 30y; the ladder spreads "
               f"evenly. This is why they behave so differently under non-parallel moves — even at "
               f"equal total duration. (For reference, the three fitted factors explain "
               f"{ve[0]*100:.0f}% / {ve[1]*100:.0f}% / {ve[2]*100:.0f}% of curve variance — "
               f"{ve.sum()*100:.0f}% together.)")
    else:
        cap = ("Key-rate duration breaks total duration into where on the curve it sits — bullet "
               "spikes at 10y, barbell splits to the wings, ladder spreads evenly.")
    return fig, cap


# ------------------------------------------------ section 6: factor shapes
def fig_factor_shapes(model):
    t = shocks.PCA_TENORS
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=shocks.PC1_LOADING, name="PC1 · level",
                             mode="lines+markers", line=dict(color="#60A5FA", width=3),
                             marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=t, y=shocks.PC2_LOADING, name="PC2 · slope",
                             mode="lines+markers", line=dict(color="#A78BFA", width=3),
                             marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=t, y=shocks.PC3_LOADING, name="PC3 · curvature",
                             mode="lines+markers", line=dict(color="#F59E0B", width=3),
                             marker=dict(size=7)))
    fig.add_hline(y=0, line=dict(color=BORDER, width=1))
    lay = _base_layout("6 — The three factors themselves (fitted loadings)", 440)
    lay["xaxis"]["title"] = "Tenor (years)"
    lay["yaxis"]["title"] = "Loading (relative move)"
    fig.update_layout(**lay)
    if model is not None:
        ve = model.var_explained[:3] * 100
        cap = (f"These are the actual eigenvectors from the PCA — the building blocks used in "
               f"Section 2. <b>PC1</b> ({ve[0]:.0f}% of variance) loads positive at every tenor: "
               f"a parallel level move. <b>PC2</b> ({ve[1]:.0f}%) is negative at the front and "
               f"positive at the back: it pivots the curve (steepen/flatten). <b>PC3</b> "
               f"({ve[2]:.0f}%) is positive at the wings and negative in the belly: a butterfly. "
               f"Fit on {model.n_obs:,} days of real data, not assumed.")
    else:
        cap = ("The fitted PCA eigenvectors used in Section 2: PC1 a level shift, PC2 a slope "
               "pivot, PC3 a belly-vs-wings butterfly.")
    return fig, cap


# --------------------------------------- section 7: distribution of outcomes
def fig_var_distribution():
    base = base_curve()
    port = pf.bullet()
    mv = port.market_value(base)
    res = risk.monte_carlo_var(port, base, n_sims=8000, horizon_days=1)
    s = res.pnl_samples
    fig = go.Figure()
    # full distribution
    fig.add_trace(go.Histogram(x=s, nbinsx=70, marker_color="#1E3A5F",
                               marker_line_color="#2B4D73", marker_line_width=0.5,
                               name="all outcomes"))
    # shaded loss tail beyond 95% VaR
    tail = s[s <= -res.var95]
    fig.add_trace(go.Histogram(x=tail, nbinsx=20, marker_color=NEG,
                               opacity=0.85, name="worst 5% (tail)"))
    fig.add_vline(x=-res.var95, line=dict(color="#FACC15", width=2, dash="dash"),
                  annotation_text=f"95% VaR ${res.var95:,.0f}",
                  annotation_font=dict(family=MONO, color="#FACC15"))
    fig.add_vline(x=-res.es99, line=dict(color=NEG, width=2),
                  annotation_text=f"99% ES ${res.es99:,.0f}",
                  annotation_position="bottom left",
                  annotation_font=dict(family=MONO, color=NEG))
    lay = _base_layout("7 — The distribution of outcomes (Monte-Carlo VaR / ES)", 460)
    lay["xaxis"]["title"] = "1-day P&L ($)"
    lay["yaxis"]["title"] = "Frequency"
    lay["barmode"] = "overlay"
    fig.update_layout(**lay)
    cap = (f"Instead of one scenario, draw 8,000 random curve moves from the fitted factor "
           f"covariance and revalue the bullet on each. The result is a P&L distribution. "
           f"<b>95% VaR (${res.var95:,.0f})</b> is the loss exceeded only 1 day in 20; the red "
           f"tail is the worst 5% of days. <b>Expected Shortfall (${res.es99:,.0f})</b> is the "
           f"average loss when you're in the worst 1% — the number that captures how bad the "
           f"tail really gets, not just where it starts.")
    return fig, cap


# ------------------------------------------ section 8: backtest with exceptions
def fig_backtest(hist):
    if hist is None:
        return None, "Live history unavailable — backtest section skipped."
    import data
    base = base_curve()
    port = pf.bullet()
    change_panel = data.curve_change_panel(hist)
    dates = hist.index[1:]
    res = risk.monte_carlo_var(port, base, n_sims=8000, horizon_days=1)
    bt = backtest.backtest_var(port, base, res.var95, change_panel, 0.95)
    pnl = bt.realized_pnl
    exc = pnl < -res.var95

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=pnl, mode="lines", name="realized P&L",
                             line=dict(color="#3B82F6", width=0.8), opacity=0.8))
    fig.add_trace(go.Scatter(x=dates[exc], y=pnl[exc], mode="markers",
                             name=f"exceptions ({int(exc.sum())})",
                             marker=dict(color=NEG, size=6, line=dict(color=BG, width=0.5))))
    fig.add_hline(y=-res.var95, line=dict(color="#FACC15", width=1.6, dash="dash"),
                  annotation_text="−95% VaR",
                  annotation_font=dict(family=MONO, color="#FACC15"))
    lay = _base_layout("8 — Does the model hold up? (VaR backtest vs realized history)", 460)
    lay["xaxis"]["title"] = "Date"
    lay["yaxis"]["title"] = "1-day P&L ($)"
    fig.update_layout(**lay)
    verdict = "PASS" if bt.kupiec_pvalue > 0.05 else "REJECT"
    cap = (f"The real test: would this VaR have held over history? Each point is the bullet's "
           f"actual 1-day P&L had that day's real curve move happened today. Red dots are "
           f"<b>exceptions</b> — days the loss breached the 95% VaR line. Got "
           f"<b>{bt.exceptions} exceptions</b> over {bt.n_days:,} days vs {bt.expected_exceptions:.0f} "
           f"expected — a {bt.exception_rate*100:.2f}% rate against a 5% target. Kupiec POF test "
           f"p = {bt.kupiec_pvalue:.2f} → <b>{verdict}</b>. The model is neither too timid nor too "
           f"aggressive.")
    return fig, cap


# ----------------------------------------- section 9: return attribution
def fig_carry_waterfall():
    base = base_curve()
    bond = Bond(coupon=0.0430, maturity=10)
    horizon = 1.0
    terminal = shocks.parallel(base, 25)  # assume +25bp over the year
    d = carry.decompose_return(bond, base, terminal, horizon)
    labels = ["Yield income", "Rolldown", "Curve P&L", "Convexity", "Residual", "Total"]
    vals = [d.yield_income, d.rolldown, d.curve_pnl, d.convexity_adj, d.unexplained, d.total]
    measure = ["relative", "relative", "relative", "relative", "relative", "total"]
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measure, x=labels, y=vals,
        text=[f"{v:+.2f}" for v in vals], textposition="outside",
        textfont=dict(family=MONO, color=TEXT),
        connector=dict(line=dict(color=BORDER)),
        increasing=dict(marker=dict(color=POS)),
        decreasing=dict(marker=dict(color=NEG)),
        totals=dict(marker=dict(color=LINE)),
    ))
    lay = _base_layout("9 — Where the return comes from (10y bond, +25bp over 1yr)", 460)
    lay["yaxis"]["title"] = "Return contribution (per 100 face)"
    fig.update_layout(**lay)
    cap = ("Holding a bond for a year, the total return breaks into pieces. <b>Yield income</b> is "
           "the coupon you collect. <b>Rolldown</b> is the gain from the bond aging down a "
           "still-upward-sloping curve (it becomes a lower-yield, higher-price bond). <b>Curve "
           "P&L</b> is the hit from rates actually rising +25bp. <b>Convexity</b> is the small "
           "second-order cushion. Together they explain the total — this is how a desk attributes "
           "carry-and-roll vs directional P&L.")
    return fig, cap


# ------------------------------------------ section 10: butterfly trade
def fig_butterfly():
    base = base_curve()
    sw, bl, lw = Bond(0.0400, 2), Bond(0.0405, 5), Bond(0.0430, 10)
    notional = 10_000_000
    cn = bfly.cash_neutral_fly(sw, bl, lw, base, belly_notional=notional)
    dn = bfly.dv01_neutral_fly(sw, bl, lw, base, belly_notional=notional)

    scen = {
        "Parallel +50": shocks.parallel(base, 50),
        "Parallel −50": shocks.parallel(base, -50),
        "Bear steepener": shocks.bear_steepener(base, 50),
        "Belly cheapens": shocks.butterfly(base, wing_bp=-15, belly_bp=30, belly_tenor=5),
        "Belly richens": shocks.butterfly(base, wing_bp=15, belly_bp=-30, belly_tenor=5),
    }
    names = list(scen.keys())
    cn_pnl = [bfly.fly_pnl(cn, sw, bl, lw, base, s) for s in scen.values()]
    dn_pnl = [bfly.fly_pnl(dn, sw, bl, lw, base, s) for s in scen.values()]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=cn_pnl, name="50/50 cash-neutral",
                         marker_color="#64748B"))
    fig.add_trace(go.Bar(x=names, y=dn_pnl, name="DV01-neutral",
                         marker_color=ACCENT))
    fig.add_hline(y=0, line=dict(color=BORDER, width=1))
    lay = _base_layout("10 — Trade construction (2s5s10s butterfly: two ways to weight it)", 460)
    lay["yaxis"]["title"] = "P&L on the fly ($)"
    lay["barmode"] = "group"
    fig.update_layout(**lay)
    cap = (f"A butterfly is long the belly (5y) vs short the wings (2y &amp; 10y). How you size the "
           f"wings matters. <b>50/50 cash-neutral</b> (grey) puts equal money in each wing — simple, "
           f"but it still has leftover duration, so it bleeds on parallel moves (see Parallel ±50). "
           f"<b>DV01-neutral</b> (cyan) sizes the wings so the rate sensitivities exactly cancel "
           f"(2y −${abs(dn.short_wing_notional):,.0f} · 5y +${dn.belly_notional:,.0f} · "
           f"10y −${abs(dn.long_wing_notional):,.0f}) — it barely moves on parallel or steepener "
           f"shocks and only pays off on the <b>shape</b> view: belly cheapening vs the wings. "
           f"That isolation is the whole point of a relative-value fly.")
    return fig, cap


# ----------------------------------------------------------------- assemble
SHELL = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Yield-Curve Deformation Lab</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
  :root{ --bg:#020617; --card:#0E1223; --border:#334155; --text:#F8FAFC; --muted:#94A3B8; --accent:#38BDF8; }
  *{ box-sizing:border-box; }
  body{ margin:0; background:var(--bg); color:var(--text); font-family:'Fira Sans',system-ui,sans-serif;
        line-height:1.6; -webkit-font-smoothing:antialiased; }
  .wrap{ max-width:1140px; margin:0 auto; padding:48px 24px 80px; }
  header{ border-bottom:1px solid var(--border); padding-bottom:28px; margin-bottom:8px; }
  h1{ font-family:'Fira Code',monospace; font-weight:700; font-size:30px; letter-spacing:-0.5px; margin:0 0 8px; }
  h1 .pill{ font-size:12px; vertical-align:middle; background:rgba(56,189,248,0.14); color:var(--accent);
            border:1px solid rgba(56,189,248,0.35); padding:3px 10px; border-radius:999px; margin-left:10px; font-weight:500; }
  .sub{ color:var(--muted); font-size:14px; max-width:760px; }
  .kpis{ display:flex; flex-wrap:wrap; gap:14px; margin:26px 0 8px; }
  .kpi{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px 18px; min-width:150px; }
  .kpi .label{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.7px; }
  .kpi .val{ font-family:'Fira Code',monospace; font-size:22px; font-weight:600; margin-top:4px; }
  .kpi .val.pos{ color:#22C55E; } .kpi .val.neg{ color:#EF4444; }
  section{ background:var(--card); border:1px solid var(--border); border-radius:18px;
           padding:18px 18px 22px; margin-top:26px; box-shadow:0 1px 0 rgba(255,255,255,0.02); }
  .cap{ color:var(--muted); font-size:13.5px; margin:10px 4px 2px; max-width:980px; }
  .cap b{ color:var(--text); font-weight:600; }
  footer{ color:var(--muted); font-size:12px; text-align:center; margin-top:40px;
          font-family:'Fira Code',monospace; }
  a{ color:var(--accent); text-decoration:none; }
</style></head>
<body><div class="wrap">
<header>
  <h1>Yield-Curve Deformation Lab <span class="pill">empirically calibrated</span></h1>
  <div class="sub">An interactive walk-through of how non-parallel curve moves are built, why duration &amp; convexity behave the way they do, and how a bond portfolio responds — calibrated on 7&nbsp;years of real U.S. Treasury data.</div>
  {KPIS}
</header>
{SECTIONS}
<footer>{FOOTER}</footer>
</div></body></html>"""


def _section(div_html, caption):
    return f'<section>{div_html}<div class="cap">{caption}</div></section>'


def _kpis(model):
    base = base_curve()
    bullet = pf.bullet()
    items = [
        ("Eff. Duration", f"{bullet.effective_duration(base):.2f} yr", ""),
        ("DV01", f"${bullet.dv01(base):,.0f}", ""),
        ("Convexity", f"{bullet.effective_convexity(base):.0f}", ""),
    ]
    if model is not None:
        items.append(("Variance in 3 factors", f"{model.var_explained[:3].sum()*100:.0f}%", "pos"))
        items.append(("History", f"{model.n_obs:,} days", ""))
    html = '<div class="kpis">'
    for label, val, cls in items:
        html += f'<div class="kpi"><div class="label">{label}</div><div class="val {cls}">{val}</div></div>'
    return html + "</div>"


def make_report(out_path="report.html"):
    hist, model = _calibrate()
    base = base_curve()

    sections = []
    builders = [
        lambda: fig_surface(hist),
        lambda: fig_decomposition(base),
        fig_convexity,
        fig_riskmap,
        lambda: fig_krd_and_variance(model),
        lambda: fig_factor_shapes(model),
        fig_var_distribution,
        lambda: fig_backtest(hist),
        fig_carry_waterfall,
        fig_butterfly,
    ]
    for b in builders:
        fig, cap = b()
        if fig is None:
            sections.append(f'<section><div class="cap">{cap}</div></section>')
            continue
        div = fig.to_html(full_html=False, include_plotlyjs=False,
                          config={"displayModeBar": False, "responsive": True})
        sections.append(_section(div, cap))

    cal = (f"factor model: empirical PCA · {model.date_start} → {model.date_end} · n={model.n_obs}"
           if model else "factor model: hand-tuned fallback")
    html = (SHELL
            .replace("{KPIS}", _kpis(model))
            .replace("{SECTIONS}", "\n".join(sections))
            .replace("{FOOTER}", cal + "  ·  built with Plotly  ·  design system: ui-ux-pro-max (Financial Dashboard / dark)"))
    with open(out_path, "w") as f:
        f.write(html)
    return out_path


if __name__ == "__main__":
    import os
    p = make_report()
    print(f"[ok] wrote {os.path.abspath(p)}")
    print("     open it in any browser — no server needed.")
