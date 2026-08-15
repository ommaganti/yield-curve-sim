"""Interactive yield-curve deformation dashboard.

Run:
    streamlit run app.py

Drag the sliders and watch the curve deform in real time while duration, DV01,
convexity, key-rate-durations and portfolio P&L update live. Two shock modes:
empirically-calibrated PCA factors, or stylized desk shocks.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from bond import Bond, KRD_BUCKETS
from curve import YieldCurve, base_curve
import portfolio as pf
import shocks

# ---------------------------------------------------------------- page config
st.set_page_config(page_title="Yield-Curve Deformation Lab",
                   page_icon="📈", layout="wide")

# ---- design system (ui-ux-pro-max · Financial Dashboard / dark) ----
BG = "#020617"
CARD = "#0E1223"
BORDER = "#334155"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
ACCENT = "#38BDF8"
LINE = "#0080FF"
SHOCK_UP = "#EF4444"     # rates up / loss
SHOCK_DN = "#22C55E"     # rates down / gain
GRID = "#1A1E2F"
FONT = "Fira Sans, system-ui, sans-serif"
MONO = "Fira Code, ui-monospace, monospace"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@300;400;500;600;700&display=swap');
    .stApp {{ background: {BG}; color: {TEXT}; font-family: {FONT}; }}
    section[data-testid="stSidebar"] {{ background: {CARD}; border-right: 1px solid {BORDER}; }}
    .block-container {{ padding-top: 2rem; padding-bottom: 1rem; }}
    h1, h2, h3 {{ font-family: {MONO}; font-weight: 700; letter-spacing: -0.5px; color: {TEXT}; }}
    /* metric cards */
    div[data-testid="stMetric"] {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 12px 16px;
    }}
    div[data-testid="stMetricValue"] {{ font-family: {MONO}; font-size: 1.5rem; }}
    div[data-testid="stMetricLabel"] {{ color: {MUTED}; text-transform: uppercase;
        font-size: 0.7rem; letter-spacing: 0.7px; }}
    .stCaption, .st-emotion-cache-1 {{ color: {MUTED}; }}
</style>
""", unsafe_allow_html=True)

PLOT_BG = "rgba(0,0,0,0)"


def style_fig(fig, title, height=430):
    """Apply the dark design-system styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(family=MONO, size=16, color=TEXT), x=0.01),
        template="plotly_dark", height=height,
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
        font=dict(family=FONT, color=TEXT, size=12),
        margin=dict(l=10, r=10, t=44, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        xaxis=dict(gridcolor=GRID, zerolinecolor=BORDER),
        yaxis=dict(gridcolor=GRID, zerolinecolor=BORDER),
    )
    return fig


# ---------------------------------------------------------------- data caching
@st.cache_data(show_spinner=False)
def get_calibration():
    """Try to calibrate PCA on real Treasury data; fall back to defaults."""
    try:
        import data
        import pca_fit
        history = data.load_history(data.default_years())
        model = pca_fit.fit(history)
        return {
            "tenors": model.tenors,
            "loadings": model.loadings,
            "vols_daily": model.vols_daily,
            "var_explained": model.var_explained,
            "label": f"empirical PCA · {model.date_start} → {model.date_end} · n={model.n_obs}",
            "live_curve": data.latest_curve(history),
        }
    except Exception as e:
        return {"label": f"hand-tuned fallback ({type(e).__name__})", "live_curve": None}


def apply_calibration(cal):
    if "loadings" in cal:
        class _M:  # duck-typed PCAModel for shocks.calibrate
            tenors = cal["tenors"]
            loadings = cal["loadings"]
            vols_daily = cal["vols_daily"]
            date_start = cal["label"]
            date_end = ""
            n_obs = 0
        shocks.calibrate(_M())


cal = get_calibration()
apply_calibration(cal)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️  Controls")

base_choice = st.sidebar.radio("Base curve",
                               ["Synthetic", "Live Treasury"], horizontal=True)
if base_choice == "Live Treasury" and cal["live_curve"] is not None:
    t, y, asof = cal["live_curve"]
    base = YieldCurve(t, y)
    base_label = f"Live · {asof.date()}"
else:
    base = base_curve()
    base_label = "Synthetic · 2026-05-28"

mode = st.sidebar.radio("Shock mode",
                        ["PCA factors", "Stylized"], horizontal=True)

st.sidebar.markdown("---")

if mode == "PCA factors":
    st.sidebar.caption("Shocks in standard deviations of each empirical factor.")
    pc1 = st.sidebar.slider("PC1 · Level", -3.0, 3.0, 0.0, 0.1)
    pc2 = st.sidebar.slider("PC2 · Slope", -3.0, 3.0, 0.0, 0.1)
    pc3 = st.sidebar.slider("PC3 · Curvature", -3.0, 3.0, 0.0, 0.1)
    horizon = st.sidebar.select_slider("Horizon", ["daily", "annual"], "daily")
    shocked = shocks.pca_shock(base, pc1, pc2, pc3, horizon=horizon)
    shock_desc = f"PC1 {pc1:+.1f}σ · PC2 {pc2:+.1f}σ · PC3 {pc3:+.1f}σ ({horizon})"
else:
    st.sidebar.caption("Classic desk deformations, in basis points.")
    parallel = st.sidebar.slider("Parallel shift (bp)", -100, 100, 0, 5)
    steep = st.sidebar.slider("Steepening (long − short, bp)", -100, 100, 0, 5)
    fly = st.sidebar.slider("Butterfly (belly, bp)", -50, 50, 0, 5)
    # compose: parallel + linear steepener (pivot 5y) + belly hump
    t = base.tenors
    w = (t - t.min()) / (t.max() - t.min())
    lin = steep * (w - 0.5)            # negative short, positive long
    log_d = np.log(t / 5.0)
    hump = fly * np.exp(-(log_d ** 2) / 0.5)
    total_bp = parallel + lin + hump
    shocked = base.shift(total_bp)
    shock_desc = f"parallel {parallel:+d} · steepen {steep:+d} · fly {fly:+d} bp"

st.sidebar.markdown("---")
port_name = st.sidebar.selectbox("Portfolio",
                                 ["Bullet (10y)", "Barbell (2y/30y)", "Ladder (2-30y)"])
port = {"Bullet (10y)": pf.bullet, "Barbell (2y/30y)": pf.barbell,
        "Ladder (2-30y)": pf.ladder}[port_name]()

st.sidebar.markdown("---")
st.sidebar.caption(f"**Factor model:** {cal['label']}")


# ---------------------------------------------------------------- header
st.title("📈 Yield-Curve Deformation Lab")
st.caption(f"Base: **{base_label}**   ·   Shock: **{shock_desc}**")


# ---------------------------------------------------------------- metrics row
mv0 = port.market_value(base)
mv1 = port.market_value(shocked)
pnl = mv1 - mv0
dur0 = port.effective_duration(base)
dur1 = port.effective_duration(shocked)
dv01 = port.dv01(base)
conv = port.effective_convexity(base)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Portfolio P&L", f"${pnl:,.0f}", f"{pnl/mv0*100:+.2f}%")
c2.metric("Eff. Duration", f"{dur0:.2f} yr", f"{dur1-dur0:+.2f} shocked")
c3.metric("DV01", f"${dv01:,.0f}")
c4.metric("Convexity", f"{conv:.1f}")
c5.metric("Market Value", f"${mv0:,.0f}")


# ---------------------------------------------------------------- main charts
left, right = st.columns([3, 2])

# --- curve overlay with deformation shading ---
tg = np.linspace(base.tenors.min(), base.tenors.max(), 240)
yb = base.y(tg)
ys = shocked.y(tg)

fig = go.Figure()
# shaded band between base and shocked
fig.add_trace(go.Scatter(x=tg, y=yb, mode="lines", name="Base",
                         line=dict(color=MUTED, width=2.5)))
fig.add_trace(go.Scatter(x=tg, y=ys, mode="lines", name="Shocked",
                         line=dict(color=ACCENT, width=3),
                         fill="tonexty",
                         fillcolor="rgba(56,189,248,0.12)"))
# tenor markers
fig.add_trace(go.Scatter(x=base.tenors, y=shocked.y(base.tenors), mode="markers",
                         name="Tenors", marker=dict(color=ACCENT, size=7),
                         showlegend=False))
style_fig(fig, "Curve deformation", height=430)
fig.update_layout(xaxis_title="Tenor (years)", yaxis_title="Yield (%)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                              bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)))
left.plotly_chart(fig, use_container_width=True)

# --- shock by tenor (bp) ---
shift_bp = (shocked.yields - base.yields) * 100
colors = [SHOCK_UP if v >= 0 else SHOCK_DN for v in shift_bp]
fig2 = go.Figure(go.Bar(x=[f"{t:g}y" for t in base.tenors], y=shift_bp,
                        marker_color=colors))
style_fig(fig2, "Yield change by tenor (bp)", height=430)
fig2.update_layout(yaxis_title="Δ yield (bp)")
right.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------- lower row
lo, ro = st.columns(2)

# --- KRD profile ---
krds = port.key_rate_durations(base)
fig3 = go.Figure(go.Bar(x=[f"{b:g}y" for b in KRD_BUCKETS],
                        y=[krds[float(b)] for b in KRD_BUCKETS],
                        marker_color=ACCENT))
style_fig(fig3, "Key-Rate Duration profile — where the risk lives", height=360)
fig3.update_layout(yaxis_title="KRD (yr per bp)")
lo.plotly_chart(fig3, use_container_width=True)

# --- scenario P&L for this portfolio ---
import historical
scen = {
    "Parallel +25": shocks.parallel(base, 25),
    "Parallel -25": shocks.parallel(base, -25),
    "Bull steepener": shocks.bull_steepener(base, 25),
    "Bear steepener": shocks.bear_steepener(base, 25),
    "Bull flattener": shocks.bull_flattener(base, 25),
    "Bear flattener": shocks.bear_flattener(base, 25),
}
scen.update(historical.all_historical_scenarios(base))
res = port.scenario_pnl(base, scen)
names = list(res.keys())
pnls = [res[n]["pnl"] for n in names]
bar_colors = [SHOCK_DN if v >= 0 else SHOCK_UP for v in pnls]
fig4 = go.Figure(go.Bar(x=pnls, y=names, orientation="h", marker_color=bar_colors))
style_fig(fig4, f"Scenario P&L — {port_name}", height=360)
fig4.update_layout(xaxis_title="P&L ($)", yaxis=dict(autorange="reversed"))
ro.plotly_chart(fig4, use_container_width=True)

st.caption("Built on an empirically-calibrated PCA factor model · "
           "duration / DV01 / convexity / KRD analytics · "
           "drag the sliders to deform the curve.")
