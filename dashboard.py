"""Generate a self-contained interactive HTML dashboard — no server needed.

    python dashboard.py        # writes dashboard.html, open it in any browser

Produces an animated Plotly figure: a Play button + slider sweep the curve
through each deformation (level / slope / curvature / steepeners / butterfly),
with the yield-change-by-tenor bars updating in lock-step. Fully client-side, so
you can just double-click the HTML.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from curve import base_curve, YieldCurve
import shocks

ACCENT = "#00d4ff"
BASECLR = "#8b95a5"
UP = "#ff4b6b"
DN = "#3dd68c"


def _calibrate():
    try:
        import data
        import pca_fit
        model = pca_fit.fit(data.load_history(data.default_years()))
        shocks.calibrate(model)
        return model.date_start, model.date_end, model.n_obs
    except Exception:
        return None, None, None


def build_frames(base: YieldCurve):
    """Each frame is (label, shocked_curve)."""
    frames = []

    # PC1 level sweep
    for s in np.linspace(-2, 2, 9):
        frames.append((f"Level (PC1) {s:+.1f}σ", shocks.pca_shock(base, pc1_sigma=s)))
    # PC2 slope sweep
    for s in np.linspace(-2, 2, 9):
        frames.append((f"Slope (PC2) {s:+.1f}σ", shocks.pca_shock(base, pc2_sigma=s)))
    # PC3 curvature sweep
    for s in np.linspace(-2, 2, 9):
        frames.append((f"Curvature (PC3) {s:+.1f}σ", shocks.pca_shock(base, pc3_sigma=s)))
    # Stylized: bear steepener ramp
    for m in np.linspace(0, 60, 7):
        frames.append((f"Bear steepener {m:.0f}bp", shocks.bear_steepener(base, m)))
    # Stylized: bull flattener ramp
    for m in np.linspace(0, 60, 7):
        frames.append((f"Bull flattener {m:.0f}bp", shocks.bull_flattener(base, m)))
    # Stylized: butterfly belly cheapen
    for m in np.linspace(0, 40, 7):
        frames.append((f"Belly cheapens {m:.0f}bp", shocks.butterfly(base, wing_bp=-m/2,
                                                                     belly_bp=m, belly_tenor=5)))
    return frames


def make_dashboard(out_path="dashboard.html"):
    ds, de, n = _calibrate()
    cal_label = (f"empirical PCA · {ds} → {de} · n={n}"
                 if ds else "hand-tuned fallback")
    base = base_curve()
    tg = np.linspace(base.tenors.min(), base.tenors.max(), 240)
    yb = base.y(tg)
    tenor_lbls = [f"{t:g}y" for t in base.tenors]

    frames_data = build_frames(base)

    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38],
                        subplot_titles=("Curve deformation", "Δ yield by tenor (bp)"),
                        horizontal_spacing=0.08)

    # static base curve (left)
    fig.add_trace(go.Scatter(x=tg, y=yb, mode="lines", name="Base",
                             line=dict(color=BASECLR, width=2.5)), row=1, col=1)

    # initial shocked curve (left) — start at first frame
    lbl0, sc0 = frames_data[0]
    fig.add_trace(go.Scatter(x=tg, y=sc0.y(tg), mode="lines", name="Shocked",
                             line=dict(color=ACCENT, width=3),
                             fill="tonexty", fillcolor="rgba(0,212,255,0.12)"),
                  row=1, col=1)

    # initial bars (right)
    shift0 = (sc0.yields - base.yields) * 100
    fig.add_trace(go.Bar(x=tenor_lbls, y=shift0, name="Δbp",
                         marker_color=[UP if v >= 0 else DN for v in shift0],
                         showlegend=False), row=1, col=2)

    # build animation frames
    plotly_frames = []
    for lbl, sc in frames_data:
        shift = (sc.yields - base.yields) * 100
        plotly_frames.append(go.Frame(
            name=lbl,
            data=[
                go.Scatter(x=tg, y=yb),                       # base (unchanged)
                go.Scatter(x=tg, y=sc.y(tg)),                 # shocked
                go.Bar(x=tenor_lbls, y=shift,
                       marker_color=[UP if v >= 0 else DN for v in shift]),
            ],
            traces=[0, 1, 2],
        ))
    fig.frames = plotly_frames

    steps = [dict(method="animate", label=lbl,
                  args=[[lbl], dict(mode="immediate",
                                    frame=dict(duration=0, redraw=True),
                                    transition=dict(duration=0))])
             for lbl, _ in frames_data]

    fig.update_layout(
        template="plotly_dark",
        title=dict(text="📈 Yield-Curve Deformation Lab", x=0.01,
                   font=dict(size=24)),
        height=620, paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=40, r=20, t=110, b=90),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0),
        updatemenus=[dict(
            type="buttons", showactive=False, x=0.0, y=-0.06, xanchor="left",
            buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, dict(frame=dict(duration=180, redraw=True),
                                      fromcurrent=True,
                                      transition=dict(duration=80))]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], dict(mode="immediate",
                                        frame=dict(duration=0, redraw=False))]),
            ])],
        sliders=[dict(active=0, x=0.08, len=0.9, y=-0.02,
                      currentvalue=dict(prefix="Scenario: ", font=dict(color=ACCENT)),
                      steps=steps)],
        annotations=[dict(text=f"Factor model: {cal_label}",
                          xref="paper", yref="paper", x=0.01, y=1.0,
                          showarrow=False, font=dict(size=11, color=BASECLR))],
    )
    fig.update_xaxes(title_text="Tenor (years)", row=1, col=1)
    fig.update_yaxes(title_text="Yield (%)", row=1, col=1)
    fig.update_yaxes(title_text="Δ yield (bp)", row=1, col=2)

    fig.write_html(out_path, include_plotlyjs="cdn", auto_play=False)
    return out_path


if __name__ == "__main__":
    p = make_dashboard()
    import os
    print(f"[ok] wrote {os.path.abspath(p)}")
    print("     open it in any browser — no server needed.")
