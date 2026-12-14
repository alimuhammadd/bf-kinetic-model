"""
Streamlit front-end of the BF kinetic model: the same Python package (bfkin) as the desktop program, so every
number on these pages is computed by the model or read from its stored runs.

Run from the project folder:   pip install streamlit plotly
                               streamlit run streamlit_app.py
Works offline (no internet needed once the packages are installed).
"""
import io
import json
import math
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from bfkin import kinetic1d as K, kinetic2d as K2, plot2d as P2, stages as S, surrogate as SG

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "bfkin", "data")
st.set_page_config(page_title="BF kinetic model — 1D and 2D", page_icon="🔥", layout="wide")

st.markdown("""<style>
.block-container{padding-top:3.4rem;max-width:1500px}
.hero{background:#1240e0;color:#fff;padding:22px 26px;border-radius:10px;margin-bottom:14px}
.hero h1{color:#fff;font-size:2.0rem;margin:0 0 4px 0}.hero p{margin:0;opacity:.92}
.stamp{display:inline-block;border:1px solid rgba(255,255,255,.6);border-radius:6px;padding:3px 10px;margin:10px 6px 0 0;font-size:.85rem}
div[data-testid="stMetricValue"]{font-size:1.6rem}
.note{color:#5b6475;font-size:.85rem}
.bar{background:#1240e0;color:#fff;padding:9px 16px;border-radius:8px;margin-bottom:10px;font-size:.92rem}
</style>""", unsafe_allow_html=True)

FIELD_LAB = {"T": "Gas temperature (°C)", "t": "Solid temperature (°C)", "fs": "Reduction degree (–)",
             "co": "Local gas utilisation η_CO (–)"}
def _cmap(name, n=11):
    cm = matplotlib.colormaps[name]
    out = []
    for i in range(n):
        r, g, b = (int(round(255 * c)) for c in cm(i / (n - 1))[:3])
        out.append([i / (n - 1), f"rgb({r},{g},{b})"])
    return out


FIELD_RNG = {"T": (100, 2200, _cmap("inferno")), "t": (100, 2200, _cmap("inferno")), "fs": (0, 1, _cmap("cividis_r")),
             "co": (0, 0.62, _cmap("Blues"))}


# =========================================================================================== helpers
def section_figure(d, key, title="", height=640):
    """Interactive furnace section (full width, mirrored) from a 2D-run dict (ring fields)."""
    z = np.asarray(d["z"]); R = np.asarray(d["R"]); xe = np.asarray(d["xe"])
    xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    F = np.asarray(d[key], float); Tt = np.asarray(d["t"], float)
    Rm = float(R.max())
    x = np.linspace(-Rm, Rm, 161)
    xi = np.abs(x)[None, :] / R[:, None]
    G = np.array([np.interp(xi[k], xm, F[:, k]) for k in range(len(z))])
    Gt = np.array([np.interp(xi[k], xm, Tt[:, k]) for k in range(len(z))])
    G[xi > 1] = np.nan; Gt[xi > 1] = np.nan
    lo, hi, cs = FIELD_RNG[key]
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=x, y=z, z=G, zmin=lo, zmax=hi, colorscale=cs, zsmooth="best",
                             colorbar=dict(title=dict(text=FIELD_LAB[key].split(" (")[0], side="right"), len=0.85),
                             hovertemplate="r = %{x:.2f} m<br>z = %{y:.1f} m<br>value = %{z:.3~g}<extra></extra>"))
    WHITE = [[0, "white"], [1, "white"]]
    fig.add_trace(go.Contour(x=x, y=z, z=Gt, contours=dict(start=1200, end=1400, size=200, coloring="lines",
                             showlabels=True, labelfont=dict(color="white", size=11)), colorscale=WHITE,
                             line=dict(width=2.2), showscale=False, hoverinfo="skip", name="cohesive zone"))
    fig.add_trace(go.Contour(x=x, y=z, z=Gt, contours=dict(start=800, end=1000, size=200, coloring="lines",
                             showlabels=True, labelfont=dict(color="white", size=10)), colorscale=WHITE,
                             line=dict(width=1, dash="dash"), showscale=False, hoverinfo="skip"))
    for s in (-1, 1):
        fig.add_trace(go.Scatter(x=s * R, y=z, mode="lines", line=dict(color="#111", width=4), hoverinfo="skip",
                                 showlegend=False))
    fig.update_yaxes(autorange="reversed", title="Distance from stock line (m)", scaleanchor="x", scaleratio=1)
    fig.update_xaxes(title="r (m)")
    fig.update_layout(height=height, margin=dict(l=70, r=20, t=50, b=50), title=title or FIELD_LAB[key],
                      plot_bgcolor="white", showlegend=False)
    return fig


def radial_figure(d, extra=None):
    xe = np.asarray(d["xe"]); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=xm, y=d["Ttop"], mode="lines+markers", name="top gas temperature (°C)",
                             line=dict(color="#d4452a", width=3)), secondary_y=False)
    fig.add_trace(go.Scatter(x=xm, y=d["eta_ring"], mode="lines+markers", name="η_CO",
                             line=dict(color="#1240e0", width=3), marker=dict(symbol="square")), secondary_y=True)
    if "Ttop1d" in d:
        fig.add_hline(y=d["Ttop1d"], line=dict(color="#d4452a", dash="dash"), secondary_y=False,
                      annotation_text="1D model", annotation_position="top left")
    if extra:
        fig.add_trace(go.Scatter(x=xm, y=extra[1], mode="lines+markers", name=extra[0],
                                 line=dict(color="#7a7a7a", width=2, dash="dot")), secondary_y=False)
    fig.update_xaxes(title="r/R (centre → wall)", range=[0, 1])
    fig.update_yaxes(title="Top gas temperature (°C)", secondary_y=False)
    fig.update_yaxes(title="η_CO (–)", secondary_y=True)
    fig.update_layout(height=340, margin=dict(l=70, r=70, t=20, b=40), legend=dict(orientation="h", y=-0.3),
                      plot_bgcolor="white")
    return fig


def profiles_figure(r1):
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=("Temperature (K)", "Reduction, limestone (–)", "Gas composition (–)",
                                        "Pressure (10⁴ kgf/m²)"))
    z = r1["z"]
    add = lambda x, name, col, c, dash=None: fig.add_trace(go.Scatter(x=x, y=z, name=name, line=dict(color=c, dash=dash,
                                                         width=2.5)), row=1, col=col)
    add(r1["T"], "gas T", 1, "#d4452a"); add(r1["t"], "solid t", 1, "#e3a019", "dash")
    add(r1["fs"], "f_s reduction", 2, "#1240e0"); add(r1["fl"], "f_l limestone", 2, "#1f8a5b")
    for k, lab, c in (("x", "CO", "#1240e0"), ("y", "CO₂", "#d4452a"), ("w", "H₂", "#1f8a5b"), ("v", "H₂O", "#8a5cf5")):
        add(r1[k], lab, 3, c)
    add(np.asarray(r1["p"]) / 1e4, "pressure", 4, "#444")
    fig.update_yaxes(autorange="reversed", title_text="Distance from stock line (m)", row=1, col=1)
    fig.update_layout(height=540, margin=dict(l=70, r=20, t=50, b=40), legend=dict(orientation="h", y=-0.15),
                      plot_bgcolor="white", hovermode="y unified")
    return fig


def csv_bytes(df):
    return df.to_csv(index=False).encode()


@st.cache_data(show_spinner=False)
def stored_2d():
    return {f"{k[0]}_{k[1]}": v for k, v in K2.stored_runs().items()}


@st.cache_resource(show_spinner=False)
def surrogate():
    return SG.Surrogate.load(os.path.join(DATA, "surrogate2d.json"))


@st.cache_data(show_spinner=False)
def fine_field(bk, tb):
    return K2.stored_fine(bk, tb)


def case_1d(furnace, stage, Tb, Fb, o2, hum, flame):
    c = S.configure(furnace, stage)
    if flame:
        c = S.use_flame_temperature(c, furnace)
    if abs(Fb - c.Fb) > 1e-6:
        c = S.set_blast_volume(c, Fb)
    return replace(c, Tb=Tb, o2_enrich=o2, humidity=hum)


@st.cache_data(show_spinner=False)
def run_1d(furnace, stage, Tb, Fb, o2, hum, flame, mode):
    c = case_1d(furnace, stage, Tb, Fb, o2, hum, flame)
    out = {}
    if mode == "productivity":
        o = S.productivity(c, S.basis(furnace))
        r = o["result"]
        out.update(Wp=o["Wp"], Cr=o["Cr"], exact=bool(o["converged"]))
    else:
        r = K.run(c)
    tg = r.top_gas()
    out.update(z=r.z, T=r.T, t=r.t, fs=r.fs, fl=r.fl, x=r.x, y=r.y, w=r.w, v=r.v, p=r.p, rho_b=r.rho_b,
               top=tg, converged=bool(r.converged))
    return out


@st.cache_data(show_spinner=False)
def run_2d_live(alpha_ore, Tb, Fb, o2):
    r2, r1 = K2.run_case("kuwabara", float(Tb), alpha_ore=float(alpha_ore), Fb=float(Fb), o2=float(o2))
    d = K2.to_dict(r2, r1, "custom", float(Tb))
    f = r2.fine
    d["_fine"] = {k: (np.asarray(v)[::2] if (np.ndim(v) == 2 or k in ("zc", "Rz")) else np.asarray(v))
                  for k, v in f.items()}
    return d


# =========================================================================================== layout
page = st.sidebar.radio("Page", ["Overview", "1D model (run)", "2D model", "Layer-resolved gas flow", "AI surrogate",
                                 "Validation against the papers", "Equations"], index=0)
if page == "Overview":
    st.markdown("""<div class="hero"><h1>BF kinetic model — 1D and 2D</h1>
<p>Kinetic model of the iron blast furnace rebuilt from three papers and extended to an axisymmetric two-dimensional
furnace with layer-resolved gas flow and an AI surrogate. Every result on these pages is computed by the Python
model <code style="color:#fff;background:rgba(255,255,255,.18)">bfkin</code>.</p>
<span class="stamp"><b>1967</b> Muchi — basic model</span><span class="stamp"><b>1970a</b> Yagi &amp; Muchi — improved</span>
<span class="stamp"><b>1970b</b> Yagi &amp; Muchi — productivity</span><span class="stamp"><b>2D</b> Kuwabara &amp; Muchi 1977 · Yagi 1982</span>
<span class="stamp"><b>AI</b> Gaussian-process surrogate</span></div>""", unsafe_allow_html=True)
else:
    st.markdown('<div class="bar"><b>BF kinetic model — 1D and 2D</b> · Muchi 1967 · Yagi &amp; Muchi 1970a, 1970b · '
                '2D: Kuwabara &amp; Muchi 1977, Yagi 1982 · AI surrogate</div>', unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.caption("Furnaces A and D of Muchi (1967). The 2D model and the AI use furnace A, stage 1970b.")

# ------------------------------------------------------------------------------------------- overview
if page == "Overview":
    runs = stored_2d()
    d = runs["kuwabara_1366"]
    a, b = st.columns([1.05, 1])
    with a:
        st.subheader("What the model does")
        st.markdown("""
- **One model, three stages** following the papers: Muchi (1967) basic kinetic model → Yagi & Muchi (1970a)
  silica reduction, water-gas shift kinetics, solid heat capacity from the composition → Yagi & Muchi (1970b)
  pressure effect, new rate constants and the **productivity** of the furnace.
- **2D extension**: 6 rings × 81 levels for the kinetics; the gas flows through the individual ore and coke layers
  on a fine grid (vector Ergun equation, Yagi 1982); V-shaped layers from Kuwabara & Muchi (1977); the cohesive zone
  is a result of the computed solid temperature.
- **AI surrogate**: Gaussian processes trained on 49 runs of the 2D model give the whole 2D furnace in milliseconds,
  with the error measured on 10 test runs.
- **Checks**: identical rings reproduce the 1D model (< 0.1 K); the fine-grid gas flow conserves mass to 10⁻⁶.
""")
        m = st.columns(3)
        m[0].metric("Top gas temperature (2D)", f"{d['Ttop_mix']:.0f} °C", f"{d['Ttop_mix'] - d['Ttop1d']:+.0f} vs 1D")
        m[1].metric("Top gas η_CO (2D)", f"{d['eta']:.3f}", f"{d['eta'] - d['eta1d']:+.3f} vs 1D")
        m[2].metric("Pressure drop", f"{d['dP'] * 9.80665 / 1000:.0f} kPa")
        st.caption("Standard operation of furnace A (Yagi & Muchi 1970b), layered burden 25°/28°, blast 1093 °C.")
    with b:
        st.plotly_chart(section_figure(d, "T", "Furnace A, gas temperature (2D model)", 560), use_container_width=True, theme=None)

# ------------------------------------------------------------------------------------------- 1D
elif page == "1D model (run)":
    st.subheader("1D model — run any operating condition")
    c1, c2 = st.columns([1, 2.6])
    with c1:
        furnace = st.selectbox("Furnace (Muchi 1967)", ["A", "D"], help="A: oil injection; D: no injection")
        stage = st.selectbox("Model stage", ["1970b", "1970a", "1967"])
        base = S.configure(furnace, stage)
        Tb = st.slider("Blast temperature (K)", 1100.0, 1600.0, float(base.Tb), 10.0, format="%.0f")
        Fb = st.slider("Blast volume (Nm³/min)", float(round(base.Fb * 0.8)), float(round(base.Fb * 1.2)),
                       float(base.Fb), 10.0, format="%.0f")
        o2 = st.slider("O₂ enrichment (%)", 0.0, 5.0, float(base.o2_enrich * 100), 0.25) / 100
        hum = st.slider("Blast moisture (g/Nm³)", 0.0, 60.0, float(base.humidity), 0.5, format="%.1f")
        flame = st.checkbox("Tuyere gas temperature from the flame temperature (Muchi Eq. 92)", value=True,
                            help="Needed so that blast temperature, oxygen and steam act through the raceway.")
        modes = ["Plant (fixed charge)"] + (["Productivity (Yagi & Muchi 1970b)"] if stage == "1970b" else [])
        mode = st.radio("Mode", modes, help="Productivity: production rate and carbon ratio are solved so that the "
                        "ore is 99 % reduced at the tuyeres and the carbon balance closes (2–5 minutes).")
        go_btn = st.button("Run 1D model", type="primary", use_container_width=True)
    with c2:
        key = (furnace, stage, Tb, Fb, o2, hum, flame, "productivity" if mode.startswith("Prod") else "plant")
        if go_btn:
            with st.spinner("Solving the 1D model…" + (" (productivity: 2–5 min)" if key[-1] == "productivity" else
                                                         " (10–30 s)")):
                st.session_state["r1"] = (key, run_1d(*key))
        if "r1" in st.session_state:
            k_, r1 = st.session_state["r1"]
            if k_ != key:
                st.warning("Inputs changed — press **Run 1D model** to update.")
            tg = r1["top"]
            m = st.columns(5)
            m[0].metric("Top gas temperature", f"{tg['T'] - 273.15:.0f} °C")
            m[1].metric("Top gas CO / CO₂", f"{tg['CO']:.3f} / {tg['CO2']:.3f}")
            m[2].metric("η_CO", f"{tg['CO2'] / (tg['CO'] + tg['CO2']):.3f}")
            m[3].metric("Reduction at tuyeres", f"{r1['fs'][-1]:.3f}")
            if "Wp" in r1:
                m[4].metric("Production / carbon ratio", f"{r1['Wp']:.1f} t/h · {r1['Cr']:.0f} kg C/t")
            else:
                m[4].metric("Converged", "yes" if r1["converged"] else "no")
            st.plotly_chart(profiles_figure(r1), use_container_width=True, theme=None)
            df = pd.DataFrame({k: r1[k] for k in ("z", "T", "t", "fs", "fl", "x", "y", "w", "v", "p", "rho_b")})
            st.download_button("Download profiles (CSV)", csv_bytes(df), "profiles_1d.csv", "text/csv")
            if stage == "1967" and abs(Tb - base.Tb) < 1e-6 and abs(Fb - base.Fb) < 1e-6 and o2 == base.o2_enrich:
                with st.expander("Compare with Muchi (1967) Fig. 6 / Fig. 7"):
                    from bfkin import muchi_validation as MV
                    c = S.configure(furnace, "1967")
                    r = K.run(c)
                    fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
                    MV.draw_overlay(ax, r, furnace)
                    st.pyplot(fig)
        else:
            st.info("Set the operating conditions and press **Run 1D model**. Every run is computed by the model.")

# ------------------------------------------------------------------------------------------- 2D
elif page == "2D model":
    st.subheader("2D model — furnace A, stage 1970b")
    runs = stored_2d()
    c1, c2 = st.columns([1, 2.8])
    with c1:
        src = st.radio("Case", ["Stored runs (instant)", "Compute a new case (about 3 min)"])
        if src.startswith("Stored"):
            bk = st.selectbox("Burden distribution", list(K2.BURDENS), format_func=lambda k: K2.BURDENS[k][0])
            tb = st.select_slider("Blast temperature (K)", [1266, 1366, 1466], value=1366)
            d = runs[f"{bk}_{tb}"]
        else:
            a_ = st.slider("Ore angle of repose (deg, coke 25°)", 21.5, 33.0, 28.0, 0.5,
                           help="Larger than 25°: coke-rich centre; smaller: coke-rich wall")
            tbx = st.slider("Blast temperature (K) ", 1266, 1466, 1366, 10)
            fb = st.slider("Blast volume (Nm³/min)", 2500, 3400, 2942, 20)
            o2x = st.slider("O₂ enrichment (%)", 0.0, 4.0, 0.0, 0.2)
            if st.button("Compute 2D case", type="primary", use_container_width=True):
                with st.status("Solving the 2D model (rings + layer-resolved gas flow)…", expanded=True) as stt:
                    st.write("6 rings × 81 levels, fine grid 0.10 × 0.05 m, 6 outer iterations")
                    st.session_state["r2"] = run_2d_live(a_, tbx, fb, o2x / 100)
                    stt.update(label="2D case computed", state="complete")
            d = st.session_state.get("r2")
            if d is None:
                st.info("Press **Compute 2D case**.")
        field = st.selectbox("Colour by", list(FIELD_LAB), format_func=lambda k: FIELD_LAB[k])
    if d is not None:
        with c2:
            m = st.columns(5)
            m[0].metric("Top gas temperature", f"{d['Ttop_mix']:.0f} °C", f"{d['Ttop_mix'] - d['Ttop1d']:+.0f} vs 1D")
            m[1].metric("Top gas η_CO", f"{d['eta']:.3f}", f"{d['eta'] - d['eta1d']:+.3f} vs 1D")
            m[2].metric("Cohesive zone, centre", f"{d['cz'][0][0]:.1f} m")
            m[3].metric("Cohesive zone, wall", f"{d['cz'][-1][0]:.1f} m")
            m[4].metric("Pressure drop", f"{d['dP'] * 9.80665 / 1000:.0f} kPa")
            a, b = st.columns([1.1, 1])
            with a:
                st.plotly_chart(section_figure(d, field), use_container_width=True, theme=None)
            with b:
                st.markdown("**Top gas across the radius**")
                st.plotly_chart(radial_figure(d), use_container_width=True, theme=None)
                st.markdown("**1D vs 2D (solid temperature)**")
                z = np.asarray(d["z"]); t = np.asarray(d["t"])
                fg = go.Figure()
                fg.add_trace(go.Scatter(x=d["t1d"], y=z, name="1D", line=dict(color="#111", dash="dash")))
                for j, (lab, c) in enumerate((("centre ring", "#d4452a"), ("wall ring", "#1240e0"))):
                    fg.add_trace(go.Scatter(x=t[0 if j == 0 else -1], y=z, name=lab, line=dict(color=c, width=2.5)))
                fg.update_yaxes(autorange="reversed", title="z (m)"); fg.update_xaxes(title="°C")
                fg.update_layout(height=320, margin=dict(l=60, r=20, t=10, b=40), plot_bgcolor="white",
                                 legend=dict(orientation="h", y=-0.3))
                st.plotly_chart(fg, use_container_width=True, theme=None)
            xe = np.asarray(d["xe"])
            st.dataframe(pd.DataFrame({"ring": [f"{j + 1}" + (" (centre)" if j == 0 else " (wall)" if j == 5 else "")
                                                for j in range(6)],
                                       "r/R": [f"{xe[j]:.2f}–{xe[j + 1]:.2f}" for j in range(6)],
                                       "coke fraction": d["Xc"], "d_p (mm)": d["dp"], "voidage": d["eps"],
                                       "gas share at top": d["share_top"],
                                       "top gas (°C)": d["Ttop"], "cohesive zone top (m)": [c[0] for c in d["cz"]]}),
                         hide_index=True, use_container_width=True)
            rows = [dict(ring=j + 1, z=zz, gas_T=d["T"][j][i], solid_t=d["t"][j][i], fs=d["fs"][j][i], eta=d["co"][j][i])
                    for j in range(6) for i, zz in enumerate(d["z"])]
            st.download_button("Download 2D fields (CSV)", csv_bytes(pd.DataFrame(rows)), "fields_2d.csv", "text/csv")

# ------------------------------------------------------------------------------------------- layers
elif page == "Layer-resolved gas flow":
    st.subheader("Layer-resolved gas flow — every cell is ore or coke")
    c1, c2 = st.columns([1, 3.2])
    with c1:
        opts = ["Stored: " + K2.BURDENS[k][0] for k in K2.BURDENS]
        if st.session_state.get("r2") is not None:
            opts.append("Last computed 2D case")
        ch = st.radio("Case (blast 1093 °C)", opts)
        st.markdown('<p class="note">Fine grid 0.10 m × 0.05 m (shown at 0.10 m). Gas: vector Ergun equation through '
                    'the individual layers (Yagi 1982); softened ore in the cohesive zone lets little gas through, so '
                    'the gas uses the coke slits. Coupled with the ring kinetics.</p>', unsafe_allow_html=True)
    with c2:
        if ch.startswith("Stored"):
            bk = list(K2.BURDENS)[opts.index(ch)]
            f = fine_field(bk, 1366)
        else:
            f = st.session_state["r2"]["_fine"]
        with plt.rc_context({"font.size": 11}):
            fig, ax = plt.subplots(2, 2, figsize=(12, 15), layout="constrained")
            P2.layers_panels(list(ax.ravel()), f)
        st.pyplot(fig)

# ------------------------------------------------------------------------------------------- AI
elif page == "AI surrogate":
    st.subheader("AI surrogate — the 2D furnace in milliseconds")
    sg = surrogate()
    tmpl = stored_2d()["kuwabara_1366"]
    e = sg.m["test_errors"]
    c1, c2 = st.columns([1, 2.8])
    with c1:
        a_ = st.slider("Ore angle of repose (deg, coke 25°)", 21.5, 33.0, 28.0, 0.25)
        tbx = st.slider("Blast temperature (K)", 1266, 1466, 1366, 5)
        fb = st.slider("Blast volume (Nm³/min)", 2500, 3400, 2942, 10)
        o2x = st.slider("O₂ enrichment (%)", 0.0, 4.0, 0.0, 0.1)
        field = st.selectbox("Colour by", list(FIELD_LAB), format_func=lambda k: FIELD_LAB[k])
        st.markdown(f'<p class="note">Gaussian-process regression trained on {sg.m["n_train"]} runs of the 2D model '
                    f'(Latin-hypercube design). It reproduces the 2D model inside these slider ranges only.</p>',
                    unsafe_allow_html=True)
    p = sg.predict([a_, tbx, fb, o2x / 100])
    dd = dict(z=tmpl["z"], R=tmpl["R"], xe=tmpl["xe"], T=p["T"], t=p["t"], fs=p["fs"], co=p["co"],
              Ttop=[p[f"Ttop{j}"] for j in range(6)], eta_ring=[p[f"eta{j}"] for j in range(6)])
    with c2:
        m = st.columns(5)
        m[0].metric("Top gas temperature", f"{p['Ttop_mix']:.0f} °C")
        m[1].metric("Top gas η_CO", f"{p['eta']:.3f}")
        m[2].metric("Cohesive zone, centre", f"{p['cz0']:.1f} m")
        m[3].metric("Cohesive zone, wall", f"{p['cz5']:.1f} m")
        m[4].metric("Pressure drop", f"{p['dP']:.0f} kPa")
        st.caption(f"Mean error on test runs: ± {e['Ttop_mix']['mae']:.1f} °C · ± {e['eta']['mae']:.4f} · "
                   f"± {e['cz0']['mae']:.2f} m · ± {e['cz5']['mae']:.2f} m · ± {e['dP']['mae']:.1f} kPa")
        a, b = st.columns([1.1, 1])
        with a:
            st.plotly_chart(section_figure(dd, field, "AI prediction: " + FIELD_LAB[field]), use_container_width=True, theme=None)
        with b:
            st.markdown("**Top gas across the radius (AI)**")
            st.plotly_chart(radial_figure(dd), use_container_width=True, theme=None)
            st.markdown("**Best burden distribution for these blast conditions**")
            angles = np.linspace(21.5, 33.0, 47)
            P = [sg.predict([aa, tbx, fb, o2x / 100]) for aa in angles]
            fo = make_subplots(specs=[[{"secondary_y": True}]])
            fo.add_trace(go.Scatter(x=angles, y=[q["eta"] for q in P], name="η_CO", line=dict(color="#1240e0", width=3)))
            fo.add_trace(go.Scatter(x=angles, y=[q["dP"] for q in P], name="pressure drop (kPa)",
                                    line=dict(color="#d4452a", width=2, dash="dot")), secondary_y=True)
            best = angles[int(np.argmax([q["eta"] for q in P]))]
            fo.add_vline(x=best, line=dict(color="#1240e0", dash="dash"))
            fo.update_xaxes(title="Ore angle of repose (deg)")
            fo.update_yaxes(title="η_CO", secondary_y=False); fo.update_yaxes(title="kPa", secondary_y=True)
            fo.update_layout(height=300, margin=dict(l=70, r=70, t=10, b=40), plot_bgcolor="white",
                             legend=dict(orientation="h", y=-0.35))
            st.plotly_chart(fo, use_container_width=True, theme=None)
            st.caption(f"Highest η_CO at an ore angle of about {best:.1f}° (AI scan of 47 angles, about 0.1 s). "
                       "Check the chosen case with the 2D model before using it.")
    with st.expander("How good is the surrogate? (errors on 10 test runs not used for training)"):
        rows = [("Top gas temperature", "Ttop_mix", "°C"), ("η_CO", "eta", ""), ("Pressure drop", "dP", "kPa"),
                ("Cohesive zone top, centre", "cz0", "m"), ("Cohesive zone top, wall", "cz5", "m"),
                ("Gas temperature field (mean over the furnace)", "field_T", "°C"),
                ("Solid temperature field", "field_t", "°C"), ("Reduction degree field", "field_fs", "")]
        st.dataframe(pd.DataFrame([dict(output=a, mean_abs_error=f"{e[k]['mae']:.4g} {u}", max_error=f"{e[k]['max']:.4g} {u}",
                                        range_in_data=sg.m.get("ranges", {}).get(k, "–")) for a, k, u in rows]),
                     hide_index=True, use_container_width=True)

# ------------------------------------------------------------------------------------------- validation
elif page == "Validation against the papers":
    st.subheader("Validation against Yagi & Muchi (1970b)")
    D = json.load(open(os.path.join(HERE, "web", "data_1d.json")))["studies"]
    names = {"P0": "Top pressure", "dp1": "Ore diameter", "Fb": "Blast volume", "Tb": "Blast temperature",
             "Tb_steam": "Blast temperature with steam", "xO2": "Oxygen enrichment", "hp": "Heat-transfer coefficient",
             "wall": "Wall heat loss"}
    key = st.selectbox("Study", list(D), format_func=lambda k: f"{D[k]['fig']}: {names[k]}")
    s = D[key]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Production rate W_p (t/h)", "Carbon ratio C_r (kg C/t)"))
    for col, (mk, pk) in enumerate((("mW", "pW"), ("mC", "pC")), start=1):
        fig.add_trace(go.Scatter(x=s["mx"], y=s[mk], mode="lines+markers", name="this model (1D, productivity mode)",
                                 line=dict(color="#1240e0", width=3), showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Scatter(x=s["px"], y=s[pk], mode="lines+markers", name="paper (read from the figure)",
                                 line=dict(color="#d4452a", dash="dash"), marker=dict(symbol="square"),
                                 showlegend=col == 1), row=1, col=col)
        fig.update_xaxes(title=s["xlabel"], row=1, col=col)
    fig.update_layout(height=450, plot_bgcolor="white", margin=dict(l=70, r=20, t=50, b=40),
                      legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Conditions: " + s["cond"])
    st.info("Profiles of furnaces A and D on Muchi (1967) Figs. 6 and 7: page **1D model (run)**, stage 1967, "
            "standard inputs → 'Compare with Muchi (1967)'.")

# ------------------------------------------------------------------------------------------- equations
else:
    st.subheader("Equations used and where they are computed")
    EQ = [
        ("Indirect reduction by CO, R1", "Unreacted-core model (gas film + product layer + chemical step)", "Muchi 1967; k1 Eq. 32 of Yagi & Muchi 1970b", "kinetic1d.rates"),
        ("Reduction by H₂, R5", "Same core model with H₂/H₂O equilibrium", "Muchi 1967", "kinetic1d.rates"),
        ("Solution loss C + CO₂, R2", "k2 = 2.99×10¹³ exp(−80 000/RT) with coke effectiveness factor", "Muchi 1967; 1970b Eq. 4", "kinetic1d.rates"),
        ("Water-gas, limestone, FeO + C (R6, R4, R3)", "Rate expressions with their constants", "Muchi 1967", "kinetic1d.rates"),
        ("Water-gas shift, R7", "Forward and backward rates", "Yagi & Muchi 1970a Eqs. 6–8", "kinetic1d.shift_rate"),
        ("Silica reduction, R8", "R8 = k8 β C_SiO2", "Yagi & Muchi 1970a Eqs. 1–4", "kinetic1d.rates"),
        ("Pressure in the rates", "Concentrations ∝ P, diffusivities ∝ 1/P", "Yagi & Muchi 1970b Eqs. 2–14", "kinetic1d.rates"),
        ("Heat and mass balances", "Counter-current gas and solids, heat exchange, heats of reaction, wall loss", "Muchi 1967 Eqs. 66–74", "kinetic1d.deriv_v"),
        ("Heat-transfer coefficient", "Ranz: Nu = 2 + 0.6 Re^½ Pr^⅓", "Yagi & Muchi 1970a Eq. 12", "kinetic1d.deriv_v"),
        ("Solid heat capacity", "From the local composition", "Yagi & Muchi 1970a Eqs. 18–38", "kinetic1d.cs_components"),
        ("Raceway and flame temperature", "T_m = (1 − η)T_flame + η t_c", "Muchi 1967 Eqs. 92, 96–99", "kinetic1d.raceway"),
        ("Productivity", "Charge scale and coke ratio until f_s = 0.99 and the carbon balance closes", "Yagi & Muchi 1970b Sec. IV", "stages.productivity"),
        ("2D: layered burden", "X_c(ξ) = [V_coke + πR³Δ(2/3 − ξ)]/(V_coke + V_ore)", "Kuwabara & Muchi 1977 Eqs. 4, 17", "kinetic2d.coke_fraction_profile"),
        ("2D: layer voidage", "ε = 0.403(100d)^0.14 (sinter), 0.153 log d + 0.724 (coke)", "Yagi 1982 Eqs. 21–22", "kinetic2d.eps_sinter / eps_coke_layer"),
        ("2D: gas flow", "−∇P = (f1 + f2|G|)G, ∇·G = Q_m through the individual layers", "Yagi 1982 Eqs. 1–5", "layers2d.gas_field"),
        ("2D: ring balances", "Same equations as 1D in every ring + radial cross flows", "this program", "kinetic2d.solve"),
        ("AI surrogate", "Gaussian-process regression, PCA of the fields", "this program", "surrogate.train / Surrogate"),
    ]
    st.dataframe(pd.DataFrame(EQ, columns=["Part of the model", "Equation", "Source", "Python function"]),
                 hide_index=True, use_container_width=True, height=640)
