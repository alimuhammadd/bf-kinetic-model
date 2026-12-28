"""
Streamlit front-end of the BF kinetic model ("cast house" design). Every number on these pages is computed by the
Python package bfkin (the same model as the desktop program) or read from its stored runs.

Run from the project folder:   pip install -r requirements.txt
                               streamlit run streamlit_app.py
Works offline once the packages are installed (fonts are in assets/fonts). English / Chinese: switch at the top right.
The earlier plain layout is kept as streamlit_app_classic.py.
"""
import hashlib
import json
import os
import pickle
import time
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from bfkin import muchi_cases as MC
from bfkin import kinetic1d as K, kinetic2d as K2, stages as S, surrogate as SG
from bfkin import paper_data as PD, balances as BAL, burden as BU
import anim as AN
import anim3d as A3
import importlib
import explain as EX
from bfkin import mass_flow as MF
import particle_anim as PA
PA = importlib.reload(PA)
EX = importlib.reload(EX)   # a running server picks up a changed explain.py without a restart
import castui as U
U = importlib.reload(U)       # same for the drawing helpers
from castui import C, at, read, tick
import app_text; app_text = importlib.reload(app_text)
ZH = app_text.ZH

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS1D = os.path.join(HERE, "bfkin", "data", "runs1d")
DATA = os.path.join(HERE, "bfkin", "data")
st.set_page_config(page_title="BF kinetic model — furnace A", page_icon="🔥", layout="wide",
                   initial_sidebar_state="collapsed")
st.html(U.css())


def T(_s, **kw):
    """Text in the chosen language (English keys, see app_text.py)."""
    out = ZH.get(_s, _s) if st.session_state.get("lang") == "中文" else _s
    return out.format(**kw) if kw else out


def show(html):
    st.markdown(html.replace("\n", " "), unsafe_allow_html=True)


def explain_box(make, key):
    """'Explain this page' panel; the text is built only when the panel is opened once (then kept open)."""
    with st.expander(T("Explain this page"), expanded=bool(st.session_state.get(key))):
        try:
            show(make())
        except Exception as ex:  # the panel must never break the page
            show(f'<div class=cap>{T("No explanation for this view.")} ({type(ex).__name__})</div>')


def stick():
    """Split screen: keep the left (input) column in view while the right side scrolls."""
    if SPLIT:
        show('<span class="stick1"></span><style>div[data-testid="stHorizontalBlock"]:has(.stick1) > div:first-child'
             '{position:sticky;top:12px;align-self:flex-start;max-height:calc(100vh - 24px);overflow-y:auto;'
             'overflow-x:hidden;padding-right:6px;padding-bottom:48px}</style>')


def page_cols(classic, split=(1, 2.6)):
    return st.columns(list(split if SPLIT else classic), gap="large")


def lead_text(text):
    show(f'<div style="font-size:19px;line-height:1.5;max-width:880px;margin:2px 0 22px;color:{C["txt"]}">{text}</div>')


def read_cols(cols, title=None):
    """'How to read' columns: (title, colour key, text, [(label, value)])."""
    out = []
    for ttl, ck, txt, facts in cols:
        dl = "".join(f'<div style="display:flex;justify-content:space-between;gap:12px;padding:5px 0;'
                     f'border-top:1px solid rgba(255,255,255,.07)"><span class=cap style="font-size:13px">{a}</span>'
                     f'<span style="font-weight:600;white-space:nowrap">{b}</span></div>' for a, b in facts)
        out.append(f'<div style="flex:1 1 240px;min-width:0;padding-left:16px;border-left:3px solid {C[ck]}">'
                   f'<div style="font-weight:600;font-size:17px;margin-bottom:6px">{ttl}</div>'
                   f'<div style="font-size:14.5px;line-height:1.55;margin-bottom:10px">{txt}</div>{dl}</div>')
    show((f'<div style="margin:6px 0 4px;font-weight:600;font-size:15px;color:{C["hot"]}">{title}</div>' if title else "")
         + f'<div style="display:flex;flex-wrap:wrap;gap:28px;margin:8px 0 26px">{"".join(out)}</div>')


PAGES = ["Overview", "1D run", "2D furnace", "Gas flow", "AI surrogate", "Validation", "Equations", "Balances"]
BURDEN_SHORT = {"kuwabara": "Coke centre", "central": "Strong centre", "uniform": "Uniform", "peripheral": "Peripheral"}
BURDEN_NOTE = {"kuwabara": "coke 25°, ore 28°", "central": "coke 25°, ore 32°", "uniform": "same ore/coke in every ring",
               "peripheral": "coke 28°, ore 25°"}
ZONES = ("THROAT", "STACK", "BELLY", "BOSH", "HEARTH")


# ================================================================================================ cached model calls
@st.cache_data(show_spinner=False)
def stored_2d():
    return {f"{k[0]}_{k[1]}": v for k, v in K2.stored_runs().items()}


@st.cache_resource(show_spinner=False)
def surrogate():
    return SG.Surrogate.load(os.path.join(DATA, "surrogate2d.json"))


@st.cache_data(show_spinner=False)
def fine_field(bk, tb):
    return K2.stored_fine(bk, tb)


@st.cache_data(show_spinner=False)
def repro(name):
    p = os.path.join(DATA, "repro", name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def case_1d(furnace, stage, Tb, Fb, o2, hum, flame, mix=None, level3=False, level2=False, geo=None):
    """Case of the 1D page. furnace "My": furnace A (stage 1970b) charged with the ferrous mix `mix`."""
    fu = "A" if furnace == "My" else furnace
    c = S.configure(fu, stage)
    if flame:
        c = S.use_flame_temperature(c, fu)
    if abs(Fb - c.Fb) > 1e-6:
        c = S.set_blast_volume(c, Fb)
    c = replace(c, Tb=Tb, o2_enrich=o2, humidity=hum)
    if furnace == "My" and geo:
        g = K.Geometry1D(*geo[:7])
        # wall heat loss of the stack from the furnace size, Muchi (1967) Eq. (106) as used for furnace A
        c = replace(c, geom=g, Q_wall_stack=(400.0 * g.Db + 1000.0 * g.D1 + 100.0) * 1e3)
    info = None
    if furnace == "My" and mix:
        c, info = BU.apply(c, dict(mix), level3, level2)
    return c, info


def _plain(x):
    """Nested dict of numpy numbers -> plain Python (cache-friendly)."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _pack(r, c, extra=None):
    """Arrays and numbers of a 1D result that the pages need (cacheable)."""
    tg = r.top_gas()
    zg = np.linspace(0, c.geom.H, 60)
    out = dict(z=np.asarray(r.z), T=np.asarray(r.T), t=np.asarray(r.t), fs=np.asarray(r.fs), fl=np.asarray(r.fl),
               x=np.asarray(r.x), y=np.asarray(r.y), w=np.asarray(r.w), v=np.asarray(r.v), p=np.asarray(r.p),
               rho_b=np.asarray(r.rho_b), top={k: float(v) for k, v in tg.items()}, converged=bool(r.converged),
               R={k: np.asarray(v) for k, v in r.R.items()}, T_flame=float(r.T_flame), T_m=float(r.T_m),
               U=float(r.U), zg=zg, Dg=np.asarray(c.geom.diameter(zg)), H=float(c.geom.H), Si=None)
    out.update(extra or {})
    return out


@st.cache_data(show_spinner=False)
def run_1d(furnace, stage, Tb, Fb, o2, hum, flame, mode, mix=None, level3=False, level2=False, geo=None):
    """1D run; the standard cases are stored in bfkin/data/runs1d (made by tools/store_runs1d.py), so they open at
    once even after the app has slept. Any other input is solved (a few seconds, plant mode)."""
    key = repr((furnace, stage, float(Tb), float(Fb), float(o2), float(hum), bool(flame), mode, mix, bool(level3), bool(level2))
               + ((tuple(geo),) if geo else ()))
    fn = os.path.join(RUNS1D, hashlib.sha1(key.encode()).hexdigest()[:16] + ".pkl")
    if os.path.exists(fn):
        try:
            with open(fn, "rb") as fh:
                return pickle.load(fh)
        except Exception:          # stored with another numpy version: solve instead
            pass
    out = _solve_1d(furnace, stage, Tb, Fb, o2, hum, flame, mode, mix, level3, level2, geo)
    if os.environ.get("BF_STORE_RUNS"):
        os.makedirs(RUNS1D, exist_ok=True)
        with open(fn, "wb") as fh:
            pickle.dump(out, fh)
    return out


def _solve_1d(furnace, stage, Tb, Fb, o2, hum, flame, mode, mix=None, level3=False, level2=False, geo=None):
    t_start = time.time()
    c, info = case_1d(furnace, stage, Tb, Fb, o2, hum, flame, mix, level3, level2, geo)
    fu = "A" if furnace == "My" else furnace
    b = S.basis(fu)
    if furnace == "My" and geo and abs(geo[7] - 1.0) > 1e-9:
        # larger hearth: blast and the whole charge grow together (same coke rate per tonne as furnace A)
        c, b = S.scale_production(c, b, geo[7])
    if mode == "productivity":
        o = S.productivity(c, b)
        r = o["result"]
        cb, bb, Wc = o["case"], o["basis"], float(o["basis"].W_coke * o["q"])
        ex = dict(Wp=float(o["Wp"]), Cr=float(o["Cr"]), W_coke=Wc,
                  W_hm=float(o["basis"].W_hm), prod=True, converged_prod=bool(o["converged"]))
    else:
        r = K.run(c)
        cb, bb, Wc = c, b, float(b.W_coke)
        ex = dict(Wp=b.W_hm / 1000.0, Cr=float(S.carbon_ratio(c, b.W_coke, b.C_coke, b.W_hm)), W_coke=float(b.W_coke),
                  W_hm=float(b.W_hm), prod=False)
    ex["bal"] = _plain(BAL.all_balances(cb, r, bb, Wc, bb.W_hm, fu))
    ex["mass"] = _plain(MF.masses(cb, r, bb, Wc, bb.W_hm, fu))
    ex.update(iters=int(r.iterations), res=float(r.residual), secs=time.time() - t_start,
              mix=_plain(info) if info else None, T_melt=float(c.T_melt))
    out = _pack(r, c, ex)
    if c.silica_reduction:
        out["Si"] = float(28.086 * K.trapz(r.R["R8"] * c.geom.area(r.z), r.z) / ex["W_hm"] * 100.0)
    return out


@st.cache_data(show_spinner=False)
def run_stage(furnace, stage):
    c = S.configure(furnace, stage)
    return _pack(K.run(c), c)


@st.cache_data(show_spinner=False)
def run_2d_live(alpha_ore, Tb, Fb, o2, mix=None, level3=False, level2=False):
    t_start = time.time()
    r2, r1 = K2.run_case("kuwabara", float(Tb), alpha_ore=float(alpha_ore), Fb=float(Fb), o2=float(o2),
                         mix=dict(mix) if mix else None, level3=level3, level2=level2)
    d = K2.to_dict(r2, r1, "custom", float(Tb))
    d["secs"] = time.time() - t_start
    d["outer"] = int(r2.outer)
    f = r2.fine
    d["_fine"] = {k: (np.asarray(v)[::2] if (np.ndim(v) == 2 or k in ("zc", "Rz")) else np.asarray(v))
                  for k, v in f.items()}
    return d


@st.cache_data(show_spinner=False)
def run_muchi_1967(furnace):
    return K.run(S.configure(furnace, "1967"))


def iron_phases(fs):
    """Where the iron is (mol fraction of Fe) from the reduction degree, in the stage order of Muchi (1967) Eqs. 14-18."""
    o = 1.5 * (1.0 - np.clip(np.asarray(fs, float), 0, 1))
    hem = np.where(o >= 4 / 3, (o - 4 / 3) / (1.5 - 4 / 3), 0.0)
    mag = np.where(o >= 4 / 3, 1 - hem, np.where(o >= 1, (o - 1) / (1 / 3), 0.0))
    wus = np.where(o >= 4 / 3, 0.0, np.where(o >= 1, 1 - mag, o))
    fe = np.where(o >= 1, 0.0, 1 - o)
    return hem, mag, wus, fe


def zone_composition(r1, W=880):
    """Solid (iron phases, limestone) and gas composition against depth, with the zones; plus zone averages."""
    z = np.asarray(r1["z"]); H = float(z[-1]); t = np.asarray(r1["t"])
    hem, mag, wus, fe = iron_phases(r1["fs"])
    liq = t >= float(r1.get("T_melt", 1673.0))
    fe_s, fe_l = np.where(liq, 0, fe), np.where(liq, fe, 0)
    solid = [(T("Hematite Fe₂O₃"), hem, "#b5532b"), (T("Magnetite Fe₃O₄"), mag, "#6e4a3c"), (T("Wustite FeO"), wus, "#a8998c"),
             (T("Iron, solid"), fe_s, "#8c98a4"), (T("Iron, liquid"), fe_l, "#ffc75a")]
    x, y, w, v = (np.asarray(r1[k]) for k in ("x", "y", "w", "v"))
    gas = [("CO", x, "#f08a24"), ("CO₂", y, "#7fa8c9"), ("H₂", w, "#9db4c8"), ("H₂O", v, "#4f6378"), ("N₂", 1 - x - y - w - v, "#3a322e")]
    ph, t0 = 560, 40; Y = lambda q: t0 + q / H * ph; pw = 300
    ZN = EX.zones_1d(r1)
    def stack(x0, series, title):
        s = f'<text x="{x0}" y="16" fill="#efe6dc" font-size="14" font-weight="600">{title}</text>'
        acc = np.zeros_like(z)
        for lab, a, col in series:
            lo, hi = acc, acc + np.asarray(a)
            pts = [(x0 + pw * l, Y(q)) for l, q in zip(lo, z)] + [(x0 + pw * h, Y(q)) for h, q in zip(hi, z)][::-1]
            s += f'<polygon points="{" ".join(f"{a_:.1f},{b_:.1f}" for a_, b_ in pts)}" fill="{col}"/>'
            acc = hi
        for k_, (a_, b_) in ZN.items():
            s += f'<line x1="{x0}" x2="{x0 + pw}" y1="{Y(a_):.1f}" y2="{Y(a_):.1f}" stroke="#efe6dc" stroke-opacity=".55" stroke-dasharray="4 4"/>'
        s += f'<rect x="{x0}" y="{t0}" width="{pw}" height="{ph}" fill="none" stroke="#4a3f39"/>'
        s += f'<text x="{x0}" y="{t0 + ph + 16}" fill="#a8998c" font-size="11">0</text><text x="{x0 + pw}" y="{t0 + ph + 16}" fill="#a8998c" font-size="11" text-anchor="end">100 %</text>'
        leg = "".join(f'<tspan fill="{col}">■</tspan> {lab}   ' for lab, _, col in series)
        s += f'<text x="{x0}" y="32" fill="#a8998c" font-size="11">{leg}</text>'
        return s
    svg = f'<svg width="{W}" height="{t0 + ph + 30}" style="display:block" font-family="inherit">'
    for q in range(0, int(H) + 1, 5):
        svg += f'<text x="34" y="{Y(q) + 4:.1f}" fill="#a8998c" font-size="11" text-anchor="end">{q} m</text>'
    svg += stack(44, solid, T("Iron in the burden, by phase")) + stack(44 + pw + 60, gas, T("Gas, mole fraction"))
    tags = {"reserve": "①", "lime": "②", "loss": "③", "cohesive": "④"}
    for k_, (a_, b_) in ZN.items():
        svg += f'<text x="{44 + 2 * pw + 70}" y="{Y(a_) + 4:.1f}" fill="#efe6dc" font-size="12">{tags[k_]} {a_:.1f} m</text>'
    svg += '</svg>'
    # zone averages
    edges = [0.0, ZN["reserve"][0], ZN["reserve"][1], ZN["cohesive"][0], H]
    names = [T("Top, preheating"), T("Thermal reserve"), T("Lower shaft"), T("Cohesive zone to tuyeres")]
    rows = ""
    for nm, a_, b_ in zip(names, edges[:-1], edges[1:]):
        m = (z >= a_) & (z <= b_)
        if m.sum() < 2:
            continue
        av = lambda arr: 100 * float(np.mean(np.asarray(arr)[m]))
        rows += (f'<tr><td>{nm}<span class=cap> {a_:.1f}–{b_:.1f} m</span></td><td>{av(hem):.0f}</td><td>{av(mag):.0f}</td><td>{av(wus):.0f}</td>'
                 f'<td>{av(fe):.0f}</td><td>{av(x):.1f}</td><td>{av(y):.1f}</td><td>{av(w):.1f}</td><td>{av(1 - x - y - w - v):.1f}</td></tr>')
    tbl = (f'<table class=zc><tr><th></th><th>Fe₂O₃</th><th>Fe₃O₄</th><th>FeO</th><th>Fe</th><th>CO</th><th>CO₂</th><th>H₂</th><th>N₂</th></tr>'
           f'<tr class=u><td>{T("Zone average")}</td><td colspan=4>{T("% of the iron")}</td><td colspan=4>{T("% of the gas")}</td></tr>{rows}</table>')
    css = ('<style>.zc{border-collapse:collapse;margin-top:14px;font-size:13.5px;font-variant-numeric:tabular-nums}.zc td,.zc th{padding:6px 12px;'
           'border-bottom:1px solid #4a3f39;text-align:right}.zc th{color:#a8998c;font-weight:500}.zc td:first-child,.zc th:first-child{text-align:left}'
           '.zc .u td{color:#a8998c;font-size:12px;text-align:center}</style>')
    return css + svg + tbl


def tuyere_marks(P, g, H):
    """Tuyere nozzles at the lower end of the model (blast in), on both sides of the furnace picture."""
    y = P.y(H) - 14; s = ""
    for side in (-1, 1):
        xw = P.xr(H, 0.0) if side > 0 else P.xl(H, 0.0)
        x0 = xw if side > 0 else xw - 46
        s += U.at(x0, y - 4, f'<div style="width:46px;height:12px;background:linear-gradient({"90deg" if side > 0 else "270deg"},#ffc75a,#c0602f);'
                             f'border-radius:{"0 6px 6px 0" if side > 0 else "6px 0 0 6px"}"></div>')
        s += U.at(x0 + (24 if side > 0 else -40), y - 26, f'<div class=cap style="color:#ffc75a;font-size:12px">{"←" if side > 0 else "→"} {T("blast")}</div>', 90)
    s += U.at(P.xr(H, 0.0) + 4, y + 12, f'<div class=cap style="font-size:12px;color:#ffc75a">{T("tuyeres")}</div>', 80)
    return s


# ================================================================================================ cached pictures
@st.cache_data(show_spinner=False, max_entries=200)
def pic_rings(z, R, xe, F, key, tsol, pxm=50):
    return U.furnace_rings(z, R, xe, F, key, tsol, pxm=pxm, shell_lw=3.2 if pxm >= 30 else 1.6, contours=pxm >= 30)


@st.cache_data(show_spinner=False, max_entries=50)
def pic_column(zg, Dg, z, F):
    return U.furnace_column_bands(zg, Dg, z, F)


@st.cache_data(show_spinner=False, max_entries=20)
def pic_fine(tag, _f, z, R):
    return U.fine_pictures(_f, z, R)


@st.cache_data(show_spinner=False)
def heikkila_curves():
    """Single-particle model curves against Heikkila et al. Fig. 3 (bfkin/data/heikkila_fig3.json, digitised)."""
    from bfkin import particle as PT
    with open(os.path.join(os.path.dirname(__file__), "bfkin", "data", "heikkila_fig3.json")) as fh:
        D = json.load(fh)
    tm = list(np.linspace(0, 300, 61))
    kinds = {"P": "pellet", "S": "sinter", "L": "lump"}
    model = {T_: {k: (PT.curve(kinds[k], float(T_), tm) * 100).tolist() for k in kinds} for T_ in D["data"]}
    rms = {}
    for k in kinds:
        e = []
        for T_, cur in D["data"].items():
            m = PT.curve(kinds[k], float(T_), D["t"]) * 100
            e += [mv - ev for mv, ev in zip(m, cur[k]) if ev is not None]
        rms[k] = float(np.sqrt(np.mean(np.square(e))))
    return dict(tm=tm, model=model, t=D["t"], exp=D["data"], rms=rms)


@st.cache_data(show_spinner=False, max_entries=60)
def pic_bands(z, R, xe, F, pxm=50):
    return U.furnace_bands(z, R, xe, F, pxm=pxm, shell_lw=3.2 if pxm >= 30 else 1.6)


def band_pic(d, pxm=50):
    A = lambda k: np.asarray(d[k], float)
    return pic_bands(A("z"), A("R"), A("xe"), A("T"), pxm)


def band_label_html(P, z, Tc):
    """Band names written in the middle of each band on the furnace axis (dark text on the light bands)."""
    light = {b[2] for b in U.BANDS[4:]}
    return "".join(at(P.cx - 70, P.y(zm) - 9, f'<div style="width:140px;text-align:center;font-weight:600;font-size:13px;'
                                              f'color:{"#1b130e" if cc in light else "#fff"}">{nm}</div>')
                   for zm, nm, cc in U.band_labels(z, Tc))


def ring_pic(d, key, pxm=50, contours=True):
    A = lambda k: np.asarray(d[k], float)
    return pic_rings(A("z"), A("R"), A("xe"), A(key), key, A("t") if contours else None, pxm)


@st.cache_data(show_spinner=False, max_entries=20)
def anim_data(tag, _d, _f, burden=True, n_tracers=420):
    return AN.payload(_d, _f, burden, n_tracers)


@st.cache_data(show_spinner=False, max_entries=8)
def anim3d_data(tag, _d, _f):
    return A3.payload(_d, _f)


@st.cache_data(show_spinner=False, max_entries=40)
def iso_lines(tag, _d):
    A = lambda k: np.asarray(_d[k], float)
    return U.iso_paths(A("z"), A("R"), A("xe"), A("t"))


def cz_lines(f):
    """Top (softening) and bottom (melting) of the cohesive zone per column of the fine grid, smoothed."""
    rc = np.asarray(f["rc"], float); zc = np.asarray(f["zc"], float); soft = np.asarray(f["soft"], bool)
    zs = np.array([zc[np.flatnonzero(soft[:, j]).min()] if soft[:, j].any() else 99.0 for j in range(len(rc))])
    zm = np.array([zc[np.flatnonzero(soft[:, j]).max()] if soft[:, j].any() else 99.0 for j in range(len(rc))])
    ok = zs < 90
    if ok.sum() < 3:
        return None
    k = np.ones(5) / 5
    sm = lambda a: np.convolve(np.pad(a[ok], 2, mode="edge"), k, "valid")
    return rc[ok], sm(zs), sm(zm) + 0.05


def furnace_sizes(d):
    """Dimension lines of the furnace outline (m) from the run's geometry: throat, belly, height."""
    z = np.asarray(d["z"], float); R = np.asarray(d["R"], float)
    ib = int(np.argmax(R))
    return dict(widths=[(z[0] + 1.3, 2 * R[0], f"{2 * R[0]:.1f} m"), (z[ib], 2 * R[ib], f"{2 * R[ib]:.1f} m")],
                height=(z[0], z[-1], T("{h} m, stock line to tuyeres", h=f"{z[-1]:.2f}")))


def show_stage(width, height, inner, canvas=None, under=""):
    """Stage in the page (static) or, with a moving canvas (canvas = (html, script)), in a small HTML frame.
    under: pictures drawn below the canvas."""
    if canvas is None:
        show(U.stage(width, height, under + inner))
    else:
        html = AN.page(U.css(), U.stage(width, height, under + canvas[0] + inner), canvas[1])
        if hasattr(st, "iframe"):                 # Streamlit >= 1.52
            st.iframe(html, height=int(height) + 6)
        else:
            components.html(html, height=int(height) + 6)


def moving(P, data, cid, button_at=None, glow=True):
    """Canvas + pause button for a stage."""
    cv, sc = AN.canvas_html(cid, P, data, pause=T("Pause"), play=T("Play"), glow=glow)
    bx, by = button_at or (P.l + P.w - 60, P.t + P.h + 8)
    btn = f'<button id="{cid}_b" class=abtn style="left:{bx:.0f}px;top:{by:.0f}px">{T("Pause")}</button>'
    return cv + btn, sc


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def seg(label, options, default, key, fmt=None, visible=True):
    v = st.segmented_control(label, options, default=default, key=key, format_func=fmt or str,
                             label_visibility="visible" if visible else "collapsed")
    return default if v is None else v


def go_to(p):
    st.session_state["page"] = p


def heading(text, size=96):
    show(f'<div class="big" style="font-size:{size}px">{text}</div>')


def lede(text):
    show(f'<p class="lede">{text}</p>')


def sec(title, note=""):
    show(f'<div class=sec>{title}</div>' + (f'<div class=cap style="margin-bottom:12px">{note}</div>' if note else ""))


def zones(P, side="r"):
    return P.zones(side, names=[T(z) for z in ZONES])


def depth_labels(H, Hc, top=46):
    return "".join(f'<div class=cap style="position:absolute;left:0;top:{top + Hc * zz / H - 8:.0f}px;width:36px;'
                   f'text-align:right">{zz:.0f} m</div>' for zz in np.arange(0, H + 0.01, 5))


def _set_preset(sfx):
    p = st.session_state.get("bp" + sfx)
    if p in BU.PRESETS:
        sh = BU.shares(BU.PRESETS[p])
        for m in BU.MATERIALS:
            st.session_state[f"bm{m}{sfx}"] = int(round(100 * sh[m]))


def burden_panel(sfx):
    """Ferrous burden inputs (sinter / pellets / lump ore) and what they change. Returns (mix, level3, level2)."""
    names = {"sinter": T("Sinter"), "pellet": T("Pellets"), "lump": T("Lump ore")}
    if f"bmsinter{sfx}" not in st.session_state:
        st.session_state["bp" + sfx] = "Furnace A (Muchi 1967)"
        _set_preset(sfx)
    st.segmented_control(T("Start from"), list(BU.PRESETS), key="bp" + sfx, format_func=T,
                         on_change=_set_preset, args=(sfx,))
    mix = {m: st.slider(names[m] + " (%)", 0, 100, key=f"bm{m}{sfx}") for m in BU.MATERIALS}
    if sum(mix.values()) <= 0:
        mix = dict(BU.FURNACE_A)
    pr = BU.properties(mix); pa = BU.properties(BU.FURNACE_A)
    show(U.src(T("Mass parts, scaled to 100 %. Sizes: sinter and lump ore Muchi (1967) Table 1, pellets 10–13 mm "
                 "(Gavel et al. 2021). Chemistry and softening data: Guo et al. (2026) Tables 2, 6, 7.")))
    level2 = st.toggle(T("Reduction rate per material (level 2)"), value=False, key="bl2" + sfx,
                       help=T("Sinter: Usui et al. (1991); pellets: the rate of the papers; lump ore: pellet rate × factor "
                              "fitted to Heikkilä et al. Checked on the Validation page, Ferrous materials."))
    level3 = st.toggle(T("Softening and melting from the burden (level 3)"), value=False, key="bl3" + sfx,
                       help=T("Top of the cohesive zone at T10 and melting at Td of the mix instead of 1200 / 1400 °C."))
    vs = pr["vol_share"]
    bar = "".join(f'<div style="width:{100 * vs[m]:.1f}%;background:{c};height:14px"></div>'
                  for m, c in (("sinter", "#8a3d1f"), ("pellet", "#b0785a"), ("lump", "#786050")))
    show(f'<div class=cap style="margin-top:4px">{T("Ore layer by volume")}: '
         + ", ".join(f"{names[m].lower()} {100 * vs[m]:.0f} %" for m in BU.MATERIALS)
         + f'</div><div style="display:flex;gap:2px;margin:4px 0 6px">{bar}</div>')
    show(U.ticket(T("What the model gets"), T("Level 1 always; levels 2 and 3 when switched on"), [
        (T("Ore size, volume mean"), f"{1000 * pr['d']:.1f} mm ({T('furnace A')} {1000 * pa['d']:.1f})", None),
        (T("Fe in the ore, change"), f"{pr['TFe'] - pa['TFe']:+.2f} %", None),
        (T("Ore CaO/SiO₂"), f"{pr['basicity']:.2f} ({T('furnace A')} {pa['basicity']:.2f})", None),
        (T("Softening T10, melting Td"), f"{pr['T10']:.0f} / {pr['Td']:.0f} °C" + ("" if level3 else " · " + T("off")), None),
        (T("Reduction rate per material (level 2)"), T("Usui / Muchi / fitted") if level2 else T("off"), None)]))
    return mix, level3, level2


GEO_A = (6.7, 10.0, 9.0, 18.70, 21.20, 24.70, 25.25)     # Muchi (1967): furnace A, D0 Db D1 Ls Lsb Lbe H


def geo_volume(geo):
    g = K.Geometry1D(*geo); z = np.linspace(0, g.H, 200)
    return float(K.trapz(g.area(z), z))


def geo_svg(geo, ref=GEO_A, W=300, Hpx=350):
    """Outline of the furnace being set (solid) over furnace A (dashed), with its sizes."""
    D0, Db, D1, Ls, Lsb, Lbe, H = geo
    sc = min((Hpx - 50) / max(H, ref[6]), (W - 90) / max(Db, ref[1]))
    cx = 22 + max(Db, ref[1]) * sc / 2

    def path(g):
        d0, db, d1, ls, lsb, lbe, h = g
        pts = [(d0, 0), (db, ls), (db, lsb), (d1, lbe), (d1, h)]
        right = " ".join(f"L{cx + d * sc / 2:.1f},{20 + z * sc:.1f}" for d, z in pts)
        left = " ".join(f"L{cx - d * sc / 2:.1f},{20 + z * sc:.1f}" for d, z in reversed(pts))
        return f"M{cx - d0 * sc / 2:.1f},20 " + right + " " + left + " Z"
    xr = cx + max(Db, ref[1]) * sc / 2 + 8
    lab = lambda z, t: f'<text x="{xr:.0f}" y="{20 + z * sc + 4:.0f}" font-size="11" fill="#cbbcb2">{t}</text>'
    return (f'<svg width="{W}" height="{Hpx}" viewBox="0 0 {W} {Hpx}" xmlns="http://www.w3.org/2000/svg" font-family="Fira Sans">'
            f'<path d="{path(ref)}" fill="none" stroke="#8a7c74" stroke-width="1.3" stroke-dasharray="5 4"/>'
            f'<path d="{path(geo)}" fill="rgba(240,138,44,.16)" stroke="#f08a2c" stroke-width="2.2"/>'
            + lab(0, f"{T('throat')} {D0:.1f} m") + lab((Ls + Lsb) / 2, f"{T('belly')} {Db:.1f} m") + lab(H, f"{T('tuyeres')} {D1:.1f} m")
            + f'<text x="{cx:.0f}" y="{Hpx - 2}" font-size="11" fill="#cbbcb2" text-anchor="middle">{H:.1f} m, {T("stock line to tuyeres")}</text></svg>')


def geometry_panel(sfx):
    """Furnace size inputs (My furnace): diameters and heights. Returns (geo, blast factor)."""
    show('<div class=cap style="margin-top:10px;font-weight:600">' + T("Furnace size") + '</div>')
    D0 = st.slider(T("Throat diameter at the stock line (m)"), 5.0, 9.0, GEO_A[0], 0.1, key="gD0" + sfx)
    Db = st.slider(T("Belly diameter (m)"), 7.5, 13.0, GEO_A[1], 0.1, key="gDb" + sfx)
    D1 = st.slider(T("Hearth diameter at the tuyeres (m)"), 6.5, 12.0, GEO_A[2], 0.1, key="gD1" + sfx)
    Ls = st.slider(T("Shaft height (m)"), 14.0, 24.0, GEO_A[3], 0.1, key="gLs" + sfx)
    Lb = st.slider(T("Belly height (m)"), 1.0, 4.0, round(GEO_A[4] - GEO_A[3], 2), 0.1, key="gLb" + sfx)
    Lo = st.slider(T("Bosh height (m)"), 2.0, 5.0, round(GEO_A[5] - GEO_A[4], 2), 0.1, key="gLo" + sfx)
    bad = D0 > Db or D1 > Db
    if bad:
        show(U.src(T("<b>Belly set to the largest diameter</b>: the belly must be at least as wide as the throat and the hearth.")))
        Db = max(Db, D0, D1)
    tail = GEO_A[6] - GEO_A[5]              # bosh bottom to tuyere level kept as in furnace A
    geo = (round(D0, 2), round(Db, 2), round(D1, 2), round(Ls, 2), round(Ls + Lb, 2), round(Ls + Lb + Lo, 2),
           round(Ls + Lb + Lo + tail, 2))
    scale = st.toggle(T("Blast grows with the hearth area"), value=True, key="gsc" + sfx,
                      help=T("Blast volume and the whole charge × (hearth diameter / 9.0 m)², same coke per tonne as furnace A. "
                             "A larger hearth burns more coke, so it takes more blast. Switch off to keep the blast and "
                             "charge of furnace A."))
    f = (D1 / GEO_A[2]) ** 2 if scale else 1.0
    V, VA = geo_volume(geo), geo_volume(GEO_A)
    geo_key = (None if geo == GEO_A else geo + (round(f, 4),))
    show(geo_svg(geo))
    show(U.src(T("Volume stock line to tuyeres {v} m³ (furnace A {a} m³, dashed). Wall heat loss from the belly and "
                 "hearth diameters, Muchi (1967) Eq. (106). Not validated: the papers cover furnaces A and D only.",
                 v=f"{V:.0f}", a=f"{VA:.0f}")))
    return geo_key, f


# ================================================================================================ navigation
if "page" not in st.session_state:
    st.session_state["page"] = "Overview"
# Keep every input when the user moves between pages: Streamlit drops the state of widgets that are not drawn in a
# run, so the inputs of the page just left would fall back to their defaults. Re-assigning the stored values each
# run keeps them (Streamlit docs, "Widget behavior: interrupting the widget clean-up process").
for _k in list(st.session_state.keys()):
    if isinstance(_k, str) and _k not in ("page", "lang") and not _k.startswith(("$$", "FormSubmitter")):
        st.session_state[_k] = st.session_state[_k]
nav, note, lang = st.columns([5, 1.7, 0.75])
with lang:
    st.segmented_control("Language", ["EN", "中文"], default="EN", key="lang", label_visibility="collapsed")
SPLIT = True    # split screen on every page (the earlier "classic" layout is in the Git history, before v-split)
with nav:
    page = st.radio("Page", PAGES, key="page", horizontal=True, label_visibility="collapsed", format_func=T)
if st.session_state.get("lang") == "中文":
    st.html("<style>.big{line-height:1.08!important;letter-spacing:0!important}</style>")
with note:
    show(f'<div class="navnote">{T("BF kinetic model · Ferrous Metallurgy (I), USTB")}</div>')
# Presenter notes, hidden unless the address ends with ?notes=1 (panel) or ?notes=phone (whole sheet)
_notes = st.query_params.get("notes")
if _notes:
    import cheat as CH_
    if _notes == "phone":
        st.html(CH_.phone()); st.stop()
    st.html(CH_.overlay(page))

# ================================================================================================ Overview
if page == "Overview":
    d = stored_2d()["kuwabara_1366"]
    L, R_ = page_cols((1.05, 1.2), (1, 1.9))
    with L:
        stick()
        heading(T("A blast furnace,<br>rebuilt from<br>three papers"), 64 if SPLIT else 100)
        lede(T("A kinetic model of the iron blast furnace, written from Muchi (1967) and Yagi &amp; Muchi (1970a, 1970b), "
               "then extended to two dimensions and taught to an AI. Every number on these pages comes out of the same "
               "Python model."))
        b1, b2, _ = st.columns([1, 1.1, 1.2]) if not SPLIT else st.columns([1, 1, 0.01])
        b1.button(T("Run the 1D model"), type="primary", on_click=go_to, args=("1D run",))
        b2.button(T("Open the 2D furnace"), on_click=go_to, args=("2D furnace",))
        steps = [("1967", "Muchi", T("Basic kinetic model: indirect reduction, solution loss, heat balance")),
                 ("1970a", "Yagi &amp; Muchi", T("Silica reduction, water-gas shift, heat capacity from the composition")),
                 ("1970b", "Yagi &amp; Muchi", T("Pressure effect, new rate constants, productivity of the furnace")),
                 ("2D", "Kuwabara &amp; Muchi 1977, Yagi 1982", T("Layered ore and coke, six rings, gas flow through the layers")),
                 ("AI", T("Gaussian process"), T("The 2D furnace in milliseconds, trained on {n} runs", n=surrogate().m['n_train']))]
        show('<div style="margin-top:26px">' + "".join(
            f'<div class=tl><div class=y style="color:{C["hot"] if i >= 3 else C["txt"]}">{y}</div>'
            f'<div><div class=w>{w}</div><div class=cap style="font-size:13.5px">{t}</div></div></div>'
            for i, (y, w, t) in enumerate(steps)) + "</div>")
    with R_:
        if SPLIT:
            ov_lead, ov_cols = EX.split_overview(T, d)
            lead_text(ov_lead)
        cz0 = d["cz"][0][0]
        f0 = fine_field("kuwabara", 1366)
        show('<div style="display:flex;gap:38px;flex-wrap:wrap;margin:6px 0 4px">'
             + read(T("Top gas"), f"{d['Ttop_mix']:.0f} °C")
             + read(T("CO turned into CO₂"), f"{100 * d['eta']:.1f} %")
             + read(T("Ore softens at"), f"{cz0:.1f} m", T("below the stock line"), color=C["hot"]) + "</div>")
        if f0 is not None:
            h3 = A3.html(anim3d_data("kuwabara_1366", d, f0), U.css(), dict(
                pause=T("Pause"), play=T("Play"), colour=T("Gas colour"), co=T("CO used"), T=T("Temperature"),
                lT=T("Gas temperature"), lC=T("CO turned into CO₂"),
                inside=T("Inside"), bands=T("Colour bands"), layers=T("Layers"), bandsT=T("Gas temperature bands"),
                hint=T("Drag to turn, scroll to zoom. Furnace A: the 2D result turned around the axis, a quarter cut away. "
                       "The motion is added to the steady-state result.")), 860)
            if hasattr(st, "iframe"):
                st.iframe(h3, height=866)
            else:
                components.html(h3, height=866)
        else:
            g = U.Geo(d["z"], d["R"]); P = U.Place(g, 40, 10, 860)
            show_stage(860, 930, P.img(ring_pic(d, "T")))
        if SPLIT:
            read_cols(ov_cols, T("How to read the picture"))
            explain_box(lambda: EX.overview(T, d), "xpl0")
    if not SPLIT:
        explain_box(lambda: EX.overview(T, d), "xpl0")

# ================================================================================================ 1D run
elif page == "1D run":
    L, R_ = page_cols((1, 2.5))
    with L:
        lay = "split" if SPLIT else "classic"
        stick()
        heading(T("Run the<br>1D model"), 52 if SPLIT else 84)
        furnace = seg(T("Furnace (Muchi 1967)"), ["A", "D", "My"], "A", "f1",
                      fmt=lambda v: T("My furnace") if v == "My" else v)
        mix, level3, level2 = None, False, False
        geo, fgeo = None, 1.0
        if furnace == "My":
            show(U.src(T("A copy of furnace A with your own ferrous burden. <b>Not validated</b>: the papers only "
                         "cover furnaces A and D.")))
            geo, fgeo = geometry_panel("1")
            mix, level3, level2 = burden_panel("1")
        stage = seg(T("Kinetics stage"), ["1967", "1970a", "1970b"], "1970b", "s1") if furnace != "My" else "1970b"
        base = S.configure("A" if furnace == "My" else furnace, stage)
        sk = f"{furnace}{stage}"
        Tb = st.slider(T("Blast temperature (K)"), 1100.0, 1600.0, float(base.Tb), 10.0, format="%.0f", key="tb" + sk)
        isD = furnace == "D"
        show(U.src(T("Standard {v} K: Muchi (1967) Table 5.", v=f"{base.Tb:.0f}") if isD else
                   T("Standard {v} K; Yagi &amp; Muchi (1970b) studied {a}–{b} K, Fig. 6.", v=f"{base.Tb:.0f}", a="1366", b="1466")))
        Fb = st.slider(T("Blast volume (Nm³/min)"), float(round(base.Fb * 0.8)), float(round(base.Fb * 1.2)),
                       float(base.Fb), 10.0, format="%.0f", key="fb" + sk)
        show(U.src(T("Standard {v} Nm³/min: Muchi (1967) Table 2.", v=f"{base.Fb:.0f}") if isD else
                   T("Standard {v} Nm³/min: Muchi (1967) Tables 2–3.", v=f"{base.Fb:.0f}")))
        o2 = st.slider(T("O₂ enrichment (%)"), 0.0, 5.0, float(base.o2_enrich * 100), 0.25, key="o2" + sk) / 100
        show(U.src(T("Oxygen enrichment studied up to 10 % in Yagi &amp; Muchi (1970b), Fig. 9.")))
        hum = st.slider(T("Blast moisture (g/Nm³)"), 0.0, 60.0, float(base.humidity), 0.5, format="%.1f", key="hu" + sk)
        show(U.src(T("Standard {v} g/Nm³: Muchi (1967) Table 1.", v=f"{base.humidity:.1f}") if isD else
                   T("Standard {v} g/Nm³: Muchi (1967) Table 3.", v=f"{base.humidity:.1f}")))
        flame = st.toggle(T("Tuyere gas from the flame temperature (Muchi Eq. 92)"), value=True,
                          help=T("Needed so that blast temperature, oxygen and steam act through the raceway."))
        mode = (seg(T("Mode"), ["Plant", "Productivity"], "Plant", "m1", fmt=T) if stage == "1970b" else "Plant")
        Fb_run = round(Fb * fgeo, 1)
        if abs(fgeo - 1.0) > 1e-9:
            show(U.src(T("Blast used with this hearth: {v} Nm³/min.", v=f"{Fb_run:.0f}")))
        key = (furnace, stage, Tb, Fb_run, o2, hum, flame, "productivity" if mode == "Productivity" else "plant",
               tuple(sorted(mix.items())) if mix else None, level3, level2) + ((geo,) if geo else ())
        go_btn = st.button(T("Run 1D model"), type="primary")
        show('<div class=cap>' + T("Plant mode: 10–30 s. Productivity mode (production rate and carbon ratio solved "
                                   "until the ore is 99 % reduced at the tuyeres): 2–5 min.") + '</div>')
        sheet = st.empty()
    with R_:
        if go_btn or "r1" not in st.session_state:
            with st.spinner(T("Solving the 1D model…")):
                st.session_state["r1"] = (key, run_1d(*key))
        k_, r1 = st.session_state["r1"]
        if k_ != key:
            st.info(T("Inputs changed. Press **Run 1D model** to compute them; the profiles below are the last run."))
        tg = r1["top"]; H = r1["H"]
        bal = r1.get("bal") or {}
        fu_lab = T("My furnace") if k_[0] == "My" else f'{T("Furnace")} {k_[0]}'
        if bal:
            cgap, ogap = bal["C"]["gap_pct"], bal["O"]["gap_pct"]
            sheet.markdown(U.ticket(T("Run sheet · 1D, {f}", f=fu_lab),
                                    f'{T("stage")} {k_[1]} · {T("Productivity") if r1["prod"] else T("Plant")} · '
                                    f'{T("blast")} {k_[2]:.0f} K', [
                (T("Solver steps"), f'{r1["iters"]}', None),
                (T("Residual"), f'{r1["res"]:.5f}', r1["converged"]),
                (T("Ore reduced at the tuyeres"), f'f<sub>s</sub> {r1["fs"][-1]:.3f}', r1["fs"][-1] >= 0.95),
                (T("Carbon in − out"), f"{cgap:+.2f} %", abs(cgap) < 1),
                (T("Oxygen in − out"), f"{ogap:+.2f} %", abs(ogap) < 1),
                (T("Solved in"), f'{r1["secs"]:.0f} s' if r1.get("secs") else "–", None)]).replace("\n", " "),
                unsafe_allow_html=True)
        g = U.Geo(r1["zg"], r1["Dg"] / 2)
        P = U.Place(g, 44, 150, 700)
        eta = tg["CO2"] / (tg["CO"] + tg["CO2"])
        rd = [read(T("Top gas"), f"{tg['T'] - 273.15:.0f} °C", small=True),
              read(T("CO / CO₂ at the top"), f"{tg['CO']:.3f} / {tg['CO2']:.3f}", small=True),
              read("η<sub>CO</sub>", f"{eta:.3f}", small=True),
              read(T("Ore reduced at tuyeres"), f"{100 * r1['fs'][-1]:.1f} %", small=True)]
        if r1["prod"]:
            rd += [read(T("Production rate"), f"{r1['Wp']:.1f} t/h", small=True),
                   read(T("Carbon ratio"), f"{r1['Cr']:.0f} kg C/t", small=True)]
        top_row = at(0, 0, '<div style="display:flex;gap:34px;flex-wrap:wrap;width:880px">' + "".join(rd) + "</div>")
        depth = "".join(at(0, P.y(zz) - 8, f'<div class=cap style="width:36px;text-align:right">{zz:.0f} m</div>')
                        for zz in np.arange(0, H + 0.01, 5))
        z = r1["z"]; Hpx = P.y(H) - P.y(0)
        show_z = st.toggle(T("Mark the zones on the charts"), value=True, key="zones1")
        ZN = EX.zones_1d(r1) if show_z else {}
        ZCOL = {"reserve": "#7fc48d", "lime": "#9db4c8", "loss": "#e06a2a", "cohesive": "#ff5a4a"}
        ZTAG = {"reserve": "①", "lime": "②", "loss": "③", "cohesive": "④"}
        bands = [(a, b, ZCOL[k], ZTAG[k]) for k, (a, b) in ZN.items()]
        charts = (U.depth_chart(165, Hpx, H, z, [(r1["T"] - 273.15, C["glow"], 2.5, False),
                                                 (r1["t"] - 273.15, C["txt"], 1.6, True)], (0, 2200),
                                T("Temperature, °C"), [(T("gas"), C["glow"], 3, False), (T("solid"), C["txt"], 2, True)],
                                bands=bands)
                  + U.depth_chart(165, Hpx, H, z, [(r1["fs"], C["silver"], 2.5, False), (r1["fl"], C["cool"], 1.6, True)],
                                  (0, 1), T("Reduction"), [(T("ore"), C["silver"], 3, False), (T("limestone"), C["cool"], 2, True)],
                                  bands=bands, marks=False)
                  + U.depth_chart(165, Hpx, H, z, [(r1["x"], C["hot"], 2.5, False), (r1["y"], C["glow"], 1.8, True),
                                                   (r1["w"], C["cool"], 1.6, False)], (0, 0.45), T("Gas composition"),
                                  [("CO", C["hot"], 3, False), ("CO₂", C["glow"], 2, True), ("H₂", C["cool"], 2, False)],
                                  bands=bands, marks=False))
        ZTXT = {"reserve": T("thermal reserve zone: gas ≈ solid, little reaction"),
                "lime": T("limestone decomposes"),
                "loss": T("solution loss starts: C + CO₂ → 2CO"),
                "cohesive": T("cohesive zone: ore softens (1200 °C) and melts (1400 °C)")}
        zleg = "".join(f'<div style="margin:2px 0"><b style="color:{ZCOL[k]}">{ZTAG[k]}</b> '
                       f'{(f"{a:.1f}–{b:.1f} m" if b is not None else T("from {a} m", a=f"{a:.1f}"))} · {ZTXT[k]}</div>'
                       for k, (a, b) in ZN.items())
        inner = (top_row + depth + P.img(pic_column(r1["zg"], r1["Dg"], z, r1["T"] - 273.15))
                 + band_label_html(P, z, r1["T"] - 273.15) + tuyere_marks(P, g, H)
                 + at(P.l - 40, P.y(g.Z1) + 58, U.bands_key(300, T("Gas temperature bands")))
                 + at(P.l + P.w + 26, P.y(0) - 46, f'<div style="display:flex;gap:22px">{charts}</div>')
                 + (at(P.l + P.w + 26, P.y(g.Z1) + 58, f'<div class=cap style="font-size:13px;line-height:1.45">{zleg}</div>', 540)
                    if zleg else "")
                 + at(P.l, P.y(g.Z1) + 30, '<div class=cap>' + T("{f}, stage {s}, {c} · colour: gas temperature · the model ends at the tuyeres, the hearth below is not modelled",
                      f=fu_lab, s=k_[1], c=T("converged") if r1["converged"] else T("NOT converged")) + '</div>'))
        if lay == "split":
            summ, rows_ = EX.split_1d(T, r1)
            lead_text(summ)
        show(U.stage(880, P.y(g.Z1) + max(66 + 21 * len(ZN), 140), inner))
        if lay == "split":
            read_cols([(t_, k_c, x_, f_) for (t_, k_c), (x_, f_) in zip(
                [(T("Temperature, °C"), "glow"), (T("Reduction"), "silver"), (T("Gas composition"), "hot")], rows_)],
                T("How to read the three charts"))

        df = pd.DataFrame({k: r1[k] for k in ("z", "T", "t", "fs", "fl", "x", "y", "w", "v", "p", "rho_b")})
        for k_r, v_r in r1["R"].items():
            df[k_r] = v_r
        st.download_button(T("Download the profiles (CSV)"), csv_bytes(df), "profiles_1d.csv", "text/csv")
        sec(T("The furnace in five zones"),
            T("A guide from the stock line to the tuyeres. The numbers match the zones marked on the charts above."))
        show(EX.guide_cards(T, r1))
        sec(T("What is inside each zone"),
            T("The iron of the burden by phase (from the reduction degree f<sub>s</sub>, in the stage order of Muchi 1967, "
              "Eqs. 14–18) and the gas, from the stock line to the tuyeres. Dashed lines: the zones ①–④ above."))
        show(zone_composition(r1))
        show('<div class=cap style="font-size:14px;line-height:1.6;max-width:1100px;margin:12px 0 26px">' + T(
            "How to read it: the ore enters as hematite and loses its oxygen in steps, hematite → magnetite → wustite → "
            "iron. Near the top hematite turns into magnetite quickly. In the thermal reserve zone the burden stays mostly "
            "magnetite and wustite: the temperature is flat and the CO/CO₂ of the gas is close to the wustite equilibrium, so "
            "the gas cannot reduce much further. Below it the furnace gets hotter, solution loss (C + CO₂ → 2CO) makes the gas "
            "rich in CO again and wustite turns into iron fast; near the tuyeres CO₂ is almost zero. N₂ from the blast only "
            "passes through. Each phase holds a fixed oxygen per iron atom (1.5, 1.33, 1, 0), so the shares follow from "
            "f<sub>s</sub>; coke and limestone are not drawn, and in a real particle several phases sit side by side "
            "(shell and core), so this is the average.") + '</div>')
        sec(T("One ore particle on its way down"),
            T("The unreacted shrinking-core model behind R1 (Muchi 1967): grey is the reduced shell, rust the core that "
              "still holds its oxygen. Press Play or drag the slider; every number comes from this run."))
        hp = PA.html(r1, U.css(), dict(
            stock=T("stock line"), tuy=T("tuyeres"), core=T("core"), liquid=T("liquid iron"),
            depth=T("Depth"), temp=T("Particle temperature"), fs=T("Oxygen removed, f_s"), co=T("CO in the gas around it"),
            pause=T("Pause"), play=T("Play"), mini=T("Small furnace with a dot at the particle depth"),
            big=T("Ore particle with its unreduced core"),
            legend=T("Core radius = (1 − f_s)^(1/3) of the particle radius. Yellow arrows: CO diffusing in through the "
                     "iron shell, which slows the reaction as it thickens."),
            s1="Fe₂O₃ → Fe₃O₄", d1=T("The easy first step: hematite loses a ninth of its oxygen even at low temperature."),
            s2="Fe₃O₄ → FeO", d2a=T("Thermal reserve zone: warm but not hot enough, so the core hardly shrinks."),
            d2b=T("The furnace gets hot: the reaction front starts to move inward."),
            s3="FeO → Fe", d3a=T("The iron shell grows. CO must diffuse through it, so the shell slows the reaction."),
            d3b=T("Cohesive zone: the particle softens while the core shrinks fast."),
            s4=T("Melted"), d4=T("Above 1400 °C the ore has melted; the last FeO reacts with coke and liquid iron drips "
                                  "to the hearth.")), 440)
        if hasattr(st, "iframe"):
            st.iframe(hp, height=530)
        else:
            components.html(hp, height=530)
        explain_box(lambda: EX.run1d(T, r1, f'{fu_lab}, {k_[1]}, {T("Productivity") if r1["prod"] else T("Plant")}'), "xpl1")
    # ---------------- reaction rates and results table
    with (R_ if SPLIT else st.container()):
        a, b = st.columns([1.45, 1], gap="large") if not SPLIT else (st.container(), st.container())
        with a:
            sec(T("Reaction rates"), T("Where each reaction happens, on the same depth scale as the furnace. Rates per m³ of bed."))
            RR = r1["R"]; Hc = 520
            lab = {"R1": "R1 FeO<sub>x</sub> + CO", "R5": "R5 FeO<sub>x</sub> + H₂", "R3": "R3 FeO(l) + C",
                   "R2": "R2 C + CO₂", "R4": "R4 CaCO₃", "R6": "R6 C + H₂O", "R8": "R8 SiO₂ + 2C"}
            col = {"R1": C["hot"], "R5": C["cool"], "R3": C["glow"], "R2": C["glow"], "R4": C["silver"], "R6": C["cool"],
                   "R8": C["hot"]}
            dsh = {"R1": False, "R5": False, "R3": True, "R2": False, "R4": True, "R6": False, "R8": True}
            groups = [(T("Reduction of the ore, kgmol/m³·h"), ["R1", "R5", "R3"]),
                      (T("Coke, limestone and silica, kgmol/m³·h"), ["R2", "R4", "R6", "R8"])]
            html = ""
            for title, ks in groups:
                ks = [k for k in ks if k in RR and np.any(np.abs(RR[k]) > 0)]
                vmax = max(float(np.max(RR[k])) for k in ks) * 1.05
                html += U.depth_chart(300, Hc, H, r1["z"], [(RR[k], col[k], 1.8 if dsh[k] else 2.2, dsh[k]) for k in ks],
                                      (0, vmax), title, [(lab[k], col[k], 2 if dsh[k] else 3, dsh[k]) for k in ks], leg_h=36)
            show(f'<div style="position:relative;height:{Hc + 100}px">{depth_labels(H, Hc, 64)}<div style="position:absolute;'
                 f'left:50px;top:0;display:flex;gap:40px">{html}</div></div>')
        with b:
            sec(T("Results"), f'{fu_lab}, {k_[1]}, {T("Productivity") if r1["prod"] else T("Plant")}')
            eta_h2 = tg["H2O"] / max(tg["H2"] + tg["H2O"], 1e-12)
            rows = [[T("Production rate W<sub>p</sub> (t/h)"), f"{r1['Wp']:.1f} ({T('computed') if r1['prod'] else T('plant value')})"],
                    [T("Carbon ratio C<sub>r</sub> (kg C/t)"), f"{r1['Cr']:.1f}"],
                    [T("Coke rate (kg/t pig)"), f"{r1['W_coke'] / r1['W_hm'] * 1000:.0f}"],
                    [T("Top gas temperature"), f"{tg['T']:.0f} K = {tg['T'] - 273.15:.0f} °C"],
                    [T("Top gas CO / CO₂ / H₂ / H₂O"), f"{tg['CO']:.4f} / {tg['CO2']:.4f} / {tg['H2']:.4f} / {tg['H2O']:.4f}"],
                    [T("CO utilisation η<sub>CO</sub>"), f"{eta:.4f}"], [T("H₂ utilisation η<sub>H2</sub>"), f"{eta_h2:.4f}"],
                    [T("Ore reduction at the tuyeres f<sub>s</sub>"), f"{r1['fs'][-1]:.4f}"],
                    [T("Limestone decomposed at the tuyeres f<sub>l</sub>"), f"{r1['fl'][-1]:.3f}"],
                    [T("Gas pressure, tuyere / top (×10⁴ kg/m²)"), f"{r1['p'][-1] / 1e4:.3f} / {r1['p'][0] / 1e4:.3f}"],
                    [T("Flame temperature"), f"{r1['T_flame']:.0f} K"], [T("Tuyere gas temperature T<sub>m</sub>"), f"{r1['T_m']:.0f} K"],
                    [T("Wall coefficient U (kcal/m²·h·K)"), f"{r1['U']:.2f}"]]
            if r1.get("Si") is not None:
                rows.append([T("Si in pig iron (wt%)"), f"{r1['Si']:.3f}"])
            if r1.get("mix"):
                mi = r1["mix"]
                rows += [[T("My furnace: ore charged (t/h)"), f"{mi['W_ore'] / 1000:.1f} ({T('furnace A')} 230.6)"],
                         [T("My furnace: limestone (t/h)"), f"{mi['W_lime'] / 1000:.2f} ({T('furnace A')} 11.23)"],
                         [T("My furnace: slag (t/h)"), f"{mi['Ws'] / 1000:.1f} ({T('furnace A')} 49.0)"],
                         [T("My furnace: melting temperature"), f"{r1['T_melt'] - 273.15:.0f} °C"]]
            show(U.table([T("Quantity"), T("Value")], rows))
        if k_[0] != "My" and k_[1] == "1967" and abs(k_[2] - S.configure(k_[0], "1967").Tb) < 1e-6:
            with st.expander(T("Compare with Muchi (1967) Fig. 6 / Fig. 7")):
                from bfkin import muchi_validation as MV
                fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
                MV.draw_overlay(ax, run_muchi_1967(k_[0]), k_[0])
                st.pyplot(fig)

# ================================================================================================ 2D furnace
elif page == "2D furnace":
    runs = stored_2d()
    L, R_ = page_cols((1, 2.3))
    with L:
        stick()
        heading(T("Inside<br>furnace A"), 56 if SPLIT else 96)
        lede(T("Computed ring by ring through layered ore and coke. The burden comes down and the gas goes up; "
               "dashed lines mark where the ore softens and where it melts."))
        src = seg(T("Case"), ["Stored run", "New case", "My furnace"], "Stored run", "src2", fmt=T)
        d = None; f = None; tag = None
        if src == "Stored run":
            bk = seg(T("Burden distribution"), list(BURDEN_SHORT), "kuwabara", "bk2", fmt=lambda k: T(BURDEN_SHORT[k]))
            show(U.src(T("Layers after Kuwabara &amp; Muchi (1977): {n}.", n=T(BURDEN_NOTE[bk]))))
            tb = seg(T("Blast temperature"), [1266, 1366, 1466], 1366, "tb2", fmt=lambda v: f"{v} K")
            show(U.src(T("Yagi &amp; Muchi (1970b) Fig. 6 studied 1366–1466 K; 1266 K lies below that range. Stored runs open at once.")))
            d = runs[f"{bk}_{tb}"]; label = T("{b}, blast {t} K", b=T(BURDEN_SHORT[bk]), t=tb)
            f = fine_field(bk, tb); tag = f"{bk}_{tb}"
        else:
            mix, level3, level2 = (None, False, False)
            if src == "My furnace":
                show(U.src(T("Furnace A with your own ferrous burden. <b>Not validated</b>: the papers only cover "
                             "furnaces A and D.")))
                mix, level3, level2 = burden_panel("2")
            a_ = st.slider(T("Ore angle of repose (deg, coke 25°)"), 21.5, 33.0, 28.0, 0.5,
                           help=T("Larger than 25°: coke-rich centre; smaller: coke-rich wall"))
            show(U.src(T("Kuwabara &amp; Muchi (1977) use 25° (coke) and 28° (ore).")))
            tbx = st.slider(T("Blast temperature (K)"), 1266, 1466, 1366, 10)
            fb = st.slider(T("Blast volume (Nm³/min)"), 2500, 3400, 2942, 20)
            o2x = st.slider(T("O₂ enrichment (%)"), 0.0, 4.0, 0.0, 0.2)
            mkey = tuple(sorted(mix.items())) if mix else None
            if st.button(T("Run 2D model"), type="primary"):
                with st.status(T("Solving the 2D model: 6 rings × 81 levels, layer-resolved gas flow…"), expanded=True) as s_:
                    st.session_state["r2"] = run_2d_live(a_, tbx, fb, o2x / 100, mkey, level3, level2)
                    st.session_state["r2_label"] = (f"ore {a_:.1f}°, blast {tbx} K, {fb} Nm³/min, O₂ {o2x:.1f} %"
                                                    + (f", {T('My furnace')}" if mix else ""))
                    s_.update(label=T("2D case computed"), state="complete", expanded=False)
            show(f'<div class=cap>{T("About 2 minutes.")}</div>')
            d = st.session_state.get("r2"); label = st.session_state.get("r2_label", "")
            if d is None:
                st.info(T("Set the conditions and press **Run 2D model**."))
            else:
                f = d["_fine"]; tag = "live" + label
        if d is not None:
            opts = ["move", "bands"] + list(U.FIELDS)
            cur = st.session_state.get("fld2", "bands")
            thumbs = "".join(
                f'<div style="width:56px;text-align:center"><div style="padding:3px;border:1.5px solid '
                f'{C["glow"] if k == cur else C["rule"]};border-radius:3px">'
                f'<img src="data:image/png;base64,{(pic_fine(tag, f, np.asarray(d["z"]), np.asarray(d["R"]))["layers_plain"] if k == "move" else (band_pic(d, 12) if k == "bands" else ring_pic(d, k, 12)))}" '
                f'style="height:100px;width:48px;object-fit:cover;display:block;margin:auto"></div></div>' for k in opts if (k != "move" or f is not None))
            show(f'<div class=cap style="margin:18px 0 8px">{T("Show inside the furnace")}</div>'
                 f'<div style="display:flex;gap:8px">{thumbs}</div>')
            field = seg(T("Field"), opts if f is not None else ["bands"] + list(U.FIELDS), "bands", "fld2",
                        fmt=lambda k: T("Moving") if k == "move" else (T("Colour bands") if k == "bands" else T(U.FIELDS[k][1])),
                        visible=False)
            lay = st.segmented_control(T("Draw on top"), ["cz", "sizes", "iso"], default=["cz"], key="ov2",
                                       selection_mode="multi",
                                       format_func=lambda k: {"cz": T("Cohesive zone"), "sizes": T("Sizes"),
                                                              "iso": T("Isotherms")}[k]) or []
            fs_end = np.asarray(d.get("fs_end", [r[-1] for r in d["fs"]]), float)
            fs_note = ('<div style="margin-top:22px"></div>' + U.src(T("f<sub>s</sub> above 1 in a ring: the last cell (0.32 m, molten FeO + C) over-reduces on the "
                                "81-level grid; the 1D model on the same grid does it too (1.011). Up to about 1 % of the ore "
                                "oxygen.")) if fs_end.max() > 1.0005 else "")
            show(U.ticket(T("Run sheet · 2D, furnace A"), label, [
                (T("Rings × levels"), f'{len(d["xe"]) - 1} × {len(d["z"])}', None),
                (T("Residual"), f'{d["res"]:.5f}', bool(d["conv"])),
                (T("Ore reduced at the tuyeres"), f"f<sub>s</sub> {fs_end.min():.3f}–{fs_end.max():.3f}", None),
                (T("Cohesive zone top, centre / wall"), f'{d["cz"][0][0]:.1f} / {d["cz"][-1][0]:.1f} m', None)]
                + ([(T("Solved in"), f'{d["secs"]:.0f} s', None)] if d.get("secs") else [])) + fs_note)
    if d is not None:
        with R_:
            if SPLIT:
                s2_lead, s2_cols = EX.split_2d(T, d, label)
                lead_text(s2_lead)
            g = U.Geo(d["z"], d["R"]); P = U.Place(g, 110, 190, 740)
            Tt = np.asarray(d["Ttop"]); xe = np.asarray(d["xe"]); xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
            RT = g.r(0); lo_, hi_ = min(Tt.min(), d["Ttop1d"]) - 15, max(Tt.max(), d["Ttop1d"]) + 15
            b0, b1 = 52, 140
            ty = lambda Tv: b1 - (Tv - lo_) / (hi_ - lo_) * (b1 - b0)
            pts = ([(P.cx - r * RT * P.k, ty(Tv)) for r, Tv in zip(xm[::-1], Tt[::-1])]
                   + [(P.cx + r * RT * P.k, ty(Tv)) for r, Tv in zip(xm, Tt)])
            x0, x1 = P.cx - RT * P.k - 30, P.cx + RT * P.k + 30
            band = (f'<svg width="880" height="180" style="position:absolute;left:0;top:0;overflow:visible">'
                    f'<text x="{x0:.0f}" y="22" fill="{C["dim"]}" font-size="13">{T("Top gas across the throat, °C")}</text>'
                    f'<line x1="{x0:.0f}" x2="{x1:.0f}" y1="{ty(d["Ttop1d"]):.1f}" y2="{ty(d["Ttop1d"]):.1f}" '
                    f'stroke="{C["cool"]}" stroke-dasharray="6 4" />'
                    f'<text x="{x1 + 6:.0f}" y="{ty(d["Ttop1d"]) + 4:.1f}" fill="{C["cool"]}" font-size="12">{T("1D model")} '
                    f'{d["Ttop1d"]:.0f} °C</text>'
                    '<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts) +
                    f'" fill="none" stroke="{C["hot"]}" stroke-width="2.5" />'
                    + "".join(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.5" fill="{C["slag"]}" stroke="{C["hot"]}" '
                              f'stroke-width="2" />' for a, b in pts)
                    + f'<text x="{pts[5][0]:.1f}" y="{pts[5][1] - 10:.1f}" fill="{C["txt"]}" font-size="12" '
                      f'text-anchor="middle">{Tt[0]:.0f}</text>'
                    + f'<text x="{pts[0][0] - 9:.1f}" y="{pts[0][1] + 4:.1f}" fill="{C["txt"]}" font-size="12" '
                      f'text-anchor="end">{Tt[-1]:.0f}</text>'
                    + f'<text x="{P.cx:.0f}" y="{b1 + 20}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{T("centre")}</text>'
                    + f'<text x="{pts[0][0]:.0f}" y="{b1 + 20}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{T("wall")}</text>'
                    + f'<text x="{pts[-1][0]:.0f}" y="{b1 + 20}" fill="{C["dim"]}" font-size="11.5" text-anchor="middle">{T("wall")}</text>'
                    + "</svg>")
            cz0, cz5 = d["cz"][0][0], d["cz"][-1][0]
            dT = d["Ttop_mix"] - d["Ttop1d"]
            X = P.xr(0.2) + 130
            ovl = U.overlay(P, sizes=furnace_sizes(d) if "sizes" in lay else None,
                            cz=cz_lines(f) if ("cz" in lay and field == "move" and f is not None) else None,
                            iso=iso_lines(tag or label, d) if "iso" in lay else None)
            if field == "move":
                sw = lambda c, b="": f'<i style="display:inline-block;width:16px;height:10px;background:{c};{b}margin:0 6px 0 0;vertical-align:-1px"></i>'
                key_ = (f'<div class=cap style="width:430px;display:flex;gap:16px;flex-wrap:wrap">'
                        f'<span>{sw("linear-gradient(90deg,#5e2716,#94583a,#c4c9cc)")}{T("ore, by reduction")}</span>'
                        f'<span>{sw("#2a2320", "outline:1px solid #4a3f39;")}{T("coke")}</span>'
                        f'<span>{sw("linear-gradient(90deg,#4f6378,#fff3c4,#ffc75a)")}{T("gas, by temperature")}</span></div>')
            elif field == "bands":
                key_ = U.bands_key(430, T("Gas temperature bands"))
            else:
                key_ = U.colour_key(field, 300, T(U.FIELDS[field][0]))
            blab = band_label_html(P, d["z"], np.asarray(d["T"])[0]) if field == "bands" else ""
            inner = (band + ovl + blab + zones(P)
                     + tick(P.xr(0.2) + 60, P.y(0.2), 60)
                     + at(X, P.y(0.2) - 30, read(T("Top gas, mixed"), f"{d['Ttop_mix']:.0f} °C",
                                                 T("{d} °C cooler than the 1D model" if dT < 0 else "{d} °C hotter than the 1D model",
                                                   d=f"{abs(dT):.0f}")))
                     + at(P.xr(7) + 130, P.y(7), read(T("CO turned into CO₂"), f"{100 * d['eta']:.1f} %",
                                                      f"η<sub>CO</sub> {d['eta']:.3f} · {T('1D model')} {d['eta1d']:.3f}"))
                     + at(P.xr(14) + 130, P.y(14), read(T("Pressure drop, tuyere to top"), f"{d['dP'] * 9.80665 / 1000:.0f} kPa"))
                     + tick(P.xr(cz0) + 60, P.y(cz0), 60, C["hot"])
                     + at(P.xr(cz0) + 130, P.y(cz0) - 44, read(T("Ore starts to soften"), f"{cz0:.1f} m",
                                                                T("below the stock line at the centre, {w} m at the wall", w=f"{cz5:.1f}"),
                                                                color=C["hot"]), 360)
                     + at(P.l - 40, P.y(g.Z1) + 14, key_)
                     + at(P.l - 40, P.y(g.Z1) + {"move": 50, "bands": 104}.get(field, 76), f'<div class=cap>{label}</div>', 560))
            if field == "move":
                show_stage(880, P.y(g.Z1) + 96, inner, moving(P, anim_data(tag, d, f), "fz2", (P.l + 420, P.y(g.Z1) + 12)))
            else:
                pic_ = band_pic(d) if field == "bands" else ring_pic(d, field, contours="cz" in lay)
                show_stage(880, P.y(g.Z1) + (124 if field == "bands" else 96), P.img(pic_) + inner)
        # ---------------- ring by ring
        with (R_ if SPLIT else st.container()):
            if SPLIT:
                read_cols(s2_cols, T("How to read the picture"))
                explain_box(lambda: EX.furnace2d(T, d, label), "xpl2")
            sec(T("Ring by ring"), T("Ring 1 is the centre, ring 6 the wall. Equal-area rings; the burden, voidage and gas "
                                     "share come out of the 2D model."))
            a, b = st.columns([1.35, 1], gap="large") if not SPLIT else (st.container(), st.container())
            with a:
                rows = [[f"{j + 1}" + (T(" centre") if j == 0 else T(" wall") if j == 5 else ""),
                         f"{xe[j]:.2f}–{xe[j + 1]:.2f}", f"{d['Xc'][j]:.3f}",
                         f"{1000 * d['dp'][j]:.1f}" if d['dp'][j] < 1 else f"{d['dp'][j]:.1f}",
                         f"{d['eps'][j]:.3f}", f"{100 * d['share_top'][j]:.1f} %", f"{d['Ttop'][j]:.0f} °C", f"{d['cz'][j][0]:.1f} m"]
                        for j in range(6)]
                show(U.table([T("Ring"), "r/R", T("Coke fraction"), "d<sub>p</sub> (mm)", T("Voidage"), T("Gas share at top"),
                              T("Top gas"), T("Cohesive zone top")], rows))
                fr = [dict(ring=j + 1, z=zz, gas_T=d["T"][j][i], solid_t=d["t"][j][i], fs=d["fs"][j][i], eta=d["co"][j][i])
                      for j in range(6) for i, zz in enumerate(d["z"])]
                st.download_button(T("Download the 2D fields (CSV)"), csv_bytes(pd.DataFrame(fr)), "fields_2d.csv", "text/csv")
            with b:
                zz = np.asarray(d["z"]); t = np.asarray(d["t"])
                svg, X_, Y_ = U.line_chart(520, 330, [(d["t1d"], -zz, C["cool"], 1.8, True), (t[0], -zz, C["glow"], 2.6, False),
                                                      (t[-1], -zz, C["hot"], 1.8, False)],
                                           xr=(0, 1600), yr=(-25.25, 0), xlab=T("Solid temperature, °C"), ylab=T("Depth, m"),
                                           yticks=[-25, -20, -15, -10, -5, 0])
                for v in (25, 20, 15, 10, 5, 0):
                    svg = svg.replace(f'>-{v}<', f'>{v}<')
                show(f'<div style="font-weight:600;margin-bottom:4px">{T("Solid temperature, 2D against 1D")}</div>'
                     f'<div class=cap style="margin-bottom:8px">{U.legend([(T("centre ring"), C["glow"], 3, False), (T("wall ring"), C["hot"], 2, False), (T("1D model"), C["cool"], 2, True)])}</div>'
                     + svg)
    if d is not None:
        if not SPLIT:
            explain_box(lambda: EX.furnace2d(T, d, label), "xpl2")

# ================================================================================================ Gas flow
elif page == "Gas flow":
    runs = stored_2d()
    L, R_ = page_cols((1, 2.3))
    with L:
        stick()
        heading(T("Where<br>the gas<br>goes"), 56 if SPLIT else 88)
        lede(T("Every cell is ore or coke. The gas takes the easy way through the coke, and through the coke slits in "
               "the cohesive zone, where softened ore lets little through."))
        opts = list(BURDEN_SHORT) + (["live"] if st.session_state.get("r2") is not None else [])
        ch = st.radio(T("Case (blast 1366 K unless computed)"), opts, key="bk4",
                      format_func=lambda k: T("Last computed 2D run") if k == "live" else f"{T(BURDEN_SHORT[k])} ({T(BURDEN_NOTE[k])})")
        show(U.src(T("Layer angles after Kuwabara &amp; Muchi (1977); gas flow by the vector Ergun equation of Yagi (1982).")))
        gmode = seg(T("Gas paths"), ["still", "moving"], "moving", "gm4", fmt=lambda k: T("Still") if k == "still" else T("Moving"))
        if gmode == "moving":
            show(U.src(T("Tracers follow the computed mass flux; speed ∝ G·T/p. Slowed down so they can be followed.")))
        show('<div style="margin-top:18px">' + "".join(
            f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px"><i style="width:22px;height:12px;'
            f'background:{c};display:inline-block"></i><span style="font-size:13.5px">{n}</span></div>'
            for c, n in [("#8a3d1f", T("Ore layer (sinter)")), ("#2b2523", T("Coke layer")), ("#6b5a50", T("Dripping zone")),
                         (C["hot"], T("Softened ore, cohesive zone")), (C["pale"], T("Gas path"))]) + "</div>")
    with R_:
        if ch == "live":
            dref = st.session_state["r2"]; f = dref["_fine"]; tag = "live" + st.session_state.get("r2_label", "")
        else:
            dref = runs[f"{ch}_1366"]; f = fine_field(ch, 1366); tag = ch
        with st.spinner(T("Drawing the layers…")):
            pf = pic_fine(tag, f, np.asarray(dref["z"]), np.asarray(dref["R"]))
        if SPLIT:
            gf_lead, gf_cols = EX.split_gas(T, dref, f, pf)
            lead_text(gf_lead)
        g = U.Geo(dref["z"], dref["R"])
        PL = U.Place(g, 96, 10, 850)
        PU = U.Place(g, 510, 300, 440); PP = U.Place(g, PU.l + PU.w + 36, 300, 440)
        inner = (zones(PL, "l") + PU.img(pf["speed"], glow=False)
                 + PP.img(pf["pressure"], glow=False)
                 + at(510, 40, f'<div style="font-weight:600;font-size:16px;margin-bottom:6px">{T("Fine grid 0.10 m × 0.05 m")}</div>'
                      f'<div class=cap style="font-size:13.5px">' + T("Vector Ergun equation through the individual layers "
                      "(Yagi 1982), coupled with the ring kinetics. Layer voidage from the particle size, scaled so the "
                      "layers in series match the 1D bed resistance.") + '</div>', 370)
                 + at(510, 190, read(T("Pressure drop"), f"{dref['dP'] * 9.80665 / 1000:.0f} kPa", T("tuyere to top, ring model"), small=True))
                 + at(PU.l, PU.y(g.Z1) + 12, read(T("Gas speed"), f"≤ {pf['umax']:.1f} m/s", T("98th percentile · light = fast"), small=True), PU.w + 20)
                 + at(PP.l, PP.y(g.Z1) + 12, read(T("Gas pressure"), f"{pf['pmax']:.0f} → {pf['pmin']:.0f}",
                                                  T("kPa abs, bottom to top · light = high"), small=True), PP.w + 60))
        if gmode == "moving":
            show_stage(880, 880, inner, moving(PL, anim_data(tag + "_gas", dref, f, False, 650), "gf4",
                                               (PL.l + PL.w + 6, PL.y(g.Z1) - 36), glow=False),
                       under=PL.img(pf["layers_plain"], glow=False))
        else:
            show_stage(880, 880, PL.img(pf["layers"], glow=False) + inner)
        if SPLIT:
            read_cols(gf_cols, T("How to read the three pictures"))
            explain_box(lambda: EX.gasflow(T, dref, f), "xpl3")
    if not SPLIT:
        explain_box(lambda: EX.gasflow(T, dref, f), "xpl3")

# ================================================================================================ AI surrogate
elif page == "AI surrogate":
    sg = surrogate(); e = sg.m["test_errors"]; tmpl = stored_2d()["kuwabara_1366"]
    L, R_ = page_cols((1, 2.3))
    with L:
        stick()
        heading(T("Ask the<br>AI furnace"), 56 if SPLIT else 88)
        lede(T("A Gaussian-process model trained on {n} runs of the 2D model. Move a slider and the whole furnace answers "
               "in milliseconds, inside the trained range.", n=sg.m['n_train']))
        rg = {i[0]: (i[2], i[3]) for i in SG.INPUTS}
        a_ = st.slider(T("Ore angle of repose (deg, coke 25°)"), 21.5, 33.0, 28.0, 0.25)
        show(U.src(T("Trained {a}–{b}°.", a=f"{rg['alpha_ore'][0]:g}", b=f"{rg['alpha_ore'][1]:g}")))
        tbx = st.slider(T("Blast temperature (K)"), 1266, 1466, 1366, 5)
        show(U.src(T("Trained {a}–{b} K.", a=f"{rg['Tb'][0]:.0f}", b=f"{rg['Tb'][1]:.0f}")))
        fb = st.slider(T("Blast volume (Nm³/min)"), 2500, 3400, 2942, 10)
        show(U.src(T("Trained {a}–{b} Nm³/min.", a=f"{rg['Fb'][0]:.0f}", b=f"{rg['Fb'][1]:.0f}")))
        o2x = st.slider(T("O₂ enrichment (%)"), 0.0, 4.0, 0.0, 0.1)
        show(U.src(T("Trained {a}–{b} %. Outside the trained box the AI is not reliable.", a=f"{100 * rg['o2'][0]:g}", b=f"{100 * rg['o2'][1]:g}")))
        field = seg(T("Show inside the furnace"), ["bands"] + list(U.FIELDS), "bands", "fld5",
                    fmt=lambda k: T("Colour bands") if k == "bands" else T(U.FIELDS[k][1]))
        show('<div class=cap style="margin-top:10px">' + T(
            "Mean error on 10 unseen 2D runs: top gas ±{a} °C, η<sub>CO</sub> ±{b}, cohesive zone ±{c} m, ΔP ±{d} kPa.",
            a=f'{e["Ttop_mix"]["mae"]:.1f}', b=f'{e["eta"]["mae"]:.4f}', c=f'{e["cz0"]["mae"]:.1f}', d=f'{e["dP"]["mae"]:.1f}') + '</div>')
    p = sg.predict([a_, tbx, fb, o2x / 100])
    dd = dict(z=tmpl["z"], R=tmpl["R"], xe=tmpl["xe"], T=p["T"], t=p["t"], fs=p["fs"], co=p["co"])
    angles = np.linspace(21.5, 33.0, 47)
    Q = [sg.predict([aa, tbx, fb, o2x / 100]) for aa in angles]
    eta_s = np.array([q["eta"] for q in Q]); dP_s = np.array([q["dP"] for q in Q])
    best = float(angles[int(np.argmax(eta_s))])
    with R_:
        if SPLIT:
            ai_lead, ai_cols = EX.split_ai(T, p, a_, best, eta_s, dP_s, angles, e, sg.m["n_train"])
            lead_text(ai_lead)
        g = U.Geo(tmpl["z"], tmpl["R"]); P = U.Place(g, 30, 10, 800)
        c1, X1, Y1 = U.line_chart(420, 250, [(angles, eta_s, C["hot"], 2.8, False)], xr=(21.5, 33),
                                  xlab=T("Ore angle of repose, deg (coke 25°)"), ylab="η CO")
        c1 = c1.replace("</svg>", f'<line x1="{X1(best):.1f}" x2="{X1(best):.1f}" y1="12" y2="{250 - 40}" '
                                  f'stroke="{C["txt"]}" stroke-dasharray="4 4" /><circle cx="{X1(best):.1f}" '
                                  f'cy="{Y1(eta_s.max()):.1f}" r="6" fill="{C["hot"]}" /><text x="{X1(best) + 10:.1f}" '
                                  f'y="24" fill="{C["txt"]}" font-size="13">{T("best")} {best:.1f}°</text>'
                                  f'<line x1="{X1(a_):.1f}" x2="{X1(a_):.1f}" y1="12" y2="{250 - 40}" stroke="{C["glow"]}" '
                                  f'stroke-width="1.5" /><text x="{X1(a_) - 6:.1f}" y="{250 - 48}" fill="{C["glow"]}" '
                                  f'font-size="12" text-anchor="end">{T("now")} {a_:.1f}°</text></svg>')
        c2, _, _ = U.line_chart(420, 160, [(angles, dP_s, C["cool"], 2.2, False)], xr=(21.5, 33), ylab="ΔP, kPa",
                                xticks=[])
        X = P.l + P.w + 100
        inner = (P.img(band_pic(dd) if field == "bands" else ring_pic(dd, field)) + zones(P)
                 + (band_label_html(P, dd["z"], np.asarray(dd["T"])[0]) if field == "bands" else "")
                 + at(X, 0, '<div style="display:flex;gap:30px">' + read(T("Top gas"), f"{p['Ttop_mix']:.0f} °C", small=True)
                      + read("η<sub>CO</sub>", f"{p['eta']:.3f}", small=True) + read("ΔP", f"{p['dP']:.0f} kPa", small=True)
                      + "</div>")
                 + at(X, 110, read(T("Ore softens at"), f"{p['cz0']:.1f} m", T("centre; {w} m at the wall", w=f"{p['cz5']:.1f}"),
                                   color=C["hot"], small=True))
                 + at(X, 230, f'<div style="font-weight:600;font-size:16px">{T("Best burden distribution for this blast")}</div>'
                      f'<div class=cap style="margin:4px 0 10px">{T("{n} ore angles checked by the AI. Confirm the best one with the 2D model.", n=len(angles))}'
                      f'</div>{c1}{c2}', 440)
                 + at(P.l - 40, P.y(g.Z1) + 10, U.bands_key(430, T("Gas temperature bands")) if field == "bands"
                      else U.colour_key(field, 300, T(U.FIELDS[field][0]))))
        show(U.stage(880, P.y(g.Z1) + 96, inner))
        if SPLIT:
            read_cols(ai_cols, T("How to read the answer"))
        b1, b2 = st.columns([1, 1.6])
        chk = b1.button(T("Check {a}° with the 2D model", a=f"{best:.1f}"), type="primary")
        chk_now = b2.button(T("Check the current case ({a}°) with the 2D model", a=f"{a_:.2f}"))
        if chk or chk_now:
            ang = best if chk else a_
            with st.status(T("Solving the 2D model at ore angle {a}° (about 3 min)…", a=f"{ang:.2f}"), expanded=True) as s_:
                r = run_2d_live(round(ang, 2), tbx, fb, o2x / 100)
                st.session_state["r2"] = r
                st.session_state["r2_label"] = f"ore {ang:.2f}°, blast {tbx} K, {fb} Nm³/min, O₂ {o2x:.1f} %"
                st.session_state["chk"] = (ang, sg.predict([ang, tbx, fb, o2x / 100]), r)
                s_.update(label=T("2D check done"), state="complete", expanded=False)
        if "chk" in st.session_state:
            ang, pa, r = st.session_state["chk"]
            rows = [[T("Top gas, mixed"), f"{pa['Ttop_mix']:.1f} °C", f"{r['Ttop_mix']:.1f} °C", f"{pa['Ttop_mix'] - r['Ttop_mix']:+.1f}"],
                    ["η<sub>CO</sub>", f"{pa['eta']:.4f}", f"{r['eta']:.4f}", f"{pa['eta'] - r['eta']:+.4f}"],
                    [T("Pressure drop"), f"{pa['dP']:.1f} kPa", f"{r['dP'] * 9.80665 / 1000:.1f} kPa", f"{pa['dP'] - r['dP'] * 9.80665 / 1000:+.1f}"],
                    [T("Cohesive zone top, centre"), f"{pa['cz0']:.2f} m", f"{r['cz'][0][0]:.2f} m", f"{pa['cz0'] - r['cz'][0][0]:+.2f}"],
                    [T("Cohesive zone top, wall"), f"{pa['cz5']:.2f} m", f"{r['cz'][-1][0]:.2f} m", f"{pa['cz5'] - r['cz'][-1][0]:+.2f}"]]
            show(f'<div class=sec style="font-size:30px">{T("AI against the 2D model at {a}°", a=f"{ang:.2f}")}</div>'
                 + U.table([T("Output"), T("AI surrogate "), T("2D model"), T("AI − 2D")], rows)
                 + f'<div class=cap style="margin-top:8px">{T("The 2D result is also on the pages 2D furnace (New case) and Gas flow (Last 2D run).")}</div>')
        if SPLIT:
            explain_box(lambda: EX.ai(T, p, a_, best, eta_s, dP_s, angles, e, sg.m["n_train"]), "xpl4")
    if not SPLIT:
        explain_box(lambda: EX.ai(T, p, a_, best, eta_s, dP_s, angles, e, sg.m["n_train"]), "xpl4")

# ================================================================================================ Validation
elif page == "Validation":
    L, R_ = page_cols((1,), (1, 3.2)) if SPLIT else (st.container(), None)
    with L:
        stick()
        heading(T("Model against<br>the papers"), 56 if SPLIT else 88)
        part = seg(T("Paper"), ["Muchi 1967", "Yagi & Muchi 1970a", "Three stages", "Yagi & Muchi 1970b", "More studies",
                                "Ferrous materials"],
                   "Yagi & Muchi 1970b", "vpart", fmt=T)
    with (R_ if SPLIT else st.container()):
        if part == "Ferrous materials":
            sec(T("One particle of pellet, sinter and lump ore against Heikkilä et al."),
                T("Reduction degree in the gas of their Table 2, 300 min at each temperature. Solid: this model "
                  "(particle.py: pellets with the rate of Muchi 1967, sinter with Usui et al. 1991, lump ore with the pellet "
                  "rate times a factor fitted to these lump curves). Dashed: Heikkilä et al., Fig. 3, read from the figure "
                  "(about ±1 % point)."))
            hk = heikkila_curves()
            cols_ = st.columns(4, gap="medium")
            colr = {"P": "#cfd3d6", "S": C["glow"], "L": C["cool"]}
            for col, T_ in zip(cols_, ("700", "800", "900", "1000")):
                ser = []
                for kk in "PSL":
                    ser.append((hk["tm"], hk["model"][T_][kk], colr[kk], 2.4, False))
                    ex = [(a, b) for a, b in zip(hk["t"], hk["exp"][T_][kk]) if b is not None]
                    ser.append(([a for a, _ in ex], [b for _, b in ex], colr[kk], 1.6, True))
                svg, _, _ = U.line_chart(300, 230, ser, xr=(0, 300), yr=(0, 100 if T_ == "1000" else 60 if T_ == "900" else 40),
                                         xlab=T("Time (min)"), ylab=T("Reduction degree (%)"), xticks=[0, 100, 200, 300])
                with col:
                    show(f'<div class=cap style="font-size:15px;color:{C["txt"]};margin-bottom:6px">{T_} °C</div>' + svg)
            show(U.legend([(T("Pellets"), colr["P"], 3, False), (T("Sinter"), colr["S"], 3, False), (T("Lump ore"), colr["L"], 3, False),
                           (T("Heikkilä et al., Fig. 3"), C["dim"], 2, True)]))
            rm = hk["rms"]
            show('<div class=cap style="font-size:14px;line-height:1.6;max-width:1100px;margin-top:10px">' + T(
                "Root-mean-square difference: pellets {p}, sinter {s} % points (no fitting; the papers' rates), lump ore {l} % "
                "points (fitted). The model has lump ore slowest at every temperature and sinter fastest at 800–900 °C, as in "
                "the experiments. At 700 °C the experiments have pellets ahead of sinter; the model puts sinter slightly "
                "ahead, so the order there is not reproduced. At 700–800 °C the model passes the wüstite plateau (≈ 30 %) that "
                "the experiments stop at: the gas is close to the magnetite / wüstite boundary and the smoothed equilibrium "
                "of the model lets it go on.", p=f"{rm['P']:.1f}", s=f"{rm['S']:.1f}", l=f"{rm['L']:.1f}") + '</div>')
        elif part == "More studies":
            sec(T("Pre-reduced burden, Yagi &amp; Muchi (1970b) Fig. 11"),
                T("Part of the ore charged already reduced (f<sub>s0</sub>). ξ<sub>p</sub>: rise of the production rate, "
                  "ζ<sub>c</sub>: coke saved, both in % of the standard case. Solid: this model (productivity mode); dashed: "
                  "the paper's Fig. 11, read from the figure. The model converged up to f<sub>s0</sub> = 0.4."))
            fr = repro("fs0"); F11 = PD.FIG11_1970B
            if fr:
                w0, c0 = fr[0]["Wp"], fr[0]["Cr"]
                mx = [r_["x"] for r_ in fr]
                xi = [100 * (r_["Wp"] / w0 - 1) for r_ in fr]; ze = [100 * (1 - r_["Cr"] / c0) for r_ in fr]
                svg, _, _ = U.line_chart(560, 280, [(mx, xi, C["hot"], 2.6, False), (F11["fs0"], F11["xi_p"], C["hot"], 1.6, True),
                                                    (mx, ze, C["cool"], 2.6, False), (F11["fs0"], F11["zeta_c"], C["cool"], 1.6, True)],
                                         xr=(0, 1), yr=(0, 75), xlab=T("Pre-reduction fs0 of the charged ore"), ylab="%", dots=True)
                show(svg + U.legend([(T("ξp, production rate"), C["hot"], 3, False), (T("ζc, coke saved"), C["cool"], 3, False),
                                     (T("dashed: paper"), C["dim"], 2, True)]))
                show('<div class=cap style="font-size:14px;max-width:1000px;margin-top:6px">' + T(
                    "At f<sub>s0</sub> = 0.2 the model gives ξ<sub>p</sub> {a} % and ζ<sub>c</sub> {b} % (paper 17 and 15 %); at 0.4 "
                    "{c} % and {d} % (paper 35 and 26 %). Same direction, smaller at low pre-reduction.",
                    a=f"{xi[1]:.1f}", b=f"{ze[1]:.1f}", c=f"{xi[2]:.1f}", d=f"{ze[2]:.1f}") + '</div>')
            sec(T("Rate constants k₁ and k₂, Yagi &amp; Muchi (1970b) section VI"),
                T("The paper tries several published rate constants and reports the trend in words (no figure values to "
                  "compare). Model: productivity mode, furnace A."))
            k1r, k2r = repro("k1"), repro("k2")
            cc1, cc2 = st.columns(2, gap="large")
            if k1r:
                with cc1:
                    ex_ = [r_["x"] for r_ in k1r]
                    sv, _, _ = U.line_chart(420, 220, [(ex_, [r_["Wp"] for r_ in k1r], C["hot"], 2.6, False)],
                                            xlab=T("Activation energy of k₁ (kcal/mol), Eqs. 32–36"), ylab="Wp, t/h", dots=True)
                    show(sv + '<div class=cap style="font-size:14px;margin-top:6px">' + T(
                        "Paper: a k₁ with a higher activation energy gives a higher W<sub>p</sub> and a lower C<sub>r</sub>. "
                        "Model: W<sub>p</sub> {a} → {b} t/h, C<sub>r</sub> {c} → {d} kg C/t. Same direction, small effect.",
                        a=f"{k1r[0]['Wp']:.1f}", b=f"{k1r[-1]['Wp']:.1f}", c=f"{k1r[0]['Cr']:.0f}", d=f"{k1r[-1]['Cr']:.0f}") + '</div>')
            if k2r:
                with cc2:
                    lx = [np.log10(r_["x"]) for r_ in k2r]
                    sv, _, _ = U.line_chart(420, 220, [(lx, [r_["Wp"] for r_ in k2r], C["cool"], 2.6, False)],
                                            xlab=T("log₁₀ of the frequency factor of k₂ (E = 59 kcal/mol)"), ylab="Wp, t/h",
                                            xticks=[11, 12, 13], dots=True)
                    show(sv + '<div class=cap style="font-size:14px;margin-top:6px">' + T(
                        "Paper: k₂ from 10¹¹ to 10¹³ hardly changes the productivity. Model: W<sub>p</sub> {a} → {b} t/h "
                        "({c} %), so the model is somewhat more sensitive to the solution-loss rate.",
                        a=f"{k2r[0]['Wp']:.1f}", b=f"{k2r[-1]['Wp']:.1f}", c=f"{100 * (k2r[-1]['Wp'] / k2r[0]['Wp'] - 1):+.1f}") + '</div>')
            sec(T("Silicon in the hot metal, Yagi &amp; Muchi (1970a) Fig. 1"),
                T("Silica reduction (R8) from the melt-down level (20.5 m, 1673 K) to the tuyeres (23.0 m), for three melt "
                  "temperatures t₁ at the tuyeres. Lines: this model. Rings: the paper's values at the tuyere level, read from "
                  "Fig. 1."))
            sir = repro("y70a_F1"); F1 = PD.FIG1_1970A
            if sir:
                cols3 = ["#cfd3d6", C["glow"], C["hot"]]
                ser = []; rows_ = []; pts_ = []; ends_ = []
                for (tk, v), col_ in zip(sorted(sir.items(), key=lambda kv: float(kv[0])), cols3):
                    ser.append((v["z"], v["Si"], col_, 2.6, False))
                    pv = F1[float(tk)]
                    pts_.append((v["z"][-1], pv["Si"], col_)); ends_.append(v["Si"][-1])
                    rows_.append((f"{float(tk):.0f} K", f'{v["Si"][-1]:.2f}', f'{pv["Si"]:.2f}', f'{v["f"][-1]:.3f}', f'{pv["f_Si"]:.3f}'))
                sv, Xs, Ys = U.line_chart(520, 260, ser, xr=(0, 2.6), yr=(0, 1.0), xlab=T("Distance below the melt-down level (m)"),
                                          ylab=T("Si in hot metal (%)"))
                sv = sv.replace("</svg>", "".join(f'<circle cx="{Xs(a):.1f}" cy="{Ys(b):.1f}" r="6" fill="{C["slag"]}" stroke="{c_}" '
                                                  f'stroke-width="2.5" />' for a, b, c_ in pts_) + "</svg>")
                tbl = U.table(["t₁", T("Si, model"), T("Si, paper"), T("f<sub>Si</sub>, model"), T("f<sub>Si</sub>, paper")], rows_)
                ca, cb_ = st.columns([1.1, 1], gap="large")
                with ca:
                    show(sv)
                with cb_:
                    show(tbl + '<div class=cap style="font-size:14px;margin-top:10px">' + T(
                        "The rise with the melt temperature matches the paper (×{a} from 1822 to 1922 K in the model, ×{b} in "
                        "the paper), but the level is about twice the paper's. Eqs. (3)–(4), β, the melt zone and the melt "
                        "temperature were checked against the paper and are as printed; the factor 2 can only come from values "
                        "the paper does not print (bed voidage, coke shape factor, slag density). They were not fitted: the "
                        "model's Si (0.51 % at 1822 K) is already close to the plant's 0.58 % (Muchi 1967, Table 1).",
                        a=f"{ends_[-1] / ends_[0]:.2f}",
                        b=f"{F1[1922.0]['Si'] / F1[1822.0]['Si']:.2f}") + '</div>')
            sec(T("Hydrogen utilisation, Yagi &amp; Muchi (1970a) Figs. 2–3"),
                T("The paper sets the H₂ utilisation at the top, η<sub>H2</sub>, as a parameter from 0.20 to 0.42. Here "
                  "η<sub>H2</sub> is a result, so it is set by scaling the H₂ reduction rate R5 until the top gas has the "
                  "wanted value, with K₅ taken by reduction stage (below). Furnace A, productivity mode, Table 2 operation, "
                  "Eq. (12)."))
            f23 = repro("y70a_F23"); F3 = PD.FIG3_1970A
            if f23:
                rw = f23["rows"]; pl = f23["plant"]
                me = {q: [r_[q] for r_ in rw] for q in ("eta_H2", "Wp", "Cr", "x0", "y0")}
                i40 = int(np.argmin([abs(e_ - 0.40) for e_ in me["eta_H2"]]))
                lead_text(T("Muchi (1967) gives K₅ (H₂O/H₂ at equilibrium) only for Fe₃O₄ → Fe and FeO → Fe. With his "
                            "constants the hematite at the top is treated like iron, and H₂O re-oxidises it. Taking K₅ by "
                            "stage, the two missing stages from K₁ and the shift equilibrium (K₅ = K₁/K₇), raises "
                            "η<sub>H2</sub> to {a}–{b}, closer to the 0.40–0.45 of practical operation that the paper cites. "
                            "The standard model keeps Muchi's K₅ as printed; K₅ by stage is used for this study.",
                            a=f"{min(v_[1] for v_ in pl.values()):.2f}", b=f"{max(v_[1] for v_ in pl.values()):.2f}"))
                nm = {"A_1967": "A · 1967", "D_1967": "D · 1967", "A_1970a": "A · 1970a", "A_1970b": "A · 1970b"}
                bars = U.hbars([(nm[k_], [(v_[0], "#6b5a50", T("Muchi's K₅")), (v_[1], C["cool"], T("K₅ by stage"))])
                                for k_, v_ in pl.items()], W=640, vmax=0.5,
                               band=(PD.ETA_H2_PLANTS[0], PD.ETA_H2_PLANTS[1], T("plants 0.40–0.45")))
                show(f'<div style="font-weight:600;margin:4px 0 6px">{T("H₂ utilisation at the top, η<sub>H2</sub>, plant mode")}</div>'
                     f'<div style="max-width:640px">{bars}</div>')
                ch = []
                for q, lab_, yr_ in (("Wp", T("Production rate W<sub>p</sub>, t/h"), (130, 162)),
                                     ("Cr", T("Carbon ratio C<sub>r</sub>, kg C/t"), (415, 465)),
                                     ("x0", T("Top gas CO, x<sub>0</sub>"), (0.18, 0.24)),
                                     ("y0", T("Top gas CO₂, y<sub>0</sub>"), (0.18, 0.24))):
                    sv, _, _ = U.line_chart(320, 230, [(me["eta_H2"], me[q], C["glow"], 2.6, False),
                                                       (F3["eta"], F3[q], C["dim"], 1.8, True)],
                                            xr=(0.18, 0.44), yr=yr_, xlab=T("η H2 at the top"), dots=True, xticks=[0.2, 0.3, 0.4])
                    ch.append(f'<div style="flex:1 1 220px;min-width:0"><div style="font-weight:600;margin-bottom:4px">{lab_}</div>{sv}</div>')
                show(f'<div style="font-weight:600;font-size:17px;margin:18px 0 2px">{T("Fig. 3: production rate, carbon ratio and top gas against η<sub>H2</sub>")}</div>'
                     '<div class=cap style="margin:4px 0 10px">'
                     + U.legend([(T("this model"), C["glow"], 3, False), (T("Yagi & Muchi 1970a, Fig. 3, read from the figure"), C["dim"], 2, True)])
                     + f'</div><div style="display:flex;gap:22px;flex-wrap:wrap">{"".join(ch)}</div>')
                prf = f23["profiles"]
                pcol = {"0.20": "#cfd3d6", "0.30": C["glow"], "0.42": C["hot"]}
                pk = sorted(prf)
                Hz = float(prf[pk[0]]["z"][-1])
                dch = (U.depth_chart(230, 330, Hz, prf[pk[0]]["z"], [(np.asarray(prf[k_]["w"]) * 100, pcol[k_], 2.4, False) for k_ in pk],
                                     (2, 8), T("H₂ in the gas, w × 100"), [(f"η {k_}", pcol[k_], 3, False) for k_ in pk], bands=None)
                       + U.depth_chart(230, 330, Hz, prf[pk[0]]["z"], [(prf[k_]["fs"], pcol[k_], 2.4, False) for k_ in pk],
                                       (0, 1), T("Ore reduced, f<sub>s</sub>"), [(f"η {k_}", pcol[k_], 3, False) for k_ in pk], bands=None, marks=False))
                show(f'<div style="font-weight:600;font-size:17px;margin:18px 0 6px">{T("Fig. 2: profiles for three values of η<sub>H2</sub>")}</div>'
                     f'<div class=cap style="margin:-2px 0 8px">{T("Depth from the stock line (top) to the tuyeres (bottom), {h} m.", h=f"{Hz:.2f}")}</div>'
                     f'<div style="display:flex;gap:30px;margin-left:10px">{dch}</div>')
                read_cols([
                    (T("Same direction for W<sub>p</sub> and C<sub>r</sub>"), "glow",
                     T("More H₂ used at the top gives a higher production rate and a lower carbon ratio, as in the paper. The "
                       "top gas goes the other way: in the model CO rises and CO₂ falls, in the paper CO falls and CO₂ rises "
                       "(both by less than 0.01)."),
                     [(T("W<sub>p</sub>, η 0.20 → 0.40"), T("model {a} · paper {b} t/h", a=f"{me['Wp'][i40] - me['Wp'][0]:+.1f}", b=f"{F3['Wp'][-1] - F3['Wp'][0]:+.1f}")),
                      (T("C<sub>r</sub>, η 0.20 → 0.40"), T("model {a} · paper {b} kg/t", a=f"{me['Cr'][i40] - me['Cr'][0]:+.1f}", b=f"{F3['Cr'][-1] - F3['Cr'][0]:+.1f}"))]),
                    (T("Smaller effect"), "hot",
                     T("The model reacts to η<sub>H2</sub> about a third as strongly as the paper. In the paper η<sub>H2</sub> "
                       "is a boundary value; here it has to come out of the H₂ reduction rate, which is set for each point."),
                     [(T("H₂ rate factor for η 0.20 / 0.42"), f"{rw[0]['k5_factor']:.2f} / {rw[-1]['k5_factor']:.2f}")]),
                    (T("Level still lower"), "cool",
                     T("W<sub>p</sub> stays {a}–{b} t/h below the paper at every η<sub>H2</sub>, the same gap as in Table 2, so that "
                       "gap does not come from hydrogen.", a=f"{min(np.interp(F3['eta'], me['eta_H2'], me['Wp']) * -1 + np.asarray(F3['Wp'])):.0f}",
                       b=f"{max(np.asarray(F3['Wp']) - np.interp(F3['eta'], me['eta_H2'], me['Wp'])):.0f}"),
                     [(T("W<sub>p</sub> at η 0.42"), T("model {a} · Table 2 {b} t/h", a=f"{me['Wp'][-1]:.1f}", b="158.6"))])],
                    T("How to read it"))
        elif part == "Muchi 1967":
            sec(T("Profiles of furnaces A and D on Muchi (1967) Figs. 6 and 7"),
                T("Grey: the published figures. Colour: this model, stage 1967, same input data. About 30 s per furnace."))
            tgr = repro("m67_topgas")
            if tgr:
                ra = MC.REF_A
                rows_tg = [[T("this model (k₁ in m/h, standard)"), f'{tgr["m_h"]["T0"]:.0f}', f'{tgr["m_h"]["x0"]:.3f}', f'{tgr["m_h"]["y0"]:.3f}', f'{tgr["m_h"]["eta"]:.3f}', f'{tgr["m_h"]["fs"]:.3f}'],
                           [T("k₁ read in cm/min (× 0.6)"), f'{tgr["cm_min"]["T0"]:.0f}', f'{tgr["cm_min"]["x0"]:.3f}', f'{tgr["cm_min"]["y0"]:.3f}', f'{tgr["cm_min"]["eta"]:.3f}', f'{tgr["cm_min"]["fs"]:.3f}'],
                           [T("Muchi, calculated (Tables 4, 6)"), f'{ra["T0_calc"]:.0f}', f'{ra["CO"][0]:.3f}', f'{ra["CO2"][0]:.3f}', f'{ra["CO2"][0] / (ra["CO"][0] + ra["CO2"][0]):.3f}', "—"],
                           [T("plant, observed (Table 1)"), f'{ra["T0_obs"]:.0f}', f'{ra["CO"][1]:.3f}', f'{ra["CO2"][1]:.3f}', f'{ra["CO2"][1] / (ra["CO"][1] + ra["CO2"][1]):.3f}', "—"]]
                show(f'<div style="font-weight:600;font-size:17px;margin:6px 0 6px">{T("Top gas of furnace A")}</div>'
                     + U.table(["", "T<sub>0</sub> (K)", "CO", "CO₂", "η<sub>CO</sub>", T("f<sub>s</sub> at the tuyeres")], rows_tg))
                read_cols([
                    (T("Gas composition"), "glow",
                     T("Muchi's top gas comes from the overall balances, not from the kinetics, and the model uses more of its "
                       "CO. Muchi drew k₁ = 347 exp(−3460/t) in cm/min (his Fig. 1) but uses it in m/h, and 1970b gives the same "
                       "constant 1/0.6 times larger. Read as cm/min, CO and CO₂ move about halfway to Muchi's values. The "
                       "standard model keeps m/h."),
                     [(T("CO₂, m/h → cm/min"), f'{tgr["m_h"]["y0"]:.3f} → {tgr["cm_min"]["y0"]:.3f}'), (T("Muchi / plant"), f'{ra["CO2"][0]:.3f}')]),
                    (T("Top-gas temperature"), "cool",
                     T("The kinetics hardly move it (k₁ × 0.6: {a} K; k₂ × 8: 5 K lower). Muchi's {b} K comes from his overall heat "
                       "balance (Table 6), so the difference is balance against kinetics rather than an error in either.",
                       a=f'{tgr["cm_min"]["T0"] - tgr["m_h"]["T0"]:+.0f}', b=f'{ra["T0_calc"]:.0f}'),
                     [(T("model / Muchi / plant"), f'{tgr["m_h"]["T0"]:.0f} / {ra["T0_calc"]:.0f} / {ra["T0_obs"]:.0f} K')])])
            if st.button(T("Draw the Muchi (1967) comparison"), type="primary") or st.session_state.get("muchi"):
                st.session_state["muchi"] = True
                from bfkin import muchi_validation as MV
                cA, cD = st.columns(2, gap="large")
                for col, fu in ((cA, "A"), (cD, "D")):
                    with col, st.spinner(f"{T('Furnace')} {fu}…"):
                        fig, ax = plt.subplots(figsize=(8, 6.4), layout="constrained")
                        MV.draw_overlay(ax, run_muchi_1967(fu), fu)
                        st.pyplot(fig)
        elif part == "Yagi & Muchi 1970a":
            sec(T("Yagi &amp; Muchi (1970a), Table 2"),
                T("Furnace A in productivity mode, Fb = 2942.2 Nm³/min, P0 = 2.033×10⁴ kg/m², heat-transfer coefficient from "
                  "Eq. (12) single particle or Eq. (13) packed bed. Model values computed with this program (stored run)."))
            t2 = repro("y70a_T2"); pp = PD.TABLE2_1970A
            if t2:
                items = [("Wo", T("Ore charged W<sub>o</sub> (t/h)"), "{:.1f}"), ("Wc", T("Coke W<sub>c</sub> (t/h)"), "{:.1f}"),
                         ("Cr", T("Carbon ratio C<sub>r</sub> (kg C/t)"), "{:.1f}"), ("Wp", T("Production rate W<sub>p</sub> (t/h)"), "{:.1f}"),
                         ("x0", T("Top gas CO"), "{:.4f}"), ("y0", T("Top gas CO₂"), "{:.4f}"), ("w0", T("Top gas H₂"), "{:.4f}"),
                         ("v0", T("Top gas H₂O"), "{:.4f}"), ("T0", T("Top gas temperature (K)"), "{:.1f}"),
                         ("eta_H2", T("H₂ utilisation η<sub>H2</sub>"), "{:.3f}")]
                rows = [[lab, fm.format(pp["Eq. (12)"][q]), f'<span style="color:{C["hot"]}">{fm.format(t2["Eq. (12)"][q])}</span>',
                         fm.format(pp["Eq. (13)"][q]), f'<span style="color:{C["hot"]}">{fm.format(t2["Eq. (13)"][q])}</span>']
                        for q, lab, fm in items]
                a, b = st.columns([1.5, 1], gap="large")
                with a:
                    show(U.table([T("Quantity"), T("Paper Eq. 12"), T("Model Eq. 12"), T("Paper Eq. 13"), T("Model Eq. 13")], rows))
                with b:
                    m12, m13 = t2["Eq. (12)"], t2["Eq. (13)"]
                    show('<div class=cap style="font-size:14px;line-height:1.6;margin-top:8px">' + T(
                        "The paper fixes the H₂ utilisation at the top (η<sub>H2</sub> = 0.42) as a boundary condition; in this model "
                        "it is a result. Switching from Eq. (12) to Eq. (13): paper W<sub>p</sub> {pw}, C<sub>r</sub> {pc}, T0 {pt}; "
                        "model W<sub>p</sub> {mw}, C<sub>r</sub> {mc}, T0 {mt}.",
                        pw=f"{pp['Eq. (13)']['Wp'] - pp['Eq. (12)']['Wp']:+.1f} t/h", pc=f"{pp['Eq. (13)']['Cr'] - pp['Eq. (12)']['Cr']:+.1f} kg/t",
                        pt=f"{pp['Eq. (13)']['T0'] - pp['Eq. (12)']['T0']:+.1f} K", mw=f"{m13['Wp'] - m12['Wp']:+.1f} t/h",
                        mc=f"{m13['Cr'] - m12['Cr']:+.1f} kg/t", mt=f"{m13['T0'] - m12['T0']:+.1f} K") + '</div>')
            chk = repro("y70a_T2_checks")
            if chk and t2:
                pw_ = pp["Eq. (12)"]["Wp"]; b0 = chk["base"]["Wp"]
                f23_ = repro("y70a_F23")
                h2w = [r_["Wp"] for r_ in f23_["rows"] if abs(r_["target"] - 0.42) < 1e-6][0] if f23_ else None
                lines_ = [(T("Standard model (stage 1970a, Eq. 12)"), b0)]
                if h2w is not None:
                    lines_.append((T("H₂ utilisation set to 0.42 (K₅ by stage)"), h2w))
                lines_ += [(T("k₁ of 1970b, Eq. (32)"), chk["k1"]["Wp"]),
                           (T("k₁ Eq. (32) + ore diameter 19.35 mm"), chk["k1_dp1"]["Wp"]),
                           (T("Pressure effect of 1970b in the rates"), chk["pressure"]["Wp"]),
                           (T("Stock line 3.25 m lower (bed 22.0 m, as drawn in the 1970 figures)"), chk["bed22"]["Wp"]),
                           (T("All 1970b options together (= stage 1970b)"), chk["all1970b"]["Wp"])]
                rows_c = [[n_, f"{w_:.1f}", "—" if i_ == 0 else f"{w_ - b0:+.1f}", f"{pw_ - w_:.1f}"] for i_, (n_, w_) in enumerate(lines_)]
                singles = [w_ - b0 for _, w_ in lines_[1:-1]]
                e13 = sorted([chk["eq13"]["Wp"] - b0, t2["Eq. (13)"]["Wp"] - t2["Eq. (12)"]["Wp"]])
                sec(T("Why W<sub>p</sub> is lower than in Table 2"),
                    T("Candidates that differ between the papers, tested one at a time. Furnace A, productivity mode, Table 2 "
                      "operation; paper W<sub>p</sub> = {p} t/h. Stored runs.", p=f"{pw_:.1f}"))
                lead_text(T("The model's production rate is {g} t/h below Table 2. Each candidate moves it by {a} to {b} t/h "
                            "when tried alone; all the 1970b options together close about half of the gap.",
                            g=f"{pw_ - b0:.0f}", a=f"{min(singles):+.1f}", b=f"{max(singles):+.1f}"))
                show(U.table([T("What was changed"), "W<sub>p</sub> (t/h)", T("change"), T("gap to paper (t/h)")], rows_c)
                     + '<div class=cap style="margin:6px 0 20px">' + T("The 1970b paper itself gives about 152–157 t/h for the same "
                                                                       "operation (its Figs. 3, 4 and 17).") + '</div>')
                read_cols([
                    (T("Not one cause"), "glow",
                     T("No single difference between the papers closes the gap; the largest single step is the pressure effect."),
                     [(T("Largest single step"), f"{max(singles):+.1f} t/h"), (T("Gap left with all 1970b options"), f"{pw_ - chk['all1970b']['Wp']:.1f} t/h")]),
                    (T("A clue"), "hot",
                     T("The model reacts much more to the heat-transfer coefficient than the paper: Eq. (12) → Eq. (13) raises "
                       "W<sub>p</sub> by {a} to {b} t/h in the model (two solutions, depending on where the solver starts) and by "
                       "{c} t/h in the paper. The model's furnace is limited by heat exchange more strongly than Yagi &amp; Muchi's.",
                       a=f"{e13[0]:.1f}", b=f"{e13[1]:.1f}", c=f"{pp['Eq. (13)']['Wp'] - pw_:.1f}"),
                     [(T("Eq. 12 → 13, model"), f"+{e13[0]:.1f} to +{e13[1]:.1f} t/h"), (T("Eq. 12 → 13, paper"), f"{pp['Eq. (13)']['Wp'] - pw_:+.1f} t/h")]),
                    (T("What is not done"), "cool",
                     T("No parameter is fitted to close the gap. The clue points to the heat exchange; the cause itself has not "
                       "been found."), [])], T("How to read it"))
        elif part == "Three stages":
            sec(T("What each paper changes"), T("The same furnace, as charged (plant mode), with the model options of each paper. Stored runs."))
            stg = repro("stages") or {}
            rows = []
            for fu in "AD":
                for s_ in ("1967", "1970a", "1970b"):
                    v = stg.get(f"{fu}_{s_}")
                    if v:
                        rows.append([f"{fu} · {s_}", f"{v['T0']:.1f}", f"{v['x0']:.4f}", f"{v['y0']:.4f}",
                                     f"{v['y0'] / (v['x0'] + v['y0']):.4f}", f"{v['fs_end']:.4f}", f"{v['p_tuy'] / 1e4:.3f}"])
            show(U.table([T("Furnace") + " · " + T("Stage"), T("Top gas T0 (K)"), T("Top gas CO"), T("Top gas CO₂"),
                          "η<sub>CO</sub>", T("f<sub>s</sub> at tuyeres"), T("Pressure at tuyeres (×10⁴ kg/m²)")], rows))
            fu = seg(T("Furnace"), ["A", "D"], "A", "fu3")
            if st.button(T("Draw the three stages"), type="primary") or st.session_state.get(f"st3_{fu}"):
                st.session_state[f"st3_{fu}"] = True
                show(f'<div class=cap style="margin:10px 0">{T("Profiles of furnace {f} in the three stages. About 30 s per stage.", f=fu)}</div>')
                with st.spinner(T("Solving the 1D model…")):
                    rs = {s_: run_stage(fu, s_) for s_ in ("1967", "1970a", "1970b")}
                colr = {"1967": C["cool"], "1970a": C["txt"], "1970b": C["glow"]}
                dsh = {"1967": True, "1970a": True, "1970b": False}
                H = rs["1970b"]["H"]; Hc = 560; z = rs["1970b"]["z"]
                items = [(s_, colr[s_], 2 if dsh[s_] else 3, dsh[s_]) for s_ in rs]
                ser = lambda k, f=lambda v: v: [(f(rs[s_][k]), colr[s_], 1.8 if dsh[s_] else 2.4, dsh[s_]) for s_ in rs]
                charts = (U.depth_chart(250, Hc, H, z, ser("T", lambda v: v - 273.15), (0, 2200), T("Gas temperature, °C"), items)
                          + U.depth_chart(250, Hc, H, z, ser("fs"), (0, 1), T("Ore reduction f<sub>s</sub>"), items)
                          + U.depth_chart(250, Hc, H, z, ser("x"), (0, 0.45), T("CO in the gas"), items))
                show(f'<div style="position:relative;height:{Hc + 80}px">{depth_labels(H, Hc)}<div style="position:absolute;'
                     f'left:50px;top:0;display:flex;gap:44px">{charts}</div></div>')
        else:
            D = json.load(open(os.path.join(HERE, "web", "data_1d.json")))["studies"]
            names = {"P0": "Top pressure", "dp1": "Ore size", "Fb": "Blast volume", "Tb": "Blast temp.",
                     "Tb_steam": "Blast temp. + steam", "xO2": "Oxygen", "hp": "Heat transfer", "wall": "Wall loss"}
            sec(T("Operating studies of Yagi &amp; Muchi (1970b)"))
            key = seg(T("Study"), list(D), "Tb", "study", fmt=lambda k: T(names[k]))
            s = D[key]
            lede(T("{fig}: production rate and carbon ratio of furnace A in productivity mode. Paper points read from the "
                   "published figure.", fig=f"Yagi &amp; Muchi (1970b), {s['fig']}"))
            show(f'<div class=cap style="margin-bottom:6px">{U.legend([(T("this model"), C["glow"], 3, False), ("Yagi &amp; Muchi 1970b", C["cool"], 2, True)])}</div>')
            a, b = st.columns(2, gap="large")
            for col, (mk, pk, t_, u_) in zip((a, b), (("mW", "pW", T("Production rate W<sub>p</sub>"), "t/h"),
                                                     ("mC", "pC", T("Carbon ratio C<sub>r</sub>"), "kg C/t"))):
                svg, _, _ = U.line_chart(700, 380, [(s["px"], s[pk], C["cool"], 2, True), (s["mx"], s[mk], C["glow"], 3, False)],
                                         xlab=s["xlabel"], ylab=u_, dots=True)
                with col:
                    show(f'<div style="font-weight:600;font-size:16px;margin:14px 0 8px">{t_}, {u_}</div>{svg}')
            mx = np.asarray(s["mx"], float)
            dW = np.asarray(s["mW"]) - np.interp(mx, s["px"], s["pW"]); dC = np.asarray(s["mC"]) - np.interp(mx, s["px"], s["pC"])
            show('<div class=cap style="margin-top:10px;max-width:1100px">' + T(
                "Conditions: {c}. Model minus paper: production rate {w1} to {w2} t/h, carbon ratio {c1} to {c2} kg C/t (paper "
                "values interpolated at the model points).", c=s["cond"], w1=f"{dW.min():+.1f}", w2=f"{dW.max():+.1f}",
                c1=f"{dC.min():+.0f}", c2=f"{dC.max():+.0f}") + '</div>')
        explain_box(lambda: EX.validation(
            T, part, hk=heikkila_curves() if part == "Ferrous materials" else None,
            t2=repro("y70a_T2"), pp=PD.TABLE2_1970A, stg=repro("stages"),
            study=s if part == "Yagi & Muchi 1970b" else None,
            study_name=T(names[key]) if part == "Yagi & Muchi 1970b" else "",
            rep={k: repro(k) for k in ("Tb", "xO2", "wall")},
            m67=({fu: (run_muchi_1967(fu), MC.REF_A if fu == "A" else MC.REF_D) for fu in "AD"}
                 if part == "Muchi 1967" and st.session_state.get("muchi") else None)), "xpl5")

    # ================================================================================================ Balances
elif page == "Balances":
    LAB = {"coke": "coke", "oil": "oil", "limestone": "limestone", "ore": "ore", "blast": "blast",
           "SiO2_MnO": "SiO₂, MnO", "blast_moisture": "blast moisture", "top_CO": "top gas CO", "top_CO2": "top gas CO₂",
           "top_H2O": "top gas H₂O", "top_H2": "top gas H₂", "hot_metal": "hot metal", "dust": "dust",
           "gas_formation": "C and H₂ burned to CO, CO₂, H₂O", "hot_blast": "hot blast",
           "iron_oxide_reduction": "iron oxide reduction", "steam_dissociation": "steam split",
           "silica_reduction": "silica reduction", "top_gas": "top gas", "slag": "slag", "wall_shaft": "shaft wall",
           "remainder": "left for hearth and tuyere cooling"}
    CIN = ["#f08a24", "#c2410c", "#ffc75a", "#7a1f0e", "#e06a2a"]
    COUT = ["#9db4c8", "#4f6378", "#cfd3d6", "#2c3440", "#7f9ab4", "#b9cbd9", "#6f8fae", "#3d4a5a", "#a8998c", "#5c4a40"]

    def ledger_row(name, unit, inn, out, gap_txt, gap_col, note):
        inn = [(k, v) for k, v in inn.items() if v > 0.05]; out = [(k, v) for k, v in out.items() if v > 0.05]
        tot = max(sum(v for _, v in inn), sum(v for _, v in out)); sc = 100.0 / tot
        bar = lambda parts, cols: "".join(f'<div title="{T(LAB.get(k, k))} {v:,.1f}" style="width:{v * sc:.2f}%;background:{c}"></div>'
                                          for (k, v), c in zip(parts, cols))
        fm = lambda v: f"{v:,.0f}" if v >= 10 else f"{v:.1f}"
        li = " · ".join(f"{T(LAB.get(k, k))} {fm(v)}" for k, v in inn)
        lo = " · ".join(f"{T(LAB.get(k, k))} {fm(v)}" for k, v in out)
        return (f'<div class="ledg r"><div class=nm>{name}<span>{unit}</span></div>'
                f'<div><div class="bar r">{bar(inn[::-1], CIN[:len(inn)][::-1])}</div><div class=lb style="text-align:right">{li}</div></div>'
                f'<div class=pv><div class=gp style="color:{gap_col}">{gap_txt}</div><div class=cap>{T("in − out")}</div></div>'
                f'<div><div class="bar">{bar(out, COUT)}</div><div class=lb>{lo}</div></div><div class=nt>{note}</div></div>')

    default = ("A", "1970b", 1366.0, 2942.0, 0.0, 23.2, True, "plant", None, False, False)
    base_key = st.session_state["r1"][0] if "r1" in st.session_state else default
    L, R_ = page_cols((1.25, 1))
    with L:
        stick()
        heading(T("What goes in<br>comes out"), 56 if SPLIT else 88)
        lede(T("Every kilogram of carbon, oxygen, hydrogen and iron, and every megajoule of heat, that enters the furnace "
               "per tonne of pig iron, and where it leaves. The middle column is how far the two sides miss each other."))
    with (L if SPLIT else R_):
        fu_lab = T("My furnace") if base_key[0] == "My" else f'{T("furnace")} {base_key[0]}'
        show(f'<div class=cap style="margin-top:20px">{T("Run")}: {fu_lab}, {T("stage")} {base_key[1]}, '
             f'{T("blast")} {base_key[2]:.0f} K, {base_key[3]:.0f} Nm³/min · '
             + (T("the last run of the 1D page") if "r1" in st.session_state else T("standard operation (run the 1D page to change it)"))
             + '</div>')
        modes = ["plant", "productivity"] if base_key[1] == "1970b" else ["plant"]
        mode = seg(T("Mode"), modes, base_key[7] if base_key[7] in modes else "plant", "balmode",
                   fmt=lambda k: T("Plant (coke rate of the plant)") if k == "plant" else T("Productivity (coke rate solved)"))
        key = base_key[:7] + (mode,) + base_key[8:]
        with st.spinner(T("Solving the 1D model…") + (" " + T("Productivity mode takes 1–3 min.") if mode == "productivity" else "")):
            rb = run_1d(*key)
        bal = rb["bal"]; ck = bal["checks"]
        show(U.ticket(T("Checks inside the model"), T("same run"), [
            (T("Converged, residual"), f'{rb["res"]:.5f}', bool(rb["converged"])),
            (T("Ore oxygen removed: from f<sub>s</sub> / from the rates"),
             f'{ck["ore_O_from_fs"]:.0f} / {ck["ore_O_from_rates"]:.0f} kgmol/h', abs(ck["ore_O_from_fs"] / ck["ore_O_from_rates"] - 1) < 0.03),
            (T("Ore reduced at the tuyeres"), f'f<sub>s</sub> {ck["fs_tuyere"]:.3f}', ck["fs_tuyere"] <= 1.0005)]))
    with (R_ if SPLIT else st.container()):
        if SPLIT:
            bl_lead, bl_cols = EX.split_balances(T, bal, rb.get("mass"))
            lead_text(bl_lead)
            read_cols(bl_cols, T("How to read this page"))
        green, amber, grey = "#7fc48d", C["hot"], C["silver"]
        gc = lambda g: green if abs(g) < 1 else amber
        rows_html = ""
        cg = bal["C"]["gap_pct"]
        if rb["prod"]:
            cnote = T("Coke rate solved so that carbon closes.")
        elif abs(cg) >= 1:
            cnote = T("The coke rate is the plant value; the model uses {p} % of that carbon. Productivity mode solves the coke rate.",
                      p=f"{100 - cg:.1f}")
        else:
            cnote = T("Closes.")
        rows_html += ledger_row(T("Carbon"), T("kg/t pig"), bal["C"]["inn"], bal["C"]["out"], f"{cg:+.2f} %", gc(cg), cnote)
        zh_ = st.session_state.get("lang") == "中文"
        for el, nm in (("O", "氧" if zh_ else "Oxygen"), ("H", T("Hydrogen")), ("Fe", T("Iron"))):
            gp = bal[el]["gap_pct"]
            note = {"O": T("Ore, blast and limestone oxygen against the top gas."), "H": T("Blast moisture and oil against the top gas."),
                    "Fe": T("Iron of the ore against the hot-metal analysis of Muchi (1967) Table 1.")}[el]
            rows_html += ledger_row(nm, T("kg/t pig"), bal[el]["inn"], bal[el]["out"], f"{gp:+.2f} %", gc(gp),
                                    (T("Closes.") + " " if abs(gp) < 1 else "") + note)
        h = bal["heat"]
        rem = h["supply_total"] - h["demand_total"]
        dem = dict(h["demand"]); dem["remainder"] = max(rem, 0.0)
        hnote = T("The remainder is heat that leaves below the tuyeres (hearth, tuyere coolers), which the "
                  "model does not compute; plus MnO reduction and the slag enthalpy, which are lumped.")
        if rem < 0:
            hnote = T("Negative: the demand counted here is larger than the supply. The model's own heat equations use the "
                      "mean heat capacities of the papers, this page uses thermodynamic tables; read the gap as the "
                      "uncertainty of the heat balance for this case.")
        rows_html += ledger_row(T("Heat"), T("MJ/t pig, whole furnace"), h["supply"], dem, f"{100 * rem / h['supply_total']:.1f} %",
                                grey if rem >= 0 else amber, hnote)
        if "mass" in rb:
            mi, mo = rb["mass"]["inn"], rb["mass"]["out"]
            flow = seg(T("Flow"), ["Mass", "Carbon", "Heat"], "Mass", "balflow", fmt=T)
        if "mass" in rb and flow == "Carbon":
            ci, co_ = bal["C"]["inn"], bal["C"]["out"]
            sec(T("Carbon in and out"), T("kg of carbon per tonne of hot metal, from the same run. In plant mode the coke rate is the "
                                          "plant value, so part of the carbon is not accounted for; productivity mode closes it."))
            show(U.sankey([(T("Coke"), ci["coke"], "#7a7a7a"), (T("Oil"), ci["oil"], "#a5834a"), (T("Limestone"), ci["limestone"], "#d9d2c5")],
                          [(T("Top gas CO₂"), co_["top_CO2"], "#7fa8c9"), (T("Top gas CO"), co_["top_CO"], "#c0602f"),
                           (T("Hot metal"), co_["hot_metal"], "#ffc75a"), (T("Dust"), co_["dust"], "#8a7a6e")],
                          title_mid=T("Furnace"), unit="kg C", note_gap=T("not accounted")))
            sec(T("Element by element"), "")
        elif "mass" in rb and flow == "Heat":
            hs, hd = h["supply"], h["demand"]
            sec(T("Heat in and out"), T("MJ per tonne of hot metal, whole furnace, reference 25 °C. What is left leaves below the "
                                        "tuyeres (hearth, tuyere coolers), which the 1D model does not include."))
            show(U.sankey([(T("C and H₂ burned to CO, CO₂, H₂O"), hs["gas_formation"], "#f08a24"), (T("Hot blast"), hs["hot_blast"], "#9db4c8"),
                           (T("Oil"), hs["oil"], "#a5834a")],
                          [(T("Iron oxide reduction"), hd["iron_oxide_reduction"], "#c0602f"), (T("Hot metal"), hd["hot_metal"], "#ffc75a"),
                           (T("Top gas"), hd["top_gas"], "#7fa8c9"), (T("Slag"), hd["slag"], "#b39a72"), (T("Limestone"), hd["limestone"], "#d9d2c5"),
                           (T("Shaft wall"), hd["wall_shaft"], "#4f6378"), (T("Steam split"), hd["steam_dissociation"], "#b9cbd9"),
                           (T("Silica reduction"), hd["silica_reduction"], "#8a7a6e")],
                          title_mid=T("Furnace"), unit="MJ", note_gap=T("below the tuyeres, not modelled")))
            sec(T("Element by element"), "")
        elif "mass" in rb:
            sec(T("Mass in and out"), T("Per tonne of hot metal; the width of each band is its mass. Charge and slag: Muchi "
                                        "(1967) Tables 3 and 5; coke, blast, oil, top gas and dust: this run."))
            show(U.sankey([(T("Ferrous burden"), mi["ore"], "#c0602f"), (T("Hot blast"), mi["blast"], "#9db4c8"),
                           (T("Coke"), mi["coke"], "#7a7a7a"), (T("Limestone"), mi["limestone"], "#d9d2c5"),
                           (T("Oil"), mi["oil"], "#a5834a")],
                          [(T("Top gas"), mo["top_gas"], "#7fa8c9"), (T("Hot metal"), mo["hot_metal"], "#ffc75a"),
                           (T("Slag"), mo["slag"], "#b39a72"), (T("Dust"), mo["dust"], "#8a7a6e")],
                          title_mid=T("Furnace"), note_gap=T("not accounted")))
            tin, tout = sum(mi.values()), sum(mo.values())
            show('<div class=cap style="font-size:14px;margin:4px 0 22px">' + T(
                "In {a} kg, out {b} kg per tonne of hot metal: difference {c} %. {g} % of what leaves is top gas, much of "
                "it the nitrogen of the blast passing straight through.", a=f"{tin:,.0f}", b=f"{tout:,.0f}",
                c=f"{100 * (tin - tout) / tin:+.1f}", g=f"{100 * mo['top_gas'] / tout:.0f}") + '</div>')
            sec(T("Element by element"), "")
        show(f'<div class="ledg h"><div></div><div style="text-align:right;padding-right:10px">{T("In")}</div>'
             f'<div style="text-align:center">{T("Gap")}</div><div style="padding-left:10px">{T("Out")}</div>'
             f'<div style="padding-left:18px">{T("Reading")}</div></div>' + rows_html)
        with st.expander(T("How this page counts")):
            show('<div class=cap style="font-size:13.5px;line-height:1.65;max-width:1100px">' + T(
                "Elements: the boundary flows of the kinetic model. In: coke and oil carbon, limestone calcined in the shaft, "
                "ore oxygen (hematite), blast oxygen and moisture, oxygen of the SiO₂ and MnO reduced. Out: the top gas "
                "computed by the model, carbon dissolved in the hot metal, dust. Heat: absolute enthalpies (formation plus "
                "sensible heat, NASA polynomials), so reaction heats are counted by themselves. In: hot blast, oil, charge at "
                "25 °C. Out: top gas at the computed temperature, hot metal and slag at the tapping temperature of Muchi (1967) "
                "Table 1, dust and the shaft wall loss of the model. Shown as heat supply (carbon and hydrogen burned, hot "
                "blast) against heat demand. Code: bfkin/balances.py.") + '</div>')
        explain_box(lambda: EX.balances(T, bal, mode), "xpl7")

# ================================================================================================ Equations
else:
    L, R_ = page_cols((1,), (1, 3.2)) if SPLIT else (st.container(), None)
    with L:
        stick()
        heading(T("Equations, sources<br>and code"), 56 if SPLIT else 80)
        lede(T("Every rate and balance in the model, the paper it comes from, and the Python function that computes it."))
    with (R_ if SPLIT else st.container()):
        zh = st.session_state.get("lang") == "中文"
        EQ = [
            ("Indirect reduction by CO, R1", "CO 间接还原，R1", "Unreacted-core model (gas film + product layer + chemical step)", "未反应核模型（气膜 + 产物层 + 化学反应）", "Muchi 1967; k1 Eq. 32 of Yagi &amp; Muchi 1970b", "kinetic1d.rates"),
            ("Reduction by H₂, R5", "H₂ 还原，R5", "Same core model with H₂/H₂O equilibrium", "相同的核模型，采用 H₂/H₂O 平衡", "Muchi 1967", "kinetic1d.rates"),
            ("Solution loss C + CO₂, R2", "碳溶反应 C + CO₂，R2", "k2 = 2.99×10¹³ exp(−80 000/RT) with coke effectiveness factor", "k2 = 2.99×10¹³ exp(−80 000/RT)，含焦炭有效因子", "Muchi 1967; 1970b Eq. 4", "kinetic1d.rates"),
            ("Water-gas, limestone, FeO + C (R6, R4, R3)", "水煤气反应、石灰石、FeO + C（R6、R4、R3）", "Rate expressions with their constants", "速率式及其常数", "Muchi 1967", "kinetic1d.rates"),
            ("Water-gas shift, R7", "水煤气变换，R7", "Forward and backward rates", "正逆反应速率", "Yagi &amp; Muchi 1970a Eqs. 6–8", "kinetic1d.shift_rate"),
            ("Silica reduction, R8", "SiO₂ 还原，R8", "R8 = k8 β C<sub>SiO2</sub>", "R8 = k8 β C<sub>SiO2</sub>", "Yagi &amp; Muchi 1970a Eqs. 1–4", "kinetic1d.rates"),
            ("Pressure in the rates", "速率中的压力", "Concentrations ∝ P, diffusivities ∝ 1/P", "浓度 ∝ P，扩散系数 ∝ 1/P", "Yagi &amp; Muchi 1970b Eqs. 2–14", "kinetic1d.rates"),
            ("Heat and mass balances", "热量与物料平衡", "Counter-current gas and solids, heat exchange, heats of reaction, wall loss", "逆流煤气与固体、换热、反应热、炉墙热损失", "Muchi 1967 Eqs. 66–74", "kinetic1d.deriv_v"),
            ("Heat-transfer coefficient", "传热系数", "Ranz: Nu = 2 + 0.6 Re<sup>½</sup> Pr<sup>⅓</sup>", "Ranz：Nu = 2 + 0.6 Re<sup>½</sup> Pr<sup>⅓</sup>", "Yagi &amp; Muchi 1970a Eq. 12", "kinetic1d.deriv_v"),
            ("Solid heat capacity", "固体比热", "From the local composition", "按局部组分计算", "Yagi &amp; Muchi 1970a Eqs. 18–38", "kinetic1d.cs_components"),
            ("Raceway and flame temperature", "回旋区与理论燃烧温度", "T<sub>m</sub> = (1 − η)T<sub>flame</sub> + η t<sub>c</sub>", "T<sub>m</sub> = (1 − η)T<sub>flame</sub> + η t<sub>c</sub>", "Muchi 1967 Eqs. 92, 96–99", "kinetic1d.raceway"),
            ("Productivity", "生产率", "Charge scale and coke ratio until f<sub>s</sub> = 0.99 and the carbon balance closes", "调整装料规模和焦比，直到 f<sub>s</sub> = 0.99 且碳平衡闭合", "Yagi &amp; Muchi 1970b Sec. IV", "stages.productivity"),
            ("2D: layered burden", "二维：分层炉料", "X<sub>c</sub>(ξ) = [V<sub>coke</sub> + πR³Δ(2/3 − ξ)]/(V<sub>coke</sub> + V<sub>ore</sub>)", "X<sub>c</sub>(ξ) = [V<sub>coke</sub> + πR³Δ(2/3 − ξ)]/(V<sub>coke</sub> + V<sub>ore</sub>)", "Kuwabara &amp; Muchi 1977 Eqs. 4, 17", "kinetic2d.coke_fraction_profile"),
            ("2D: layer voidage", "二维：料层空隙率", "ε = 0.403(100d)<sup>0.14</sup> (sinter), 0.153 log d + 0.724 (coke)", "ε = 0.403(100d)<sup>0.14</sup>（烧结矿），0.153 log d + 0.724（焦炭）", "Yagi 1982 Eqs. 21–22", "kinetic2d.eps_sinter / eps_coke_layer"),
            ("2D: gas flow", "二维：煤气流动", "−∇P = (f<sub>1</sub> + f<sub>2</sub>|G|)G, ∇·G = Q<sub>m</sub> through the individual layers", "−∇P = (f<sub>1</sub> + f<sub>2</sub>|G|)G，∇·G = Q<sub>m</sub>，穿过各料层", "Yagi 1982 Eqs. 1–5", "layers2d.gas_field"),
            ("2D: ring balances", "二维：各环平衡", "Same equations as 1D in every ring + radial cross flows", "每个环内与一维相同的方程 + 径向交叉流", "this program", "kinetic2d.solve"),
            ("Overall balances", "整体平衡", "C, O, H, Fe in − out from the boundary flows; heat with absolute enthalpies (formation + sensible)", "由边界流量计算 C、O、H、Fe 收支；热量用绝对焓（生成焓 + 显热）", "this program; NASA polynomials", "balances.all_balances"),
            ("Ferrous burden (My furnace)", "含铁炉料（我的高炉）", "Sinter / pellets / lump ore: ore size, bed volume, chemistry, limestone, slag; T10 and Td of the mix", "烧结矿 / 球团 / 块矿：粒度、料柱体积、成分、石灰石、渣量；混合料的 T10 和 Td", "Muchi 1967 Table 1; Guo et al. 2026 Tables 2, 6, 7; Gavel et al. 2021", "burden.apply"),
            ("Reduction per material (level 2)", "各炉料还原速率（第 2 级）", "R<sub>1</sub> = Σ<sub>i</sub> a<sub>i</sub>(x − x<sub>e</sub>)/[1/k<sub>f</sub> + shell<sub>i</sub>/D<sub>i</sub> + 1/(k<sub>i</sub>(1 + 1/K<sub>1</sub>))]", "R<sub>1</sub> = Σ<sub>i</sub> a<sub>i</sub>(x − x<sub>e</sub>)/[1/k<sub>f</sub> + shell<sub>i</sub>/D<sub>i</sub> + 1/(k<sub>i</sub>(1 + 1/K<sub>1</sub>))]", "Usui et al. 1991 p. 7; Muchi 1967; Heikkilä et al. 2020 Fig. 3 (lump fit)", "kinetic1d.material_kD, particle.curve"),
            ("AI surrogate", "AI 代理模型", "Gaussian-process regression, PCA of the fields", "高斯过程回归，场的主成分分析", "this program", "surrogate.train / Surrogate"),
        ]
    with L:
        import eq_notes as EN_
        grp = seg(T("Pick a part of the model"), [g for g, _ in EN_.GROUPS], EN_.GROUPS[0][0], "eqg", fmt=T)
        idx = dict(EN_.GROUPS)[grp]
        sel = st.pills(T("Part"), idx, default=idx[0], key="eqp_" + grp.replace(" ", "_"),
                       format_func=lambda i: EQ[i][1] if zh else EQ[i][0], label_visibility="collapsed")
        sel = idx[0] if sel is None else sel
        nt = EN_.NOTES[sel]; row = EQ[sel]
    with (R_ if SPLIT else st.container()):
        cA, cB = st.columns((1, 1.15), gap="large")
        with cA:
            show(f'<div class=eqcard><div class=t>{row[1] if zh else row[0]}</div>'
                 f'<div class=s>{row[4].replace("this program", "本程序") if zh else row[4]} · <code>{row[5]}</code></div>'
                 f'<div class=h>{T("In plain words")}</div><div class=p>{nt["zh"] if zh else nt["en"]}</div>'
                 f'<div class=h>{T("Say this (presenting)")}</div><div class="p say">“{nt["say"]}”</div>'
                 f'<div class=h>{T("Show it in the app")}</div><div class=p>{nt["show"]}</div></div>')
            show('<style>.eqcard{margin-top:14px;border-left:3px solid var(--glow);padding:4px 0 4px 16px}.eqcard .t{font-size:19px;'
                 'font-weight:600;color:var(--txt)}.eqcard .s{font-size:12.5px;color:var(--dim);margin:3px 0 10px}.eqcard code{color:var(--hot);'
                 'background:transparent}.eqcard .h{font-size:12px;color:var(--glow);margin-top:12px;font-weight:600;letter-spacing:.3px}'
                 '.eqcard .p{font-size:14.5px;line-height:1.55;color:var(--txt);margin-top:3px}.eqcard .say{font-style:italic;color:var(--hot)}'
                 f'.ctab tbody tr:nth-child({sel + 1}){{background:rgba(240,138,36,.18);outline:2px solid rgba(240,138,36,.75)}}</style>')
        with cB:
            if sel in EN_.PAPER:
                fn_, cite_ = EN_.PAPER[sel]
                show(f'<div class=eqcard style="border:0;padding-left:0"><div class=h>{T("In the paper")} · {T("key part highlighted")}</div></div>')
                st.image(os.path.join(HERE, "bfkin", "data", "eqcrops", fn_), width="stretch")
                show(f'<div class=cap style="margin:-6px 0 14px">{cite_}</div>')
            else:
                show(f'<div class=cap style="margin-top:10px">{T("Not from the three papers: an extension of this program.")}</div>')
        show(U.table([T("Part of the model"), T("Equation"), T("Source"), T("Python function")],
                     [((b if zh else a), (d_ if zh else c), (src.replace("this program", "本程序") if zh else src),
                       f"<code style='color:{C['hot']};background:transparent'>{fn}</code>") for a, b, c, d_, src, fn in EQ]))
        explain_box(lambda: EX.equations(T), "xpl6")
