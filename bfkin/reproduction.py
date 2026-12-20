"""
Reproduction of the figures and tables of the three papers with this model: computation (compute_item),
stored results (data/repro/*.json, made by tools/make_repro.py) and drawing (draw_item) for the GUI and the
documentation.
"""
import json
import os

import numpy as np

from . import stages as S
from . import kinetic1d as K
from . import muchi_cases as mc
from . import paper_data as PD
from . import silicon as SI

REPRO_DIR = os.path.join(os.path.dirname(__file__), "data", "repro")

ITEMS = [
    ("#1967", "Muchi (1967) — basic model"),
    ("m67_D", "Furnace D: profiles on Fig. 7, top gas (Table 4) and coke rate"),
    ("m67_A", "Furnace A: profiles on Fig. 6, top gas (Table 6) and coke rate"),
    ("#1970a", "Yagi & Muchi (1970a) — improved model"),
    ("y70a_T2", "Table 2: W_p, C_r and top gas, hp from Eq. (12) and Eq. (13)"),
    ("y70a_F1", "Fig. 1: silicon in pig iron vs melt temperature"),
    ("y70a_F23", "Figs. 2-3: H2 utilisation at the top set from 0.20 to 0.42 (K5 by stage)"),
    ("m67_topgas", "Furnace A top gas with k1 read in m/h and in cm/min"),
    ("y70a_T2_checks", "Table 2: candidates for the production-rate gap, tested one at a time"),
    ("stages", "What each paper changes: furnaces A and D in the three stages"),
    ("#1970b", "Yagi & Muchi (1970b) — productivity"),
    ("P0", "Fig. 3: top pressure"),
    ("dp1", "Fig. 4: ore diameter"),
    ("Fb", "Fig. 5: blast volume"),
    ("Tb", "Fig. 6: blast temperature"),
    ("Tb_steam", "Fig. 7: blast temperature with steam (flame temperature kept)"),
    ("xO2", "Fig. 9: oxygen enrichment"),
    ("fs0", "Fig. 11: pre-reduction of the ore"),
    ("k1", "Section VI.1 / Fig. 13: rate constant of indirect reduction k1"),
    ("k2", "Section VI.2 / Fig. 14: rate constant of solution loss k2"),
    ("hp", "Fig. 15: gas-solid heat-transfer coefficient"),
    ("wall", "Fig. 17: heat loss through the wall"),
]
STUDY_KEYS = ["P0", "P0_Fb3500", "dp1", "Fb", "Tb", "Tb_steam", "xO2", "fs0", "k1", "k2", "hp", "wall"]
XLABEL = {"P0": "Top pressure P0 (×10⁴ kg/m²)", "dp1": "Ore diameter dp1 (mm)", "Fb": "Blast volume Fb (Nm³/min)",
          "Tb": "Blast temperature Tb (K)", "Tb_steam": "Blast temperature Tb (K)",
          "xO2": "Oxygen enrichment xO2 (%)", "fs0": "Pre-reduction fs0 (-)",
          "k1": "Activation energy of k1 (kcal/mol)", "k2": "Frequency factor A of k2 (m³/kg·h)",
          "hp": "hp (kcal/m²·h·°C)", "wall": "k = Qw/Qw° (-)"}
WO_REF_A = 230.63 + 2.927 + 1.456      # t/h ore + Mn ore + metal charged in furnace A (Muchi Table 1)


def _load(name):
    p = os.path.join(REPRO_DIR, name + ".json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None


def needs_run(key):
    """True when the item has no stored result (the GUI then computes it)."""
    if key in ("m67_D", "m67_A"):
        return True
    return _load(key) is None


# ------------------------------------------------------------------------------------------- computation
def _prod_row(o, extra=None):
    r = o["result"]
    tg = r.top_gas()
    row = dict(Wp=o["Wp"], Cr=o["Cr"], s=o["s"], q=o["q"], ok=bool(o["converged"]), T0=tg["T"], x0=tg["CO"],
               y0=tg["CO2"], w0=tg["H2"], v0=tg["H2O"], fs_end=float(r.fs[-1]),
               Wc=o["basis"].W_coke * o["q"] / 1e3, Wo=WO_REF_A * o["s"],
               eta_H2=tg["H2O"] / max(tg["H2"] + tg["H2O"], 1e-12), T_m=float(r.T_m))
    if extra:
        row.update(extra)
    return row


def compute_table2():
    out = {}
    init = None
    for key, hp in (("Eq. (12)", "single"), ("Eq. (13)", "packed")):
        c = S.configure("A", "1970a", hp_correlation=hp)
        o = S.productivity(c, mc.BASIS_A, init=init)
        init = o["result"]
        out[key] = _prod_row(o)
    return out


def compute_fig1(t2=None):
    """Silicon profiles for the Table 2 operation (W_p and slag from the model's productivity result)."""
    t2 = t2 or _load("y70a_T2") or compute_table2()
    row = t2["Eq. (12)"]
    c = S.configure("A", "1970a")
    W_pig = row["Wp"] * 1e3
    W_slag = mc.COMP_A["W_slag"] * row["s"]
    out = {}
    for t1 in (1822.0, 1872.0, 1922.0):
        z, t, f, si = SI.silicon_profile(c, W_pig, W_slag, mc.W_SIO2_A, t1)
        out[str(t1)] = dict(z=list(z[::10]) + [z[-1]], t=list(t[::10]) + [t[-1]], f=list(f[::10]) + [f[-1]],
                            Si=list(si[::10]) + [si[-1]])
    return out


def compute_fig23(targets=(0.20, 0.25, 0.30, 0.35, 0.40, 0.42), profiles=(0.20, 0.30, 0.42)):
    """Yagi & Muchi (1970a) Sec. IV, Figs. 2-3: the H2 utilisation at the top eta_H2 as a parameter. Here K5 is taken
    by reduction stage (k5_staged) and eta_H2 is set by scaling the H2 reduction rate R5 (k5_factor, secant on its
    logarithm) in productivity mode; Table 2 operation, Eq. (12). Also eta_H2 in plant mode with Muchi's K5 and with
    K5 by stage, for furnaces A and D."""
    import math
    from dataclasses import replace
    base = S.configure("A", "1970a", hp_correlation="single")
    out = {"rows": [], "profiles": {}, "plant": {}}
    init, x = None, math.log(0.2)
    for tgt in targets:
        pts = []
        for it in range(10):
            c = replace(base, k5_staged=True, k5_factor=math.exp(x))
            o = S.productivity(c, mc.BASIS_A, init=init)
            row = _prod_row(o, dict(k5_factor=math.exp(x), target=tgt))
            e = row["eta_H2"] - tgt
            pts.append((x, e))
            if abs(e) < 0.003 and row["ok"]:
                break
            if len(pts) >= 2 and pts[-1][1] != pts[-2][1]:
                (x0, e0), (x1, e1) = pts[-2], pts[-1]
                x = x1 - e1 * (x1 - x0) / (e1 - e0)
            else:
                x = x + (0.5 if e < 0 else -0.5)
        init = o["result"]
        out["rows"].append(row)
        if any(abs(tgt - p) < 1e-9 for p in profiles):
            r = o["result"]
            k = slice(None, None, 4)
            out["profiles"][f"{tgt:.2f}"] = dict(z=r.z[k].tolist(), w=r.w[k].tolist(), v=r.v[k].tolist(), fs=r.fs[k].tolist(),
                                                 T=r.T[k].tolist(), t=r.t[k].tolist(), x=r.x[k].tolist(), y=r.y[k].tolist())
    for fu, st in (("A", "1967"), ("D", "1967"), ("A", "1970a"), ("A", "1970b")):
        v = []
        for staged in (False, True):
            r = K.run(replace(S.configure(fu, st), k5_staged=staged))
            tg = r.top_gas()
            v.append(tg["H2O"] / max(tg["H2"] + tg["H2O"], 1e-12))
        out["plant"][f"{fu}_{st}"] = v
    return out


def compute_t2_checks():
    """Table 2 operation (furnace A, Eq. 12), productivity mode: W_p with one difference to stage 1970b at a time,
    with the bed shortened to the 22 m drawn in the 1970 figures, and with all 1970b options."""
    from dataclasses import replace
    from .kinetic1d import Geometry1D
    b70 = S.configure("A", "1970b")
    g = mc.GEOM_A; sh = 3.25
    g22 = Geometry1D(D0=float(g.diameter(sh)), Db=g.Db, D1=g.D1, Ls=g.Ls - sh, Lsb=g.Lsb - sh, Lbe=g.Lbe - sh, H=g.H - sh)
    cases = [("base", {}), ("k1", dict(k1_A=b70.k1_A, k1_E=b70.k1_E)),
             ("k1_dp1", dict(k1_A=b70.k1_A, k1_E=b70.k1_E, d_ore=b70.d_ore, N_ore=b70.N_ore)),
             ("pressure", dict(pressure_effect=True)), ("bed22", dict(geom=g22))]
    out = {}
    for tag, kw in cases:
        c = replace(S.configure("A", "1970a", hp_correlation="single"), **kw)
        out[tag] = _prod_row(S.productivity(c, mc.BASIS_A))
    out["all1970b"] = _prod_row(S.productivity(b70, mc.BASIS_A))
    out["eq13"] = _prod_row(S.productivity(S.configure("A", "1970a", hp_correlation="packed"), mc.BASIS_A))
    return out


def compute_m67_topgas():
    """Furnace A, stage 1967: top gas with k1 = 347 exp(-3460/t) used in m/h (standard) and read in cm/min (x 0.6)."""
    import math
    from dataclasses import replace
    out = {}
    for tag, f in (("m_h", 1.0), ("cm_min", 0.6)):
        c = S.configure("A", "1967")
        if f != 1.0:
            c = replace(c, k1_A=math.log(347.0 * f), k1_E=3460.0 * K.RG)
        r = K.run(c)
        tg = r.top_gas()
        out[tag] = dict(T0=tg["T"], x0=tg["CO"], y0=tg["CO2"], eta=tg["CO2"] / (tg["CO"] + tg["CO2"]), fs=float(r.fs[-1]))
    return out


def compute_stages():
    """Plant mode (as charged) for A and D in the three stages, and the productivity result of 1970b A."""
    out = {}
    for fur in "AD":
        for st in ("1967", "1970a", "1970b"):
            r = K.run(S.configure(fur, st))
            tg = r.top_gas()
            out[f"{fur}_{st}"] = dict(T0=tg["T"], x0=tg["CO"], y0=tg["CO2"], w0=tg["H2"], v0=tg["H2O"],
                                      fs_end=float(r.fs[-1]), p_tuy=float(r.p[-1]), ok=bool(r.converged))
    return out


def compute_muchi(which):
    c = S.configure(which, "1967")
    r = K.run(c)
    b = S.basis(which)
    rc, W, _ = K.coke_rate_closure(c, b, init=r)
    return dict(r=r, W_coke=W)


def compute_item(key, progress=None, cancel=None):
    if key in ("m67_D", "m67_A"):
        return compute_muchi(key[-1])
    if key == "y70a_T2":
        return compute_table2()
    if key == "y70a_F1":
        return compute_fig1()
    if key == "stages":
        return compute_stages()
    if key == "y70a_F23":
        return compute_fig23()
    if key == "m67_topgas":
        return compute_m67_topgas()
    if key == "y70a_T2_checks":
        return compute_t2_checks()
    from . import studies as ST
    return ST.run_points(key, ST.study_points(key), progress=progress, cancel=cancel,
                         row_fn=lambda o, x: _prod_row(o, dict(x=float(x))))


def custom_study(key, xs, progress=None, cancel=None):
    """User study of the GUI: furnace A, stage 1970b, one variable changed."""
    from . import studies as ST
    pts = []
    for x in xs:
        c = S.configure("A", "1970b")
        if key == "P0":
            c.p_top = x * 1e4
        elif key == "Fb":
            c = S.set_blast_volume(c, x)
        elif key == "Tb":
            c.Tb = x
        elif key == "hum":
            c.humidity = x
        elif key == "xO2":
            c.o2_enrich = x / 100.0
        elif key == "dp1":
            c = S.set_ore_diameter(c, "A", x * 1e-3)
        elif key == "fs0":
            c = S.set_prereduction(c, x)
        if key in ("Tb", "hum", "xO2"):
            c = S.use_flame_temperature(c, "A")
        pts.append((float(x), c))
    std = {"P0": 2.033, "Fb": 2942.2, "Tb": 1366.0, "hum": 23.2, "xO2": 0.0, "dp1": 19.35, "fs0": 0.0}
    ST.X_STD["_custom"] = std[key]
    rows = ST.run_points("_custom", pts, progress=progress, cancel=cancel)
    if progress:
        progress(100.0)
    return rows


# ---------------------------------------------------------------------------------------------- drawing
C_MODEL, C_PAPER = "#1F3A93", "#C0392B"


def draw_profiles(plot, r, title=""):
    plot.reset(2, 2)
    z = r.z
    a = plot.ax(0, 0)
    a.plot(r.T, z, color="#D62728", label="gas T")
    a.plot(r.t, z, color="#FF7F0E", ls="--", label="solid t")
    a.set_xlabel("Temperature (K)")
    a.set_ylabel("Distance from the stock line z (m)")
    a.invert_yaxis()
    a.legend(fontsize=8)
    a.grid(True)
    a = plot.ax(0, 1)
    a.plot(r.fs, z, color="#2CA02C", label="fs (ore reduction)")
    a.plot(r.fl, z, color="#17BECF", label="fl (limestone decomposition)")
    a.set_xlabel("Fraction (-)")
    a.invert_yaxis()
    a.legend(fontsize=8)
    a.grid(True)
    a = plot.ax(1, 0)
    a.plot(r.x, z, label="x CO")
    a.plot(r.y, z, label="y CO₂")
    a.plot(r.w * 5, z, label="w H₂ ×5")
    a.plot(r.v * 5, z, label="v H₂O ×5")
    a.set_xlabel("Mole fraction (-)")
    a.set_ylabel("z (m)")
    a.invert_yaxis()
    a.legend(fontsize=8)
    a.grid(True)
    a = plot.ax(1, 1)
    a.plot(r.p / 1e4, z, color="#BCBD22")
    a.set_xlabel("Gas pressure (×10⁴ kg/m²)")
    a.invert_yaxis()
    a.grid(True)
    if title:
        plot.fig.suptitle(title, fontsize=10)
    plot.draw()


def draw_rates(plot, r):
    plot.reset(1, 2)
    z = r.z
    a = plot.ax(0, 0)
    for k, lab in (("R1", "R1 FeOx + CO"), ("R5", "R5 FeOx + H₂"), ("R3", "R3 FeO(l) + C")):
        a.plot(r.R[k], z, label=lab)
    a.set_xlabel("Rate (kgmol/m³·h)")
    a.set_ylabel("z (m)")
    a.invert_yaxis()
    a.legend(fontsize=8)
    a.grid(True)
    a.set_title("Reduction of the ore", fontsize=9)
    a = plot.ax(0, 1)
    for k, lab in (("R2", "R2 C + CO₂"), ("R4", "R4 CaCO₃"), ("R6", "R6 C + H₂O"), ("R8", "R8 SiO₂ + 2C")):
        if np.any(np.abs(r.R[k]) > 0):
            a.plot(r.R[k], z, label=lab)
    a.set_xlabel("Rate (kgmol/m³·h)")
    a.invert_yaxis()
    a.legend(fontsize=8)
    a.grid(True)
    a.set_title("Coke, limestone and silica", fontsize=9)
    plot.draw()


def draw_study(plot, xlabel, rows, paper=None, xscale=1.0):
    plot.reset(1, 1)
    a = plot.ax()
    x = np.array([r["x"] for r in rows]) * xscale
    a.plot(x, [r["Wp"] for r in rows], "o-", color=C_MODEL, label="W_p (model)")
    a.set_xlabel(xlabel)
    a.set_ylabel("W_p (t/h)")
    b = a.twinx()
    b.plot(x, [r["Cr"] for r in rows], "s--", color="#E67E22", label="C_r (model)")
    b.set_ylabel("C_r (kg C/t pig)")
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    a.grid(True)
    plot.draw()


def _interp(xp, fp, x):
    xp, fp = np.asarray(xp, float), np.asarray(fp, float)
    return float(np.interp(x, xp, fp, left=np.nan, right=np.nan))


def _study_figure(plot, key, rows, extra_rows=None):
    pd_ = PD.FIGS_1970B.get(key)
    xs = 1e-4 if key == "P0" else 1.0
    plot.reset(1, 2)
    for j, (q, lab) in enumerate((("Wp", "W_p (t/h)"), ("Cr", "C_r (kg C/t pig)"))):
        a = plot.ax(0, j)
        x = np.array([r["x"] for r in rows]) * xs
        a.plot(x, [r[q] for r in rows], "o-", color=C_MODEL, label="this model")
        if pd_:
            a.plot(np.array(pd_["x"]) * xs, pd_[q], "s--", color=C_PAPER, label=f"paper, {pd_['fig']}")
        if extra_rows:
            x2 = np.array([r["x"] for r in extra_rows]) * xs
            a.plot(x2, [r[q] for r in extra_rows], "o-", color="#7FB3D5", label="this model, Fb = 3500")
            p2 = PD.FIGS_1970B["P0_Fb3500"]
            a.plot(np.array(p2["x"]) * xs, p2[q], "s--", color="#F1948A", label="paper, Fb = 3500")
        a.set_xlabel(XLABEL.get(key, key))
        a.set_ylabel(lab)
        if key == "k2":
            a.set_xscale("log")
        a.grid(True)
        a.legend(fontsize=8)
    plot.draw()


def _changes_text(key, rows):
    """Paper vs model: change over the range of the paper's figure and value at the standard point."""
    pd_ = PD.FIGS_1970B.get(key)
    out = []
    if not rows:
        return ""
    x = np.array([r["x"] for r in rows])
    Wp = np.array([r["Wp"] for r in rows])
    Cr = np.array([r["Cr"] for r in rows])
    if pd_:
        x0, x1 = max(min(pd_["x"]), x.min()), min(max(pd_["x"]), x.max())
        dWm = np.interp(x1, x, Wp) - np.interp(x0, x, Wp)
        dCm = np.interp(x1, x, Cr) - np.interp(x0, x, Cr)
        dWp = np.interp(x1, pd_["x"], pd_["Wp"]) - np.interp(x0, pd_["x"], pd_["Wp"])
        dCp = np.interp(x1, pd_["x"], pd_["Cr"]) - np.interp(x0, pd_["x"], pd_["Cr"])
        out.append(f"From x = {x0:g} to {x1:g}: ΔW_p paper {dWp:+.1f} t/h, model {dWm:+.1f} t/h; "
                   f"ΔC_r paper {dCp:+.1f} kg/t, model {dCm:+.1f} kg/t.")
        same_W = np.sign(dWm) == np.sign(dWp) or abs(dWp) < 1.0
        same_C = np.sign(dCm) == np.sign(dCp) or abs(dCp) < 2.0
        out.append("Direction of the change: W_p " + ("same as the paper" if same_W else "OPPOSITE to the paper")
                   + ", C_r " + ("same as the paper" if same_C else "OPPOSITE to the paper") + ".")
    if key in PD.TEXT_1970B:
        out.append("Paper (text): " + PD.TEXT_1970B[key] + ".")
    return " ".join(out)


def draw_item(plot, key, cached=None):
    """Draw item key; returns (html text, table headers, table rows)."""
    if key in ("m67_D", "m67_A"):
        from . import muchi_validation as MV
        which = key[-1]
        r, W = cached["r"], cached["W_coke"]
        plot.reset(1, 1)
        MV.draw_overlay(plot.ax(), r, which)
        plot.draw()
        rows = MV.summary_rows(r, which, coke_pred=W)
        b = S.basis(which)
        txt = (f"<b>Muchi (1967), furnace {which}.</b> Grey: the paper's figure; colour: this model (stage 1967) "
               f"with the same operating data. The coke rate that closes the carbon balance is "
               f"{W / b.W_hm * 1000:.0f} kg/t against the plant's {b.W_coke / b.W_hm * 1000:.0f} kg/t "
               f"({(W / b.W_coke - 1) * 100:+.1f} %).")
        return txt, ["Quantity", "Model", "Muchi calc.", "Observed"], rows
    data = cached if cached is not None else _load(key)
    if data is None:
        raise RuntimeError("no stored result; press 'Recompute'")
    if key == "y70a_T2":
        plot.reset(1, 2)
        eqs = ("Eq. (12)", "Eq. (13)")
        for j, (q, lab) in enumerate((("Wp", "W_p (t/h)"), ("Cr", "C_r (kg C/t pig)"))):
            a = plot.ax(0, j)
            a.plot([0, 1], [PD.TABLE2_1970A[e][q] for e in eqs], "s--", color=C_PAPER, ms=9, label="paper (Table 2)")
            a.plot([0, 1], [data[e][q] for e in eqs], "o-", color=C_MODEL, ms=9, label="model")
            a.set_xticks([0, 1], ["hp Eq. (12)\nsingle particle", "hp Eq. (13)\npacked bed"])
            a.set_xlim(-0.4, 1.4)
            a.set_ylabel(lab)
            a.grid(True)
            a.legend(fontsize=8)
        plot.draw()
        rows = []
        for q, lab in (("Wo", "Ore charged W_o (t/h)"), ("Wc", "Coke W_c (t/h)"), ("Cr", "Carbon ratio C_r (kg/t)"),
                       ("Wp", "Production rate W_p (t/h)"), ("x0", "Top gas CO x0"), ("y0", "Top gas CO2 y0"),
                       ("w0", "Top gas H2 w0"), ("v0", "Top gas H2O v0"), ("T0", "Top gas T0 (K)"),
                       ("eta_H2", "H2 utilisation η_H2")):
            p12, p13 = PD.TABLE2_1970A["Eq. (12)"][q], PD.TABLE2_1970A["Eq. (13)"][q]
            m12, m13 = data["Eq. (12)"][q], data["Eq. (13)"][q]
            rows.append((lab, p12, m12, p13, m13))
        d = data
        txt = ("<b>Yagi & Muchi (1970a) Table 2</b> (furnace A, Fb = 2942.2 Nm³/min, P0 = 2.033×10⁴ kg/m²). "
               "The paper prescribes the H₂ utilisation at the top (η_H2 = 0.42) as a boundary condition; in this "
               "model η_H2 is a result. Effect of the packed-bed correlation (Eq. 13 instead of Eq. 12): paper "
               f"W_p {159.9 - 158.6:+.1f} t/h, C_r {419.3 - 421.3:+.1f} kg/t, T0 {559.2 - 576.7:+.1f} K; model "
               f"W_p {d['Eq. (13)']['Wp'] - d['Eq. (12)']['Wp']:+.1f} t/h, "
               f"C_r {d['Eq. (13)']['Cr'] - d['Eq. (12)']['Cr']:+.1f} kg/t, "
               f"T0 {d['Eq. (13)']['T0'] - d['Eq. (12)']['T0']:+.1f} K.")
        return txt, ["Quantity", "Paper Eq.12", "Model Eq.12", "Paper Eq.13", "Model Eq.13"], rows
    if key == "y70a_F1":
        plot.reset(1, 2)
        cols = {"1822.0": "#1F3A93", "1872.0": "#E67E22", "1922.0": "#27AE60"}
        rows = []
        for t1, d in data.items():
            a = plot.ax(0, 0)
            a.plot(d["Si"], np.array(d["z"]) + 20.5, color=cols[t1], label=f"t1 = {float(t1):.0f} K (model)")
            p = PD.FIG1_1970A[float(t1)]
            a.plot([p["Si"]], [23.0], "s", color=cols[t1], mfc="white", ms=8, label="paper at the tuyeres")
            rows.append((float(t1), p["Si"], d["Si"][-1], p["f_Si"], d["f"][-1]))
        a.invert_yaxis()
        a.set_xlabel("Si in pig iron (wt%)")
        a.set_ylabel("z (m), melt-down level 20.5 m → tuyere level 23.0 m")
        a.legend(fontsize=7)
        a.grid(True)
        a = plot.ax(0, 1)
        t1s = [r[0] for r in rows]
        a.plot(t1s, [r[1] for r in rows], "s--", color=C_PAPER, label="paper, Fig. 1")
        a.plot(t1s, [r[2] for r in rows], "o-", color=C_MODEL, label="model")
        a.set_xlabel("Melt temperature at the tuyere level t1 (K)")
        a.set_ylabel("Si at the tuyere level (wt%)")
        a.legend(fontsize=8)
        a.grid(True)
        plot.draw()
        ratio = np.mean([r[2] / r[1] for r in rows])
        txt = ("<b>Yagi & Muchi (1970a) Fig. 1</b>: silica in the slag reduced by coke (R8) between the melt-down "
               "level and the tuyeres, with the melt temperature rising linearly from 1673 K to t1. The model gives "
               f"on average {ratio:.2f} times the paper's silicon; the increase with t1 is reproduced "
               f"(paper ×{rows[-1][1] / rows[0][1]:.2f}, model ×{rows[-1][2] / rows[0][2]:.2f} from 1822 to 1922 K). "
               "The level depends on the interfacial area factor β and the melt-zone cross-section, which the paper "
               "does not give for this calculation.")
        return txt, ["t1 (K)", "Si paper (wt%)", "Si model (wt%)", "f_Si paper", "f_Si model"], rows
    if key == "stages":
        plot.reset(1, 2)
        for j, fur in enumerate("AD"):
            a = plot.ax(0, j)
            sts = ["1967", "1970a", "1970b"]
            a.plot(sts, [data[f"{fur}_{s}"]["T0"] for s in sts], "o-", color=C_MODEL)
            a.set_ylabel("Top gas temperature T0 (K)", color=C_MODEL)
            b = a.twinx()
            b.plot(sts, [data[f"{fur}_{s}"]["y0"] / (data[f"{fur}_{s}"]["x0"] + data[f"{fur}_{s}"]["y0"])
                         for s in sts], "s--", color="#E67E22")
            b.set_ylabel("η_CO at the top (-)", color="#E67E22")
            a.set_title(f"Furnace {fur}, plant production rate", fontsize=9)
            a.grid(True)
        plot.draw()
        rows = []
        for fur in "AD":
            for s in ("1967", "1970a", "1970b"):
                d = data[f"{fur}_{s}"]
                rows.append((f"{fur} {s}", d["T0"], d["x0"], d["y0"], d["w0"], d["v0"], d["fs_end"]))
        txt = ("Same furnace and charge, three stages of the model (plant production rate). 1970a adds silica "
               "reduction, the kinetic water-gas shift (A), the component specific heat (higher top-gas "
               "temperature) and, for A, the top pressure of Table 2; 1970b adds the pressure effect on the rates, "
               "the ore diameter, and the k1 and k2 of the paper.")
        return txt, ["Case", "T0 (K)", "x0", "y0", "w0", "v0", "fs at tuyeres"], rows
    # ---- 1970b studies
    rows_ = data
    if key == "fs0":
        plot.reset(1, 1)
        a = plot.ax()
        W0, C0 = rows_[0]["Wp"], rows_[0]["Cr"]
        x = [r["x"] for r in rows_]
        xi = [(r["Wp"] / W0 - 1) * 100 for r in rows_]
        ze = [(1 - r["Cr"] / C0) * 100 for r in rows_]
        a.plot(x, xi, "o-", color=C_MODEL, label="ξ_p model")
        a.plot(x, ze, "s-", color="#E67E22", label="ζ_c model")
        a.plot(PD.FIG11_1970B["fs0"], PD.FIG11_1970B["xi_p"], "o--", color=C_PAPER, mfc="white", label="ξ_p paper")
        a.plot(PD.FIG11_1970B["fs0"], PD.FIG11_1970B["zeta_c"], "s--", color="#F1948A", mfc="white",
               label="ζ_c paper")
        a.set_xlabel("Pre-reduction fs0 (-)")
        a.set_ylabel("Increase in production ξ_p, coke saving ζ_c (%)")
        a.legend(fontsize=8)
        a.grid(True)
        plot.draw()
        rows = [(r["x"], (r["Wp"] / W0 - 1) * 100, np.interp(r["x"], PD.FIG11_1970B["fs0"], PD.FIG11_1970B["xi_p"]),
                 (1 - r["Cr"] / C0) * 100, np.interp(r["x"], PD.FIG11_1970B["fs0"], PD.FIG11_1970B["zeta_c"]))
                for r in rows_]
        txt = ("<b>Yagi & Muchi (1970b) Fig. 11</b>: rate of increase in the production rate ξ_p and in the coke "
               "saving ζ_c caused by charging pre-reduced ore (standard operation).")
        return txt, ["fs0", "ξ_p model (%)", "ξ_p paper (%)", "ζ_c model (%)", "ζ_c paper (%)"], rows
    extra = _load("P0_Fb3500") if key == "P0" else None
    _study_figure(plot, key, rows_, extra)
    pd_ = PD.FIGS_1970B.get(key)
    rows = []
    for r in rows_:
        pw = _interp(pd_["x"], pd_["Wp"], r["x"]) if pd_ else np.nan
        pc = _interp(pd_["x"], pd_["Cr"], r["x"]) if pd_ else np.nan
        rows.append((r["x"], r["Wp"], pw, r["Cr"], pc, "yes" if r.get("ok", True) else "no"))
    title = dict(ITEMS).get(key, key)
    txt = f"<b>Yagi & Muchi (1970b), {title}.</b> " + (f"Conditions: {pd_['cond']}. " if pd_ else "") + \
        _changes_text(key, rows_)
    return txt, ["x", "W_p model", "W_p paper", "C_r model", "C_r paper", "converged"], rows
