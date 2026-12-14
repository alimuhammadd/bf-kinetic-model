"""
Parametric studies of Yagi & Muchi (1970b), furnace A, productivity mode: the production rate W_p and the carbon
ratio C_r as functions of one operating variable or model parameter (paper Figs. 3-7, 9, 11, 13, 15, 17).
Each study is a list of points; each point is computed from the previous one (continuation).
"""
import json, os, time
import numpy as np
from dataclasses import replace

from . import stages as S
from . import muchi_cases as mc

P_LOW = 1.433e4      # top pressure of Figs. 6, 7, 9 (plant value of furnace A)


def _std(**kw):
    return S.configure("A", "1970b", **kw)


def study_points(name):
    """[(x, case)] of a study."""
    pts = []
    if name == "P0":                                       # Fig. 3 (Fb = 2942.2)
        for P in (1.433e4, 2.033e4, 3.0e4, 4.0e4, 5.0e4, 6.0e4):
            pts.append((P, _std(p_top=P)))
    elif name == "P0_Fb3500":                              # Fig. 3, dashed
        for P in (1.433e4, 2.033e4, 3.0e4, 4.0e4, 5.0e4, 6.0e4):
            pts.append((P, S.set_blast_volume(_std(p_top=P), 3500.0)))
    elif name == "dp1":                                    # Fig. 4 (P0 = 2.033e4)
        for d in (13.0, 15.0, 19.35, 25.0, 30.0):
            pts.append((d, S.set_ore_diameter(_std(), "A", d * 1e-3)))
    elif name == "Fb":                                     # Fig. 5 (P0 = 2.033e4)
        for Fb in (2000.0, 2942.2, 4000.0, 5000.0, 6000.0):
            pts.append((Fb, S.set_blast_volume(_std(), Fb)))
    elif name == "Tb":                                     # Fig. 6 (P0 = 1.433e4)
        for Tb in (1366.0, 1391.0, 1416.0, 1441.0, 1466.0):
            pts.append((Tb, S.use_flame_temperature(_std(p_top=P_LOW, Tb=Tb), "A")))
    elif name == "Tb_steam":                               # Fig. 7, Eq. (30)
        for Tb in (1366.0, 1391.0, 1416.0, 1441.0, 1466.0):
            pts.append((Tb, S.use_flame_temperature(S.set_steam_with_flame_temperature(_std(p_top=P_LOW), Tb), "A")))
    elif name == "xO2":                                    # Fig. 9 (P0 = 1.433e4)
        for x in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
            pts.append((x, S.use_flame_temperature(_std(p_top=P_LOW, o2_enrich=x / 100.0), "A")))
    elif name == "fs0":                                    # Fig. 11 (standard)
        for f in (0.0, 0.2, 0.4, 0.6, 0.8):
            pts.append((f, S.set_prereduction(_std(), f)))
    elif name == "k1":                                     # Fig. 13 (Eqs. 32-36)
        for key in ("Eq32", "Eq34", "Eq35", "Eq36", "Eq33"):
            A, E, Ekcal = S.K1_EQS[key]
            pts.append((Ekcal, _std(k1_A=A, k1_E=E)))
    elif name == "k2":                                     # section VI.2: k2 = A exp(-59000/RT), A = 1e11..1e13
        for A in (1e11, 1e12, 1e13):
            pts.append((A, _std(k2_A=A, k2_E=59000.0)))
    elif name == "hp":                                     # Fig. 15
        for h in (10.0, 20.0, 40.0, 70.0, 100.0, 150.0):
            pts.append((h, _std(hp_fixed=h, k2_A=1e12, k2_E=59000.0)))     # k2 of Fig. 16 caption
    elif name == "wall":                                   # Fig. 17
        for k in (0.0, 0.25, 0.5, 0.75, 1.0):
            pts.append((k, S.set_wall_factor(_std(), k)))
    return pts


STUDIES = ["P0", "dp1", "Fb", "Tb", "Tb_steam", "xO2", "wall", "k1", "k2", "hp", "fs0", "P0_Fb3500"]


X_STD = {"P0": 2.033e4, "P0_Fb3500": 2.033e4, "dp1": 19.35, "Fb": 2942.2, "Tb": 1366.0, "Tb_steam": 1366.0,
         "xO2": 0.0, "fs0": 0.0, "k1": 6.9, "k2": 1e12, "hp": 41.0, "wall": 1.0}
_STD = {}


def standard_result():
    """Productivity result of the standard operation (furnace A, 1970b): starting point of every study."""
    if "o" not in _STD:
        _STD["o"] = S.productivity(_std(), mc.BASIS_A)
    return _STD["o"]


def run_points(name, pts, verbose=False, progress=None, cancel=None, row_fn=None):
    """Productivity for each (x, case); the points are computed from the standard operation outwards, each one
    starting from the converged result of the nearest point already computed (continuation)."""
    o_std = standard_result()
    x0 = X_STD.get(name, pts[0][0])
    done = [(x0, o_std)]
    order = sorted(range(len(pts)), key=lambda i: abs(np.log(max(pts[i][0], 1e-9) / max(x0, 1e-9)))
                   if name == "k2" else abs(pts[i][0] - x0))
    rows = {}
    for n_, i in enumerate(order):
        if cancel and cancel():
            break
        if progress:
            progress(100.0 * n_ / len(pts))
        x, c = pts[i]
        near = min((d for d in done if d[1]["converged"]), key=lambda d: abs(d[0] - x), default=done[0])[1]
        t0 = time.time()
        o = S.productivity(c, mc.BASIS_A, guess=(near["s"], near["q"]), init=near["result"], verbose=verbose)
        if not o["converged"]:          # second try from the stored template profile
            o = S.productivity(c, mc.BASIS_A, guess=(near["s"], near["q"]), init=None, verbose=verbose)
        done.append((x, o))
        rows[i] = row_fn(o, x) if row_fn else _row(o, x)
        rows[i]["secs"] = time.time() - t0
        if verbose:
            print(name, {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                         for k, v in rows[i].items()}, flush=True)
    return [rows[i] for i in sorted(rows)]


def _row(o, x):
    r = o["result"]
    tg = r.top_gas()
    return dict(x=float(x), Wp=float(o["Wp"]), Cr=float(o["Cr"]), s=float(o["s"]), q=float(o["q"]),
                ok=bool(o["converged"]), exact=bool(o.get("exact", True)), T0=float(tg["T"]), x0=float(tg["CO"]), y0=float(tg["CO2"]),
                w0=float(tg["H2"]), v0=float(tg["H2O"]), fs_end=float(r.fs[-1]))


def run_study(name, out_dir, verbose=True):
    res = run_points(name, study_points(name), verbose=verbose)
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    import sys, warnings
    warnings.filterwarnings("ignore")
    for n in sys.argv[2:]:
        run_study(n, sys.argv[1])
