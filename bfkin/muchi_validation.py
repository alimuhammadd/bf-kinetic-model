"""
Validation of the 1D kinetic model against Muchi (1967), furnaces A and D.

- draw_overlay(ax, r, which): model profiles drawn on top of the scanned Fig. 6 (A) / Fig. 7 (D).
- summary_rows(r, which, coke_pred): table model vs Muchi's calculated values vs plant observations.
"""
import os
import numpy as np

from . import muchi_cases as mc
from . import kinetic1d as k1

_DATA = os.path.join(os.path.dirname(__file__), "data")

# pixel calibration of the scanned figures (300 dpi crops stored in bf_simulator/data)
CAL = {
    "D": dict(fig="muchi1967_fig7_D.png", T=(162.0, 1385.0, 2200.0), z=(105.0, 775.0, 24.0),
              xy=(162.0, 1277.0, 0.4), w=(162.0, 716.0, 0.02, 0.04), v=(162.0, 440.0, 0.01),
              F=(162.0, 1277.0, 2.1e5, 2.5e5), p=(773.0, 1330.0, 1e4, 3e4), rb=(162.0, 1277.0, 900.0, 1300.0),
              rho=(385.0, 1273.0, 1.18, 1.34), figno=7),
    "A": dict(fig="muchi1967_fig6_A.png", T=(230.0, 1450.0, 2200.0), z=(100.0, 767.0, 24.0),
              xy=(230.0, 1340.0, 0.4), w=(363.0, 643.0, 0.04, 0.05), v=None,
              F=(230.0, 1340.0, 2.2e5, 2.6e5), p=(838.0, 1395.0, 1e4, 3e4), rb=(230.0, 1340.0, 800.0, 1200.0),
              rho=(450.0, 1340.0, 1.18, 1.34), figno=6),
}


def _lin(v, a, b, va, vb):
    return a + (b - a) * (np.asarray(v, dtype=float) - va) / (vb - va)


def draw_overlay(ax, r, which="D"):
    """Draw the scanned Muchi figure (grey) and the model profiles (colour) on axis ax."""
    from PIL import Image
    cal = CAL[which]
    img = Image.open(os.path.join(_DATA, cal["fig"])).convert("L")
    X0, X1, TM = cal["T"]
    Z0, Z1, ZM = cal["z"]
    zpx = _lin(r.z, Z0, Z1, 0.0, ZM)
    ax.imshow(np.asarray(img), cmap="gray", alpha=0.55)
    curves = [("T", _lin(r.T, X0, X1, 0, TM), "#D62728", "-"),
              ("t", _lin(r.t, X0, X1, 0, TM), "#FF7F0E", "--"),
              ("f_s", _lin(r.fs * 1000.0, X0, X1, 0, TM), "#2CA02C", "-"),
              ("f_l", _lin(r.fl * 1000.0, X0, X1, 0, TM), "#17BECF", "-"),
              ("x (CO)", _lin(r.x, cal["xy"][0], cal["xy"][1], 0, cal["xy"][2]), "#1F77B4", "-"),
              ("y (CO2)", _lin(r.y, cal["xy"][0], cal["xy"][1], 0, cal["xy"][2]), "#9467BD", "-"),
              ("w (H2)", _lin(r.w, *cal["w"]), "#8C564B", "-"),
              ("F", _lin(r.F, *cal["F"]), "#7F7F7F", "-"),
              ("p", _lin(r.p, *cal["p"]), "#BCBD22", "-"),
              ("rho_b", _lin(r.rho_b, *cal["rb"]), "#000000", ":"),
              ("rho (gas)", _lin(r.rho, *cal["rho"]), "#8e44ad", "-.")]
    if cal["v"]:
        curves.append(("v (H2O)", _lin(r.v, cal["v"][0], cal["v"][1], 0, cal["v"][2]), "#E377C2", "-"))
    for lab, xs, col, ls in curves:
        ax.plot(xs, zpx, color=col, lw=1.8, ls=ls, label=lab)
    ax.set_xlim(0, img.size[0])
    ax.set_ylim(img.size[1], 0)
    ax.set_axis_off()
    ax.legend(loc="lower right", fontsize=7, ncol=2, framealpha=0.92, title="Model (colour)")
    ax.set_title(f"Grey: Muchi (1967) Fig. {cal['figno']}, furnace {which}  |  colour: this model, same data",
                 fontsize=9)


def summary_rows(r, which="D", coke_pred=None):
    """Rows (quantity, model, Muchi calculated, observed) for the validation table."""
    ref = mc.REF_D if which == "D" else mc.REF_A
    basis = mc.BASIS_D if which == "D" else mc.BASIS_A
    tg = r.top_gas()
    rows = [
        ("Top gas CO (-)", tg["CO"], ref["CO"][0], ref["CO"][1]),
        ("Top gas CO2 (-)", tg["CO2"], ref["CO2"][0], ref["CO2"][1]),
        ("Top gas H2 (-)", tg["H2"], ref["H2"][0], ref["H2"][1]),
        ("Top gas flow (1e5 Nm3/h)", tg["F"] / 1e5, ref["F0"] / 1e5, np.nan),
        ("Top gas temperature (K)", tg["T"], ref["T0_calc"], ref["T0_obs"]),
        ("Pressure at tuyere level (1e4 kgf/m2)", r.p[-1] / 1e4, np.nan, ref["p_blast_obs"] / 1e4),
    ]
    actual = basis.W_coke / basis.W_hm * 1000.0
    if coke_pred is not None:
        rows.append(("Coke rate (kg/tHM)", coke_pred / basis.W_hm * 1000.0, np.nan, actual))
    cb = k1.carbon_balance(r)
    rows.append(("C burned at tuyeres (kgmol/h)", cb["raceway"], np.nan, np.nan))
    rows.append(("C gasified in the shaft (kgmol/h)", cb["shaft"], np.nan, np.nan))
    return rows
