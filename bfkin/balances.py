"""
Overall balances of a 1D run: what enters the furnace and what leaves it (per tonne of pig iron).

Element balances (C, O, H, Fe) use the boundary flows of the kinetic model:
  in  - coke and oil carbon, limestone CO2 calcined in the shaft, ore oxygen (hematite), blast O2 and moisture,
        oxygen of SiO2 / MnO reduced (R8 in the shaft, lumped Si-Mn carbon), ore iron;
  out - top gas computed by the model, carbon dissolved in the hot metal, dust carbon, iron in the hot metal.
In plant mode the coke rate is the plant value (Muchi 1967 Table 1), so the carbon balance shows how much of that
coke the model actually consumes; in productivity mode the coke rate is solved so that carbon closes.

Heat balance of the whole furnace (stock line to tap hole) with absolute enthalpies (formation + sensible,
NASA polynomials in thermo.py; elements at 298 K = 0), so the reaction heats are included automatically:
  in  - blast (O2, N2, H2O at the blast temperature), oil (C + H2 at T_inj), charge at 25 degC (hematite,
        limestone as CaO + CO2 minus its decomposition heat, coke carbon; gangue inert);
  out - top gas at the computed top temperature, hot metal (Fe, dissolved C and Si) and slag at the tapping
        temperature of Table 1, dust carbon, wall loss of the shaft used by the model.
  The remainder is heat that leaves below the tuyeres (hearth and tuyere cooling), which the model does not
  compute, plus the reduction of MnO (not in the thermodynamic data) and the error of the lumped slag enthalpy.
"""
import numpy as np

from . import kinetic1d as K
from . import thermo as th

KCAL = 4.1868              # kJ per kcal
DH_CALC = 42.5e3 * KCAL    # kJ/kmol, CaCO3 = CaO + CO2 (Muchi 1967 Sect. III-2, DH4)
T_TAP_C = {"A": 1450.0, "D": 1377.0}   # hot-metal temperature, Muchi (1967) Table 1


def _gap(inn, out):
    i, o = sum(inn.values()), sum(out.values())
    return dict(inn=inn, out=out, total_in=i, total_out=o, gap=i - o, gap_pct=100.0 * (i - o) / i if i else 0.0)


def element_balances(c, r, b, W_coke, W_hm, wSi=0.0, wMn=0.0, wP=0.0, wS=0.0):
    """kg per t pig iron for C, O, H, Fe; plus two internal checks."""
    z = r.z
    A = np.pi * r.D ** 2 / 4.0
    integ = lambda f: float(K.trapz(f * A, z))
    n_O2, n_N2, n_H2O = K._blast(c)
    CO, CO2, H2, H2O, N2 = (float(v) for v in r.n[:, 0])
    lime = c.cL0 * c.Fs * float(np.clip(r.fl[-1], 0.0, 1.0))
    t = W_hm / 1000.0                                           # t/h of pig iron
    C_kg = 12.011 / t; O_kg = 15.999 / t; H_kg = 2.016 / t
    out = {}
    out["C"] = _gap(dict(coke=W_coke * b.C_coke / t, oil=c.inj_C * C_kg, limestone=lime * C_kg),
                    dict(top_CO=CO * C_kg, top_CO2=CO2 * C_kg, hot_metal=W_hm * b.wC_hm / t, dust=b.C_dust * C_kg))
    O_red = 2.0 * integ(r.R["R8"]) + c.C_SiMn                   # O of SiO2 / MnO reduced by carbon
    out["O"] = _gap(dict(ore=3.0 * c.cH0 * c.Fs * O_kg, blast=(2.0 * n_O2 + n_H2O) * O_kg, limestone=2.0 * lime * O_kg,
                         SiO2_MnO=O_red * O_kg, oil=c.inj_O * O_kg),
                    dict(top_CO=CO * O_kg, top_CO2=2.0 * CO2 * O_kg, top_H2O=H2O * O_kg))
    out["H"] = _gap(dict(blast_moisture=n_H2O * H_kg, oil=c.inj_H2 * H_kg), dict(top_H2=H2 * H_kg, top_H2O=H2O * H_kg))
    out["Fe"] = _gap(dict(ore=2.0 * c.FmH * 55.845 / t),
                     dict(hot_metal=1000.0 * (1.0 - b.wC_hm - wSi - wMn - wP - wS)))
    out["checks"] = dict(ore_O_from_fs=3.0 * c.cH0 * c.Fs * float(r.fs[-1]),
                         ore_O_from_rates=integ(r.R["R1"] + r.R["R3"] + r.R["R5"]),
                         fs_tuyere=float(r.fs[-1]), residual=float(r.residual), converged=bool(r.converged))
    return out


def heat_balance(c, r, b, W_coke, W_hm, W_slag, T_tap_C, wSi=0.0):
    """MJ per t pig iron, whole furnace, absolute enthalpies (see module docstring)."""
    H = th.H                                                    # J/mol = kJ/kmol
    n_O2, n_N2, n_H2O = K._blast(c)
    CO, CO2, H2, H2O, N2 = (float(v) for v in r.n[:, 0])
    T0g = float(r.T[0])
    lime = c.cL0 * c.Fs * float(np.clip(r.fl[-1], 0.0, 1.0))
    Ttap = T_tap_C + 273.15
    t = W_hm / 1000.0
    MJ = 1.0 / 1000.0 / t                                       # kJ/h -> MJ per t pig
    if getattr(c, "silica_reduction", False):               # Si from the kinetic model (R8, Yagi & Muchi 1970a)
        n_Si = float(K.trapz(r.R["R8"] * np.pi * r.D ** 2 / 4.0, r.z))
        wSi = n_Si * 28.086 / W_hm
    else:
        n_Si = W_hm * wSi / 28.086
    n_C_hm = W_hm * b.wC_hm / 12.011
    n_Fe_hm = 2.0 * c.FmH
    inn = dict(
        hot_blast=(n_O2 * H("O2", c.Tb) + n_N2 * H("N2", c.Tb) + n_H2O * H("H2O", c.Tb)) * MJ,
        oil=(c.inj_C * H("C", c.T_inj) + c.inj_H2 * H("H2", c.T_inj)) * MJ,
        ore=c.FmH * H("Fe2O3", th.T0) * MJ,
        limestone=lime * (H("CO2", th.T0) - DH_CALC) * MJ,
        silica_reduced=n_Si * H("SiO2", th.T0) * MJ,
    )
    out = dict(
        top_gas=(CO * H("CO", T0g) + CO2 * H("CO2", T0g) + H2 * H("H2", T0g) + H2O * H("H2O", T0g)
                 + N2 * H("N2", T0g)) * MJ,
        hot_metal=(n_Fe_hm * H("Fe", Ttap) + n_C_hm * (H("C", Ttap) + th.dh_solution_C(100 * b.wC_hm))
                   + n_Si * (H("Si", Ttap) + th.dh_solution_Si(100 * b.wC_hm, 100 * wSi))) * MJ,
        slag=W_slag * float(th.h_slag_liquid(T_tap_C)) * MJ,
        dust=b.C_dust * H("C", T0g) * MJ,
        wall_shaft=c.Q_wall_stack * KCAL * MJ,
    )
    res = _gap(inn, out)
    # the same balance written as heat supply and heat demand (formation and sensible parts separated)
    form_top = (CO * H("CO", th.T0) + CO2 * H("CO2", th.T0) + H2O * H("H2O", th.T0)) * MJ
    sens_top = out["top_gas"] - form_top
    blast_sens = inn["hot_blast"] - n_H2O * H("H2O", th.T0) * MJ
    supply = dict(gas_formation=-form_top, hot_blast=blast_sens, oil=inn["oil"])
    demand = dict(iron_oxide_reduction=-inn["ore"], steam_dissociation=n_H2O * -H("H2O", th.T0) * MJ,
                  limestone=-inn["limestone"], silica_reduction=-inn["silica_reduced"], top_gas=sens_top,
                  hot_metal=out["hot_metal"], slag=out["slag"], dust=out["dust"], wall_shaft=out["wall_shaft"])
    sd = _gap(supply, demand)
    res.update(supply=supply, demand=demand, supply_total=sd["total_in"], demand_total=sd["total_out"])
    res["note"] = "remainder = heat leaving below the tuyeres (hearth, tuyere cooling) and terms not modelled"
    res["T_top_K"] = T0g
    return res


def all_balances(c, r, b, W_coke, W_hm, furnace="A", wSi=None, wMn=None, wP=None, wS=None):
    """Element and heat balances of one run. Hot-metal analysis defaults to Muchi (1967) Table 1."""
    tab = {"A": (0.0058, 0.0076, 0.00184, 0.00038), "D": (0.0076, 0.0100, 0.00122, 0.00028)}[furnace]
    wSi = tab[0] if wSi is None else wSi
    wMn = tab[1] if wMn is None else wMn
    wP = tab[2] if wP is None else wP
    wS = tab[3] if wS is None else wS
    s = W_hm / b.W_hm
    out = element_balances(c, r, b, W_coke, W_hm, wSi, wMn, wP, wS)
    out["heat"] = heat_balance(c, r, b, W_coke, W_hm, c.Ws if hasattr(c, "Ws") else 0.0, T_TAP_C[furnace], wSi)
    out["scale"] = s
    return out
