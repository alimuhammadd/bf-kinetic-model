"""
Ferrous burden made of sinter, pellets and lump ore ("My furnace": furnace A with another burden mix).

Level 1 - what the mix changes in the charge (applied to furnace A, stage 1970b):
  * ore particle size d_p1: volume-weighted mean of the materials (as Muchi 1967 Table 1 / muchi_cases.D_ORE_D);
    sizes of sinter (1.85 cm) and lump ore (2.18 cm) from Muchi (1967) Table 1, pellets 10-13 mm from
    Gavel et al., Ironmaking & Steelmaking 48 (2021) 359 (midpoint 11.5 mm used);
  * bed volume of the ore: bulk densities from Muchi (1967) Table 1 (sinter 21.00 t / 12.22 m3, ore 12.40 t /
    4.98 m3, metal-pellet 0.20 t / 0.10 m3);
  * chemistry: the DIFFERENCE between the mix and furnace A's own mix (62.5 % sinter, 0.6 % pellet, 36.9 % lump
    by mass, Table 1) is taken from the analyses of Guo et al., Metals 16 (2026) 12, Table 2, and added to the
    ore analysis of furnace A; so the furnace A mix gives back furnace A exactly;
  * the iron charged is kept (same hot metal), so the ore mass changes with its Fe content; limestone is adjusted
    so that the slag keeps the CaO - B0 SiO2 balance of furnace A (B0 = its CaO/SiO2), never below zero;
    slag rate, solid flow, bulk density, bed fractions and particle numbers follow.
Level 3 - softening and melting temperatures of the mix (mass-weighted [ASSUMPTION]; Gavel et al. 2021 found that a
  mixed bed starts to shrink like the pellets and drips like the sinter, so the average is a simplification):
  T10 (10 % shrinkage) and Td (dripping) from Guo et al. (2026) Tables 6-7, used as the top and bottom of the
  cohesive zone (2D) and as the melting temperature of the burden (1D, 2D) instead of 1200 / 1400 degC.
Level 2 (switch) - one reduction rate per material (kinetic1d.material_kD): pellets keep the rate of the papers
  (Muchi 1967, data on hematite pellets), sinter takes Usui et al., ISIJ Int. 31 (1991) 425 (method b), lump ore the
  pellet rate times a factor fitted to Heikkila et al. (Univ. Oulu) Fig. 3. The ore layer keeps ONE reduction degree
  f_s; the rates of the materials are added with their own particle sizes and numbers [ASSUMPTION: no separate f_s
  per material]. particle.py compares single particles with Heikkila et al. Fig. 3.
"""
from dataclasses import replace

import numpy as np

# Guo et al. (2026) Table 2 (wt %), Tables 6-7 (degC); sizes (m) and bulk densities (t/m3 bed): see docstring
MATERIALS = {
    "sinter": dict(TFe=54.63, SiO2=5.53, CaO=11.50, MgO=2.16, Al2O3=2.53, T10=1170.0, Td=1535.0, Ts=1294.0,
                   d=1.85e-2, rho=21.00 / 12.22),
    "pellet": dict(TFe=62.27, SiO2=6.29, CaO=1.80, MgO=0.77, Al2O3=1.62, T10=1056.0, Td=1418.0, Ts=1162.0,
                   d=1.15e-2, rho=0.20 / 0.10),
    "lump": dict(TFe=62.69, SiO2=2.38, CaO=0.16, MgO=0.14, Al2O3=1.58, T10=922.0, Td=1366.0, Ts=1217.0,
                 d=2.18e-2, rho=12.40 / 4.98),
}
FURNACE_A = dict(sinter=21.00, pellet=0.20, lump=12.40)      # t per charge, Muchi (1967) Table 1
PRESETS = {"Furnace A (Muchi 1967)": FURNACE_A, "Sinter-rich": dict(sinter=70, pellet=20, lump=10),
           "High pellet": dict(sinter=40, pellet=50, lump=10), "High lump": dict(sinter=55, pellet=10, lump=35)}

# furnace A charge (muchi_cases.COMP_A inputs)
W_ORE_A = 230.63e3                                    # kg/h ore (sinter + ore + pellet)
ORE_A = dict(TFe=0.5911, SiO2=0.0542, CaO=0.0454, MgO=0.0088, Al2O3=0.0217 + 0.0056)  # Al2O3 incl. TiO2
W_LIME_A, LIME = 11.226e3, dict(SiO2=0.0143, CaO=0.5457)
RHO_LIME = 1.70 / 1.04                                # t/m3 bed, Table 1
CHARGES_A = 162.0


def shares(mix):
    s = sum(max(v, 0.0) for v in mix.values())
    return {k: max(mix.get(k, 0.0), 0.0) / s for k in MATERIALS}


def properties(mix):
    """Mean properties of a mix (mass shares or masses)."""
    w = shares(mix)
    vol = {k: w[k] / MATERIALS[k]["rho"] for k in w}
    V = sum(vol.values())
    out = {k: sum(w[m] * MATERIALS[m][k] for m in w) for k in ("TFe", "SiO2", "CaO", "MgO", "Al2O3", "T10", "Td", "Ts")}
    out["d"] = sum(vol[m] * MATERIALS[m]["d"] for m in w) / V
    out["rho"] = 1.0 / V                                  # t/m3 bed of the mix
    out["vol_share"] = {m: vol[m] / V for m in w}
    out["mass_share"] = w
    out["basicity"] = out["CaO"] / out["SiO2"]
    return out


def apply(c, mix, level3=False, level2=False):
    """Furnace A case c (stages.configure('A', ...)) charged with another ferrous mix. Returns (case, info).
    level2: one reduction rate per material (kinetic1d.material_kD) instead of the single ore rate of the papers."""
    pa, pn = properties(FURNACE_A), properties(mix)
    ore = {k: ORE_A[k] + (pn[k] - pa[k]) / 100.0 for k in ORE_A}
    W_ore = W_ORE_A * ORE_A["TFe"] / ore["TFe"]          # same iron charged
    dore = {k: W_ore * ore[k] - W_ORE_A * ORE_A[k] for k in ("SiO2", "CaO", "MgO", "Al2O3")}
    comp0 = c.comp if c.comp else None
    if comp0:
        B0 = (comp0["CaO"] + comp0["CaCO3"] * 56.08 / 100.09) / comp0["SiO2"]
    else:
        B0 = 1.18
    net = LIME["CaO"] - B0 * LIME["SiO2"]
    dW_lime = (B0 * dore["SiO2"] - dore["CaO"]) / net
    W_lime = max(W_LIME_A + dW_lime, 0.0)
    dW_lime = W_lime - W_LIME_A
    dslag = sum(dore.values()) + dW_lime * (LIME["CaO"] + LIME["SiO2"])
    # bed volumes (m3/h): ore from the bulk density of the mix, limestone from Table 1
    V_ore_A = W_ORE_A / 1000.0 / pa["rho"]
    V_ore = W_ore / 1000.0 / pn["rho"]
    dV = (V_ore - V_ore_A) + dW_lime / 1000.0 / RHO_LIME
    new = replace(c)
    Fs = c.Fs + dV
    f = c.Fs / Fs
    new.Fs = Fs
    new.X_coke = c.X_coke * f
    lime_ratio = W_lime / W_LIME_A
    new.X_lime = (c.X_lime * c.Fs * lime_ratio) / Fs
    new.cH0 = c.cH0 * f                                 # same hematite flow, larger/smaller bed flow
    new.cL0 = c.cL0 * f * lime_ratio
    new.rho_b0 = (c.rho_b0 * c.Fs + (W_ore - W_ORE_A) + dW_lime) / Fs
    new.Ws = c.Ws + dslag
    new.L_fusion = c.L_fusion * (145.8e3 + new.Ws) / (145.8e3 + c.Ws)   # pig + slag [ASSUMPTION: per kg liquid]
    if comp0:
        cm = dict(comp0)
        for k in ("SiO2", "CaO", "MgO", "Al2O3"):
            cm[k] = comp0[k] + dore[k]
        cm["SiO2"] += dW_lime * LIME["SiO2"]
        cm["CaCO3"] = comp0["CaCO3"] * lime_ratio
        cm["W_slag"] = comp0["W_slag"] + dslag
        new.comp = cm
    # ore size and particle number (stages.set_ore_diameter, with the new bed fractions)
    # (changes relative to furnace A, so that the furnace A mix gives back the furnace A case exactly)
    d0 = c.d_ore if c.d_ore > 0 else c.dp
    new.d_ore = d0 * pn["d"] / pa["d"]
    X0 = 1.0 - c.X_coke - c.X_lime
    X_ore = 1.0 - new.X_coke - new.X_lime
    hm = lambda Xo, d, Xc, Xl: 1.0 / (Xo / d + Xc / c.dc + Xl / c.dL)
    new.dp = c.dp * hm(X_ore, new.d_ore, new.X_coke, new.X_lime) / hm(X0, d0, c.X_coke, c.X_lime)
    new.N_ore = c.N_ore * (X_ore / X0) * (d0 / new.d_ore) ** 3
    if level3:
        new.T_melt = pn["Td"] + 273.15
    if level2:
        scale = new.d_ore / pn["d"]
        new.ore_mix = tuple((m, float(pn["vol_share"][m]), float(MATERIALS[m]["d"] * scale))
                            for m in MATERIALS if pn["vol_share"][m] > 1e-6)
    info = dict(level2=level2, props=pn, ref=pa, ore=ore, W_ore=W_ore, W_lime=W_lime, dslag=dslag, Ws=new.Ws, Fs=Fs, B0=B0,
                V_ore_ratio=V_ore / V_ore_A, level3=level3,
                T_soft=pn["T10"] + 273.15 if level3 else None, T_melt=pn["Td"] + 273.15 if level3 else None)
    return new, info


def apply_2d(c2, mix, level3=False, level2=False):
    """Case2D of furnace A with another ferrous mix (charge volume per charge scaled with the ore bed volume)."""
    base, info = apply(c2.base, mix, level3, level2)
    new = replace(c2)
    new.base = base
    new.V_ore = c2.V_ore * (base.Fs * (1.0 - base.X_coke)) / (c2.base.Fs * (1.0 - c2.base.X_coke))
    new.rho_coke_bed = c2.rho_coke_bed * c2.base.Fs / base.Fs
    if level3:
        new.T_soft = info["T_soft"]
    return new, info
