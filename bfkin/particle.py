"""
Reduction of ONE particle of pellet, sinter or lump ore in a fixed gas (isothermal), with the same one-interface
unreacted-core rate law as R1 / R5 of the furnace model (kinetic1d.rates):

  rate = pi d^2 c_t (x - x_e) / [ 1/k_f + (d/2)((1-F)^(-1/3) - 1)/D_e + 1/((1-F)^(2/3) k (1 + 1/K)) ]

Stages hematite -> magnetite (F < 0.111), magnetite -> wustite (< 0.333), wustite -> iron, as in Muchi (1967)
(equilibrium constants K1 of Muchi Eqs. 14-18, smoothed as in the furnace model).

Kinetic parameters per material (KINETICS):
  * "muchi"  : k = 347 exp(-3460/t) m/h, D_e = D_CO-CO2 * e_v * xi (Muchi 1967; the furnace model's ore rate, from
               data on hematite pellets). Used for pellets.
  * "sinter" : Usui et al., ISIJ Int. 31 (1991) 425, method (b) - the one the authors recommend for a packed bed or a
               blast furnace: k_c Eqs. (6-b), (7), (8), (9); D_e Eqs. (10-b), (11), (12) (cm/s, cm2/s, R in cal/mol K),
               one value per stage.
  * "lump"   : the pellet rate with k and D_e times LUMP_A exp(LUMP_B (1 - 1173.15/t)) (kinetic1d), fitted to the
               lump-ore curves of Heikkila et al. (Univ. Oulu, Fig. 3) [CALIBRATED]; fit_lump2() reproduces the fit.
The kinetics are kinetic1d.material_kD, the same functions the furnace model uses.
The H2 part (small in these tests) uses Muchi's R5 kinetics for every material. Gas film: Sh = 2 (still gas)
[ASSUMPTION]; reducible oxygen and apparent density: see HEIKKILA below.
"""
import math

import numpy as np

from . import kinetic1d as K

RCAL = 1.987          # cal/(mol K), Usui et al. 1991
CM_S = 36.0           # cm/s  -> m/h
CM2_S = 0.36          # cm2/s -> m2/h


def _sig(u):
    return 0.5 * (1.0 + math.tanh(u))


# Heikkila et al. (Univ. Oulu repository copy, fe202101252625): Table 1 (Fe_tot, FeO wt %), particle sizes (Sect. 2),
# Table 2 gas (mole fractions), reducible O by their Eq. (2) denominator 0.430 Fe_tot - 0.111 FeO (wt % O).
HEIKKILA = dict(
    sizes={"pellet": 11.25e-3, "sinter": 14.25e-3, "lump": 28.5e-3},            # midpoints of 10-12.5, 12.5-16, 25-32 mm
    O_wt={"pellet": 0.430 * 64.59 - 0.111 * 0.10, "sinter": 0.430 * 56.30 - 0.111 * 6.80,
          "lump": 0.430 * 67.92 - 0.111 * 4.60},
    rho={"pellet": 5240.0 * (1 - 0.25), "sinter": 3800.0, "lump": 5240.0 * (1 - 0.25)},
    # kg/m3: sinter apparent density 3.8 g/cm3 (Usui 1991 Table 1); pellet and lump: hematite 5.24 g/cm3 with the
    # model's ore porosity 0.25 [ASSUMPTION]
    gas={700: (0.270, 0.170, 0.028, 0.017), 800: (0.295, 0.145, 0.0295, 0.0145),
         900: (0.320, 0.120, 0.031, 0.012), 1000: (0.420, 0.020, 0.037, 0.003)},   # CO, CO2, H2, H2O
)


def params(kind, t, F, lump_factor=None):
    """(k, D_e) of the CO reduction, m/h and m2/h: kinetic1d.material_kD (the furnace model's own functions)."""
    from types import SimpleNamespace
    eps_p = 0.25
    ev = 0.53 + 0.47 * eps_p; xi = 0.238 * eps_p + 0.04
    sT = _sig((t - K.T_848) / K.W_T)
    dco = 2.592e-6 * t ** 1.78 * ((1 - sT) + sT * t ** 0.22)
    c = SimpleNamespace(k1_A=0.0)
    if kind == "lump" and lump_factor is not None:        # used by fit_lump only
        k, D = K.material_kD("pellet", c, t, F, math, _sig, dco * ev * xi)
        return k * lump_factor, D * lump_factor
    return K.material_kD(kind, c, t, F, math, _sig, dco * ev * xi)


def rate(kind, t, F, x, y, w, v, d, lump_factor=None):
    """kgmol O / h per particle (CO part + H2 part), 1 atm."""
    Fc = min(max(F, 0.0), 0.999999)
    ct = 273.0 / (22.4 * t)
    shell = (d / 2.0) * ((1.0 - Fc) ** (-1.0 / 3.0) - 1.0)
    surf = (1.0 - Fc) ** (2.0 / 3.0)
    A = math.pi * d * d
    k, D = params(kind, t, Fc, lump_factor)
    K1 = math.exp(min(float(K.ln_k_staged(K.K1_COEF, t, Fc, _sig)), 700.0))
    xe = (x + y) / (1.0 + K1)
    sT = _sig((t - K.T_848) / K.W_T)
    dco = 2.592e-6 * t ** 1.78 * ((1 - sT) + sT * t ** 0.22)
    kf1 = 2.0 * dco / d
    r1 = A * ct * (x - xe) / (1.0 / kf1 + shell / D + 1.0 / (surf * k * (1.0 + 1.0 / K1)))
    # H2 (Muchi R5 kinetics for all materials)
    K5 = math.exp(K.ln_k5_muchi(t, _sig))
    we = (w + v) / (1.0 + K5)
    k5 = t * ((1 - sT) * 102.78 * math.exp(-14900.0 / (K.RG * t)) + sT * 82.50 * math.exp(-15300.0 / (K.RG * t)))
    eps_p = 0.25
    Dh = 3.960e-6 * t ** 1.78 * (0.53 + 0.47 * eps_p) * (0.238 * eps_p + 0.04)
    kf5 = 2.0 * 3.960e-6 * t ** 1.78 / d
    r5 = A * ct * (w - we) / (1.0 / kf5 + shell / Dh + 1.0 / (surf * k5 * (1.0 + 1.0 / K5)))
    return max(r1, 0.0) + max(r5, 0.0)


def curve(kind, T_C, minutes, d=None, lump_factor=None, gas=None):
    """Fractional reduction F(t) of one particle in the Heikkila test gas at T_C (degC); minutes: output times."""
    d = d or HEIKKILA["sizes"][kind]
    x, y, w, v = gas or HEIKKILA["gas"][int(T_C)]
    nO = HEIKKILA["rho"][kind] * HEIKKILA["O_wt"][kind] / 100.0 / 16.0 * math.pi / 6.0 * d ** 3   # kgmol O
    t = T_C + 273.15
    F, tm, out = 0.0, 0.0, []
    dt = 0.05
    for m in sorted(minutes):
        while tm < m - 1e-9:
            h = min(dt, m - tm)
            k1 = rate(kind, t, F, x, y, w, v, d, lump_factor) / nO
            k2 = rate(kind, t, min(F + 0.5 * h / 60 * k1, 1.0), x, y, w, v, d, lump_factor) / nO
            F = min(F + h / 60.0 * k2, 1.0)
            tm += h
        out.append(F)
    return np.array(out)


def fit_lump2(data, tgrid):
    """Two-parameter fit of the lump-ore factor a exp(b (1 - 1173.15/t)) to the lump curves (rms in % points)."""
    def err(a, b):
        e, n = 0.0, 0
        for T, cur in data.items():
            t = float(T) + 273.15
            m = curve("lump", float(T), tgrid, lump_factor=a * math.exp(b * (1 - 1173.15 / t))) * 100
            ex = np.array([np.nan if v is None else v for v in cur["L"]]); ok = ~np.isnan(ex)
            e += float(np.sum((m[ok] - ex[ok]) ** 2)); n += int(ok.sum())
        return math.sqrt(e / n)
    best = None
    for a in np.exp(np.linspace(np.log(0.2), np.log(4.0), 16)):
        for b in np.linspace(0.0, 12.0, 13):
            r = err(a, b)
            if best is None or r < best[0]:
                best = (r, float(a), float(b))
    return best


def fit_lump(data, tgrid):
    """Factor on k and D_e of the lump ore so that lump / pellet (model) matches lump / pellet (Heikkila Fig. 3)."""
    best = None
    for f in np.exp(np.linspace(np.log(0.03), np.log(3.0), 61)):
        err = 0.0
        for T, cur in data.items():
            Lm = curve("lump", float(T), tgrid, lump_factor=f) * 100
            Pm = curve("pellet", float(T), tgrid) * 100
            Le = np.array([np.nan if v is None else v for v in cur["L"]])
            Pe = np.array([np.nan if v is None else v for v in cur["P"]])
            ok = ~np.isnan(Le) & ~np.isnan(Pe) & (Pe > 1)
            err += float(np.nansum((Lm[ok] / np.maximum(Pm[ok], 1e-3) - Le[ok] / Pe[ok]) ** 2))
        if best is None or err < best[1]:
            best = (float(f), err)
    return best
