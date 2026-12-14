"""
Basic thermodynamics: enthalpy, entropy, Gibbs energy, and wüstite reduction equilibria.

All functions take temperature in KELVIN and accept NumPy arrays (vectorised),
so Monte Carlo runs are fast.

Enthalpy convention: NASA "absolute" enthalpy, i.e. the enthalpy of formation at 298.15 K
plus sensible heat. Elements in their standard state (graphite C, solid Fe, H2, O2, N2)
are 0 at 298.15 K. With this convention, reaction heats are included automatically
when the enthalpies of inlet and outlet streams are summed.
"""
import numpy as np

from .thermo_data import SEGMENTS

R = 8.314462618  # J/(mol K)
T0 = 298.15      # K, reference temperature

# Molar masses [g/mol]
MW = {
    "C": 12.011, "H2": 2.016, "O": 15.999, "O2": 31.998, "N2": 28.014,
    "CO": 28.010, "CO2": 44.009, "H2O": 18.015,
    "Fe": 55.845, "FeO": 71.844, "Fe2O3": 159.687, "Si": 28.086, "SiO2": 60.084,
}
# Non-stoichiometric wüstite Fe0.947O (the form of wüstite present in the furnace)
X_WUS = 0.947
MW["Fe0.947O"] = X_WUS * MW["Fe"] + MW["O"]
DHF_WUS = -266.27e3   # J/mol Fe0.947O, NIST-JANAF
NM3 = 22.414           # L/mol -> 1 kmol ideal gas = 22.414 Nm3 (0 °C, 1 atm)


def _nasa_h_rt(T, model, a):
    """H/(R T) for one NASA polynomial segment."""
    if model == "NASA7":
        a1, a2, a3, a4, a5, a6, _a7 = a
        return a1 + a2 * T / 2 + a3 * T**2 / 3 + a4 * T**3 / 4 + a5 * T**4 / 5 + a6 / T
    a1, a2, a3, a4, a5, a6, a7, b1, _b2 = a
    return (-a1 / T**2 + a2 * np.log(T) / T + a3 + a4 * T / 2 + a5 * T**2 / 3
            + a6 * T**3 / 4 + a7 * T**4 / 5 + b1 / T)


def _nasa_s_r(T, model, a):
    """S/R for one NASA polynomial segment."""
    if model == "NASA7":
        a1, a2, a3, a4, a5, _a6, a7 = a
        return a1 * np.log(T) + a2 * T + a3 * T**2 / 2 + a4 * T**3 / 3 + a5 * T**4 / 4 + a7
    a1, a2, a3, a4, a5, a6, a7, _b1, b2 = a
    return (-a1 / (2 * T**2) - a2 / T + a3 * np.log(T) + a4 * T + a5 * T**2 / 2
            + a6 * T**3 / 3 + a7 * T**4 / 4 + b2)


def _evaluate(species, T, fn):
    segs = SEGMENTS[species]
    T = np.asarray(T, dtype=float)
    lo, hi = segs[0][0], segs[-1][1]
    Tc = np.clip(T, lo, hi)  # outside the data range: evaluate at the limit (H() extrapolates linearly)
    out = np.zeros_like(Tc)
    for k, (tmin, tmax, model, a) in enumerate(segs):
        if k == len(segs) - 1:
            mask = Tc >= tmin
        else:
            mask = (Tc >= tmin) & (Tc < tmax)
        if k == 0:
            mask = mask | (Tc < tmin)
        if np.any(mask):
            out = np.where(mask, fn(np.where(mask, Tc, tmin + 1.0), model, a), out)
    return out, Tc


def H(species, T):
    """Absolute enthalpy [J/mol] at temperature T [K]."""
    if species == "Fe0.947O":
        # enthalpy of formation of non-stoichiometric wüstite + sensible heat of FeO
        return DHF_WUS + (H("FeO", T) - H("FeO", T0))
    T = np.asarray(T, dtype=float)
    v, Tc = _evaluate(species, T, _nasa_h_rt)
    h = v * R * Tc
    out = T != Tc
    if np.any(out):
        # outside the data range: linear extrapolation with the heat capacity at the range limit
        # (keeps energy balances exactly closed even for unphysical trial temperatures)
        v1, T1 = _evaluate(species, Tc + np.where(T < Tc, 1.0, -1.0), _nasa_h_rt)
        cp = np.abs(v1 * R * T1 - h)
        h = h + cp * (T - Tc)
    return h


def S(species, T):
    """Standard entropy [J/(mol K)]."""
    v, _ = _evaluate(species, T, _nasa_s_r)
    return v * R


def G(species, T):
    """Standard Gibbs energy [J/mol]."""
    T = np.asarray(T, dtype=float)
    return H(species, T) - T * S(species, T)


def dH(species, T):
    """Sensible heat H(T) - H(298.15 K) [J/mol]."""
    return H(species, T) - H(species, T0)


# ---------------------------------------------------------------------------
# Fe / wüstite equilibrium with gas
# ---------------------------------------------------------------------------
# IMPORTANT: the NASA "FeO(s)" data describe hypothetical stoichiometric FeO and give
# a wrong equilibrium (about 84% CO at 1000 °C, whereas Baur-Glaessner gives
# about 71%). The Gibbs energy of formation of wüstite is therefore taken from
# experimental measurements:
#   ΔG°f (866-1184 K)  = -251480 - 18,100 T + 10,187 T lnT   J/mol
#   ΔG°f (1184-1340 K) = -286248 + 181,419 T - 13,858 T lnT  J/mol
# (On the Gibbs energy of formation of wustite, Metall. Trans. B, Springer)
# for the reaction  x Fe + 1/2 O2 = FexO  (iron-saturated wüstite).
# Check: 71.0% CO and 59.7% H2 at 1000 °C; the CO and H2 curves cross
# at about 820 °C. Both agree with the Baur-Glaessner diagram.
T_WUS_MIN, T_WUS_MAX = 866.0, 1340.0


def dGf_wustite(T):
    """Gibbs energy of formation of wüstite [J/mol O], valid 866-1340 K (clipped outside)."""
    T = np.clip(np.asarray(T, dtype=float), T_WUS_MIN, T_WUS_MAX)
    low = -251480.0 - 18.100 * T + 10.187 * T * np.log(T)
    high = -286248.0 + 181.419 * T - 13.858 * T * np.log(T)
    return np.where(T < 1184.0, low, high)


def _eta_eq(T, red, ox):
    """Equilibrium oxidation ratio ox/(red+ox) for FexO + red = x Fe + ox."""
    T = np.clip(np.asarray(T, dtype=float), T_WUS_MIN, T_WUS_MAX)
    dG = (G(ox, T) - G(red, T) - 0.5 * G("O2", T)) - dGf_wustite(T)
    K = np.exp(-dG / (R * T))
    return K / (1.0 + K)


def eta_eq_CO(T):
    """CO2/(CO+CO2) in equilibrium with Fe/wüstite at T [K]."""
    return _eta_eq(T, "CO", "CO2")


def eta_eq_H2(T):
    """H2O/(H2+H2O) in equilibrium with Fe/wüstite at T [K]."""
    return _eta_eq(T, "H2", "H2O")


# ---------------------------------------------------------------------------
# Lumped materials (mixtures) not in the NASA database
# ---------------------------------------------------------------------------
def h_slag_liquid(T_C):
    """Heat content of liquid slag relative to 25 °C [kJ/kg].

    Linear approximation: 1700 kJ/kg at 1500 °C, liquid cp 1.2 kJ/(kg K).
    The literature gives 1260-1880 kJ/kg for slag at 1400-1550 °C. A constant error
    in this value is absorbed by the lower-zone heat-loss calibration.
    """
    return 1700.0 + 1.2 * (np.asarray(T_C, dtype=float) - 1500.0)


def h_gangue_solid(T_C):
    """Heat content of solid slag-forming oxides relative to 25 °C [kJ/kg].

    Mean cp 1.05 kJ/(kg K) for a solid CaO-SiO2-Al2O3-MgO mixture.
    """
    return 1.05 * (np.asarray(T_C, dtype=float) - 25.0)


def dh_solution_C(wC_pct):
    """Heat of solution C(graphite) -> C dissolved in liquid iron [J/mol C].

    Steelmaking (BOF) heat-of-solution table: 451.33 + 31·%C kcal per kg C.
    """
    kcal_per_kg = 451.33 + 31.0 * wC_pct
    return kcal_per_kg * 4.184 * MW["C"]  # kcal/kg -> J/mol


def dh_solution_Si(wC_pct, wSi_pct):
    """Heat of solution Si(liquid) -> Si dissolved in liquid iron [J/mol Si].

    Steelmaking (BOF) heat-of-solution table: -1246.17 + 80·%C + 34·%Si kcal per kg Si.
    """
    kcal_per_kg = -1246.17 + 80.0 * wC_pct + 34.0 * wSi_pct
    return kcal_per_kg * 4.184 * MW["Si"]
