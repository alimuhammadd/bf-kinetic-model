"""
One-dimensional kinetic blast-furnace model (stock line -> tuyere level).

Reference model: I. Muchi, "Mathematical Model of Blast Furnace", Trans. ISIJ 7 (1967) 223-237,
with the optional gas-pressure correction of J. Yagi & I. Muchi, Trans. ISIJ 10 (1970) 392-405.

What is computed (all averaged over the furnace cross section, as in Muchi 1967):
    T   gas temperature              t    solid temperature
    fs  fractional reduction of ore  fl   fractional decomposition of limestone
    x, y, w, v   molar fractions of CO, CO2, H2, H2O      F  gas flow rate (Nm3/h)
    p   gas pressure                 rho  gas density at standard state   rho_b  apparent bulk density

Governing equations: Muchi (1967) Eqs. (66)-(77): heat balance of gas and solid, material balances
for CO, CO2, H2 (H2O from the H balance), ore reduction, limestone decomposition, solid mass, and the
Ergun equation. Overall rates R1*-R6* follow Eqs. (6), (23), (31), (41), (48), (56); the water-gas shift
reaction (62) is kept at equilibrium (Muchi's assumption).

Units inside this module follow the paper so that every correlation can be used exactly as printed:
m, hr, kgmol, kcal, K; pressure in kgf/m2 ("Kg/m2" in the paper).

NUMERICAL METHOD (differs from the paper, same equations): Muchi integrated downward from the stock
line with Runge-Kutta-Gill, starting from top-gas values taken from an overall balance. Marching a
counter-current exchanger in one direction amplifies errors exponentially wherever the solid heat
capacity flow exceeds the gas one (lower shaft and bosh). Here the steady two-point boundary value
problem is solved instead: solids enter at the top, gas enters at the tuyere level (raceway gas).
run() -> solve_transient(): pseudo-transient method of lines (solids move down with their real velocity,
gas moves up with an artificial one; box scheme, stiff BDF integrator, banded Jacobian) marched until
nothing changes. solve() (alternating sweeps) is kept only as a cheap starting profile. Consequence: the
top gas temperature and composition are model RESULTS, not inputs, which makes the comparison with the
measured top gas a genuine test of the model. The switches of the printed model (reduction stages, the
848 K limit, melting at 1673 K) are smoothed over small widths so that the steady problem is solvable.
"""
from dataclasses import dataclass, field, replace
import math
import numpy as np

from . import thermo as th

# numpy >= 2.0 renamed trapz -> trapezoid; support both (requirements allow numpy 1.24+)
trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

RG = 1.987            # kcal/(kgmol K)
RP = 0.08206          # atm m3/(kgmol K)
P_ATM = 10332.3       # kgf/m2 per atm
GC = 9.80665 * 3600.0 ** 2   # kg m /(kgf h2)
T_STD = 273.15
KCAL = 4184.0         # J per kcal
T_848 = 848.0         # wüstite stability limit used by Muchi (K)

# molar masses (kg/kgmol) of the gas species, order: CO, CO2, H2, H2O, N2
GAS = ("CO", "CO2", "H2", "H2O", "N2")
MW = np.array([28.010, 44.009, 2.016, 18.015, 28.014])


# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------
@dataclass
class Geometry1D:
    """Inner profile from the stock line (z = 0) down to the tuyere level (z = H). Lengths in m."""
    D0: float          # diameter at the stock line
    Db: float          # belly diameter
    D1: float          # hearth (tuyere-level) diameter
    Ls: float          # stock line -> top of belly (end of shaft)
    Lsb: float         # stock line -> bottom of belly (start of bosh)
    Lbe: float         # stock line -> bottom of bosh
    H: float           # stock line -> tuyere level
    z_pts: tuple = ()  # optional general profile: depths below the stock line (m) ...
    D_pts: tuple = ()  # ... and the diameters there (m); used instead of the five-point profile if given

    def diameter(self, z):
        z = np.asarray(z, dtype=float)
        if len(self.z_pts):
            return np.interp(z, self.z_pts, self.D_pts)
        return np.interp(z, [0.0, self.Ls, self.Lsb, self.Lbe, self.H],
                         [self.D0, self.Db, self.Db, self.D1, self.D1])

    def area(self, z):
        return np.pi * self.diameter(z) ** 2 / 4.0


@dataclass
class Case1D:
    """Operating data for one furnace (the names follow Muchi's nomenclature)."""
    name: str
    geom: Geometry1D
    Fb: float              # dry blast volume (Nm3/min)
    humidity: float        # g H2O per Nm3 dry blast
    Tb: float              # blast temperature (K)
    p_top: float           # absolute top pressure (kgf/m2)
    Fs: float              # volume flow of solids (m3 bed/h), constant (Muchi's assumption)
    dp: float              # mean burden particle diameter, Eq. (82) (m)
    dc: float              # coke diameter (m)
    dL: float              # limestone diameter (m)
    rho_b0: float          # bulk density at the top (kg/m3 bed)
    cH0: float             # hematite concentration at the top (kgmol/m3 bed)
    cL0: float             # limestone concentration at the top (kgmol/m3 bed)
    FmH: float             # molar flow of hematite (kgmol/h)
    Cs_a: float            # Cs = Cs_a + Cs_b * t  (kcal/kg K), Eqs. (79)-(80)
    Cs_b: float
    Ws: float              # slag rate (kg/h)
    L_fusion: float        # sum of heats of fusion, Eq. (103) (kcal/h)
    Q_wall_stack: float    # heat loss through the wall between stock line and tuyeres (kcal/h)
    t0: float              # solid temperature at the top of the bed (K), Eq. (89)
    X_coke: float          # volume fraction of coke in the bed
    X_lime: float          # volume fraction of limestone in the bed
    N_ore: float           # number of iron-ore particles per m3 bed
    # parameters that Muchi did not print; literature values (see DATA_SOURCES / handbook)
    eps: float = 0.40      # bed voidage (default; furnaces A and D use 0.30, fitted, see DATA_SOURCES.md)
    phi: float = 0.64      # shape factor (Kuwabara & Muchi 1977)
    eps_p: float = 0.25    # ore porosity (range of the data in Muchi Fig. 2)
    rho_c: float = 1000.0  # apparent density of coke (kg/m3)
    rho_slag: float = 2600.0
    rho_wus: float = 4700.0   # liquid wüstite density (kg/m3)
    T_we: float = 305.0    # cooling-water exit temperature (K)
    T_melt: float = 1673.0 # melting temperature of the ore (Muchi: 1400 degC)
    eta_mix: float = 0.25  # T_m = (1-eta) T_flame + eta t_c, Eq. (92) (eta from coke-core size)
    pressure_effect: bool = False   # Yagi & Muchi (1970b): rates and diffusivities scale with the gas pressure
    o2_enrich: float = 0.0          # oxygen enrichment x_O2 (Nm3 O2 per Nm3 blast), Yagi & Muchi (1970b)
    inj_C: float = 0.0              # carbon of the injected oil (kgmol/h)
    inj_H2: float = 0.0             # hydrogen of the injected oil (kgmol H2/h)
    inj_O: float = 0.0              # oxygen of the injectant (kgmol O/h) -> CO in the raceway
    inj_N2: float = 0.0             # nitrogen of the injectant (kgmol N2/h)
    T_inj: float = 350.0            # oil temperature (K), Muchi (1967) Table 5
    k5_staged: bool = False         # K5 by reduction stage (see ln_k5); False = Muchi Eqs. (52), (54) for every stage
    hp_factor: float = 1.0          # multiplier on the gas-solid heat-transfer coefficient (sensitivity studies)
    k5_factor: float = 1.0          # multiplier on the H2 reduction rate R5, used to set the top H2 utilisation (1970a Sec. IV)
    d_ore: float = 0.0              # ore particle diameter d_p1 (m) used in R1, R5 (Yagi & Muchi 1970b);
                                    # 0 -> mean diameter dp (Muchi 1967)
    fs0: float = 0.0                # fractional pre-reduction of the ore at the stock line, Yagi & Muchi (1970b)
    ore_mix: tuple = ()             # reduction rate per ferrous material (burden.py level 2): ((kind, volume share
                                    # of the ore, diameter m), ...), kind "pellet" | "sinter" | "lump"; () -> one ore
    # --- Yagi & Muchi (1970a), Trans. ISIJ 10:181 ("Improved mathematical model")
    silica_reduction: bool = False  # R8: SiO2(slag) + 2C = Si + 2CO, Eqs. (3)-(4)
    w_SiO2_slag: float = 0.34       # mass fraction of SiO2 in the slag (Muchi 1967 Table 1: A 0.335, D 0.348)
    shift_kinetics: str = "equilibrium"   # "equilibrium" (Muchi 1967), "yagi1970" (Eqs. 6-8 as printed),
                                          # "yagi1970_K7" (forward Eq. 6, backward from K7)
    hp_fixed: float = 0.0           # kcal/(m2 h K); > 0 replaces the correlation (Yagi & Muchi 1970b, Fig. 15)
    hp_correlation: str = "single"  # gas-solid heat transfer: "single" particle, Eq. (12), or "packed" bed, Eq. (13)
    cs_model: str = "linear"        # solid specific heat: "linear" (Muchi Eqs. 79-80) or "components"
                                    # (Yagi & Muchi 1970a Eqs. 18-38 with the local composition of the burden)
    comp: dict = field(default_factory=dict)
    cs_ref: str = "degC"              # components: "K" = Eq. (18) of Yagi & Muchi (1970b) as printed (t in K);
                                    # "degC" = enthalpy Cs (t - 273.15), consistent with mean cp from 0 degC   # charge composition for cs_model="components" (kg/h of each species)
    # --- Yagi & Muchi (1970b), Trans. ISIJ 10:392 (parameter studies)
    k1_A: float = 0.0               # if > 0: k1 = exp(k1_A - k1_E/(R t)) (m/h), Eqs. (32)-(36) instead of Muchi's
    k1_E: float = 0.0
    k2_A: float = 2.99e13           # k2 = k2_A exp(-k2_E/(R t)) (m3/kg h), solution loss
    k2_E: float = 80000.0
    C_SiMn: float = 0.0             # kgmol C/h used to reduce the Si and Mn found in the hot metal (lumped);
                                    # the CO joins the bosh gas. Not used together with silica_reduction for Si
    Q_SiMn: float = 0.0             # kcal/h taken from the bosh gas by that reduction (prediction mode only)
    hearth_dr: bool = True          # iron oxide left unreduced at the tuyere level is reduced by carbon below it
                                    # (mass-balance completion of this program; Muchi's furnaces: fs > 0.96 there)
    T_m_fixed: float = 0.0          # if > 0: gas temperature at the tuyere level imposed (K)
    t_c_ref: float = 0.0            # if > 0: coke temperature used in Eq. (92) (else the computed one)


# ---------------------------------------------------------------------------
# Property correlations (all from Muchi 1967 unless stated)
# ---------------------------------------------------------------------------
def gas_cp(x, y, w, v, T):
    """Mean specific heat of the gas (kcal/kg K), Eq. (78), and dC/dT."""
    S1 = 6.50 + 0.60 * x + 4.00 * y + 0.12 * w + 0.66 * v
    S2 = (1.00 + 0.20 * x + 1.40 * y - 0.19 * w + 1.58 * v) * 1e-3
    M = 28.0 + 16.0 * y - 26.0 * w - 10.0 * v
    C = (S1 + S2 * T - 2.00e5 * y / T ** 2) / M
    dC = (S2 + 4.00e5 * y / T ** 3) / M
    return C, dC


def viscosity(T):
    """Gas viscosity (kg/m h), Eq. (74)."""
    return 4.960e-3 * T ** 1.5 / (T + 103.0)


def conductivity(T):
    """Gas thermal conductivity (kcal/m h K). N2-like: 0.0242 W/m K (T/273)^0.8 (not given by Muchi)."""
    return 0.0242 * (T / 273.0) ** 0.8 * 0.8598


def rho_std(x, y, w, v):
    """Gas density at standard state (kg/Nm3), Eq. (75)."""
    return 1.2507 + 0.7261 * y - 1.1614 * w - 0.4471 * v


def K7_eq(T):
    """Water-gas shift CO + H2O = CO2 + H2: K7 = y w / (x v), Eq. (63)."""
    return np.exp(4355.0 / T - 3.8207)


DH2, DH3, DH4, DH6, DH7 = 40.8e3, 31.13e3, 42.5e3, 31.5e3, -9.84e3   # kcal/kgmol, Muchi (1967) Sect. III-2
# R8 SiO2 + 2C = Si + 2CO: from the NASA enthalpies of thermo.py at 1800 K (Muchi/Yagi give no value)
DH8 = 168.5e3


# ---------------------------------------------------------------------------
# Overall reaction rates (kgmol per m3 bed per h) - vectorised (NumPy arrays over the grid)
# ---------------------------------------------------------------------------
def _sigv(u):
    return 0.5 * (1.0 + np.tanh(u))


def rates(c: Case1D, T, t, x, y, w, v, fs, fl, m_melt, P_atm, G):
    """Overall rates R1*..R6* (kgmol/m3 bed h) on arrays; identical equations to rates_s()."""
    eps, phi = c.eps, c.phi
    P = P_atm if c.pressure_effect else np.ones_like(T)
    rho_act = (1.2507 + 0.7261 * y - 1.1614 * w - 0.4471 * v) * T_STD / T * P_atm
    mu = 4.960e-3 * T ** 1.5 / (T + 103.0)
    conc_t = 273.0 * P / (22.4 * t)
    fsc = np.clip(fs, 0.0, 0.999999)
    flc = np.clip(fl, 0.0, 0.999999)

    def kf(D, d):
        return D / d * (2.0 + 0.55 * np.sqrt(d * G / mu) * (mu / (rho_act * D)) ** (1.0 / 3.0))

    def dco(T_):
        sT = _sigv((T_ - T_848) / W_T)
        return 2.592e-6 * T_ ** 1.78 * ((1 - sT) + sT * T_ ** 0.22) / P

    def eff(m):
        m = np.maximum(m, 1e-3)
        return 3.0 * (m / np.tanh(m) - 1.0) / (m * m)

    ev = 0.53 + 0.47 * c.eps_p
    xi = 0.238 * c.eps_p + 0.04
    d1 = c.d_ore if c.d_ore > 0 else c.dp      # Muchi (1967): mean diameter d_p; Yagi & Muchi (1970b): ore d_p1
    shell = (d1 / 2.0) * ((1.0 - fsc) ** (-1.0 / 3.0) - 1.0)
    surf = (1.0 - fsc) ** (2.0 / 3.0)
    a_ore = np.pi * d1 ** 2 / phi * c.N_ore
    # R1
    sT = _sigv((t - T_848) / W_T)
    lnK1 = ln_k_staged(K1_COEF, t, fsc, _sigv)
    K1 = np.exp(np.minimum(lnK1, 700.0))
    rf = fsc / (fsc + 0.01)
    xe = (x + y) / (1.0 + K1)
    if c.ore_mix:                                   # one rate per ferrous material (burden.py, level 2)
        R1 = 0.0
        for kind, share, di in c.ore_mix:
            ki, Di = material_kD(kind, c, t, fsc, np, _sigv, dco(t) * ev * xi)
            sh_i = (di / 2.0) * ((1.0 - fsc) ** (-1.0 / 3.0) - 1.0)
            a_i = np.pi * di ** 2 / phi * c.N_ore * share * (d1 / di) ** 3
            R1 = R1 + a_i * (x - xe) / (1.0 / kf(dco(T), di) + sh_i / Di + 1.0 / (surf * ki * (1.0 + 1.0 / K1)))
        R1 = (1.0 - m_melt) * conc_t * R1
    else:
        den1 = (1.0 / kf(dco(T), d1) + shell / (dco(t) * ev * xi)
                + 1.0 / (surf * k1_rate(c, t, np) * (1.0 + 1.0 / K1)))
        R1 = (1.0 - m_melt) * a_ore * conc_t * (x - xe) / den1
    R1 = R1 * (rf + (1.0 - rf) * _sigv(R1 / 1e-3))      # reverse (re-oxidation) damped by rf; smooth switch
    # R5
    K5 = np.exp(np.minimum(ln_k5(c, t, fsc, _sigv), 700.0))
    we = (w + v) / (1.0 + K5)
    k5 = t * ((1 - sT) * 102.78 * np.exp(-14900.0 / (RG * t)) + sT * 82.50 * np.exp(-15300.0 / (RG * t)))
    den5 = (1.0 / kf(3.960e-6 * T ** 1.78 / P, d1) + shell / (3.960e-6 * t ** 1.78 / P * ev * xi)
            + 1.0 / (surf * k5 * (1.0 + 1.0 / K5)))
    R5 = c.k5_factor * a_ore * conc_t * (w - we) / den5
    R5 = R5 * (rf + (1.0 - rf) * _sigv(R5 / 1e-3))
    # R3
    k3 = 4.66e4 * np.exp(-53300.0 / (RG * t))
    ox = 3.0 * c.FmH * (1.0 - fsc)
    cW = ox / (c.Ws / c.rho_slag + 71.85 * ox / c.rho_wus)
    beta = 0.078 * 6.0 * (1.0 - eps) / (phi * c.dc)
    R3 = m_melt * k3 * beta * cW * cW
    # coke reactions R2, R6
    Nc = (1.0 - eps) * c.X_coke / (np.pi / 6.0 * c.dc ** 3)
    a_coke = np.pi * c.dc ** 2 / phi * Nc
    xi_c = 0.04 + 0.238 * 0.45
    k2 = c.k2_A * np.exp(-c.k2_E / (RG * t))
    E2 = eff((c.dc / 2.0) * np.sqrt(c.rho_c * k2 / (2.236e-6 * t ** 1.78 / P * 0.45 * xi_c)))
    R2 = a_coke * conc_t * y / (1.0 / kf(2.236e-6 * T ** 1.78 / P, c.dc)
                                + 6.0 / (c.dc * c.rho_c * np.maximum(E2 * k2, 1e-30)))
    k6 = 4.83e4 * t * np.exp(-17311.0 / t)
    E6 = eff((c.dc / 2.0) * np.sqrt(c.rho_c * k6 / (6.620e-2 * 1.500e-6 * t ** 1.78 / P)))
    R6 = a_coke * conc_t * v / (1.0 / kf(1.500e-6 * T ** 1.78 / P, c.dc)
                                + 6.0 / (c.dc * c.rho_c * np.maximum(E6 * k6, 1e-30)))
    # R4
    NL = (1.0 - eps) * c.X_lime / (np.pi / 6.0 * c.dL ** 3)
    K4 = 10.0 ** (-8202.5 / t + 7.0099)
    ce = K4 / (RP * t)
    cb = y * P / (RP * T)          # Muchi 1967: 1 atm; Yagi-Muchi 1970: actual pressure
    evL = 0.702 * 0.20 + 0.298
    Ds4 = 2.236e-6 * t ** 1.78 / P * evL * evL ** 0.41
    k4 = 5.47e6 * np.exp(-40000.0 / (RG * T))
    den4 = (1.0 / kf(2.236e-6 * T ** 1.78 / P, c.dL)
            + c.dL * ((1.0 - flc) ** (-1.0 / 3.0) - 1.0) / (2.0 * Ds4)
            + 1.0 / ((1.0 - flc) ** (2.0 / 3.0) * k4 * RP * t / K4))
    R4 = np.pi * c.dL ** 2 / phi * NL * (ce - cb) / den4
    g4 = flc / (flc + 0.01)
    R4 = R4 * (g4 + (1.0 - g4) * _sigv(R4 / 1e-3))   # re-carbonation limited to CaO formed; smooth switch
    gs = 0.5 * (1.0 + np.tanh((1.0 - fs) / 0.002 - 2.0))
    gl = 0.5 * (1.0 + np.tanh((1.0 - fl) / W_FL - 2.0))
    if np.all(np.asarray(c.cL0) <= 0.0):
        R4 = np.zeros_like(R4)
    # R8 silica reduction by coke in the melt, Yagi & Muchi (1970) Eq. (16): R8 = k8 beta C_SiO2,
    #    k8 = 7.59e4 exp(-62870/(R t)) m/h, beta as for R3, C_SiO2 in kgmol per m3 of slag.
    if c.silica_reduction:
        k8 = 7.59e4 * np.exp(-62870.0 / (RG * t))
        R8 = m_melt * k8 * beta * (c.w_SiO2_slag * c.rho_slag / 60.084)
    else:
        R8 = np.zeros_like(T)
    return dict(R1=R1 * gs, R2=R2, R3=R3 * gs, R4=R4 * gl, R5=R5 * gs, R6=R6, R8=R8)


def _sig(u):
    """Smooth step 0 -> 1 (logistic written with tanh, overflow-safe)."""
    return 0.5 * (1.0 + math.tanh(u))


# Width of the smooth transitions that replace the switches of the printed model (stage boundaries
# of the reduction, the 848 K wüstite limit, melting). Without them the steady problem has jumps and
# the iteration cycles instead of converging. The widths are small compared with the ranges the
# profiles cover (reduction degree 0..1, temperatures 450..2200 K).
W_FS = 0.006      # in fractional reduction
W_T = 8.0         # K, around 848 K
W_MELT = 10.0     # K, around the melting temperature

# Equilibrium constant of the reduction of iron oxide by CO, Muchi (1967) Eqs. 14-18 (= Yagi & Muchi 1970b,
# Eq. 2): ln K1 = A + B/t for the stages (Fe2O3->Fe3O4, Fe3O4->Fe below 848 K, Fe3O4->FeO, FeO->Fe).
K1_COEF = (4.91, 6235.0, -0.7625, 543.3, 2.13, -2050.0, -2.642, 2164.0)


def ln_k_staged(coef, t, fsc, sig):
    """ln K of the stage the ore is in (smoothed between stages and around 848 K). sig: sigmoid function."""
    a1, b1, a2, b2, a3, b3, a4, b4 = coef
    s1 = sig((fsc - 0.111) / W_FS); s2 = sig((fsc - 0.333) / W_FS); sT = sig((t - T_848) / W_T)
    hem = a1 + b1 / t
    low = (1 - s1) * hem + s1 * (a2 + b2 / t)
    high = (1 - s1) * hem + s1 * ((1 - s2) * (a3 + b3 / t) + s2 * (a4 + b4 / t))
    return (1 - sT) * low + sT * high


def k1_rate(c, t, lib):
    """Chemical rate constant of the indirect reduction by CO (m/h): Muchi (1967) 347 exp(-3460/t), or
    exp(k1_A - k1_E/(R t)) for the alternatives of Yagi & Muchi (1970b) Eqs. (32)-(36)."""
    if c.k1_A > 0:
        return lib.exp(c.k1_A - c.k1_E / (RG * t))
    return 347.0 * lib.exp(-3460.0 / t)


# reduction kinetics per ferrous material (level 2 of the burden mix; particle.py checks them against Heikkila et al.)
RCAL = 1.987                      # cal/(mol K), Usui et al. (1991)
LUMP_A, LUMP_B = 0.988, 9.0       # lump ore: pellet rate x LUMP_A exp(LUMP_B (1 - 1173.15/t)), fitted to the lump-ore
                                  # curves of Heikkila et al. (Univ. Oulu, Fig. 3), rms 2.3 % points [CALIBRATED]


def material_kD(kind, c, t, fsc, lib, sig, De_pellet):
    """(k m/h, D_e m2/h) of the CO reduction for a ferrous material. pellet: Muchi (1967) (data on hematite pellets);
    sinter: Usui et al., ISIJ Int. 31 (1991) 425, method (b), Eqs. (6-b), (7)-(9), (10-b), (11), (12), per stage;
    lump: the pellet values times the calibrated factor above."""
    if kind == "sinter":
        ex = lambda a, e: lib.exp(a - e / (RCAL * t))
        s_hot = sig((t - 1003.0) / 10.0)
        lk_hm = (1 - s_hot) * (2.23 - 6.85e3 / (RCAL * t)) + s_hot * (5.57 - 1.25e4 / (RCAL * t))
        lk_mw = 5.04 - 1.08e4 / (RCAL * t)
        lk_wf = 3.17 - 8.06e3 / (RCAL * t)
        lD_m = -0.84 - 3.96e3 / (RCAL * t)
        lD_w = 1.33 - 6.75e3 / (RCAL * t)
        lD_f = 0.88 - 3.49e3 / (RCAL * t)
        s1 = sig((fsc - 0.111) / W_FS); s2 = sig((fsc - 0.333) / W_FS)
        lk = (1 - s1) * lk_hm + s1 * ((1 - s2) * lk_mw + s2 * lk_wf)
        lD = (1 - s1) * lD_m + s1 * ((1 - s2) * lD_w + s2 * lD_f)
        return lib.exp(lk) * 36.0, lib.exp(lD) * 0.36            # cm/s -> m/h, cm2/s -> m2/h
    k, D = k1_rate(c, t, lib), De_pellet
    if kind == "lump":
        f = LUMP_A * lib.exp(LUMP_B * (1.0 - 1173.15 / t))
        k, D = k * f, D * f
    return k, D


def ln_k5_muchi(t, sig):
    sT = sig((t - T_848) / W_T)
    return (1 - sT) * (8.883 - 8475.0 / t) + sT * (1.0837 - 1737.2 / t)


def ln_k5(c, t, fsc, sig):
    """ln K5 (H2O/H2 at equilibrium). Muchi gives K5 only for Fe3O4 -> Fe below 848 K (Eq. 52) and FeO -> Fe above
    (Eq. 54). With k5_staged the two stages he does not give for H2 (Fe2O3 -> Fe3O4, and Fe3O4 -> FeO above 848 K)
    come from K1 of the same stage and the shift equilibrium K7 (K5 = K1/K7, Muchi Eqs. 14-18 and 63), selected by
    the reduction degree as for CO."""
    if not getattr(c, "k5_staged", False):
        return ln_k5_muchi(t, sig)
    a1, b1, a2, b2, a3, b3, a4, b4 = K1_COEF
    lnK7 = 4355.0 / t - 3.8207
    s1 = sig((fsc - 0.111) / W_FS); s2 = sig((fsc - 0.333) / W_FS); sT = sig((t - T_848) / W_T)
    hem = a1 + b1 / t - lnK7
    low = (1 - s1) * hem + s1 * (8.883 - 8475.0 / t)
    high = (1 - s1) * hem + s1 * ((1 - s2) * (a3 + b3 / t - lnK7) + s2 * (1.0837 - 1737.2 / t))
    return (1 - sT) * low + sT * high


W_FL = 0.01     # width of the smooth stop of limestone decomposition at fl = 1 (numerical, see _stop)


def _stop(f, d=0.002):
    """Smooth factor that brings a conversion rate to zero at f = 1 (no conversion beyond 100 %):
    1 for f < 0.98, about 0.02 at f = 1, 0 beyond (smooth, so that Newton's method works)."""
    return 0.5 * (1.0 + math.tanh((1.0 - f) / d - 2.0))


def lnK1_s(t, fs):
    """Smoothed ln K1 (Muchi Eqs. 14-18)."""
    a = 4.91 + 6235.0 / t                 # Fe2O3 -> Fe3O4
    lo = -0.7625 + 543.3 / t              # Fe3O4 -> Fe (below 848 K)
    m2 = 2.13 - 2050.0 / t                # Fe3O4 -> FeO
    m3 = -2.642 + 2164.0 / t              # FeO -> Fe
    s1 = _sig((fs - 0.111) / W_FS)
    s2 = _sig((fs - 0.333) / W_FS)
    low = (1 - s1) * a + s1 * lo
    high = (1 - s1) * a + s1 * ((1 - s2) * m2 + s2 * m3)
    sT = _sig((t - T_848) / W_T)
    return (1 - sT) * low + sT * high


def dH1_s(t, fs):
    s1 = _sig((fs - 0.111) / W_FS)
    s2 = _sig((fs - 0.333) / W_FS)
    low = (1 - s1) * -7.88e3 + s1 * (7.12e3 + 3 * (-5.45e3)) / 4.0
    high = (1 - s1) * -7.88e3 + s1 * ((1 - s2) * 7.12e3 + s2 * -5.45e3)
    sT = _sig((t - T_848) / W_T)
    return (1 - sT) * low + sT * high


def dH5_s(t, fs):
    s1 = _sig((fs - 0.111) / W_FS)
    s2 = _sig((fs - 0.333) / W_FS)
    low = (1 - s1) * -2.8e3 + s1 * (16.1e3 + 3 * 6.5e3) / 4.0
    high = (1 - s1) * -2.8e3 + s1 * ((1 - s2) * 16.1e3 + s2 * 6.5e3)
    sT = _sig((t - T_848) / W_T)
    return (1 - sT) * low + sT * high


def melt_weight(c, t):
    """Fraction of the ore that has melted (smoothed step at T_melt)."""
    return _sig((t - c.T_melt) / W_MELT)


def melt_cp(c, t, mflow):
    """Apparent heat capacity of melting (kcal/kg K): L/mflow * d(melt_weight)/dt."""
    u = (t - c.T_melt) / W_MELT
    return c.L_fusion / mflow * 0.5 / (W_MELT * math.cosh(u) ** 2) if abs(u) < 30 else 0.0


# Scalar version of the rate expressions for the marching sweep (plain math, ~40x faster than
# NumPy on scalars). Same equations as rates(); the switches are smoothed (see W_FS, W_T, W_MELT).
def rates_s(c: Case1D, T, t, x, y, w, v, fs, fl, m_melt, P_atm, G):
    eps, phi = c.eps, c.phi
    P = P_atm if c.pressure_effect else 1.0
    rho_act = (1.2507 + 0.7261 * y - 1.1614 * w - 0.4471 * v) * T_STD / T * P_atm
    mu = 4.960e-3 * T ** 1.5 / (T + 103.0)
    conc_t = 273.0 * P / (22.4 * t)
    fsc = min(max(fs, 0.0), 0.999999)
    flc = min(max(fl, 0.0), 0.999999)
    d1 = c.d_ore if c.d_ore > 0 else c.dp
    sqrtRe_o = math.sqrt(d1 * G / mu)

    def kf(D, d, sqrtRe):
        return D / d * (2.0 + 0.55 * sqrtRe * (mu / (rho_act * D)) ** (1.0 / 3.0))

    def dco(T_):
        sT = _sig((T_ - T_848) / W_T)
        return 2.592e-6 * T_ ** 1.78 * ((1 - sT) + sT * T_ ** 0.22) / P

    def eff(m):
        if m < 1e-3:
            return 1.0
        return 3.0 * (m / math.tanh(m) - 1.0) / (m * m)

    ev = 0.53 + 0.47 * c.eps_p
    xi = 0.238 * c.eps_p + 0.04
    shell = (d1 / 2.0) * ((1.0 - fsc) ** (-1.0 / 3.0) - 1.0)
    surf = (1.0 - fsc) ** (2.0 / 3.0)
    a_ore = math.pi * d1 ** 2 / phi * c.N_ore
    R1 = R5 = R3 = 0.0
    if True:
        if m_melt < 1.0:
            K1 = math.exp(min(float(ln_k_staged(K1_COEF, t, fsc, _sig)), 700.0))
            xe = (x + y) / (1.0 + K1)
            if c.ore_mix:                           # one rate per ferrous material (burden.py, level 2)
                R1 = 0.0
                for kind, share, di in c.ore_mix:
                    ki, Di = material_kD(kind, c, t, fsc, math, _sig, dco(t) * ev * xi)
                    sh_i = (di / 2.0) * ((1.0 - fsc) ** (-1.0 / 3.0) - 1.0)
                    a_i = math.pi * di ** 2 / phi * c.N_ore * share * (d1 / di) ** 3
                    R1 += a_i * (x - xe) / (1.0 / kf(dco(T), di, math.sqrt(di * G / mu)) + sh_i / Di
                                            + 1.0 / (surf * ki * (1.0 + 1.0 / K1)))
                R1 = (1.0 - m_melt) * conc_t * R1
            else:
                den = (1.0 / kf(dco(T), d1, sqrtRe_o) + shell / (dco(t) * ev * xi)
                       + 1.0 / (surf * k1_rate(c, t, math) * (1.0 + 1.0 / K1)))
                R1 = (1.0 - m_melt) * a_ore * conc_t * (x - xe) / den
            rf_ = fsc / (fsc + 0.01)   # re-oxidation allowed (reversible rate) but damped near fs = 0; smooth switch
            R1 *= rf_ + (1.0 - rf_) * _sig(R1 / 1e-3)
        sT = _sig((t - T_848) / W_T)
        K5 = math.exp(min(float(ln_k5(c, t, fsc, _sig)), 700.0))
        we = (w + v) / (1.0 + K5)
        k5 = t * ((1 - sT) * 102.78 * math.exp(-14900.0 / (RG * t)) + sT * 82.50 * math.exp(-15300.0 / (RG * t)))
        DH2T = 3.960e-6 * T ** 1.78 / P
        den = (1.0 / kf(DH2T, d1, sqrtRe_o) + shell / (3.960e-6 * t ** 1.78 / P * ev * xi)
               + 1.0 / (surf * k5 * (1.0 + 1.0 / K5)))
        R5 = c.k5_factor * a_ore * conc_t * (w - we) / den
        rf_ = fsc / (fsc + 0.01)
        R5 *= rf_ + (1.0 - rf_) * _sig(R5 / 1e-3)
        if m_melt > 0.0:
            k3 = 4.66e4 * math.exp(-53300.0 / (RG * t))
            ox = 3.0 * c.FmH * (1.0 - fsc)
            cW = ox / (c.Ws / c.rho_slag + 71.85 * ox / c.rho_wus)
            beta = 0.078 * 6.0 * (1.0 - eps) / (phi * c.dc)
            R3 = m_melt * k3 * beta * cW * cW

    Nc = (1.0 - eps) * c.X_coke / (math.pi / 6.0 * c.dc ** 3)
    a_coke = math.pi * c.dc ** 2 / phi * Nc
    xi_c = 0.04 + 0.238 * 0.45
    sqrtRe_c = math.sqrt(c.dc * G / mu)
    k2 = c.k2_A * math.exp(-c.k2_E / (RG * t))
    Ds2 = 2.236e-6 * t ** 1.78 / P * 0.45 * xi_c
    E2 = eff((c.dc / 2.0) * math.sqrt(c.rho_c * k2 / Ds2))
    R2 = a_coke * conc_t * y / (1.0 / kf(2.236e-6 * T ** 1.78 / P, c.dc, sqrtRe_c)
                                + 6.0 / (c.dc * c.rho_c * max(E2 * k2, 1e-30)))
    k6 = 4.83e4 * t * math.exp(-17311.0 / t)
    Ds6 = 6.620e-2 * 1.500e-6 * t ** 1.78 / P
    E6 = eff((c.dc / 2.0) * math.sqrt(c.rho_c * k6 / Ds6))
    R6 = a_coke * conc_t * v / (1.0 / kf(1.500e-6 * T ** 1.78 / P, c.dc, sqrtRe_c)
                                + 6.0 / (c.dc * c.rho_c * max(E6 * k6, 1e-30)))
    R4 = 0.0
    if True:
        NL = (1.0 - eps) * c.X_lime / (math.pi / 6.0 * c.dL ** 3)
        K4 = 10.0 ** (-8202.5 / t + 7.0099)
        ce = K4 / (RP * t)
        cb = y * P / (RP * T)          # Muchi 1967: 1 atm; Yagi-Muchi 1970: actual pressure
        evL = 0.702 * 0.20 + 0.298
        D2T = 2.236e-6 * T ** 1.78 / P
        Ds4 = 2.236e-6 * t ** 1.78 / P * evL * evL ** 0.41
        k4 = 5.47e6 * math.exp(-40000.0 / (RG * T))
        den = (1.0 / kf(D2T, c.dL, math.sqrt(c.dL * G / mu))
               + c.dL * ((1.0 - flc) ** (-1.0 / 3.0) - 1.0) / (2.0 * Ds4)
               + 1.0 / ((1.0 - flc) ** (2.0 / 3.0) * k4 * RP * t / K4))
        R4 = math.pi * c.dL ** 2 / phi * NL * (ce - cb) / den
        g4 = flc / (flc + 0.01)   # re-carbonation limited to the CaO already formed; smooth switch
        R4 *= g4 + (1.0 - g4) * _sig(R4 / 1e-3)
    # the reactions stop when the ore is fully reduced / the limestone fully calcined
    gs = _stop(fs)
    gl = _stop(fl, W_FL)
    return R1 * gs, R2, R3 * gs, R4 * gl, R5 * gs, R6


# ---------------------------------------------------------------------------
# Tuyere-level boundary condition (raceway gas)
# ---------------------------------------------------------------------------
def _blast(c: Case1D):
    """Blast molar flows (kgmol/h): O2 (incl. enrichment), N2, H2O, injected H2."""
    Fb = c.Fb * 60.0                                   # Nm3/h
    # x_O2 of Yagi & Muchi (1970b): Nm3 of extra O2 per Nm3 of blast (blast = air + O2)
    n_O2 = (0.21 * (1.0 - c.o2_enrich) + c.o2_enrich) * Fb / 22.414
    n_N2 = 0.79 * (1.0 - c.o2_enrich) * Fb / 22.414
    n_H2O = c.humidity * Fb / 18015.0
    return n_O2, n_N2, n_H2O


def raceway(c: Case1D, t_coke):
    """Raceway (bosh) gas at the tuyere level: molar flows (kgmol/h) of CO, CO2, H2, H2O, N2 and the
    adiabatic flame temperature (K). All oxygen of the blast and of the injectant ends as CO; blast moisture
    and the hydrogen of the oil end as H2 (Muchi Eqs. (96)-(99)). Coke burned in the raceway = CO - oil carbon.
    The oil enters as C + H2 at T_inj (its heat of decomposition is neglected)."""
    n_O2, n_N2, n_H2O = _blast(c)
    n_CO = 2.0 * n_O2 + n_H2O + c.inj_O
    n_H2 = n_H2O + c.inj_H2
    n_N2t = n_N2 + c.inj_N2
    n_Ccoke = n_CO - c.inj_C
    flows = np.array([n_CO, 0.0, n_H2, 0.0, n_N2t])
    Tb = c.Tb
    h_fixed = (n_O2 * th.H("O2", Tb) + n_N2 * th.H("N2", Tb) + n_H2O * th.H("H2O", Tb)
               + c.inj_C * th.H("C", c.T_inj) + c.inj_H2 * th.H("H2", c.T_inj)
               + c.inj_O * 0.5 * th.H("O2", c.T_inj) + c.inj_N2 * th.H("N2", c.T_inj))   # kgmol/h x J/mol = kJ/h

    def h_out(T):
        return n_CO * th.H("CO", T) + n_H2 * th.H("H2", T) + n_N2t * th.H("N2", T)

    lo, hi = 1000.0, 3500.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if h_out(mid) > h_fixed + n_Ccoke * th.H("C", t_coke):
            hi = mid
        else:
            lo = mid
    return flows, 0.5 * (lo + hi)


def coke_burned_raceway(c: Case1D):
    """kgmol C/h of coke burned at the tuyeres."""
    n_O2, _, n_H2O = _blast(c)
    return 2.0 * n_O2 + n_H2O + c.inj_O - c.inj_C


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
@dataclass
class Result1D:
    z: np.ndarray
    D: np.ndarray
    T: np.ndarray
    t: np.ndarray
    fs: np.ndarray
    fl: np.ndarray
    fm: np.ndarray
    n: np.ndarray            # gas molar flows (5, nz) kgmol/h
    p: np.ndarray
    rho_b: np.ndarray
    R: dict
    T_flame: float
    T_m: float
    U: float
    iterations: int
    residual: float
    converged: bool
    case: Case1D = None

    @property
    def F(self):
        return self.n.sum(axis=0) * 22.414

    def frac(self, sp):
        return self.n[GAS.index(sp)] / self.n.sum(axis=0)

    @property
    def x(self):
        return self.frac("CO")

    @property
    def y(self):
        return self.frac("CO2")

    @property
    def w(self):
        return self.frac("H2")

    @property
    def v(self):
        return self.frac("H2O")

    @property
    def rho(self):
        return rho_std(self.x, self.y, self.w, self.v)

    def top_gas(self):
        return dict(CO=self.x[0], CO2=self.y[0], H2=self.w[0], H2O=self.v[0], N2=self.frac("N2")[0],
                    F=self.F[0], T=self.T[0], eta_CO=self.y[0] / (self.x[0] + self.y[0]))

    def carbon_gasified_shaft(self):
        """kgmol C/h gasified between stock line and tuyeres (solution loss + direct reduction + C-H2O).
        Taken from the carbon content of the gas (top minus tuyere level minus limestone CO2), which is
        exactly consistent with the discretised balances."""
        c = self.case
        lime = c.cL0 * c.Fs * float(np.clip(self.fl[-1], 0.0, 1.0))
        return float(self.n[0, 0] + self.n[1, 0] - self.n[0, -1] - self.n[1, -1] - lime)


def _equilibrate_shift(n, T):
    """Bring CO + H2O = CO2 + H2 to equilibrium at T; returns new flows and the extent (kgmol/h CO2 formed)."""
    CO, CO2, H2, H2O = n[0], n[1], n[2], n[3]
    K = K7_eq(T)
    # (CO2+e)(H2+e) = K (CO-e)(H2O-e)  ->  quadratic in e
    a = 1.0 - K
    b = CO2 + H2 + K * (CO + H2O)
    cc = CO2 * H2 - K * CO * H2O
    if abs(a) < 1e-12:
        e = -cc / b
    else:
        disc = max(b * b - 4 * a * cc, 0.0)
        r1 = (-b + np.sqrt(disc)) / (2 * a)
        r2 = (-b - np.sqrt(disc)) / (2 * a)
        lo, hi = -min(CO2, H2), min(CO, H2O)
        e = r1 if lo - 1e-9 <= r1 <= hi + 1e-9 else r2
        e = min(max(e, lo), hi)
    out = n.copy()
    out[0] -= e
    out[1] += e
    out[2] += e
    out[3] -= e
    return out, e


def solve(c: Case1D, nz=521, max_iter=300, tol=2e-4, relax=0.3, anderson=6, verbose=False, init: Result1D = None):
    """Steady solution by alternating sweeps (see module docstring).

    Each iteration: (1) march the solids downward; at every cell the overall rates are evaluated with
    the solid state just reached and the current gas state; (2) march the gas upward with exactly
    those cell rates (consistent mass exchange); (3) Ergun pressure; (4) under-relax the gas state."""
    g = c.geom
    z = np.linspace(0.0, g.H, nz)
    dz = z[1] - z[0]
    A = g.area(z)
    Dz = g.diameter(z)
    Am = 0.5 * (A[1:] + A[:-1])
    Dm = 0.5 * (Dz[1:] + Dz[:-1])
    Lfus = c.L_fusion

    if init is not None:
        T, n, p, U = init.T.copy(), init.n.copy(), init.p.copy(), init.U
    else:
        T = np.linspace(550.0, 2000.0, nz)
        flows0, _ = raceway(c, 1700.0)
        n = np.repeat(flows0[:, None], nz, axis=1)
        p = c.p_top * (1.0 + 0.3 * z / g.H)
        U = 6.0
    shift_heat = np.zeros(nz - 1)
    converged = False
    res = np.inf
    names = ("R1", "R2", "R3", "R4", "R5", "R6")
    state = dict(U=U)

    def sweep(T, n, p):
        U = state["U"]
        Ntot = n.sum(axis=0)
        x, y, w, v = (n[i] / Ntot for i in range(4))
        mass = (n * MW[:, None]).sum(axis=0)
        G = mass / A
        P_atm = p / P_ATM
        mu = viscosity(T)
        C, dC = gas_cp(x, y, w, v, T)
        Re = c.dp * G / mu
        kg = conductivity(T)
        hp = kg / c.dp * (2.0 + 0.60 * np.sqrt(Re) * (C * mu / kg) ** (1.0 / 3.0))   # Ranz, Eq. (81)
        av = 6.0 * (1.0 - c.eps) * hp * c.hp_factor / (c.phi * c.dp)              # kcal/(m3 h K)

        # ---------------- solid sweep (downward) ----------------
        Rc = np.zeros((6, nz - 1))
        fs = np.empty(nz); fl = np.empty(nz); t = np.empty(nz); fm = np.empty(nz); rb = np.empty(nz)
        fs[0], fl[0], t[0], fm[0], rb[0] = c.fs0, 0.0, c.t0, 0.0, c.rho_b0
        for j in range(nz - 1):
            mw = melt_weight(c, t[j])
            fm[j] = mw
            r = list(rates_s(c, T[j], t[j], x[j], y[j], w[j], v[j], fs[j], fl[j], mw, P_atm[j], G[j]))
            dfs = dz * Am[j] * (r[0] + r[2] + r[4]) / (3.0 * c.Fs * c.cH0)
            if dfs > 1.0 - fs[j]:
                sc = (1.0 - fs[j]) / dfs
                r[0] *= sc; r[2] *= sc; r[4] *= sc
                dfs = 1.0 - fs[j]
            fs[j + 1] = fs[j] + dfs
            dfl = dz * Am[j] * r[3] / (c.Fs * c.cL0) if c.cL0 > 0 else 0.0
            if dfl > 1.0 - fl[j]:
                r[3] *= (1.0 - fl[j]) / dfl
                dfl = 1.0 - fl[j]
            fl[j + 1] = fl[j] + dfl
            r1, r2, r3, r4, r5, r6 = r
            Rc[:, j] = r
            tj = t[j]
            q5 = 16.0 * r1 + 28.0 * r3 + 12.0 * r2 + 44.0 * r4 + 16.0 * r5 + 12.0 * r6       # kg/(m3 h)
            q4 = (-dH1_s(tj, fs[j]) * r1 - DH2 * r2 - DH3 * r3 - DH4 * r4
                  - dH5_s(tj, fs[j]) * r5 - DH6 * r6 + shift_heat[j])
            rb[j + 1] = rb[j] - dz * Am[j] * q5 / c.Fs
            Cs = c.Cs_a + c.Cs_b * tj
            mflow = rb[j + 1] * c.Fs
            # heat of fusion as an apparent heat capacity around T_melt (smoothed melting)
            Cflux = mflow * (Cs + tj * c.Cs_b + melt_cp(c, tj, mflow))   # kcal/(h K)
            a_ex = Am[j] * 0.5 * (av[j] + av[j + 1])
            src = Am[j] * (q4 + Cs * tj * q5)
            t[j + 1] = (tj + dz * (a_ex * T[j + 1] + src) / Cflux) / (1.0 + dz * a_ex / Cflux)

        fm[-1] = melt_weight(c, t[-1])

        # ---------------- gas sweep (upward) ----------------
        flows_b, T_fl = raceway(c, t[-1])
        T_m = c.T_m_fixed if c.T_m_fixed > 0 else (1.0 - c.eta_mix) * T_fl + c.eta_mix * t[-1]
        n_new = np.empty_like(n)
        T_new = np.empty(nz)
        n_new[:, -1] = flows_b
        T_new[-1] = T_m
        R1, R2, R3, R4, R5, R6 = Rc
        S = np.array([-R1 + R3 + 2.0 * R2 + R6,      # CO
                      R1 - R2 + R4,                  # CO2
                      -R5 + R6,                      # H2
                      R5 - R6,                       # H2O
                      np.zeros(nz - 1)])             # N2
        q2 = (0.7261 * R1 + 1.2507 * R3 + 0.5246 * R2 + 1.9768 * R4 + 0.7143 * R5 + 0.5364 * R6)
        wall = 0.0
        for j in range(nz - 2, -1, -1):
            nj = np.maximum(n_new[:, j + 1] + dz * Am[j] * S[:, j], 1e-9)
            nj, ext = _equilibrate_shift(nj, T_new[j + 1])
            shift_heat[j] = (-DH7) * ext / (Am[j] * dz)
            n_new[:, j] = nj
            Nt = nj.sum()
            Tj1 = T_new[j + 1]
            Cj, dCj = gas_cp(nj[0] / Nt, nj[1] / Nt, nj[2] / Nt, nj[3] / Nt, Tj1)
            Cg = (nj * MW).sum() * (Cj + Tj1 * dCj)
            a_ex = Am[j] * 0.5 * (av[j] + av[j + 1])
            gen = Am[j] * 22.4 * Cj * q2[j]
            wl = np.pi * Dm[j] * U
            # implicit Euler upward, Muchi Eq. (66):
            #   Cg (T_{j+1} - T_j)/dz = a_ex (T_j - t_j) + 22.4 C q2 T_j + pi D U (T_j - Twe)
            T_new[j] = (Tj1 + dz / Cg * (a_ex * t[j] + wl * c.T_we)) / (1.0 + dz / Cg * (a_ex + gen + wl))
            wall += wl * dz * (T_new[j] - c.T_we)
        if wall > 0:
            U = U * c.Q_wall_stack / wall

        # ---------------- pressure (Ergun, Eq. 74), downward ----------------
        Ntot = n_new.sum(axis=0)
        rs = rho_std(*[n_new[i] / Ntot for i in range(4)])
        Gm = rs * Ntot * 22.414 / A
        mu = viscosity(T_new)
        p_new = np.empty(nz)
        p_new[0] = c.p_top
        for j in range(nz - 1):
            fk = 1.75 + 150.0 * (1.0 - c.eps) / (c.dp * Gm[j] / mu[j])
            dpdz = fk * (1.0 - c.eps) * Gm[j] ** 2 * P_ATM * T_new[j] / (GC * c.eps ** 3 * c.dp * rs[j] * T_STD * p_new[j])
            p_new[j + 1] = p_new[j] + dz * dpdz


        state["U"] = U
        return T_new, n_new, p_new, dict(t=t, fs=fs, fl=fl, fm=fm, rb=rb, Rc=Rc, T_fl=T_fl, T_m=T_m)

    # ---- outer iteration: fixed point u = Phi(u) on the gas state, Anderson acceleration ----
    Nb = raceway(c, 1700.0)[0].sum()

    def pack(T, n):
        return np.concatenate([T / 1000.0, (n / Nb).ravel()])

    def unpack(u):
        return u[:nz] * 1000.0, u[nz:].reshape(5, nz) * Nb

    u = pack(T, n)
    hist_u, hist_f = [], []
    sol = None
    for it in range(1, max_iter + 1):
        Tc, nc = unpack(u)
        T_new, n_new, p, sol = sweep(Tc, np.maximum(nc, 1e-9), p)
        g_ = pack(T_new, n_new)
        f_ = g_ - u
        res = float(np.max(np.abs(f_)))
        if verbose and (it % 10 == 0 or it == 1):
            tg = n_new[:, 0] / n_new[:, 0].sum()
            print(f"it {it:4d} res {res:.2e}  Ttop {T_new[0]:.0f}  x0 {tg[0]:.3f} y0 {tg[1]:.3f} "
                  f"fs_end {sol['fs'][-1]:.3f} U {state['U']:.2f}")
        if res < tol and it > 3:
            converged = True
            break
        hist_u.append(u.copy()); hist_f.append(f_.copy())
        if len(hist_u) > anderson + 1:
            hist_u.pop(0); hist_f.pop(0)
        if anderson > 0 and len(hist_f) >= 2:
            dF = np.array([hist_f[k_ + 1] - hist_f[k_] for k_ in range(len(hist_f) - 1)]).T
            dU = np.array([hist_u[k_ + 1] - hist_u[k_] for k_ in range(len(hist_u) - 1)]).T
            gam, *_ = np.linalg.lstsq(dF, f_, rcond=None)
            u_new = u + relax * f_ - (dU + relax * dF) @ gam
        else:
            u_new = u + relax * f_
        # keep physical bounds
        Tn, nn = unpack(u_new)
        u = pack(np.clip(Tn, 300.0, 3000.0), np.maximum(nn, 1e-6))
    T, n = T_new, n_new
    t, fs, fl, fm, rb, Rc = sol["t"], sol["fs"], sol["fl"], sol["fm"], sol["rb"], sol["Rc"]
    T_fl, T_m, U = sol["T_fl"], sol["T_m"], state["U"]
    p_new = p
    R_nodes = {nm: np.concatenate([Rc[i], [Rc[i][-1]]]) for i, nm in enumerate(names)}
    return Result1D(z=z, D=Dz, T=T, t=t, fs=fs, fl=fl, fm=fm, n=n_new, p=p_new, rho_b=rb, R=R_nodes,
                    T_flame=T_fl, T_m=T_m, U=U, iterations=it, residual=res, converged=converged, case=c)


K_SHIFT = 3.0e4   # 1/h: relaxation rate that keeps CO + H2O = CO2 + H2 at equilibrium (Muchi's assumption)


def shift_rate(c, T, x, y, w, v, p):
    """Net rate of CO + H2O = CO2 + H2, kgmol/(m3 bed h); p in kgf/m2.
    "equilibrium" (Muchi 1967): fast relaxation to equilibrium K7 = exp(4355/T - 3.8207).
    "yagi1970": Yagi & Muchi (1970a), Trans. ISIJ 10:181, Eqs. (6)-(8) as printed (= 1970b Eq. 14), from the
        data of Graven & Long (quartz vessel, 800-1100 degC):
        forward  7.295e11 exp(-67300/RT) x^0.5 v (P/T)^1.5 eps / sqrt(1 + 14.158 w P/T)
        backward 1.386e10 exp(-57000/RT) y w^0.5 (P/T)^1.5 eps / (1 + 4.247 x P/T)
    "yagi1970_K7": the same forward rate, backward rate from detailed balance with K7 (a variant of this program,
        because the printed backward rate does not vanish at equilibrium outside 800-1100 degC)."""
    sk = getattr(c, "shift_kinetics", "equilibrium")
    K7 = np.exp(4355.0 / T - 3.8207)
    if sk in ("yagi1970", "yagi1970_K7"):
        PT = p / T
        fw = 7.295e11 * np.exp(-67300.0 / (RG * T)) * np.sqrt(np.maximum(x, 1e-12)) * v * PT ** 1.5 * c.eps \
            / np.sqrt(1.0 + 14.158 * w * PT)
        if sk == "yagi1970_K7":
            return fw * (1.0 - y * w / (np.maximum(x * v, 1e-14) * K7))
        bw = 1.386e10 * np.exp(-57000.0 / (RG * T)) * y * np.sqrt(np.maximum(w, 0.0)) * PT ** 1.5 * c.eps \
            / (1.0 + 4.247 * x * PT)
        return fw - bw
    ctot = 273.0 * (p / P_ATM) / (22.4 * T)
    return K_SHIFT * ctot * (x * v - y * w / K7) * c.eps


# ---------------------------------------------------------------------------
# Specific heat of the solids from their components, Yagi & Muchi (1970a) Eqs. (18)-(38) (t in degC)
# ---------------------------------------------------------------------------
def _step(tc, a, f1, f2, w=15.0):
    """f1 below a, f2 above a (degC), blended over a few degrees so that the solver sees no jump."""
    s = 0.5 * (1.0 + np.tanh((tc - a) / w))
    return (1.0 - s) * f1 + s * f2


def _cp_species(tc):
    """kcal/(kg K) of each component at tc (degC, array), Yagi & Muchi (1970a) Eqs. (18)-(38); the ranges are
    joined smoothly over ~10 degC; below 100 degC the value at 100 degC is used."""
    tc = np.maximum(tc, 100.0)
    out = {}
    out["C"] = _step(tc, 1000.0, 0.1716 + 0.344e-3 * tc - 0.1633e-6 * tc ** 2, 0.2920 + 0.6617e-4 * tc)
    out["SiO2"] = _step(tc, 600.0, _step(tc, 250.0, 0.1663 + 0.1854e-3 * tc, 0.2195 + 0.5244e-4 * tc),
                        0.2366 + 0.235e-4 * tc)
    out["Al2O3"] = 0.1910 + 0.1278e-3 * tc - 0.04799e-6 * tc ** 2
    out["MnO"] = 0.1539 + 0.2011e-4 * tc
    out["MgO"] = _step(tc, 600.0, 0.2200 + 0.1104e-3 * tc - 0.06781e-6 * tc ** 2, 0.2448 + 0.0300e-3 * tc)
    out["CaCO3"] = 0.1941 + 0.1428e-3 * tc - 0.06883e-6 * tc ** 2
    out["CaO"] = _step(tc, 400.0, 0.1845 + 0.0530e-3 * tc, 0.1980 + 0.0200e-3 * tc)
    out["FeO"] = 0.1692 + 0.1978e-4 * tc
    out["Fe3O4"] = 0.1507 + 0.1278e-3 * tc - 0.05536e-6 * tc ** 2
    out["Fe2O3"] = _step(tc, 300.0, 0.1520 + 0.09500e-3 * tc, 0.1636 + 0.06200e-3 * tc)
    out["Fe"] = _step(tc, 906.0, _step(tc, 768.0, 0.1073 + 0.06115e-3 * tc, 0.1700 + 0.0 * tc),
                      0.1504 + 22.25 / tc)
    out["pig"] = 0.203 * np.ones_like(tc)
    out["slag"] = 0.4083 - 0.08600e-3 * np.maximum(tc, 1400.0)
    return out


def cs_components(c, t, fs, fl, fc, mw):
    """Mean specific heat of the solids (kcal/kg K) from the local composition: iron oxides from the reduction
    degree (stages Fe2O3/Fe3O4, Fe3O4/FeO or Fe3O4/Fe below 848 K, FeO/Fe), limestone from its decomposition,
    coke carbon from its conversion fc; after melting (weight mw) pig iron and slag (Eqs. 37-38).
    c.comp: kg/h of Fe, SiO2, Al2O3, MgO, MnO, CaO, CaCO3, C in the charge and W_pig, W_slag."""
    m = c.comp
    cp = _cp_species(t - 273.15)
    nFe = m["Fe"] / 55.847
    r = 1.5 * (1.0 - np.clip(fs, 0.0, 1.0))          # O/Fe
    sT = _sigv((t - T_848) / W_T)
    # moles of oxide per mol Fe for each pair (lever rule on O/Fe)
    a_h = np.clip((r - 4.0 / 3.0) / (1.5 - 4.0 / 3.0), 0, 1)          # Fe2O3 fraction (rest Fe3O4) for r > 4/3
    hi = r >= 4.0 / 3.0
    mid = (r < 4.0 / 3.0) & (r >= 1.0)
    w_h = np.where(hi, a_h * 0.5 * 159.69, 0.0)
    w_m_hi = np.where(hi, (1 - a_h) / 3.0 * 231.54, 0.0)
    # above 848 K: Fe3O4/FeO then FeO/Fe; below 848 K: Fe3O4/Fe
    a_m = np.clip((r - 1.0) / (1.0 / 3.0), 0, 1)
    w_m_mid = np.where(mid, a_m / 3.0 * 231.54, 0.0)
    w_w_mid = np.where(mid, (1 - a_m) * 71.85, 0.0)
    a_w = np.clip(r, 0, 1)
    lo = r < 1.0
    w_w_lo = np.where(lo, a_w * 71.85, 0.0)
    w_f_lo = np.where(lo, (1 - a_w) * 55.847, 0.0)
    a_l = np.clip(r / (4.0 / 3.0), 0, 1)                               # below 848 K: Fe3O4 / Fe
    w_m_l = np.where(~hi, a_l / 3.0 * 231.54, 0.0)
    w_f_l = np.where(~hi, (1 - a_l) * 55.847, 0.0)
    W = {"Fe2O3": w_h,
         "Fe3O4": w_m_hi + sT * w_m_mid + (1 - sT) * w_m_l,
         "FeO": sT * (w_w_mid + w_w_lo),
         "Fe": sT * w_f_lo + (1 - sT) * w_f_l}
    num = sum(nFe * W[k] * cp[k] for k in W)
    den = sum(nFe * W[k] for k in W)
    fl_ = np.clip(fl, 0.0, 1.0)
    rest = {"SiO2": m["SiO2"], "Al2O3": m["Al2O3"], "MgO": m["MgO"], "MnO": m["MnO"],
            "CaO": m["CaO"] + fl_ * m["CaCO3"] * 56.08 / 100.09, "CaCO3": (1 - fl_) * m["CaCO3"]}
    for k, v in rest.items():
        num = num + v * cp[k]
        den = den + v
    cs_ore = num / den
    mC = m["C"] * (1.0 - np.clip(fc, 0.0, 1.0))
    cs_melt = (m["W_pig"] * cp["pig"] + m["W_slag"] * cp["slag"]) / (m["W_pig"] + m["W_slag"])
    m_ore = (1 - mw) * den + mw * (m["W_pig"] + m["W_slag"])
    cs_oxm = (1 - mw) * cs_ore + mw * cs_melt
    return (m_ore * cs_oxm + mC * cp["C"]) / (m_ore + mC)


def coke_conversion(c, n, fl):
    """Fraction of the charged coke carbon gasified above each level (component specific heat only):
    gas carbon added between this level and the top minus the CO2 of the limestone calcined above it."""
    Cg = n[0] + n[1]
    return np.clip((Cg[0] - Cg - c.cL0 * c.Fs * fl) / max(c.comp["C"] / 12.011, 1e-9), 0.0, 1.0)


def deriv_v(c: Case1D, z, Y, U, fc=None, A=None, perim=None):
    """Vectorised dY/dz (z downward) on the grid; Y rows: T, t, fs, fl, rb, p, CO, CO2, H2, H2O, N2.
    Returns rows dT, dt, dfs, dfl, drb, dp, dCO..dN2 and the local wall loss (kcal/h m).
    A, perim: optional flow area (m2) and cooled wall perimeter (m) of the stream tube; default = the whole
    cross-section and the whole wall (1D). The 2D model (kinetic2d.py) calls this function for each ring with
    arrays of shape (n_r, n_cells), so both models use exactly the same balance equations."""
    T = np.maximum(Y[0], 300.0); t = np.maximum(Y[1], 300.0)
    fs, fl, rb, p = Y[2], Y[3], Y[4], Y[5]
    nn = np.maximum(Y[6:11], 1e-9)
    if A is None:
        D = c.geom.diameter(z)
        A = np.pi * D ** 2 / 4.0
        perim = np.pi * D
    Nt = nn.sum(axis=0)
    x, y, w, v = nn[0] / Nt, nn[1] / Nt, nn[2] / Nt, nn[3] / Nt
    mass = (nn * MW.reshape((-1,) + (1,) * (nn.ndim - 1))).sum(axis=0)
    G = mass / A
    mw = 0.5 * (1.0 + np.tanh((t - c.T_melt) / W_MELT))
    R = rates(c, T, t, x, y, w, v, fs, fl, mw, p / P_ATM, G)
    r1, r2, r3, r4, r5, r6 = R["R1"], R["R2"], R["R3"], R["R4"], R["R5"], R["R6"]
    r8 = R["R8"]
    r7 = shift_rate(c, T, x, y, w, v, p)
    mu = 4.960e-3 * T ** 1.5 / (T + 103.0)
    C, dC = gas_cp(x, y, w, v, T)
    kg = 0.0242 * (T / 273.0) ** 0.8 * 0.8598
    re_f = 9.0 if c.hp_correlation == "packed" else 1.0     # Ranz: packed bed, Eq. (13) of Yagi & Muchi 1970a
    hp = kg / c.dp * (2.0 + 0.60 * np.sqrt(re_f * c.dp * G / mu) * (C * mu / kg) ** (1.0 / 3.0))
    if c.hp_fixed > 0:                  # given constant value (Yagi & Muchi 1970b, Fig. 15)
        hp = c.hp_fixed * np.ones_like(hp)
    av = 6.0 * (1.0 - c.eps) * hp * c.hp_factor / (c.phi * c.dp)
    q2 = (0.7261 * r1 + 1.2507 * r3 + 0.5246 * r2 + 1.9768 * r4 + 0.7143 * r5 + 0.5364 * r6
          + 2.5014 * r8)
    q3 = av * (T - t)
    s1 = _sigv((fs - 0.111) / W_FS); s2 = _sigv((fs - 0.333) / W_FS); sT = _sigv((t - T_848) / W_T)
    dh1 = (1 - sT) * ((1 - s1) * -7.88e3 + s1 * (7.12e3 + 3 * (-5.45e3)) / 4.0) + sT * (
        (1 - s1) * -7.88e3 + s1 * ((1 - s2) * 7.12e3 + s2 * -5.45e3))
    dh5 = (1 - sT) * ((1 - s1) * -2.8e3 + s1 * (16.1e3 + 3 * 6.5e3) / 4.0) + sT * (
        (1 - s1) * -2.8e3 + s1 * ((1 - s2) * 16.1e3 + s2 * 6.5e3))
    q4 = -dh1 * r1 - DH2 * r2 - DH3 * r3 - DH4 * r4 - dh5 * r5 - DH6 * r6 - DH7 * r7 - DH8 * r8
    q5 = 16.0 * r1 + 28.0 * r3 + 12.0 * r2 + 44.0 * r4 + 16.0 * r5 + 12.0 * r6 + 56.0 * r8
    wall = perim * U * (T - c.T_we)
    dT = (A * (22.4 * C * q2 * T + q3) + wall) / (mass * (C + T * dC))
    mflow = rb * c.Fs
    if c.cs_model == "components":
        # conversion of coke above this level: coke carbon gasified = gas carbon at the top - gas carbon here
        # - CO2 of the limestone calcined above this level (the gas moves up)
        # fc is passed in (lagged profile from the solver) so that the local equations stay local
        if fc is None:
            fc = coke_conversion(c, nn, fl)
        # Eqs. (18)-(38) are mean specific heats (from 0 degC); they enter the solid energy equation in the
        # same form as Muchi's linear Cs: dt/dz = A (q3 + Cs t q5 + q4) / (rho_b F (Cs + t dCs/dt)), Eq. (18)
        # of Yagi & Muchi (1970b), t in K as printed. dCs/dt by central differences of the smoothed function.
        Cs = cs_components(c, t, fs, fl, fc, mw)
        dCs = (cs_components(c, t + 2.0, fs, fl, fc, mw) - cs_components(c, t - 2.0, fs, fl, fc, mw)) / 4.0
        if c.cs_ref == "degC":           # enthalpy referred to 0 degC: d(Cs tc)/dt = Cs + tc dCs/dt
            dCs = dCs * (t - 273.15) / t
    else:
        Cs = c.Cs_a + c.Cs_b * t
        dCs = c.Cs_b
    u_ = np.clip((t - c.T_melt) / W_MELT, -30, 30)
    cpm = c.L_fusion / mflow * 0.5 / (W_MELT * np.cosh(u_) ** 2)
    dt = A * (q3 + Cs * t * q5 + q4) / (mflow * (Cs + t * dCs + cpm))
    fk = 1.75 + 150.0 * (1.0 - c.eps) / (c.dp * G / mu)
    rs = 1.2507 + 0.7261 * y - 1.1614 * w - 0.4471 * v
    dp_ = fk * (1.0 - c.eps) * G ** 2 * P_ATM * T / (GC * c.eps ** 3 * c.dp * rs * T_STD * p)
    S = np.array([-r1 + r3 + 2 * r2 + r6 - r7 + 2 * r8, r1 - r2 + r4 + r7, -r5 + r6 + r7,
                  r5 - r6 - r7, np.zeros_like(T)])
    dfl = A * r4 / (c.Fs * c.cL0) if np.all(np.asarray(c.cL0) > 0) else np.zeros_like(T)
    out = np.stack([dT, dt, A * (r1 + r3 + r5) / (3.0 * c.Fs * c.cH0), dfl,
                    -A * q5 / c.Fs, dp_, *(-A * S)])
    return out, wall, R


# ---------------------------------------------------------------------------
# Pseudo-transient (method of lines) solver: march the equations in time until nothing changes
# ---------------------------------------------------------------------------
DEBUG_NAN = False


def _softplus(u, d=1e-3):
    """Smooth max(u, 0) (width d), so that the bottom boundary condition has no kink at fs = 1."""
    return d * np.logaddexp(0.0, u / d)


class _MarchInfo:
    def __init__(self, status, nfev):
        self.status, self.nfev = status, nfev


def _march(rhs, y0, tau_end, pat, max_steps=4000, check_every=25, tol=1e-6, dense_row=None):
    """BDF time marching of the pseudo-transient with a step budget and an early stop once the state no
    longer changes (|dY/dtau| < tol): returns the last accepted state (robust against step-size collapse)."""
    from scipy.integrate import BDF
    from scipy.integrate._ivp.common import num_jac
    from scipy.integrate._ivp.bdf import group_columns
    groups = group_columns(pat)
    state = {"f": None}
    # dense_row = (row, fn): one row that depends on many columns (ln U on all gas temperatures). It is left out of
    # the sparsity pattern, so the columns can still be grouped (about 30 groups instead of ~290 function calls per
    # Jacobian), and filled in afterwards from fn(y) -> (columns, values).

    def fvec(t, Y2):
        return np.column_stack([rhs(t, Y2[:, i]) for i in range(Y2.shape[1])])

    def jac(t, y):
        f = rhs(t, y)
        J, state["f"] = num_jac(fvec, t, y, f, 1e-6, state["f"], (pat, groups))
        if dense_row is not None:
            import scipy.sparse as sp
            row, fn = dense_row
            cols, vals = fn(y)
            J = (J + sp.csc_matrix((vals, (np.full(len(cols), row), cols)), shape=J.shape)).tocsc()
        bad = ~np.isfinite(J.data)
        if bad.any():
            if DEBUG_NAN:
                print("non-finite Jacobian entries:", int(bad.sum()))
            J.data[bad] = 0.0
        return J
    solver = BDF(rhs, 0.0, y0, tau_end, jac=jac, rtol=1e-5, atol=1e-6)
    steps, status = 0, 0
    while solver.status == "running":
        msg = solver.step()
        steps += 1
        if DEBUG_NAN and steps % 20 == 0:
            rr = rhs(solver.t, solver.y)
            k = int(np.argmax(np.abs(rr)))
            print(f"   step {steps} tau {solver.t:.4g} h {solver.h_abs:.3g} nfev {solver.nfev} |r| {abs(rr[k]):.3g} "
                  f"var {k // (len(rr) // 10)} node {k % (len(rr) // 10)}", flush=True)
        if solver.status == "failed":
            status = -1
            break
        if steps % check_every == 0 and np.max(np.abs(rhs(solver.t, solver.y))) < tol:
            break
        if steps >= max_steps:
            status = 1
            break
    return solver.y.copy(), _MarchInfo(status, solver.nfev)


def solve_transient(c: Case1D, init: Result1D = None, nz=261, tau_end=120.0, c_gas=40.0, verbose=False,
                    wall_loops=None):
    """Steady state as the long-time limit of a transient: solids move down with their real velocity
    Fs/A, the gas moves up with an artificial (slow) velocity c_gas; both relax to the same steady
    equations (Muchi Eqs. 66-74). Upwind differences, stiff BDF time integration with a banded
    Jacobian. Robust where the sweep iteration cycles. The wall coefficient U is updated between runs
    so that the stack heat loss equals c.Q_wall_stack."""
    from scipy.integrate import solve_ivp
    import scipy.sparse as sp

    g = c.geom
    z = np.linspace(0.0, g.H, nz)
    dz = z[1] - z[0]
    A = g.area(z)
    Dz = g.diameter(z)
    cs = c.Fs / A                       # m/h, solid velocity
    zm = 0.5 * (z[1:] + z[:-1])
    csm = c.Fs / g.area(zm)
    if init is None:
        init = solve(c, relax=0.05, anderson=0, max_iter=200, nz=nz)

    def interp(a):
        return np.interp(z, init.z, a)
    NVt = 10   # T, t, fs, fl, rb, CO, CO2, H2, H2O, N2
    Y0 = np.vstack([interp(init.T), interp(init.t), interp(init.fs), interp(init.fl), interp(init.rho_b)]
                   + [interp(init.n[i]) for i in range(5)])
    Y0[1, 0], Y0[2, 0], Y0[3, 0], Y0[4, 0] = c.t0, c.fs0, 0.0, c.rho_b0      # solid inlet (top boundary)
    Y0[2] = np.maximum(Y0[2], c.fs0)
    flows_ref, _ = raceway(c, 1700.0)
    Nb = flows_ref.sum()
    scale = np.array([1000.0, 1000.0, 1.0, 1.0, 1000.0] + [Nb] * 5)
    U = [init.U]

    def pressure(T, n):
        """Ergun, Eq. (74): dp/dz = K/p  ->  p^2 = p_top^2 + 2 * integral(K dz)  (K independent of p)."""
        Ntot = n.sum(axis=0)
        rs = rho_std(*[n[i] / Ntot for i in range(4)])
        Gm = rs * Ntot * 22.414 / A
        mu = viscosity(T)
        fk = 1.75 + 150.0 * (1.0 - c.eps) / (c.dp * Gm / mu)
        K = fk * (1.0 - c.eps) * Gm ** 2 * P_ATM * T / (GC * c.eps ** 3 * c.dp * rs * T_STD)
        I = np.concatenate([[0.0], np.cumsum(0.5 * (K[1:] + K[:-1]) * dz)])
        return np.sqrt(c.p_top ** 2 + 2.0 * I)

    # raceway flame temperature as a function of the coke temperature (table, computed once)
    tc_tab = np.linspace(900.0, 2600.0, 35)
    fl_tab = np.array([raceway(c, tc)[1] for tc in tc_tab])
    flows_fix = raceway(c, 1700.0)[0]

    def bottom_gas(tc, fs_end=1.0):
        """Gas entering at the tuyere level. Iron oxide that is still unreduced there is reduced by carbon
        in the hearth (FeO + C = Fe + CO): its CO joins the bosh gas and its heat (Muchi's dH3) is taken
        from that gas. For Muchi's furnaces fs_end > 0.99, so this term is negligible there."""
        tcx = c.t_c_ref if c.t_c_ref > 0 else tc
        T_fl = float(np.interp(tcx, tc_tab, fl_tab))     # coke entering the raceway at tcx
        T_m = c.T_m_fixed if c.T_m_fixed > 0 else (1.0 - c.eta_mix) * T_fl + c.eta_mix * tcx
        O_left = 3.0 * c.cH0 * c.Fs * _softplus(1.0 - fs_end) if c.hearth_dr else 0.0
        flows = flows_fix.copy()
        if O_left > 0:
            flows[0] += O_left
            cp_flow = 8.4 * flows.sum()                     # kcal/(h K), mean molar cp of bosh gas ~8.4
            T_m = T_m - O_left * DH3 / cp_flow
        if c.C_SiMn > 0:                                    # Si, Mn of the hot metal reduced by carbon
            flows[0] += c.C_SiMn
            if c.T_m_fixed <= 0:
                T_m = T_m - c.Q_SiMn / (8.4 * flows.sum())
        return flows, T_fl, T_m

    comp_cs = c.cs_model == "components"
    FC = [None]

    def update_fc(Y):
        if comp_cs:
            fcn = coke_conversion(c, np.maximum(Y[5:10], 1e-9), Y[3])
            FC[0] = 0.5 * (fcn[1:] + fcn[:-1])

    update_fc(Y0)

    adiabatic = c.Q_wall_stack <= 0.0          # k = 0 in Yagi & Muchi (1970b), Fig. 17
    KAPPA_U = 0.3                              # relaxation rate of ln U towards the target wall loss (1/tau)
    NY = NVt * nz

    def rhs_core(yv, Uv):
        Y = yv.reshape(NVt, nz) * scale[:, None]
        T, t = Y[0], Y[1]
        n = np.maximum(Y[5:10], 1e-9)
        p = pressure(np.maximum(T, 300.0), n)
        full = np.vstack([T, t, Y[2], Y[3], Y[4], p, n])
        # box scheme: source terms at the cell midpoints (second order); cell j lies between nodes j, j+1
        d, _, _ = deriv_v(c, zm, 0.5 * (full[:, 1:] + full[:, :-1]), Uv, fc=FC[0])
        F = np.vstack([d[0], d[1:5], d[6:11]])               # (NVt, nz-1)
        out = np.zeros((NVt, nz))
        out[1:5, 1:] = csm[None, :] * (-(Y[1:5, 1:] - Y[1:5, :-1]) / dz + F[1:5, :])
        gas = [0, 5, 6, 7, 8, 9]
        out[gas, :-1] = c_gas * ((Y[gas, 1:] - Y[gas, :-1]) / dz - F[gas, :])
        flows, T_fl, T_m = bottom_gas(t[-1], Y[2, -1])
        out[0, -1] = 20.0 * (T_m - T[-1])
        out[5:10, -1] = 20.0 * (flows - Y[5:10, -1])
        res_ = (out / scale[:, None]).ravel()
        if not np.all(np.isfinite(res_)):
            if DEBUG_NAN:
                bad = np.argwhere(~np.isfinite(out))
                print("non-finite rhs rows/nodes:", bad[:10].tolist())
            res_ = np.nan_to_num(res_, nan=0.0, posinf=1e3, neginf=-1e3)   # never hand NaN to the LU solver
        return res_, T

    def rhs(tau, ye):
        """State: the profiles and ln U. The wall coefficient U relaxes together with the profiles so that the
        stack heat loss equals c.Q_wall_stack (no outer loop, no restart after a change of U)."""
        if adiabatic:
            r_, _ = rhs_core(ye[:NY], 0.0)
            return np.append(r_, 0.0)
        Uv = math.exp(min(max(ye[NY], -20.0), 8.0))
        r_, T = rhs_core(ye[:NY], Uv)
        wall = trapz(np.pi * Dz * Uv * (T - c.T_we), z)
        dlnU = KAPPA_U * (c.Q_wall_stack / max(wall, 1.0) - 1.0)
        return np.append(r_, np.clip(dlnU, -1.0, 1.0))

    # Jacobian sparsity: each node couples with its neighbours (all variables); bottom T couples to t;
    # ln U (last unknown) couples with all gas temperatures
    pat = sp.lil_matrix((NY + 1, NY + 1), dtype=bool)
    for a_ in range(NVt):
        for b_ in range(NVt):
            for j in range(nz):
                for jj in (j - 1, j, j + 1):
                    if 0 <= jj < nz:
                        pat[a_ * nz + j, b_ * nz + jj] = True
    for a_ in range(NVt):          # pressure: weak global coupling ignored; bottom BC uses t[-1]
        pat[a_ * nz + nz - 1, 1 * nz + nz - 1] = True
    for j in range(nz):
        pat[j, NY] = True
    pat[NY, NY] = True              # row NY against the gas temperatures: analytic, see dlnU_dT
    pat = pat.tocsc()
    w_tr = np.zeros(nz)             # trapezoid weights of the wall integral
    w_tr[1:] += 0.5 * np.diff(z)
    w_tr[:-1] += 0.5 * np.diff(z)

    def dlnU_dT(ye):
        """d(dlnU/dtau)/d(scaled T_j): the ln U row of the Jacobian, exact (the wall integral is linear in T)."""
        if adiabatic:
            return np.arange(nz), np.zeros(nz)
        Uv = math.exp(min(max(ye[NY], -20.0), 8.0))
        T = ye[:nz] * scale[0]
        wall = trapz(np.pi * Dz * Uv * (T - c.T_we), z)
        dl = KAPPA_U * (c.Q_wall_stack / max(wall, 1.0) - 1.0)
        if wall <= 1.0 or abs(dl) >= 1.0:
            return np.arange(nz), np.zeros(nz)
        return np.arange(nz), -KAPPA_U * c.Q_wall_stack / wall ** 2 * np.pi * Dz * Uv * w_tr * scale[0]

    if adiabatic:
        U0 = 0.0
    else:
        U0 = U[0] if U[0] > 0 else 25.0
    y = np.append((Y0 / scale[:, None]).ravel(), math.log(U0) if U0 > 0 else 0.0)
    if wall_loops is None:
        wall_loops = 4 if comp_cs else 1
    for loop in range(wall_loops):
        y, sol = _march(rhs, y, tau_end, pat, dense_row=(NY, dlnU_dT))
        U[0] = 0.0 if adiabatic else math.exp(y[NY])
        if verbose:
            dres = np.max(np.abs(rhs(0, y)))
            print(f"loop {loop}: status {sol.status} nfev {sol.nfev} |dY/dtau| {dres:.2e} U {U[0]:.2f}")
        if not comp_cs:
            break
        fc_old = FC[0]
        update_fc(y[:NY].reshape(NVt, nz) * scale[:, None])
        if np.max(np.abs(FC[0] - fc_old)) < 5e-3:
            break
    y_full = y
    y = y[:NY]
    Y = y.reshape(NVt, nz) * scale[:, None]
    n = np.maximum(Y[5:10], 1e-9)
    p = pressure(Y[0], n)
    _, _, R = deriv_v(c, z, np.vstack([Y[0], Y[1], Y[2], Y[3], Y[4], p, n]), U[0])
    flows, T_fl, T_m = bottom_gas(Y[1, -1], Y[2, -1])
    res = float(np.max(np.abs(rhs(0, y_full))))
    fm = np.array([melt_weight(c, tt) for tt in Y[1]])
    return Result1D(z=z, D=Dz, T=Y[0], t=Y[1], fs=Y[2], fl=Y[3], fm=fm, n=n, p=p, rho_b=Y[4], R=R,
                    T_flame=T_fl, T_m=T_m, U=U[0], iterations=sol.nfev, residual=res,
                    converged=res < 1e-2, case=c)


def template_init(c: Case1D, nz=261):
    """Starting profile from a stored converged solution (Muchi furnace D), mapped to the new furnace
    by relative height and rescaled to its boundary values. Gives fast, robust cold starts."""
    import os
    fn = "kinetic1d_template.npz"
    d = np.load(os.path.join(os.path.dirname(__file__), "data", fn))
    z = np.linspace(0.0, c.geom.H, nz)
    zn = z / c.geom.H

    def m(a):
        return np.interp(zn, d["zn"], a)
    flows_b, _ = raceway(c, 1800.0)
    Nb = flows_b.sum()
    frac = np.vstack([m(d["frac"][i]) for i in range(5)])
    # keep the N2 flow exact; other species follow the template fractions
    Ntot = m(d["Fr"]) * Nb
    n = frac * Ntot
    n[4] = flows_b[4]
    T = m(d["T"]); t = m(d["t"])
    T = T + (c.T_m_fixed - T[-1]) * zn ** 4 if c.T_m_fixed > 0 else T
    p = c.p_top + m(d["pr"]) * 0.8e4
    rb = c.rho_b0 * (0.78 + 0.22 * m(d["rbr"]))
    return Result1D(z=z, D=c.geom.diameter(z), T=T, t=np.maximum(t, c.t0), fs=m(d["fs"]), fl=m(d["fl"]),
                    fm=np.zeros(nz), n=n, p=p, rho_b=rb, R={}, T_flame=0.0, T_m=float(T[-1]),
                    U=float(d["U"]), iterations=0, residual=np.inf, converged=False, case=c)


def run(c: Case1D, nz=261, init: Result1D = None, verbose=False):
    """Recommended entry point: start from a stored template (or a given previous result) and converge
    with the pseudo-transient solver."""
    if init is None:
        init = template_init(c, nz)
    return solve_transient(c, init=init, nz=nz, verbose=verbose)


def carbon_balance(r: Result1D, C_coke=None, W_coke=None, wC_hm=None, W_hm=None):
    """Carbon accounting (kgmol C/h): coke burned at the tuyeres, gasified in the shaft by the kinetic
    model (solution loss, direct reduction, C-H2O), and - if the coke rate is given - the closure."""
    c = r.case
    shaft = r.carbon_gasified_shaft()
    race = coke_burned_raceway(c)
    hearth = (3.0 * c.cH0 * c.Fs * max(1.0 - float(r.fs[-1]), 0.0)) if c.hearth_dr else 0.0
    hearth += c.C_SiMn
    out = dict(raceway=race, shaft=shaft, hearth=hearth, consumed=race + shaft + hearth)
    if C_coke is not None and W_coke is not None:
        supplied = W_coke * C_coke / 12.011
        hm = (W_hm * wC_hm / 12.011) if W_hm else 0.0
        out.update(supplied=supplied, carburisation=hm, closure=supplied - hm - race - shaft)
    return out


# ---------------------------------------------------------------------------
# Predictive use: the coke rate follows from the carbon balance
# ---------------------------------------------------------------------------
@dataclass
class ChargeBasis:
    """Charge data needed to change the coke rate consistently (bed volume and composition)."""
    W_coke: float          # coke rate of the reference case (kg/h)
    C_coke: float          # carbon mass fraction in coke
    V_coke: float          # bed volume of that coke (m3 bed/h)
    W_hm: float            # hot-metal rate (kg/h)
    wC_hm: float           # carbon mass fraction in hot metal
    C_dust: float = 0.0    # carbon leaving with the dust (kgmol/h)


def with_coke_rate(c: Case1D, b: ChargeBasis, W_coke: float) -> Case1D:
    """Copy of case c with the coke rate changed from b.W_coke to W_coke: the solid volume flow, the coke
    volume fraction, the bulk density and the per-volume concentrations of ore and limestone change."""
    dV = b.V_coke * (W_coke / b.W_coke - 1.0)
    Fs_new = c.Fs + dV
    f = c.Fs / Fs_new
    new = replace(c)
    new.Fs = Fs_new
    new.X_coke = (c.X_coke * c.Fs + dV) / Fs_new
    new.X_lime = c.X_lime * f
    new.cH0 = c.cH0 * f
    new.cL0 = c.cL0 * f
    new.N_ore = c.N_ore * f
    new.rho_b0 = (c.rho_b0 * c.Fs + (W_coke - b.W_coke)) / Fs_new
    return new


def coke_rate_closure(c: Case1D, b: ChargeBasis, nz=261, max_iter=8, tol=0.002, init=None, verbose=False):
    """Find the coke rate for which the coke arriving at the tuyeres equals what is consumed there
    (raceway combustion + carburisation + dust), with the shaft gasification from the kinetic model.
    Returns (result, coke rate kg/h, case used)."""
    W = b.W_coke
    r = init
    cc = c
    for it in range(max_iter):
        cc = with_coke_rate(c, b, W)
        r = run(cc, nz=nz, init=r)
        cb = carbon_balance(r)
        need = cb["consumed"] + b.W_hm * b.wC_hm / 12.011 + b.C_dust
        W_new = need * 12.011 / b.C_coke
        if verbose:
            print(f"closure {it}: coke {W/1e3:.2f} -> {W_new/1e3:.2f} t/h  (shaft C {cb['shaft']:.0f} kgmol/h)")
        if abs(W_new - W) / W < tol:
            W = W_new
            break
        W = W_new
    return r, W, cc


def predictive_case(c: Case1D, r_ref: Result1D) -> Case1D:
    """Turn a validation case (gas temperature at the tuyeres imposed) into a predictive one: the tuyere
    gas temperature then follows the flame temperature through Muchi's Eq. (92),
    T_m = (1 - eta) T_flame + eta t_c, with eta fitted to the reference solution and t_c kept at its
    reference value."""
    T_fl = raceway(c, r_ref.t[-1])[1]
    eta = (T_fl - r_ref.T_m) / (T_fl - r_ref.t[-1])
    return replace(c, T_m_fixed=0.0, eta_mix=float(eta), t_c_ref=float(r_ref.t[-1]))


def flame_temperature(c: Case1D, t_coke=None):
    return raceway(c, t_coke if t_coke else (c.t_c_ref or 1800.0))[1]
