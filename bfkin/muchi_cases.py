"""
Operating data of blast furnaces (A) and (D) from Muchi (1967), Trans. ISIJ 7:223, Tables 1-3, 5 and Fig. 5.

Where the paper's tables disagree, the choice is stated next to the value.
"""
from .kinetic1d import Geometry1D, Case1D, ChargeBasis

P_ATM = 10332.3

# number of ore particles: Muchi fitted N = 4.49e4 1/m3 to furnace (A). For (D) it is scaled with the
# ore volume fraction of the bed and the mean particle size: N ~ X_ore / dp^3.
X_ORE_A = (12.22 + 4.98 + 0.10 + 0.24) / 39.68
X_ORE_D = (14.934 + 2.051 + 0.387) / 34.655
N_A = 4.49e4
N_D = N_A * (X_ORE_D / X_ORE_A) * (2.97 / 2.59) ** 3

# Bed voidage: not printed by Muchi. One value fitted so that the computed pressure at the tuyere level
# matches the OBSERVED blast pressure of both furnaces (D: 2.76 vs 2.83, A: 2.91 vs 2.96 x 1e4 kgf/m2).
# The top-gas composition is insensitive to it (eps 0.40 -> 0.30 changes x0, y0 by < 0.002).
EPS_FIT = 0.30

GEOM_D = Geometry1D(D0=7.2, Db=10.8, D1=9.8, Ls=19.15, Lsb=21.85, Lbe=25.19, H=26.05)
GEOM_A = Geometry1D(D0=6.7, Db=10.0, D1=9.0, Ls=18.70, Lsb=21.20, Lbe=24.70, H=25.25)


def case_D(**kw):
    c = Case1D(
        name="Muchi (1967) blast furnace D",
        geom=GEOM_D,
        Fb=2837.0,            # Table 2 (Table 1 gives 2962; Table 2 is the value used in the model;
                              # it also closes the N2 balance with the top gas of Table 4)
        humidity=35.5,        # Table 1 (Table 3 lists 15.3, which cannot give the 2.7 % H2 of Table 4)
        Tb=1195.0,            # Table 5
        p_top=(0.596 + 1.0332) * 1e4,   # Table 1, gauge -> absolute
        Fs=223.8, dp=2.59e-2, dc=5.63e-2, dL=1.85e-2,   # Tables 1-2
        rho_b0=1297.0, cH0=4.852, cL0=0.5846, FmH=1060.0,
        Cs_a=0.1913, Cs_b=3.464e-5,                    # Eq. (80)
        Ws=48.8e3,                                     # Table 4 (calculated slag rate)
        L_fusion=18.32e6,                              # Table 2
        Q_wall_stack=(400 * 10.8 + 1000 * 9.8 + 100) * 1e3,   # Eq. (106); the 1D model has no hearth, so all
                                                       # of the wall loss is taken between stock line and tuyeres
        t0=455.0,                                      # Table 6
        X_coke=15.951 / 34.655, X_lime=1.213 / 34.655,
        N_ore=N_D,
        eps=EPS_FIT,
        # Si and Mn of the pig iron (Table 3: alpha_Si 0.0076, alpha_Mn 0.0100; W_p 124.3 t/h, Table 4) reduced by
        # carbon: SiO2 + 2C = Si + 2CO, MnO + C = Mn + CO. Heat: Si with DH8 of kinetic1d; Mn heat not included.
        C_SiMn=124.3e3 * (2 * 0.0076 / 28.086 + 0.0100 / 54.938),
        Q_SiMn=124.3e3 * 0.0076 / 28.086 * 168.5e3,
        T_m_fixed=2195.0,     # gas temperature at the tuyere level read from Muchi Fig. 7 (Muchi computed it
                              # beforehand from the overall heat balance, Eqs. (90)-(92), and integrated from it)
    )
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def case_A(**kw):
    c = Case1D(
        name="Muchi (1967) blast furnace A",
        geom=GEOM_A,
        Fb=2942.0,            # Tables 2-3 (Table 1: 3027)
        humidity=23.2,        # Table 3 (Table 1: 22.5)
        Tb=1366.0,            # Table 5
        p_top=(0.4 + 1.0332) * 1e4,
        Fs=271.7, dp=2.97e-2, dc=5.30e-2, dL=3.31e-2,
        rho_b0=1156.0, cH0=4.505, cL0=0.4281, FmH=1224.0,
        Cs_a=0.1897, Cs_b=3.147e-5,                    # Eq. (79)
        Ws=49.0e3, L_fusion=19.23e6,
        Q_wall_stack=(400 * 10.0 + 1000 * 9.0 + 100) * 1e3,
        t0=451.0,
        X_coke=21.10 / 39.68, X_lime=1.04 / 39.68,
        N_ore=N_A,
        inj_C=7615.0 * 0.86 / 12.011,                  # heavy oil 7615 kg/h, 86 % C (Table 3)
        inj_H2=7615.0 * 0.118 / 2.016,                 # 11.8 % H
        eps=EPS_FIT,
        C_SiMn=145.8e3 * (2 * 0.0058 / 28.086 + 0.0076 / 54.938),   # Table 3: alpha_Si 0.0058, alpha_Mn 0.0076
        Q_SiMn=145.8e3 * 0.0058 / 28.086 * 168.5e3,
        T_m_fixed=2200.0,                              # read from Muchi Fig. 6
    )
    for k, v in kw.items():
        setattr(c, k, v)
    return c


REF_A = dict(CO=(0.239, 0.236), CO2=(0.184, 0.184), H2=(0.056, 0.044), F0=2.689e5,
             T0_calc=572.0, T0_obs=209 + 273.15, t0=451.0, p_blast_obs=(1.929 + 1.0332) * 1e4)

# Reference results printed by Muchi for furnace (D) (Table 4: calculated (observed); Table 6)
REF_D = dict(CO=(0.224, 0.236), CO2=(0.198, 0.186), H2=(0.027, 0.029), F0=2.453e5,
             T0_calc=575.0, T0_obs=209 + 273.15, t0=455.0, p_blast_obs=(1.795 + 1.0332) * 1e4)


# charge data for predictive runs (coke rate from the carbon balance)
BASIS_D = ChargeBasis(W_coke=69.4e3, C_coke=0.8730, V_coke=15.951 * 155 / 24, W_hm=124.3e3, wC_hm=0.0478,
                      C_dust=2059 * 0.2780 / 12.011)
BASIS_A = ChargeBasis(W_coke=68.0e3, C_coke=0.8942, V_coke=21.10 * 162 / 24, W_hm=145.8e3, wC_hm=0.0459,
                      C_dust=4222 * 0.3199 / 12.011)


# ---------------------------------------------------------------------------------------------------------
# Charge composition (Muchi 1967 Tables 1, 3 and 5) for the component specific heat of Yagi & Muchi (1970a)
# kg/h of each species. Coke: C, SiO2, CaO, MgO, MnO printed; the rest of the coke (other ash, volatiles,
# 5.7 % for A, 6.8 % for D) is lumped with Al2O3 [ASSUMPTION]; TiO2 of the ore is lumped with Al2O3 too.
# The iron of ore, Mn ore and metal is carried as Fe; its oxygen follows the reduction degree in the model.
def _composition(W_coke, coke, W_ore, ore, W_mn, mn, W_lime, lime, W_fe, W_pig, W_slag):
    comp = dict(Fe=0.0, SiO2=0.0, Al2O3=0.0, MgO=0.0, MnO=0.0, CaO=0.0, CaCO3=0.0, C=0.0)
    comp["C"] = W_coke * coke["C"]
    for k in ("SiO2", "CaO", "MgO", "MnO"):
        comp[k] += W_coke * coke[k]
    comp["Al2O3"] += W_coke * (1.0 - sum(coke.values()))
    for W, o in ((W_ore, ore), (W_mn, mn)):
        comp["Fe"] += W * o["TFe"]
        for k in ("SiO2", "CaO", "MgO", "MnO", "Al2O3"):
            comp[k] += W * o.get(k, 0.0)
        comp["Al2O3"] += W * o.get("TiO2", 0.0)
    comp["SiO2"] += W_lime * lime["SiO2"]
    comp["CaCO3"] += W_lime * lime["CaO"] * 100.09 / 56.08
    comp["Fe"] += W_fe
    comp["W_pig"] = W_pig
    comp["W_slag"] = W_slag
    return comp


COMP_A = _composition(
    68.0e3, dict(C=0.8942, SiO2=0.0399, CaO=0.0066, MgO=0.0025, MnO=0.00065),
    230.63e3, dict(TFe=0.5911, SiO2=0.0542, CaO=0.0454, MgO=0.0088, MnO=0.0036, Al2O3=0.0217, TiO2=0.0056),
    2927.0, dict(TFe=0.1701, SiO2=0.1040, CaO=0.0081, MgO=0.0029, MnO=0.3944, Al2O3=0.0654),
    11.226e3, dict(SiO2=0.0143, CaO=0.5457), 1456.0, 145.8e3, 49.0e3)
COMP_D = _composition(
    69.4e3, dict(C=0.8730, SiO2=0.0525, CaO=0.0035, MgO=0.0019, MnO=0.0010),
    195.5e3, dict(TFe=0.59005, SiO2=0.06428, CaO=0.05538, MgO=0.01549, MnO=0.0029, Al2O3=0.01964, TiO2=0.0012),
    4376.0, dict(TFe=0.1493, SiO2=0.2702, CaO=0.0083, MgO=0.00497, MnO=0.3004, Al2O3=0.04313),
    12.7e3, dict(SiO2=0.0282, CaO=0.5318), 0.0, 124.3e3, 48.8e3)

# Ore particle diameter d_p1 (volume-weighted over sinter, ore, pellet/metal, Mn ore; Table 1). For A this gives
# 1.94 cm; Yagi & Muchi (1970b) give d_p1 = 19.35 mm for the standard operation of furnace A.
D_ORE_A = 19.35e-3
D_ORE_D = (14.934 * 1.73 + 2.051 * 2.11 + 0.387 * 2.19) / (14.934 + 2.051 + 0.387) * 1e-2
# slag SiO2 (Table 1) for the silica reduction R8
W_SIO2_A, W_SIO2_D = 0.3350, 0.348

# Top pressure of the standard operation of furnace A in Yagi & Muchi (1970a, Table 2; 1970b, Figs. 2-17)
P0_A_1970 = 2.033e4      # kg/m2 (abs)
# Results of Yagi & Muchi (1970a) Table 2 (furnace A, hp from Eq. 12 / Eq. 13)
REF_1970A_T2 = {"Eq12": dict(Fb=2942.2, P0=2.033e4, Wo=252.0, Wc=67.00, Cr=421.3, Wp=158.6, x0=0.2206, y0=0.1966,
                             w0=0.0341, v0=0.0247, T0=576.7, eta_H2=0.42),
                "Eq13": dict(Fb=2942.2, P0=2.033e4, Wo=254.0, Wc=67.20, Cr=419.3, Wp=159.9, x0=0.2198, y0=0.1978,
                             w0=0.0342, v0=0.0247, T0=559.2, eta_H2=0.42)}

# Muchi Eq. (92), T_m = (1 - eta) T_flame + eta t_c: gas temperature at the tuyere level from the flame temperature.
# eta = (T_flame - T_m)/(T_flame - t_c) from the stage-1970b standard runs: t_c = solid temperature at the tuyere
# level (A 2086 K, D 2115 K), T_flame = raceway flame temperature with the coke entering at t_c, T_m = value read
# from Muchi's figures (A 2200 K, D 2195 K) [FIT]. With t_c kept at these values, the standard operation gives exactly
# the same T_m as with the value read from the figures. Used when the blast conditions change (1970b studies of blast
# temperature, steam and oxygen; any stage in the GUI when Tb, steam or O2 differ from the paper's data).
ETA92 = {"A": (0.609, 2086.0), "D": (0.616, 2114.6)}
