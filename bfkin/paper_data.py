"""
Values read from the figures and tables of the three papers (furnace A unless stated).

Muchi (1967): Tables 4 and 6 (top gas, calculated and observed) are in muchi_cases.REF_A / REF_D and the
    profiles of Figs. 6 and 7 in data/muchi_fig*.csv (used by muchi_validation).
Yagi & Muchi (1970a), Trans. ISIJ 10:181: Table 2 is printed (exact numbers); Fig. 1 was read from the page at
    250 dpi.
Yagi & Muchi (1970b), Trans. ISIJ 10:392: Figs. 3-7, 9, 11, 15, 17 were read by eye from the page images at
    220 dpi (reading accuracy about +-1 t/h for W_p, +-2 kg/t for C_r, +-3 % in Fig. 11). The numbers written
    in the text are exact and are listed in TEXT_1970B.
"""

# ------------------------------------------------------------------ Yagi & Muchi (1970a)
TABLE2_1970A = {
    "Eq. (12)": dict(Fb=2942.2, P0=2.033e4, Wo=252.0, Wc=67.00, Cr=421.3, Wp=158.6, x0=0.2206, y0=0.1966,
                     w0=0.0341, v0=0.0247, T0=576.7, eta_H2=0.42),
    "Eq. (13)": dict(Fb=2942.2, P0=2.033e4, Wo=254.0, Wc=67.20, Cr=419.3, Wp=159.9, x0=0.2198, y0=0.1978,
                     w0=0.0342, v0=0.0247, T0=559.2, eta_H2=0.42),
}
# Fig. 1: values at the tuyere level for three melt temperatures t1 (K)
FIG1_1970A = {1822.0: dict(f_Si=0.048, Si=0.245), 1872.0: dict(f_Si=0.065, Si=0.33),
              1922.0: dict(f_Si=0.088, Si=0.43)}

# Fig. 3: production rate, carbon ratio and top gas against the H2 utilisation at the top, furnace A, Table 2
# operation; read from the figure at 400 dpi (about +-0.1 t/h, +-0.5 kg/t, +-0.0005)
FIG3_1970A = dict(eta=[0.20, 0.25, 0.30, 0.35, 0.40], Wp=[153.1, 155.1, 156.6, 157.6, 158.2],
                  Cr=[442.8, 435.1, 430.0, 426.1, 422.9], x0=[0.2305, 0.2272, 0.2253, 0.2242, 0.2237],
                  y0=[0.1887, 0.1919, 0.1938, 0.1950, 0.1955])
# H2 utilisation at the top in practical operation, as reported by the paper (Sec. IV)
ETA_H2_PLANTS = (0.40, 0.45)

# ------------------------------------------------------------------ Yagi & Muchi (1970b)
# each entry: x values, W_p (t/h), C_r (kg C/t pig), conditions (caption), x label
FIGS_1970B = {
    "P0": dict(fig="Fig. 3", x=[1.433e4, 2.0e4, 3.0e4, 4.0e4, 5.0e4, 6.0e4],
               Wp=[146.0, 151.5, 158.0, 161.0, 162.0, 162.0], Cr=[469.0, 447.0, 428.0, 421.0, 416.0, 413.5],
               xlabel="Top pressure P0 (kg/m²)", cond="dp1 = 19.35 mm, Fb = 2942.2 Nm³/min, Tb = 1366 K, "
               "w = 23.2 g/Nm³, xO2 = 0"),
    "P0_Fb3500": dict(fig="Fig. 3 (dashed)", x=[1.433e4, 2.0e4, 3.0e4, 4.0e4, 5.0e4, 6.0e4],
                      Wp=[173.0, 181.0, 187.0, 190.0, 191.5, 192.5], Cr=[471.0, 451.0, 432.0, 423.0, 418.0, 416.0],
                      xlabel="Top pressure P0 (kg/m²)", cond="Fb = 3500 Nm³/min"),
    "dp1": dict(fig="Fig. 4", x=[13.0, 15.0, 20.0, 25.0, 30.0], Wp=[162.0, 161.0, 153.5, 147.0, 142.5],
                Cr=[419.0, 421.0, 442.0, 456.0, 469.0], xlabel="Ore diameter dp1 (mm)",
                cond="P0 = 2.033e4 kg/m², Fb = 2942.2 Nm³/min, Tb = 1366 K"),
    "Fb": dict(fig="Fig. 5", x=[2000.0, 6000.0], Wp=[105.0, 285.0], Cr=[425.0, 476.0],
               xlabel="Blast volume Fb (Nm³/min)", cond="P0 = 2.033e4 kg/m² (both lines straight in the paper)"),
    "Tb": dict(fig="Fig. 6", x=[1366.0, 1391.0, 1416.0, 1441.0, 1466.0], Wp=[145.3, 148.6, 151.5, 154.3, 157.5],
               Cr=[467.5, 458.0, 451.5, 447.0, 443.0], xlabel="Blast temperature Tb (K)",
               cond="P0 = 1.433e4 kg/m², steam constant"),
    "Tb_steam": dict(fig="Fig. 7", x=[1366.0, 1391.0, 1416.0, 1441.0, 1466.0],
                     Wp=[145.3, 150.0, 154.5, 158.3, 160.5], Cr=[469.0, 457.5, 448.0, 439.0, 436.5],
                     xlabel="Blast temperature Tb (K)",
                     cond="P0 = 1.433e4 kg/m², steam from Eq. (30) (flame temperature kept)"),
    "xO2": dict(fig="Fig. 9", x=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0], Wp=[143.5, 157.0, 170.0, 181.0, 189.0, 192.5],
                Cr=[468.0, 464.0, 466.0, 476.5, 488.0, 501.0], xlabel="Oxygen enrichment xO2 (%)",
                cond="P0 = 1.433e4 kg/m²"),
    "hp": dict(fig="Fig. 15", x=[10.0, 25.0, 41.0, 50.0, 75.0, 100.0, 150.0],
               Wp=[152.3, 153.7, 155.2, 156.0, 157.9, 159.0, 159.7],
               Cr=[440.0, 434.5, 430.4, 429.0, 426.5, 425.3, 423.0],
               xlabel="Heat-transfer coefficient hp (kcal/m²·h·°C)", cond="standard operation"),
    "wall": dict(fig="Fig. 17", x=[0.0, 0.25, 0.5, 0.75, 1.0], Wp=[169.5, 165.4, 162.2, 159.4, 157.0],
                 Cr=[415.3, 417.5, 421.0, 425.8, 430.5], xlabel="Wall heat-loss factor k = Qw/Qw° (-)",
                 cond="standard operation"),
}
# Fig. 11: rate of increase in production rate xi_p and coke saving zeta_c (%) vs pre-reduction (this work)
FIG11_1970B = dict(fs0=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], xi_p=[0.0, 17.0, 35.0, 50.0, 60.0, 70.0],
                   zeta_c=[0.0, 15.0, 26.0, 35.0, 42.0, 42.0])

# numbers written in the text of 1970b (exact)
TEXT_1970B = {
    "Tb": "Tb 1366 -> 1466 K: C_r decreases by 26.1 kg/t and W_p increases by 8.48 % (P0 = 1.433e4)",
    "Tb_steam": "steam injection with constant flame temperature: C_r decreases by 8.25 kg C/t per 10 g/Nm³ "
                "of steam at 1416 K",
    "xO2": "W_p increases by 5.45 % per % of oxygen enrichment (observed 5.4-5.6 %)",
    "wall": "k = 0 -> 1: W_p decreases by 7.6 % and C_r increases by 3.5 %",
    "k1": "a k1 with a higher activation energy gives a higher W_p and a lower C_r (no numbers given)",
    "k2": "changing the frequency factor of k2 (1e11-1e13, E = 59 kcal/mol) hardly changes the productivity; "
          "solution loss + direct reduction consume about 16 % of the charged coke",
    "P0": "the gain in W_p and the drop in C_r are large below about 4 atm top pressure",
}
TEXT_NUMBERS_1970B = {"Tb_dCr": -26.1, "Tb_dWp_pct": 8.48, "steam_dCr_per10g": -8.25, "xO2_dWp_pct_per_pct": 5.45,
                      "wall_dWp_pct": -7.6, "wall_dCr_pct": 3.5}
