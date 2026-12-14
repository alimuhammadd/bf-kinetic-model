# Data sources

Rule followed: a number taken from a paper is used only after reading the full text of that paper (equations,
tables and figures on the page images), not only the abstract or the introduction. The three papers were
supplied by the lecturer as PDF files; every page was read as an image (150–250 dpi).

| Paper | Pages read |
|---|---|
| I. Muchi, *Mathematical model of blast furnace*, Trans. ISIJ **7** (1967) 223–237 | all 15 pages (Eqs. 1–106, Tables 1–6, Figs. 1–7) |
| J. Yagi, I. Muchi, *Improved mathematical model for estimating process variables in blast furnace*, Trans. ISIJ **10** (1970) 181–187 | all 7 pages (Eqs. 1–38, Tables 1–2, Figs. 1–6) |
| J. Yagi, I. Muchi, *Theoretical estimations on the longitudinal distributions of process variables in blast furnace and on its productivity*, Trans. ISIJ **10** (1970) 392–405 | all 14 pages (Eqs. 1–38, Figs. 1–17, nomenclature) |

Marks: **[ASSUMPTION]** = not in the papers, chosen here; **[FIT]** = adjusted to plant data;
**[MODEL CHOICE]** = the papers allow more than one reading, the one used is stated.

## 1. Stage 1967 — Muchi (1967)

| Item | Value | Source |
|---|---|---|
| Balance equations of gas and solids, rate expressions R1–R6, equilibrium constants K1 (three stages, Eqs. 14–18), K4, K5, heats of reaction, diffusivities (Eqs. 8–12), gas specific heat, Ranz single-particle heat transfer, Ergun pressure drop, raceway (Eqs. 96–99), wall heat loss (Eq. 106) | as printed | Muchi 1967 |
| Operating data of furnaces A and D (blast, humidity, top pressure, charge, particle sizes, bulk densities, compositions, hot metal and slag) | Tables 1–3, 5 | Muchi 1967 |
| k1 (indirect reduction by CO) | 347 exp(−3460/t), used in m/h | Muchi Eq. (13). Muchi's Fig. 1 is drawn in cm/min; Yagi & Muchi (1970b) write the "same" equation as exp(6.3586 − 6877.8/RT) in m/h, i.e. 1/0.6 times larger. Stage 1967 keeps 347 together with Muchi's fitted N (below), as in the validated v3.1 model **[MODEL CHOICE]** |
| Number of ore particles N | 4.49 × 10⁴ m⁻³ (furnace A); D scaled with the ore volume fraction and d_p⁻³ | Muchi p. 224 (determined by Muchi from the operating data of A) **[FIT by Muchi]** |
| k2 (solution loss) | 2.99 × 10¹³ exp(−80 000/RT) m³/kg·h | Yagi & Muchi 1970b Eq. (4); the 1967 print (2.99 × 10³) is a misprint |
| Bed voidage | 0.30 | **[FIT]** pressure at the tuyeres = observed blast pressure of A and D (within 3 %) |
| Ore porosity | 0.25 | **[ASSUMPTION]** inside the range of Muchi Fig. 2 (0–0.47) |
| Coke apparent density | 1000 kg/m³ | **[ASSUMPTION]** (result insensitive) |
| Gas thermal conductivity | 0.0242 (T/273)^0.8 W/m·K | **[ASSUMPTION]** N₂-like (not given) |
| Gas temperature at the tuyere level | D 2195 K, A 2200 K | read from Muchi Figs. 7 and 6 |
| Enthalpies in the raceway (flame temperature) | NASA 7-coefficient polynomials (`thermo.py`) | McBride, Zehe & Gordon, NASA/TP-2002-211556 |
| Si and Mn of the pig iron (carbon used in the hearth) | A 0.58 / 0.76 %, D 0.76 / 1.00 % | Muchi Table 3 |

## 2. Stage 1970a — Yagi & Muchi (1970a)

| Item | Value | Source |
|---|---|---|
| Silica reduction R8 = k8 β C_SiO2, k8 = 7.59 × 10⁴ exp(−62 870/RT) m/h, β = 0.078·6(1 − ε)/(φ d_c) | Eqs. (1)–(4) | 1970a (also 1970b Eqs. 15–16) |
| SiO₂ in the slag | A 33.5 %, D 34.8 % | Muchi Table 1 / Table 5 |
| Water-gas shift, forward 7.295 × 10¹¹ exp(−67 300/RT) x^½ v (P/T)^1.5 ε/√(1 + 14.158 wP/T), backward 1.386 × 10¹⁰ exp(−57 000/RT) y w^½ (P/T)^1.5 ε/(1 + 4.247 xP/T) | Eqs. (6)–(8), as printed | 1970a (data of Graven & Long, 800–1100 °C); used for furnace A; furnace D at equilibrium as in the paper |
| Heat-transfer coefficient | Ranz single particle Nu = 2 + 0.6 Re^½ Pr^⅓ (Eq. 12) or packed bed Nu = 2 + 0.6 (9 Re)^½ Pr^⅓ (Eq. 13) | 1970a Section V |
| Specific heat of each solid component (C, SiO₂, Al₂O₃, MnO, MgO, CaCO₃, CaO, FeO, Fe₃O₄, Fe₂O₃, Fe, pig iron, slag) | Eqs. (18)–(38), t in °C | 1970a Section VI; ranges joined over ~15 °C **[numerical]**; mean specific heats from 0 °C used as enthalpy c_s(t − 273.15) **[MODEL CHOICE]** |
| Composition of the charge for the component specific heat | kg/h of each species | Muchi Tables 1, 3, 5; the rest of the coke (ash other than SiO₂, CaO, MgO, MnO; volatiles) lumped with Al₂O₃; TiO₂ lumped with Al₂O₃ **[ASSUMPTION]** |
| Table 2 (furnace A): Fb 2942.2 Nm³/min, P0 2.033 × 10⁴ kg/m², W_o 252.0 / 254.0 t/h, W_c 67.00 / 67.20 t/h, C_r 421.3 / 419.3, W_p 158.6 / 159.9, x0 0.2206 / 0.2198, y0 0.1966 / 0.1978, w0 0.0341 / 0.0342, v0 0.0247, T0 576.7 / 559.2 K, η_H2 0.42 | printed | 1970a Table 2 |
| Fig. 1 (silicon): melt-down level 20.5 m, tuyere level 23.0 m, linear melt temperature 1673 K → t1 = 1822 (heat balance) / 1872 / 1922 K; Si at the tuyeres 0.245 / 0.33 / 0.43 wt%, f_Si 0.048 / 0.065 / 0.088 | read from Fig. 1 (250 dpi) | 1970a |
| H₂ utilisation in plants 0.40–0.45 (Loginov; Richmond), 0.319–0.476 (Kotov) | text | as reported by 1970a (secondary citations) |

## 3. Stage 1970b — Yagi & Muchi (1970b)

| Item | Value | Source |
|---|---|---|
| Pressure P′ in the overall rates of R1, R2, R4, R5, R6, R7 (concentrations ∝ P′, diffusivities ∝ 1/P′) | Eqs. (2)–(14) | 1970b |
| Ore diameter d_p1 in R1 and R5 | 19.35 mm (standard) | 1970b Figs. 3–10 captions |
| Number of ore particles N₁ | from the ore volume fraction of the bed (Muchi Table 1) and d_p1 | **[ASSUMPTION]** (not given in 1970b; no fit) |
| k1 | exp(6.3586 − 6877.8/RT) m/h (Eq. 32); alternatives Eqs. (33)–(36): E = 18.51, 10, 13, 16 kcal/mol | 1970b Section VI.1 |
| k2 | standard: Eq. (4); Fig. 14: A exp(−59 000/RT), A = 10¹¹, 10¹², 10¹³; Figs. 15–16: 10¹² exp(−59 000/RT) | 1970b Section VI.2 and Fig. 16 caption |
| Standard operation (furnace A) | P0 2.033 × 10⁴ kg/m², Fb 2942.2 Nm³/min, Tb 1366 K, steam 23.2 g/Nm³, x_O2 = 0 | 1970b figure captions |
| Figs. 6, 7, 9 | P0 = 1.433 × 10⁴ kg/m² | captions |
| Steam with constant flame temperature | w_st − 23.2 = 0.124 (Tb − 1366) g/Nm³ (Eq. 30), flame temperature 2234 ± 5 K | 1970b Section V.5 |
| Wall heat loss | Q_w° = (400 D_b + 1000 D_h + 100) × 10³ kcal/h (Eq. 37), factor k = Q_w/Q_w° | 1970b Section VI.4 (= Muchi Eq. 106) |
| Pre-reduction | iron charged as hematite + metallic iron, f_s0 = metallic fraction | 1970b Section V.7 |
| Values of the figures (W_p, C_r vs the variable) | Figs. 3–7, 9, 11, 15, 17 read by eye at 220 dpi (±1 t/h, ±2 kg/t, ±3 % in Fig. 11) | `bfkin/paper_data.py` |
| Numbers in the text: Tb 1366 → 1466 K: C_r −26.1 kg/t, W_p +8.48 %; steam: −8.25 kg C/t per 10 g/Nm³; O₂: +5.45 % W_p per %; wall k 0 → 1: W_p −7.6 %, C_r +3.5 % | text | 1970b |
| Oil per Nm³ of blast kept when Fb changes | — | **[ASSUMPTION]** (not stated) |

## 4. Productivity mode

The production rate is found by scaling all charge flows (ore, limestone, coke and the hot metal and slag that
follow) by s and the coke per unit of ore by q until (1) f_s = 0.99 at the tuyere level and (2) the coke
reaching the tuyeres equals what is burned there plus carburisation of the hot metal plus dust. The papers
iterate W_o and W_c until the shooting from the top meets the tuyere conditions with f_s = 1 (1970b Section IV)
**[MODEL CHOICE: f_s = 0.99]**. The dust rate is kept constant, as in 1970b.

## 5. 2D extension (`bfkin/kinetic2d.py`)

The 2D model uses the kinetics, balances and data of the three papers unchanged (stage 1970b, furnace A); the
radial structure comes from two further papers of the same group (supplied by the student, PDF), both read in full:

| Paper | Pages read | Used for |
|---|---|---|
| K. Kuwabara, I. Muchi, *Mathematical model of blast furnace with radially distributed burdens*, Trans. ISIJ **17** (1977) 321–328 | full text of all 8 pages (Eqs. 1–20, nomenclature, results text) | V-shaped layers: vertical thickness of the coke and ore layers J(ξ) (Eqs. 4, 17); assumption that the radial structure is the same at the same ξ = r/R in every block; layer 1 = coke, layer 2 = ore; α1 = 25°, α2 = 28° for B.F.(DII); softening 1200–1400 °C |
| J. Yagi, *Two-dimensional simulation on the gas flow and heat transfer in the blast furnace*, Trans. ISIJ **22** (1982) 884–892 | full text of all 9 pages; page 889 (Eqs. 21–22, Figs. 6–7) checked on the page image (200 dpi) | vector Ergun equation and continuity (Eqs. 1–5); voidage of sinter and coke layers ε = 0.403 (100 d_p)^0.14 and ε = 0.153 log d_p + 0.724 (Eqs. 21–22, after Yamada et al.; checked against Fig. 7: 0.45 and 0.52 at the average sizes of Fig. 6) |

| Item | Value | Source |
|---|---|---|
| Charge volumes per charge, furnace A | coke 21.10 m³, ore 17.54 m³ + limestone 1.04 m³ | Muchi 1967 Table 1 |
| Angles of repose | coke 25°, ore 28° (default); 25°/32° and 28°/25° as variants | Kuwabara & Muchi 1977 for their furnace; **[ASSUMPTION]** for furnace A |
| Ring voidage | volume-weighted layer voidages (Yagi 1982 Eqs. 21–22), scaled so that the furnace mean is the 1D value 0.30 | **[MODEL CHOICE]** (keeps 2D = 1D for uniform rings) |
| Ring particle diameter | Muchi Eq. (82) with the ring volume fractions, scaled to the 1D mean | Muchi 1967 |
| Cohesive zone permeability | axial × 0.1, radial through the coke slits | **[ASSUMPTION]** |
| Raceway depth, gas share of the deadman rings | 1.5 m, 5 % of the area share | **[ASSUMPTION]** |
| Radial conduction of the bed | radiative effective conductivity 2.29 × 10⁻⁷ d T³ W/m·K (upper estimate) | **[ASSUMPTION]** (standard radiative term) |
| Descent of the solids | uniform plug flow in every ring | **[ASSUMPTION]** (Yagi 1982 uses potential flow; nearly uniform in the shaft) |
| Coke per m³ of mixed bed | W_coke / F_s = 68 000 / 271.7 = 250 kg/m³ | Muchi 1967 Tables 1, 3 |

| Layer-resolved gas flow (`layers2d.py`) | fine grid 0.10 m × 0.05 m; layer surfaces of Kuwabara & Muchi carried down with uniform descent; layer voidages = Yagi Eqs. 21–22 × one factor so that ore and coke layers in series have the Ergun resistance of the 1D bed (ε 0.30, d_p 29.7 mm) → ore 0.289, coke 0.346 | Kuwabara & Muchi 1977 Eq. 5 (mean bed of a layer pair) **[MODEL CHOICE]** |
| Softened ore layers (cohesive zone) on the fine grid | permeability × 0.1 (same factor as the ring model) | **[ASSUMPTION]** |
| Ring cross flows from the fine grid | mass balance of the fine field; axial ring flows averaged over one layer pair (the ring model is a bed of layer pairs) | **[MODEL CHOICE]** |

Check: with identical rings (uniform burden, uniform tuyere gas, no cohesive resistance, shared wall loss) the 2D
solution equals the 1D solution (|ΔT|, |Δt| < 0.1 K, |Δf_s| < 1e-4; `tests/test_kinetic2d.py`). The fine-grid
flow conserves mass to 1e-6 and moves < 3 % of the gas between rings when the layers are horizontal.

## 6. AI surrogate (`surrogate.py`)

Not data from a paper: Gaussian-process regression (squared-exponential kernel, one length scale per input,
noise term; hyperparameters by maximum marginal likelihood) trained on runs of this program's 2D model. Training
design: 40-point Latin hypercube (seed 20261211) over ore angle 21.5–33° (coke 25°), Tb 1266–1466 K, Fb
2500–3400 Nm³/min, x_O2 0–0.04, plus the stored runs with the standard blast (peripheral case mapped to the ore
angle with the same tan α_ore − tan α_coke). Test: 10 random points not used for training. Fields through PCA
(at most 12 components, about 99.4–99.6 % of the variance).

## 7. Overall balances (`balances.py`) and ferrous burden mix (`burden.py`)

| Item | Value | Source |
|---|---|---|
| Element balances C, O, H, Fe | boundary flows of the 1D run (top gas computed; coke, oil, ore, limestone, blast as charged) | this program |
| Hot-metal analysis for C, Fe | A: C 4.59 %, Si 0.58, Mn 0.76, P 0.184, S 0.038 %; D: Si 0.76, Mn 1.00, P 0.122, S 0.028 % | Muchi 1967 Table 1 (C: `BASIS_A/D`) |
| Heat balance | absolute enthalpies (formation + sensible, NASA polynomials of `thermo.py`); limestone CaCO₃ = CaO + CO₂ with 42.5 × 10³ kcal/kgmol | Muchi 1967 Sect. III-2 (ΔH₄) |
| Tapping temperature | A 1450 °C, D 1377 °C (hot metal and slag) | Muchi 1967 Table 1; slag = hot-metal temperature **[ASSUMPTION]** |
| Slag enthalpy | 1700 kJ/kg at 1500 °C, cp 1.2 kJ/kg K | `thermo.h_slag_liquid` (literature range 1260–1880 kJ/kg) |
| Remainder of the heat balance | heat leaving below the tuyeres (hearth, tuyere cooling) + MnO reduction (no data) + lumped slag enthalpy | not computed by the model |
| Analyses of sinter, pellets, lump ore | TFe 54.63 / 62.27 / 62.69; SiO₂ 5.53 / 6.29 / 2.38; CaO 11.50 / 1.80 / 0.16; MgO 2.16 / 0.77 / 0.14; Al₂O₃ 2.53 / 1.62 / 1.58 wt % | Guo et al., *Metals* **16** (2026) 12, Table 2 (full text read) |
| Softening T10 / T40, melting Ts / dripping Td | sinter 1170 / 1262, 1294 / 1535 °C; pellets 1056 / 1135, 1162 / 1418 °C; lump 922 / 1144, 1217 / 1366 °C | Guo et al. 2026, Tables 6–7 |
| Particle sizes | sinter 1.85 cm, lump ore 2.18 cm (Table 1); pellets 10–13 mm → 11.5 mm | Muchi 1967 Table 1; Gavel et al., *Ironmaking & Steelmaking* **48** (2021) 359 (TU Delft repository full text) |
| Bulk densities | sinter 21.00 t / 12.22 m³, lump ore 12.40 t / 4.98 m³, metal-pellet 0.20 t / 0.10 m³, limestone 1.70 t / 1.04 m³ | Muchi 1967 Table 1 |
| Chemistry of a mix | furnace A ore analysis + (mix − furnace A mix) from Guo et al.; furnace A mix 62.5 / 0.6 / 36.9 % by mass | **[MODEL CHOICE]** (gives back furnace A exactly) |
| Limestone of a mix | keeps CaO − B₀ SiO₂ of furnace A (B₀ = its CaO/SiO₂ incl. limestone), never < 0 | **[MODEL CHOICE]** |
| Heat of fusion of a mix | scaled with the liquid mass (pig + slag) | **[ASSUMPTION]** |
| T10, Td of a mix | mass-weighted | **[ASSUMPTION]**; Gavel et al. 2021 and Li et al., *Metals* **10** (2020) 1254 show mixes are not linear (shrinking like the pellets, dripping like the sinter) |
| Reduction rate per material (level 2, switch) | sinter: k and De of the three stages from Usui et al., ISIJ Int. 31 (1991) 425, p. 7, method (b), with the hematite→magnetite constant blended across 1003 K; pellets: the rate of the papers (Muchi 1967); lump ore: pellet rate × 0.988·exp[9.0(1 − 1173.15/T)], two numbers fitted to the lump curves of Heikkilä et al., Steel Res. Int. 91 (2020) 2000047, Fig. 3 (Oulu repository version, 7 pp) | single-particle check against Heikkilä Fig. 3 (digitised, bfkin/data/heikkila_fig3.json): rms pellets 5.9, sinter 8.6 (no fitting), lump 2.3 % points (fitted). Pellet and lump density 5240·0.75 kg/m³ is an assumption; sinter 3800 kg/m³ from Usui Table 1. In the furnace R1 is the sum over materials, each with its own size (scaled with the mix size) and area share |

## 8. Moving pictures (`anim.py`)
Burden layers: the ore/coke cells of the fine grid turned into a "layer phase" (+1 at every boundary down each
column), moved at a fixed number of layers per second (steady state: one charge per cycle in every column). Gas
tracers: along the computed mass flux, speed ∝ G T / p. Time scales are not real (burden sped up, gas slowed down).
