# BF Kinetic Model — Muchi (1967), Yagi & Muchi (1970a, 1970b)

**Online app:** https://bf-kinetic-jiaming.streamlit.app (Streamlit Community Cloud; from mainland China it may need a VPN, or run it locally as in §1).

One steady one-dimensional kinetic model of the iron blast furnace, rebuilt **in three stages, one per paper**:

| Stage | Paper | What the stage adds |
|---|---|---|
| `1967` | Muchi, I. (1967) *Mathematical model of blast furnace*. Trans. ISIJ **7**, 223–237 | the basic model: gas and solids in counter-current from the stock line to the tuyere level; indirect reduction of the ore by CO and H₂ (unreacted-core model, three reduction stages), solution loss, direct reduction of molten wüstite, limestone decomposition, coke + H₂O; water-gas shift at equilibrium; heat exchange gas–solid (Ranz, single particle); Ergun pressure drop; raceway flame temperature; rates at 1 atm; linear specific heat of the solids |
| `1970a` | Yagi, J., Muchi, I. (1970a) *Improved mathematical model for estimating process variables in blast furnace*. Trans. ISIJ **10**, 181–187 | reduction of silica in slag by coke (silicon in pig iron, Eqs. 1–4); water-gas shift as a rate (Eqs. 6–8, furnace A); specific heat of the solids from their components (Eqs. 18–38); heat-transfer coefficient from Ranz single particle (Eq. 12) or packed bed (Eq. 13) |
| `1970b` | Yagi, J., Muchi, I. (1970b) *Theoretical estimations on the longitudinal distributions of process variables in blast furnace and on its productivity*. Trans. ISIJ **10**, 392–405 | effect of gas pressure on the rates (Eqs. 2–14); ore diameter d_p1 in the ore reactions; k1 from Eq. (32) and k2 from Eq. (4) (10¹² exp(−59 000/RT) in the k2 and h_p studies, Figs. 14–16); **productivity mode**: the production rate of pig iron W_p and the carbon ratio C_r are computed; parametric studies (top pressure, ore size, blast volume and temperature, steam, oxygen, pre-reduction, k1, k2, h_p, wall heat loss) |

The two furnaces are those of Muchi (1967): **A** (oil injection) and **D**. All operating data come from the
papers (see `DATA_SOURCES.md`). Course project for Ferrous Metallurgy (I), USTB.

**2D extension.** The same kinetics and balances, solved in an axisymmetric r–z furnace (`bfkin/kinetic2d.py`):
rings of equal area with their own ore/coke ratio from the V-shaped layers of Kuwabara & Muchi (1977, Trans. ISIJ
17:321), layer voidage from Yagi (1982, Trans. ISIJ 22:884, Eqs. 21–22), 2D gas flow from the vector Ergun equation
(Yagi 1982, Eqs. 1–5) with radial cross flows between the rings, cohesive zone from the computed solid temperature.
With identical rings the 2D model reproduces the 1D model (< 0.1 K). The gas flow is resolved layer by layer on a
fine grid (`bfkin/layers2d.py`), and an AI surrogate (Gaussian processes) gives instant 2D results (§7–8).

---

## 1. Installation (once)

1. Install **Python 3.11 or newer** from python.org (Windows: tick "Add Python to PATH").
2. Open this folder in VS Code (File → Open Folder) and open a terminal (Terminal → New Terminal).
3. Install the libraries (the Tsinghua mirror is fast from China):

```
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

(macOS: `pip3` / `python3`.) This installs what the web app needs. The desktop app and the tests need PySide6 and
pytest as well: `pip install -r requirements-desktop.txt`.

## 2. Running

Web app (main front-end): `python -m streamlit run streamlit_app.py`.

Desktop app:

```
python main.py
```

Tests (about 4–5 minutes, most of it the productivity test):

```
python -m pytest -q
```

Language: menu *Language* → English / 中文 (applied at the next start). Text size: menu *View*.

## 3. The application

| Tab | What it does |
|---|---|
| **1 Model** | choose the stage (paper), the furnace (A or D) and the mode; change the operating conditions; *Run model* → longitudinal profiles (temperatures, reduction degree, limestone decomposition, gas composition, pressure), reaction rates and a table (W_p, C_r, coke rate, top gas, η_CO, η_H₂, reduction at the tuyeres, Si in pig iron for 1970a/b). *Load the paper's conditions* restores the data of the paper. |
| **2 Reproduction of the papers** | every figure and table of the three papers that the model can reproduce, drawn **next to the paper's values** with a short comparison (change over the range, direction, standard point). Stored results open instantly; *Recompute* runs the model again. |
| **3 Operating study (1970b)** | your own study: W_p and C_r of furnace A against one variable (top pressure, blast volume, blast temperature, steam, O₂, ore diameter, pre-reduction). |
| **4 2D model** | furnace section (gas and solid temperature, reduction degree, local gas utilisation) with cohesive zone, isotherms and gas-flow arrows; top gas across the radius; 1D vs 2D profiles; *View → Layer-resolved gas flow*: ore and coke layers, gas velocity with streamlines, pressure, gas temperature on the fine grid. Burden distribution (layered 25°/28°, central coke 25°/32°, uniform, peripheral coke 28°/25°) and blast temperature; stored runs open at once, other inputs are computed (about 3 min). |
| **5 AI surrogate** | instant 2D prediction for any ore angle of repose, blast temperature, blast volume and O₂ inside the training box, with the test error of each output. |
| **6 Log** | what was run and the main results. |

Modes:
- **Plant production rate** — the charge (ore, coke, limestone per hour) is the plant's; the model gives the
  profiles and the top gas (as in Muchi 1967).
- **Productivity** — the model finds the production rate W_p and the coke (carbon ratio C_r) for which the ore is
  reduced at the tuyere level (f_s = 0.99) and the coke reaching the tuyeres equals what is burned there plus
  carburisation and dust (as in Yagi & Muchi 1970b, Section IV; see §5).

## 4. Results in short

**Stage 1967 (Muchi 1967)** — profiles of furnaces A and D drawn on the paper's Figs. 6 and 7 (tab 2). Coke rate
that closes the carbon balance: D 547 kg/t (plant 558, −1.9 %), A 440 kg/t (plant 466, −5.6 %).

**Stage 1970a** — Table 2 (furnace A): W_p 137.4 t/h and C_r 451 kg C/t with h_p from Eq. (12) (paper 158.6 and
421.3); 149.0 and 435 with Eq. (13) (paper 159.9 and 419.3). The paper prescribes the H₂ utilisation at the top
(η_H₂ = 0.42); in this model it is a result (0.21–0.24); by the paper's own Fig. 3 a lower η_H₂ lowers W_p and
raises C_r. Fig. 1 (silicon): the increase of Si with the melt temperature is reproduced (×1.77 against ×1.76
from 1822 to 1922 K); the level is about 2 times the paper's (the melt-zone geometry of that calculation is not
given).

**Stage 1970b** — standard operation of furnace A: W_p 149.2 t/h, C_r 427.6 kg C/t (paper about 155–157 t/h and
430–435 kg C/t). Direction of the change against the paper (tab 2, guide §6.4): same direction for top
pressure (much weaker), ore diameter, blast volume (W_p), blast temperature (weaker), steam (weaker), oxygen
(+2.3 % W_p per % O₂ against 5.45 %), h_p, wall heat loss (k 0 → 1: W_p −4.8 %, C_r +3.2 %; paper −7.6 %,
+3.5 %) and k1 (higher activation energy → higher W_p, lower C_r, as the paper states). Different: C_r against
blast volume (paper rises; model has no clear trend), and k2 changes W_p by 3 % (paper: hardly any change).

**Numerical caution.** The condition f_s = 0.99 at the tuyeres is very flat against the production rate, and the
steady solution depends somewhat on the starting profile: from another starting guess the standard operation
converged to 141.8 t/h and 436.7 kg C/t. All studies are therefore computed by continuation from one standard
solution; differences below about ±3–5 t/h (top pressure, k1, single h_p points) should not be read as
physical effects.

## 5. What is not exactly as in the papers (read before presenting)

- **η_H₂ at the top.** 1970a/b use the H₂ utilisation at the top as an *input* boundary condition (0.20–0.42).
  This model solves the two-point boundary-value problem directly, so η_H₂ comes out of the kinetics.
- **Productivity condition.** The papers iterate W_o, W_c (ore and coke rates) until the shooting from the top
  meets the tuyere conditions with f_s = 1. Here, all charge flows are scaled by s and the coke per ore by q until
  f_s = 0.99 at the tuyere level and the coke balance closes (f_s = 1 cannot be reached by the unreacted-core
  rate in a finite height; the last 1 % is reduced by carbon in the hearth, as in Muchi's "direct reduction"
  boundary).
- **Heat of reaction shared between gas and solids** (α′, β′, … of 1970b) is not given numerically in the
  papers; all heat of reaction goes to the solids, as in Muchi (1967).
- **Specific heat of the solids (1970a).** Eqs. (18)–(38) are mean specific heats from 0 °C; they are used in the
  same energy-equation form as Muchi's linear specific heat (`cs_ref = "degC"`, enthalpy c_s·(t − 273.15)).
  The printed form with t in K is available as `cs_ref = "K"` (top gas about 30 K colder).
- **Water-gas shift, 1970a (furnace A).** The printed forward and backward rates (Eqs. 6–8) are used as printed;
  outside 800–1100 °C the printed backward rate does not vanish at equilibrium (the option `yagi1970_K7` uses
  detailed balance instead).
- **Number of ore particles (1970b).** N₁ is not given in 1970b; it is computed from the bed composition of
  Muchi's Table 1 and d_p1 (no fitting). In 1967 Muchi fitted N = 4.49 × 10⁴ m⁻³ to furnace A; the stage 1967
  keeps that value.
- **Oil injection when the blast volume changes (Fig. 5).** The oil per Nm³ of blast is kept (the paper keeps
  steam and O₂ per Nm³ of blast and does not say what it does with the oil).
- **Numerics.** Pseudo-transient method of lines (BDF, sparse Jacobian) instead of the Runge–Kutta–Gill shooting
  of the papers; switches between reduction stages, melting and reaction stop are smoothed over a few kelvin
  or 0.2–1 % of conversion so that the solver converges.

## 6. Files

| File | Content |
|---|---|
| `bfkin/kinetic1d.py` | the model: rates, balances, boundary conditions, solver, carbon balance |
| `bfkin/kinetic2d.py` | the 2D model: rings, layered burden, ring bed properties, 2D gas flow, solver, stored runs |
| `bfkin/layers2d.py` | layer-resolved fine-grid gas flow coupled with the rings |
| `bfkin/surrogate.py` | AI surrogate (Gaussian processes, PCA of the fields); `bfkin/data/surrogate2d.json` trained model, `bfkin/data/ai2d/` training and test runs |
| `bfkin/plot2d.py` | drawings of a 2D run (section, top gas, 1D vs 2D, layer-resolved panels) |
| `bfkin/data/repro2d/` | stored 2D runs (4 burden distributions × 3 blast temperatures; `python tools/make_repro2d.py` recomputes them, about 30–40 min) |
| `web/index.html` | the web version: one self-contained page (no internet needed), opened in any browser |
| `bfkin/stages.py` | the three stages (`configure(furnace, stage)`), productivity mode, operating changes of 1970b |
| `bfkin/muchi_cases.py` | data of furnaces A and D (Muchi 1967 Tables 1–6), charge composition, 1970a/b constants |
| `bfkin/silicon.py` | silicon in pig iron along the melt zone (1970a Fig. 1) |
| `bfkin/studies.py` | the parametric studies of 1970b |
| `bfkin/paper_data.py` | the paper values (tables printed, figures read from the pages) |
| `bfkin/reproduction.py` | computation and drawing of tab 2 |
| `bfkin/muchi_validation.py` | overlay on Muchi's Figs. 6 and 7 |
| `bfkin/gui/` | the interface (PySide6), English / 中文 |
| `bfkin/data/repro/` | stored results of tab 2 (`python tools/make_repro.py all` recomputes them, about 1 h) |
| `tests/` | automated tests |
| `DATA_SOURCES.md` | every number and where it comes from |
| `PROJECT_NOTES.md` | design decisions, comparison tables, audit |

## 7. The 2D model (`bfkin/kinetic2d.py`, `bfkin/layers2d.py`)

**What is 2D.** Two grids work together.
- *Rings* (6 rings of equal area following the wall, ξ = r/R, × 81 levels): in every ring the balance equations
  and rates of the three papers are solved (the same function `kinetic1d.deriv_v`). The rings differ by their
  ore/coke ratio (V-shaped layers, Kuwabara & Muchi 1977 Eqs. 4, 17), particle size (Muchi Eq. 82), voidage
  (Yagi 1982 Eqs. 21–22), tuyere gas (raceway near the wall, little gas to the deadman) and wall loss (outer ring).
- *Fine grid* (0.10 m × 0.05 m, about 18 000 cells in furnace A): every cell is ore or coke, layer by layer; the
  gas flow is the vector Ergun equation through the individual layers (Yagi 1982 Eqs. 1–5). Softened ore layers
  in the cohesive zone (1200–1400 °C) let little gas through, so the gas passes the coke slits. The radial gas
  exchange between the rings is taken from this field by mass balance (averaged over one coke + ore layer pair);
  the ring temperatures give the fine grid its gas density and its cohesive zone. The two are iterated.

The shape of the cohesive zone is a result. With identical rings and the ring-grid gas model the 2D model
reproduces the 1D model (|ΔT| < 0.1 K); the fine-grid flow conserves mass exactly (`tests/test_kinetic2d.py`).

**Results.** See the web page or tab 4: 4 burden distributions × 3 blast temperatures, stored in
`bfkin/data/repro2d` (`*_fine.npz` = fine-grid fields). More central coke → hotter centre, cohesive zone higher at
the centre, lower gas utilisation; peripheral coke → the opposite.

**Assumptions of the 2D part** (not in the papers): angles of repose for furnace A (Kuwabara & Muchi's values for
their furnace), permeability of the softened ore × 0.1, raceway depth 1.5 m, 5 % of the tuyere gas to the deadman
rings, uniform descent of the solids, layer voidages scaled so that the layers in series have the resistance of
the 1D bed. See `DATA_SOURCES.md` §5.

## 8. AI surrogate (`bfkin/surrogate.py`, tab 5)

Gaussian-process regression trained on runs of the 2D model (`tools/make_ai2d.py`: 40 Latin-hypercube training
points + 10 random test points; plus the stored runs with the standard blast). Inputs: ore angle of repose
21.5–33° (coke 25°), blast temperature 1266–1466 K, blast volume 2500–3400 Nm³/min, O₂ enrichment 0–4 %. Outputs:
top gas temperature and η_CO (mixed and per ring), pressure drop, top of the cohesive zone per ring, and the full
2D fields (gas and solid temperature, reduction degree, local η_CO) through principal components. The errors on the
test runs are stored with the model (`bfkin/data/surrogate2d.json`) and shown in tab 5 and on the web page.
Retrain: `python tools/train_surrogate.py`. The surrogate reproduces the 2D model inside the training box only.

## 9. Web version

`web/index.html` is one self-contained file (no internet needed): 2D furnace, layer-resolved gas flow, AI surrogate
(sliders, instant 2D picture), 1D vs 2D, parameter study, validation against 1970b, 1D profiles, equation list,
data tables. Rebuild after new runs: `python web/build_web.py`.

## 10. Streamlit app (run the model from a web page)

`streamlit_app.py` is a web front-end on the same package, in a "cast house" design: the furnace itself is the main
picture on every page and the numbers sit at the height where they happen. Pages: overview; 1D run with any operating
condition (furnace A or D, stage 1967 / 1970a / 1970b, plant or productivity mode, reaction rates R1-R8 along the
height, results table);
2D furnace (stored runs or a new case, about 3 min; gas temperature, solid temperature, reduction, CO utilisation,
top gas across the throat, ring table); layer-resolved gas flow; AI surrogate (instant 2D furnace, best burden
distribution, check against the 2D model); validation (Muchi 1967 Figs. 6-7, Yagi & Muchi 1970a Table 2, the three
stages side by side, Yagi & Muchi 1970b operating studies); equations. CSV downloads. English / Chinese switch at the
top right (texts in `app_text.py`).

    pip install -r requirements.txt
    streamlit run streamlit_app.py

The browser opens at http://localhost:8501. It runs on your own computer and works offline (the fonts are in
`assets/fonts`, SIL Open Font License). Drawing helpers and the page style are in `castui.py`; theme in
`.streamlit/config.toml`. The earlier plain layout (Plotly charts) is kept as `streamlit_app_classic.py`
(`streamlit run streamlit_app_classic.py`). Unlike `web/index.html`, the app needs Python running.

### Added on 13 December 2026
* **Balances** page: carbon, oxygen, hydrogen, iron and heat in against out per tonne of pig iron for the last 1D
  run (plant or productivity mode), with the gap in % and two checks inside the model (`bfkin/balances.py`).
* **My furnace**: furnace A with your own sinter / pellet / lump-ore mix (1D page and 2D page). Level 1 changes ore
  size, bed volume, chemistry, limestone and slag; level 3 (switch) also takes the softening (T10) and dripping
  (Td) temperatures of the mix for the cohesive zone. Not validated: the papers cover furnaces A and D only.
  Sources in DATA_SOURCES.md §7.
* **Moving pictures** (Overview, 2D furnace, Gas flow): the burden layers come down and gas tracers go up, drawn
  from the stored steady-state 2D result (`anim.py`). The motion is added; the model is not transient.
* Run sheets with the solver numbers, paper sources under the inputs, trained ranges on the AI page, and on the 2D
  page cohesive-zone lines, furnace sizes and isotherms that can be switched on.
* Known: in the 2D model f_s at the tuyeres can reach 1.03–1.04 in the outer rings (last grid cell; the 1D model on
  the same 81-level grid gives 1.011). Shown on the 2D run sheet; see PROJECT_NOTES.md.


### Added on 27 December 2026
* **Furnace size** (1D page, My furnace): throat, belly and hearth diameters and the shaft, belly and bosh heights,
  with a small drawing over furnace A. The wall heat loss follows the belly and hearth diameters (Muchi 1967,
  Eq. 106). Switch *Blast grows with the hearth area*: blast and the whole charge × (D_hearth / 9.0 m)², same coke
  per tonne as furnace A. Not validated: the papers cover furnaces A and D only.
* **Balances**: the flow picture can show mass, carbon or heat (Sankey).
* **What is inside each zone** (1D page): the iron of the burden by phase (hematite, magnetite, wustite, iron,
  liquid iron) from f_s in the stage order of Muchi (1967) Eqs. 14–18, the gas composition against depth, and
  zone averages.
* Tuyeres drawn at the lower end of the 1D furnace picture; the hearth below is not modelled.


### Level 2 (14 Dec)
My furnace has a third switch, *Reduction rate per material (level 2)*: R1 becomes a sum over sinter, pellets and lump ore with their own rate constants (Usui et al. 1991 for sinter, the papers for pellets, lump fitted to Heikkilä et al. 2020). The single-particle check is on Validation → Ferrous materials (`bfkin/particle.py`).

### Added on 14 December 2026
* **Overview in 3D** (`anim3d.py`, three.js r147 bundled in `assets/js`, MIT licence, so it works offline): the stored
  2D result of furnace A turned around the axis with a quarter cut away; the ore/coke layers come down on the cut
  faces and gas tracers rise along the computed flow, coloured by CO utilisation or gas temperature; drag to turn.
  It is a picture of the axisymmetric 2D model, not a 3D model, and the motion is added to a steady result.
* `requirements.txt` holds only what the web app needs (also what Streamlit Community Cloud installs);
  `requirements-desktop.txt` adds PySide6 and pytest. `.gitignore` for GitHub.
* **Explain this page** (`explain.py`): a panel at the bottom of every page that says how to read the page, what the
  result on screen says (every number filled in from the run, so it changes with the run) and three likely questions
  with answers. Plain templates, no language model, works offline, English and 中文.
* Streamlit Community Cloud does not serve China (apps are hosted in the United States), so in Beijing run the app
  on your own computer; the online link works with a VPN or outside China.

### Added on 27 December 2026 (Equations page)
- Pick a part of the model on the left: the page shows what it means in plain words, a line to say when presenting, where to show it in the app, and the excerpt of the paper it comes from (Muchi 1967; Yagi & Muchi 1970a, 1970b; excerpts cropped from the papers, with page and equation numbers). The row is highlighted in the table.
