# Project notes — BF Kinetic Model (three papers, three stages)

Send this file with the code when continuing in a new conversation.

## Task
The lecturer (Ferrous Metallurgy I, USTB, Prof. Kejiang Li) asked to rebuild the model from three papers:
Muchi (1967) Trans. ISIJ 7:223; Yagi & Muchi (1970a) Trans. ISIJ 10:181; Yagi & Muchi (1970b) Trans. ISIJ
10:392. Choice made with the student: **one model in three stages** (1967 → 1970a → 1970b), and the application
contains **only** these three paper models (the earlier BF-H2 Studio extras — balance model, modern furnace,
old 2D model, AI surrogate, H₂ study — were removed). The lecturer then asked for **at least a 2D model**; a 2D
extension of the same model was added (December 2026, see "2D extension" below) together with a web version.

## Structure
- `bfkin/kinetic1d.py` — the 1D model (from BF-H2 Studio v3.1, pruned and extended): options per stage
  (`pressure_effect`, `d_ore`, `silica_reduction`, `shift_kinetics`, `cs_model`, `hp_correlation`, `hp_fixed`,
  `k1_A/k1_E`, `k2_A/k2_E`, `o2_enrich`, `fs0`, `T_m_fixed` / Eq. 92).
- `bfkin/stages.py` — `configure(furnace, stage)`, `productivity()`, operating changes of 1970b.
- `bfkin/studies.py`, `bfkin/reproduction.py`, `bfkin/paper_data.py`, `bfkin/silicon.py`.
- `bfkin/kinetic2d.py`, `bfkin/plot2d.py` — the 2D extension; `bfkin/data/repro2d/` stored 2D runs
  (`tools/make_repro2d.py`).
- `bfkin/gui/` — five tabs (Model, Reproduction, Operating study, 2D model, Log), EN/中文.
- `web/` — `template.html` + `build_web.py` → `index.html` (self-contained page, no CDN, works offline and in China).
- `tools/make_repro.py` — recomputes `bfkin/data/repro/*.json` (stored results of tab 2).

## Decisions (and why)
1. **Productivity mode**: unknowns s (scale of all charge flows) and q (coke per ore), conditions f_s = 0.99 at the
   tuyeres and carbon balance closed; damped Newton/Broyden. The paper iterates W_o, W_c with f_s = 1 (not
   reachable with the unreacted-core rate in finite height).
2. **η_H2** is a result (two-point BVP solved directly), not an input as in 1970a/b.
3. **k1**: 1967 and 1970a keep Muchi's 347 exp(−3460/t) with Muchi's fitted N (validated); 1970b uses Eq. (32)
   exp(6.3586 − 6877.8/RT) m/h (= Muchi's equation converted from cm/min, factor 1/0.6) with N₁ from the bed
   composition and d_p1.
4. **k2**: Eq. (4) 2.99e13 exp(−80000/Rt) for all stages; A·exp(−59000/RT) only in the k2 study (Fig. 14) and
   with A = 1e12 in the h_p study (Fig. 16 caption).
5. **Tuyere-level gas temperature**: the value read from Muchi's figures (A 2200 K, D 2195 K) for the papers'
   operating data; when Tb, steam or O₂ change, Muchi Eq. (92) with η fitted to that value at the standard
   operation (A 0.609, D 0.616; t_c 2086 / 2115 K) — so blast changes act through the flame temperature.
6. **Specific heat of components** (1970a Eqs. 18–38) treated as mean values from 0 °C (enthalpy c_s(t − 273.15));
   the printed form with t in K is an option (`cs_ref = "K"`).
7. **Numerics** (the reason some runs used to hang): every switch that changed the sign or the form of a rate
   (re-oxidation R1/R5, re-carbonation R4, stop at f = 1, hearth reduction max(1 − f_s, 0)) is now smooth; the
   wall coefficient U relaxes inside the pseudo-transient (no restart after an outer U update); the BDF march has a
   step budget and an early stop; non-finite values never reach the LU solver; the stop of limestone
   decomposition near f_l = 1 is spread over 1 %. The component specific heat uses the coke conversion of the
   previous profile (lagged, updated between marches) so that the equations stay local.
8. **Studies** run from the standard operation outwards (continuation from the nearest converged point).

## Results (stored in bfkin/data/repro; numbers at the time of writing)
- 1967: coke rate from the carbon balance D 547 kg/t (plant 558, −1.9 %), A 440 (plant 466, −5.6 %); profiles on
  Muchi's Figs. 6 and 7.
- 1970a Table 2 (furnace A): see tab 2 / guide §5.5 (paper fixes η_H2 = 0.42; model ≈ 0.2).
- 1970a Table 2: W_p 137.4 / 149.0 t/h, C_r 451 / 435 (Eq. 12 / Eq. 13) vs 158.6 / 159.9 and 421.3 / 419.3.
- 1970a Fig. 1: Si increase with melt temperature reproduced (×1.77 vs ×1.76); level ≈ 2× the paper.
- 1970b standard (A, P0 2.033e4): W_p 149.2 t/h, C_r 427.6 kg C/t (paper ≈ 155–157 and 430–435).
- Direction of the change vs the paper for each study: tab 2 and guide §6.4.

## Known numerical issue
f_s at the tuyeres depends only weakly on s, and the steady state depends on the starting profile: the standard
operation gave 149.2 t/h from guess (1, 1) and 141.8 t/h from guess (1.10, 0.90). Studies use continuation from
the first. A better-conditioned productivity criterion (or a tighter steady-state tolerance than residual < 1e-2)
would be the next improvement. Pre-reduction (fs0) was computed up to 0.4 (0.6 and 0.8 not finished).

## Open points / ideas
- P0 with Fb = 3500 (dashed line of Fig. 3) not stored by default (`python tools/make_repro.py P0_Fb3500`).
- The weak pressure effect: in this model the end of the reduction is controlled by diffusion through the iron
  shell, which does not depend on pressure; the paper's stronger effect suggests more chemical control (larger
  share of the k1 term) — a sensitivity on ore porosity would show this.

## 2D extension (December 2026)
- Method: rings of equal area following the wall (ξ = r/R kept down the furnace, assumption of Kuwabara & Muchi
  1977); in each ring the 1D balances of the three papers (`kinetic1d.deriv_v` called with (ring × cell) arrays and
  the ring area / cooled perimeter — one code path for 1D and 2D); radial gas cross flows from the vector Ergun
  pressure field (Yagi 1982 Eqs. 1–5, finite volumes on Φ = p²/2, Picard on |G|); donor-cell transport of
  composition and temperature between rings; radial conduction of the bed; wall loss only in the outer ring with
  ln U as an extra unknown (as in 1D); coke conversion per ring from the integrated R2 + R3 + R6 + 2R8 (lagged).
- Burden: coke fraction per ring from Kuwabara & Muchi (1977) Eqs. 4, 17 (checked on the page image):
  X_c(ξ) = [V_coke + πR³Δ(2/3 − ξ)]/(V_coke + V_ore), Δ = tan α_ore − tan α_coke; default α 25°/28° (their furnace).
  Ring d_p from Muchi Eq. 82; ring voidage from Yagi (1982) Eqs. 21–22, scaled to the 1D voidage (0.30).
- Cohesive zone 1200–1400 °C: axial permeability × 0.1, radial through coke slits (assumption). Raceway depth 1.5 m,
  deadman rings 5 % of the tuyere gas (assumptions). Hearth reduction of unreduced oxide shared by all rings.
- Check: identical rings reproduce 1D (< 0.1 K; test_kinetic2d). One run (6 × 81) ≈ 3–4 min.
- Stored runs: 4 burden distributions × Tb 1266/1366/1466 K with the tuyere gas from the flame temperature (Eq. 92);
  fixed (standard) charge, not productivity mode.

### Layer-resolved gas flow and AI (December 2026, second part)
- `layers2d.py`: fine grid (0.10 × 0.05 m), every cell ore or coke (V-layers carried down), vector Ergun through the
  layers, softened ore × 0.1 in the cohesive zone; ring cross flows by mass balance of the fine field with the
  ring axial flows averaged over one layer pair (without this averaging the cross flows zig-zag from layer to
  layer); layer voidages scaled so that a layer pair has the resistance of the 1D bed. `Case2D.gas_model =
  "layers"` (default of `run_case`); "rings" keeps the ring-grid Ergun field (used in the 2D = 1D test).
- Hearth reduction of unreduced oxide is shared by all rings (the hearth is common), not per ring.
- `surrogate.py`: GP per scalar output and per principal component of the fields; numpy-only prediction (also
  re-implemented in JavaScript in the web page). `tools/make_ai2d.py` (data), `tools/train_surrogate.py`.


### Revision of 13 December 2026
* `bfkin/balances.py`: overall C, O, H, Fe and heat balances of a 1D run; Balances page. Furnace A 1970b, plant
  mode: O +0.04 %, H 0.00 %, Fe −0.09 %, C +6.25 % (the plant coke rate is more than the model gasifies; in
  productivity mode the coke rate is solved and C closes, −0.02 %). Heat: about 2 % of the supply (217 MJ/t plant,
  about 110 MJ/t productivity) is left for the hearth and tuyere cooling, which the model does not compute.
* f_s above 1 in the 2D outer rings (up to 1.042, about 1 % of the ore oxygen): the last cell of the 81-level grid
  (molten FeO + C, 0.32 m) over-reduces; the 1D model on the same grid does it too (1.011; 0.991 on its normal
  261-level grid). Two limiters were tried: they either changed the bottom temperatures by up to 60 K against the 1D
  model (breaking the identical-rings check) or stopped convergence. Kept as it was and shown on the run sheet.
* `bfkin/burden.py`: "My furnace" = furnace A with a sinter / pellet / lump mix (level 1: size, bed volume,
  chemistry, limestone, slag; level 3: T10 / Td as the cohesive zone). Level 2 (reduction rate per material) added as a switch: sinter Usui 1991, pellets the papers, lump fitted to Heikkilä 2020 Fig. 3; checked on Validation → Ferrous materials. At 700 °C the model has sinter slightly ahead of pellets, the experiments the reverse.
* `anim.py`: moving burden and gas tracers (Overview, 2D furnace, Gas flow); run sheets; sources under the inputs;
  trained ranges on the AI page; sizes / isotherms / cohesive-zone overlays on the 2D page.
