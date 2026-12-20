"""'Explain this page': reading notes written from the numbers on screen (no language model, works offline).

Each page function takes T (the app's translation function: English template -> chosen language, then .format)
and the data the page shows, and returns HTML. Every number is filled in from the model result, so the text always
matches the charts and changes with the run.
"""
import numpy as np

CSS = """<style>
.xpl{font-size:14.5px;line-height:1.6;color:#efe6dc;max-width:1000px}
.xpl ul{margin:4px 0 14px 18px;padding:0}.xpl li{margin-bottom:6px}
.xh{font-family:Anton,Oswald,sans-serif;font-size:21px;letter-spacing:.3px;color:#ffc75a;margin:12px 0 4px}
.xs{font-size:12.5px;color:#a8998c;font-family:Plex,sans-serif;letter-spacing:0}
.xq{border-left:3px solid #4a3f39;padding:4px 0 4px 12px;margin:8px 0;color:#cbbdb0}.xq b{color:#efe6dc}
</style>"""


def _wrap(T, read, say, qa, label=""):
    """qa: list of (question, answer) or (question, answer, kwargs for the answer)."""
    li = lambda xs: "".join(f"<li>{s}</li>" for s in xs if s)
    lab = f' <span class=xs>({label})</span>' if label else ""
    out = CSS + f'<div class=xpl><div class=xh>{T("How to read this page")}</div><ul>{li(read)}</ul>'
    if say:
        out += f'<div class=xh>{T("What the result says")}{lab}</div><ul>{li(say)}</ul>'
    if qa:
        out += f'<div class=xh>{T("Questions you may get")}</div>'
        for it in qa:
            q, a = it[0], it[1]
            out += f'<div class=xq><b>{T(q)}</b><br>{T(a, **(it[2] if len(it) > 2 else {}))}</div>'
    return out + (f'<div class=xs style="margin-top:10px">'
                  f'{T("Written from the numbers on this page (no AI text): they change when the run changes.")}</div></div>')


def _depth(z, y, level):
    """First depth where y reaches level (linear between nodes); None if never."""
    z = np.asarray(z, float); y = np.asarray(y, float)
    s = y >= level
    if not s.any():
        return None
    i = int(np.argmax(s))
    if i == 0:
        return float(z[0])
    a = (level - y[i - 1]) / (y[i] - y[i - 1]) if y[i] != y[i - 1] else 0.0
    return float(z[i - 1] + a * (z[i] - z[i - 1]))


m1 = lambda v: "–" if v is None else f"{v:.1f}"
kPa = lambda dP: f"{dP * 9.80665 / 1000:.0f}"


def _hot_centre(T, Tt, Xc):
    """Sentence on the radial top-gas profile, with the coke share per ring as the reason when it fits."""
    Tt = np.asarray(Tt, float); Xc = np.asarray(Xc, float)
    ih, ic = int(np.argmax(Tt)), int(np.argmax(Xc))
    if ih == ic:
        return T("The hottest top gas is in ring {k} ({m} °C), the ring with the most coke (coke share {x} against "
                 "{lo} in the ring with the least): less ore to heat for the gas that passes there.",
                 k=ih + 1, m=f"{Tt[ih]:.0f}", x=f"{Xc[ic]:.2f}", lo=f"{Xc.min():.2f}")
    return T("The hottest top gas is in ring {k} ({m} °C).", k=ih + 1, m=f"{Tt[ih]:.0f}")


# ------------------------------------------------------------------------------------------------ Overview
def overview(T, d):
    Tt = np.asarray(d["Ttop"], float); cz = np.asarray(d["cz"], float)
    read = [T("This is furnace A of Muchi (1967) in 3D: the 2D ring result is turned around the furnace axis and a "
              "quarter is cut away, so the two flat faces show the inside."),
            T("On the faces the ore layers (rust to orange) and coke layers (dark) come down; the thin lines are gas "
              "rising along the computed flow. The orange shell low in the furnace is the top of the cohesive zone, "
              "where the ore starts to soften."),
            T("<b>CO used</b> colours the gas by how much of its CO has already become CO₂ (yellow = fresh, blue = "
              "used); <b>Temperature</b> colours it by gas temperature. Drag to turn, scroll to zoom.")]
    say = [T("The gas leaves the top at <b>{a} °C</b> on average, but not evenly: {c} °C at the centre and {w} °C at "
             "the wall.", a=f"{d['Ttop_mix']:.0f}", c=f"{Tt[0]:.0f}", w=f"{Tt[-1]:.0f}"),
           _hot_centre(T, Tt, d["Xc"]),
           T("{e} % of the CO has been turned into CO₂ on the way up (CO utilisation η<sub>CO</sub> = {f}).",
             e=f"{100 * d['eta']:.1f}", f=f"{d['eta']:.3f}"),
           T("The ore starts to soften {a} m below the stock line at the centre and {b} m at the wall; the gas loses "
             "{p} kPa of pressure from the tuyeres to the top.", a=f"{cz[0][0]:.1f}", b=f"{cz[-1][0]:.1f}", p=kPa(d["dP"]))]
    qa = [("Is this a 3D model?",
           "No. The model is 2D and axisymmetric: every ring has one value all the way round. The 3D picture only "
           "turns that result around the axis."),
          ("Does the furnace really move like this?",
           "The model is steady state. The motion is added to show the directions: burden down, gas up. The burden is "
           "sped up and the gas slowed down so both can be seen."),
          ("Why are the layers V-shaped?",
           "Ore and coke are charged from the top and form heaps at their angle of repose (here coke {c}°, ore {o}°), "
           "after Kuwabara & Muchi (1977). That sets how much coke each ring gets.",
           dict(c=f"{d.get('alpha_coke', 25):.0f}", o=f"{d.get('alpha_ore', 28):.0f}"))]
    return _wrap(T, read, say, qa)


# ------------------------------------------------------------------------------------------------ 1D run
def zones_1d(r):
    """Depths (m) of the zones marked on the 1D charts; the same rules as the text of run1d."""
    z = np.asarray(r["z"], float); Tg = np.asarray(r["T"], float) - 273.15; t = np.asarray(r["t"], float) - 273.15
    fl = np.asarray(r["fl"], float); H = float(z[-1]); Z = {}
    flat = np.abs(np.gradient(t, z)) < 20.0
    close = (np.abs(Tg - t) < 25) & flat & (z > 1) & (z < 0.85 * H)
    if close.any():
        Z["reserve"] = (float(z[close][0]), float(z[close][-1]))
    a, b = _depth(z, fl, 0.1), _depth(z, fl, 0.9)
    if a is not None and b is not None:
        Z["lime"] = (a, b)
    R2 = np.asarray(r["R"].get("R2", np.zeros_like(z)), float)
    if R2.max() > 0:
        sl = (R2 > 0.05 * R2.max()) & (z > 2)
        if sl.any():
            Z["loss"] = (float(z[sl][0]), None)
    a, b = _depth(z, t, 1200), _depth(z, t, 1400)
    if a is not None:
        Z["cohesive"] = (a, b if b is not None else H)
    return Z


def run1d(T, r, label):
    z = np.asarray(r["z"], float); Tg = np.asarray(r["T"], float) - 273.15; t = np.asarray(r["t"], float) - 273.15
    fs = np.asarray(r["fs"], float); fl = np.asarray(r["fl"], float)
    x = np.asarray(r["x"], float); y = np.asarray(r["y"], float); H = float(z[-1])
    read = [T("The furnace is one column: depth <b>z</b> runs down from the stock line (0 m) to the tuyeres ({h} m). "
              "The three charts share that depth axis, so read them across at the same height.", h=f"{H:.1f}"),
            T("<b>Temperature</b>: the solid line is the gas, the dashed line the solid (burden). <b>Reduction</b>: "
              "f<sub>s</sub> is the share of the ore's oxygen already removed (0 → 1); the dashed line is the "
              "limestone decomposed. <b>Gas composition</b>: CO, CO₂ and H₂ as mole fractions."),
            T("Gas flows up, solids flow down: read the gas from the bottom up and the burden from the top down.")]
    say = [T("<b>Top of the furnace.</b> The gas leaves at <b>{a} °C</b> while the burden enters at {b} °C. "
             "{e} % of the CO has been turned into CO₂ (CO {x}, CO₂ {y}).", a=f"{Tg[0]:.0f}", b=f"{t[0]:.0f}",
             e=f"{100 * y[0] / (x[0] + y[0]):.1f}", x=f"{x[0]:.3f}", y=f"{y[0]:.3f}")]
    flat = np.abs(np.gradient(t, z)) < 20.0
    close = (np.abs(Tg - t) < 25) & flat & (z > 1) & (z < 0.85 * H)
    if close.any():
        say.append(T("<b>Thermal reserve zone.</b> From about <b>{a} to {b} m</b> the gas and the solid differ by less "
                     "than 25 °C and warm up by less than 20 °C per metre ({c}–{d} °C): heat exchange is fast and little "
                     "reacts, so the temperature stays almost flat.", a=f"{z[close][0]:.0f}", b=f"{z[close][-1]:.0f}",
                     c=f"{t[close][0]:.0f}", d=f"{t[close][-1]:.0f}"))
    say.append(T("<b>Reduction in steps.</b> Hematite → magnetite (f<sub>s</sub> = 0.111) is reached at {a} m, wüstite "
                 "(0.333) at {b} m. Half of the oxygen is gone at {c} m and 90 % at {d} m. In the upper half of the "
                 "shaft only {e} % is removed: most of the work is done low in the furnace, where it is hot.",
                 a=m1(_depth(z, fs, 0.111)), b=m1(_depth(z, fs, 0.333)), c=m1(_depth(z, fs, 0.5)),
                 d=m1(_depth(z, fs, 0.9)), e=f"{100 * np.interp(H / 2, z, fs):.0f}"))
    zl1, zl9 = _depth(z, fl, 0.1), _depth(z, fl, 0.9)
    if zl1 is not None and zl9 is not None:
        say.append(T("<b>Limestone</b> decomposes between {a} and {b} m ({c}–{d} °C).", a=f"{zl1:.1f}", b=f"{zl9:.1f}",
                     c=f"{np.interp(zl1, z, t):.0f}", d=f"{np.interp(zl9, z, t):.0f}"))
    R2 = np.asarray(r["R"].get("R2", np.zeros_like(z)), float)
    sl = ((R2 > 0.05 * R2.max()) & (z > 2)) if R2.max() > 0 else np.zeros_like(z, bool)
    im = int(np.argmax(x))
    if sl.any():
        zx = float(z[sl][0])
        say.append(T("<b>Solution loss.</b> C + CO₂ → 2CO (R2) becomes noticeable below {a} m, where the solid passes "
                     "about {b} °C. From there down, the CO₂ made by reducing the ore is turned back into CO, which is "
                     "why CO peaks at <b>{c}</b> at {d} m and falls toward the top, where only indirect reduction (R1) "
                     "uses it.", a=f"{zx:.1f}", b=f"{np.interp(zx, z, t):.0f}", c=f"{x[im]:.3f}", d=f"{z[im]:.1f}"))
    z12, z14 = _depth(z, t, 1200), _depth(z, t, 1400)
    if z12 is not None:
        say.append(T("<b>Cohesive zone.</b> The burden reaches 1200 °C (softening) at {a} m.", a=f"{z12:.1f}")
                   + (" " + T("It reaches 1400 °C (melting; the model switches to direct reduction) at {b} m.",
                              b=f"{z14:.1f}") if z14 is not None else ""))
    if r.get("prod"):
        say.append(T("<b>At the tuyeres</b> f<sub>s</sub> = {a}; the model solved a production rate of <b>{w} t/h</b> "
                     "at a carbon ratio of <b>{c} kg C/t</b>.", a=f"{fs[-1]:.3f}", w=f"{r['Wp']:.1f}", c=f"{r['Cr']:.0f}"))
    else:
        say.append(T("<b>At the tuyeres</b> f<sub>s</sub> = {a} (plant mode: production and coke rate are the plant "
                     "values, not solved).", a=f"{fs[-1]:.3f}"))
    qa = [("Why do the gas and solid temperatures meet in the middle?",
           "Heat transfer between gas and particles is fast compared with the time the burden stays there, and the "
           "reactions there are slow, so both reach nearly the same temperature: the thermal reserve zone."),
          ("Why is most of the reduction low in the furnace?",
           "The rate constants grow with temperature, and the last step FeO → Fe needs a CO-rich gas (equilibrium "
           "about 60 % CO of CO + CO₂ at 1000 K). Both conditions are met only in the lower shaft."),
          ("Why does CO have a maximum?",
           "Coming up from the tuyeres, solution loss turns CO₂ back into CO; higher up, where it is cooler, solution "
           "loss stops and CO is used by indirect reduction, so CO falls toward the top.")]
    return _wrap(T, read, say, qa, label)


# ------------------------------------------------------------------------------------------------ 2D furnace
def furnace2d(T, d, label):
    Tt = np.asarray(d["Ttop"], float); cz = np.asarray(d["cz"], float); sh = np.asarray(d["share_top"], float)
    fe = np.asarray(d.get("fs_end", [r[-1] for r in d["fs"]]), float)
    read = [T("The furnace is cut through its axis: ring 1 (centre) is in the middle, ring 6 (wall) at both sides. "
              "Each ring runs the 1D equations; gas can also cross between rings."),
            T("The thumbnails switch what the colour shows: moving burden, gas temperature, solid temperature, "
              "reduction or CO use. The dashed lines mark where the ore softens (1200 °C) and melts (1400 °C)."),
            T("The curve above the throat is the top-gas temperature across the radius; the blue line is the 1D model "
              "for comparison. The table under the picture gives the same numbers ring by ring.")]
    say = [T("Top gas: <b>{c} °C</b> at the centre and {w} °C at the wall. Mixed, it is <b>{x} °C</b> against {o} °C "
             "in the 1D model.", c=f"{Tt[0]:.0f}", w=f"{Tt[-1]:.0f}", x=f"{d['Ttop_mix']:.0f}", o=f"{d['Ttop1d']:.0f}"),
           _hot_centre(T, Tt, d["Xc"]),
           T("Each ring is 1/6 of the area (16.7 %). Ring {k} lets out the largest part of the gas at the top "
             "({a} %), ring {m} the smallest ({b} %).", k=int(np.argmax(sh)) + 1, a=f"{100 * sh.max():.1f}",
             m=int(np.argmin(sh)) + 1, b=f"{100 * sh.min():.1f}"),
           T("CO utilisation η<sub>CO</sub> = <b>{e}</b> (1D model {o}); pressure drop {p} kPa.", e=f"{d['eta']:.3f}",
             o=f"{d['eta1d']:.3f}", p=kPa(d["dP"]))]
    if cz[0][0] < cz[-1][0] - 0.3:
        shape = T("higher at the centre than at the wall (an inverted V)")
    elif cz[0][0] > cz[-1][0] + 0.3:
        shape = T("lower at the centre than at the wall (a W or V shape)")
    else:
        shape = T("almost flat")
    say.append(T("The cohesive zone starts {a} m below the stock line at the centre and {b} m at the wall: {s}.",
                 a=f"{cz[0][0]:.1f}", b=f"{cz[-1][0]:.1f}", s=shape))
    if fe.max() > 1.0:
        say.append(T("In some rings f<sub>s</sub> ends slightly above 1 (max {m}) in the last cell. This comes from "
                     "the coarse grid near the bottom (81 levels) and changes the top gas by only a few degrees.",
                     m=f"{fe.max():.3f}"))
    qa = [("Why is the top gas hotter where there is more coke?",
           "A ring with more coke has less ore to heat and reduce per unit of gas, so the gas gives up less heat on the "
           "way up and leaves hotter."),
          ("What does the shape of the cohesive zone tell us?",
           "Softened ore lets gas through much less easily, so more gas goes through the coke slits between the ore "
           "layers. An inverted-V zone (high at the centre) is usually wanted: it leads gas to the centre and protects the wall."),
          ("Is the 2D model from the three papers?",
           "No. It is my extension: the same kinetics in six rings, with layers after Kuwabara & Muchi (1977) and "
           "voidage and gas flow after Yagi (1982).")]
    return _wrap(T, read, say, qa, label)


# ------------------------------------------------------------------------------------------------ Gas flow
def gas_ratio(f):
    """Mean gas mass flux in coke cells divided by that in ore cells: upper shaft, and cohesive zone (softened ore)."""
    ins = np.asarray(f["inside"], bool); coke = np.asarray(f["coke"], bool); soft = np.asarray(f["soft"], bool)
    G = np.hypot(np.asarray(f["Gz"], float), np.asarray(f["Gr"], float))
    rows = soft.any(axis=1); top = np.flatnonzero(rows); out = {}
    if top.size:
        sh = np.zeros_like(rows); sh[: max(int(top[0]) - 20, 1)] = True
        mc, mo = ins & sh[:, None] & coke, ins & sh[:, None] & ~coke
        if mc.any() and mo.any():
            out["shaft"] = float(G[mc].mean() / G[mo].mean())
        mc, mo = ins & rows[:, None] & coke, ins & soft & ~coke
        if mc.any() and mo.any():
            out["cz"] = float(G[mc].mean() / G[mo].mean())
    return out


def gasflow(T, d, f):
    S = gas_ratio(f)
    read = [T("The furnace is drawn on a fine grid of 10 × 10 cm. Every cell is ore (rust) or coke (dark); the light "
              "lines are gas paths computed with the vector Ergun equation through these layers."),
            T("In <b>Moving</b> mode the lines travel at a speed proportional to the gas velocity (slowed down to be "
              "visible). The pressure map shows where the gas loses its pressure.")]
    say = [T("Gas pressure falls by <b>{p} kPa</b> from the tuyeres to the top.", p=kPa(d["dP"]))]
    if "shaft" in S:
        say.append(T("In the shaft the gas flow per unit area is {r} times as large in the coke cells as in the ore "
                     "cells: both layers are still open.", r=f"{S['shaft']:.2f}"))
    if "cz" in S:
        say.append(T("In the cohesive zone, where the ore has softened, the ratio grows to <b>{r}</b>: more of the gas "
                     "is pushed into the coke layers (the coke slits).", r=f"{S['cz']:.2f}"))
    qa = [("Why does the gas prefer the coke layers?",
           "Coke pieces are about twice the size of the ore (5.6 cm against 2.6 cm mean size in furnace A, Muchi 1967), "
           "so a coke layer has larger voids and a smaller Ergun resistance."),
          ("What are coke slits?",
           "Inside the cohesive zone the ore layers soften and lose much of their voidage. The coke layers between "
           "them stay solid and open, so they carry a larger part of the gas."),
          ("Why does the pressure drop matter?",
           "The blast must overcome it. A larger drop needs a higher blast pressure and can hold up the burden "
           "(hanging), which limits how much the furnace can produce.")]
    return _wrap(T, read, say, qa)


# ------------------------------------------------------------------------------------------------ AI surrogate
def ai(T, p, now, best, eta_s, dP_s, angles, err, n):
    angles = np.asarray(angles, float); eta_s = np.asarray(eta_s, float); dP_s = np.asarray(dP_s, float)
    ib = int(np.argmax(eta_s)); i0 = int(np.argmin(np.abs(angles - now)))
    read = [T("The sliders are the inputs the AI was trained on: ore angle of repose, blast temperature, blast volume "
              "and O₂ enrichment. The furnace picture and the numbers are the AI's answer, in milliseconds."),
            T("The scan chart: for this blast the AI tries {n} ore angles; the dot marks the best CO utilisation and "
              "the line your current angle. The second chart is the pressure drop for the same angles.",
              n=len(angles))]
    say = [T("At {a}° the AI predicts a top gas of <b>{t} °C</b>, η<sub>CO</sub> <b>{e}</b> and a pressure drop of "
             "{d} kPa; the ore starts to soften {c} m below the stock line at the centre.", a=f"{now:.2f}",
             t=f"{p['Ttop_mix']:.0f}", e=f"{p['eta']:.3f}", d=f"{p['dP']:.0f}", c=f"{p['cz0']:.1f}"),
           T("The best angle for this blast is <b>{b}°</b>: η<sub>CO</sub> {e} and pressure drop {d} kPa (at your "
             "angle: {e0} and {d0} kPa).", b=f"{best:.1f}", e=f"{eta_s[ib]:.3f}", d=f"{dP_s[ib]:.0f}",
             e0=f"{eta_s[i0]:.3f}", d0=f"{dP_s[i0]:.0f}"),
           T("Mean error on runs it never saw: top gas ±{a} °C, η<sub>CO</sub> ±{b}. Check an important answer with "
             "the full 2D model (the Check buttons).", a=f"{err['Ttop_mix']['mae']:.1f}", b=f"{err['eta']['mae']:.4f}")]
    qa = [("What is the AI here?",
           "A Gaussian-process regression trained on {n} runs of my 2D model. It copies the 2D model, not a real "
           "furnace, and it is not a chatbot.", dict(n=n)),
          ("How far can it be trusted?",
           "Only inside the trained ranges written under the sliders. There its error is about the size shown above; "
           "outside them it is guessing."),
          ("Why use it at all?",
           "One 2D run takes minutes. The surrogate answers in milliseconds, so it can scan many burden "
           "distributions and point to the one worth checking with the full model.")]
    return _wrap(T, read, say, qa)


# ------------------------------------------------------------------------------------------------ Validation
def validation(T, part, hk=None, t2=None, pp=None, stg=None, study=None, study_name="", rep=None, m67=None):
    if part == "Ferrous materials" and hk is not None:
        rm = hk["rms"]
        read = [T("Four panels, one per temperature (700–1000 °C). Solid lines: one particle in this model; dashed: "
                  "the experiments of Heikkilä et al. (2020), Fig. 3. Colours: pellets, sinter, lump ore.")]
        say = [T("Mean difference (rms): pellets {p}, sinter {s} percentage points with rates taken from the papers; "
                 "lump ore {l} after fitting one factor to these curves.", p=f"{rm['P']:.1f}", s=f"{rm['S']:.1f}",
                 l=f"{rm['L']:.1f}"),
               T("As in the experiments, lump ore is the slowest at every temperature and sinter is fastest at "
                 "800–900 °C. At 700 °C the experiments have pellets ahead of sinter; the model puts sinter ahead.")]
        qa = [("Why check single particles?",
               "The furnace model uses these rates in every cell. If one particle is wrong, the furnace is wrong too.")]
        return _wrap(T, read, say, qa)
    if part == "Muchi 1967":
        lines = [T("<b>T, t</b> (row 1 of scales, K): gas and solid temperature. Apart at the top, together in the middle "
                   "(thermal reserve zone), rising steeply below about 18 m."),
                 T("<b>f<sub>s</sub></b> (row 3, 0–1): share of the ore oxygen removed. Slow in the upper shaft, fast in "
                   "the hot lower part."),
                 T("<b>f<sub>l</sub></b> (row 3, 0–1): share of the limestone decomposed. Zero, then a jump to 1 within a "
                   "few metres."),
                 T("<b>x, y</b> (row 5): CO and CO<sub>2</sub> in the gas. CO<sub>2</sub> is nearly zero low in the furnace "
                   "(it reacts with coke) and grows toward the top as CO reduces the ore."),
                 T("<b>w</b> (row 4): H<sub>2</sub> in the gas, from blast moisture and oil."),
                 T("<b>p</b> (row 3, right): gas pressure, highest at the tuyeres; the drop is the resistance of the bed."),
                 T("<b>ρ<sub>b</sub></b> (row 2): bulk density of the burden, lower as oxygen, CO<sub>2</sub> and carbon "
                   "leave it."),
                 T("<b>ρ</b> (scale on top): gas density at standard state, set by the composition (more CO<sub>2</sub> = "
                   "heavier)."),
                 T("<b>F</b> (row 6): gas flow, growing upward because solution loss and limestone add gas.")]
        read = [T("The figure is eleven graphs drawn on top of each other. All share the depth z (stock line 0 m at the top, "
                  "tuyeres at the bottom), but <b>each line has its own horizontal scale</b> in the rows under the figure."),
                T("Follow one line from top to bottom: moving right means the value grows. Grey: the original Fig. 6 "
                  "(furnace A) and Fig. 7 (furnace D) of Muchi (1967). Colour: this model, stage 1967, same input data."),
                T("What each line means:") + "<ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>"]
        say = []
        for fu, (r, ref) in (m67 or {}).items():
            tg = r.top_gas()
            say.append(T("Furnace {f}: top gas {a} K in the model, {b} K computed by Muchi ({o} K measured at the "
                         "plant). Top gas CO {c} / CO<sub>2</sub> {d} in the model, {c2} / {d2} by Muchi. f<sub>s</sub> "
                         "at the tuyeres {s}.", f=fu, a=f"{tg['T']:.0f}", b=f"{ref['T0_calc']:.0f}",
                         o=f"{ref['T0_obs']:.0f}", c=f"{tg['CO']:.3f}", d=f"{tg['CO2']:.3f}",
                         c2=f"{ref['CO'][0]:.3f}", d2=f"{ref['CO2'][0]:.3f}", s=f"{r.fs[-1]:.3f}"))
        if not say:
            say = [T("Press the button above to draw the comparison; this panel then gives the top-gas numbers of the "
                     "model next to Muchi's.")]
        else:
            say.append(T("Compare the shapes first: where T and t meet, where f<sub>s</sub> rises, where f<sub>l</sub> "
                         "jumps, where CO<sub>2</sub> reaches zero. Then the levels: differences come from inputs the "
                         "paper does not give and had to be assumed."))
            say.append(T("Muchi's top gas (Tables 4 and 6) comes from his overall balances, not from the kinetics. Reading "
                         "his k₁ in cm/min instead of m/h moves the model's CO and CO<sub>2</sub> about halfway to his values; "
                         "the top-gas temperature hardly changes with the kinetics."))
        qa = [("Why compare with Muchi's calculated curves and not with the plant?",
               "Fig. 6 and 7 are Muchi's own calculation. Same equations and same data should give the same curves, so "
               "this checks that the model was rebuilt correctly. Even Muchi's model gives a top gas well above the "
               "measured one."),
              ("How did you get numbers close to the paper?",
               "No curve was fitted. The equations of Muchi (1967) were solved with the data of his tables; the profiles "
               "and the top gas come out of the equations.")]
        return _wrap(T, read, say, qa)
    if part == "Yagi & Muchi 1970a" and t2 and pp:
        a, b = t2["Eq. (12)"], pp["Eq. (12)"]
        read = [T("Table 2 of Yagi & Muchi (1970a): the same furnace with two heat-transfer coefficients, Eq. (12) "
                  "single particle and Eq. (13) packed bed. White: paper; orange: this model.")]
        say = [T("With Eq. (12): production rate {mw} t/h in the model against {pw} t/h in the paper, carbon ratio "
                 "{mc} against {pc} kg C/t, top gas {mt} against {pt} K.", mw=f"{a['Wp']:.1f}", pw=f"{b['Wp']:.1f}",
                 mc=f"{a['Cr']:.1f}", pc=f"{b['Cr']:.1f}", mt=f"{a['T0']:.0f}", pt=f"{b['T0']:.0f}"),
               T("The paper fixes the H₂ utilisation at the top (η<sub>H2</sub> = 0.42); here it is a result "
                 "({e}). Setting it to 0.42 in the model (Validation, More studies) changes W<sub>p</sub> by less than 1 t/h, "
                 "so it explains little of the difference.", e=f"{a['eta_H2']:.3f}")]
        return _wrap(T, read, say, [])
    if part == "More studies":
        read = [T("Studies from the three papers that are not a single table: pre-reduced burden and rate constants "
                  "(1970b), silicon in the hot metal and the H₂ utilisation (1970a). Solid lines: this model; dashed or "
                  "rings: the paper, read from its figures.")]
        say = [T("H₂ utilisation (Figs. 2–3): with K₅ by reduction stage the model can be set to the paper's "
                 "η<sub>H2</sub> values. Production rate and carbon ratio move in the paper's direction, about a third as "
                 "much; the gap of Table 2 stays, so it does not come from hydrogen."),
               T("Silicon (Fig. 1): the model's level is twice the paper's, with every printed term checked; it is close "
                 "to the plant's 0.58 %, so nothing was fitted.")]
        qa = [("Why is K₅ changed only for this study?",
               "The standard model keeps Muchi's constants as printed, so that the other pages stay a reproduction of the "
               "papers. K₅ by stage is a correction for two stages Muchi did not give; it raises η<sub>H2</sub> but changes "
               "the production rate by only 0.2 %.")]
        return _wrap(T, read, say, qa)
    if part == "Three stages":
        read = [T("The same furnace with the options of each paper: 1967 (base model), 1970a (adds silica reduction, "
                  "the water-gas shift and a heat capacity from the composition), 1970b (adds the pressure effect, new "
                  "rate constants and the productivity mode). Plant mode, so the inputs are the same.")]
        say = []
        if stg:
            for fu in "AD":
                v0, v1 = stg.get(f"{fu}_1967"), stg.get(f"{fu}_1970b")
                if v0 and v1:
                    say.append(T("Furnace {f}: top gas {a} K in 1967 and {b} K in 1970b; f<sub>s</sub> at the tuyeres "
                                 "{c} and {d}.", f=fu, a=f"{v0['T0']:.0f}", b=f"{v1['T0']:.0f}",
                                 c=f"{v0['fs_end']:.3f}", d=f"{v1['fs_end']:.3f}"))
        return _wrap(T, read, say, [("Why show the three stages?",
                                     "To show what each paper adds and that each step was rebuilt, not only the last.")])
    # Yagi & Muchi 1970b
    read = [T("Each study changes one operating condition and plots the production rate W<sub>p</sub> and the carbon "
              "ratio C<sub>r</sub> of furnace A in productivity mode. Orange: this model; dashed blue: the paper, read "
              "from its figure.")]
    say = []
    if study:
        mx = np.asarray(study["mx"], float)
        pW = np.interp(mx, study["px"], study["pW"]); pC = np.interp(mx, study["px"], study["pC"])
        mW = np.asarray(study["mW"], float); mC = np.asarray(study["mC"], float)
        say.append(T("{s}: over the range of the model points the production rate changes by {a} % in the model and "
                     "{b} % in the paper; the carbon ratio by {c} and {d} kg C/t.", s=study_name,
                     a=f"{100 * (mW[-1] / mW[0] - 1):+.1f}", b=f"{100 * (pW[-1] / pW[0] - 1):+.1f}",
                     c=f"{mC[-1] - mC[0]:+.1f}", d=f"{pC[-1] - pC[0]:+.1f}"))
    if rep:
        tb, xo, wl = rep.get("Tb"), rep.get("xO2"), rep.get("wall")
        if tb:
            say.append(T("Numbers written in the paper's text: blast 1366 → 1466 K gives W<sub>p</sub> +8.48 % and "
                         "C<sub>r</sub> −26.1 kg/t; the model gives {a} % and {b} kg/t.",
                         a=f"{100 * (tb[-1]['Wp'] / tb[0]['Wp'] - 1):+.1f}", b=f"{tb[-1]['Cr'] - tb[0]['Cr']:+.1f}"))
        if xo:
            say.append(T("O₂ enrichment: W<sub>p</sub> +5.45 % per % O₂ in the paper, {a} % in the model.",
                         a=f"{100 * (xo[1]['Wp'] / xo[0]['Wp'] - 1) / (xo[1]['x'] - xo[0]['x']):+.2f}"))
        if wl:
            say.append(T("Wall heat loss k = 0 → 1: W<sub>p</sub> −7.6 % and C<sub>r</sub> +3.5 % in the paper; "
                         "{a} % and {b} % in the model.", a=f"{100 * (wl[-1]['Wp'] / wl[0]['Wp'] - 1):+.1f}",
                         b=f"{100 * (wl[-1]['Cr'] / wl[0]['Cr'] - 1):+.1f}"))
    qa = [("Why are some effects smaller than in the paper?",
           "Some inputs and numerical details are not written in the papers and had to be assumed, and the paper "
           "curves were read from figures. Compare the direction first, then the size.")]
    return _wrap(T, read, say, qa)


# ------------------------------------------------------------------------------------------------ Balances
def balances(T, bal, mode):
    h = bal["heat"]; rem = h["supply_total"] - h["demand_total"]
    gaps = {el: bal[el]["gap_pct"] for el in ("O", "H", "Fe") if el in bal}
    read = [T("Each row is one element or heat: left bar = what comes in, right bar = what goes out, per tonne of "
              "pig iron. The number in the middle is (in − out) as % of what comes in.")]
    say = []
    if gaps:
        worst = max(abs(v) for v in gaps.values())
        say.append(T("{g}: the largest gap is {w} %.", g=", ".join(f"{k} {v:+.2f} %" for k, v in gaps.items()),
                     w=f"{worst:.2f}"))
    cg = bal["C"]["gap_pct"]
    if mode == "plant":
        say.append(T("Carbon {c} %: in plant mode the coke rate is the plant value, so carbon need not close. "
                     "Productivity mode solves the coke rate.", c=f"{cg:+.2f}"))
    else:
        say.append(T("Carbon {c} %: in productivity mode the coke rate is solved so that carbon closes.", c=f"{cg:+.2f}"))
    say.append(T("Heat: {r} % of the supply is left over. That is heat leaving below the tuyeres (hearth, tuyere "
                 "coolers), which the 1D model does not include.", r=f"{100 * rem / h['supply_total']:.1f}"))
    qa = [("Does the model conserve mass and energy?",
           "Check the gaps above: a gap close to zero means what comes in also goes out. The heat left over is the heat "
           "lost below the tuyeres, outside the model.")]
    return _wrap(T, read, say, qa)


# ------------------------------------------------------------------------------------------------ Equations
def equations(T):
    read = [T("One row per balance or rate: what it is, the equation as written in the paper, where it comes from "
              "(paper and equation number) and the Python function that computes it."),
            T("Use it to answer “where does this number come from?”: find the row, open the paper at that equation, "
              "then the function in bfkin.")]
    qa = [("Which equation matters most?",
           "R1, the reduction of the ore by CO: gas film, product layer and chemical reaction as resistances in series "
           "(unreacted-core model, Muchi 1967).")]
    return _wrap(T, read, [], qa)


# ------------------------------------------------------------------------------------------------ 1D guide cards
GUIDE_CSS = """<style>
.gd{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px;margin:6px 0 10px}
.gc{background:#231d1b;border-radius:10px;padding:14px 16px;border-top:4px solid var(--c)}
.gc .n{display:inline-flex;width:26px;height:26px;border-radius:13px;background:var(--c);color:#17120f;font-weight:700;
 align-items:center;justify-content:center;margin-right:8px}
.gc h4{margin:0;font-size:16.5px;display:flex;align-items:center;color:#efe6dc}
.gc .r{color:#b5a798;font-size:13px;margin:6px 0 6px}.gc p{margin:0;font-size:14.5px;line-height:1.5;color:#efe6dc}
.gc .eq{color:#ffc75a;font-size:14px;margin-top:8px}
</style>"""


def guide_cards(T, r):
    """Five cards, top to bottom of the furnace, every number from this run (same zone rules as zones_1d)."""
    z = np.asarray(r["z"], float); Tg = np.asarray(r["T"], float) - 273.15; t = np.asarray(r["t"], float) - 273.15
    fs = np.asarray(r["fs"], float); H = float(z[-1]); Z = zones_1d(r)
    at_ = lambda arr, zz: float(np.interp(zz, z, arr))
    cards = []
    r0 = Z.get("reserve", (2.0, None))[0]
    cards.append(("#9db4c8", "1", T("Top: cold burden meets warm gas"),
                  T("0–{a} m · burden {b} °C in, gas {c} °C out", a=f"{r0:.1f}", b=f"{t[0]:.0f}", c=f"{Tg[0]:.0f}"),
                  T("The cold charge takes heat from the gas. The easy first step of reduction happens here: hematite "
                    "becomes magnetite (f<sub>s</sub> = 0.111) by {d} m.", d=m1(_depth(z, fs, 0.111))),
                  "3Fe₂O₃ + CO → 2Fe₃O₄ + CO₂"))
    if "reserve" in Z:
        a, b = Z["reserve"]
        cards.append(("#7fc48d", "2", T("Thermal reserve zone"),
                      T("{a}–{b} m · {c}–{d} °C", a=f"{a:.1f}", b=f"{b:.1f}", c=f"{at_(t, a):.0f}", d=f"{at_(t, b):.0f}"),
                      T("Gas and burden are almost equally hot and little reacts, so the temperature hardly changes. By "
                        "the middle of the shaft only {e} % of the ore's oxygen is gone.", e=f"{100 * at_(fs, H / 2):.0f}"),
                      "Fe₃O₄ + CO → 3FeO + CO₂"))
    if "lime" in Z or "loss" in Z:
        a = min([v[0] for k, v in Z.items() if k in ("lime", "loss")]); b = Z["lime"][1] if "lime" in Z else a + 1
        cards.append(("#f0a13a", "3", T("Hot reaction zone"),
                      T("{a}–{b} m · {c}–{d} °C", a=f"{a:.1f}", b=f"{b:.1f}", c=f"{at_(t, a):.0f}", d=f"{at_(t, b):.0f}"),
                      T("Limestone decomposes and the coke starts turning CO₂ back into CO, so the gas stays strong enough to "
                        "take the last oxygen from FeO. Half of the ore's oxygen is gone at {h} m.", h=m1(_depth(z, fs, 0.5))),
                      "CaCO₃ → CaO + CO₂ · C + CO₂ → 2CO · FeO + CO → Fe + CO₂"))
    if "cohesive" in Z:
        a, b = Z["cohesive"]
        cards.append(("#ff6b4a", "4", T("Cohesive zone"),
                      T("{a}–{b} m · 1200 → 1400 °C", a=f"{a:.1f}", b=f"{b:.1f}"),
                      T("The ore turns sticky at 1200 °C and melts at 1400 °C. Gas squeezes through the coke layers between "
                        "the softened ore; the rest of the FeO reacts with coke directly."),
                      "FeO + C → Fe + CO"))
    cards.append(("#ffd27a", "5", T("Tuyeres and hearth"),
                  T("{a} m · gas {b} °C", a=f"{H:.1f}", b=f"{Tg[-1]:.0f}"),
                  T("Hot blast burns coke in front of the tuyeres and makes the hot, CO-rich gas that drives everything "
                    "above. Liquid iron and slag collect in the hearth; f<sub>s</sub> = {f} at the tuyeres.", f=f"{fs[-1]:.3f}"),
                  "2C + O₂ → 2CO"))
    out = GUIDE_CSS + '<div class=gd>'
    for col, n, title, rng, txt, eq in cards:
        out += (f'<div class=gc style="--c:{col}"><h4><span class=n>{n}</span>{title}</h4><div class=r>{rng}</div>'
                f'<p>{txt}</p><div class=eq>{eq}</div></div>')
    return out + '</div>'


# ------------------------------------------------------------------------------------------------ 1D split screen
def split_1d(T, r):
    """One-line summary and, per chart, (what it shows, [(label, value)]); every number from this run."""
    z = np.asarray(r["z"], float); Tg = np.asarray(r["T"], float) - 273.15; t = np.asarray(r["t"], float) - 273.15
    fs = np.asarray(r["fs"], float); fl = np.asarray(r["fl"], float); x = np.asarray(r["x"], float); y = np.asarray(r["y"], float)
    H = float(z[-1]); Z = zones_1d(r)
    rz = Z.get("reserve"); z12 = _depth(z, t, 1200); im = int(np.argmax(x))
    zr = rz[1] if rz else H / 2
    summary = T("The burden heats from about {a} to {b} °C in the lower {c} m, where almost all the reactions happen; above "
                "that the furnace is a long, quiet pre-heater.", a=f"{np.interp(zr, z, t):.0f}", b=f"{t[-1]:.0f}",
                c=f"{H - zr:.0f}")
    rows = [
        (T("Gas (solid line) comes up hot from the tuyeres; the burden (dashed) goes down cold. Where both lines touch and "
           "stand almost still is the thermal reserve zone; below it the burden heats fast."),
         [(T("Gas leaves the top"), f"{Tg[0]:.0f} °C"), (T("Burden enters"), f"{t[0]:.0f} °C"),
          (T("Thermal reserve zone"), f"{rz[0]:.1f}–{rz[1]:.1f} m" if rz else "–"),
          (T("Ore softens (1200 °C)"), f"{z12:.1f} m" if z12 is not None else "–")]),
        (T("The ore loses its oxygen in steps. Only {e} % is gone by the middle of the shaft; most of the reduction "
           "happens in the hot lower part. Limestone breaks down in a narrow band.", e=f"{100 * np.interp(H / 2, z, fs):.0f}"),
         [(T("Half reduced"), m1(_depth(z, fs, 0.5)) + " m"), (T("90 % reduced"), m1(_depth(z, fs, 0.9)) + " m"),
          (T("Limestone"), f"{Z['lime'][0]:.1f}–{Z['lime'][1]:.1f} m" if "lime" in Z else "–"),
          (T("At the tuyeres"), f"f<sub>s</sub> {fs[-1]:.3f}")]),
        (T("CO₂ is almost zero near the tuyeres because the coke turns it back into CO. Going up, CO reduces the ore and "
           "becomes CO₂, so CO falls and CO₂ rises toward the top."),
         [(T("CO peak"), f"{x[im]:.3f} " + T("at") + f" {z[im]:.1f} m"),
          (T("Solution loss from"), f"{Z['loss'][0]:.1f} m" if "loss" in Z else "–"),
          (T("Top gas CO / CO₂"), f"{x[0]:.3f} / {y[0]:.3f}"),
          (T("CO used, η<sub>CO</sub>"), f"{100 * y[0] / (x[0] + y[0]):.1f} %")]),
    ]
    return summary, rows


# ------------------------------------------------------------------------------------------------ split screen, other pages
# Each returns (lead sentence, [(title, colour key, text, [(label, value)])]); every number comes from the run shown.
def split_overview(T, d):
    Tt = np.asarray(d["Ttop"], float); cz = np.asarray(d["cz"], float)
    lead = T("Furnace A in 3D: the gas leaves the top at {t} °C after turning {e} % of its CO into CO₂, and the ore "
             "starts to soften {c} m below the stock line at the centre.", t=f"{d['Ttop_mix']:.0f}",
             e=f"{100 * d['eta']:.1f}", c=f"{cz[0][0]:.1f}")
    cols = [
        (T("The picture"), "glow",
         T("The 2D ring result turned around the furnace axis, with a quarter cut away so the two flat faces show the "
           "inside. The model itself is 2D: every ring has one value all the way round."),
         [(T("Rings × levels"), f'{len(d["xe"]) - 1} × {len(d["z"])}'), (T("Height, stock line to tuyeres"), f'{float(d["z"][-1]):.2f} m'),
          (T("Blast temperature"), "1366 K"), (T("Burden"), T("Coke centre"))]),
        (T("Gas"), "hot",
         T("The gas comes up from the tuyeres and leaves at the top. Its top temperature is not the same across the "
           "throat: each ring has its own."),
         [(T("Top gas, mixed"), f"{d['Ttop_mix']:.0f} °C"), (T("Top gas, centre"), f"{Tt[0]:.0f} °C"),
          (T("Top gas, wall"), f"{Tt[-1]:.0f} °C"), ("η<sub>CO</sub>", f"{d['eta']:.3f}")]),
        (T("Ore and coke"), "silver",
         T("Ore and coke come down in layers. Where the ore reaches about 1200 °C it softens: the top of the cohesive "
           "zone, the orange shell low in the furnace."),
         [(T("Ore softens, centre"), f"{cz[0][0]:.1f} m"), (T("Ore softens, wall"), f"{cz[-1][0]:.1f} m"),
          (T("Pressure drop"), f"{kPa(d['dP'])} kPa"), (T("Layer angles, coke / ore"), "25° / 28°")]),
    ]
    return lead, cols


def split_2d(T, d, label):
    Tt = np.asarray(d["Ttop"], float); cz = np.asarray(d["cz"], float); sh = np.asarray(d["share_top"], float)
    if cz[0][0] < cz[-1][0] - 0.3:
        shape = T("inverted V")
    elif cz[0][0] > cz[-1][0] + 0.3:
        shape = T("W or V")
    else:
        shape = T("almost flat")
    lead = T("Top gas {c} °C at the centre and {w} °C at the wall; mixed {x} °C, against {o} °C in the 1D model.",
             c=f"{Tt[0]:.0f}", w=f"{Tt[-1]:.0f}", x=f"{d['Ttop_mix']:.0f}", o=f"{d['Ttop1d']:.0f}")
    cols = [
        (T("Top gas across the throat"), "hot",
         T("The curve above the furnace is the top-gas temperature ring by ring, from wall to centre to wall. The "
           "dashed blue line is the 1D model, which has one value for the whole throat."),
         [(T("Centre ring"), f"{Tt[0]:.0f} °C"), (T("Wall ring"), f"{Tt[-1]:.0f} °C"),
          (T("Mixed"), f"{d['Ttop_mix']:.0f} °C"), (T("1D model"), f"{d['Ttop1d']:.0f} °C")]),
        (T("Where the gas goes"), "cool",
         T("Each ring is one sixth of the area, so an even spread would give 16.7 % of the gas to every ring. The "
           "burden layers decide how far each ring is from that."),
         [(T("Most gas"), T("ring {k}: {a} %", k=int(np.argmax(sh)) + 1, a=f"{100 * sh.max():.1f}")),
          (T("Least gas"), T("ring {k}: {a} %", k=int(np.argmin(sh)) + 1, a=f"{100 * sh.min():.1f}")),
          ("η<sub>CO</sub>, 2D", f"{d['eta']:.3f}"), ("η<sub>CO</sub>, 1D", f"{d['eta1d']:.3f}")]),
        (T("Cohesive zone"), "glow",
         T("The dashed lines mark where the ore softens (1200 °C) and melts (1400 °C). Softened ore lets little gas "
           "through, so the shape of this zone steers the gas."),
         [(T("Top, centre"), f"{cz[0][0]:.1f} m"), (T("Top, wall"), f"{cz[-1][0]:.1f} m"),
          (T("Shape"), shape), (T("Pressure drop"), f"{kPa(d['dP'])} kPa")]),
    ]
    return lead, cols


def split_gas(T, d, f, pf):
    S = gas_ratio(f)
    lead = T("The gas loses {p} kPa from the tuyeres to the top, and takes the easy way through the coke layers.",
             p=kPa(d["dP"]))
    if "cz" in S:
        lead = T("The gas loses {p} kPa from the tuyeres to the top. In the cohesive zone {r} times as much gas per unit "
                 "area passes through the coke as through the softened ore.", p=kPa(d["dP"]), r=f"{S['cz']:.2f}")
    cols = [
        (T("Layers and gas paths"), "glow",
         T("Left picture: every cell is ore (rust) or coke (dark); the light lines are gas paths from the vector Ergun "
           "equation through these layers."),
         [(T("Coke / ore gas flux, shaft"), f"{S['shaft']:.2f}" if "shaft" in S else "–"),
          (T("Coke / ore gas flux, cohesive zone"), f"{S['cz']:.2f}" if "cz" in S else "–")]),
        (T("Gas speed"), "pale",
         T("Middle picture: how fast the gas moves; light is fast. The top of the scale is the 98th percentile, so a "
           "few cells can be faster."),
         [(T("Top of the scale"), f"{pf['umax']:.1f} m/s")]),
        (T("Gas pressure"), "cool",
         T("Right picture: absolute gas pressure; light is high. The blast enters at the bottom and must push the gas "
           "through the whole bed."),
         [(T("Bottom"), f"{pf['pmax']:.0f} kPa"), (T("Top"), f"{pf['pmin']:.0f} kPa"),
          (T("Drop, ring model"), f"{kPa(d['dP'])} kPa")]),
    ]
    return lead, cols


def split_ai(T, p, now, best, eta_s, dP_s, angles, err, n):
    angles = np.asarray(angles, float); eta_s = np.asarray(eta_s, float); dP_s = np.asarray(dP_s, float)
    ib = int(np.argmax(eta_s)); i0 = int(np.argmin(np.abs(angles - now)))
    lead = T("At an ore angle of {a}° the AI predicts top gas {t} °C and η<sub>CO</sub> {e}; for this blast the best "
             "angle is {b}°.", a=f"{now:.2f}", t=f"{p['Ttop_mix']:.0f}", e=f"{p['eta']:.3f}", b=f"{best:.1f}")
    cols = [
        (T("The furnace now"), "hot",
         T("The picture and the numbers are the AI's answer to the sliders, in milliseconds, instead of a 2D run of "
           "a few minutes."),
         [(T("Top gas, mixed"), f"{p['Ttop_mix']:.0f} °C"), ("η<sub>CO</sub>", f"{p['eta']:.3f}"),
          (T("Pressure drop"), f"{p['dP']:.0f} kPa"), (T("Ore softens, centre / wall"), f"{p['cz0']:.1f} / {p['cz5']:.1f} m")]),
        (T("Best ore angle"), "glow",
         T("For the same blast the AI tries {n} ore angles and marks the one with the highest CO utilisation.",
           n=len(angles)),
         [(T("Best angle"), f"{best:.1f}°"), ("η<sub>CO</sub> " + T("at the best"), f"{eta_s[ib]:.3f}"),
          ("η<sub>CO</sub> " + T("at yours"), f"{eta_s[i0]:.3f}"), (T("Pressure drop at the best"), f"{dP_s[ib]:.0f} kPa")]),
        (T("How far to trust it"), "cool",
         T("Trained on {n} runs of the 2D model. Mean error on 10 runs it never saw; outside the trained ranges it is "
           "guessing.", n=n),
         [(T("Top gas"), f"±{err['Ttop_mix']['mae']:.1f} °C"), ("η<sub>CO</sub>", f"±{err['eta']['mae']:.4f}"),
          (T("Cohesive zone"), f"±{err['cz0']['mae']:.1f} m"), (T("Pressure drop"), f"±{err['dP']['mae']:.1f} kPa")]),
    ]
    return lead, cols


def split_balances(T, bal, mass=None):
    h = bal["heat"]; rem = h["supply_total"] - h["demand_total"]
    lead = T("Per tonne of pig iron, carbon misses by {c} %, oxygen by {o} %, hydrogen by {h} % and iron by {f} %; "
             "{r} % of the heat supply is left for the hearth and the tuyere coolers.",
             c=f"{bal['C']['gap_pct']:+.2f}", o=f"{bal['O']['gap_pct']:+.2f}", h=f"{bal['H']['gap_pct']:+.2f}",
             f=f"{bal['Fe']['gap_pct']:+.2f}", r=f"{100 * rem / h['supply_total']:.1f}")
    cols = []
    if mass:
        mi, mo = mass["inn"], mass["out"]; tin, tout = sum(mi.values()), sum(mo.values())
        cols.append((T("Mass"), "glow", T("Everything charged and blown in against everything that leaves, per tonne "
                                          "of hot metal. Most of the mass out is top gas."),
                     [(T("In"), f"{tin:,.0f} kg"), (T("Out"), f"{tout:,.0f} kg"),
                      (T("Top gas"), f"{mo['top_gas']:,.0f} kg"), (T("Difference"), f"{100 * (tin - tout) / tin:+.1f} %")]))
    cols.append((T("Elements"), "hot", T("For C, O, H and Fe: what comes in minus what goes out, as % of what comes "
                                         "in. Close to zero means the model keeps that element."),
                 [(el, f"{bal[el]['gap_pct']:+.2f} %") for el in ("C", "O", "H", "Fe")]))
    cols.append((T("Heat"), "cool", T("Heat supplied (carbon and hydrogen burned, hot blast) against heat used. The "
                                      "remainder leaves below the tuyeres, outside the 1D model."),
                 [(T("Supply"), f"{h['supply_total']:,.0f} MJ/t"), (T("Demand"), f"{h['demand_total']:,.0f} MJ/t"),
                  (T("Remainder"), f"{100 * rem / h['supply_total']:.1f} %")]))
    return lead, cols
