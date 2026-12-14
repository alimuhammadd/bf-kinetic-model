"""Build the web page: template.html + stored results -> index.html (one self-contained file, no CDN).
Run from the project folder: python web/build_web.py"""
import json, glob, os, math

HERE = os.path.dirname(os.path.abspath(__file__))
runs = {}
for f in sorted(glob.glob(os.path.join(HERE, '..', 'bfkin', 'data', 'repro2d', '*.json'))):
    r = json.load(open(f))
    runs[f"{r['burden']}_{int(r['Tb'])}"] = r
D = json.load(open(os.path.join(HERE, 'data_1d.json')))   # 1D profiles (furnace D, 1967) and 1970b reproduction

EQ = [
    ["Indirect reduction of iron oxide by CO, R1", "Unreacted-core model: gas film + diffusion in the product layer + chemical step, three oxide stages",
     "Muchi 1967; k1 = exp(6.3586 − 6877.8/RT) m/h, Yagi &amp; Muchi 1970b Eq. 32", "kinetic1d.rates"],
    ["Reduction by H<sub>2</sub>, R5", "Same core model with H<sub>2</sub>/H<sub>2</sub>O equilibrium K5", "Muchi 1967", "kinetic1d.rates"],
    ["Solution loss C + CO<sub>2</sub> = 2CO, R2", "k2 = 2.99×10<sup>13</sup> exp(−80 000/RT) m³/kg·h with effectiveness factor of the coke", "Muchi 1967; Yagi &amp; Muchi 1970b Eq. 4", "kinetic1d.rates"],
    ["Water-gas reaction C + H<sub>2</sub>O, R6; limestone decomposition, R4; FeO + C in the melt, R3", "Rate expressions with their constants", "Muchi 1967", "kinetic1d.rates"],
    ["Water-gas shift, R7", "Forward and backward rates (Graven &amp; Long data); furnace D at equilibrium", "Yagi &amp; Muchi 1970a Eqs. 6–8", "kinetic1d.shift_rate"],
    ["Silica reduction, R8", "R8 = k8 β C<sub>SiO2</sub>, k8 = 7.59×10<sup>4</sup> exp(−62 870/RT)", "Yagi &amp; Muchi 1970a Eqs. 1–4", "kinetic1d.rates"],
    ["Gas pressure in the rates", "Concentrations ∝ P, diffusivities ∝ 1/P", "Yagi &amp; Muchi 1970b Eqs. 2–14", "kinetic1d.rates (pressure_effect)"],
    ["Heat and mass balances of gas and solids", "Counter-current steady balances (gas up, solids down), heat exchange h<sub>p</sub>·a<sub>v</sub>(T − t), heats of reaction, wall loss", "Muchi 1967 Eqs. 66–74", "kinetic1d.deriv_v"],
    ["Gas–solid heat transfer coefficient", "Ranz single particle Nu = 2 + 0.6 Re<sup>½</sup> Pr<sup>⅓</sup>", "Yagi &amp; Muchi 1970a Eq. 12", "kinetic1d.deriv_v"],
    ["Specific heat of the solids", "From the local composition (iron oxides by reduction stage, limestone, coke, melt)", "Yagi &amp; Muchi 1970a Eqs. 18–38", "kinetic1d.cs_components"],
    ["Pressure drop (1D)", "Ergun equation", "Muchi 1967 Eq. 74", "kinetic1d.solve_transient"],
    ["Raceway gas and flame temperature", "All blast O<sub>2</sub> to CO; T<sub>m</sub> = (1 − η)T<sub>flame</sub> + η t<sub>c</sub>", "Muchi 1967 Eqs. 92, 96–99", "kinetic1d.raceway, stages.use_flame_temperature"],
    ["Production rate and carbon ratio", "Charge scale s and coke ratio q until f<sub>s</sub> = 0.99 at the tuyeres and the carbon balance closes", "Yagi &amp; Muchi 1970b Section IV (formulation of this program)", "stages.productivity"],
    ["2D: layered burden", "X<sub>c</sub>(ξ) = [V<sub>coke</sub> + πR³Δ(2/3 − ξ)]/(V<sub>coke</sub> + V<sub>ore</sub>), Δ = tan α<sub>ore</sub> − tan α<sub>coke</sub>", "Kuwabara &amp; Muchi 1977 Eqs. 4, 17", "kinetic2d.coke_fraction_profile"],
    ["2D: voidage of ore and coke layers", "ε = 0.403 (100 d)<sup>0.14</sup> (sinter); ε = 0.153 log d + 0.724 (coke)", "Yagi 1982 Eqs. 21–22 (after Yamada et al.)", "kinetic2d.eps_sinter, eps_coke_layer"],
    ["2D: gas flow field", "−grad P = (f1 + f2|G|) G, div G = Q<sub>m</sub> (vector Ergun), finite volumes", "Yagi 1982 Eqs. 1–5", "layers2d.gas_field (ring-grid variant: kinetic2d.gas_flow_field)"],
    ["2D: ring balances", "The same balance equations as 1D in each ring, plus radial gas cross flows and radial conduction", "this program (method as in Kuwabara &amp; Muchi 1977)", "kinetic2d.solve"],
    ["2D: cohesive zone", "Softening 1200–1400 °C: softened ore layers with permeability × 0.1, gas through the coke slits", "Kuwabara &amp; Muchi 1977 (temperature range); permeability factor assumed", "layers2d.gas_field"],
    ["2D: layer-resolved gas flow", "Every cell of a 0.10 × 0.05 m grid is ore or coke; vector Ergun through the layers; ring cross flows by mass balance of the fine field, averaged over one layer pair", "Yagi 1982 Eqs. 1–5; Kuwabara &amp; Muchi 1977 (layer pair = block)", "layers2d.gas_field"],
    ["2D: layer voidages", "Yagi 1982 Eqs. 21–22 × one factor so that the layers in series have the Ergun resistance of the 1D bed", "Kuwabara &amp; Muchi 1977 Eq. 5 (mean bed of a layer pair)", "layers2d.layer_voidages"],
    ["AI surrogate", "Gaussian-process regression (ARD squared-exponential kernel) on runs of the 2D model; fields through principal components", "this program; training design: Latin hypercube", "surrogate.train, surrogate.Surrogate"],
]

def js(o):
    s = json.dumps(o, separators=(',', ':'), allow_nan=True)
    return s

import base64
import numpy as np
DATA = os.path.join(HERE, '..', 'bfkin', 'data')


def enc(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


fine = {}
for bk in ('kuwabara', 'central', 'uniform', 'peripheral'):
    fn = os.path.join(DATA, 'repro2d', f'{bk}_1366_fine.npz')
    if not os.path.exists(fn):
        continue
    f = np.load(fn)
    ins = f['inside']
    code = np.where(f['drip'], 2, np.where(f['coke'], 1, 0)).astype(np.uint8)
    code[f['soft']] = 3
    code[~ins] = 255
    G = np.hypot(f['Gr'], f['Gz'])
    rho = np.where(ins, f['p'] * 9.80665 * 28.5 / (8314.46 * np.maximum(f['Tg'], 1.0)), 1.0)
    u = np.where(ins, G / 3600.0 / rho, 0.0)
    umax = float(np.percentile(u[ins], 99.5))
    pk = f['p'] * 9.80665 / 1000
    pmin, pmax = float(pk[ins].min()), float(pk[ins].max())
    q8 = lambda a: np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)
    Gs = np.where(G > 0, G, 1.0)
    r = runs.get(f'{bk}_1366')
    kpi = dict(eta=r['eta'], Ttop=r['Ttop_mix'], dP=r['dP'] * 9.80665 / 1000, cz0=r['cz'][0][0], cz1=r['cz'][-1][0])
    fine[bk] = dict(nz=int(ins.shape[0]), nr=int(ins.shape[1]), dr=float(f['rc'][1] - f['rc'][0]),
                    dz=float(f['zc'][1] - f['zc'][0]), Rz=[round(float(x), 3) for x in f['Rz']], code=enc(code),
                    u=enc(q8(u / umax)), p=enc(q8((pk - pmin) / (pmax - pmin))),
                    T=enc(q8((f['Tg'] - 273.15) / 2300.0)),
                    gr=enc(np.rint(f['Gr'] / Gs * 127).astype(np.int8)), gz=enc(np.rint(f['Gz'] / Gs * 127).astype(np.int8)),
                    umax=umax, pmin=pmin, pmax=pmax, kpi=kpi)

ai = json.load(open(os.path.join(DATA, 'surrogate2d.json')))
any_run = runs.get('kuwabara_1366') or next(iter(runs.values()))
AIDATA = dict(model={k: ai[k] for k in ('inputs', 'X', 'scalars', 'fields', 'n_train')},
              errors=ai['test_errors'], n_test=ai['n_test'], ranges=ai.get('ranges', {}),
              z=any_run['z'], R=any_run['R'], xe=any_run['xe'])


def rnd(o, k=5):
    if isinstance(o, float):
        return round(o, k)
    if isinstance(o, list):
        return [rnd(x, k) for x in o]
    if isinstance(o, dict):
        return {a: rnd(b, k) for a, b in o.items()}
    return o


t = open(os.path.join(HERE, 'template.html')).read()
t = t.replace('__RUNS__', js(runs)).replace('__D__', js(D)).replace('__EQ__', js(EQ))
t = t.replace('__FINE__', js(fine)).replace('__AI__', js(rnd(AIDATA)))
open(os.path.join(HERE, 'index.html'), 'w').write(t)
print(len(runs), 'runs', len(t) // 1024, 'kB')
