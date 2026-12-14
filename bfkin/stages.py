"""
The three stages of the model, one per paper, applied to furnaces (A) and (D) of Muchi (1967):

  "1967"  Muchi, Trans. ISIJ 7 (1967) 223 - the basic model: reactions R1-R6, water-gas shift at equilibrium,
          rates at 1 atm, linear specific heat of the solids (Eqs. 79-80), Ranz single-particle heat transfer,
          mean particle diameter in the ore reactions; production rate = plant value.
  "1970a" Yagi & Muchi, Trans. ISIJ 10 (1970) 181 - "Improved mathematical model": + reduction of silica in
          slag (R8, Eqs. 3-4), water-gas shift as a rate (Eqs. 6-8; furnace D kept at equilibrium as in the
          paper), specific heat of the solids from their components (Eqs. 18-38), choice of the single-particle
          (Eq. 12) or packed-bed (Eq. 13) heat-transfer correlation.
  "1970b" Yagi & Muchi, Trans. ISIJ 10 (1970) 392 - "Longitudinal distributions ... and productivity": + effect
          of gas pressure on the rates (Eqs. 2-14), ore diameter d_p1 in the ore reactions; the production rate of
          pig iron W_p and the carbon ratio C_r are computed (productivity mode) and their response to operating
          conditions and parameters is studied.

Productivity mode (this program's formulation of the paper's iteration on W_o, W_c): all charge flows are
scaled by s (production rate) and the coke rate is changed at the same time until (1) the coke reaching the
tuyeres equals what is consumed there and (2) the ore is fully reduced at the tuyere level (f_s = fs_target).
"""
from dataclasses import replace
import numpy as np

from . import kinetic1d as K
from . import muchi_cases as mc

STAGES = {
    "1967": "Muchi (1967): basic model",
    "1970a": "Yagi & Muchi (1970a): improved model",
    "1970b": "Yagi & Muchi (1970b): productivity model",
}
FURNACES = {"A": "Blast furnace (A)", "D": "Blast furnace (D)"}

# Bed volume of solids per charge (Table 1) and charges per day: used to convert flows
_X = {"A": dict(ore=17.54, coke=21.10, lime=1.04, total=39.68, charges=162),
      "D": dict(ore=17.372, coke=15.951, lime=1.213, total=34.655, charges=155)}


def base_case(furnace):
    return mc.case_A() if furnace == "A" else mc.case_D()


def basis(furnace):
    return mc.BASIS_A if furnace == "A" else mc.BASIS_D


def configure(furnace="D", stage="1967", **kw):
    """Case1D of a furnace with the model options of a stage; keyword arguments override fields."""
    c = base_case(furnace)
    if stage in ("1970a", "1970b"):
        c.silica_reduction = True
        c.w_SiO2_slag = mc.W_SIO2_A if furnace == "A" else mc.W_SIO2_D
        # Mn carbon stays lumped in C_SiMn; remove the Si part of the lumped carbon (R8 now computes the Si reduction)
        W_hm = basis(furnace).W_hm
        aSi = 0.0058 if furnace == "A" else 0.0076
        c.C_SiMn = max(c.C_SiMn - W_hm * 2 * aSi / 28.086, 0.0)
        c.Q_SiMn = 0.0
        c.shift_kinetics = "yagi1970" if furnace == "A" else "equilibrium"
        c.cs_model = "components"
        c.comp = dict(mc.COMP_A if furnace == "A" else mc.COMP_D)
        c.hp_correlation = "single"
        if furnace == "A":
            c.p_top = mc.P0_A_1970          # standard operation of Yagi & Muchi (1970a Table 2, 1970b)
    if stage == "1970b":
        c.pressure_effect = True
        c.k1_A, c.k1_E = 6.3586, 6877.8      # Eq. (32) of Yagi & Muchi (1970b), m/h
        # k2 = 2.99e13 exp(-80000/Rt): Eq. (4) of Yagi & Muchi (1970b) = Muchi's value (already the default);
        # k2 = A exp(-59000/RT) is used in their Section VI.2-VI.3 studies (Figs. 14-16), see studies.py
        c.d_ore = mc.D_ORE_A if furnace == "A" else mc.D_ORE_D
        # number of ore particles per m3 bed from the bed composition (geometric, no fit)
        x = _X[furnace]
        c.N_ore = (x["ore"] / x["total"]) * (1.0 - c.eps) / (np.pi / 6.0 * c.d_ore ** 3)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def use_flame_temperature(c, furnace):
    """Gas temperature at the tuyere level from the flame temperature (Muchi Eq. 92) instead of the value read
    from Muchi's figures, so that blast temperature, steam and oxygen act through the raceway."""
    eta, tc = mc.ETA92[furnace]
    return replace(c, T_m_fixed=0.0, eta_mix=eta, t_c_ref=tc)


def set_ore_diameter(c, furnace, d_ore):
    """Change the ore diameter d_p1: mean diameter (Muchi Eq. 82, harmonic by volume) and particle number."""
    x = _X[furnace]
    Xo, Xc, Xl = x["ore"] / x["total"], x["coke"] / x["total"], x["lime"] / x["total"]
    new = replace(c, d_ore=d_ore)
    new.dp = 1.0 / (Xo / d_ore + Xc / c.dc + Xl / c.dL)
    new.N_ore = Xo * (1.0 - c.eps) / (np.pi / 6.0 * d_ore ** 3)
    return new


# ---------------------------------------------------------------------------------------- productivity mode
def scale_production(c, b, s):
    """All charge flows (ore, limestone, coke) and the hot metal multiplied by s; per-volume quantities kept.
    The dust rate is kept constant (Yagi & Muchi 1970b)."""
    new = replace(c)
    new.Fs, new.FmH, new.Ws, new.L_fusion = c.Fs * s, c.FmH * s, c.Ws * s, c.L_fusion * s
    new.C_SiMn, new.Q_SiMn = c.C_SiMn * s, c.Q_SiMn * s
    if c.comp:
        new.comp = {k: v * s for k, v in c.comp.items()}
    nb = K.ChargeBasis(W_coke=b.W_coke * s, C_coke=b.C_coke, V_coke=b.V_coke * s, W_hm=b.W_hm * s,
                       wC_hm=b.wC_hm, C_dust=b.C_dust)
    return new, nb


def carbon_ratio(c, W_coke, C_coke, W_hm):
    """kg C (coke + oil) per t of pig iron."""
    return (W_coke * C_coke + c.inj_C * 12.011) / W_hm * 1000.0


def productivity(c, b, fs_target=0.99, guess=(1.0, 1.0), init=None, nz=261, max_iter=10, verbose=False):
    """Production rate and carbon ratio of the furnace for the operating conditions in c.
    Unknowns: s (scale of all charge flows) and q (coke per unit of ore, relative to the reference charge).
    Conditions: carbon balance closed; reduction degree at the tuyere level = fs_target.
    Returns dict(Wp t/h, Cr kg C/t, s, q, result, case, converged)."""
    c0 = replace(c)       # the ore left unreduced at the tuyeres (1 - fs_target) is reduced by carbon in the hearth
    r_prev = [init]

    def build(xv):
        s, q = xv
        cs_, bs = scale_production(c0, b, s)
        cc = K.with_coke_rate(cs_, bs, bs.W_coke * q)
        if cc.comp:
            cc.comp = dict(cc.comp); cc.comp["C"] = cs_.comp["C"] * q
        return cc, bs

    def F(xv):
        cc, bs = build(xv)
        r = K.run(cc, nz=nz, init=r_prev[0])
        if not r.converged:                      # retry from the stored template profile
            r = K.run(cc, nz=nz, init=None)
        if r.converged:
            r_prev[0] = r
        cb = K.carbon_balance(r)
        need = cb["consumed"] + bs.W_hm * bs.wC_hm / 12.011 + bs.C_dust
        supplied = bs.W_coke * xv[1] * bs.C_coke / 12.011
        return np.array([(supplied - need) / (b.W_coke * b.C_coke / 12.011),
                         (float(r.fs[-1]) - fs_target) * 10.0]), cc, bs, r
    x = np.array(guess, float)
    f, cc, bs, r = F(x)
    ok = False
    J = None
    best = [np.inf, None]

    def keep(x, f, cc, bs, r):
        nrm = abs(f[0]) / 2e-4 + abs(f[1]) / 5e-4
        if r.converged and nrm < best[0]:
            best[0], best[1] = nrm, (x.copy(), f.copy(), cc, bs, r)

    def fd_jacobian(x, f):
        Jn = np.zeros((2, 2))
        for k, h in enumerate((0.02, 0.02)):
            xp = x.copy(); xp[k] += h
            Jn[:, k] = (F(xp)[0] - f) / h
        return Jn

    for it in range(max_iter):
        keep(x, f, cc, bs, r)
        if verbose:
            print(f"  productivity {it}: s {x[0]:.4f} q {x[1]:.4f} | carbon {f[0]:+.4f} fs_end {r.fs[-1]:.4f}", flush=True)
        if abs(f[0]) < 2e-4 and abs(f[1]) < 5e-4 and r.converged:
            ok = True
            break
        if J is None or it % 4 == 3:
            J = fd_jacobian(x, f)          # finite differences (Newton), refreshed every 4 iterations
        try:
            dx = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError:
            J = fd_jacobian(x, f)
            dx = np.linalg.lstsq(J, -f, rcond=None)[0]
        dx = np.clip(dx, -0.15, 0.15)
        for damp in (1.0, 0.5, 0.25):      # damped step: accept when the residual decreases
            xn = x + damp * dx
            fn, ccn, bsn, rn = F(xn)
            if np.linalg.norm(fn) < np.linalg.norm(f) or damp == 0.25:
                break
        dxa, df = xn - x, fn - f
        J = J + np.outer(df - J @ dxa, dxa) / max(float(dxa @ dxa), 1e-12)      # Broyden update
        x, f, cc, bs, r = xn, fn, ccn, bsn, rn
    else:
        keep(x, f, cc, bs, r)
    approx = ok
    if not ok and best[1] is not None:
        # no exact solution found (f_s at the tuyeres can jump with s when the melting front moves by one cell):
        # return the best iterate; it is accepted as approximate when within 0.4 % of f_s and 0.2 % of carbon
        x, f, cc, bs, r = best[1]
        approx = abs(f[0]) < 2e-3 and abs(f[1]) < 4e-2
    Wp = bs.W_hm / 1000.0
    return dict(Wp=Wp, Cr=carbon_ratio(cc, bs.W_coke * x[1], bs.C_coke, bs.W_hm), s=x[0], q=x[1], result=r,
                case=cc, basis=bs, converged=ok or approx, exact=ok)


# ---------------------------------------------------------------------------------- operating changes (1970b)
def set_prereduction(c, fs0):
    """Fractional pre-reduction f_s0 of the ore (Yagi & Muchi 1970b, section V.7): part of the iron is charged as
    metal, so the oxygen to be removed and the bulk density of the charge decrease."""
    new = replace(c, fs0=fs0)
    new.rho_b0 = c.rho_b0 - 16.0 * 3.0 * c.cH0 * fs0
    return new


def set_steam_with_flame_temperature(c, Tb, Tb0=1366.0, w0=23.2):
    """Blast temperature with steam injection keeping the theoretical flame temperature (Eq. 30 of 1970b):
    w_st - w_st0 = 0.124 (Tb - Tb0) g/Nm3."""
    return replace(c, Tb=Tb, humidity=w0 + 0.124 * (Tb - Tb0))


def set_blast_volume(c, Fb):
    """Blast volume; steam and oxygen enrichment per Nm3 of blast are kept (1970b), oil per Nm3 of blast is kept
    too [assumption of this program]."""
    f = Fb / c.Fb
    return replace(c, Fb=Fb, inj_C=c.inj_C * f, inj_H2=c.inj_H2 * f, inj_O=c.inj_O * f, inj_N2=c.inj_N2 * f)


def set_wall_factor(c, k, furnace="A"):
    """k = Q_w / Q_w0 with Q_w0 = (400 D_b + 1000 D_h + 100) 10^3 kcal/h (Gotrib, Eq. 37 of 1970b)."""
    g = c.geom
    Q0 = (400.0 * g.Db + 1000.0 * g.D1 + 100.0) * 1e3
    return replace(c, Q_wall_stack=k * Q0)


K1_EQS = {"Eq32": (6.3586, 6877.8, 6.9), "Eq33": (12.8864, 18510.0, 18.51), "Eq34": (8.1108, 10000.0, 10.0),
          "Eq35": (9.7944, 13000.0, 13.0), "Eq36": (11.5279, 16000.0, 16.0)}
