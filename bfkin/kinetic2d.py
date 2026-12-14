"""
Two-dimensional (axisymmetric r-z) kinetic model of the blast furnace, stock line -> tuyere level.

The chemistry and the balance equations are those of the 1D model of the three papers (kinetic1d.deriv_v,
any stage: 1967, 1970a or 1970b); they are evaluated ring by ring. What the 2D extension adds, and where
each part comes from:

  * Burden structure (Kuwabara & Muchi 1977, Trans. ISIJ 17:321, Eqs. 3-4 and 17). Ore and coke are charged in
    alternate layers that form V-shaped surfaces with the apparent angles of repose alpha_coke (layer 1) and
    alpha_ore (layer 2). With Delta = tan(alpha_ore) - tan(alpha_coke) the vertical thickness of the layers is
        J_coke(xi) = [V_coke + pi R^3 Delta (2/3 - xi)] / (pi R^2),   J_ore(xi) = [V_ore - pi R^3 Delta (2/3 - xi)] / (pi R^2)
    (xi = r/R), so the coke volume fraction of the bed is X_c(xi) = J_coke / (J_coke + J_ore). As in Kuwabara &
    Muchi (assumption 2) the radial structure is kept at the same xi = r/R(z) down the furnace: n_r rings of
    equal area that follow the wall. Kuwabara & Muchi used alpha_coke = 25 deg, alpha_ore = 28 deg for their
    furnace B.F.(DII); these are the defaults here [ASSUMPTION for Muchi's furnaces A and D, whose charging
    data were not printed].
  * Bed properties per ring from the ring ore/coke ratio: mean particle diameter (Muchi 1967 Eq. 82, harmonic
    by volume), voidage of the ore and coke layers from Yamada's correlations as quoted by Yagi (1982, Trans.
    ISIJ 22:884, Eqs. 21-22): sinter eps = 0.403 (100 d)^0.14, coke eps = 0.153 log10(d) + 0.724; the ring
    voidage is the volume-weighted mean, scaled so that the furnace mean equals the voidage of the 1D case (so
    the 2D model with uniform rings is the 1D model). Number of ore particles, oxide, limestone and the charge
    composition follow the ring ore share.
  * Gas flow (Yagi 1982, Eqs. 1-5; Kuwabara & Muchi 1977, Eq. 1): vectorial Ergun equation
        -grad P = (f1 + f2 |G|) G ,   div G = s_m (mass gained by reactions)
    written for Phi = p^2/2 because the gas density is proportional to p, solved by finite volumes on the
    ring x level grid with Picard iteration on |G|. The radial mass flows between neighbouring rings are fed to
    the ring gas balances (donor cell: gas entering a ring has the composition and temperature of the ring it
    comes from).
  * Cohesive zone: where the solid temperature is between T_soft and the melting temperature the ore layers are
    softened; the gas passes axially with a reduced permeability (cz_axial_perm [ASSUMPTION]) and radially
    through the coke slits (coke diameter and coke-layer voidage, divided by the coke fraction). Below the
    melting temperature the bed is coke (dripping zone). Yagi (1982) treats the cohesive zone as layers of
    impermeable ore and permeable coke slits; this is the ring-averaged form of that idea. Its shape is a
    result of the computed solid temperature, not an input.
  * Tuyere level: the raceway gas (kinetic1d.raceway) enters the rings inside the raceway depth from the wall
    (raceway_depth [ASSUMPTION]); the rings of the deadman get deadman_gas times their area share
    [ASSUMPTION]; the rest reaches them by cross flow.
  * Heat: gas-solid exchange and reactions as in 1D; radial conduction in the solid bed between rings (radiative
    effective conductivity 2.29e-7 d T^3 W/m K, upper estimate); wall loss through the outer ring only, with the
    wall coefficient adjusted so that the stack heat loss equals that of the case (as in 1D).
  * Solids: plug flow down each ring with the same descent velocity (uniform burden descent [ASSUMPTION]; no
    funnel flow and no deadman inside the domain). Yagi (1982) uses potential flow for the solids, which also
    gives an almost uniform descent in the shaft.

Not included: liquid flow and hold-up, raceway shape, non-uniform descent, radial gas dispersion, 3D effects.

Numerics: pseudo-transient method of lines as in 1D (solids at their velocity, gas at an artificial velocity,
box scheme, BDF with a sparse Jacobian), with the wall coefficient as one more unknown. Outer loop: gas flow
field and cross flows from the current state -> march -> coke conversion of each ring -> repeat.
"""
from dataclasses import dataclass, replace
from types import SimpleNamespace
import math
import numpy as np

from . import kinetic1d as K

R_GAS = 8.314462618       # J/(mol K)
KGF = 9.80665             # Pa per kgf/m2


@dataclass
class Case2D:
    base: K.Case1D                       # furnace data and model stage (the same Case1D as the 1D model)
    n_r: int = 6                         # rings of equal area
    alpha_coke: float = 25.0             # apparent angle of repose of the coke layer, deg (Kuwabara & Muchi 1977)
    alpha_ore: float = 28.0              # apparent angle of repose of the ore layer, deg (Kuwabara & Muchi 1977)
    V_coke: float = 21.10                # m3 of coke per charge (Muchi 1967 Table 1, furnace A)
    V_ore: float = 18.58                 # m3 of ore + limestone per charge (Muchi 1967 Table 1, furnace A)
    rho_coke_bed: float = 250.3          # kg coke per m3 of mixed bed in the 1D case (W_coke / Fs, furnace A)
    uniform_burden: bool = False         # True: same ore/coke ratio in every ring (1D check)
    raceway_depth: float = 1.5           # m [ASSUMPTION]
    deadman_gas: float = 0.05            # tuyere-gas weight of the deadman rings [ASSUMPTION]
    uniform_inlet: bool = False          # True: tuyere gas spread over all rings by area (1D check)
    T_soft: float = 1473.15              # K, start of softening (1200 degC, Kuwabara & Muchi 1977: 1200-1400 degC)
    cz_axial_perm: float = 0.1           # axial permeability factor of the softened layers [ASSUMPTION]
    cohesive: bool = True                # False: no cohesive-zone resistance (1D check)
    radial_conduction: bool = True
    wall_uniform: bool = False           # True: wall loss shared by all rings (1D check only)
    gas_model: str = "rings"             # "rings": gas flow on the ring grid (ring-averaged bed);
                                         # "layers": layer-resolved gas flow on a fine grid (layers2d.py)


@dataclass
class Result2D:
    case: Case2D
    z: np.ndarray                        # (nz,) depth below the stock line, m
    xi_edges: np.ndarray                 # (n_r+1,) ring boundaries r/R
    R: np.ndarray                        # (nz,) furnace radius, m
    T: np.ndarray                        # (n_r, nz) gas temperature, K
    t: np.ndarray                        # solid temperature, K
    fs: np.ndarray                       # fractional reduction of the ore
    fl: np.ndarray                       # fractional decomposition of limestone
    rho_b: np.ndarray                    # bulk density, kg/m3
    n: np.ndarray                        # (5, n_r, nz) axial molar flow of CO, CO2, H2, H2O, N2 in each ring, kgmol/h
    p: np.ndarray                        # (n_r, nz) pressure, kgf/m2
    lat: np.ndarray                      # (n_r-1, nz-1) radial cross flow ring j -> j+1, kgmol/(h m)
    Gz: np.ndarray                       # (n_r, nz) axial gas mass flux, kg/(m2 h)
    Gr: np.ndarray                       # (n_r-1, nz) radial gas mass flux at the ring boundaries, kg/(m2 h), + outward
    X_coke: np.ndarray                   # (n_r,) coke volume fraction of each ring
    dp: np.ndarray                       # (n_r,) mean particle diameter of each ring, m
    eps: np.ndarray                      # (n_r,) voidage of each ring
    fc: np.ndarray                       # (n_r, nz) fraction of the ring's coke carbon gasified above each level
    U: float
    residual: float
    converged: bool
    outer: int
    fine: dict = None                    # fine-grid fields of the layer-resolved gas flow (gas_model="layers")

    @property
    def xi_mid(self):
        return np.sqrt(0.5 * (self.xi_edges[1:] ** 2 + self.xi_edges[:-1] ** 2))

    def top_gas(self):
        """Mixed top gas: molar flows (5,) kgmol/h and mixing-cup temperature, K."""
        n0 = self.n[:, :, 0]
        Nr = n0.sum(axis=0)
        return n0.sum(axis=1), float((Nr * self.T[:, 0]).sum() / Nr.sum())

    def eta_co(self):
        n_top, _ = self.top_gas()
        return float(n_top[1] / (n_top[0] + n_top[1]))

    def ring_top(self):
        """Per ring: top gas temperature (degC) and CO utilisation CO2/(CO+CO2)."""
        n0 = self.n[:, :, 0]
        return self.T[:, 0] - 273.15, n0[1] / (n0[0] + n0[1])

    def cohesive_zone(self):
        """Depth (m) of the top (T_soft) and bottom (melting temperature) of the cohesive zone in each ring."""
        c = self.case
        out = []
        for j in range(self.t.shape[0]):
            tj = np.maximum.accumulate(self.t[j])
            zs = float(np.interp(c.T_soft, tj, self.z)) if tj[-1] > c.T_soft else float("nan")
            zm = float(np.interp(c.base.T_melt, tj, self.z)) if tj[-1] > c.base.T_melt else float("nan")
            out.append((zs, zm))
        return np.array(out)

    def gas_share(self, k=0):
        """Share of the gas flow in each ring at level k."""
        m = (self.n[:, :, k] * K.MW[:, None]).sum(axis=0)
        return m / m.sum()


# ------------------------------------------------------------------------------------------------ burden
def coke_fraction_profile(c2: Case2D, xi, R_top):
    """Coke volume fraction X_c(xi) of the bed at the stock line, Kuwabara & Muchi (1977) Eqs. (4), (17)."""
    delta = math.tan(math.radians(c2.alpha_ore)) - math.tan(math.radians(c2.alpha_coke))
    V = c2.V_coke + c2.V_ore
    Jc = c2.V_coke + math.pi * R_top ** 3 * delta * (2.0 / 3.0 - np.asarray(xi, float))
    return Jc / V


def ring_coke_fractions(c2: Case2D, R_top):
    """Mean coke volume fraction of each ring (exact area average of the linear X_c(xi)), scaled so that the
    furnace mean equals the X_coke of the 1D case."""
    nr = c2.n_r
    xe = np.sqrt(np.arange(nr + 1) / nr)
    if c2.uniform_burden:
        return np.full(nr, c2.base.X_coke)
    a = coke_fraction_profile(c2, 0.0, R_top)
    b = coke_fraction_profile(c2, 1.0, R_top) - a
    m_xi = (2.0 / 3.0) * (xe[1:] ** 3 - xe[:-1] ** 3) / (xe[1:] ** 2 - xe[:-1] ** 2)
    Xc = a + b * m_xi
    Xc = Xc * c2.base.X_coke / Xc.mean()
    if Xc.min() < 0.05 or Xc.max() > 0.95:
        raise ValueError("angles of repose give a ring with almost no ore or no coke (X_c outside 0.05-0.95)")
    return Xc


def eps_sinter(d):
    """Voidage of an ore (sinter) layer, Yagi (1982) Eq. (21) after Yamada et al."""
    return 0.403 * (100.0 * d) ** 0.14


def eps_coke_layer(d):
    """Voidage of a coke layer, Yagi (1982) Eq. (22) after Yamada et al. (log base 10)."""
    return 0.153 * math.log10(d) + 0.724


def ring_namespace(c2: Case2D):
    """Ring properties as arrays of shape (n_r, 1) in a namespace that kinetic1d.rates/deriv_v accept like a
    Case1D. Quantities per m3 of bed scale with the ring's ore (or coke) volume share; flows (kg/h, kgmol/h)
    are the ring's part of the furnace flow."""
    b = c2.base
    nr = c2.n_r
    R_top = b.geom.diameter(0.0) / 2.0
    Xc = ring_coke_fractions(c2, R_top)
    Xo = 1.0 - Xc                                   # ore + limestone
    Xc_g, Xo_g = b.X_coke, 1.0 - b.X_coke
    ro = Xo / Xo_g                                  # ore per m3 bed relative to the 1D mixture
    rcok = Xc / Xc_g
    ore_share = ro / nr                             # part of the furnace ore flow in each ring (sums to 1)
    coke_share = rcok / nr
    # particle size, Muchi Eq. (82); the lime/ore split of the non-coke part as in the 1D case
    d_ore = b.d_ore if b.d_ore > 0 else b.dp
    fl_lime = b.X_lime / Xo_g

    def dmean(xc):
        xo = 1.0 - xc
        return 1.0 / (xo * (1.0 - fl_lime) / d_ore + xc / b.dc + xo * fl_lime / b.dL)
    dp = b.dp * dmean(Xc) / dmean(Xc_g)
    e_o, e_c = eps_sinter(d_ore), eps_coke_layer(b.dc)
    e_mix = lambda xc: (1.0 - xc) * e_o + xc * e_c
    sc = b.eps / e_mix(Xc_g)
    eps = sc * e_mix(Xc)
    if c2.uniform_burden:
        eps = np.full(nr, b.eps); dp = np.full(nr, b.dp)
    rho_ore_bed = b.rho_b0 - c2.rho_coke_bed
    col = lambda a: np.asarray(a, float)[:, None]
    d = {k: getattr(b, k) for k in b.__dataclass_fields__}
    comp = {}
    for k, v in (b.comp or {}).items():
        comp[k] = col((coke_share if k == "C" else ore_share) * v)
    d.update(dict(
        X_coke=col(Xc), dp=col(dp), eps=col(eps),
        N_ore=col(b.N_ore * ro * (1.0 - eps) / (1.0 - b.eps)),
        cH0=col(b.cH0 * ro), cL0=col(b.cL0 * ro), X_lime=col(b.X_lime * ro),
        FmH=col(b.FmH * ore_share), Ws=col(b.Ws * ore_share), L_fusion=col(b.L_fusion * ore_share),
        Fs=b.Fs / nr, rho_b0=col(rho_ore_bed * ro + c2.rho_coke_bed * rcok), comp=comp,
    ))
    ns = SimpleNamespace(**d)
    ns.Xc, ns.ore_share, ns.coke_share = Xc, ore_share, coke_share
    ns.eps_c = sc * e_c                              # coke-layer voidage (cohesive-zone slits, dripping zone)
    ns.C_coke_flow = col(coke_share * b.comp["C"] / 12.011) if b.comp else None   # kgmol C/h per ring
    return ns


# ------------------------------------------------------------------------------------------------ gas flow
def gas_flow_field(c2: Case2D, rc, z, Rz, T, t, n, mass_src, inlet, p_top, iters=30):
    """Vector Ergun pressure field on the ring x node grid (finite volumes, Picard on |G|).
    T, t: (n_r, nz); n: (5, n_r, nz) molar flows (composition, molar mass); mass_src: (n_r, nz) gas mass gained
    by the reactions in the control volume of each node, kg/h; inlet: (n_r,) kg/h entering at the tuyere level.
    Returns pressure (kgf/m2), radial mass flow through the ring boundaries (kg/h, (n_r-1, nz), + outward),
    axial mass flux (kg/m2 h, (n_r, nz)) and radial mass flux at the boundaries (kg/m2 h)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    nr, nz = T.shape
    b = c2.base
    dz = z[1] - z[0]
    xe = np.sqrt(np.arange(nr + 1) / nr)
    xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    Aring = np.pi * Rz ** 2 / nr
    Nt = np.maximum(n.sum(axis=0), 1e-9)
    M = (n * K.MW[:, None, None]).sum(axis=0) / Nt
    mu = K.viscosity(T) / 3600.0                                    # Pa s
    eps = np.broadcast_to(rc.eps, T.shape).copy()
    dp = np.broadcast_to(rc.dp, T.shape).copy()
    ax_f = np.ones_like(T)
    rad_f = np.ones_like(T)
    if c2.cohesive:
        cz = (t > c2.T_soft) & (t < b.T_melt)
        drip = t >= b.T_melt
        ax_f = np.where(cz, 1.0 / c2.cz_axial_perm, 1.0)
        eps = np.where(cz | drip, rc.eps_c, eps)
        dp = np.where(cz | drip, b.dc, dp)
        rad_f = np.where(cz, 1.0 / np.asarray(rc.Xc)[:, None], 1.0)
    theta = R_GAS * 1e3 * T / M
    a_lin = theta * (1 - eps) / (eps ** 3 * dp) * 150.0 * (1 - eps) * mu / dp
    a_q = theta * (1 - eps) / (eps ** 3 * dp) * 1.75
    Gmag = np.full_like(T, 1.0)
    idx = lambda j, k: j * nz + k
    Phi_top = 0.5 * (p_top * KGF) ** 2
    src = mass_src / 3600.0
    src = src.copy()
    src[:, -1] += inlet / 3600.0
    rf = xe[1:-1, None] * Rz[None, :]
    dr = (xm[1:] - xm[:-1])[:, None] * Rz[None, :]
    hz = np.full(nz, dz); hz[0] = hz[-1] = dz / 2
    Aa = 0.5 * (Aring[1:] + Aring[:-1])[None, :]
    for it in range(iters):
        res_ = a_lin + a_q * Gmag
        ra = 0.5 * (res_[:, 1:] * ax_f[:, 1:] + res_[:, :-1] * ax_f[:, :-1])
        g_ax = Aa / (dz * ra)
        rr = 0.5 * (res_[1:] * rad_f[1:] + res_[:-1] * rad_f[:-1])
        g_rad = 2 * np.pi * rf * hz[None, :] / (dr * rr)
        rows, cols, vals = [], [], []
        diag = np.zeros(nr * nz)
        for j in range(nr):
            for k in range(nz - 1):
                g = g_ax[j, k]; i1, i2 = idx(j, k), idx(j, k + 1)
                rows += [i1, i2]; cols += [i2, i1]; vals += [-g, -g]
                diag[i1] += g; diag[i2] += g
        for j in range(nr - 1):
            for k in range(nz):
                g = g_rad[j, k]; i1, i2 = idx(j, k), idx(j + 1, k)
                rows += [i1, i2]; cols += [i2, i1]; vals += [-g, -g]
                diag[i1] += g; diag[i2] += g
        rhs = src.ravel().copy()
        A = (sp.csr_matrix((vals, (rows, cols)), shape=(nr * nz, nr * nz)) + sp.diags(diag)).tolil()
        for j in range(nr):                                          # Dirichlet at the stock line
            i = idx(j, 0)
            A.rows[i] = [i]; A.data[i] = [1.0]
            rhs[i] = Phi_top
        Phi = spl.spsolve(A.tocsr(), rhs).reshape(nr, nz)
        Fax = g_ax * (Phi[:, 1:] - Phi[:, :-1])                      # kg/s upward through interval k
        Frad = g_rad * (Phi[:-1] - Phi[1:])                          # kg/s from ring j to j+1
        Gz_n = np.zeros_like(T)
        Gz_n[:, 1:] += 0.5 * Fax / Aa
        Gz_n[:, :-1] += 0.5 * Fax / Aa
        Gz_n[:, 0] *= 2; Gz_n[:, -1] *= 2
        Grb = Frad / (2 * np.pi * rf * hz[None, :])                  # radial flux at the ring boundaries
        Gr = np.zeros_like(T)
        Gr[:-1] += 0.5 * np.abs(Grb)
        Gr[1:] += 0.5 * np.abs(Grb)
        Gnew = np.sqrt(Gz_n ** 2 + Gr ** 2) + 1e-6
        done = np.max(np.abs(Gnew - Gmag) / (Gmag + 1e-3)) < 1e-4
        Gmag = Gnew if done else 0.5 * Gmag + 0.5 * Gnew
        if done:
            break
    p = np.sqrt(2.0 * np.maximum(Phi, 0.0)) / KGF
    return p, Frad * 3600.0, Gz_n * 3600.0, Grb * 3600.0


# ------------------------------------------------------------------------------------------------ solver
def solve(c2: Case2D, init1d: K.Result1D = None, nz=81, tau_end=120.0, c_gas=40.0, outer=6, verbose=False,
          init2d: "Result2D" = None):
    import scipy.sparse as sp
    b = c2.base
    nr = c2.n_r
    rc = ring_namespace(c2)
    g = b.geom
    z = np.linspace(0.0, g.H, nz)
    dz = z[1] - z[0]
    zm = 0.5 * (z[1:] + z[:-1])
    Rz = g.diameter(z) / 2.0
    Am = (g.area(zm) / nr)[None, :]                              # ring area at the cell centres
    csm = rc.Fs / Am[0]                                          # solid velocity, m/h (same in every ring)
    xe = np.sqrt(np.arange(nr + 1) / nr)
    perim = np.full((nr, 1), 1.0 / nr) if c2.wall_uniform else np.zeros((nr, 1))
    if not c2.wall_uniform:
        perim[-1, 0] = 1.0
    perim_m = perim * np.pi * g.diameter(zm)[None, :]
    perim_n = perim * np.pi * g.diameter(z)[None, :]
    if init1d is None:
        init1d = K.run(b)
    # distribution of the tuyere gas over the rings
    Rt = Rz[-1]
    if c2.uniform_inlet:
        wgt = np.full(nr, 1.0 / nr)
    else:
        ri = xe * Rt
        r_in = Rt - c2.raceway_depth
        in_rw = np.clip(ri[1:] ** 2 - np.maximum(ri[:-1], r_in) ** 2, 0.0, None) / (ri[1:] ** 2 - ri[:-1] ** 2)
        in_rw = np.where(ri[1:] > r_in, in_rw, 0.0)
        wgt = in_rw + c2.deadman_gas * (1.0 - in_rw)
        wgt = wgt / wgt.sum()
    flows_fix, _ = K.raceway(b, 1700.0)
    tc_tab = np.linspace(900.0, 2600.0, 35)
    fl_tab = np.array([K.raceway(b, tc)[1] for tc in tc_tab])
    NV = 10
    if init2d is not None:
        Y0 = np.concatenate([init2d.T[None], init2d.t[None], init2d.fs[None], init2d.fl[None],
                             init2d.rho_b[None], init2d.n]).copy()
        Y0 = np.stack([np.array([np.interp(z, init2d.z, Y0[a, j]) for j in range(nr)]) for a in range(NV)])
        U0 = init2d.U
        fc_nodes = np.array([np.interp(z, init2d.z, init2d.fc[j]) for j in range(nr)])
    else:
        ip = lambda a: np.tile(np.interp(z, init1d.z, a), (nr, 1))
        Y0 = np.stack([ip(init1d.T), ip(init1d.t), ip(init1d.fs), ip(init1d.fl), ip(init1d.rho_b)]
                      + [ip(init1d.n[i]) / nr for i in range(5)])
        Y0[4] *= rc.rho_b0 / b.rho_b0
        U0 = init1d.U
        fc_nodes = ip(K.coke_conversion(b, init1d.n, init1d.fl)) if b.comp else np.zeros((nr, nz))
    Y0[1, :, 0], Y0[2, :, 0], Y0[3, :, 0] = b.t0, b.fs0, 0.0
    Y0[4, :, 0] = rc.rho_b0[:, 0]
    scale = np.array([1000.0, 1000.0, 1.0, 1.0, 1000.0] + [flows_fix.sum() / nr] * 5)
    lat = np.zeros((nr - 1, nz - 1))
    p_nodes = np.tile(np.interp(z, init1d.z, init1d.p), (nr, 1))
    FC = [0.5 * (fc_nodes[:, 1:] + fc_nodes[:, :-1])]
    adiabatic = b.Q_wall_stack <= 0.0

    def bottom(tend, fsend):
        tm = float(np.mean(tend))
        tcx = b.t_c_ref if b.t_c_ref > 0 else tm
        T_fl = float(np.interp(tcx, tc_tab, fl_tab))
        T_m = b.T_m_fixed if b.T_m_fixed > 0 else (1.0 - b.eta_mix) * T_fl + b.eta_mix * tcx
        fl = flows_fix[:, None] * wgt[None, :]
        Tm = np.full(nr, T_m)
        if b.hearth_dr:
            # oxide still unreduced at the tuyere level is reduced by carbon in the hearth; its CO and the heat
            # it takes are shared by the whole bosh gas (the hearth below the tuyeres is common to all rings)
            O_tot = float(np.sum(3.0 * rc.cH0[:, 0] * rc.Fs * K._softplus(1.0 - fsend)))
            fl = fl.copy(); fl[0] += O_tot * wgt
            Tm = Tm - O_tot * K.DH3 / (8.4 * max(float(fl.sum()), 1e-6))
        if b.C_SiMn > 0:
            fl = fl.copy(); fl[0] += b.C_SiMn * wgt
            if b.T_m_fixed <= 0:
                Tm = Tm - b.Q_SiMn * wgt / (8.4 * np.maximum(fl.sum(axis=0), 1e-6))
        return fl, Tm, T_fl, T_m

    def lateral(nmid, Tmid):
        """Cross-flow gains per unit height: species (5, nr, nc) and gas temperature (nr, nc)."""
        Nt = np.maximum(nmid.sum(axis=0), 1e-9)
        y = nmid / Nt[None]
        Sn = np.zeros_like(nmid)
        ST = np.zeros_like(Tmid)
        if nr == 1:
            return Sn, ST
        Lp = np.maximum(lat, 0.0)
        Lm = np.maximum(-lat, 0.0)
        Sn[:, 1:] += Lp[None] * y[:, :-1]
        Sn[:, :-1] -= Lp[None] * y[:, :-1]
        Sn[:, :-1] += Lm[None] * y[:, 1:]
        Sn[:, 1:] -= Lm[None] * y[:, 1:]
        ST[1:] += Lp * (Tmid[:-1] - Tmid[1:]) / Nt[1:]
        ST[:-1] += Lm * (Tmid[1:] - Tmid[:-1]) / Nt[:-1]
        return Sn, ST

    rm = xe[1:-1, None] * (0.5 * (Rz[1:] + Rz[:-1]))[None, :]
    xmid = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    drm = (xmid[1:] - xmid[:-1])[:, None] * (0.5 * (Rz[1:] + Rz[:-1]))[None, :]

    def solid_cp(mid, fcv):
        if b.cs_model == "components":
            mw = 0.5 * (1.0 + np.tanh((mid[1] - b.T_melt) / K.W_MELT))
            return K.cs_components(rc, mid[1], mid[2], mid[3], fcv, mw)
        return b.Cs_a + b.Cs_b * mid[1]

    def radial_heat(mid, fcv):
        """dt/dz contribution (solids moving down) of conduction between neighbouring rings."""
        tmid = mid[1]
        dpb = np.broadcast_to(rc.dp, tmid.shape)
        tf = 0.5 * (tmid[1:] + tmid[:-1])
        kr = 2.29e-7 * 0.5 * (dpb[1:] + dpb[:-1]) * tf ** 3 * 0.8598
        q = kr * 2 * np.pi * rm * (tmid[:-1] - tmid[1:]) / drm      # kcal/(h m), ring j -> j+1
        net = np.zeros_like(tmid)
        net[:-1] -= q
        net[1:] += q
        return net / (mid[4] * rc.Fs * solid_cp(mid, fcv))

    NY = NV * nr * nz
    KAPPA_U = 0.3

    def core(yv, Uv):
        Y = yv.reshape(NV, nr, nz) * scale[:, None, None]
        n = np.maximum(Y[5:10], 1e-9)
        full = np.concatenate([Y[0:5], p_nodes[None], n])
        mid = 0.5 * (full[:, :, 1:] + full[:, :, :-1])
        d, _, R = K.deriv_v(rc, zm, mid, Uv, fc=FC[0], A=Am, perim=perim_m)
        Sn, ST = lateral(mid[6:11], mid[0])
        if c2.radial_conduction and nr > 1:
            d[1] = d[1] + radial_heat(mid, FC[0])
        out = np.zeros((NV, nr, nz))
        out[1:5, :, 1:] = csm[None, None, :] * (-(Y[1:5, :, 1:] - Y[1:5, :, :-1]) / dz + d[1:5])
        dg = np.concatenate([(d[0] - ST)[None], d[6:11] - Sn])
        gi = [0, 5, 6, 7, 8, 9]
        out[gi, :, :-1] = c_gas * ((Y[gi, :, 1:] - Y[gi, :, :-1]) / dz - dg)
        fl, Tm, _, _ = bottom(Y[1, :, -1], Y[2, :, -1])
        out[0, :, -1] = 20.0 * (Tm - Y[0, :, -1])
        out[5:10, :, -1] = 20.0 * (fl - Y[5:10, :, -1])
        r_ = (out / scale[:, None, None]).ravel()
        if not np.all(np.isfinite(r_)):
            r_ = np.nan_to_num(r_, nan=0.0, posinf=1e3, neginf=-1e3)
        return r_, Y, R

    def rhs(tau, ye):
        if adiabatic:
            r_, _, _ = core(ye[:NY], 0.0)
            return np.append(r_, 0.0)
        Uv = math.exp(min(max(ye[NY], -20.0), 8.0))
        r_, Y, _ = core(ye[:NY], Uv)
        wall = K.trapz((perim_n * Uv * (Y[0] - b.T_we)).sum(axis=0), z)
        return np.append(r_, np.clip(KAPPA_U * (b.Q_wall_stack / max(wall, 1.0) - 1.0), -1.0, 1.0))

    # Jacobian pattern: all variables of a node with its ring and level neighbours; the bottom gas rows with
    # every ring's bottom t and fs; ln U with the gas temperatures of the cooled rings
    tri = lambda m: sp.diags([np.ones(m - 1), np.ones(m), np.ones(m - 1)], [-1, 0, 1])
    blk = sp.kron(sp.csr_matrix(np.ones((NV, NV))), sp.kron(tri(nr), tri(nz))).tolil()
    pat = sp.lil_matrix((NY + 1, NY + 1), dtype=bool)
    pat[:NY, :NY] = blk != 0
    for j in range(nr):
        for a_ in (0, 5, 6, 7, 8, 9):
            row = a_ * nr * nz + j * nz + nz - 1
            for jj in range(nr):
                pat[row, 1 * nr * nz + jj * nz + nz - 1] = True
                pat[row, 2 * nr * nz + jj * nz + nz - 1] = True
    for j in range(nr):
        if perim[j, 0] > 0:
            for k in range(nz):
                pat[NY, j * nz + k] = True
    pat[:NY, NY] = True
    pat[NY, NY] = True
    pat = pat.tocsc()

    def update_fc(Y, R):
        """Fraction of each ring's coke carbon gasified above every level: R2, R6 (gasification), R3 (FeO + C),
        2 R8 (SiO2 + 2C) integrated from the stock line down."""
        if rc.C_coke_flow is None:
            return
        Rc = R["R2"] + R["R3"] + R["R6"] + 2.0 * R["R8"]
        cum = np.concatenate([np.zeros((nr, 1)), np.cumsum(Rc * Am * dz, axis=1)], axis=1)
        fcn = np.clip(cum / rc.C_coke_flow, 0.0, 1.0)
        FC[0] = 0.5 * (fcn[:, 1:] + fcn[:, :-1])
        return fcn

    y = np.append((Y0 / scale[:, None, None]).ravel(), math.log(max(U0, 1e-3)) if not adiabatic else 0.0)
    res = np.inf
    fgrid = [None]
    Gz = np.zeros((nr, nz)); Grb = np.zeros((nr - 1, nz))
    for it in range(outer):
        Uv = 0.0 if adiabatic else math.exp(y[NY])
        _, Y, R = core(y[:NY], Uv)
        n = np.maximum(Y[5:10], 1e-9)
        full = np.concatenate([Y[0:5], p_nodes[None], n])
        mid = 0.5 * (full[:, :, 1:] + full[:, :, :-1])
        fl, _, _, _ = bottom(Y[1, :, -1], Y[2, :, -1])
        inlet = (fl * K.MW[:, None]).sum(axis=0)
        d, _, _ = K.deriv_v(rc, zm, mid, Uv, fc=FC[0], A=Am, perim=perim_m)
        m_cell = ((-d[6:11] * dz) * K.MW[:, None, None]).sum(axis=0)     # gas mass gained per cell, kg/h
        m_node = np.zeros((nr, nz))
        m_node[:, 1:] += 0.5 * m_cell
        m_node[:, :-1] += 0.5 * m_cell
        if c2.gas_model == "layers":
            if fgrid[0] is None:
                from . import layers2d as L
                fgrid[0] = L.FineGrid(c2)
            from . import layers2d as L
            go = L.gas_field(fgrid[0], rc, z, Y[0], Y[1], n, m_cell, inlet, b.p_top)
            p_new, Gz = go["p"], go["Gz"]
            Fr_cell = go["Frad"] / dz                                   # kg/(h m), ring j -> j+1, cells
            rb = xe[1:-1, None] * Rz[None, :]
            Fr_n = np.zeros((nr - 1, nz)); Fr_n[:, 1:] += 0.5 * Fr_cell; Fr_n[:, :-1] += 0.5 * Fr_cell
            Fr_n[:, 0] *= 2; Fr_n[:, -1] *= 2
            Grb = Fr_n / (2 * np.pi * rb)
        else:
            p_new, Frad, Gz, Grb = gas_flow_field(c2, rc, z, Rz, Y[0], Y[1], n, m_node, inlet, b.p_top)
            Fr_cell = 0.5 * (Frad[:, 1:] + Frad[:, :-1]) / dz
        p_nodes[:] = p_new
        Mmol = (n * K.MW[:, None, None]).sum(axis=0) / np.maximum(n.sum(axis=0), 1e-9)
        Md = np.where(Fr_cell > 0, 0.5 * (Mmol[:-1, 1:] + Mmol[:-1, :-1]), 0.5 * (Mmol[1:, 1:] + Mmol[1:, :-1]))
        lat_new = Fr_cell / Md
        lat[:] = lat_new if it == 0 else 0.5 * lat + 0.5 * lat_new
        y, sol = K._march(rhs, y, tau_end, pat)
        Uv = 0.0 if adiabatic else math.exp(y[NY])
        _, Y, R = core(y[:NY], Uv)
        update_fc(Y, R)
        res = float(np.max(np.abs(rhs(0, y)[:NY])))
        if verbose:
            print(f"outer {it}: status {sol.status} nfev {sol.nfev} res {res:.2e} U {Uv:.2f} "
                  f"max cross flow {np.abs(lat).max():.0f} kgmol/(h m)", flush=True)
    Uv = 0.0 if adiabatic else math.exp(y[NY])
    _, Y, R = core(y[:NY], Uv)
    fcn = update_fc(Y, R)
    if fcn is None:
        fcn = np.zeros((nr, nz))
    n = np.maximum(Y[5:10], 1e-9)
    fine = None
    if c2.gas_model == "layers":                 # final fine field for display, from the converged state
        from . import layers2d as L
        full = np.concatenate([Y[0:5], p_nodes[None], n])
        mid = 0.5 * (full[:, :, 1:] + full[:, :, :-1])
        d, _, _ = K.deriv_v(rc, zm, mid, Uv, fc=FC[0], A=Am, perim=perim_m)
        m_cell = ((-d[6:11] * dz) * K.MW[:, None, None]).sum(axis=0)
        fl, _, _, _ = bottom(Y[1, :, -1], Y[2, :, -1])
        fine = L.gas_field(fgrid[0], rc, z, Y[0], Y[1], n, m_cell, (fl * K.MW[:, None]).sum(axis=0), b.p_top,
                           keep=True)["fine"]
    return Result2D(case=c2, z=z, xi_edges=xe, R=Rz, T=Y[0], t=Y[1], fs=Y[2], fl=Y[3], rho_b=Y[4], n=n,
                    p=p_nodes.copy(), lat=lat.copy(), Gz=Gz, Gr=Grb, X_coke=rc.Xc, dp=rc.dp[:, 0],
                    eps=rc.eps[:, 0], fc=fcn, U=Uv, residual=res, converged=res < 0.1, outer=outer, fine=fine)


def case_furnace_A(stage="1970b", **kw):
    """Case2D for Muchi's furnace A with the model options of a stage (charge volumes per charge from Muchi 1967
    Table 1; coke per m3 of mixed bed from the coke rate and the solid flow)."""
    from . import stages as S
    b = S.configure("A", stage)
    bas = S.basis("A")
    x = S._X["A"]
    c2 = Case2D(base=b, V_coke=x["coke"], V_ore=x["ore"] + x["lime"], rho_coke_bed=bas.W_coke / b.Fs)
    for k, v in kw.items():
        setattr(c2, k, v)
    return c2


# ------------------------------------------------------------------------------------------------ cases, output
BURDENS = {
    "kuwabara": ("Layered, coke-rich centre (coke 25°, ore 28°)", dict(alpha_coke=25.0, alpha_ore=28.0)),
    "central": ("Stronger central coke (coke 25°, ore 32°)", dict(alpha_coke=25.0, alpha_ore=32.0)),
    "uniform": ("Uniform (same ore/coke in every ring)", dict(uniform_burden=True)),
    "peripheral": ("Peripheral coke (coke 28°, ore 25°)", dict(alpha_coke=28.0, alpha_ore=25.0)),
}


def run_case(burden="kuwabara", Tb=1366.0, n_r=6, nz=81, outer=6, verbose=False, gas_model="layers",
             alpha_ore=None, Fb=None, o2=0.0, mix=None, level3=False, level2=False):
    """Furnace A, stage 1970b, standard charge; tuyere-level gas temperature from the flame temperature
    (Muchi Eq. 92) so that the blast temperature, blast volume and oxygen act through the raceway.
    alpha_ore (deg, with alpha_coke = 25 deg) overrides the burden distribution; mix (dict of sinter / pellet / lump
    shares) charges another ferrous burden, level3 also takes its softening and melting temperatures.
    Returns (Result2D, Result1D)."""
    from . import stages as S
    kw = dict(BURDENS[burden][1]) if alpha_ore is None else dict(alpha_coke=25.0, alpha_ore=float(alpha_ore))
    c2 = case_furnace_A("1970b", n_r=n_r, gas_model=gas_model, **kw)
    c2.base = S.use_flame_temperature(c2.base, "A")
    c2.base.Tb = Tb
    if Fb is not None:
        c2.base.Fb = Fb
    c2.base.o2_enrich = o2
    if mix:                                   # another ferrous burden (sinter / pellets / lump ore), burden.py
        from . import burden as BU
        c2, _ = BU.apply_2d(c2, mix, level3, level2)
    r1 = K.run(c2.base, nz=nz)
    r2 = solve(c2, init1d=r1, nz=nz, outer=outer, verbose=verbose)
    return r2, r1


def to_dict(r2: Result2D, r1: K.Result1D = None, burden="", Tb=0.0):
    """Plain-number summary of a 2D run (and of the matching 1D run) as stored for the GUI and the web page:
    temperatures in degC, z in m, fluxes in kg/(m2 h), pressures in kgf/m2."""
    R = lambda a, k=1: np.round(np.asarray(a, float), k).tolist()
    n = r2.n
    co = n[1] / (n[0] + n[1])
    Tt, eta = r2.ring_top()
    out = dict(burden=burden, Tb=Tb, z=R(r2.z, 2), R=R(r2.R, 3), xe=R(r2.xi_edges, 4), T=R(r2.T - 273.15, 0),
               t=R(r2.t - 273.15, 0), fs=R(np.clip(r2.fs, 0, 1), 3), co=R(co, 3), Gz=R(r2.Gz, 0), Gr=R(r2.Gr, 0),
               p=R(r2.p, 0), cz=R(r2.cohesive_zone(), 2), Ttop=R(Tt, 0), eta_ring=R(eta, 3),
               share_top=R(r2.gas_share(0), 3), eta=round(r2.eta_co(), 4),
               Ttop_mix=round(r2.top_gas()[1] - 273.15, 1), Xc=R(r2.X_coke, 3), dp=R(r2.dp * 1000, 2),
               eps=R(r2.eps, 3), fs_end=R(r2.fs[:, -1], 3), dP=round(float(r2.p[:, -1].mean() - r2.case.base.p_top), 0),
               res=r2.residual, conv=bool(r2.converged), gas_model=r2.case.gas_model,
               alpha_coke=r2.case.alpha_coke, alpha_ore=r2.case.alpha_ore, uniform=bool(r2.case.uniform_burden),
               Fb=r2.case.base.Fb, o2=r2.case.base.o2_enrich)
    if r1 is not None:
        out.update(eta1d=round(float(r1.n[1, 0] / (r1.n[0, 0] + r1.n[1, 0])), 4),
                   Ttop1d=round(float(r1.T[0] - 273.15), 1),
                   T1d=R(np.interp(r2.z, r1.z, r1.T) - 273.15, 0), t1d=R(np.interp(r2.z, r1.z, r1.t) - 273.15, 0),
                   fs1d=R(np.clip(np.interp(r2.z, r1.z, r1.fs), 0, 1), 3))
    return out


def save_fine(r2: Result2D, path, step=2):
    """Fine fields (every step-th row) as float16 / bool arrays in an .npz file (GUI and web drawing)."""
    f = r2.fine
    if f is None:
        return
    s = slice(None, None, step)
    np.savez_compressed(path, rc=f["rc"].astype(np.float32), zc=f["zc"][s].astype(np.float32),
                        Rz=f["Rz"][s].astype(np.float32), inside=f["inside"][s], coke=f["coke"][s],
                        soft=f["soft"][s], drip=f["drip"][s], Gr=f["Gr"][s].astype(np.float32),
                        Gz=f["Gz"][s].astype(np.float32), p=f["p"][s].astype(np.float32),
                        Tg=f["Tg"][s].astype(np.float32))


def stored_fine(burden, Tb):
    import os
    fn = os.path.join(os.path.dirname(__file__), "data", "repro2d", f"{burden}_{int(Tb)}_fine.npz")
    if not os.path.exists(fn):
        return None
    d = np.load(fn)
    return {k: d[k] for k in d.files}


def stored_runs():
    """Stored 2D runs of furnace A (burden distribution x blast temperature), see data/repro2d/."""
    import glob, json, os
    out = {}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "data", "repro2d", "*.json"))):
        d = json.load(open(f))
        out[(d["burden"], int(d["Tb"]))] = d
    return out
