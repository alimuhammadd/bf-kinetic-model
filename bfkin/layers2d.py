"""
Layer-resolved gas flow for the 2D model.

The burden is resolved layer by layer on a fine axisymmetric r-z grid (default 0.10 m x 0.05 m): every cell is
ore (+ limestone) or coke, from the V-shaped layer surfaces of Kuwabara & Muchi (1977, Eqs. 4, 17) carried down
with a uniform burden descent (a layer keeps its volume, so it thins where the furnace widens). Each cell has
the particle size and voidage of its own layer (Yagi 1982 Eqs. 21-22, scaled so that the layers in series have
the resistance of the 1D bed, see layer_voidages). In the cohesive zone (solid 1200-1400 degC) the ore layers are softened (permeability x cz_axial_perm, the
same factor as the ring model) and the gas passes mainly through the coke slits; below 1400 degC the bed is coke.

The gas flow is the vector Ergun equation with continuity (Yagi 1982, Eqs. 1-5), written for Phi = p^2/2 and
solved by finite volumes with Picard iteration on |G|. Sources: the tuyere gas of each ring (in the lowest ring cell) and the
gas produced by the reactions of each ring cell (from the kinetic solution). From the fine field come, for each
ring cell of the kinetic model, the radial mass flows between the rings (by mass balance of the fine field, so
they are exactly conservative), the ring pressures and the axial fluxes. The kinetic model (kinetic2d.solve with
gas_model="layers") then uses these cross flows; the two are iterated in its outer loop.

Temperatures and reactions stay on the rings: the fine grid takes the gas temperature (density, viscosity) and
the solid temperature (cohesive zone) of the rings, interpolated in xi = r/R and z.
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from . import kinetic1d as K

KGF = 9.80665


class FineGrid:
    def __init__(self, c2, dr=0.10, dz=0.05):
        b = c2.base
        g = b.geom
        self.c2, self.dr, self.dz = c2, dr, dz
        self.H = g.H
        Rmax = max(g.D0, g.Db, g.D1) / 2
        self.nr, self.nzf = int(math.ceil(Rmax / dr)), int(round(g.H / dz))
        self.rc = (np.arange(self.nr) + 0.5) * dr
        self.zc = (np.arange(self.nzf) + 0.5) * self.H / self.nzf
        self.dz = self.H / self.nzf
        self.Rz = g.diameter(self.zc) / 2
        self.inside = self.rc[None, :] < self.Rz[:, None]
        self.xi = np.clip(self.rc[None, :] / self.Rz[:, None], 0, 1)
        self.vol = np.repeat(2 * np.pi * self.rc[None, :] * dr * self.dz, self.nzf, axis=0)
        self.coke = self.burden(c2)

    def burden(self, c2):
        """True where a cell is coke (layer structure at the stock line carried down with uniform descent)."""
        b = c2.base
        g = b.geom
        A = np.pi * self.Rz ** 2
        R0 = g.diameter(0.0) / 2
        A0 = np.pi * R0 ** 2
        h = (np.concatenate([[0.0], np.cumsum(A[:-1] * self.dz)]) + 0.5 * A * self.dz) / A0
        if c2.uniform_burden:                      # thin horizontal layers, coke fraction as the 1D mixture
            P = (c2.V_coke + c2.V_ore) / A0
            return np.mod(h[:, None] + 0 * self.xi, P) >= P * (1 - c2.base.X_coke)
        ta, to = math.tan(math.radians(c2.alpha_coke)), math.tan(math.radians(c2.alpha_ore))
        P = (c2.V_coke + c2.V_ore) / A0
        Jc = (c2.V_coke + math.pi * R0 ** 3 * (to - ta) * (2 / 3 - self.xi)) / A0
        Jc = Jc * (c2.base.X_coke / (c2.V_coke / (c2.V_coke + c2.V_ore)))       # same mean as the ring model
        q = np.mod(h[:, None] + R0 * self.xi * to, P)
        return q >= P - Jc

    def ring_of_cell(self, xe):
        return np.clip(np.searchsorted(xe, self.xi, side="right") - 1, 0, len(xe) - 2)


def layer_voidages(b, d_ore):
    """Voidage of the ore and coke layers: Yagi (1982) Eqs. 21-22 multiplied by one factor chosen so that the
    layers in series (pressure drops added over the layer thicknesses, the definition of the mean bed of
    Kuwabara & Muchi 1977, Eq. 5) have the Ergun resistance of the 1D bed (voidage b.eps, diameter b.dp)."""
    from .kinetic2d import eps_sinter, eps_coke_layer
    Rf = lambda e, d: (1 - e) / (e ** 3 * d)
    target = Rf(b.eps, b.dp)
    eo0, ec0 = eps_sinter(d_ore), eps_coke_layer(b.dc)
    lo, hi = 0.2, 1.5
    for _ in range(60):
        s = 0.5 * (lo + hi)
        Reff = (1 - b.X_coke) * Rf(s * eo0, d_ore) + b.X_coke * Rf(s * ec0, b.dc)
        lo, hi = (s, hi) if Reff > target else (lo, s)
    s = 0.5 * (lo + hi)
    return s * eo0, s * ec0


def _interp_rings(fg, xe, z, F):
    """Ring-node field F (n_r, nz) -> fine grid (nzf, nr), linear in xi between ring centres and in z."""
    xm = np.sqrt(0.5 * (xe[1:] ** 2 + xe[:-1] ** 2))
    Fz = np.array([np.interp(fg.zc, z, F[j]) for j in range(F.shape[0])])
    return np.array([np.interp(fg.xi[k], xm, Fz[:, k]) for k in range(fg.nzf)])


def gas_field(fg, rc_ns, z, T, t, n, m_cell, inlet, p_top, iters=40, keep=False):
    """Fine-grid vector Ergun solution.
    T, t: (n_r, nz) ring gas / solid temperature (K); n: (5, n_r, nz) molar flows; m_cell: (n_r, nz-1) gas mass
    produced in each ring cell, kg/h; inlet: (n_r,) tuyere gas of each ring, kg/h (enters in the lowest ring cell).
    Returns dict: p (n_r, nz) kgf/m2, Frad (n_r-1, nz-1) kg/h from ring j to j+1 in each cell, Gz (n_r, nz)
    kg/(m2 h), and (keep=True) the fine fields."""
    c2 = fg.c2
    b = c2.base
    nr_r, nz = T.shape
    xe = np.sqrt(np.arange(nr_r + 1) / nr_r)
    ins = fg.inside
    Tg = _interp_rings(fg, xe, z, T)
    ts = _interp_rings(fg, xe, z, t)
    Nt = np.maximum(n.sum(axis=0), 1e-9)
    Mr = (n * K.MW[:, None, None]).sum(axis=0) / Nt
    Mf = _interp_rings(fg, xe, z, Mr)
    cz = (ts > c2.T_soft) & (ts < b.T_melt) if c2.cohesive else np.zeros_like(ins)
    drip = (ts >= b.T_melt) if c2.cohesive else np.zeros_like(ins)
    coke = fg.coke
    d_ore = b.d_ore if b.d_ore > 0 else b.dp
    from .kinetic2d import eps_sinter, eps_coke_layer
    eps_o, eps_c = layer_voidages(b, d_ore)
    cokebed = coke | drip
    eps = np.where(cokebed, eps_c, eps_o)
    dp = np.where(cokebed, b.dc, d_ore)
    soft = cz & ~coke
    mult = np.where(soft, 1.0 / c2.cz_axial_perm, 1.0)
    mu = K.viscosity(Tg) / 3600.0
    theta = 8.314462618e3 * Tg / Mf
    a_lin = theta * (1 - eps) / (eps ** 3 * dp) * 150 * (1 - eps) * mu / dp * mult
    a_q = theta * (1 - eps) / (eps ** 3 * dp) * 1.75 * mult
    # sources: reactions of each ring cell spread over its fine cells; tuyere gas of each ring in the bottom 0.8 m
    ring = fg.ring_of_cell(xe)
    zcell = np.clip(np.searchsorted(z, fg.zc, side="right") - 1, 0, nz - 2)
    src = np.zeros_like(fg.vol)
    w = np.where(ins, fg.vol, 0.0)
    key = ring * (nz - 1) + zcell[:, None]
    wsum = np.bincount(key[ins], weights=w[ins], minlength=nr_r * (nz - 1))
    src[ins] = (m_cell.ravel()[key[ins]] * w[ins] / np.maximum(wsum[key[ins]], 1e-12))
    bot = ins & (fg.zc[:, None] > z[-2])                                  # last ring cell above the tuyere level
    kb = ring[bot]
    wb = np.bincount(kb, weights=fg.vol[bot], minlength=nr_r)
    src[bot] += inlet[kb] * fg.vol[bot] / np.maximum(wb[kb], 1e-12)
    src = src / 3600.0                                                    # kg/s
    idx = -np.ones(ins.shape, int); idx[ins] = np.arange(ins.sum())
    N = int(ins.sum())
    kk, jj = np.nonzero(ins[:, :-1] & ins[:, 1:])
    ka, ja = np.nonzero(ins[:-1, :] & ins[1:, :])
    topj = np.nonzero(ins[0])[0]
    rcf = fg.rc
    Phi_top = 0.5 * (p_top * KGF) ** 2
    Gm = np.ones(ins.shape)
    for it in range(iters):
        res = a_lin + a_q * Gm
        gR = 2 * np.pi * (rcf[jj] + fg.dr / 2) * fg.dz / (fg.dr * 0.5 * (res[kk, jj] + res[kk, jj + 1]))
        gA = 2 * np.pi * rcf[ja] * fg.dr / (fg.dz * 0.5 * (res[ka, ja] + res[ka + 1, ja]))
        gT = 2 * np.pi * rcf[topj] * fg.dr / (0.5 * fg.dz * res[0, topj])
        i1, i2, a1, a2 = idx[kk, jj], idx[kk, jj + 1], idx[ka, ja], idx[ka + 1, ja]
        diag = np.zeros(N)
        np.add.at(diag, i1, gR); np.add.at(diag, i2, gR); np.add.at(diag, a1, gA); np.add.at(diag, a2, gA)
        rhs = src[ins].copy()
        diag[idx[0, topj]] += gT; rhs[idx[0, topj]] += gT * Phi_top
        A = sp.csr_matrix((-np.concatenate([gR, gR, gA, gA]), (np.concatenate([i1, i2, a1, a2]),
                           np.concatenate([i2, i1, a2, a1]))), shape=(N, N)) + sp.diags(diag)
        Pv = spl.spsolve(A.tocsc(), rhs)
        Phi = np.zeros(ins.shape); Phi[ins] = Pv
        FR = np.zeros((fg.nzf, fg.nr + 1)); FA = np.zeros((fg.nzf + 1, fg.nr))      # kg/s through faces
        FR[kk, jj + 1] = gR * (Phi[kk, jj] - Phi[kk, jj + 1])
        FA[ka + 1, ja] = gA * (Phi[ka + 1, ja] - Phi[ka, ja])                       # upward through face k+1/2
        FA[0, topj] = gT * (Phi[0, topj] - Phi_top)
        Gr = 0.5 * (FR[:, :-1] + FR[:, 1:]) / (2 * np.pi * rcf[None, :] * fg.dz)
        Gz = 0.5 * (FA[:-1] + FA[1:]) / (2 * np.pi * rcf[None, :] * fg.dr)
        Gn = np.where(ins, np.hypot(Gr, Gz), 1.0) + 1e-6
        ch = np.max(np.abs(Gn - Gm)[ins] / (Gm[ins] + 1e-3))
        Gm = 0.5 * Gm + 0.5 * Gn
        if ch < 2e-3:
            break
    # ring quantities. Axial flow of each ring through the fine face nearest to each ring node
    kface = np.clip(np.rint(z / fg.dz).astype(int), 0, fg.nzf)
    Fz = np.zeros((nr_r, nz))
    for k in range(nz):
        kf = kface[k]
        row = FA[kf]
        kc = min(kf, fg.nzf - 1)
        Fz[:, k] = np.bincount(ring[kc], weights=row, minlength=nr_r) * 3600.0        # kg/h upward
    # the ring model describes the bed averaged over a coke + ore pair (the "block" of Kuwabara & Muchi 1977):
    # the axial ring flows are averaged over one charge period (layer pair thickness at that level), which removes
    # the zig-zag of the gas from layer to layer but keeps the redistribution between the rings
    A0 = np.pi * (c2.base.geom.diameter(0.0) / 2) ** 2
    period = (c2.V_coke + c2.V_ore) / (np.pi * np.interp(z, fg.zc, fg.Rz) ** 2)     # m, at each node
    dzr = z[1] - z[0]
    tot = Fz.sum(axis=0)
    share = Fz / np.where(np.abs(tot) > 1e-9, tot, 1.0)[None, :]
    Fs_ = Fz.copy()
    for k in range(0, nz - 1):                       # the ring shares are averaged; the total flow is kept
        hw = 0.5 * period[k] / dzr
        lo, hi = max(0, int(np.floor(k - hw))), min(nz - 2, int(np.ceil(k + hw)))
        Fs_[:, k] = tot[k] * share[:, lo:hi + 1].mean(axis=1)
    Fz = Fs_
    # radial flow from ring j to j+1 in ring cell kz: mass balance of rings 0..j between the two node faces
    Sc = np.zeros((nr_r, nz - 1))                                       # source of each ring between the faces
    for k in range(nz - 1):
        rows = slice(kface[k], kface[k + 1])
        sk = src[rows] * 3600.0
        rk = ring[rows]
        Sc[:, k] = np.bincount(rk[ins[rows]], weights=sk[ins[rows]], minlength=nr_r)
    net_out = Sc - (Fz[:, :-1] - Fz[:, 1:])                            # what ring j sends sideways in cell k
    Frad = np.cumsum(net_out, axis=0)[:-1]                              # through boundary j|j+1, + outward
    p = np.sqrt(2 * np.maximum(Phi, 0)) / KGF
    pr = np.zeros((nr_r, nz))
    for k in range(nz):
        kc = min(kface[k], fg.nzf - 1)
        pr[:, k] = np.bincount(ring[kc][ins[kc]], weights=p[kc][ins[kc]], minlength=nr_r) / np.maximum(
            np.bincount(ring[kc][ins[kc]], minlength=nr_r), 1)
    Rn = np.interp(z, fg.zc, fg.Rz)
    Aring = np.pi * Rn ** 2 / nr_r
    out = dict(p=pr, Frad=Frad, Gz=Fz / Aring[None, :], iters=it + 1, change=float(ch))
    if keep:
        out.update(fine=dict(Gr=Gr * 3600, Gz=Gz * 3600, p=p, Tg=Tg, ts=ts, coke=coke, soft=soft, drip=drip,
                             inside=ins, rc=fg.rc, zc=fg.zc, Rz=fg.Rz))
    return out
