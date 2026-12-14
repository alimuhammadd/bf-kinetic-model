"""
Silicon in pig iron, Yagi & Muchi (1970a) section II and Fig. 1: reduction of silica in slag by solid coke
(Eq. 1: SiO2(l) + 2C(s) = Si + 2CO(g)), first order in the silica concentration of the slag,
    R8 = k8 * beta * C_SiO2,  k8 = 7.59e4 exp(-62870/(R t)) m/h,  beta = 0.078 * 6 (1 - eps) / (phi_2 d_c),
in the zone between the melt-down level of the ore and the tuyere level. As in Fig. 1 of the paper, the melt
temperature rises linearly from 1673 K at the melt-down level to t1 at the tuyere level (t1 = 1822 K from the
overall heat balance; 1872 and 1922 K for the sensitivity cases), and the melt zone is 2.5 m long
(z = 20.5 -> 23.0 m in the paper's figure).
"""
import numpy as np

RG = 1.987


def silicon_profile(c, W_pig, W_slag, w_SiO2, t1, L=2.5, n=400):
    """z (m, from the melt-down level), t (K), f_Si (fraction of the slag SiO2 reduced), Si (wt% in pig).
    c: Case1D (geometry, voidage, coke diameter, slag density); flows in kg/h."""
    g = c.geom
    z = np.linspace(0.0, L, n)
    zz = g.H - L + z                       # position in the furnace (melt zone ends at the tuyere level)
    A = g.area(zz)
    t = 1673.0 + (t1 - 1673.0) * z / L
    beta = 0.078 * 6.0 * (1.0 - c.eps) / (c.phi * c.dc)
    nSiO2 = W_slag * w_SiO2 / 60.084       # kgmol/h of SiO2 in the slag
    C0 = w_SiO2 * c.rho_slag / 60.084      # kgmol SiO2 per m3 of slag
    f = np.zeros(n)
    for i in range(n - 1):                 # Heun's method on df/dz = A R8 / nSiO2
        def rate(j, fj):
            k8 = 7.59e4 * np.exp(-62870.0 / (RG * t[j]))
            return A[j] * k8 * beta * C0 * (1.0 - fj) / nSiO2
        dz = z[i + 1] - z[i]
        k1 = rate(i, f[i])
        k2 = rate(i + 1, f[i] + dz * k1)
        f[i + 1] = f[i] + 0.5 * dz * (k1 + k2)
    Si = 100.0 * 28.086 * f * nSiO2 / W_pig
    return z, t, f, Si


# Values at the tuyere level read from Fig. 1 of Yagi & Muchi (1970a) (furnace A, Table 2 operation)
PAPER_FIG1 = {1822.0: dict(f_Si=0.048, Si=0.245), 1872.0: dict(f_Si=0.065, Si=0.33),
              1922.0: dict(f_Si=0.088, Si=0.43)}
