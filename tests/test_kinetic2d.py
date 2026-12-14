"""Checks of the 2D model: with identical rings it must be the 1D model; the burden structure follows
Kuwabara & Muchi (1977); the voidage correlations are those printed by Yagi (1982)."""
import math
import numpy as np

from bfkin import kinetic1d as K, kinetic2d as K2


def test_uniform_rings_reproduce_1d():
    c2 = K2.case_furnace_A("1970b", n_r=3, uniform_burden=True, uniform_inlet=True, cohesive=False,
                           wall_uniform=True)
    r1 = K.run(c2.base, nz=81)
    r2 = K2.solve(c2, init1d=r1, nz=81, outer=2)
    assert r2.converged
    assert np.abs(r2.T - r1.T[None]).max() < 0.5          # K
    assert np.abs(r2.t - r1.t[None]).max() < 0.5
    assert np.abs(r2.fs - r1.fs[None]).max() < 1e-3
    assert np.abs(r2.lat).max() < 1e-6


def test_kuwabara_layer_structure():
    c2 = K2.case_furnace_A("1970b", n_r=6)
    R = c2.base.geom.diameter(0.0) / 2.0
    # area mean of X_c(xi) is V_coke / (V_coke + V_ore)
    xi = np.linspace(0, 1, 20001)
    m = K.trapz(K2.coke_fraction_profile(c2, xi, R) * 2 * xi, xi)
    assert abs(m - c2.V_coke / (c2.V_coke + c2.V_ore)) < 1e-6
    Xc = K2.ring_coke_fractions(c2, R)
    assert abs(Xc.mean() - c2.base.X_coke) < 1e-12
    assert np.all(np.diff(Xc) < 0)                          # alpha_ore > alpha_coke: coke-rich centre
    c2p = K2.case_furnace_A("1970b", n_r=6, alpha_coke=28.0, alpha_ore=25.0)
    assert np.all(np.diff(K2.ring_coke_fractions(c2p, R)) > 0)


def test_yagi_voidage_correlations():
    # Yagi (1982) Fig. 7: average sinter (2.2 cm) about 0.45, average coke (4.8 cm) about 0.52
    assert abs(K2.eps_sinter(0.022) - 0.45) < 0.005
    assert abs(K2.eps_coke_layer(0.048) - 0.522) < 0.005


def test_layer_resolved_gas_flow_is_conservative():
    """Fine-grid vector Ergun flow: all gas that enters leaves at the stock line; with horizontal layers, the same
    gas inlet in every ring and no cohesive zone, almost no gas moves between the rings."""
    from bfkin import layers2d as L
    c2 = K2.case_furnace_A("1970b", n_r=4, uniform_burden=True, cohesive=False)
    r1 = K.run(c2.base, nz=41)
    nr, nz = 4, len(r1.z)
    T = np.tile(r1.T, (nr, 1)); t = np.tile(r1.t, (nr, 1))
    n = np.stack([np.tile(r1.n[i], (nr, 1)) / nr for i in range(5)])
    m_cell = np.zeros((nr, nz - 1))
    inlet = np.full(nr, 50000.0)                                           # kg/h per ring
    fg = L.FineGrid(c2)
    go = L.gas_field(fg, K2.ring_namespace(c2), r1.z, T, t, n, m_cell, inlet, c2.base.p_top, keep=True)
    f = go["fine"]
    top = (f["Gz"][0] / 3600.0 * 2 * np.pi * f["rc"] * fg.dr)[f["inside"][0]].sum() * 3600.0
    assert abs(top - inlet.sum()) / inlet.sum() < 1e-6
    assert np.abs(go["Frad"]).max() < 0.03 * inlet.sum()
    assert go["p"][:, -1].min() > c2.base.p_top


def test_ai_surrogate_reproduces_a_training_run():
    import os
    from bfkin import surrogate as SG
    path = os.path.join(os.path.dirname(K2.__file__), "data", "surrogate2d.json")
    s = SG.Surrogate.load(path)
    d = K2.stored_runs()[("kuwabara", 1366)]
    p = s.predict([d["alpha_ore"], d["Tb"], d["Fb"], d["o2"]])
    assert abs(p["Ttop_mix"] - d["Ttop_mix"]) < 5.0
    assert abs(p["eta"] - d["eta"]) < 0.005
    assert p["T"].shape == (6, 81)
    assert s.m["test_errors"]["Ttop_mix"]["mae"] < 5.0
