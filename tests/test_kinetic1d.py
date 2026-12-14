"""Tests of the 1D kinetic model (Muchi 1967) and its validation cases."""
import numpy as np
import pytest
from dataclasses import replace

from bfkin import kinetic1d as K, muchi_cases as mc


@pytest.fixture(scope="module")
def res_D():
    return K.run(mc.case_D())


@pytest.fixture(scope="module")
def res_A():
    return K.run(mc.case_A())


def test_scalar_and_vector_rates_agree():
    c = mc.case_D()
    rng = np.random.default_rng(3)
    n = 50
    T = rng.uniform(500, 2200, n); t = T - rng.uniform(0, 50, n)
    x = rng.uniform(.1, .4, n); y = rng.uniform(0, .25, n); w = rng.uniform(.01, .04, n); v = rng.uniform(0, .01, n)
    fs = rng.uniform(0, 1, n); fl = rng.uniform(0, 1, n); P = rng.uniform(1.5, 2.9, n); G = rng.uniform(2000, 5000, n)
    mw = np.array([K.melt_weight(c, tt) for tt in t])
    Rv = K.rates(c, T, t, x, y, w, v, fs, fl, mw, P, G)
    for i in range(n):
        rs = K.rates_s(c, T[i], t[i], x[i], y[i], w[i], v[i], fs[i], fl[i], mw[i], P[i], G[i])
        for j, nm in enumerate(["R1", "R2", "R3", "R4", "R5", "R6"]):
            assert Rv[nm][i] == pytest.approx(rs[j], rel=1e-6, abs=1e-12)


def test_D_converges_and_is_physical(res_D):
    r = res_D
    assert r.converged and r.residual < 1e-3
    assert np.all(np.diff(r.p) > 0)                     # pressure rises downward
    assert r.fs[-1] > 0.97 and r.fl[-1] > 0.97          # ore reduced, limestone calcined at the tuyeres
    assert 520 < r.T[0] < 640                           # top gas temperature (Muchi: 575 K)
    assert np.all(r.T > 300) and np.all(r.t >= mc.case_D().t0 - 1)


def test_D_mass_balances(res_D):
    r, c = res_D, res_D.case
    # nitrogen is inert
    assert r.n[4, 0] == pytest.approx(r.n[4, -1], rel=1e-6)
    # hydrogen atoms conserved (H2 + H2O)
    assert r.n[2, 0] + r.n[3, 0] == pytest.approx(r.n[2, -1] + r.n[3, -1], rel=1e-3)
    # carbon: top gas C = raceway C + limestone CO2 + shaft gasification
    top_C = r.n[0, 0] + r.n[1, 0]
    lime = c.cL0 * c.Fs * r.fl[-1]
    assert top_C == pytest.approx(r.n[0, -1] + lime + r.carbon_gasified_shaft(), rel=0.01)
    # oxygen: top gas O = bottom gas O + ore O removed + limestone O
    top_O = r.n[0, 0] + 2 * r.n[1, 0] + r.n[3, 0]
    ore_O = 3 * c.cH0 * c.Fs * r.fs[-1]                 # oxygen removed from the ore (model basis)
    bot_O = r.n[0, -1] + 2 * r.n[1, -1] + r.n[3, -1]
    assert top_O == pytest.approx(bot_O + ore_O + 2 * lime, rel=0.01)


def test_blast_pressure_matches_plant(res_D, res_A):
    assert res_D.p[-1] == pytest.approx(mc.REF_D["p_blast_obs"], rel=0.05)
    assert res_A.p[-1] == pytest.approx(mc.REF_A["p_blast_obs"], rel=0.05)


def test_top_gas_temperature_close_to_muchi(res_D, res_A):
    assert res_D.T[0] == pytest.approx(mc.REF_D["T0_calc"], abs=40)
    assert res_A.T[0] == pytest.approx(mc.REF_A["T0_calc"], abs=40)


def test_coke_rate_closure_and_blast_temperature():
    c = mc.case_D()
    r0, W0, _ = K.coke_rate_closure(c, mc.BASIS_D)
    actual = mc.BASIS_D.W_coke
    assert W0 == pytest.approx(actual, rel=0.08)        # within 8 % of the plant coke rate
    cp = K.predictive_case(c, r0)
    r1, W1, _ = K.coke_rate_closure(replace(cp, Tb=cp.Tb + 100.0), mc.BASIS_D, init=r0)
    assert W1 < W0                                      # hotter blast -> less coke (Yagi & Muchi 1970b, Fig. 6)


def test_grid_convergence():
    c = mc.case_D()
    r1 = K.run(c, nz=131)
    r2 = K.run(c, nz=261, init=r1)
    assert r1.T[0] == pytest.approx(r2.T[0], abs=10)
    assert r1.x[0] == pytest.approx(r2.x[0], abs=0.005)
