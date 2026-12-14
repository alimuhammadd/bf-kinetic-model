"""Tests of the three stages (Muchi 1967, Yagi & Muchi 1970a, 1970b), productivity mode and the sub-models."""
import numpy as np
import pytest

from bfkin import stages as S, kinetic1d as K, muchi_cases as mc, silicon as SI, paper_data as PD


def test_stage_options():
    c67, c70a, c70b = (S.configure("A", s) for s in ("1967", "1970a", "1970b"))
    assert not c67.silica_reduction and c67.shift_kinetics == "equilibrium" and c67.cs_model == "linear"
    assert not c67.pressure_effect and c67.d_ore == 0.0 and c67.k1_A == 0.0
    assert c70a.silica_reduction and c70a.shift_kinetics == "yagi1970" and c70a.cs_model == "components"
    assert c70a.p_top == pytest.approx(2.033e4) and not c70a.pressure_effect
    assert c70b.pressure_effect and c70b.d_ore == pytest.approx(19.35e-3)
    assert (c70b.k1_A, c70b.k1_E) == (6.3586, 6877.8) and (c70b.k2_A, c70b.k2_E) == (2.99e13, 80000.0)
    d70a = S.configure("D", "1970a")
    assert d70a.shift_kinetics == "equilibrium"           # furnace D: shift at equilibrium in 1970a
    assert d70a.p_top == pytest.approx(mc.case_D().p_top)


def test_component_specific_heat_range():
    c = S.configure("A", "1970a")
    t = np.linspace(300.0, 1900.0, 50)
    fs = np.clip((t - 400.0) / 1300.0, 0, 1)
    fl = np.clip((t - 1000.0) / 200.0, 0, 1)
    mw = 0.5 * (1 + np.tanh((t - 1673.0) / 15.0))
    cs = K.cs_components(c, t, fs, fl, 0.1 * fs, mw)
    assert np.all((cs > 0.15) & (cs < 0.40))               # kcal/(kg K)
    # Eqs. (18)-(38): carbon at 500 degC
    cp = K._cp_species(np.array([500.0]))
    assert cp["C"][0] == pytest.approx(0.1716 + 0.344e-3 * 500 - 0.1633e-6 * 500 ** 2, rel=1e-6)


def test_shift_rate_printed_form():
    c = S.configure("A", "1970a")
    T, x, y, w, v, p = 1200.0, 0.3, 0.1, 0.03, 0.01, 2.5e4
    PT = p / T
    fw = 7.295e11 * np.exp(-67300 / (1.987 * T)) * x ** 0.5 * v * PT ** 1.5 * c.eps / np.sqrt(1 + 14.158 * w * PT)
    bw = 1.386e10 * np.exp(-57000 / (1.987 * T)) * y * w ** 0.5 * PT ** 1.5 * c.eps / (1 + 4.247 * x * PT)
    assert K.shift_rate(c, np.array([T]), x, y, w, v, p)[0] == pytest.approx(fw - bw, rel=1e-9)


def test_silicon_increases_with_melt_temperature():
    c = S.configure("A", "1970a")
    out = [SI.silicon_profile(c, 158.6e3, 53.3e3, 0.335, t1)[3][-1] for t1 in (1822.0, 1872.0, 1922.0)]
    assert out[0] < out[1] < out[2]
    paper = [PD.FIG1_1970A[t]["Si"] for t in (1822.0, 1872.0, 1922.0)]
    # same relative increase as the paper within 10 %
    assert out[2] / out[0] == pytest.approx(paper[2] / paper[0], rel=0.10)


@pytest.mark.parametrize("fur,st", [("A", "1970a"), ("D", "1970b")])
def test_stages_converge(fur, st):
    r = K.run(S.configure(fur, st))
    assert r.converged
    assert 480 < r.T[0] < 700 and r.fs[-1] > 0.97
    if st == "1970a":
        assert np.all(r.R["R8"] >= 0) and r.R["R8"][-1] > 0     # silica reduced in the melt


def test_productivity_1970b_A():
    o = S.productivity(S.configure("A", "1970b"), mc.BASIS_A)
    assert o["converged"]
    assert o["result"].fs[-1] == pytest.approx(0.99, abs=1e-3)
    # paper (1970b, standard operation): W_p about 155-157 t/h, C_r about 430-435 kg C/t
    assert 140 < o["Wp"] < 170
    assert 400 < o["Cr"] < 460


def test_prereduction_and_wall_helpers():
    c = S.configure("A", "1970b")
    c2 = S.set_prereduction(c, 0.4)
    assert c2.fs0 == 0.4 and c2.rho_b0 < c.rho_b0
    c3 = S.set_wall_factor(c, 0.0)
    assert c3.Q_wall_stack == 0.0
    c4 = S.set_wall_factor(c, 1.0)
    assert c4.Q_wall_stack == pytest.approx((400 * 10.0 + 1000 * 9.0 + 100) * 1e3)
    c5 = S.set_steam_with_flame_temperature(c, 1416.0)
    assert c5.humidity == pytest.approx(23.2 + 0.124 * 50)
