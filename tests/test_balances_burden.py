"""Overall balances (balances.py) and the ferrous-burden mix (burden.py)."""
import numpy as np
import pytest

from bfkin import kinetic1d as K, stages as S, balances as BAL, burden as BU


@pytest.fixture(scope="module")
def plant_A():
    c = S.use_flame_temperature(S.configure("A", "1970b"), "A")
    b = S.basis("A")
    return c, b, K.run(c)


def test_element_balances_close(plant_A):
    c, b, r = plant_A
    bal = BAL.all_balances(c, r, b, b.W_coke, b.W_hm, "A")
    assert abs(bal["O"]["gap_pct"]) < 0.5          # oxygen closes
    assert abs(bal["H"]["gap_pct"]) < 1e-6         # hydrogen exactly (no H in the solids)
    assert abs(bal["Fe"]["gap_pct"]) < 0.5         # Table 1 charge and hot metal agree
    assert 0 < bal["C"]["gap_pct"] < 10            # plant coke rate > what the model gasifies
    h = bal["heat"]
    assert 0 < h["supply_total"] - h["demand_total"] < 0.05 * h["supply_total"]   # remainder: hearth losses


def test_furnace_A_mix_gives_back_furnace_A(plant_A):
    c, _, _ = plant_A
    n, info = BU.apply(c, BU.FURNACE_A)
    for k in ("Fs", "X_coke", "X_lime", "cH0", "cL0", "rho_b0", "Ws", "dp", "d_ore", "N_ore", "L_fusion"):
        assert getattr(n, k) == pytest.approx(getattr(c, k), rel=1e-9), k
    assert n.T_melt == c.T_melt


def test_mix_directions(plant_A):
    c, _, _ = plant_A
    pel, _ = BU.apply(c, dict(sinter=40, pellet=50, lump=10))
    sin, _ = BU.apply(c, dict(sinter=90, pellet=5, lump=5))
    assert pel.d_ore < c.d_ore                      # pellets are smaller
    assert pel.Ws > c.Ws                             # acid pellets need limestone -> more slag
    p3, info = BU.apply(c, dict(sinter=70, pellet=20, lump=10), level3=True)
    assert info["T_soft"] < 1473.15 and info["T_melt"] > 1673.15
    assert p3.T_melt == pytest.approx(info["T_melt"])


def test_level2_off_is_unchanged_and_on_converges():
    from bfkin import burden as BU, muchi_cases as MC
    base = MC.case_A()
    c0, _ = BU.apply(base, dict(BU.FURNACE_A), False, False)
    assert c0.ore_mix == ()
    c2, _ = BU.apply(base, {"sinter": 70, "pellet": 20, "lump": 10}, False, True)
    assert len(c2.ore_mix) == 3


def test_particle_order_matches_heikkila():
    from bfkin import particle as PT
    f = lambda k, T: float(PT.curve(k, T, [100])[-1])
    # lump slowest everywhere, sinter fastest at 900 C (Heikkila Fig. 3)
    for T in (700, 800, 900):
        assert min(f("pellet", T), f("sinter", T)) > f("lump", T)
    assert f("sinter", 900) > f("pellet", 900)


def test_3d_overview_builds():
    import json, os
    import anim3d as A3
    from bfkin import kinetic2d as K2
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = json.load(open(os.path.join(here, "bfkin", "data", "repro2d", "kuwabara_1366.json")))
    f = K2.stored_fine("kuwabara", 1366)
    P = A3.payload(d, f)
    assert len(P["co"]) == len(d["co"]) * len(d["co"][0])
    h = A3.html(P, "", {})
    assert "THREE.WebGLRenderer" in h and "OrbitControls" in h


def test_explain_panels_build_from_stored_runs():
    import explain as EX
    from bfkin import kinetic2d as K2
    import json, os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = json.load(open(os.path.join(here, "bfkin", "data", "repro2d", "kuwabara_1366.json")))
    f = K2.stored_fine("kuwabara", 1366)
    T = lambda _s, **kw: _s.format(**kw) if kw else _s
    for h in (EX.overview(T, d), EX.furnace2d(T, d, "x"), EX.gasflow(T, d, f), EX.equations(T)):
        assert "How to read this page" in h and "{" not in h.replace("{margin", "").split("</style>")[1]
    r = EX.gas_ratio(f)
    assert r["cz"] > r["shaft"] > 1.0          # gas favours coke more once the ore has softened
