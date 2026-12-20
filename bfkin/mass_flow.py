"""Total mass in and out of the furnace per tonne of hot metal, for the Sankey diagram of the Balances page.

Charge (ore + Mn ore + metal, limestone) and slag: Muchi (1967) Tables 3 and 5, as in muchi_cases.COMP_A/D.
Coke, blast, oil, top gas and dust: the run. The two sides are not forced to match: the difference is shown.
"""
from . import kinetic1d as K

CHARGE = {"A": dict(ore=230.63e3 + 2927.0 + 1456.0, lime=11.226e3, slag=49.0e3, pig=145.8e3),
          "D": dict(ore=195.5e3 + 4376.0, lime=12.7e3, slag=48.8e3, pig=124.3e3)}


def masses(c, r, b, W_coke, W_hm, furnace):
    ch = CHARGE.get(furnace, CHARGE["A"])
    t = W_hm / 1000.0
    nO2, nN2, nH2O = K._blast(c)
    CO, CO2, H2, H2O, N2 = (float(v) for v in r.n[:, 0])
    inn = dict(ore=1000.0 * ch["ore"] / ch["pig"], blast=(nO2 * 31.999 + nN2 * 28.013 + nH2O * 18.015) / t,
               coke=W_coke / t, limestone=1000.0 * ch["lime"] / ch["pig"],
               oil=(c.inj_C * 12.011 + c.inj_H2 * 2.016) / t)
    out = dict(top_gas=(CO * 28.010 + CO2 * 44.010 + H2 * 2.016 + H2O * 18.015 + N2 * 28.013) / t, hot_metal=1000.0,
               slag=1000.0 * ch["slag"] / ch["pig"], dust=float(b.C_dust) * 12.011 / t)
    return dict(inn=inn, out=out)
