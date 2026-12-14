"""
AI surrogate of the 2D model: Gaussian-process regression trained on runs of the 2D model.

Inputs (4): apparent angle of repose of the ore layer alpha_ore (deg, coke 25 deg; sets the radial burden
distribution), blast temperature Tb (K), blast volume Fb (Nm3/min), oxygen enrichment x_O2 (-).
Outputs: scalar results (mixed top gas temperature and eta_CO, pressure drop, top gas temperature, eta_CO and top of
the cohesive zone of each ring) and the full 2D fields of gas temperature, solid temperature and reduction degree
(6 rings x 81 levels), the fields through a principal-component (PCA) basis.

Model: one GP per output (or per principal component), zero mean on standardised data, squared-exponential kernel
with one length scale per input (ARD) plus a noise term; hyperparameters by maximising the log marginal
likelihood (L-BFGS, several starts). Prediction = k(x, X) alpha. Plain NumPy/SciPy, so the same JSON file is used by
the desktop program and by the web page (JavaScript re-implementation of predict()).

The surrogate is only valid inside the training box; it reproduces the 2D model, not the plant.
"""
import json
import numpy as np
from scipy.optimize import minimize

INPUTS = [("alpha_ore", "Ore angle of repose (deg)", 21.5, 33.0), ("Tb", "Blast temperature (K)", 1266.0, 1466.0),
          ("Fb", "Blast volume (Nm³/min)", 2500.0, 3400.0), ("o2", "O₂ enrichment (–)", 0.0, 0.04)]
FIELDS = ("T", "t", "fs", "co")


def _x(d):
    return np.array([d["alpha_ore"], d["Tb"], d["Fb"], d["o2"]], float)


def scalars(d):
    cz = np.asarray(d["cz"], float)[:, 0]
    out = {"Ttop_mix": d["Ttop_mix"], "eta": d["eta"], "dP": d["dP"] * 9.80665 / 1000}
    for j, v in enumerate(d["Ttop"]):
        out[f"Ttop{j}"] = v
    for j, v in enumerate(d["eta_ring"]):
        out[f"eta{j}"] = v
    for j, v in enumerate(cz):
        out[f"cz{j}"] = v
    return out


def _kern(A, B, ls, sf2):
    D = (A[:, None, :] - B[None, :, :]) / ls
    return sf2 * np.exp(-0.5 * (D ** 2).sum(-1))


def _nll(th, X, y):
    ls, sf2, sn2 = np.exp(th[:4]), np.exp(th[4]), np.exp(th[5]) + 1e-8
    K = _kern(X, X, ls, sf2) + sn2 * np.eye(len(X))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10
    a = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return 0.5 * y @ a + np.log(np.diag(L)).sum()


def fit_gp(X, y, starts=6, seed=0):
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        th0 = np.concatenate([np.log(rng.uniform(0.2, 1.5, 4)), [np.log(rng.uniform(0.5, 2))], [np.log(1e-3)]])
        r = minimize(_nll, th0, args=(X, y), method="L-BFGS-B",
                     bounds=[(-3, 3)] * 4 + [(-4, 3), (-14, 0)])
        if best is None or r.fun < best.fun:
            best = r
    th = best.x
    ls, sf2, sn2 = np.exp(th[:4]), np.exp(th[4]), np.exp(th[5]) + 1e-8
    K = _kern(X, X, ls, sf2) + sn2 * np.eye(len(X))
    alpha = np.linalg.solve(K, y)
    return dict(ls=ls.tolist(), sf2=float(sf2), sn2=float(sn2), alpha=alpha.tolist())


class Surrogate:
    def __init__(self, model):
        self.m = model
        self.X = np.asarray(model["X"])
        self.lo = np.array([i[2] for i in INPUTS]); self.hi = np.array([i[3] for i in INPUTS])

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path)))

    def _norm(self, x):
        return (np.atleast_2d(x) - self.lo) / (self.hi - self.lo)

    def _pred(self, gp, xn):
        return _kern(xn, self.X, np.asarray(gp["ls"]), gp["sf2"]) @ np.asarray(gp["alpha"])

    def predict(self, x):
        """x = (alpha_ore, Tb, Fb, o2). Returns dict of scalars and fields (n_r, nz)."""
        xn = self._norm(x)
        out = {}
        for k, gp in self.m["scalars"].items():
            out[k] = float(self._pred(gp, xn)[0] * gp["std"] + gp["mean"])
        for f in FIELDS:
            P = self.m["fields"][f]
            c = np.array([self._pred(gp, xn)[0] * gp["std"] + gp["mean"] for gp in P["gps"]])
            v = np.asarray(P["mean"]) + c @ np.asarray(P["basis"])
            out[f] = v.reshape(P["shape"])
        return out


def train(runs, n_comp_max=12, var_keep=0.999, verbose=True):
    """runs: list of to_dict() outputs with gas_model 'layers' and the 4 inputs. Returns the model dict."""
    lo = np.array([i[2] for i in INPUTS]); hi = np.array([i[3] for i in INPUTS])
    X = (np.array([_x(d) for d in runs]) - lo) / (hi - lo)
    model = dict(inputs=INPUTS, X=X.tolist(), scalars={}, fields={}, n_train=len(runs))
    S = [scalars(d) for d in runs]
    for k in S[0]:
        y = np.array([s[k] for s in S], float)
        m, sd = float(y.mean()), float(y.std() or 1.0)
        gp = fit_gp(X, (y - m) / sd)
        gp.update(mean=m, std=sd)
        model["scalars"][k] = gp
    for f in FIELDS:
        Y = np.array([np.asarray(d[f], float).ravel() for d in runs])
        mu = Y.mean(axis=0)
        U, s, Vt = np.linalg.svd(Y - mu, full_matrices=False)
        frac = np.cumsum(s ** 2) / np.sum(s ** 2)
        nc = int(min(n_comp_max, np.searchsorted(frac, var_keep) + 1))
        C = (Y - mu) @ Vt[:nc].T
        gps = []
        for i in range(nc):
            y = C[:, i]
            m, sd = float(y.mean()), float(y.std() or 1.0)
            gp = fit_gp(X, (y - m) / sd)
            gp.update(mean=m, std=sd)
            gps.append(gp)
        model["fields"][f] = dict(mean=mu.tolist(), basis=Vt[:nc].tolist(), gps=gps,
                                  shape=list(np.asarray(runs[0][f]).shape), var_kept=float(frac[nc - 1]))
        if verbose:
            print(f"field {f}: {nc} components, {100 * frac[nc - 1]:.2f} % of the variance")
    return model


def evaluate(model, runs):
    """Errors of the surrogate on runs not used for training: mean absolute and maximum error per output."""
    s = Surrogate(model)
    err = {}
    for d in runs:
        p = s.predict(_x(d))
        for k, v in scalars(d).items():
            err.setdefault(k, []).append(p[k] - v)
        for f in FIELDS:
            err.setdefault("field_" + f, []).append(np.abs(p[f] - np.asarray(d[f], float)).mean())
    return {k: dict(mae=float(np.mean(np.abs(v))), max=float(np.max(np.abs(v)))) for k, v in err.items()}
