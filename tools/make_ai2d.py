"""Runs of the 2D model for the AI surrogate: 40 Latin-hypercube training points and 10 random test points in the
box of surrogate.INPUTS (seed fixed). About 2.5 minutes per run; already computed points are skipped."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from bfkin import kinetic2d as K2, surrogate as SG

OUT = os.path.join(os.path.dirname(__file__), "..", "bfkin", "data", "ai2d")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261211)
lo = np.array([i[2] for i in SG.INPUTS]); hi = np.array([i[3] for i in SG.INPUTS])
u = (np.argsort(rng.random((4, 40)), axis=1).T + rng.random((40, 4))) / 40
X = np.vstack([lo + u * (hi - lo), lo + rng.random((10, 4)) * (hi - lo)])
part, nparts = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
for i, x in enumerate(X):
    if i % nparts != part:
        continue
    name = f"{'train' if i < 40 else 'test'}{i:02d}"
    fn = os.path.join(OUT, name + ".json")
    if os.path.exists(fn):
        continue
    t0 = time.time()
    r2, r1 = K2.run_case("kuwabara", float(x[1]), alpha_ore=float(x[0]), Fb=float(x[2]), o2=float(x[3]))
    json.dump(K2.to_dict(r2, r1, "ai", float(x[1])), open(fn, "w"))
    print(name, "converged", r2.converged, f"{time.time() - t0:.0f} s", flush=True)
