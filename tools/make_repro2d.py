"""Recompute the stored 2D runs (bfkin/data/repro2d): 4 burden distributions x 3 blast temperatures, furnace A,
stage 1970b, 6 rings x 81 levels, layer-resolved gas flow. About 2.5 minutes per run."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bfkin import kinetic2d as K2

OUT = os.path.join(os.path.dirname(__file__), "..", "bfkin", "data", "repro2d")
os.makedirs(OUT, exist_ok=True)
for bk in K2.BURDENS:
    for Tb in (1266.0, 1366.0, 1466.0):
        t0 = time.time()
        r2, r1 = K2.run_case(bk, Tb)
        d = K2.to_dict(r2, r1, bk, Tb)
        json.dump(d, open(os.path.join(OUT, f"{bk}_{int(Tb)}.json"), "w"))
        K2.save_fine(r2, os.path.join(OUT, f"{bk}_{int(Tb)}_fine.npz"))
        print(f"{bk} {Tb:.0f} K: converged {d['conv']}, {time.time() - t0:.0f} s", flush=True)
