"""Train the AI surrogate (Gaussian processes) of the 2D model and test it on runs not used for training.
Data: bfkin/data/ai2d/train*.json and test*.json (tools/make_ai2d.py), plus the stored layered runs of
bfkin/data/repro2d with the standard blast (coke angle 25 deg or equivalent). Output: bfkin/data/surrogate2d.json."""
import glob, json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from bfkin import surrogate as SG

DATA = os.path.join(os.path.dirname(__file__), "..", "bfkin", "data")
load = lambda pat: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(DATA, pat)))]
train = [d for d in load("ai2d/train*.json") if d["conv"]]
test = [d for d in load("ai2d/test*.json") if d["conv"]]
for d in load("repro2d/*_1366.json") + load("repro2d/*_1266.json") + load("repro2d/*_1466.json"):
    if d.get("gas_model") != "layers" or d.get("uniform") or not d["conv"]:
        continue
    # same radial burden as coke 25 deg with an equivalent ore angle (X_c depends on tan(ore) - tan(coke) only)
    d = dict(d)
    d["alpha_ore"] = math.degrees(math.atan(math.tan(math.radians(25.0)) + math.tan(math.radians(d["alpha_ore"]))
                                            - math.tan(math.radians(d["alpha_coke"]))))
    train.append(d)
print(f"training runs {len(train)}, test runs {len(test)}")
model = SG.train(train)
err = SG.evaluate(model, test)
model["test_errors"] = err
model["n_test"] = len(test)
allr = train + test
rng = {}
for k in ("Ttop_mix", "eta", "dP", "cz0", "cz5"):
    v = [SG.scalars(d)[k] for d in allr]
    u = {"Ttop_mix": "°C", "eta": "", "dP": "kPa", "cz0": "m", "cz5": "m"}[k]
    dg = 3 if k == "eta" else 1
    rng[k] = f"{min(v):.{dg}f}–{max(v):.{dg}f} {u}".strip()
model["ranges"] = rng
json.dump(model, open(os.path.join(DATA, "surrogate2d.json"), "w"))
for k in ("Ttop_mix", "eta", "dP", "cz0", "cz5", "field_T", "field_t", "field_fs"):
    print(f"{k:10s} MAE {err[k]['mae']:.4g}  max {err[k]['max']:.4g}  range {rng.get(k, '')}")
