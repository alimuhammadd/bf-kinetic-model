"""Compute the stored results of the 'Reproduction' tab (bfkin/data/repro/*.json).

    python tools/make_repro.py all            # everything (about 1 hour on 2 cores)
    python tools/make_repro.py y70a_T2 stages # selected items
"""
import json
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
from bfkin import reproduction as RP  # noqa: E402


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


def main(keys):
    os.makedirs(RP.REPRO_DIR, exist_ok=True)
    if keys == ["all"]:
        keys = ["y70a_T2", "y70a_F1", "stages"] + RP.STUDY_KEYS
    for k in keys:
        print("computing", k, flush=True)
        out = RP.compute_item(k)
        with open(os.path.join(RP.REPRO_DIR, k + ".json"), "w") as f:
            json.dump(_clean(out), f, indent=1)
        print("  saved", k, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
