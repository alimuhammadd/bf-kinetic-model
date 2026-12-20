"""Store the standard 1D cases (the inputs the pages open with) in bfkin/data/runs1d, so they load at once.
Run from the project folder: python tools/store_runs1d.py  (about 2 min)."""
import os
import sys
from streamlit.testing.v1 import AppTest

os.environ["BF_STORE_RUNS"] = "1"
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "streamlit_app.py")
cases = [(f, s, "Plant") for f in ("A", "D") for s in ("1967", "1970a", "1970b")] + [("A", "1970b", "Productivity"),
                                                                                    ("D", "1970b", "Productivity")]
for f, s, m in cases:
    at = AppTest.from_file(APP, default_timeout=900)
    at.session_state["page"] = "1D run"; at.session_state["f1"] = f; at.session_state["s1"] = s; at.session_state["m1"] = m
    at.run()
    print(f, s, m, "errors:", len(at.exception), flush=True)
for mode in ("plant", "productivity"):
    at = AppTest.from_file(APP, default_timeout=900)
    at.session_state["page"] = "Balances"; at.session_state["balmode"] = mode
    at.run()
    print("Balances", mode, "errors:", len(at.exception), flush=True)
