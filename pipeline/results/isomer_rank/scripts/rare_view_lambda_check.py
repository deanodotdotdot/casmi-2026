"""Information: the written set with lambda held at the vendor set's 0.0143, on the development views (fast read)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rare_view as R
import analogue_variants_read as AVR
h = R.Harness(4)
R.register("rare-view set", R.RARE_SET)
a = h.rr(R.cfg_of("rare-view set"), fast=True)
c = R.cfg_of("rare-view set"); assert c.lam == -0.02, c.lam; c.lam = 0.0143
b = h.rr(c, fast=True)
v = h.rr(R.cfg_of("vendor set"), fast=True)
out = {}
for col in ("plain_noref", "T1_noref", "mixT1_noref", "plain_twins", "mixT1_twins"):
    d = (b[col] - a[col]).to_numpy(); lo, hi = AVR.boot(d)
    d2 = (a[col] - v[col]).to_numpy(); lo2, hi2 = AVR.boot(d2)
    out[col] = {"lambda 0.0143 minus -0.02": [round(float(d.mean()), 4), round(lo, 4), round(hi, 4), int((d != 0).sum())],
                "written set minus vendor set (in sample)": [round(float(d2.mean()), 4), round(lo2, 4), round(hi2, 4)]}
print(json.dumps(out, indent=1))
json.dump(out, open("build/rare_view/lambda_check.json", "w"), indent=1)
