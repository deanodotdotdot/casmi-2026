"""Phase 1 diagnostics of the cross-instrument translator, after the judged read (README, "Diagnostics after the
judged read"). They do not change the decision. Folds 0 to 4 through the judge's own kernel; nothing is logged to the
swarm's ledger; no CASMI file.

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I \
      pipeline/results/track1a_crossinst_translator/phase1_diagnostics.py

Writes `phase1_diagnostics.json` beside this file.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.track1a_crossinst_translator import crossinst_cube_hook as H  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "phase1_diagnostics.json"
MODES = ("noref", "twins", "nolib")
SLICES = ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "dev_0_4", "dev_pubchem_only", "enveda_light_le348")
RUNS = {  # name: (baseline run, hook arguments)
    "t1a_identity": (None, {"variant": "identity", "rule": "wave_d_s4_t1a"}),
    "t1a_translated_repeat": ("t1a_identity", {"variant": "translated", "rule": "wave_d_s4_t1a"}),
    "t1a_random_drop": ("t1a_identity", {"variant": "random_drop", "rule": "wave_d_s4_t1a"}),
    "t1a_threshold_0.3": ("t1a_identity", {"variant": "translated", "rule": "wave_d_s4_t1a", "keep_threshold": 0.3}),
    "t1a_threshold_0.2": ("t1a_identity", {"variant": "translated", "rule": "wave_d_s4_t1a", "keep_threshold": 0.2}),
    "v2_identity": (None, {"variant": "identity", "rule": "wave_d_s4_t1a_v2"}),
    "v2_translated": ("v2_identity", {"variant": "translated", "rule": "wave_d_s4_t1a_v2"}),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main() -> None:
    t0 = time.time()
    cdir = DC.resolve_cube_dir(INPUTS / "dev04_cube")
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    _, molecules, base, channels = DC.load_cube(cdir, channels=J.needed_channels_for_spec(spec))
    ds_of = dict(zip(molecules.molecule_id.astype(str), molecules.dataset.astype(str)))
    fold_of = dict(zip(molecules.molecule_id.astype(str), molecules.fold.astype(str)))
    pms, out = {}, {"what": "Phase 1 diagnostics (not used for the decision)", "casmi_files_read": 0, "runs": {}}
    for name, (bname, kw) in RUNS.items():
        H._COUNTS.clear()

        def hook(ds, ctx, kw=kw):
            return H.run(ds, ctx, counts_out=None, **kw)

        pm = J.score_arrangement_on_cube(molecules, base, channels, spec, tier="dev04", modes=MODES, hook=hook, cube_dir=cdir)
        pms[name] = pm
        counts = {k: dict(v) for k, v in H._COUNTS.items()}
        rec = {"hook": kw, "baseline": bname, "hook_counts": counts}
        if bname is not None:
            rep = J.compare_per_molecule(molecules, pms[bname], pm, tier="dev04", modes=MODES)
            verdict, reasons = J.decide_verdict(rep, tier="dev04")
            rec["verdict_by_the_judge_rule"] = verdict
            rec["reasons"] = reasons
            rec["slices"] = {m: {s: {k: rep[m][s][k] for k in ("n", "diff", "ci95", "better", "worse")} for s in SLICES if s in rep[m]} for m in MODES}
            b = pms[bname].set_index("molecule_id")
            v = pm.set_index("molecule_id")
            moved = {}
            for m in ("noref", "twins"):
                d = v[f"rr_{m}"].fillna(0) - b[f"rr_{m}"].reindex(v.index).fillna(0)
                ids = d[d.abs() > 1e-12].index
                moved[m] = [{"molecule_id": i, "dataset": ds_of[i], "fold": fold_of[i],
                             "place_base": None if np.isnan(b.at[i, f"place_{m}"]) else int(b.at[i, f"place_{m}"]),
                             "place_variant": None if np.isnan(v.at[i, f"place_{m}"]) else int(v.at[i, f"place_{m}"])}
                            for i in ids if i in b.index and ds_of.get(i) in ("enveda_natural_products", "timsbench_plant_standards")]
            rec["enveda_and_timsbench_molecules_moved"] = moved
            log(name, verdict, {m: {s: rec["slices"][m][s]["diff"] for s in ("np_0_4", "enveda_0_4", "timsbench", "gnps_0_4")} for m in MODES})
        out["runs"][name] = rec
    # the repeat must equal the judged read
    judged = json.loads((HERE / "judge_cube_dev04.json").read_text())["report"]
    rep = out["runs"]["t1a_translated_repeat"]["slices"]
    out["repeat_equals_judged_read"] = all(abs(rep[m][s]["diff"] - judged[m][s]["diff"]) < 1e-9 and rep[m][s]["better"] == judged[m][s]["better"]
                                           and rep[m][s]["worse"] == judged[m][s]["worse"] for m in MODES for s in SLICES if s in judged[m])
    out["seconds"] = round(time.time() - t0, 1)
    log("repeat equals the judged read:", out["repeat_equals_judged_read"])
    OUT_JSON.write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
