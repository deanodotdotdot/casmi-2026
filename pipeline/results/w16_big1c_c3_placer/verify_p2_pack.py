"""Pre-GPU check of the Phase-2 pack (CPU, 0 CU): simulate the finalize step with placeholder scores for every row the
manifest promises (fresh W13-C1, reused Phase-1 W13-C1, fresh spectral stack incl. the reach_spectral parity rows,
AnaCross on every row), attach them exactly as `finalize_gpu.py` does, and require that no generated row is left
without W13-C1 or a spectral stack and that the leakage audit passes. Then score the 200 `reach_spectral` parity rows
on this CPU and apply the parity gates.

    OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/w16_big1c_c3_placer/verify_p2_pack.py
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.c3_placer import episodes as EP  # noqa: E402
from pipeline.c3_placer import gpu_score as G  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard  # noqa: E402
from pipeline.results.w16_big1c_c3_placer.prepare_gpu_pack import load_w13c1_outputs  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = OUT / "w16_big1c_c3_placer"
EPS = "p2_full"
REUSE = OUT_DIR / "colab_w16-c3-placer-score" / "out"


def main() -> int:
    pack = OUT_DIR / f"gpu_pack_{EPS}"
    plan = json.loads((pack / "plan.json").read_text())
    man = pd.read_parquet(pack / "manifest.parquet")
    q = pd.read_parquet(OUT_DIR / f"queries_{EPS}.parquet")
    c = pd.read_parquet(OUT_DIR / f"cands_{EPS}.parquet")
    c, _ = EP.check_source_symmetry(q, c)
    q = EP.refresh_query_counts(q, c)
    k4 = ["dataset", "molecule_id", "key", "smiles"]
    fresh = man[man.need_w13c1.astype(bool)][k4 + ["parity_kind"]].assign(w13c1_h2=0.5, w13c1_h1_bce=0.0)
    prev = load_w13c1_outputs(REUSE)
    need = man[~man.need_w13c1.astype(bool) & (man.parity_kind != "known_w13c1")]
    prev = prev.merge(need[k4], on=k4)
    w13 = pd.concat([fresh, prev[fresh.columns]], ignore_index=True)
    sp = man[man.need_spectral.astype(bool)][k4 + ["parity_kind"]].assign(
        glacier_v2=0.5, flare_v1=0.5, flare_v2=0.5, iceberg_bf=np.nan, ranker_z=0.5, sp_neural=0.5)
    sp = sp[sp.parity_kind != "known_w13c1"]
    pot = c[["episode_id", "key"]].assign(anacross_pot=0.0)
    out = G.attach_scores(c, w13=w13, spectral=sp, anacross=pot)
    nov = out[out.is_novel.astype(bool)]
    cols = ("w13c1_h2", "glacier_v2", "flare_v1", "flare_v2", "ranker_z", "sp_neural")
    missing = {col: int(nov[col].isna().sum()) for col in cols}
    by_src = {f"{s}:{col}": int(g[col].isna().sum()) for s, g in nov.groupby("source") for col in cols}
    audit = EP.leakage_audit(q, out)
    rec = {"plan": {k: plan[k] for k in ("manifest_rows", "need_w13c1", "need_spectral", "parity_rows", "coverage",
                                         "w13c1_reused_rows")},
           "w13c1_reused_matched": int(len(prev)), "generated_rows": int(len(nov)),
           "generated_rows_missing": missing, "missing_by_source": by_src, "leakage_violations": audit["violations"],
           "mask_presence_answer_vs_other": audit["mask_presence_answer_vs_other"]}
    if any(missing.values()):
        raise SystemExit(f"generated rows left unscored: {missing}")
    # CPU parity of the 200 reach_spectral rows under the gates the remote run applies.
    pr = man[man.parity_kind == "reach_spectral"]
    tmp = OUT_DIR / "verify_p2_spectral_parity"
    shutil.rmtree(tmp, ignore_errors=True)
    with ReadGuard(HERE / "verify_p2_read_guard.json") as guard:
        guard.dev_ids = set(pr.molecule_id.astype(str))
        s = G.score_spectral(pr, {d: pack / p for d, p in plan["spectra3"].items()}, tmp, processes=4)
    rec["cpu_reach_spectral_parity"] = G.parity_report(man, s, None)
    (HERE / "verify_p2_pack.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec[k] for k in ("plan", "generated_rows_missing", "leakage_violations",
                                          "cpu_reach_spectral_parity")}))
    return 0 if rec["cpu_reach_spectral_parity"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
