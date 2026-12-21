"""Wave 16 Exp 3, task 1 (dev04 part): T27 stacked on clean `w15_ma1a_cv2_0492` and on clean `0.492` (0 CU).

Paired per-molecule MRR@25 differences on `dev04_cube` folds 0-4 (`noref`, `twins`, `nolib`), exact unrounded deltas
and 10,000-rep paired bootstrap 95% intervals. Also re-reads `w30` vs `0492` as a parity check against the w15 record.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.results.w16_clean_t27_t15 import clean_cube_hook as H  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
SLICES = ["enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "dev_pubchem_only", "gnps_0_4", "dev_0_4", "np_annotated"]
MODES = ("noref", "twins", "nolib")


def paired(diff: np.ndarray, seed: int) -> dict[str, Any]:
    diff = np.asarray(diff, dtype=np.float64)
    n = int(diff.size)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": n,
        "delta_exact": float(diff.mean()),
        "delta": round(float(diff.mean()), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def main() -> int:
    t0 = time.time()
    cube = INPUTS / "dev04_cube"
    _, mols, base_df, channels = DC.load_cube(cube)
    keep = mols["dataset"].isin(DC.DEV_DATASETS) & (mols["is_dev04"] == True) & mols["fold"].astype(str).isin(  # noqa: E712
        {"0", "1", "2", "3", "4"}
    )
    mols = mols.loc[keep].reset_index(drop=True)
    mset = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))

    def _rows(df):
        return np.fromiter(
            ((d, m) in mset for d, m in zip(df["dataset"].astype(str), df["molecule_id"].astype(str))), dtype=bool, count=len(df)
        )

    row_keep = _rows(base_df)
    base_df = base_df.loc[row_keep].reset_index(drop=True)
    for k, v in channels.items():
        assert len(v) == len(row_keep) and (v["key"].to_numpy() == channels[k]["key"].to_numpy()).all()
    channels = {k: v.loc[row_keep].reset_index(drop=True) for k, v in channels.items()}
    for k, v in channels.items():
        assert (v["key"].astype(str).to_numpy() == base_df["key"].astype(str).to_numpy()).all(), f"channel {k} misaligned"
    arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    slices = J.build_slice_masks(mols, tier="dev04")
    print(f"[dev04] {len(mols)} molecules, {len(base_df):,} rows", flush=True)

    arms = {"0492": ("0492", False), "0492+T27": ("0492", True), "w30": ("w30", False), "w30+T27": ("w30", True)}
    ev: dict[str, Any] = {}
    t27_stats: dict[str, Any] = {}
    for name, (b, t27) in arms.items():
        H.STATS.update({"sl_rows": 0, "sl_missing": 0, "t27_cands_promoted": 0, "t27_mols_promoted": {}})
        ev[name], _ = J._evaluate_arrangement_on_cube(
            mols, base_df, channels, arr, tier="dev04", modes=MODES, hook=H.make_hook(b, t27), cube_dir=cube
        )
        assert H.STATS["sl_missing"] == 0, f"{name}: {H.STATS['sl_missing']} shortlist rows lack saved scores"
        t27_stats[name] = {
            "sl_rows": H.STATS["sl_rows"],
            "t27_cands_promoted": H.STATS["t27_cands_promoted"],
            "t27_mols_promoted": {k: sorted(v) for k, v in H.STATS["t27_mols_promoted"].items()},
        }
        print(f"[dev04] {name} done ({time.time() - t0:.0f}s) t27_cands={H.STATS['t27_cands_promoted']}", flush=True)

    mid = mols["molecule_id"].astype(str).to_numpy()
    dsn = mols["dataset"].astype(str).to_numpy()

    def rr(name: str, mode: str) -> np.ndarray:
        e = ev[name].set_index(ev[name]["molecule_id"].astype(str))
        return np.nan_to_num(e.loc[mid, f"rr_{mode}"].to_numpy(np.float64), nan=0.0)

    comps = {
        "w30+T27_vs_w30": ("w30+T27", "w30"),
        "0492+T27_vs_0492": ("0492+T27", "0492"),
        "w30_vs_0492 (parity with w15 record)": ("w30", "0492"),
        "w30+T27_vs_0492": ("w30+T27", "0492"),
    }
    out_c: dict[str, Any] = {}
    for cname, (a, b) in comps.items():
        out_c[cname] = {}
        for mode in MODES:
            d = rr(a, mode) - rr(b, mode)
            out_c[cname][mode] = {s: paired(d[slices[s]], 20261207 + i) for i, s in enumerate(SLICES)}
            movers = np.flatnonzero(np.abs(d) > 1e-12)
            out_c[cname][mode]["movers"] = [
                {"dataset": str(dsn[i]), "molecule_id": str(mid[i]), "rr_a": float(rr(a, mode)[i]), "rr_b": float(rr(b, mode)[i])}
                for i in movers
                if dsn[i] in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
            ]
        r = out_c[cname]
        print(
            f"[dev04] {cname:40s} " + " | ".join(
                f"{m}: env={r[m]['enveda_0_4']['delta_exact']:+.6f} tims={r[m]['timsbench']['delta_exact']:+.6f} "
                f"np={r[m]['np_0_4']['delta_exact']:+.6f} pub={r[m]['dev_pubchem_only']['delta_exact']:+.6f} "
                f"dev={r[m]['dev_0_4']['delta_exact']:+.6f} [{r[m]['dev_0_4']['ci_lo']:+.4f},{r[m]['dev_0_4']['ci_hi']:+.4f}]"
                for m in MODES
            ),
            flush=True,
        )
    absolute = {
        n: {m: {s: float(rr(n, m)[slices[s]].mean()) for s in SLICES} for m in MODES} for n in arms
    }
    rep = {
        "schema_version": "w16_clean_t27_dev04/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "cube": str(cube),
        "cv2_scores": str(H.CV2_OOF_PQ),
        "extlib": str(H.EXTLIB_0ISO_PQ),
        "composition": "t1a_v2 library -> shortlist sp swap -> [T27 overlay] -> T1C batch delta networking (production order)",
        "n_molecules": int(len(mols)),
        "modes": list(MODES),
        "absolute_mrr": absolute,
        "t27_stats": t27_stats,
        "comparisons": out_c,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "t27_dev04.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"wrote t27_dev04.json in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
