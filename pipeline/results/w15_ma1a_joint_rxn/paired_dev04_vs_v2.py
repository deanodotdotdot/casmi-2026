"""Direct molecule-by-molecule paired bootstrap comparison of `MA-1A-Joint-Rxn` vs shipped `W13-C1 v2 + T07/T08`
on the development-only cube copy (`dev04_cube_dev`, folds 0-4, zero CASMI / zero sealed_1_3 reads)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.results.w15_ma1a_lite import w13c1_blend_hook as H  # noqa: E402


def _paired_boot(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 20261207) -> dict[str, float | int | list[float]]:
    a = np.nan_to_num(a, nan=0.0)
    b = np.nan_to_num(b, nan=0.0)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n": 0, "v2_t07": 0.0, "joint_rxn": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "better": 0, "worse": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "v2_t07": round(float(b.mean()), 4),
        "joint_rxn": round(float(a.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "diff_unrounded": float(diff.mean()),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "better": int((diff > 1e-12).sum()),
        "worse": int((diff < -1e-12).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    cube = args.eval_dir / "dev04_cube_dev"
    s_rxn = pq.read_table(args.eval_dir / "ma1a_dev_scores.parquet", columns=H.SCORE_COLUMNS).to_pandas()
    s_v2 = pq.read_table(args.eval_dir / "v2_t07_dev_scores.parquet", columns=H.SCORE_COLUMNS).to_pandas()

    _, mols, base_df, channels = DC.load_cube(cube)
    # Assert strictly dev-only datasets in dev-only cube copy
    ds_set = set(mols["dataset"].astype(str).unique().tolist())
    assert ds_set <= set(DC.DEV_DATASETS), f"Unexpected dataset in dev cube: {ds_set}"
    base_arr = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)

    ann_keys = H.load_annotated_key_set()
    ev_v2, _ = J._evaluate_arrangement_on_cube(
        mols, base_df, channels, base_arr, tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=H.make_cube_hook(H.build_scores_lookup(s_v2), ann_keys=ann_keys), cube_dir=cube,
    )
    ev_rxn, _ = J._evaluate_arrangement_on_cube(
        mols, base_df, channels, base_arr, tier="dev04",
        modes=("noref", "twins", "nolib"),
        hook=H.make_cube_hook(H.build_scores_lookup(s_rxn), ann_keys=ann_keys), cube_dir=cube,
    )
    m_sub = mols.reset_index(drop=True)
    assert len(ev_rxn) == len(m_sub) == len(ev_v2)
    merged = m_sub.copy()
    for col in ev_rxn.columns:
        merged[f"{col}_rxn"] = ev_rxn[col].to_numpy()
        merged[f"{col}_v2"] = ev_v2[col].to_numpy()

    all_masks = J.build_slice_masks(m_sub, tier="dev04")
    want = ("enveda_0_4", "timsbench", "public_np_0_4", "np_0_4", "gnps_0_4", "dev_0_4", "np_annotated", "dev_pubchem_only")
    slices = {k: all_masks[k] for k in want if k in all_masks}
    report: dict[str, dict[str, object]] = {}
    for mode in ("noref", "twins", "nolib"):
        col_r, col_v = f"rr_{mode}_rxn", f"rr_{mode}_v2"
        report[mode] = {}
        for name, mask in slices.items():
            sub = merged.loc[mask]
            report[mode][name] = _paired_boot(
                sub[col_r].to_numpy(dtype=np.float64),
                sub[col_v].to_numpy(dtype=np.float64),
            )
    payload = {
        "schema_version": "w15_ma1a_paired_dev04_vs_v2/v1",
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "datasets_present": sorted(ds_set),
        "blend": H.SHIPPED,
        "paired_vs_v2_t07": report,
    }
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    for mode in ("noref", "twins", "nolib"):
        print(f"=== {mode} ===", flush=True)
        for name, r in report[mode].items():
            print(f"  {name:15s} (n={r['n']:4d}): v2={r['v2_t07']:.4f} rxn={r['joint_rxn']:.4f} diff={r['diff']:+.4f} {r['ci95']} (+{r['better']}/-{r['worse']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
