"""Run official `judge.py lao` and `judge.py dirs` for Idea #38's best grounded Pickaxe
isolated fallback (`fb_t50_mc035_sim2_p12_sp05`) vs `reach_v3_p12` on `dev04` (0 CU, 0 CASMI)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import OUT

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_idea38_pickaxe_grounded as E38

RES_DIR = Path(__file__).resolve().parent
WORK_OUT = OUT / "track2_w8b_grounded_fb" / "idea38_judge"
PYTHON = str(ROOT / ".venv" / "bin" / "python")


def _write_ranked_dirs(
    st, mode: str, live_items, px_items, pA_l, pB_l, pA_p, pB_p,
    live_policy, fb_filter_fn, fb_prob_thr: float, fb_min_sp_diff: float,
    tag: str,
) -> tuple[dict[str, Path], dict[str, Path]]:
    dirs_A: dict[str, Path] = {}
    dirs_B: dict[str, Path] = {}
    by_ds_A: dict[str, list[dict]] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list[dict]] = {ds: [] for ds in DC.DEV_DATASETS}

    for itl, itp, al, bl, ap, bp in zip(live_items, px_items, pA_l, pB_l, pA_p, pB_p):
        if fb_filter_fn is None:
            mA = LIR.admit_specialist_candidates(itl["rows_A"], itl["novA"], al, live_policy, top_k=E38.CUT)
            mB = LIR.admit_specialist_candidates(itl["rows_B"], itl["novB"], bl, live_policy, top_k=E38.CUT)
        else:
            mA = E38.admit_with_isolated_fallback(
                itl["rows_A"], itl["novA"], al, itp["novA"], ap, live_policy,
                fb_filter_fn, fb_prob_thr, fb_min_sp_diff,
            )
            mB = E38.admit_with_isolated_fallback(
                itl["rows_B"], itl["novB"], bl, itp["novB"], bp, live_policy,
                fb_filter_fn, fb_prob_thr, fb_min_sp_diff,
            )
        ds = itl["dataset"]
        mid = itl["molecule_id"]
        for r in mA:
            by_ds_A[ds].append({"molecule_id": mid, "rank": int(r["rank"]), "key": str(r["key"]), "score": float(r.get("score", 0.0)), "is_generated": bool(r.get("is_generated", False))})
        for r in mB:
            by_ds_B[ds].append({"molecule_id": mid, "rank": int(r["rank"]), "key": str(r["key"]), "score": float(r.get("score", 0.0)), "is_generated": bool(r.get("is_generated", False))})

    for ds in DC.DEV_DATASETS:
        mols_df, _ = st["per_ds"][ds]["fb_by_mode"][mode]
        for cond, rows_list, out_map in (("A", by_ds_A[ds], dirs_A), ("B", by_ds_B[ds], dirs_B)):
            d = WORK_OUT / tag / mode / cond / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet")
            rk_df = pd.DataFrame(rows_list) if rows_list else pd.DataFrame(columns=["molecule_id", "rank", "key", "score", "is_generated"])
            pq.write_table(pa.Table.from_pandas(rk_df, preserve_index=False), d / "ranked.parquet")
            out_map[ds] = d
    return dirs_A, dirs_B


def _run_cmd(cmd: list[str]) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] RUN: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main() -> None:
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    st = E38.load_all_static()
    raw_g = json.loads((OUT / "track2_w8b_grounded_fb" / "idea38" / "grounding_cache.json").read_text(encoding="utf-8"))
    grounding = {m: {tuple(k.split("\t")): v for k, v in raw_g[m].items()} for m in E38.MODES}

    POL_P12 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
        tier3_prob=0.70, tier3_margin=None, tier2_prob=0.90, tier2_margin=1.5,
    )
    fb_fn = lambda g: g.get("t50_modcos", 0.0) >= 0.35 and g.get("simile_z", 0.0) >= 2.0

    for mode in E38.MODES:
        live_items, px_items = E38.build_items(st, mode, grounding[mode])
        pA_l, pB_l, pA_p, pB_p = E38.fit_live_oof(live_items, px_items)
        _write_ranked_dirs(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_P12, None, 0.12, 0.5, "reach_v3_p12")
        _write_ranked_dirs(st, mode, live_items, px_items, pA_l, pB_l, pA_p, pB_p, POL_P12, fb_fn, 0.12, 0.5, "pickaxe_grounded_fb")

        cmd_lao = [
            PYTHON, "-I", "pipeline/evaluation/judge.py", "lao",
            "--tier", "dev04", "--mode", mode,
            "--baseline-profile", "wave_d_s4_t1a",
            "--cond-a-dir", str(WORK_OUT / "pickaxe_grounded_fb" / mode / "A"),
            "--cond-b-dir", str(WORK_OUT / "pickaxe_grounded_fb" / mode / "B"),
            "--track", "track2",
            "--out-json", str(RES_DIR / f"judge_lao_idea38_grounded_fb_{mode}_dev04.json"),
        ]
        _run_cmd(cmd_lao)

    cmd_dirs = [
        PYTHON, "-I", "pipeline/evaluation/judge.py", "dirs",
        "--tier", "dev04",
        "--base-noref-dir", str(WORK_OUT / "reach_v3_p12" / "noref" / "A"),
        "--noref-dir", str(WORK_OUT / "pickaxe_grounded_fb" / "noref" / "A"),
        "--base-twins-dir", str(WORK_OUT / "reach_v3_p12" / "twins" / "A"),
        "--twins-dir", str(WORK_OUT / "pickaxe_grounded_fb" / "twins" / "A"),
        "--track", "track2",
        "--out-json", str(RES_DIR / "judge_dirs_idea38_grounded_fb_vs_p12_condA_dev04.json"),
    ]
    _run_cmd(cmd_dirs)


if __name__ == "__main__":
    main()
