"""Phase 1, step 2: Stage-1 `FLARE v2 + ens4_AB_ema` pre-filter of the candidates `mmp_edit` v2 adds.

Reads the per-dataset Stage-1 results of `stage1_benchmark.py` (this checkout's
`build/track2_mmp_edit_v2/stage1/<dataset>_stage1.json`). For every molecule, the "added pool" is the
v2 candidates (Mode A + Mode B) whose key is not in the v1 pool of that molecule. The added pool is
scored on CPU with the two Stage-1 scorers that `deep_reach_wide` uses (`ens4_AB_ema` mapped to the
molecule's known z-scale, and `FLARE v2`), ranked with `deep_reach_wide.score_and_select_pool_for_mol`
(`flare_weight 0.55`, `ens4_weight 0.45`), and cut to the top `k` per molecule for several `k`.

For each `k` it reports the Stage-2 pairs `(molecule, candidate)` that would need neural scoring and
the truly disjoint Stage-1 rescues (from `stage1_disjoint_dev04.json`) that survive the cut, beside the
same cut on the generator's own order (no neural pre-filter).

Condition B (`noref`), folds 0-4 only; ZERO reads of CASMI 2022 transfer or CASMI 2017; no GPU.

Run: `SWARM_MAX_CORES=5 nice -n 10 .venv/bin/python -I pipeline/results/track2_mmp_edit_v2/stage1_prefilter.py`
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

DEV04 = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
CACHE = OUT / "track2_mmp_edit_v2" / "stage1"
RES_DIR = Path(__file__).resolve().parent
KS = (1, 2, 3, 4, 6, 8, 12)
SOURCE = "mmp_edit_v2"


def _added_pool(rec: dict, m: str, gen_cap: int | None) -> list[dict]:
    """v2 rows (Mode B first: grounded parents, then Mode A seeds) whose key the v1 pool lacks.

    `gen_cap` keeps the first `gen_cap` rows of each v2 mode in the generator's own order before
    removing v1 keys (`None` keeps all)."""
    k_v1 = {r["key"] for r in rec["v1_a"][m]} | {r["key"] for r in rec["v1_b"][m]}
    out: list[dict] = []
    seen: set[str] = set()
    for mode in ("v2_b", "v2_a"):
        rows = rec[mode][m] if gen_cap is None else rec[mode][m][:gen_cap]
        for r in rows:
            k = r["key"]
            if k in k_v1 or k in seen:
                continue
            seen.add(k)
            out.append(dict(r, mode=mode))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--datasets", nargs="*", default=list(DEV04))
    ap.add_argument("--gen-cap", type=int, default=None, help="per-mode generator cap before the neural pre-filter")
    ap.add_argument("--reuse-scores", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    for ds in args.datasets:
        CBS.enforce_casmi_lock(dataset=ds)

    disjoint = json.loads((RES_DIR / "stage1_disjoint_dev04.json").read_text(encoding="utf-8"))
    rescue_mols = {(r["dataset"], r["molecule_id"]) for r in disjoint["rescues"]}

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(DEV04, base=base)
    cfg = DRW.WideStage1Config()

    per_ds: dict[str, Any] = {}
    all_selected: list[dict] = []
    for ds in args.datasets:
        t_ds = time.time()
        rec = json.loads((CACHE / f"{ds}_stage1.json").read_text(encoding="utf-8"))
        mids = rec["mids"]
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        kmols = list(known["mols"])
        kset = set(kmols)
        # A molecule absent from the known set has no known z-scale for ens4: it is not scored and gets no pairs.
        missing = [m for m in mids if m not in kset]
        missing_pool = {m: len(_added_pool(rec, m, args.gen_cap)) for m in missing}
        mids = [m for m in mids if m in kset]
        pools = {m: _added_pool(rec, m, args.gen_cap) for m in mids}
        pairs = [(m, str(r["smiles"])) for m in mids for r in pools[m]]

        score_p = CACHE / f"{ds}_prefilter_scores{'' if args.gen_cap is None else f'_g{args.gen_cap}'}.parquet"
        ens4: dict[tuple[str, str], float] = {}
        fl2: dict[tuple[str, str], float] = {}
        st_e: dict[str, Any] = {}
        st_f: dict[str, Any] = {}
        if args.reuse_scores and score_p.is_file():
            t = pq.read_table(score_p).to_pydict()
            for m, s, e, f in zip(t["molecule_id"], t["smiles"], t["ens4_z"], t["flare_v2"]):
                ens4[(m, s)] = e
                fl2[(m, s)] = f
        else:
            spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            spec_rk = read_spectra(spectra_path, kmols, ranker_columns=True)
            # fingerprint workers run beside torch inference: keep workers + threads <= --processes
            st_e = DRW.score_pairs_ens4(kmols, pairs, spectra_path, known["rk_stats"], ens4,
                                        processes=max(1, args.processes - 2), threads=2, spec_rk=spec_rk)
            print(f"[{ds}] ens4: {st_e}", flush=True)
            st_f = DRW.score_pairs_flare2(kmols, pairs, spectra_path, fl2, processes=max(1, args.processes // 2), spec_rk=spec_rk)
            print(f"[{ds}] flare2: {st_f}", flush=True)
            uniq = list(dict.fromkeys(pairs))
            DC._atomic_write_parquet(score_p, pd.DataFrame({
                "molecule_id": [m for m, _ in uniq],
                "smiles": [s for _, s in uniq],
                "ens4_z": [float(ens4.get(p, float("nan"))) for p in uniq],
                "flare_v2": [float(fl2.get(p, float("nan"))) for p in uniq],
            }))

        n = len(mids)
        n_added = sum(len(v) for v in pools.values())
        res_k: dict[str, Any] = {}
        ans_rank: dict[str, int | None] = {}
        for k in KS:
            sel_pairs = 0
            kept_neural = 0
            kept_order = 0
            ans_kept_neural = 0
            ans_in_pool = 0
            for m in mids:
                rows = pools[m]
                if not rows:
                    continue
                tk = set(truth[m])
                e_map = {str(r["smiles"]): ens4.get((m, str(r["smiles"])), float("nan")) for r in rows}
                f_map = {str(r["smiles"]): fl2.get((m, str(r["smiles"])), float("nan")) for r in rows}
                sel = DRW.score_and_select_pool_for_mol(
                    rows, source=SOURCE, cap=k, ens4_scores=e_map, flare2_scores=f_map, cfg=cfg, buffer_extra=0,
                )
                sel_pairs += len(sel)
                has_ans = any(r["key"] in tk for r in rows)
                ans_in_pool += int(has_ans)
                hit_n = any(r["key"] in tk for r in sel)
                ans_kept_neural += int(hit_n)
                if (ds, m) in rescue_mols:
                    kept_neural += int(hit_n)
                    kept_order += int(any(r["key"] in tk for r in rows[:k]))
                if k == max(KS):
                    full = DRW.score_and_select_pool_for_mol(
                        rows, source=SOURCE, cap=len(rows), ens4_scores=e_map, flare2_scores=f_map, cfg=cfg, buffer_extra=0,
                    )
                    pos = next((i for i, r in enumerate(full, 1) if r["key"] in tk), None)
                    if (ds, m) in rescue_mols:
                        ans_rank[m] = pos
                    if k == max(KS):
                        for i, r in enumerate(full[:8], 1):
                            all_selected.append({"dataset": ds, "molecule_id": m, "pf_rank": i, "key": r["key"], "smiles": r["smiles"],
                                                 "mmp_type": r.get("mmp_type"), "mode": r.get("mode"),
                                                 "stage1_pf_score": r.get("stage1_pf_score"), "is_answer": r["key"] in tk})
            res_k[str(k)] = {
                "stage2_pairs": sel_pairs,
                "pairs_per_mol": round(sel_pairs / max(1, n), 3),
                "disjoint_rescues_kept_neural": kept_neural,
                "disjoint_rescues_kept_generator_order": kept_order,
                "answers_kept_neural_any": ans_kept_neural,
            }
        n_resc = sum(1 for d, _m in rescue_mols if d == ds)
        per_ds[ds] = {
            "n_mols": n,
            "mols_not_in_known_set": missing_pool,
            "added_pool_pairs": n_added,
            "added_pool_per_mol": round(n_added / max(1, n), 2),
            "answers_in_added_pool": sum(1 for m in mids if any(r["key"] in set(truth[m]) for r in pools[m])),
            "disjoint_rescues": n_resc,
            "rescue_answer_prefilter_rank": ans_rank,
            "by_k": res_k,
            "ens4_scoring": st_e,
            "flare2_scoring": st_f,
            "seconds": round(time.time() - t_ds, 1),
        }
        print(f"[{ds}] {json.dumps({k: v for k, v in per_ds[ds].items() if k != 'rescue_answer_prefilter_rank'})}", flush=True)

    tot: dict[str, Any] = {}
    for k in KS:
        tot[str(k)] = {
            "stage2_pairs_all_dev04": sum(per_ds[d]["by_k"][str(k)]["stage2_pairs"] for d in per_ds),
            "stage2_pairs_np": sum(per_ds[d]["by_k"][str(k)]["stage2_pairs"] for d in per_ds if d != "gnps_timstof_stress"),
            "disjoint_kept_np_neural": sum(per_ds[d]["by_k"][str(k)]["disjoint_rescues_kept_neural"] for d in per_ds if d != "gnps_timstof_stress"),
            "disjoint_kept_np_order": sum(per_ds[d]["by_k"][str(k)]["disjoint_rescues_kept_generator_order"] for d in per_ds if d != "gnps_timstof_stress"),
            "disjoint_kept_all_neural": sum(per_ds[d]["by_k"][str(k)]["disjoint_rescues_kept_neural"] for d in per_ds),
        }
    report = {
        "stage": "Stage-1 FLARE v2 + ens4 pre-filter of the mmp_edit v2 added pool (Condition B, noref)",
        "folds": ["0", "1", "2", "3", "4"],
        "gen_cap": args.gen_cap,
        "wide_cfg": {"flare_weight": cfg.flare_weight, "ens4_weight": cfg.ens4_weight, "use_flare_v2": cfg.use_flare_v2},
        "casmi_files_read": 0,
        "datasets": per_ds,
        "totals_by_k": tot,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out = RES_DIR / ("stage1_prefilter_dev04.json" if args.gen_cap is None else f"stage1_prefilter_dev04_g{args.gen_cap}.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sel_p = OUT / "track2_mmp_edit_v2" / "stage1" / "prefilter_top8.parquet"
    if all_selected:
        DC._atomic_write_parquet(sel_p, pd.DataFrame(all_selected))
    print(json.dumps(tot, indent=2), flush=True)
    print(f"Wrote {out} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
