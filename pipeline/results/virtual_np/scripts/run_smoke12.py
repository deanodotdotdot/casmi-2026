"""Live end-to-end test.parquet `--commit-smoke-n 12` verification for Virtual NPs + Wave 3 stack.

Runs the real production `pipeline/submission.py` on 12 stratified molecules from
`/home/dean/mass-spec/data/competition/test.parquet` using `notebook.select_smoke_molecules(..., 12)`,
verifies `submission.check(..., parse=True)`, 0 fallbacks, 0 NaNs, 0 unsimulable SMILES, exact stage
timings, and Kaggle 2x T4 400-molecule runtime projection.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import submission  # noqa: E402
from pipeline.flare.graph_data import check_simulable_smiles  # noqa: E402
from pipeline.formula_to_isomer import structures, virtual_np as vnp  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

TEST_PARQUET = Path("/home/dean/mass-spec/data/competition/test.parquet")
E180_KEYS = Path("/home/dean/mass-spec-exp-wave2-listnet/build/wave2_listnet/e180_only_keys.npy")
WEIGHT_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SMOKE_OUT = OUT / "virtual_np" / "smoke12_out"
SMOKE_JSON = ROOT / "pipeline" / "results" / "virtual_np" / "smoke12_verification.json"


def main() -> None:
    nb_spec = importlib.util.spec_from_file_location("vnp_nb_smoke", ROOT / "pipeline" / "deploy" / "notebook.py")
    nb = importlib.util.module_from_spec(nb_spec)
    nb_spec.loader.exec_module(nb)

    t0 = time.time()
    selected, all_mols = nb.select_smoke_molecules(TEST_PARQUET, 12)
    smoke_pq = SMOKE_OUT / "smoke_test_12.parquet"
    nb.write_smoke_parquet(TEST_PARQUET, selected, smoke_pq)

    run_dir = SMOKE_OUT / "run"
    g_cache = OUT / "virtual_np" / "glacier_cache"
    n_procs = min(16, os.cpu_count() or 1)

    csv_path = submission.run(
        smoke_pq,
        run_dir,
        index=INPUTS / "formula_to_isomer" / "index",
        reference=INPUTS / "isomer_rank" / "reference",
        weights=WEIGHT_SET,
        ranker=INPUTS / "isomer_rank" / "ranker",
        obtainable=INPUTS / "isomer_rank" / "coconut_obtainable.parquet",
        processes=n_procs,
        parse_guesses=True,
        glacier_pos_checkpoint=INPUTS / "glacier" / "s3_arm3.pt",
        glacier_pos_instrument="timsTOF",
        glacier_pos_cache=g_cache / "pos_s3_arm3",
        glacier_neg_checkpoint=INPUTS / "glacier" / "s2_neg.pt",
        glacier_neg_instrument="timsTOF",
        glacier_neg_mode="adduct_energy",
        glacier_neg_cache=g_cache / "neg_s2_neg",
        glacier_energy_match=True,
        glacier_null_energy="merge204060",
        glacier_metric="hybrid",
        glacier_metric_scope="all",
        library_mode="continuous",
        library_metric="entropy",
        library_min_matched=3,
        lib_weight=15.0,
        lib_floor=0.75,
        multi_adduct_bonus=0.0,
        e180_exclude_keys=E180_KEYS if E180_KEYS.is_file() else None,
        flare_checkpoint=INPUTS / "flare" / "flare_v1_last.pt",
        flare_weight=0.50,
        flare_scale=1.7380,
        flare_renorm=1.1110,
        flare_mode="combined",
        virtual_np=True,
    )

    # Full submission verification + padding check
    sub_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    submission.check(sub_df, smoke_pq, parse=True)
    padded = nb.pad_smoke_submission(csv_path, all_mols, fallback=submission.FALLBACK, expected_selected=selected)
    submission.check(padded, TEST_PARQUET, parse=True)

    # Inspect ranked.parquet & stage records for 0 fallbacks, 0 NaNs, 0 unsimulable SMILES
    ranked = pq.read_table(run_dir / "isomer_rank" / "ranked.parquet").to_pandas()
    mols_df = pq.read_table(run_dir / "isomer_rank" / "molecules.parquet").to_pandas()
    recs = {
        st: json.loads((run_dir / st / "record.json").read_text())
        for st in ("spectra", "formula", "formula_rank", "formula_to_isomer", "isomer_rank")
    }
    n_fallbacks = int((mols_df["status"] != "ranked").sum())
    n_nan_scores = int((~np.isfinite(ranked["score"].to_numpy(np.float64))).sum())
    virt_rows = ranked[ranked["source"] == "virtual_np"]
    virt_top25 = virt_rows[virt_rows["rank"] <= 25]
    all_guess_smis = sorted({s for cell in sub_df["smiles"] for s in cell.split(";")})
    v_smis_all = sorted(set(virt_rows["smiles"].tolist()))
    n_unsim_virt = sum(check_simulable_smiles(s) is None for s in v_smis_all)
    n_unsim_flare = int(recs["isomer_rank"]["config"]["flare"]["counts"]["rows_unsimulable"])

    # Also verify zero library inheritance on virtual rows
    virt_lib_hits = int(virt_rows["library_cosine"].notna().sum()) if len(virt_rows) else 0
    virt_promoted = int(virt_rows["promoted"].sum()) if len(virt_rows) else 0

    # H1 strict audit: check EVERY generated virtual candidate in candidates.parquet for exact competition_key
    # agreement and zero known-index-key leaks at its formula_key!
    cand_df = pq.read_table(
        run_dir / "formula_to_isomer" / "candidates.parquet",
        columns=["molecule_id", "formula_key", "key", "smiles", "is_virtual"],
    ).to_pandas()
    vcands = cand_df[cand_df["is_virtual"]].reset_index(drop=True)
    idx_check = Index(INPUTS / "formula_to_isomer" / "index")
    v_cache = vnp.ParentLookupCache(idx_check)
    n_key_mismatches = 0
    n_known_leaks = 0
    for fk_val, k_val, smi_val in zip(vcands["formula_key"].tolist(), vcands["key"].tolist(), vcands["smiles"].tolist()):
        exact_k = structures.competition_key(smi_val)
        if exact_k != k_val:
            n_key_mismatches += 1
        known_fk = v_cache.known_keys_at(int(fk_val))
        if k_val in known_fk or (exact_k is not None and exact_k in known_fk):
            n_known_leaks += 1

    assert n_fallbacks == 0, f"fallbacks={n_fallbacks}"
    assert n_nan_scores == 0, f"nan scores={n_nan_scores}"
    assert n_unsim_virt == 0, f"unsimulable virtual SMILES={n_unsim_virt}"
    assert n_unsim_flare == 0, f"FLARE unsimulable={n_unsim_flare}"
    assert virt_lib_hits == 0 and virt_promoted == 0, "virtual library leakage!"
    assert n_key_mismatches == 0, f"virtual competition_key mismatches={n_key_mismatches}"
    assert n_known_leaks == 0, f"virtual known-index-key leaks={n_known_leaks}"

    out = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "smoke_molecules": len(selected),
        "selected_molecule_ids": selected,
        "total_test_molecules": len(all_mols),
        "submission_check_parse_true": True,
        "padded_400_check_parse_true": True,
        "fallbacks": n_fallbacks,
        "nan_scores": n_nan_scores,
        "flare_rows_unsimulable": n_unsim_flare,
        "virtual_smiles_unsimulable": n_unsim_virt,
        "virtual_library_hits": virt_lib_hits,
        "virtual_promoted": virt_promoted,
        "virtual_candidates_audited": int(len(vcands)),
        "virtual_competition_key_mismatches": n_key_mismatches,
        "virtual_known_index_key_leaks": n_known_leaks,
        "unique_guess_smiles": len(all_guess_smis),
        "formula_to_isomer_virtual": {
            "candidates_known": recs["formula_to_isomer"]["counts"]["candidates_known"],
            "candidates_virtual": recs["formula_to_isomer"]["counts"]["candidates_virtual"],
            "molecules_with_virtual": recs["formula_to_isomer"]["counts"]["molecules_with_virtual"],
            "virtual_np_seconds": recs["formula_to_isomer"]["timing_s"]["virtual_np"],
        },
        "isomer_rank_virtual": recs["isomer_rank"]["config"]["virtual_np"],
        "virtual_in_ranked_rows": int(len(virt_rows)),
        "virtual_in_top25_rows": int(len(virt_top25)),
        "stage_timings_s": {st: recs[st]["timing_s"] for st in recs},
        "total_wall_seconds": round(time.time() - t0, 1),
    }
    SMOKE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SMOKE_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
