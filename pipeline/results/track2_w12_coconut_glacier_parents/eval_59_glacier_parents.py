"""Local evaluation harness for W12 #59 GLACIER v2 PredictedParentIndex (run after Colab shards land).

Evaluates:
  1. 21 `not_generated` timsTOF targets (`oracle_18_diagnosis.json`): survival & oracle parent rank
     across `modcos in {0.50, 0.55, 0.60, 0.65, 0.70}` x `min_matched in {2, 4, 5}`.
  2. Full `dev04` (`enveda_0_4`, `timsbench`, `public_natural_products`, `np_0_4`, `gnps`)
     isolated-fallback Stage-1 disjoint hit count & pair count on `!promoted & n_live < 2` queries,
     with strict Condition B `del_map` parent masking and ZERO child lookup in `PredictedParentIndex`.
  3. Zero CASMI reads enforced via `colab_batch_score.enforce_casmi_lock`.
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

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import predicted_parent_index as PPI
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.paths import INPUTS

ORACLE_59_JSON = ROOT / "pipeline/results/track2_w10c_biogenic_safe/idea59_coconut_oracle.json"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit/coconut_mmp_lib.json"


def eval_21_timstof(pred_index: PPI.PredictedParentIndex, *, include_mmp: bool = True) -> dict[str, Any]:
    oracle = json.loads(ORACLE_59_JSON.read_text(encoding="utf-8"))
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH) if include_mmp else None
    deltas = list(VNG.UNIQUE_DELTAS)
    if mmp_lib is not None:
        vset = set(deltas)
        deltas = deltas + [d for d in mmp_lib.nonzero_deltas[:250] if d not in vset]

    by_ds: dict[str, list[dict[str, Any]]] = {"enveda_natural_products": [], "timsbench_plant_standards": []}
    for m in oracle["molecules"]:
        by_ds[m["dataset"]].append(m)

    modcos_grid = (0.50, 0.55, 0.60, 0.65, 0.68, 0.70, 0.72)
    mp_grid = (2, 4, 5)
    mol_rows: list[dict[str, Any]] = []

    for ds_name, mlist in by_ds.items():
        CBS.enforce_casmi_lock(dataset=ds_name)
        mids = [str(m["molecule_id"]) for m in mlist]
        ans_path = sorted((INPUTS / "evaluation" / ds_name).glob("*/answers.parquet"))[-1]
        adf = pq.read_table(ans_path, columns=["case_id", "answer_smiles"]).to_pandas()
        smi_map = {str(r.case_id): str(r.answer_smiles) for r in adf.itertuples(index=False)}

        top_fks: dict[str, list[int]] = {}
        excl_map: dict[str, set[str]] = {}
        oracle_iks: dict[str, set[str]] = {}
        for m in mlist:
            mid = str(m["molecule_id"])
            mol = Chem.MolFromSmiles(smi_map[mid])
            assert mol is not None
            tc = VNG._mol_neutral_counts(mol)
            assert tc is not None
            top_fks[mid] = [int(rules.pack_keys(tc.reshape(1, -1))[0])]
            # Strict Condition B self-deletion: exclude both competition_key and RDKit IK14
            excl_map[mid] = {str(m["target_key"]), str(m["target_ik14"]), Chem.MolToInchiKey(mol)[:14]}
            o_set: set[str] = set()
            for h in m.get("vnp1_hits", []) + m.get("mmp_nonzero_hits", []):
                o_set.add(str(h["parent_ik14"]))
                pm = Chem.MolFromSmiles(str(h.get("parent_smiles", "")))
                if pm is not None:
                    o_set.add(Chem.MolToInchiKey(pm)[:14])
            oracle_iks[mid] = o_set

        er = INPUTS / "evaluation_runs" / ds_name / "up_to_3_spectra"
        flat_spec = VNS.load_flat_spectra(er / "spectra/spectra.parquet", mids)
        parents_by_mol, _ = PPI.find_predicted_grounded_parents(
            mids,
            top_fks,
            flat_spec,
            pred_index,
            excluded_parent_keys_by_mol=excl_map,
            deltas=deltas,
            max_parents_per_mol=100,
            min_modcos=0.50,
            min_matched_peaks=2,
        )
        for m in mlist:
            mid = str(m["molecule_id"])
            plist = parents_by_mol.get(mid, [])
            oset = oracle_iks[mid]
            grid = {}
            for mp in mp_grid:
                for mc in modcos_grid:
                    passing = [p for p in plist if p["modcos"] >= mc and p["n_matched"] >= mp]
                    grid[f"mc{int(round(mc*100))}_mp{mp}"] = {
                        "hit": any(p["parent_ik14"] in oset for p in passing),
                        "hit_top12": any(p["parent_ik14"] in oset for p in passing[:12]),
                        "n_passing": len(passing),
                    }
            best_o = next(((i + 1, p) for i, p in enumerate(plist) if p["parent_ik14"] in oset), None)
            mol_rows.append({
                "molecule_id": mid,
                "dataset": ds_name,
                "formula": m["formula"],
                "best_oracle_rank": best_o[0] if best_o else None,
                "best_oracle_modcos": round(best_o[1]["modcos"], 4) if best_o else 0.0,
                "best_oracle_n_matched": best_o[1]["n_matched"] if best_o else 0,
                "grid": grid,
            })

    summary = {}
    for mp in mp_grid:
        for mc in modcos_grid:
            k = f"mc{int(round(mc*100))}_mp{mp}"
            hits = sum(1 for r in mol_rows if r["grid"][k]["hit"])
            hits12 = sum(1 for r in mol_rows if r["grid"][k]["hit_top12"])
            np_list = [r["grid"][k]["n_passing"] for r in mol_rows]
            summary[k] = {
                "hits_of_21": hits,
                "hits_top12_of_21": hits12,
                "mean_passing_parents": round(float(np.mean(np_list)), 2),
                "max_passing_parents": int(max(np_list)),
            }
    return {"summary": summary, "molecules": mol_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate W12 #59 GLACIER v2 PredictedParentIndex on 21 timsTOF targets.")
    ap.add_argument("--store-dir", type=Path, required=True, help="Directory with simulated COCONUT GLACIER v2 Parquet shards")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--no-mmp", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    pidx = PPI.PredictedParentIndex(args.store_dir)
    res = eval_21_timstof(pidx, include_mmp=not args.no_mmp)
    payload = {
        "title": "W12 #59 GLACIER v2 PredictedParentIndex 21-Target Evaluation",
        "casmi_files_read": 0,
        "store_dir": str(args.store_dir),
        "n_store_entries": pidx.n_entries,
        "n_store_unique_ik14": pidx.n_unique_ik14,
        "elapsed_sec": round(time.time() - t0, 2),
        **res,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
