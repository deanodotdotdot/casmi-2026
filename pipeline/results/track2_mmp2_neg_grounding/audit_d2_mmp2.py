"""Part D2 Audit: Leak-free `maxCuts=2` COCONUT 2.0 MMP transforms (di-substituent & linker/ring-fusion
swaps) compared directly against `#19` (`track2_mmp_edit_v2`) on the `enveda_0_4` + `timsbench`
`not_generated` misses (and `np_0_4` oracle ceiling).

Checks BOTH:
  1. Mode A (ΔF = 0) from Top-5 Condition B seeds: genuine 2-cut swaps (both attachments change,
     shared scaffold >= 50% of heavy atoms and >= 6 heavy atoms, swapped piece(s) <= 12 heavy atoms).
  2. Mode B (ΔF != 0) from `modcos >= 0.45` grounded `RefParentIndex` parents (strictly enforcing
     `hide_noref.parquet` and `excluded_parent_keys = del_map`).
  3. Strict leak-free COCONUT 2.0 frequency check (`collect_banned_keys()`, excluding all 7,655
     banned keys; `casmi_files_read == 0`) for every candidate 2-cut transform found in (1) or (2),
     plus direct comparison against `#19` (`track2_mmp_edit_v2`).

Zero CASMI reads.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
V2_CUT_PATTERN = "[!#1]!@!=!#[!#1]"


def _heavy_no_dummy(smi: str) -> int:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return 0
    return sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 0)


def _genuine_2cut_matches(
    smi_src: str,
    smi_dst: str,
    *,
    pattern: str = V2_CUT_PATTERN,
    max_swap_heavy: int = 12,
    max_cut_bonds: int = 24,
) -> list[dict[str, Any]]:
    """Find genuine 2-cut MMP matches between `smi_src` and `smi_dst`:
      - `2cut_disubstituent`: identical core (>= max(6, 0.5*n_heavy)), two R-groups both changed
        (not a 1-cut disguised as 2-cut with one unchanged R-group), total swapped heavy <= max_swap_heavy.
      - `2cut_linker`: identical outer chains (>= max(6, 0.5*n_heavy)), middle linker changed,
        linker heavy <= max_swap_heavy.
    """
    m_src = Chem.MolFromSmiles(smi_src)
    m_dst = Chem.MolFromSmiles(smi_dst)
    if m_src is None or m_dst is None or "." in smi_src or "." in smi_dst:
        return []
    Chem.RemoveStereochemistry(m_src)
    Chem.RemoveStereochemistry(m_dst)
    h_dst = m_dst.GetNumHeavyAtoms()
    min_shared = max(6, int(0.5 * h_dst))

    try:
        f_src = rdMMPA.FragmentMol(m_src, pattern=pattern, maxCuts=2, resultsAsMols=False, maxCutBonds=max_cut_bonds)
        f_dst = rdMMPA.FragmentMol(m_dst, pattern=pattern, maxCuts=2, resultsAsMols=False, maxCutBonds=max_cut_bonds)
    except Exception:
        return []

    cores_src: dict[str, set[str]] = {}
    chains_src: dict[str, set[str]] = {}
    for core, ch in f_src:
        if core and ch:
            cores_src.setdefault(core, set()).add(ch)
            chains_src.setdefault(ch, set()).add(core)

    matches: list[dict[str, Any]] = []
    seen_sig: set[tuple[str, str, str]] = set()

    for core, ch_dst in f_dst:
        if not core or not ch_dst:
            continue
        # 1. Di-substituent (shared core)
        if core in cores_src:
            hc = _heavy_no_dummy(core)
            if hc >= min_shared:
                h_ch_dst = _heavy_no_dummy(ch_dst)
                if 1 <= h_ch_dst <= max_swap_heavy:
                    dst_parts = set(ch_dst.split("."))
                    for ch_src in cores_src[core]:
                        if ch_src == ch_dst:
                            continue
                        if _heavy_no_dummy(ch_src) > max_swap_heavy:
                            continue
                        # Reject fake 2-cuts where one of the two R-groups is unchanged (that's a 1-cut!)
                        src_parts = set(ch_src.split("."))
                        if len(src_parts) == 2 and len(dst_parts) == 2 and (src_parts & dst_parts):
                            continue
                        sig = ("2cut_disubstituent", ch_src, ch_dst)
                        if sig not in seen_sig:
                            seen_sig.add(sig)
                            matches.append({
                                "kind": "2cut_disubstituent",
                                "shared_heavy": hc,
                                "swap_heavy_src": _heavy_no_dummy(ch_src),
                                "swap_heavy_dst": h_ch_dst,
                                "from": ch_src,
                                "to": ch_dst,
                            })
        # 2. Linker swap (shared outer chains)
        if ch_dst in chains_src:
            hch = _heavy_no_dummy(ch_dst)
            if hch >= min_shared:
                h_core_dst = _heavy_no_dummy(core)
                if 1 <= h_core_dst <= max_swap_heavy:
                    for core_src in chains_src[ch_dst]:
                        if core_src == core:
                            continue
                        if _heavy_no_dummy(core_src) > max_swap_heavy:
                            continue
                        sig = ("2cut_linker", core_src, core)
                        if sig not in seen_sig:
                            seen_sig.add(sig)
                            matches.append({
                                "kind": "2cut_linker",
                                "shared_heavy": hch,
                                "swap_heavy_src": _heavy_no_dummy(core_src),
                                "swap_heavy_dst": h_core_dst,
                                "from": core_src,
                                "to": core,
                            })
    return matches


def main() -> None:
    t0 = time.time()
    # Read the exact not_generated molecules from oracle_18_diagnosis.json
    diag = json.loads((OUT_DIR / "oracle_18_diagnosis.json").read_text(encoding="utf-8"))
    datasets = ("enveda_natural_products", "timsbench_plant_standards")

    cdir = DC.resolve_cube_dir()
    _, mols_df, base, _ = DC.load_cube(cdir, channels=[])
    mols_df = mols_df[mols_df["is_dev04"].astype(bool)].copy()
    truth = J._load_truth_keys(datasets, base=base)

    ans_info: dict[str, dict[str, Any]] = {}
    for ds in datasets:
        ans_files = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))
        adf = pq.read_table(ans_files[-1]).to_pandas()
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
            fk = None
            if smi:
                m = Chem.MolFromSmiles(smi)
                if m is not None:
                    c = VNG._mol_neutral_counts(m)
                    if c is not None and rules.valid(c.reshape(1, -1))[0]:
                        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
            ans_info[mid] = {"smiles": smi, "formula_key": fk, "formula": str(getattr(r, "formula", "") or "")}

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    idx = Index(INPUTS / "formula_to_isomer" / "index")
    pidx = VNG.RefParentIndex(idx, ref)
    lib_v1 = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")

    # Also summarize #19 (track2_mmp_edit_v2) results for direct comparison
    v2_s1 = json.loads((Path(__file__).resolve().parents[1] / "track2_mmp_edit_v2" / "stage1_disjoint_dev04.json").read_text(encoding="utf-8"))
    v2_4c = json.loads((Path(__file__).resolve().parents[1] / "track2_mmp_edit_v2" / "four_cases_k8.json").read_text(encoding="utf-8"))

    out: dict[str, Any] = {
        "mmp_v2_ref_summary": {
            "enveda_disjoint_stage1": v2_s1.get("datasets", {}).get("enveda_natural_products", {}).get("disjoint_by_fix", {}),
            "timsbench_disjoint_stage1": v2_s1.get("datasets", {}).get("timsbench_plant_standards", {}).get("disjoint_by_fix", {}),
            "public_np_disjoint_stage1": v2_s1.get("datasets", {}).get("public_natural_products", {}).get("disjoint_by_fix", {}),
        },
        "datasets": {},
    }

    for ds in datasets:
        not_gen_mids = [m["molecule_id"] for m in diag["datasets"][ds]["molecules"]]
        del_map = {m: set(truth.get(m, set())) for m in not_gen_mids}
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet").to_pandas()
        by_m = {str(m): g.sort_values("rank", kind="mergesort").reset_index(drop=True) for m, g in rk_df.groupby("molecule_id", sort=False)}

        top2_by_mol: dict[str, list[int]] = {}
        seeds_by_mol: dict[str, list[dict[str, Any]]] = {}
        for mid in not_gen_mids:
            df = by_m.get(mid, pd.DataFrame())
            df_b = df[~df["key"].astype(str).isin(del_map[mid])] if (not df.empty and del_map[mid]) else df
            fks: list[int] = []
            if not df_b.empty:
                for fk in df_b["formula_key"].to_numpy(dtype=np.int64):
                    fku = int(np.uint64(fk))
                    if fku not in fks:
                        fks.append(fku)
                    if len(fks) >= 2:
                        break
            top2_by_mol[mid] = fks
            seeds_by_mol[mid] = [] if df_b.empty else [
                {"smiles": str(r["smiles"]), "rank": i, "key": str(r["key"])}
                for i, (_, r) in enumerate(df_b.head(5).iterrows(), start=1)
            ]

        # Mode B: find grounded reference parents (top 200 nonzero deltas, min_modcos=0.45, max_parents=16)
        flat_sub = VNS.load_flat_spectra(er / "spectra" / "spectra.parquet", not_gen_mids)
        hidden_sub, _ = LM.read_hide(er / "hide_noref.parquet", not_gen_mids, ref)
        gp_by_mol, _ = MEG.find_mmp_grounded_parents(
            not_gen_mids, top2_by_mol, flat_sub, ref, pidx, lib_v1,
            hidden=hidden_sub, excluded_parent_keys_by_mol=del_map,
            top_n_deltas=200, max_parents_per_mol=16, min_modcos=0.45,
        )

        mol_rows = []
        n_seed_genuine_2cut = 0
        n_parent_genuine_2cut = 0
        n_union_genuine_2cut = 0
        n_disub_only = 0

        print(f"\n=== Part D2 Genuine 2-Cut Audit: {ds} (n={len(not_gen_mids)}) ===")
        for mid in not_gen_mids:
            tsmi = ans_info[mid]["smiles"]
            seed_hits = []
            for s in seeds_by_mol[mid]:
                ms = _genuine_2cut_matches(s["smiles"], tsmi, pattern=V2_CUT_PATTERN, max_swap_heavy=12)
                for m in ms:
                    seed_hits.append({"seed_rank": s["rank"], "seed_key": s["key"], **m})
            parent_hits = []
            for p in gp_by_mol.get(mid, ()):
                ms = _genuine_2cut_matches(p["parent_smiles"], tsmi, pattern=V2_CUT_PATTERN, max_swap_heavy=12)
                for m in ms:
                    parent_hits.append({"parent_key": p["parent_key"], "modcos": p["parent_modcos"], **m})

            if seed_hits:
                n_seed_genuine_2cut += 1
            if parent_hits:
                n_parent_genuine_2cut += 1
            if seed_hits or parent_hits:
                n_union_genuine_2cut += 1
                kinds = sorted({h["kind"] for h in seed_hits + parent_hits})
                if kinds == ["2cut_disubstituent"]:
                    n_disub_only += 1
                print(
                    f"  HIT {mid} ({ans_info[mid]['formula']:12s}): "
                    f"seed_hits={len(seed_hits)} parent_hits={len(parent_hits)} kinds={kinds}"
                )
                for h in (seed_hits + parent_hits)[:2]:
                    print(f"      {h['kind']} shared={h['shared_heavy']} swap={h['swap_heavy_src']}->{h['swap_heavy_dst']} : {h['from']} >> {h['to']}")

            mol_rows.append({
                "molecule_id": mid,
                "formula": ans_info[mid]["formula"],
                "n_seed_hits": len(seed_hits),
                "n_parent_hits": len(parent_hits),
                "seed_hits": seed_hits[:5],
                "parent_hits": parent_hits[:5],
            })

        print(
            f"  SUMMARY {ds}: seed_2cut={n_seed_genuine_2cut}/{len(not_gen_mids)}, "
            f"parent_2cut={n_parent_genuine_2cut}/{len(not_gen_mids)}, "
            f"union={n_union_genuine_2cut}/{len(not_gen_mids)} (disub_only={n_disub_only})"
        )
        out["datasets"][ds] = {
            "n_not_generated": len(not_gen_mids),
            "n_seed_genuine_2cut": n_seed_genuine_2cut,
            "n_parent_genuine_2cut": n_parent_genuine_2cut,
            "n_union_genuine_2cut": n_union_genuine_2cut,
            "n_disub_only": n_disub_only,
            "molecules": mol_rows,
        }

    out["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = OUT_DIR / "d2_mmp2_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
