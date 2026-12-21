"""Multi-experiment IK14 coverage audit for ISDB v5.0.0 (Zenodo 14887271).

Audits exact IK14 coverage (pos, neg, any, both; >=2 peaks; 10/20/40 eV breakdown)
across all 5 downstream targets:
  (a) build/dev04_cube/base_candidates.parquet (shortlist candidates & dev04 answers)
  (b) build/track2_reach_v2/score_cache/ (all 145,377 pairs + Condition B true hits -> Idea #55 gate >= 35%)
  (c) build/track2_pickaxe_enzymatic/ (15,691 pairs + true hits)
  (d) Unmeasured leak-free COCONUT 2.0 (~445k -> Idea #59 PredictedParentIndex)
  (e) build/track3_w9a_g2pack_50k/coconut_50k_manifest.parquet (50k hard-CHO/CHNO pack -> Idea #65)

Strictly dev folds 0-4 only (zero CASMI files read, 0 CU, CPU only).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.paths import INPUTS

_NON_CHO_RE = re.compile(
    r"[NnSsPpFfIiBb]|Cl|Br|Si|Se|As|Na|K|Ca|Mg|Fe|Zn|Cu|Mn|Co|Ni|Al|Li|Hg|Pb|Sn|Te|Ge|Sb|Bi|Ti|Cr|Mo|Ag|Au|Pt|Pd|Ru|Rh"
)


def _is_cho_smiles(smi: str) -> bool:
    if not smi or "." in smi:
        return False
    return _NON_CHO_RE.search(smi) is None and ("C" in smi or "c" in smi)


class IsdbCoverageIndex:
    """In-memory IK14 coverage lookup loaded from ik14_index.parquet."""

    def __init__(self, index_parquet: Path) -> None:
        df = pq.read_table(index_parquet).to_pandas()
        ik = df["ik14"].astype(str).to_numpy()
        has_pos = df["has_pos"].to_numpy(bool)
        has_neg = df["has_neg"].to_numpy(bool)
        pos_mask = df["pos_energies_mask"].to_numpy(np.uint8)
        neg_mask = df["neg_energies_mask"].to_numpy(np.uint8)
        pos_maxp = df["pos_max_peaks"].to_numpy(np.int16)
        neg_maxp = df["neg_max_peaks"].to_numpy(np.int16)

        self.any_set = set(ik.tolist())
        self.pos_set = set(ik[has_pos].tolist())
        self.neg_set = set(ik[has_neg].tolist())
        self.both_set = self.pos_set & self.neg_set

        self.pos_ge2 = set(ik[pos_maxp >= 2].tolist())
        self.neg_ge2 = set(ik[neg_maxp >= 2].tolist())
        self.any_ge2 = self.pos_ge2 | self.neg_ge2

        self.pos_10 = set(ik[(pos_mask & 1) != 0].tolist())
        self.pos_20 = set(ik[(pos_mask & 2) != 0].tolist())
        self.pos_40 = set(ik[(pos_mask & 4) != 0].tolist())
        self.neg_10 = set(ik[(neg_mask & 1) != 0].tolist())
        self.neg_20 = set(ik[(neg_mask & 2) != 0].tolist())
        self.neg_40 = set(ik[(neg_mask & 4) != 0].tolist())

    def stats_for_keys(self, keys: Iterable[str], deduplicate: bool = True) -> dict[str, Any]:
        norm = [str(k).strip().upper()[:14] for k in keys if k is not None and str(k).strip()]
        if deduplicate:
            items = list(dict.fromkeys(norm))
        else:
            items = norm
        n = len(items)
        if n == 0:
            return {"n": 0}

        def _cnt(s: set[str]) -> int:
            return sum(1 for k in items if k in s)

        c_any = _cnt(self.any_set)
        c_pos = _cnt(self.pos_set)
        c_neg = _cnt(self.neg_set)
        c_both = _cnt(self.both_set)
        c_any_ge2 = _cnt(self.any_ge2)
        c_pos_ge2 = _cnt(self.pos_ge2)
        c_neg_ge2 = _cnt(self.neg_ge2)

        return {
            "n": n,
            "any_n": c_any,
            "any_rate": round(c_any / n, 4),
            "pos_n": c_pos,
            "pos_rate": round(c_pos / n, 4),
            "neg_n": c_neg,
            "neg_rate": round(c_neg / n, 4),
            "both_n": c_both,
            "both_rate": round(c_both / n, 4),
            "any_ge2_peaks_n": c_any_ge2,
            "any_ge2_peaks_rate": round(c_any_ge2 / n, 4),
            "pos_ge2_peaks_n": c_pos_ge2,
            "pos_ge2_peaks_rate": round(c_pos_ge2 / n, 4),
            "neg_ge2_peaks_n": c_neg_ge2,
            "neg_ge2_peaks_rate": round(c_neg_ge2 / n, 4),
            "energy_breakdown": {
                "pos_10eV_rate": round(_cnt(self.pos_10) / n, 4),
                "pos_20eV_rate": round(_cnt(self.pos_20) / n, 4),
                "pos_40eV_rate": round(_cnt(self.pos_40) / n, 4),
                "neg_10eV_rate": round(_cnt(self.neg_10) / n, 4),
                "neg_20eV_rate": round(_cnt(self.neg_20) / n, 4),
                "neg_40eV_rate": round(_cnt(self.neg_40) / n, 4),
            },
        }


def run_coverage_audit(store_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    idx = IsdbCoverageIndex(store_dir / "ik14_index.parquet")

    dev_datasets = [
        "enveda_natural_products",
        "public_natural_products",
        "gnps_timstof_stress",
        "timsbench_plant_standards",
    ]
    DC.assert_no_casmi(dev_datasets)

    # Load evaluation answers (dev datasets ONLY; never touch CASMI)
    eval_index = json.loads((INPUTS / "evaluation" / "index.json").read_text(encoding="utf-8"))["datasets"]
    ans_metric_by_ds_mid: dict[tuple[str, str], str] = {}
    ans_plain_by_ds_mid: dict[tuple[str, str], str] = {}
    ans_metric_by_mid: dict[str, str] = {}
    ans_plain_by_mid: dict[str, str] = {}
    for ds in dev_datasets:
        a = pq.read_table(eval_index[ds]["answers"]).to_pandas()
        for mid, mk, pk in zip(a["case_id"].astype(str), a["metric_key"].astype(str), a["plain_ik14"].astype(str)):
            mk14 = mk.strip().upper()[:14]
            pk14 = pk.strip().upper()[:14]
            ans_metric_by_ds_mid[(ds, mid)] = mk14
            ans_plain_by_ds_mid[(ds, mid)] = pk14
            ans_metric_by_mid[mid] = mk14
            ans_plain_by_mid[mid] = pk14

    # (a) dev04_cube/base_candidates.parquet
    cdir = DC.resolve_cube_dir(None)
    mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(mols["dataset"].astype(str).unique().tolist())
    mols["element_class"] = DC.molecule_element_classes(mols)
    dev_mols = mols.loc[mols["is_dev04"].to_numpy(bool)].copy()
    dev04_mids = set(dev_mols["molecule_id"].astype(str))
    mid_to_ds = dict(zip(mols["molecule_id"].astype(str), mols["dataset"].astype(str)))
    mid_to_cls = dict(zip(mols["molecule_id"].astype(str), mols["element_class"].astype(str)))

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "in_shortlist", "is_answer"],
    ).to_pandas()
    base_dev = base.loc[base["molecule_id"].astype(str).isin(dev04_mids)].copy()
    base_short = base_dev.loc[base_dev["in_shortlist"].to_numpy(bool)]
    base_ans = base_dev.loc[base_dev["is_answer"].to_numpy(bool)].drop_duplicates("molecule_id").copy()
    base_ans["element_class"] = base_ans["molecule_id"].astype(str).map(mid_to_cls)

    np_ans = base_ans.loc[base_ans["dataset"].isin(["enveda_natural_products", "public_natural_products"])]
    enveda_ans = base_ans.loc[base_ans["dataset"] == "enveda_natural_products"]
    pubnp_ans = base_ans.loc[base_ans["dataset"] == "public_natural_products"]
    np_cho_ans = np_ans.loc[np_ans["element_class"] == "CHO"]
    np_chno_ans = np_ans.loc[np_ans["element_class"] == "CHNO"]

    part_a = {
        "all_rows_unique_ik14": idx.stats_for_keys(base_dev["key"], deduplicate=True),
        "all_rows_pair_level": idx.stats_for_keys(base_dev["key"], deduplicate=False),
        "shortlist_unique_ik14": idx.stats_for_keys(base_short["key"], deduplicate=True),
        "shortlist_pair_level": idx.stats_for_keys(base_short["key"], deduplicate=False),
        "dev04_answers_all": idx.stats_for_keys(base_ans["key"], deduplicate=False),
        "dev04_answers_np_0_4": idx.stats_for_keys(np_ans["key"], deduplicate=False),
        "dev04_answers_enveda_0_4": idx.stats_for_keys(enveda_ans["key"], deduplicate=False),
        "dev04_answers_public_np_0_4": idx.stats_for_keys(pubnp_ans["key"], deduplicate=False),
        "dev04_answers_np_cho": idx.stats_for_keys(np_cho_ans["key"], deduplicate=False),
        "dev04_answers_np_chno": idx.stats_for_keys(np_chno_ans["key"], deduplicate=False),
    }

    # (b) build/track2_reach_v2/score_cache/
    sc_dir = INPUTS / "track2_reach_v2" / "score_cache"
    all_s2_keys: list[str] = []
    per_ds_s2: dict[str, Any] = {}
    for ds in dev_datasets:
        df = pq.read_table(sc_dir / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas()
        keys14 = df["key"].astype(str).str.upper().str[:14]
        all_s2_keys.extend(keys14.tolist())
        mids = df["molecule_id"].astype(str)
        ans_mk = [ans_metric_by_ds_mid.get((ds, m), "") for m in mids]
        ans_pk = [ans_plain_by_ds_mid.get((ds, m), "") for m in mids]
        is_hit = keys14.to_numpy() == np.asarray(ans_mk)
        in_dev04 = mids.isin(dev04_mids).to_numpy(bool)

        hit_df = df.loc[is_hit].drop_duplicates("molecule_id")
        hit_dev04_df = df.loc[is_hit & in_dev04].drop_duplicates("molecule_id")
        hit_dev04_plain = [ans_plain_by_ds_mid.get((ds, m), "") for m in hit_dev04_df["molecule_id"].astype(str)]
        # Also check union of metric_key or plain_ik14 match
        hit_dev04_mk_or_pk = [
            mk if mk in idx.any_set else pk
            for mk, pk in zip(hit_dev04_df["key"].astype(str).str.upper().str[:14], hit_dev04_plain)
        ]
        per_ds_s2[ds] = {
            "all_pairs_pair_level": idx.stats_for_keys(keys14, deduplicate=False),
            "all_pairs_unique_ik14": idx.stats_for_keys(keys14, deduplicate=True),
            "cond_b_hits_all_folds": idx.stats_for_keys(hit_df["key"], deduplicate=False),
            "cond_b_hits_dev04_metric_key": idx.stats_for_keys(hit_dev04_df["key"], deduplicate=False),
            "cond_b_hits_dev04_plain_ik14": idx.stats_for_keys(hit_dev04_plain, deduplicate=False),
            "cond_b_hits_dev04_metric_or_plain": idx.stats_for_keys(hit_dev04_mk_or_pk, deduplicate=False),
        }

    np_annot_hit_rate = per_ds_s2["public_natural_products"]["cond_b_hits_dev04_metric_key"]["any_rate"]
    np_annot_hit_ge2_rate = per_ds_s2["public_natural_products"]["cond_b_hits_dev04_metric_key"]["any_ge2_peaks_rate"]
    enveda_hit_rate = per_ds_s2["enveda_natural_products"]["cond_b_hits_dev04_metric_key"]["any_rate"]

    part_b = {
        "total_pairs": len(all_s2_keys),
        "all_145377_pairs_pair_level": idx.stats_for_keys(all_s2_keys, deduplicate=False),
        "all_145377_pairs_unique_ik14": idx.stats_for_keys(all_s2_keys, deduplicate=True),
        "by_dataset": per_ds_s2,
        "idea55_gate": {
            "threshold_np_annotated_hits": 0.35,
            "np_annotated_dev04_hits_any_rate": np_annot_hit_rate,
            "np_annotated_dev04_hits_ge2_peaks_rate": np_annot_hit_ge2_rate,
            "enveda_0_4_dev04_hits_any_rate": enveda_hit_rate,
            "pass_any": bool(np_annot_hit_rate >= 0.35),
            "pass_ge2_peaks": bool(np_annot_hit_ge2_rate >= 0.35),
        },
    }

    # (c) build/track2_pickaxe_enzymatic/
    pk_dir = INPUTS / "track2_pickaxe_enzymatic" / "colab_shards"
    pk = pd.concat(
        [pq.read_table(pk_dir / f"shard_{i}_candidates.parquet").to_pandas() for i in (0, 1)],
        ignore_index=True,
    )
    pk_keys14 = pk["key"].astype(str).str.upper().str[:14]
    pk_mids = pk["molecule_id"].astype(str)
    pk_ans = [ans_metric_by_mid.get(m, "") for m in pk_mids]
    pk_is_hit = pk_keys14.to_numpy() == np.asarray(pk_ans)
    pk_hits = pk.loc[pk_is_hit].drop_duplicates("molecule_id").copy()
    pk_hits["dataset"] = pk_hits["molecule_id"].astype(str).map(mid_to_ds).fillna("unknown")
    pk_hits_by_ds = {
        str(ds): idx.stats_for_keys(g["key"], deduplicate=False)
        for ds, g in pk_hits.groupby("dataset", sort=True)
    }
    part_c = {
        "total_pairs": int(len(pk)),
        "all_pairs_pair_level": idx.stats_for_keys(pk_keys14, deduplicate=False),
        "all_pairs_unique_ik14": idx.stats_for_keys(pk_keys14, deduplicate=True),
        "all_hits": idx.stats_for_keys(pk_hits["key"], deduplicate=False),
        "hits_by_dataset": pk_hits_by_ds,
    }

    # (d) Unmeasured leak-free COCONUT 2.0 (~445k)
    banned_raw = collect_banned_keys()
    banned = set(banned_raw[0]) if isinstance(banned_raw, tuple) else set(banned_raw)
    t1_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    t1_keys = {
        line.strip()
        for line in t1_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    banned_all = banned | t1_keys
    ref_keys = set(np.load(INPUTS / "isomer_rank" / "reference" / "keys.npy", allow_pickle=True).astype(str))

    pool = pq.read_table(
        INPUTS / "pool" / "pool.parquet",
        columns=["molecule_key", "smiles", "exact_mass", "in_coconut"],
    ).to_pandas()
    coco = pool.loc[pool["in_coconut"].fillna(False).to_numpy(bool)].copy()
    ck = coco["molecule_key"].astype(str)
    coco_unmeas = coco.loc[~ck.isin(banned_all) & ~ck.isin(ref_keys)].copy()
    is_cho = np.array([_is_cho_smiles(s) for s in coco_unmeas["smiles"].astype(str)], dtype=bool)
    coco_unmeas_cho = coco_unmeas.loc[is_cho]
    m_arr = coco_unmeas["exact_mass"].to_numpy(np.float64)
    part_d = {
        "all_unmeasured_coconut": idx.stats_for_keys(coco_unmeas["molecule_key"], deduplicate=True),
        "unmeasured_coconut_cho": idx.stats_for_keys(coco_unmeas_cho["molecule_key"], deduplicate=True),
        "by_mass_band": {
            "mass_100_to_348": idx.stats_for_keys(coco_unmeas.loc[(m_arr >= 100.0) & (m_arr <= 348.0), "molecule_key"], deduplicate=True),
            "mass_348_to_500": idx.stats_for_keys(coco_unmeas.loc[(m_arr > 348.0) & (m_arr <= 500.0), "molecule_key"], deduplicate=True),
            "mass_500_to_850": idx.stats_for_keys(coco_unmeas.loc[(m_arr > 500.0) & (m_arr <= 850.0), "molecule_key"], deduplicate=True),
            "mass_gt_850": idx.stats_for_keys(coco_unmeas.loc[m_arr > 850.0, "molecule_key"], deduplicate=True),
        },
    }

    # (e) build/track3_w9a_g2pack_50k/coconut_50k_manifest.parquet
    pack = pq.read_table(INPUTS / "track3_w9a_g2pack_50k" / "coconut_50k_manifest.parquet").to_pandas()
    part_e = {
        "all_50k": idx.stats_for_keys(pack["key14"], deduplicate=True),
        "by_element_class": {
            str(ec): idx.stats_for_keys(g["key14"], deduplicate=True)
            for ec, g in pack.groupby("element_class", sort=True)
        },
        "by_mass_band": {
            str(mb): idx.stats_for_keys(g["key14"], deduplicate=True)
            for mb, g in pack.groupby("mass_band", sort=True)
        },
    }

    return {
        "schema_version": "isdb_v5_coverage_audit/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "store_dir": str(store_dir),
        "a_dev04_cube": part_a,
        "b_track2_reach_v2": part_b,
        "c_track2_pickaxe_enzymatic": part_c,
        "d_unmeasured_coconut_2_0": part_d,
        "e_track3_w9a_50k_pack": part_e,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit ISDB v5.0.0 IK14 coverage across downstream targets.")
    ap.add_argument("--store-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    res = run_coverage_audit(args.store_dir)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(f"[Coverage Audit] Done in {res['elapsed_s']}s")
    print("  (a) dev04 np_0_4 answers:", res["a_dev04_cube"]["dev04_answers_np_0_4"]["any_rate"],
          "(>=2 peaks:", res["a_dev04_cube"]["dev04_answers_np_0_4"]["any_ge2_peaks_rate"], ")")
    print("  (b) Stage-2 np_annotated hits (#55 gate >=0.35):",
          res["b_track2_reach_v2"]["idea55_gate"])
    print("  (c) Pickaxe 15,691 pairs:", res["c_track2_pickaxe_enzymatic"]["all_pairs_pair_level"]["any_rate"],
          "| 66 hits:", res["c_track2_pickaxe_enzymatic"]["all_hits"]["any_rate"])
    print("  (d) Unmeasured COCONUT 2.0 (#59):", res["d_unmeasured_coconut_2_0"]["all_unmeasured_coconut"]["any_rate"],
          "(CHO:", res["d_unmeasured_coconut_2_0"]["unmeasured_coconut_cho"]["any_rate"], ")")
    print("  (e) 50k G2 pack (#65):", res["e_track3_w9a_50k_pack"]["all_50k"]["any_rate"])


if __name__ == "__main__":
    main()
