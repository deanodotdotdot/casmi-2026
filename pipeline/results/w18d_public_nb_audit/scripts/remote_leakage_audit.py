"""Remote Colab audit: exact reference-library leakage & candidate-pool coverage matrix across all 8 eval bundles."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ORIG = Path("/content/orig")
EVAL_ROOT = Path("/content/eval_sets")
OUT_PATH = Path("/content/results/leakage_and_coverage_audit.json")


def _taut_ik14(smiles_list: list[str]) -> set[str]:
    te = rdMolStandardize.TautomerEnumerator()
    out: set[str] = set()
    for s in smiles_list:
        if not isinstance(s, str) or not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ik = Chem.MolToInchiKey(m)
        if ik:
            out.add(ik[:14])
        try:
            tm = te.Canonicalize(m)
            tik = Chem.MolToInchiKey(tm)
            if tik:
                out.add(tik[:14])
        except Exception:
            pass
    return out


def _plain_ik14_fast(smiles_list: list[str]) -> set[str]:
    out: set[str] = set()
    for s in smiles_list:
        if not isinstance(s, str) or not s:
            continue
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ik = Chem.MolToInchiKey(m)
        if ik:
            out.add(ik[:14])
    return out


def main() -> None:
    t0 = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((EVAL_ROOT / "manifest.json").read_text())

    # Gather all eval keys per bundle
    eval_keys_by_ds: dict[str, list[set[str]]] = {}
    all_eval_keys: set[str] = set()
    for rec in manifest:
        name = rec["name"]
        gt = pd.read_parquet(EVAL_ROOT / name / "ground_truth.parquet")
        per_mol: list[set[str]] = []
        for _, row in gt.groupby("molecule_id", sort=False):
            ks: set[str] = set()
            for col in ("metric_key", "plain_ik14", "accepted_keys_csv"):
                if col in row.columns:
                    for v in row[col].dropna():
                        for p in str(v).split(","):
                            p = p.strip()
                            if p:
                                ks.add(p)
            per_mol.append(ks)
            all_eval_keys |= ks
        eval_keys_by_ds[name] = per_mol

    print(f"[leakage] Loaded {len(manifest)} eval bundles, {len(all_eval_keys)} unique eval keys", flush=True)

    # 1. Competition train.parquet
    tr = pd.read_parquet(ORIG / "comp" / "train.parquet", columns=["ingest_lib", "inchikey14"])
    tr_all = set(tr["inchikey14"].dropna().astype(str))
    tr_no_envnp = set(tr.loc[tr["ingest_lib"] != "enveda-np-examples", "inchikey14"].dropna().astype(str))
    del tr

    # 2. taeyangg4/casmi26-extlib-gnps-full (NIST-clean, exact_mass > 0, as in Cell 18)
    ext_meta_p = ORIG / "pub" / "casmi26-extlib-gnps-full" / "ext_meta.parquet"
    ext_df = pd.read_parquet(ext_meta_p)
    ext_nist_count = 0
    if "source_library" in ext_df.columns:
        nist_mask = ext_df["source_library"].astype(str).str.contains("NIST", case=False, na=False)
        ext_nist_count = int(nist_mask.sum())
        ext_df_clean = ext_df[~nist_mask].copy()
    else:
        ext_df_clean = ext_df
    ext_keys = set(ext_df_clean["inchikey14"].dropna().astype(str))
    ext_sources_overlap: dict[str, dict[str, int]] = {}
    if "source_library" in ext_df_clean.columns:
        for rec in manifest:
            name = rec["name"]
            ks_union = set().union(*eval_keys_by_ds[name])
            sub = ext_df_clean[ext_df_clean["inchikey14"].astype(str).isin(ks_union)]
            if len(sub):
                ext_sources_overlap[name] = {
                    str(k): int(v) for k, v in sub.groupby("source_library")["inchikey14"].nunique().items()
                }
            else:
                ext_sources_overlap[name] = {}
    del ext_df, ext_df_clean

    # 3. samartalwar/casmi-2026-spectral-library-massbankharmonized (~is_casmi_subset)
    mb_p = ORIG / "pub" / "casmi-2026-spectral-library-massbankharmonized" / "spectra.parquet"
    mb_cols = pq.read_schema(mb_p).names
    read_c = [c for c in ("smiles", "inchikey", "inchikey14", "is_casmi_subset") if c in mb_cols]
    mb_df = pd.read_parquet(mb_p, columns=read_c)
    if "is_casmi_subset" in mb_df.columns:
        mb_df = mb_df[~mb_df["is_casmi_subset"].astype(bool)]
    mb_keys: set[str] = set()
    if "inchikey14" in mb_df.columns:
        mb_keys |= set(mb_df["inchikey14"].dropna().astype(str).str[:14])
    elif "inchikey" in mb_df.columns:
        mb_keys |= set(mb_df["inchikey"].dropna().astype(str).str[:14])
    else:
        # Compute from unique smiles
        mb_keys = _plain_ik14_fast(mb_df["smiles"].dropna().unique().tolist())
    del mb_df

    # 4. dmitriigluzdov/casmi26-natural-product-knowledge-table/external_reference_spectra
    np_ext_keys: set[str] = set()
    np_ext_dir = ORIG / "pub" / "casmi26-natural-product-knowledge-table"
    for p in np_ext_dir.rglob("*.parquet"):
        if "external" in str(p).lower():
            df = pd.read_parquet(p)
            for col in ("inchikey14", "ik14", "scorer_key", "key"):
                if col in df.columns:
                    np_ext_keys |= set(df[col].dropna().astype(str).str[:14])

    # 5. Public candidate pools: v2-pool (710k), bio/coco/pubchemlite, PubChem 105M (pc_ik14.npy)
    v4g = ORIG / "pub" / "casmi26-attributed-v4g-reproduction-assets"
    pool_meta_p = next(v4g.rglob("pool_meta.parquet"))
    pm = pd.read_parquet(pool_meta_p)
    pub_pool710k = set()
    for col in ("key", "inchikey14", "ik14"):
        if col in pm.columns:
            pub_pool710k |= set(pm[col].dropna().astype(str).str[:14])
    del pm

    pub_extra_pools: set[str] = set()
    for pkl_name in ("bio_meta.pkl", "coco_meta.pkl", "pubchemlite_meta.pkl"):
        hits = list(v4g.rglob(pkl_name))
        if hits:
            obj = pickle.load(open(hits[0], "rb"))
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, (list, np.ndarray)) and len(v) and isinstance(v[0], str) and len(v[0]) == 14:
                        pub_extra_pools |= set(v)
            elif isinstance(obj, pd.DataFrame):
                for col in ("key", "inchikey14", "ik14"):
                    if col in obj.columns:
                        pub_extra_pools |= set(obj[col].dropna().astype(str).str[:14])

    pc_ik14_p = ORIG / "pub" / "casmi26-pubchem-popularity-prior" / "pc_ik14.npy"
    pub_pc105m_hits: set[str] = set()
    if pc_ik14_p.is_file():
        arr = np.load(pc_ik14_p, mmap_mode="r")
        print(f"[leakage] Scanning pc_ik14.npy ({arr.shape}, {arr.dtype}) for {len(all_eval_keys)} eval keys...", flush=True)
        # Convert eval keys to same fixed-byte representation for fast chunked isin
        if arr.dtype.kind == "S":
            need_arr = np.array([k.encode("ascii", "ignore") for k in all_eval_keys], dtype=arr.dtype)
        elif arr.dtype.kind == "U":
            need_arr = np.array(list(all_eval_keys), dtype=arr.dtype)
        else:
            need_arr = None
        if need_arr is not None:
            chunk = 10_000_000
            for start in range(0, len(arr), chunk):
                sl = arr[start : start + chunk]
                m = np.isin(sl, need_arr)
                if m.any():
                    for v in sl[m]:
                        pub_pc105m_hits.add(v.decode("ascii") if isinstance(v, (bytes, np.bytes_)) else str(v))
        del arr

    # 6. Our reference library + MetaSci + isomer index + AnaCross + DreaMS-Ana
    our_ref_arr = np.load(ORIG / "ours" / "mass-spec-reference-spectra" / "keys.npy", allow_pickle=True)
    our_ref_keys = {
        x.decode("ascii") if isinstance(x, (bytes, np.bytes_)) else str(x)
        for x in our_ref_arr
    }
    our_metasci = pd.read_parquet(ORIG / "ours" / "mass-spec-ranker-w18c-sub2-grand3" / "metasci_clean.parquet", columns=["inchikey14"])
    our_metasci_keys = set(our_metasci["inchikey14"].dropna().astype(str))

    our_anacross = pd.read_parquet(ORIG / "ours" / "mass-spec-ranker-w18c-sub2-grand3" / "ref_structs_v1.parquet")
    our_anacross_keys = set()
    for col in ("key", "inchikey14", "metric_key"):
        if col in our_anacross.columns:
            our_anacross_keys |= set(our_anacross[col].dropna().astype(str))

    import pyarrow as pa
    idx_arrow = ORIG / "ours" / "mass-spec-isomer-index" / "index.arrow"
    with pa.memory_map(str(idx_arrow), "r") as src:
        tbl = pa.ipc.open_file(src).read_all()
        idx_keys_col = tbl.column("key")
        # Filter to eval keys using pyarrow compute (fast on 20M+ rows!)
        import pyarrow.compute as pc
        mask = pc.is_in(idx_keys_col, value_set=pa.array(sorted(all_eval_keys)))
        sub_idx = tbl.filter(mask).to_pandas()
    our_index_hits = set(sub_idx["key"].astype(str))
    our_index_coco_hits = set(sub_idx.loc[sub_idx["in_coconut"].astype(bool), "key"].astype(str)) if "in_coconut" in sub_idx.columns else set()
    del tbl, sub_idx

    # Compute exact per-dataset overlap table
    per_ds = {}
    for rec in manifest:
        name = rec["name"]
        mols = eval_keys_by_ds[name]
        n = len(mols)
        def _cnt(s: set[str]) -> int:
            return sum(1 for ks in mols if bool(ks & s))

        pub_any_ref = tr_all | ext_keys | mb_keys | np_ext_keys
        pub_any_ref_noenv = tr_no_envnp | ext_keys | mb_keys | np_ext_keys
        our_any_ref = our_ref_keys | our_metasci_keys
        pub_any_pool = pub_pool710k | pub_extra_pools | pub_pc105m_hits

        per_ds[name] = {
            "n_molecules": n,
            "pub_ref_train_all": _cnt(tr_all),
            "pub_ref_train_excl_envnp": _cnt(tr_no_envnp),
            "pub_ref_extlib_gnps_clean": _cnt(ext_keys),
            "pub_ref_massbank_harm": _cnt(mb_keys),
            "pub_ref_np_table_ext": _cnt(np_ext_keys),
            "pub_ref_any_raw": _cnt(pub_any_ref),
            "pub_ref_any_excl_envnp": _cnt(pub_any_ref_noenv),
            "pub_extlib_sources_overlap": ext_sources_overlap.get(name, {}),
            "our_ref_main": _cnt(our_ref_keys),
            "our_ref_metasci": _cnt(our_metasci_keys),
            "our_ref_any_raw": _cnt(our_any_ref),
            "our_anacross_refs": _cnt(our_anacross_keys),
            "pub_pool_710k": _cnt(pub_pool710k),
            "pub_pool_extra_bio_coco_pcl": _cnt(pub_extra_pools),
            "pub_pool_pc105m": _cnt(pub_pc105m_hits),
            "pub_pool_any": _cnt(pub_any_pool),
            "our_index_any": _cnt(our_index_hits),
            "our_index_coconut": _cnt(our_index_coco_hits),
            "in_pub_pool_not_our_index": sum(1 for ks in mols if bool(ks & pub_any_pool) and not bool(ks & our_index_hits)),
            "in_our_index_not_pub_pool": sum(1 for ks in mols if bool(ks & our_index_hits) and not bool(ks & pub_any_pool)),
        }

    out = {
        "schema_version": "w18d_leakage_audit/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "library_sizes": {
            "train_parquet_unique_ik14": len(tr_all),
            "extlib_gnps_clean_unique_ik14": len(ext_keys),
            "extlib_nist_excluded_rows": ext_nist_count,
            "massbank_harmonized_unique_ik14": len(mb_keys),
            "np_table_ext_unique_ik14": len(np_ext_keys),
            "pub_pool_710k_unique_ik14": len(pub_pool710k),
            "our_reference_unique_keys": len(our_ref_keys),
            "our_metasci_unique_ik14": len(our_metasci_keys),
        },
        "per_dataset": per_ds,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[leakage] Wrote {OUT_PATH} in {out['elapsed_s']}s", flush=True)
    for name, r in per_ds.items():
        print(
            f"  {name:22s} (n={r['n_molecules']:4d}) | pub_ref={r['pub_ref_any_raw']:4d} "
            f"(tr={r['pub_ref_train_all']:4d}, ext={r['pub_ref_extlib_gnps_clean']:3d}, mb={r['pub_ref_massbank_harm']:3d}) "
            f"| our_ref={r['our_ref_any_raw']:4d} | pub_pool={r['pub_pool_any']:4d} vs our_idx={r['our_index_any']:4d} "
            f"(pub_only={r['in_pub_pool_not_our_index']:3d}, our_only={r['in_our_index_not_pub_pool']:3d})",
            flush=True,
        )


if __name__ == "__main__":
    main()
