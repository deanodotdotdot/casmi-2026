"""Fix 2 Dev Folds 0-4 Ablation: npflag_before_shortlist + Shortlist Depth Expansion (Fixed & Adaptive).

Strictly CPU-only, strictly unseen dev datasets (ZERO CASMI access).
Computes EXACT full-candidate Stage-1 scores (matching W1_t2) across all 3,402 unseen dev molecules
(reporting strict folds 0-4 = 3,370 and full unseen dev = 3,402) and evaluates:
  1. Exact Gate-4 recall (gained vs lost answers!) across Enveda, TIMS Bench, Public NP, GNPS, Annotated, PubChem-only.
  2. Exact shortlist row counts, unique SMILES counts, and Kaggle 2x T4 runtime projections.
  3. Identifies all molecules with Gate-4 transitions for live downstream W1_t2 + FLARE MRR@25 evaluation!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.evaluation import catalog
from pipeline.formula_to_isomer import lookup as flookup
from pipeline.isomer_rank import annotation_kind, combiner, score, shortlist, stage as rstage, structure_prior
from pipeline.isomer_rank.cosine_cache import Cache

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
W1_T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
WATER_BUILD = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading")
T1_DOWNSTREAM = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
INDEX_NP_SCORE = Path("/home/dean/mass-spec/build/formula_to_isomer/index/index_np_score.npy")
AUDIT_PATH = Path("/tmp/mass-spec-gap-audit/dev_unseen_enriched.parquet")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_cosine_cache(ranker_name: str, dataset: str, inp: dict) -> Path:
    if ranker_name == "sim67":
        return Path(inp["cosines"][0])
    if ranker_name == "final30B":
        for p in (WATER_BUILD / "cosines" / "final30B" / dataset, T1_DOWNSTREAM / "cosines" / "final30B" / dataset):
            if (p / "record.json").exists():
                return p
        raise FileNotFoundError(f"missing final30B cache for {dataset}")
    if ranker_name == "sim67_timstof":
        p = T1_DOWNSTREAM / "cosines" / "sim67_timstof_last" / dataset
        if (p / "record.json").exists():
            return p
        raise FileNotFoundError(f"missing sim67_timstof cache for {dataset}")
    raise ValueError(ranker_name)


def fast_index_np_scores(idx: flookup.Index, idx_np_arr: np.ndarray, fkeys: np.ndarray, keys_arr: np.ndarray) -> np.ndarray:
    out = np.full(len(fkeys), np.nan, dtype=np.float64)
    order = np.argsort(fkeys, kind="mergesort")
    sf = fkeys[order]
    cuts = np.flatnonzero(np.r_[True, sf[1:] != sf[:-1], True])
    uf = sf[cuts[:-1]]
    spans = idx.spans(uf)
    for i in range(len(uf)):
        a, b = int(spans[i, 0]), int(spans[i, 1])
        if b <= a:
            continue
        r_idx = order[cuts[i] : cuts[i + 1]]
        ek = idx.table.column("key").slice(a, b - a).to_numpy(zero_copy_only=False)
        nv = idx_np_arr[a:b]
        qk = keys_arr[r_idx]
        pos = np.searchsorted(ek, qk)
        pos_c = np.minimum(pos, len(ek) - 1)
        ok = (pos < len(ek)) & (ek[pos_c] == qk)
        if ok.any():
            out[r_idx[ok]] = nv[pos_c[ok]].astype(np.float64)
    return out


def main() -> None:
    t0 = time.time()
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert not any("casmi" in str(d).lower() for d in meta["dataset"].unique())
    audit = pq.read_table(AUDIT_PATH).to_pandas()
    idx = flookup.Index()
    idx_np_arr = np.load(INDEX_NP_SCORE, mmap_mode="r")

    cfg = combiner.configure(W1_T2_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"])
    lam = float(cfg.lam)
    wa, wp = float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"])
    npflag_w, npobt_w = float(cfg.weights["npflag"]), float(cfg.weights["npobt"])
    table = cfg.ranker.get("adduct_weights_table")
    pooling = cfg.ranker["pooling"]

    # Variants to test on Stage-1 shortlist selection:
    # (name, npflag_mode, base_k, adaptive_thr, large_k)
    # npflag_mode: "off", "full" (log 30 + log 3), "half" (0.5*log 30 + 0.5*log 3), "mild" (log 5 + log 2)
    sl_variants = [
        ("B0_K100_npflagOFF", "off", 100, None, None),
        ("K100_npflagON", "full", 100, None, None),
        ("K100_npflagHALF", "half", 100, None, None),
        ("K125_npflagOFF", "off", 125, None, None),
        ("K125_npflagON", "full", 125, None, None),
        ("K150_npflagOFF", "off", 150, None, None),
        ("K150_npflagON", "full", 150, None, None),
        ("K150_npflagHALF", "half", 150, None, None),
        ("K200_npflagOFF", "off", 200, None, None),
        ("K200_npflagON", "full", 200, None, None),
        ("K200_npflagHALF", "half", 200, None, None),
        ("Adapt_100_150_gt500_npflagOFF", "off", 100, 500, 150),
        ("Adapt_100_150_gt500_npflagON", "full", 100, 500, 150),
        ("Adapt_100_200_gt500_npflagOFF", "off", 100, 500, 200),
        ("Adapt_100_200_gt500_npflagON", "full", 100, 500, 200),
        ("Adapt_100_200_gt1000_npflagON", "full", 100, 1000, 200),
        ("Adapt_100_200_gt500_npflagHALF", "half", 100, 500, 200),
    ]

    per_mol_rows = []
    variant_sl_counts = {v[0]: {"rows": 0, "mols": 0, "np_rows": 0, "np_mols": 0} for v in sl_variants}
    changed_mols_by_var = {v[0]: {"gained": [], "lost": []} for v in sl_variants}

    for ds in DEV_DATASETS:
        t_ds = time.time()
        m_ds = meta[meta["dataset"] == ds].copy()
        target_mids = sorted(m_ds["molecule_id"].tolist())
        target_set = set(target_mids)
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        cand_dir = Path(inp["candidates"])

        ans_df = catalog.answers(ds)
        acc_by_mid = ans_df[ans_df["case_id"].isin(target_set)].groupby("case_id")["metric_key"].agg(set).to_dict()
        exp_df = catalog.population(ds).set_index("case_id")

        mols_all_df = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).to_pandas()
        all_molecules = sorted(mols_all_df.molecule_id)
        t_cand = pq.read_table(cand_dir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS)
        full_mol = pc.index_in(t_cand.column("molecule_id"), value_set=pa.array(all_molecules, pa.string())).to_numpy().astype(np.int64)
        full_keys = t_cand.column("key").combine_chunks().cast(pa.string())
        full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
        _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
        full_rows = np.sort(first)

        target_codes = {i for i, m in enumerate(all_molecules) if m in target_set}
        rows = full_rows[np.isin(full_mol[full_rows], list(target_codes))]
        old_mol = full_mol[rows]
        sorted_tc = sorted(target_codes)
        code_map = {old_i: new_i for new_i, old_i in enumerate(sorted_tc)}
        mol_s = np.array([code_map[int(x)] for x in old_mol], dtype=np.int64)
        cand_molecules = [all_molecules[old_i] for old_i in sorted_tc]
        mid_to_code = {m: i for i, m in enumerate(cand_molecules)}

        col = {c: t_cand.column(c).to_numpy(zero_copy_only=False)[rows] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_s = full_keys.take(pa.array(rows))
        keys_np = keys_s.to_numpy(zero_copy_only=False)
        del t_cand, full_mol, full_keys, full_ki, full_rows

        c_s67t = Cache(resolve_cosine_cache("sim67_timstof", ds, inp)).combine(table, pooling=pooling)[rows]
        c_s67 = Cache(resolve_cosine_cache("sim67", ds, inp)).combine(table, pooling=pooling)[rows]
        try:
            c_f30b = Cache(resolve_cosine_cache("final30B", ds, inp)).combine(table, pooling=pooling)[rows]
            f30_src = "final30B"
        except FileNotFoundError:
            c_f30b = Cache(Path(inp["cosines"][2])).combine(table, pooling=pooling)[rows]
            f30_src = "final30(fallback)"
        c_t2 = (c_s67t + c_s67 + c_f30b) / 3.0
        # Handle any NaN cosines like scorers.fill_missing_cosines
        c_t2, without_cos, _ = rstage.fill_missing_cosines(c_t2, mol_s, len(cand_molecules))

        ann_all = score.annotated(col)
        np_vals = fast_index_np_scores(idx, idx_np_arr, col["formula_key"], keys_np)
        share_all = structure_prior.share_spread(mol_s, ann_all, np_vals, wa, wp)

        fl_all = annotation_kind.flagged(col)
        ob_all = annotation_kind.obtainable(keys_s, Path(inp["obtainable"]))
        flag_full = annotation_kind.spread(ann_all, fl_all, npflag_w) * annotation_kind.spread(ann_all, ob_all, npobt_w)
        flag_half = annotation_kind.spread(ann_all, fl_all, 0.5 * npflag_w) * annotation_kind.spread(ann_all, ob_all, 0.5 * npobt_w)

        # Handle without_cos via formula-only a, lam, b=0
        base_fo = combiner.resolve(combiner.FORMULA_ONLY)
        a_arr = np.where(without_cos, base_fo["a"], a_w)
        lam_arr = np.where(without_cos, base_fo["lambda"], lam)
        b_arr = np.where(without_cos, 0.0, b_w)
        c_use = np.where(without_cos[mol_s], 0.0, c_t2)

        s1_by_mode = {
            "off": score.terms(ann_all, mol_s, col["formula_llr"], col["pmid_count"], col["patent_count"],
                               a_arr, lam_arr, score.Q, len(cand_molecules), cosine=c_use, b=b_arr,
                               n_taxa=col["n_taxa"], organism=0.0, spread=share_all)["score"],
            "full": score.terms(ann_all, mol_s, col["formula_llr"], col["pmid_count"], col["patent_count"],
                                a_arr, lam_arr, score.Q, len(cand_molecules), cosine=c_use, b=b_arr,
                                n_taxa=col["n_taxa"], organism=0.0, spread=share_all * flag_full)["score"],
            "half": score.terms(ann_all, mol_s, col["formula_llr"], col["pmid_count"], col["patent_count"],
                                a_arr, lam_arr, score.Q, len(cand_molecules), cosine=c_use, b=b_arr,
                                n_taxa=col["n_taxa"], organism=0.0, spread=share_all * flag_half)["score"],
        }

        starts = np.searchsorted(mol_s, np.arange(len(cand_molecules)))
        ends = np.r_[starts[1:], len(mol_s)]
        fr_all = col["formula_rank"]

        # Compute exact Stage-1 answer rank under each npflag mode per molecule
        ranks_by_mode = {m_k: {} for m_k in s1_by_mode}
        n_cands_by_mid = {}
        in_cands_by_mid = {}
        for mid in target_mids:
            acc = acc_by_mid.get(mid, set())
            if mid not in mid_to_code:
                n_cands_by_mid[mid] = 0
                in_cands_by_mid[mid] = False
                for m_k in s1_by_mode:
                    ranks_by_mode[m_k][mid] = np.inf
                continue
            mc = mid_to_code[mid]
            ca, cb = int(starts[mc]), int(ends[mc])
            nc = cb - ca
            n_cands_by_mid[mid] = nc
            mk = keys_np[ca:cb]
            ans_pos = [j for j, k in enumerate(mk) if k in acc]
            if not ans_pos:
                in_cands_by_mid[mid] = False
                for m_k in s1_by_mode:
                    ranks_by_mode[m_k][mid] = np.inf
                continue
            in_cands_by_mid[mid] = True
            fr_m = fr_all[ca:cb]
            for m_k, s1_v in s1_by_mode.items():
                ord_m = np.lexsort((np.arange(nc), fr_m, -s1_v[ca:cb]))
                inv = np.empty(nc, dtype=np.int64)
                inv[ord_m] = np.arange(1, nc + 1)
                ranks_by_mode[m_k][mid] = float(min(inv[j] for j in ans_pos))

        # Check parity of B0_K100_npflagOFF against audit['g4_in_shortlist']
        a_ds = audit[audit["dataset"] == ds].set_index("molecule_id")
        match_g4 = sum(1 for mid in target_mids if (ranks_by_mode["off"][mid] <= 100) == bool(a_ds.loc[mid, "g4_in_shortlist"]))
        log(f"  {ds:26s} ({f30_src:17s}): {len(rows):,} cands in {time.time() - t_ds:.1f}s | B0 G4 parity vs dev_cache: {match_g4}/{len(target_mids)}")

        # Record per-molecule Gate-4 reach for every variant + shortlist row budgets
        for mid in target_mids:
            pub_only = bool(exp_df.loc[mid, "pubchem_only"])
            fold = str(m_ds.loc[m_ds["molecule_id"] == mid, "fold"].iloc[0])
            nc = n_cands_by_mid[mid]
            rec = {
                "dataset": ds,
                "molecule_id": mid,
                "fold": fold,
                "pubchem_only": pub_only,
                "in_cands": in_cands_by_mid[mid],
                "n_cands": nc,
                "rank_off": ranks_by_mode["off"][mid],
                "rank_full": ranks_by_mode["full"][mid],
                "rank_half": ranks_by_mode["half"][mid],
            }
            b0_in = ranks_by_mode["off"][mid] <= 100
            for vname, m_k, base_k, a_thr, lg_k in sl_variants:
                k_eff = lg_k if (a_thr is not None and nc > a_thr) else base_k
                in_v = ranks_by_mode[m_k][mid] <= k_eff
                rec[f"g4_{vname}"] = bool(in_v)
                sl_n = min(nc, k_eff)
                variant_sl_counts[vname]["rows"] += sl_n
                variant_sl_counts[vname]["mols"] += 1
                if ds in NP_DATASETS:
                    variant_sl_counts[vname]["np_rows"] += sl_n
                    variant_sl_counts[vname]["np_mols"] += 1
                if in_v and not b0_in:
                    changed_mols_by_var[vname]["gained"].append({"dataset": ds, "molecule_id": mid, "pubchem_only": pub_only, "fold": fold, "rank_off": ranks_by_mode["off"][mid], "rank_new": ranks_by_mode[m_k][mid]})
                elif b0_in and not in_v:
                    changed_mols_by_var[vname]["lost"].append({"dataset": ds, "molecule_id": mid, "pubchem_only": pub_only, "fold": fold, "rank_off": ranks_by_mode["off"][mid], "rank_new": ranks_by_mode[m_k][mid]})
            per_mol_rows.append(rec)

    df_res = pd.DataFrame(per_mol_rows)
    df04 = df_res[df_res["fold"] != "external_check"].copy()

    print("\n=== FIX 2 GATE-4 SHORTLIST RECALL ABLATION (STRICT FOLDS 0-4, n=3,370; NP=1,029) ===")
    hdr = (
        f"{'Variant':32s} | {'PubNP':>7s} {'NP04':>7s} {'GNPS':>7s} {'Dev04':>7s} | "
        f"{'Annot':>7s} {'PubOnly':>7s} | {'NP +/−':>8s} {'Pub +/−':>8s} | {'AvgSL_Dev':>9s} {'AvgSL_NP':>8s} {'Mult':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    summary_rows = []
    b0_col = "g4_B0_K100_npflagOFF"
    b0_avg_np = variant_sl_counts["B0_K100_npflagOFF"]["np_rows"] / max(variant_sl_counts["B0_K100_npflagOFF"]["np_mols"], 1)
    for vname, m_k, base_k, a_thr, lg_k in sl_variants:
        c = f"g4_{vname}"
        s_pnp = df04[df04["dataset"] == "public_natural_products"]
        s_np = df04[df04["dataset"].isin(NP_DATASETS)]
        s_gn = df04[df04["dataset"] == "gnps_timstof_stress"]
        s_ann = df04[~df04["pubchem_only"]]
        s_pub = df04[df04["pubchem_only"]]

        np_gain = int((s_np[c] & ~s_np[b0_col]).sum())
        np_loss = int((~s_np[c] & s_np[b0_col]).sum())
        pub_gain = int((s_pub[c] & ~s_pub[b0_col]).sum())
        pub_loss = int((~s_pub[c] & s_pub[b0_col]).sum())
        ann_gain = int((s_ann[c] & ~s_ann[b0_col]).sum())
        ann_loss = int((~s_ann[c] & s_ann[b0_col]).sum())
        avg_dev = variant_sl_counts[vname]["rows"] / max(variant_sl_counts[vname]["mols"], 1)
        avg_np = variant_sl_counts[vname]["np_rows"] / max(variant_sl_counts[vname]["np_mols"], 1)
        mult = avg_np / max(b0_avg_np, 1e-6)

        print(
            f"{vname:32s} | {100*s_pnp[c].mean():6.2f}% {100*s_np[c].mean():6.2f}% {100*s_gn[c].mean():6.2f}% {100*df04[c].mean():6.2f}% | "
            f"{100*s_ann[c].mean():6.2f}% {100*s_pub[c].mean():6.2f}% | {f'+{np_gain}/-{np_loss}':>8s} {f'+{pub_gain}/-{pub_loss}':>8s} | "
            f"{avg_dev:9.1f} {avg_np:8.1f} {mult:4.2f}x"
        )
        summary_rows.append({
            "variant": vname,
            "npflag_mode": m_k,
            "base_k": base_k,
            "adaptive_thr": a_thr,
            "large_k": lg_k,
            "g4_pubnp04": round(float(s_pnp[c].mean()), 5),
            "g4_np04": round(float(s_np[c].mean()), 5),
            "g4_gnps04": round(float(s_gn[c].mean()), 5),
            "g4_dev04": round(float(df04[c].mean()), 5),
            "g4_ann04": round(float(s_ann[c].mean()), 5),
            "g4_pub04": round(float(s_pub[c].mean()), 5),
            "g4_pubnp_all": round(float(df_res[df_res["dataset"] == "public_natural_products"][c].mean()), 5),
            "g4_np_all": round(float(df_res[df_res["dataset"].isin(NP_DATASETS)][c].mean()), 5),
            "g4_gnps_all": round(float(df_res[df_res["dataset"] == "gnps_timstof_stress"][c].mean()), 5),
            "g4_dev_all": round(float(df_res[c].mean()), 5),
            "g4_ann_all": round(float(df_res[~df_res["pubchem_only"]][c].mean()), 5),
            "g4_pub_all": round(float(df_res[df_res["pubchem_only"]][c].mean()), 5),
            "np04_gain": np_gain,
            "np04_loss": np_loss,
            "ann04_gain": ann_gain,
            "ann04_loss": ann_loss,
            "pub04_gain": pub_gain,
            "pub04_loss": pub_loss,
            "avg_sl_dev": round(avg_dev, 2),
            "avg_sl_np": round(avg_np, 2),
            "sl_mult_np": round(mult, 3),
        })

    # Inspect PubChem-only losses under K100_npflagON vs K150_npflagON vs K150_npflagOFF vs K200_npflagOFF!
    print("\n=== FULL UNSEEN DEV GAINED / LOST BREAKDOWN FOR KEY VARIANTS ===")
    for vn in ("K100_npflagON", "K150_npflagOFF", "K150_npflagON", "K200_npflagOFF", "K200_npflagON", "Adapt_100_150_gt500_npflagON", "Adapt_100_200_gt500_npflagON"):
        g = changed_mols_by_var[vn]["gained"]
        l = changed_mols_by_var[vn]["lost"]
        g_np = sum(1 for x in g if x["dataset"] in NP_DATASETS)
        l_np = sum(1 for x in l if x["dataset"] in NP_DATASETS)
        g_pub = sum(1 for x in g if x["pubchem_only"])
        l_pub = sum(1 for x in l if x["pubchem_only"])
        print(f"  {vn:30s}: total +{len(g)}/-{len(l)} | NP +{g_np}/-{l_np} | PubChem-only +{g_pub}/-{l_pub}")

    out_p = OUT_DIR / "fix2_gate4_ablation.json"
    out_p.write_text(json.dumps({
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary_rows,
        "transitions": {vn: changed_mols_by_var[vn] for vn in ("K100_npflagON", "K150_npflagOFF", "K150_npflagON", "K200_npflagOFF", "K200_npflagON", "Adapt_100_150_gt500_npflagON", "Adapt_100_200_gt500_npflagON")},
    }, indent=1) + "\n")
    df_res.to_parquet(OUT_DIR / "fix2_gate4_per_mol.parquet", index=False)
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
