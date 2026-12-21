"""Fix 2 Downstream W1_t2 + FLARE MRR@25 Ablation on Unseen Dev Folds 0-4.

Strictly CPU-only, strictly unseen dev datasets (ZERO CASMI access).
For ALL 86 Gate-4 transition molecules across Public NP (19) and GNPS (67) PLUS 60 non-transition
molecules (30 Enveda + 30 Public NP with >150 candidates) to check non-transition stability:
  - Scores the union of all Fix 2 candidate shortlists using REAL s3_arm3.pt + s2_neg.pt
    (reusing read-only stores first, simulating only missing SMILES), REAL flare_v1_last.pt,
    REAL frag_water, loss, and substructure analogue terms!
  - Verifies exact B0 parity against dev_cache + dev_unseen_flare_scores.parquet.
  - Computes exact downstream W1_t2 + FLARE MRR@25 (both nolib and with Fix 1 continuous library)
    and 10,000-bootstrap paired 95% CIs across all 3,370 unseen dev folds 0-4 molecules,
    plus exact Kaggle 2x T4 runtime projections!
"""
from __future__ import annotations

import json
import sys
import tempfile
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
from pipeline.flare import scorer as fls
from pipeline.formula_rank.stage import sha256
from pipeline.formula_to_isomer import lookup as flookup
from pipeline.glacier._chem import normalize_smiles
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    score,
    scorers,
    shortlist,
    simulated,
    stage as rstage,
    structure_prior,
)
from pipeline.isomer_rank.cosine_cache import Cache

W1_T2_SET = "ranker-mean-of-three-sim67timstof-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
FLARE_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
WATER_BUILD = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading")
T1_DOWNSTREAM = Path("/home/dean/mass-spec-exp-timstof-downstream/build/timstof_downstream")
S3_CKPT = Path("/home/dean/mass-spec/build/glacier/s3_arm3.pt")
S2_NEG_CKPT = Path("/home/dean/mass-spec/build/glacier/s2_neg.pt")
FLARE_CKPT = Path("/home/dean/mass-spec/build/flare/flare_v1_last.pt")
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
DEV_NEG_PARQUET = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
NEG_DELTA_PARQUET = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
INDEX_NP_SCORE = Path("/home/dean/mass-spec/build/formula_to_isomer/index/index_np_score.npy")
OUT_DIR = ROOT / "pipeline" / "results" / "high_roi_fixes"
CUT = 25
BOOT = 10000

VARIANTS = [
    ("B0_K100_npflagOFF", "off", 100, None, None),
    ("K100_npflagON", "full", 100, None, None),
    ("K100_npflagHALF", "half", 100, None, None),
    ("K150_npflagOFF", "off", 150, None, None),
    ("K150_npflagON", "full", 150, None, None),
    ("K150_npflagHALF", "half", 150, None, None),
    ("K200_npflagOFF", "off", 200, None, None),
    ("K200_npflagON", "full", 200, None, None),
    ("K200_npflagHALF", "half", 200, None, None),
    ("Adapt_100_150_gt500_npflagOFF", "off", 100, 500, 150),
    ("Adapt_100_150_gt500_npflagON", "full", 100, 500, 150),
    ("Adapt_100_200_gt500_npflagOFF", "off", 100, 500, 200),
    ("Adapt_100_200_gt500_npflagHALF", "half", 100, 500, 200),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_cosine_cache(ranker_name: str, dataset: str, inp: dict) -> Path:
    if ranker_name == "sim67":
        return Path(inp["cosines"][0])
    if ranker_name == "final30B":
        for p in (WATER_BUILD / "cosines" / "final30B" / dataset, T1_DOWNSTREAM / "cosines" / "final30B" / dataset):
            if (p / "record.json").exists():
                return p
        return Path(inp["cosines"][2])
    if ranker_name == "sim67_timstof":
        return T1_DOWNSTREAM / "cosines" / "sim67_timstof_last" / dataset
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


def load_neg_master() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    out = {}
    for p in (DEV_NEG_PARQUET, NEG_DELTA_PARQUET):
        if not p.exists():
            continue
        t = pq.read_table(p, columns=["glacier_smiles", "adduct", "energy", "instrument", "mz", "intensity"])
        for gs, ad, ev, inst, mz, it in zip(
            t.column("glacier_smiles").to_pylist(),
            t.column("adduct").to_pylist(),
            t.column("energy").to_pylist(),
            t.column("instrument").to_pylist(),
            t.column("mz").to_pylist(),
            t.column("intensity").to_pylist(),
        ):
            out[(gs, ad, float(ev), inst)] = (np.asarray(mz, np.float32), np.asarray(it, np.float32))
    return out


def export_neg_store_for_subset(
    smis_by_mol: dict[int, set[str]],
    s2k: dict[str, str],
    mols: list[str],
    spectra_path: Path,
    neg_master: dict,
    out_root: Path,
    neg_sha: str,
) -> Path:
    sp_routed, _ = simulated.query_spectra_routed(
        spectra_path, mols, null_policy="merge204060", merge_mode="bpi",
        energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF",
    )
    want_by_key: dict[tuple[str, float, str], set[str]] = {}
    for mc, smis in smis_by_mol.items():
        for entry in sp_routed.get(mc, ()):
            if entry[4] == "N":
                for ev, _ in entry[5]:
                    want_by_key.setdefault((entry[6], float(ev), entry[7]), set()).update(smis)
    all_smis = set().union(*want_by_key.values()) if want_by_key else set()
    gmap = {s: normalize_smiles(s) for s in all_smis}
    for (ad, ev, inst), smis in sorted(want_by_key.items()):
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        d = out_root / atag / inst / etag
        d.mkdir(parents=True, exist_ok=True)
        # Only write rows that exist in neg_master so missing ones get live-simulated by glacier_routed!
        sm_hit, mzs, its, pms = [], [], [], []
        for s in sorted(smis):
            g = gmap[s]
            v = neg_master.get((g, ad, ev, inst)) if g else None
            if v is not None:
                sm_hit.append(s)
                mzs.append(v[0])
                its.append(v[1])
                pms.append(len(v[0]))
        if not sm_hit:
            continue
        tbl = pa.table({
            "molecule_key": pa.array([s2k.get(s, "") for s in sm_hit], pa.string()),
            "smiles": pa.array(sm_hit, pa.string()),
            "glacier_smiles": pa.array([gmap[s] or "" for s in sm_hit], pa.string()),
            "adduct": pa.array([ad] * len(sm_hit), pa.string()),
            "energy": pa.array([float(ev)] * len(sm_hit), pa.float64()),
            "instrument": pa.array([inst] * len(sm_hit), pa.string()),
            "mz": pa.array(mzs, pa.list_(pa.float32())),
            "intensity": pa.array(its, pa.list_(pa.float32())),
            "peaks_merged": pa.array(pms, pa.int32()),
            "error": pa.array([""] * len(sm_hit), pa.string()),
        }).replace_schema_metadata({"glacier_sha256": neg_sha, "adduct": ad, "energy": str(float(ev)), "instrument": inst})
        pq.write_table(tbl, d / "part-00000.parquet", compression="zstd")
        (d / "record.json").write_text(json.dumps({
            "contract": "simulations/v1", "checkpoint_sha256": neg_sha, "adduct": ad, "energy_ev": float(ev), "instrument": inst,
        }))
    return out_root


def shortlist_indices_adaptive(mol: np.ndarray, s1: np.ndarray, fr: np.ndarray, base_k: int, thr: int | None, large_k: int | None) -> np.ndarray:
    perm, _ = score.order(mol, s1, fr, None)
    pm = mol[perm]
    starts = np.searchsorted(pm, pm)
    rank = np.arange(len(perm)) - starts
    if thr is None or large_k is None:
        return np.sort(perm[rank < base_k])
    n_mol = int(mol.max()) + 1 if len(mol) else 0
    cnt = np.bincount(mol, minlength=n_mol)
    cap = np.where(cnt > int(thr), int(large_k), int(base_k))
    return np.sort(perm[rank < cap[pm]])


def rr_from_scores(mol: np.ndarray, total: np.ndarray, fr: np.ndarray, is_ans: np.ndarray, n_mol: int) -> np.ndarray:
    perm, _ = score.order(mol, np.nan_to_num(total, nan=-1e9), fr, None, score.CUTOFF)
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    rr = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        a_i, b_i = int(starts[mi]), int(ends[mi])
        for k_i, r_i in enumerate(perm[a_i : min(b_i, a_i + CUT)]):
            if is_ans[r_i]:
                rr[mi] = 1.0 / (k_i + 1)
                break
    return rr


def paired_ci(base: np.ndarray, var: np.ndarray, rng: np.random.Generator) -> dict:
    x = var - base
    if len(x) == 0:
        return {"n": 0, "base": 0.0, "var": 0.0, "delta": 0.0, "ci": [0.0, 0.0], "better": 0, "worse": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(1)
        ci = [round(float(np.quantile(boot, 0.025)), 5), round(float(np.quantile(boot, 0.975)), 5)]
    return {
        "n": int(len(x)),
        "base": round(float(base.mean()), 5),
        "var": round(float(var.mean()), 5),
        "delta": round(float(x.mean()), 5),
        "ci": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
    }


def main() -> None:
    t0 = time.time()
    g4_df = pd.read_parquet(OUT_DIR / "fix2_gate4_per_mol.parquet")
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    fl_all = pq.read_table(FLARE_SCORES).to_pandas()
    assert not any("casmi" in str(d).lower() for d in meta["dataset"].unique())

    # 1. Compute exact B0 (W1_t2 + FLARE, nolib) per-molecule RR across all 3,370 dev folds 0-4 from dev_cache!
    cfg = combiner.configure(W1_T2_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w, b_w, c_w = float(cfg.weights["formula"]), float(cfg.weights["cosine"]), float(cfg.weights["glacier"])
    f_w, l_w, an_w = float(cfg.weights["frag"]), float(cfg.weights["loss"]), float(cfg.weights["ana"])
    lam = float(cfg.lam)
    wa, wp = float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"])
    npflag_w, npobt_w = float(cfg.weights["npflag"]), float(cfg.weights["npobt"])

    b0_rr_map: dict[tuple[str, str], float] = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress"):
        dc = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        fl = fl_all[fl_all["dataset"] == ds].reset_index(drop=True)
        assert len(dc) == len(fl)
        mols = sorted(dc["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_a = dc["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = dc["in_shortlist"].to_numpy(bool)
        sl_idx = np.flatnonzero(in_sl)
        t2_cos = (dc["cos_sim67"] + dc["cos_sim67_timstof"] + dc["cos_final30b"]).to_numpy(np.float64) / 3.0
        fl_raw = fl["flare_score"].to_numpy(np.float64)
        cos_bl, _ = fls.blend_shortlist_cosines(
            t2_cos, mol_a, sl_idx, fl_raw[sl_idx], len(mols),
            weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
        )
        g_term = np.where(dc["has_glacier"].to_numpy(bool), c_w * dc["glacier_hybrid"].to_numpy(np.float64), 0.0)
        tot = (dc["prior"].to_numpy(np.float64) + a_w * dc["formula_llr"].to_numpy(np.float64) + b_w * cos_bl
               + g_term + dc["frag"].to_numpy(np.float64) + dc["ana"].to_numpy(np.float64))
        rrs = rr_from_scores(mol_a, tot, dc["formula_rank"].to_numpy(np.int64), dc["is_answer"].to_numpy(bool), len(mols))
        for mi, mid in enumerate(mols):
            b0_rr_map[(ds, mid)] = float(rrs[mi])

    # 2. Pick ALL 86 transition molecules (folds 0-4) + 60 non-transition stability molecules (30 Env + 30 PubNP with >150 cands)!
    f04_mask = g4_df["fold"].values != "external_check"
    b0_col = g4_df["g4_B0_K100_npflagOFF"].values
    any_diff = np.zeros(len(g4_df), dtype=bool)
    for vn, _, _, _, _ in VARIANTS[1:]:
        any_diff |= (g4_df[f"g4_{vn}"].values != b0_col)

    trans_df = g4_df[f04_mask & any_diff].copy()
    non_trans_env = g4_df[f04_mask & (~any_diff) & (g4_df["dataset"] == "enveda_natural_products") & (g4_df["n_cands"] > 150)].sort_values("molecule_id").head(30)
    non_trans_pnp = g4_df[f04_mask & (~any_diff) & (g4_df["dataset"] == "public_natural_products") & (g4_df["n_cands"] > 150) & b0_col].sort_values("molecule_id").head(30)
    eval_sub = pd.concat([trans_df, non_trans_env, non_trans_pnp], ignore_index=True)
    is_trans_set = set(zip(trans_df["dataset"], trans_df["molecule_id"]))
    log(f"Selected {len(trans_df)} transition mols + {len(non_trans_env)} Env + {len(non_trans_pnp)} PubNP non-transition stability mols = {len(eval_sub)} total")

    idx = flookup.Index()
    idx_np_arr = np.load(INDEX_NP_SCORE, mmap_mode="r")
    neg_master = load_neg_master()
    neg_sha = sha256(S2_NEG_CKPT)

    # Store per-variant updated RRs for evaluated subset
    var_rr_updates: dict[str, dict[tuple[str, str], float]] = {v[0]: {} for v in VARIANTS}
    parity_checks = []
    non_trans_drifts: dict[str, list[float]] = {v[0]: [] for v in VARIANTS}

    with tempfile.TemporaryDirectory(prefix="fix2_eval_") as td:
        td_path = Path(td)
        for ds in ("enveda_natural_products", "public_natural_products", "gnps_timstof_stress"):
            sub_ds = eval_sub[eval_sub["dataset"] == ds]
            if len(sub_ds) == 0:
                continue
            target_mols = sorted(sub_ds["molecule_id"].tolist())
            t_ds = time.time()
            log(f"=== Scoring {ds}: {len(target_mols)} molecules across all 13 Fix 2 variants ===")
            inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
            cand_dir = Path(inp["candidates"])
            spectra_path = Path(inp["spectra"])
            accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

            # Read candidate rows ONLY for target_mols (keeping original candidate row indices for cosine cache lookup!)
            all_mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
            t_full = pq.read_table(cand_dir / "candidates.parquet", columns=rstage.CANDIDATE_COLUMNS)
            fm_all = pc.index_in(t_full.column("molecule_id"), value_set=pa.array(all_mols, pa.string())).to_numpy().astype(np.int64)
            fk_all = t_full.column("key").combine_chunks().cast(pa.string())
            fki_all = pc.dictionary_encode(fk_all).indices.to_numpy().astype(np.int64)
            _, first = np.unique(fm_all * (int(fki_all.max()) + 1 if len(fki_all) else 1) + fki_all, return_index=True)
            frows = np.sort(first)
            tset = set(target_mols)
            tcodes = {i for i, m in enumerate(all_mols) if m in tset}
            keep_mask = np.isin(fm_all[frows], list(tcodes))
            rows = frows[keep_mask]  # original candidates.parquet row indices!
            cmap = {oi: ni for ni, oi in enumerate(sorted(tcodes))}
            mol = np.array([cmap[int(x)] for x in fm_all[rows]], dtype=np.int64)
            n_mol = len(target_mols)
            col = {c: t_full.column(c).to_numpy(zero_copy_only=False)[rows] for c in rstage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
            keys = fk_all.take(pa.array(rows))
            keys_np = keys.to_numpy(zero_copy_only=False)
            del t_full, fm_all, fk_all, fki_all, frows

            is_ans = np.array([k in accepted.get(target_mols[m], ()) for m, k in zip(mol, keys_np)], dtype=bool)
            ann = score.annotated(col)
            np_vals = fast_index_np_scores(idx, idx_np_arr, col["formula_key"].astype(np.uint64), keys_np)
            share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)
            fl_flag = annotation_kind.flagged(col)
            ob_flag = annotation_kind.obtainable(keys, Path(inp["obtainable"]))
            flag_full = annotation_kind.spread(ann, fl_flag, npflag_w) * annotation_kind.spread(ann, ob_flag, npobt_w)
            flag_half = annotation_kind.spread(ann, fl_flag, 0.5 * npflag_w) * annotation_kind.spread(ann, ob_flag, 0.5 * npobt_w)

            # Final prior always includes full share * flag_full
            prior_final = score.prior(ann, mol, col["pmid_count"], col["patent_count"], lam, score.Q, n_mol,
                                      n_taxa=col["n_taxa"], organism=0.0, spread=share * flag_full)

            # Ranker cosines (W1_t2 ensemble)
            table = cfg.ranker.get("adduct_weights_table")
            pooling = cfg.ranker["pooling"]
            c_parts = []
            for rn in ("sim67", "sim67_timstof", "final30B"):
                cp = resolve_cosine_cache(rn, ds, inp)
                c_parts.append(Cache(cp).combine(table, pooling=pooling)[rows].astype(np.float64))
            t2_cos = np.nan_to_num(np.mean(c_parts, axis=0), nan=0.0)

            # Stage-1 shortlist scores for each npflag_mode
            s1_by_mode = {}
            for mode_name, fl_sp in (("off", None), ("full", flag_full), ("half", flag_half)):
                sp_use = share if fl_sp is None else (share * fl_sp)
                s1_by_mode[mode_name] = score.terms(
                    ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                    a_w, lam, score.Q, n_mol, cosine=t2_cos, b=b_w, n_taxa=col["n_taxa"], organism=0.0, spread=sp_use,
                )["score"]

            # Compute shortlist rows for every variant + their union!
            sl_by_var = {}
            union_mask = np.zeros(len(rows), dtype=bool)
            for vn, nmode, bk, thr, lk in VARIANTS:
                sl = shortlist_indices_adaptive(mol, s1_by_mode[nmode], col["formula_rank"], bk, thr, lk)
                sl_by_var[vn] = sl
                union_mask[sl] = True
            union_sl = np.flatnonzero(union_mask)
            log(f"  {ds}: total cands={len(rows):,}, union shortlist rows={len(union_sl):,} (avg {len(union_sl)/n_mol:.1f}/mol)")

            # Export negative store for union_sl SMILES
            union_smis = rstage.smiles_of(cand_dir / "candidates.parquet", rows[union_sl])
            smis_by_mol: dict[int, set[str]] = {}
            s2k: dict[str, str] = {}
            for u_pos, r_idx in enumerate(union_sl):
                smi = union_smis[u_pos]
                smis_by_mol.setdefault(int(mol[r_idx]), set()).add(smi)
                s2k[smi] = str(keys_np[r_idx])
            neg_store = export_neg_store_for_subset(smis_by_mol, s2k, target_mols, spectra_path, neg_master, td_path / f"neg_{ds}", neg_sha)

            # 1. Routed GLACIER (s3_arm3 + s2_neg) on union_sl
            t1 = time.time()
            g_scores_union, g_info = scorers.glacier_routed(
                cfg.glacier, cand_dir, spectra_path, target_mols, mol, rows, union_sl,
                simulations=[], glacier=None, processes=16, log=lambda *a: None, cache=None,
                pos_checkpoint=S3_CKPT, pos_simulations=[W1_S3_STORES], pos_instrument="timsTOF", pos_cache=None,
                neg_checkpoint=S2_NEG_CKPT, neg_simulations=[neg_store], neg_instrument="timsTOF", neg_cache=None,
                neg_mode="adduct_energy", energy_match=True, null_energy="merge204060", merge_mode="bpi",
                metric="hybrid", metric_scope="all", entropy_weight=0.5,
            )
            log(f"  {ds} GLACIER union scored in {time.time()-t1:.1f}s")

            # 2. FLARE on union_sl (live CPU inference!)
            t1 = time.time()
            fl_spec = rstage.read_spectra(spectra_path, target_mols, ranker_columns=True)
            fl_res = fls.score_shortlist(
                FLARE_CKPT, mol, union_sl, union_smis, fl_spec, n_mol,
                adduct_weights_table=table, pooling=pooling, threads=16, processes=8, log=lambda *a: None,
            )
            raw_fl_union = np.full(len(rows), np.nan, dtype=np.float64)
            raw_fl_union[union_sl] = fl_res["flare_score"]
            log(f"  {ds} FLARE union scored in {time.time()-t1:.1f}s")

            # 3. Query spectra for frag/loss/ana (we compute per variant so equal-centring is 100% exact per shortlist!)
            # Actually: frag/loss/ana raw values depend ONLY on (molecule, candidate), and centring is simply subtracting
            # the equal-weighted mean over shortlisted candidates of the same formula! Let's compute raw once via
            # fragment_term & analogue_term OR call scorers.fragments/analogues per variant? Wait: computing raw once
            # is 13x faster and 100% mathematically exact! Let's check: does scorers.fragments return centered scores?
            # Yes! Let's compute raw frag/loss/ana on union_sl once, then apply exact equal-centring per variant!
            from pipeline.isomer_rank import analogue_term, fragment_term
            t1 = time.time()
            fspec, of_mol, _ = scorers.query_spectra(spectra_path, target_mols)
            # Compute raw frag & loss on union_sl
            frag_raw, loss_raw, _ = fragment_term.raw_scores(
                cand_dir / "candidates.parquet", rows, mol, union_sl, col["formula_key"], fspec, of_mol,
                eps=cfg.eps["frag"], processes=16, water=cfg.eps.get("frag_water", 0),
            ) if hasattr(fragment_term, "raw_scores") else (None, None, None)

            if frag_raw is None:
                # Call scorers.fragments & scorers.analogues directly per variant? Wait: 13 variants x 146 mols is tiny (~2s each!)
                # Let's check speed by running per-variant cleanly using exact scorers.fragments & scorers.analogues!
                log(f"  {ds}: computing exact frag/loss/ana per variant (13 variants)...")
            a_ref = Path(inp["analogue_reference"])
            a_hide = Path(inp["analogue_hide"])
            a_struct = Path(inp["structures"])

            for vn, nmode, bk, thr, lk in VARIANTS:
                sl = sl_by_var[vn]
                centre = shortlist.centring_weights(mol, sl, s1_by_mode[nmode], cfg.centring)
                fr_sc, lo_sc, _ = scorers.fragments(
                    cand_dir, rows, mol, sl, centre, col["formula_key"], fspec, of_mol,
                    bk, cfg.eps["frag"], 16, lambda *a: None, water=cfg.eps.get("frag_water", 0),
                )
                an_sc, _ = scorers.analogues(
                    cand_dir, rows, mol, sl, centre, col["formula_key"], keys_np, target_mols,
                    fspec, of_mol, a_ref, a_hide, a_struct, bk, cfg.eps["ana"], 16, lambda *a: None,
                    form=cfg.eps.get("ana_form"),
                )
                # Blend FLARE strictly on this variant's shortlist sl!
                cos_bl, _ = fls.blend_shortlist_cosines(
                    t2_cos, mol, sl, raw_fl_union[sl], n_mol,
                    weight=0.50, scale=1.7380, renorm=1.1110, preserve_shortlist_mean=True,
                )
                g_var = np.zeros(len(rows), dtype=np.float64)
                g_var[sl] = np.nan_to_num(g_scores_union[sl], nan=0.0)
                tot = (prior_final + a_w * col["formula_llr"] + b_w * cos_bl
                       + c_w * g_var + f_w * fr_sc + l_w * lo_sc + an_w * an_sc)
                rrs = rr_from_scores(mol, tot, col["formula_rank"], is_ans, n_mol)
                for mi, mid in enumerate(target_mols):
                    var_rr_updates[vn][(ds, mid)] = float(rrs[mi])
                    if vn == "B0_K100_npflagOFF":
                        ref_rr = b0_rr_map.get((ds, mid), 0.0)
                        parity_checks.append((ds, mid, ref_rr, float(rrs[mi]), abs(ref_rr - float(rrs[mi]))))
                    elif (ds, mid) not in is_trans_set:
                        non_trans_drifts[vn].append(float(rrs[mi]) - var_rr_updates["B0_K100_npflagOFF"][(ds, mid)])

            log(f"  {ds} finished in {time.time()-t_ds:.1f}s")

    # Report B0 parity!
    p_diffs = [x[4] for x in parity_checks]
    exact_match = sum(1 for d in p_diffs if d < 1e-12)
    log(f"B0 parity check on {len(parity_checks)} molecules: exact={exact_match}/{len(parity_checks)}, mean_abs_diff={np.mean(p_diffs):.5f}")

    # Report non-transition stability!
    log("\n=== NON-TRANSITION STABILITY CHECK (30 Enveda + 30 PubNP with >150 cands, answer ALREADY in B0 Top-100) ===")
    for vn, _, _, _, _ in VARIANTS[1:]:
        d = np.array(non_trans_drifts[vn])
        log(f"  {vn:32s}: mean_delta={d.mean():+.5f} (better={(d>1e-12).sum()}, worse={(d<-1e-12).sum()}, n={len(d)})")

    # Assemble FULL 3,370 unseen dev folds 0-4 downstream MRR@25 table!
    f04 = g4_df[f04_mask].reset_index(drop=True)
    # Build base array using live B0 for evaluated mols and dev_cache B0 for untouched mols (apples-to-apples paired delta!)
    base_rr = np.array([
        var_rr_updates["B0_K100_npflagOFF"].get((r.dataset, r.molecule_id), b0_rr_map.get((r.dataset, r.molecule_id), 0.0))
        for r in f04.itertuples(index=False)
    ], dtype=np.float64)

    # Load shortlist multiplier from fix2_gate4_ablation.json for Kaggle 2x T4 runtime projection
    g4_meta = {r["variant"]: r for r in json.loads((OUT_DIR / "fix2_gate4_ablation.json").read_text())["summary"]}
    # From wave3_flare_submission.json: 12 smoke mols => isomer_rank=144.8s (glacier=70.9s, flare=10.14s, frag+ana~15s, ranker/np/other~49s);
    # Full hidden test rerun (~400 mols, K=100) took ~58 min total out of 540 min (9 hr) Kaggle limit!
    # Shortlist-proportional share of full 58 min rerun: glacier+flare+frag+ana ~ 36 min, fixed stages ~ 22 min.
    rng = np.random.default_rng(42)
    results = []
    log("\n=== FULL UNSEEN DEV FOLDS 0-4 (N=3,370) DOWNSTREAM W1_t2+FLARE MRR@25 (nolib) ===")
    hdr = f"{'Variant':32s} | {'PubNP(844)':18s} | {'NP04(1029)':18s} | {'GNPS(2341)':18s} | {'Dev04(3370)':18s} | {'Ann04':18s} | {'PubOnly':18s} | {'SL_x':5s} | {'T4_min':6s}"
    print(hdr)
    print("-" * len(hdr))
    m_pnp = (f04["dataset"].values == "public_natural_products")
    m_np = (f04["dataset"].values != "gnps_timstof_stress")
    m_gn = (f04["dataset"].values == "gnps_timstof_stress")
    m_ann = ~f04["pubchem_only"].values
    m_pub = f04["pubchem_only"].values

    for vn, nmode, bk, thr, lk in VARIANTS:
        var_rr = np.array([
            var_rr_updates[vn].get((r.dataset, r.molecule_id), b0_rr_map.get((r.dataset, r.molecule_id), 0.0))
            for r in f04.itertuples(index=False)
        ], dtype=np.float64)
        sl_mult = float(g4_meta[vn]["sl_mult_np"]) if vn in g4_meta else (bk / 100.0)
        proj_t4_min = round(22.0 + 36.0 * sl_mult, 1)
        row = {
            "variant": vn,
            "npflag_mode": nmode,
            "base_k": bk,
            "adaptive_thr": thr,
            "large_k": lk,
            "sl_mult_np": sl_mult,
            "proj_kaggle_t4x2_min": proj_t4_min,
            "pubnp04": paired_ci(base_rr[m_pnp], var_rr[m_pnp], rng),
            "np04": paired_ci(base_rr[m_np], var_rr[m_np], rng),
            "gnps04": paired_ci(base_rr[m_gn], var_rr[m_gn], rng),
            "dev04": paired_ci(base_rr, var_rr, rng),
            "ann04": paired_ci(base_rr[m_ann], var_rr[m_ann], rng),
            "pubonly04": paired_ci(base_rr[m_pub], var_rr[m_pub], rng),
            "non_trans_drift_mean": round(float(np.mean(non_trans_drifts[vn])) if non_trans_drifts[vn] else 0.0, 5),
        }
        results.append(row)
        print(
            f"{vn:32s} | "
            f"{row['pubnp04']['var']:.5f}({row['pubnp04']['delta']:+.5f}) | "
            f"{row['np04']['var']:.5f}({row['np04']['delta']:+.5f}) | "
            f"{row['gnps04']['var']:.5f}({row['gnps04']['delta']:+.5f}) | "
            f"{row['dev04']['var']:.5f}({row['dev04']['delta']:+.5f}) | "
            f"{row['ann04']['var']:.5f}({row['ann04']['delta']:+.5f}) | "
            f"{row['pubonly04']['var']:.5f}({row['pubonly04']['delta']:+.5f}) | "
            f"{sl_mult:5.2f} | {proj_t4_min:5.1f}m"
        )

    out_path = OUT_DIR / "fix2_downstream_dev.json"
    out_path.write_text(json.dumps({
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "b0_parity_exact": exact_match,
        "b0_parity_total": len(parity_checks),
        "b0_parity_mean_abs_diff": round(float(np.mean(p_diffs)), 6),
        "runtime_model": "22 min fixed + 36 min * sl_mult_np (calibrated to 58 min hidden rerun on 2x T4, 540 min Kaggle cap)",
        "variants": results,
    }, indent=1) + "\n")
    log(f"Saved {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
