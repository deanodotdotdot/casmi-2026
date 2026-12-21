"""Part 3B: W13-C1 H1 (5,286-bit FP) in Pre-Shortlist Retrieval (Class 2B Masked-Annotation Ceiling).

Strict rules:
  - 0-CU local CPU only (`OMP_NUM_THREADS=1`, max 6 worker processes, `nice -n 10`).
  - ZERO CASMI reads (`assert_no_casmi` enforced; `casmi_files_read = 0`).
  - ZERO `final_slice_t1.txt` overlap (explicitly asserted).
  - Exact Class 2B masked pre-shortlist against real `index.arrow` full-formula candidates
    using `boardsim_ac_data.exact_full_formula_masked_prior` / `recompute_prior_and_shortlist_for_molecule`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import boardsim_ac_data as BAD  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank import annotation_kind  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.data import encode_adduct_id, encode_energy_vec, encode_polarity_id  # noqa: E402
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS, compute_fp_5286  # noqa: E402
from pipeline.subformula_ranker.model import SubformulaRankerModel  # noqa: E402
from pipeline.subformula_ranker.scorer import _pack_fp5286, _unpack_fp5286, parse_collision_energy  # noqa: E402
from pipeline.subformula_ranker.tokenizer import tokenize_spectrum  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "part3b_preshortlist.json"

W13C1_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
RANKER_DIR = INPUTS / "isomer_rank" / "ranker"
ENS4_FILES: tuple[str, ...] = (
    "ranker_v2_v2_A_best_ema.pt",
    "ranker_v2_v2_B_best_ema.pt",
    "sim67.pt",
    "final30B.pt",
)
ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00)
N_WORKERS = 6


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fp5286_chunk(smiles_chunk: list[str]) -> list[bytes | None]:
    out: list[bytes | None] = []
    for smi in smiles_chunk:
        if not smi:
            out.append(None)
            continue
        try:
            bits = compute_fp_5286(smi)
            out.append(_pack_fp5286(bits).tobytes())
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def select_cohorts(manifest_df: pd.DataFrame, *, n_gnps: int = 150, seed: int = 20261205) -> pd.DataFrame:
    """Select enveda_0_4 (all), timsbench (all), and a 150-mol stratified timstof_np_expanded subset."""
    BAD.assert_no_casmi(manifest_df["dataset"].unique().tolist())
    prim = manifest_df[manifest_df["in_primary_pool"] == True].copy().reset_index(drop=True)  # noqa: E712

    # Verify zero overlap with final_slice_t1.txt
    t1_keys = BAD.load_final_slice_t1_keys()
    overlap = set(prim["primary_key"].astype(str)) & t1_keys
    if overlap:
        raise AssertionError(f"final_slice_t1.txt overlap detected: {len(overlap)} keys")

    env = prim[prim["stratum_source"] == "enveda_0_4"].copy()
    env["cohort"] = "enveda_0_4"
    tb = prim[prim["stratum_source"] == "timsbench"].copy()
    tb["cohort"] = "timsbench"

    # Stratified 150-mol subset from gnps_timstof_coconut + gnps_timstof_np_analog:
    # 50% <= 348 Da / 50% > 348 Da, 70% CHO / 30% non-CHO, preferring in_coconut == True (Class 2B realistic!)
    gnps = prim[prim["stratum_source"].isin(["gnps_timstof_coconut", "gnps_timstof_np_analog"])].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    quotas = [
        (True, True, 45),    # light CHO (30%)
        (True, False, 30),   # light non-CHO (20%)
        (False, True, 60),   # heavy CHO (40%)
        (False, False, 15),  # heavy non-CHO (10%)
    ]
    picked_idx: list[int] = []
    for is_l, is_cho, q in quotas:
        cell = gnps[(gnps["is_light_le348"] == is_l) & ((gnps["element_class"] == "CHO") == is_cho)]
        coco = cell[cell["in_coconut"] == True].index.to_numpy(copy=True)  # noqa: E712
        other = cell[cell["in_coconut"] != True].index.to_numpy(copy=True)  # noqa: E712
        rng.shuffle(coco)
        rng.shuffle(other)
        pool = np.concatenate([coco, other])
        picked_idx.extend(pool[:q].tolist())
    g150 = gnps.loc[picked_idx].copy()
    g150["cohort"] = "timstof_np_150"

    out = pd.concat([env, tb, g150], ignore_index=True)
    _log(
        f"Selected {len(out)} molecules: enveda_0_4={len(env)}, timsbench={len(tb)}, "
        f"timstof_np_150={len(g150)} (in_coconut={int(g150['in_coconut'].sum())}/{len(g150)})"
    )
    return out


def paired_boot_ci(a: np.ndarray, b: np.ndarray, *, n_boot: int = 2000, seed: int = 20261205) -> dict[str, Any]:
    diff = b - a
    n = len(diff)
    if n == 0:
        return {"n": 0, "base": 0.0, "var": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "rescued": 0, "dropped": 0}
    if np.all(diff == 0):
        ci = [0.0, 0.0]
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        means = diff[idx].mean(axis=1)
        ci = [round(float(np.quantile(means, 0.025)), 5), round(float(np.quantile(means, 0.975)), 5)]
    return {
        "n": int(n),
        "base": round(float(a.mean()), 5),
        "var": round(float(b.mean()), 5),
        "diff": round(float(diff.mean()), 5),
        "ci95": ci,
        "rescued": int((diff > 0.5).sum()),
        "dropped": int((diff < -0.5).sum()),
        "net_rescued": int((diff > 0.5).sum() - (diff < -0.5).sum()),
    }


def main() -> int:
    t_start = time.monotonic()
    manifest_df, _ = BAD.build_timstof_np_expanded_manifest()
    mols_df = select_cohorts(manifest_df, n_gnps=150, seed=20261205)

    # 1. Pull real full-formula candidates from index.arrow
    _log("Loading index.arrow + index_np_score.npy + coconut_obtainable.parquet ...")
    t_idx0 = time.monotonic()
    idx = Index()
    np_scores_mmap = np.load(BAD.INDEX_NP_SCORE_PATH, mmap_mode="r")
    obt_path = annotation_kind.default_table()
    weight_cfg = BAD.load_production_weight_config()

    # Load spectra paths from evaluation/index.json (0 CASMI reads)
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    spec_paths = {
        ds: Path(eval_idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
        for ds in mols_df["dataset"].unique().tolist()
    }
    BAD.assert_no_casmi(list(spec_paths.values()))

    mol_records: list[dict[str, Any]] = []
    nontrivial_mols: list[int] = []  # indices into mol_records with n_cands > 100 and answer_in_index
    flag_cols = ["key", "smiles", "pmid_count", "patent_count", "n_taxa", "in_library"] + list(rank_score.ANNOTATION_FLAGS)

    for mi, row in mols_df.iterrows():
        form = str(row["formula"])
        parsed = parse_formula(form)
        if parsed is None:
            continue
        fk = pack_keys(parsed[None, :])[0]
        a, b = idx.span(fk)
        n_cands = int(b - a)
        tkeys = {k for k in str(row["accepted_keys_csv"]).split(",") if k}
        tkeys.add(str(row["primary_key"]))
        if n_cands == 0:
            mol_records.append({
                "idx": mi, "dataset": str(row["dataset"]), "molecule_id": str(row["molecule_id"]),
                "cohort": str(row["cohort"]), "formula": form, "truth_keys": tkeys,
                "in_coconut": bool(row["in_coconut"]), "is_light_le348": bool(row["is_light_le348"]),
                "element_class": str(row["element_class"]), "n_cands": 0, "answer_in_index": False,
                "cand_df": None, "flags_by_key": None,
            })
            continue

        tbl = idx.table.slice(a, n_cands)
        keys_list = tbl.column("key").to_pylist()
        ans_in = any(str(k) in tkeys for k in keys_list)
        rec = {
            "idx": mi, "dataset": str(row["dataset"]), "molecule_id": str(row["molecule_id"]),
            "cohort": str(row["cohort"]), "formula": form, "truth_keys": tkeys,
            "in_coconut": bool(row["in_coconut"]), "is_light_le348": bool(row["is_light_le348"]),
            "element_class": str(row["element_class"]), "n_cands": n_cands, "answer_in_index": ans_in,
            "cand_df": None, "flags_by_key": None,
        }
        if n_cands > 100 and ans_in:
            # Extract full candidate DataFrame + flags_by_key
            sub_dict = {c: tbl.column(c).to_pylist() for c in flag_cols}
            cdf = pd.DataFrame(sub_dict)
            cdf["key"] = cdf["key"].astype(str)
            cdf["smiles"] = cdf["smiles"].astype(str)
            cdf["np_score"] = np.asarray(np_scores_mmap[a:b], dtype=np.float64)
            cdf["obtainable"] = annotation_kind.obtainable(cdf["key"].tolist(), obt_path).astype(bool)
            for c in rank_score.ANNOTATION_FLAGS + ("in_library",):
                cdf[c] = cdf[c].fillna(False).astype(bool)
            for c in ("pmid_count", "patent_count", "n_taxa"):
                cdf[c] = pd.to_numeric(cdf[c], errors="coerce").fillna(0).astype(np.int64)
            flags_by_key = cdf.drop_duplicates(subset=["key"]).set_index("key").to_dict(orient="index")
            rec["cand_df"] = cdf[["key", "smiles"]].copy()
            rec["flags_by_key"] = flags_by_key
            nontrivial_mols.append(len(mol_records))
        mol_records.append(rec)

    tot_nt_cands = sum(mol_records[i]["n_cands"] for i in nontrivial_mols)
    _log(
        f"Index lookup done in {time.monotonic() - t_idx0:.1f}s: {len(mol_records)} mols, "
        f"{sum(r['answer_in_index'] for r in mol_records)} answer_in_index, "
        f"{len(nontrivial_mols)} non-trivial (>100 cands) with {tot_nt_cands:,} total cand rows"
    )

    # 2. Deduplicate unique SMILES across all non-trivial molecules
    smi_to_id: dict[str, int] = {}
    unique_smis: list[str] = []
    mol_smi_ids: dict[int, np.ndarray] = {}
    for ri in nontrivial_mols:
        smis = mol_records[ri]["cand_df"]["smiles"].tolist()
        ids = np.empty(len(smis), dtype=np.int64)
        for j, s in enumerate(smis):
            sid = smi_to_id.get(s)
            if sid is None:
                sid = len(unique_smis)
                smi_to_id[s] = sid
                unique_smis.append(s)
            ids[j] = sid
        mol_smi_ids[ri] = ids
    _log(f"Deduplicated {tot_nt_cands:,} cand rows -> {len(unique_smis):,} unique SMILES")

    # 3. Score ens4 cosines per dataset via contrastive.cosines_of_several
    _log("Loading ens4 checkpoints (4 models) and computing exact ens4 cosines ...")
    t_ens0 = time.monotonic()
    rankers = [
        contrastive.Ranker(RANKER_DIR / fn, threads=N_WORKERS, device="cpu", log=lambda *a, **k: None)
        for fn in ENS4_FILES
    ]
    mol_ens4: dict[int, np.ndarray] = {}
    for ds in sorted({mol_records[ri]["dataset"] for ri in nontrivial_mols}):
        ds_ris = [ri for ri in nontrivial_mols if mol_records[ri]["dataset"] == ds]
        ds_mids = [mol_records[ri]["molecule_id"] for ri in ds_ris]
        spec = read_spectra(spec_paths[ds], ds_mids, ranker_columns=True)

        # Build flat (mol, key_codes) for this dataset
        mol_flat = np.concatenate([
            np.full(mol_records[ri]["n_cands"], local_m, dtype=np.int64)
            for local_m, ri in enumerate(ds_ris)
        ])
        kc_flat = np.concatenate([mol_smi_ids[ri] for ri in ds_ris])
        # Remap kc_flat to contiguous 0..K_ds-1 for contrastive.cosines_of_several
        u_kc, inv_kc = np.unique(kc_flat, return_inverse=True)
        u_smis_ds = [unique_smis[int(u)] for u in u_kc]

        res_list = contrastive.cosines_of_several(
            rankers,
            mol_flat,
            inv_kc.astype(np.int64),
            lambda codes, _arr=u_smis_ds: [_arr[int(c)] for c in codes],
            spec,
            len(ds_ris),
            weights="formate_equal",
            processes=N_WORKERS,
            pooling="weighted-mean",
            log=_log,
        )
        # Mean across 4 checkpoints (exact ens4)
        stacked = np.stack([np.asarray(r["cosine"], dtype=np.float64) for r in res_list], axis=0)
        mean_cos = np.nanmean(stacked, axis=0)
        mean_cos = np.nan_to_num(mean_cos, nan=0.0)

        off = 0
        for ri in ds_ris:
            n_c = mol_records[ri]["n_cands"]
            mol_ens4[ri] = mean_cos[off : off + n_c].copy()
            off += n_c
    del rankers
    t_ens_s = time.monotonic() - t_ens0
    _log(f"ens4 cosines finished in {t_ens_s:.1f}s")

    # 4. Encode query spectra ONCE per molecule with W13-C1 (CPU) -> 5,286-bit FP probabilities
    _log("Encoding query spectra with W13-C1 (H1 5,286-bit FP head only, CPU) ...")
    t_spec0 = time.monotonic()
    model, _ = SubformulaRankerModel.load(W13C1_CKPT, device=torch.device("cpu"))
    model.eval()
    tok_cfg = model.tokenizer_cfg

    mol_fp_probs: dict[int, np.ndarray] = {}
    for ds in sorted({mol_records[ri]["dataset"] for ri in nontrivial_mols}):
        ds_ris = [ri for ri in nontrivial_mols if mol_records[ri]["dataset"] == ds]
        want_mids = {mol_records[ri]["molecule_id"] for ri in ds_ris}
        sp_df = pq.read_table(
            spec_paths[ds],
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        ).to_pandas()
        sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(want_mids)]
        sp_by_mid = {str(m): grp for m, grp in sp_df.groupby("molecule_id", sort=False)}

        with torch.no_grad():
            for ri in ds_ris:
                mid = mol_records[ri]["molecule_id"]
                form = mol_records[ri]["formula"]
                grp = sp_by_mid.get(mid)
                if grp is None or len(grp) == 0:
                    mol_fp_probs[ri] = np.full(FP_TOTAL_BITS, 0.5, dtype=np.float32)
                    continue
                toks, add_ids, pol_ids, en_vecs, stp_ids = [], [], [], [], []
                for _, srow in grp.iterrows():
                    tok = tokenize_spectrum(
                        srow["ms2_mzs"],
                        srow["ms2_normalized_intensities"],
                        float(srow["precursor_mz"]),
                        form,
                        str(srow["adduct"]),
                        cfg=tok_cfg,
                    )
                    toks.append(tok)
                    add_ids.append(encode_adduct_id(str(srow["adduct"])))
                    pol_ids.append(encode_polarity_id(str(srow["adduct"])))
                    ce_v, stp_v = parse_collision_energy(srow.get("collision_energy_ev"))
                    en_vecs.append(encode_energy_vec(ce_v))
                    stp_ids.append(stp_v)
                sb = {
                    k: torch.from_numpy(np.stack([t[k] for t in toks], axis=0))
                    for k in (
                        "cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag",
                        "peak_mz", "peak_nl_mz", "peak_rel_inten", "peak_log_inten", "peak_mask",
                    )
                }
                sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32)
                sb["adduct_id"] = torch.tensor(add_ids, dtype=torch.long)
                sb["polarity_id"] = torch.tensor(pol_ids, dtype=torch.long)
                sb["energy_vec"] = torch.from_numpy(np.stack(en_vecs, axis=0))
                sb["is_stepped_ce"] = torch.tensor(stp_ids, dtype=torch.long)
                enc = model.encode_spectra(sb)
                mol_fp_probs[ri] = torch.sigmoid(enc["fp_logits"]).mean(dim=0).numpy().astype(np.float32)
    del model
    t_spec_s = time.monotonic() - t_spec0
    _log(f"W13-C1 spectrum encoding ({len(nontrivial_mols)} mols) finished in {t_spec_s:.2f}s ({1000*t_spec_s/max(len(nontrivial_mols),1):.1f} ms/mol)")

    # 5. Bit-packed fp5286 generation for all unique SMILES (zero Graphormer forward pass!)
    _log(f"Computing bit-packed fp5286 ({len(unique_smis):,} unique SMILES, {N_WORKERS} workers) ...")
    t_fp0 = time.monotonic()
    chunk_sz = 2000
    chunks = [unique_smis[i : i + chunk_sz] for i in range(0, len(unique_smis), chunk_sz)]
    packed_fps = np.zeros((len(unique_smis), 661), dtype=np.uint8)
    fp_valid = np.zeros(len(unique_smis), dtype=bool)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        off = 0
        for res_chunk in ex.map(_fp5286_chunk, chunks):
            for b in res_chunk:
                if b is not None:
                    packed_fps[off] = np.frombuffer(b, dtype=np.uint8)
                    fp_valid[off] = True
                off += 1
    t_fp_s = time.monotonic() - t_fp0
    smiles_per_sec = len(unique_smis) / max(t_fp_s, 1e-6)
    _log(f"fp5286 generation finished in {t_fp_s:.1f}s ({smiles_per_sec:,.0f} SMILES/s on {N_WORKERS} CPU workers; valid={fp_valid.mean()*100:.2f}%)")

    # 6. Fast GEMV H1-BCE and H1-Tanimoto scoring per molecule
    _log("Scoring H1-BCE and H1-Tanimoto via bit-packed unpack + GEMV ...")
    t_score0 = time.monotonic()
    mol_h1_bce: dict[int, np.ndarray] = {}
    mol_h1_tani: dict[int, np.ndarray] = {}
    for ri in nontrivial_mols:
        sids = mol_smi_ids[ri]
        p = np.clip(mol_fp_probs[ri].astype(np.float32), 1e-6, 1.0 - 1e-6)
        w_logit = np.log(p) - np.log1p(-p)
        c_const = float(np.sum(np.log1p(-p)))
        p_sum = float(np.sum(p))
        n_c = len(sids)
        bce_out = np.empty(n_c, dtype=np.float64)
        tani_out = np.empty(n_c, dtype=np.float64)
        # Process in blocks of 4096 to keep peak RAM tiny
        blk = 4096
        for b0 in range(0, n_c, blk):
            b1 = min(b0 + blk, n_c)
            Y = _unpack_fp5286(packed_fps[sids[b0:b1]])  # (B, 5286) float32
            bce_blk = (Y @ w_logit + c_const) / float(FP_TOTAL_BITS)
            dot_p = Y @ p
            y_sum = Y.sum(axis=1)
            tani_blk = dot_p / np.maximum(p_sum + y_sum - dot_p, 1e-8)
            valid_blk = fp_valid[sids[b0:b1]]
            bce_out[b0:b1] = np.where(valid_blk, bce_blk, np.nan)
            tani_out[b0:b1] = np.where(valid_blk, tani_blk, np.nan)
        # Fill any rare invalid SMILES with molecule median
        if np.isnan(bce_out).any():
            med_b = float(np.nanmedian(bce_out)) if np.isfinite(bce_out).any() else 0.0
            med_t = float(np.nanmedian(tani_out)) if np.isfinite(tani_out).any() else 0.0
            bce_out = np.nan_to_num(bce_out, nan=med_b)
            tani_out = np.nan_to_num(tani_out, nan=med_t)
        mol_h1_bce[ri] = bce_out
        mol_h1_tani[ri] = tani_out
    t_score_s = time.monotonic() - t_score0
    _log(f"H1 GEMV scoring ({tot_nt_cands:,} cand rows) finished in {t_score_s:.2f}s ({1000*t_score_s/max(len(nontrivial_mols),1):.2f} ms/mol)")

    # 7. Precompute exact full-formula masked (Class 2B) & unmasked (Class 2A) pre-shortlist priors
    _log("Computing exact full-formula Class 2B masked & Class 2A unmasked pre-shortlist Hit@K ...")
    t_eval0 = time.monotonic()
    b_weight = float(weight_cfg.shortlist_weights["b"])

    # For each non-trivial molecule, extract exact pre-shortlist prior_s1 (masked & unmasked)
    # Note: recompute_prior_and_shortlist_for_molecule computes s1 = prior_s1 + a*formula_llr + b*cosine.
    # Since formula_llr == 0 for single true-formula slice, passing cosine=0 gives exact prior_s1!
    mol_prior_s1_masked: dict[int, np.ndarray] = {}
    mol_prior_s1_unmasked: dict[int, np.ndarray] = {}
    mol_ans_mask: dict[int, np.ndarray] = {}

    for ri in nontrivial_mols:
        rec = mol_records[ri]
        cdf = rec["cand_df"]
        n_c = len(cdf)
        z0 = np.zeros(n_c, dtype=np.float64)
        fr0 = np.ones(n_c, dtype=np.int64)
        # Masked (Class 2B) via exact_full_formula_masked_prior(cube_prior=None) -> exact full-formula masked s1
        _, s1_msk_p, _ = BAD.exact_full_formula_masked_prior(
            cdf, rec["flags_by_key"], cfg=weight_cfg,
            cosine=z0, formula_llr=z0, formula_rank=fr0, cube_prior=None,
            mask_truth_keys=rec["truth_keys"], shortlist_size=100,
        )
        # Unmasked (Class 2A)
        _, s1_unm_p, _ = BAD.recompute_prior_and_shortlist_for_molecule(
            cdf, rec["flags_by_key"], cfg=weight_cfg,
            cosine=z0, formula_llr=z0, formula_rank=fr0,
            mask_truth_keys=None, shortlist_size=100,
        )
        mol_prior_s1_masked[ri] = s1_msk_p
        mol_prior_s1_unmasked[ri] = s1_unm_p
        tkeys = rec["truth_keys"]
        mol_ans_mask[ri] = np.array([k in tkeys for k in cdf["key"].tolist()], dtype=bool)

    def _eval_rank_for_blend(
        prior_map: dict[int, np.ndarray],
        h1_map: dict[int, np.ndarray] | None,
        alpha: float,
        *,
        pure_h1: bool = False,
    ) -> dict[int, int]:
        """Return best rank (1-indexed) of answer for every answer_in_index molecule."""
        ranks: dict[int, int] = {}
        for ri, rec in enumerate(mol_records):
            if not rec["answer_in_index"]:
                continue
            if rec["n_cands"] <= 100:
                ranks[ri] = 1  # trivially inside K=100
                continue
            cos = mol_ens4[ri]
            std_c = float(np.std(cos))
            if h1_map is not None and (alpha > 0.0 or pure_h1):
                h1 = h1_map[ri]
                std_h = float(np.std(h1))
                if std_h > 1e-12 and std_c > 1e-12:
                    z_h = (h1 - float(np.mean(h1))) / std_h
                    if pure_h1:
                        cos_eff = float(np.mean(cos)) + std_c * z_h
                    else:
                        raw = cos + (alpha * std_c) * z_h
                        std_r = float(np.std(raw))
                        cos_eff = float(np.mean(cos)) + (raw - float(np.mean(raw))) * (std_c / max(std_r, 1e-12))
                else:
                    cos_eff = cos
            else:
                cos_eff = cos
            s1 = prior_map[ri] + b_weight * cos_eff
            ans_m = mol_ans_mask[ri]
            best_ans = float(np.max(s1[ans_m]))
            # Exact rank (1 + count strictly greater; deterministic tie-break via mergesort)
            rk = int(np.sum(s1 > best_ans)) + 1
            ranks[ri] = rk
        return ranks

    base_ranks_2b = _eval_rank_for_blend(mol_prior_s1_masked, None, 0.0)
    base_ranks_2a = _eval_rank_for_blend(mol_prior_s1_unmasked, None, 0.0)

    cohorts_list = ("all", "enveda_0_4", "timsbench", "timstof_np_150", "nontrivial_gt100")

    def _subset_ris(cname: str) -> list[int]:
        valid = [ri for ri in range(len(mol_records)) if mol_records[ri]["answer_in_index"]]
        if cname == "all":
            return valid
        if cname == "nontrivial_gt100":
            return [ri for ri in valid if mol_records[ri]["n_cands"] > 100]
        return [ri for ri in valid if mol_records[ri]["cohort"] == cname]

    def _summarize_ranks(ranks_var: dict[int, int], ranks_base: dict[int, int]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cname in cohorts_list:
            ris = _subset_ris(cname)
            a100 = np.array([1.0 if ranks_base[ri] <= 100 else 0.0 for ri in ris], dtype=np.float64)
            b100 = np.array([1.0 if ranks_var[ri] <= 100 else 0.0 for ri in ris], dtype=np.float64)
            a25 = np.array([1.0 if ranks_base[ri] <= 25 else 0.0 for ri in ris], dtype=np.float64)
            b25 = np.array([1.0 if ranks_var[ri] <= 25 else 0.0 for ri in ris], dtype=np.float64)
            a50 = np.array([1.0 if ranks_base[ri] <= 50 else 0.0 for ri in ris], dtype=np.float64)
            b50 = np.array([1.0 if ranks_var[ri] <= 50 else 0.0 for ri in ris], dtype=np.float64)
            a200 = np.array([1.0 if ranks_base[ri] <= 200 else 0.0 for ri in ris], dtype=np.float64)
            b200 = np.array([1.0 if ranks_var[ri] <= 200 else 0.0 for ri in ris], dtype=np.float64)
            out[cname] = {
                "n": len(ris),
                "n_base_misses_gt100": int((a100 < 0.5).sum()),
                "hit100": paired_boot_ci(a100, b100),
                "hit25": paired_boot_ci(a25, b25),
                "hit50": paired_boot_ci(a50, b50),
                "hit200": paired_boot_ci(a200, b200),
            }
        return out

    grid_results: dict[str, Any] = {"h1_bce": {}, "h1_tani": {}, "ablations": {}}
    for h1_name, h1_map in (("h1_bce", mol_h1_bce), ("h1_tani", mol_h1_tani)):
        for alpha in ALPHAS:
            r2b = _eval_rank_for_blend(mol_prior_s1_masked, h1_map, alpha)
            r2a = _eval_rank_for_blend(mol_prior_s1_unmasked, h1_map, alpha)
            s2b = _summarize_ranks(r2b, base_ranks_2b)
            s2a = _summarize_ranks(r2a, base_ranks_2a)
            grid_results[h1_name][f"{alpha:.2f}"] = {
                "alpha": alpha,
                "class2b_masked": s2b,
                "class2a_unmasked": s2a,
            }
            c_all = s2b["all"]["hit100"]
            c_env = s2b["enveda_0_4"]["hit100"]
            c_tb = s2b["timsbench"]["hit100"]
            c_g = s2b["timstof_np_150"]["hit100"]
            c_2a = s2a["all"]["hit100"]
            _log(
                f"  [{h1_name:7s}] alpha={alpha:.2f} "
                f"C2B_all: {c_all['base']:.4f}->{c_all['var']:.4f} ({c_all['diff']:+.4f} [{c_all['ci95'][0]:+.4f},{c_all['ci95'][1]:+.4f}], "
                f"+{c_all['rescued']}/-{c_all['dropped']} net={c_all['net_rescued']:+d}) "
                f"env={c_env['diff']:+.4f} tb={c_tb['diff']:+.4f} g150={c_g['diff']:+.4f} | C2A_all={c_2a['diff']:+.4f}"
            )

    # Pure H1-BCE & Pure H1-Tanimoto ablations
    for h1_name, h1_map in (("pure_h1_bce", mol_h1_bce), ("pure_h1_tani", mol_h1_tani)):
        r2b = _eval_rank_for_blend(mol_prior_s1_masked, h1_map, 1.0, pure_h1=True)
        r2a = _eval_rank_for_blend(mol_prior_s1_unmasked, h1_map, 1.0, pure_h1=True)
        grid_results["ablations"][h1_name] = {
            "class2b_masked": _summarize_ranks(r2b, base_ranks_2b),
            "class2a_unmasked": _summarize_ranks(r2a, base_ranks_2a),
        }

    # Kaggle 400-mol runtime projection
    avg_cands_per_mol = tot_nt_cands / max(len(nontrivial_mols), 1)
    # On Kaggle 400 mols (~330 non-trivial > 100 cands): ~400 * (tot_nt_cands / len(mol_records)) total cand rows
    est_400_total_cands = int(round(400.0 * (tot_nt_cands / max(len(mol_records), 1))))
    est_400_unique_smis = int(round(400.0 * (len(unique_smis) / max(len(mol_records), 1))))
    # Kaggle T4x2 has 4 vCPUs (vs 6 here) + 2 T4 GPUs
    runtime_profile = {
        "n_mols_scored": len(nontrivial_mols),
        "n_total_mols": len(mol_records),
        "total_cand_rows": int(tot_nt_cands),
        "unique_smiles": int(len(unique_smis)),
        "ens4_wall_s": round(t_ens_s, 2),
        "w13c1_spec_encode_cpu_s": round(t_spec_s, 2),
        "w13c1_spec_encode_ms_per_mol_cpu": round(1000.0 * t_spec_s / max(len(nontrivial_mols), 1), 2),
        "fp5286_gen_cpu_6w_s": round(t_fp_s, 2),
        "fp5286_smiles_per_sec_6w": round(smiles_per_sec, 1),
        "h1_gemv_score_cpu_s": round(t_score_s, 2),
        "h1_gemv_ms_per_mol_cpu": round(1000.0 * t_score_s / max(len(nontrivial_mols), 1), 2),
        "kaggle_400mol_projection": {
            "est_total_cand_rows": est_400_total_cands,
            "est_unique_smiles": est_400_unique_smis,
            "w13c1_spec_encode_gpu_s": round(0.4 * (400.0 / max(len(nontrivial_mols), 1)) * t_spec_s / 10.0, 2),
            "w13c1_spec_encode_cpu_s": round((400.0 / max(len(nontrivial_mols), 1)) * t_spec_s, 2),
            "fp5286_gen_4vcpu_s": round((est_400_unique_smis / max(smiles_per_sec * (4.0 / N_WORKERS), 1.0)), 1),
            "h1_gemv_score_cpu_s": round((400.0 / max(len(nontrivial_mols), 1)) * t_score_s, 2),
            "zero_graphormer_pass": True,
        },
    }

    # Base Hit@100 summary
    base_summary = _summarize_ranks(base_ranks_2b, base_ranks_2b)
    payload = {
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "cohorts": {
            cname: {
                "n_total": len([r for r in mol_records if cname == "all" or r["cohort"] == cname]) if cname != "nontrivial_gt100" else len(nontrivial_mols),
                "n_answer_in_index": len(_subset_ris(cname)),
                "base_c2b_hit100": base_summary[cname]["hit100"]["base"],
                "base_c2b_misses_gt100": base_summary[cname]["n_base_misses_gt100"],
            }
            for cname in cohorts_list
        },
        "grid_results": grid_results,
        "runtime_profile": runtime_profile,
        "wall_seconds": round(time.monotonic() - t_start, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Saved Part 3B results -> {OUT_JSON} (total {payload['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
