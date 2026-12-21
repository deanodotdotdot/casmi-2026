#!/usr/bin/env python3
"""Reproducible 0-CU forensic audit of AtomPeak-IsoCross v1 Phase 0 checkpoint (`atompeak_ep04.pt`).

Strict locks:
  - ZERO CASMI, ZERO `sealed_1_3`, ZERO `S_conf`, ZERO `final_slice_t1.txt` reads.
  - Evaluates ONLY `S_sel` (`population="sel"`, `exclude_inspected=True`), `dev04_bundle` Phase-0 NP datasets,
    and IK14-disjoint `val_non_e180` slates from `build/w19b_atompeak_isocross/isomer_slates.npz`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from pipeline import model_health as MH  # noqa: E402
from pipeline.atompeak_isocross.dataset import AtomPeakTrainingStore, GraphCache, collate_slate_batch  # noqa: E402
from pipeline.atompeak_isocross.model import load_checkpoint  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

PACK_DIR = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/pack")
BUNDLE_DIR = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/dev04_bundle")
FIORA_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
SLATES_NPZ = OUT / "w19b_atompeak_isocross" / "isomer_slates.npz"
P0_DIR = OUT / "w19b_atompeak_isocross" / "colab_out" / "phase0"
OUT_JSON = Path(__file__).resolve().parent / "phase0_forensic_audit.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.monotonic()
    ckpt_path = P0_DIR / "atompeak_ep04.pt"
    rec_path = P0_DIR / "atompeak_ep04.record.json"
    scores_path = P0_DIR / "dev04_scores_phase0.parquet"
    assert ckpt_path.is_file() and rec_path.is_file() and scores_path.is_file()

    # 1. Checkpoint SHA-256 and model_health verification
    ckpt_sha = _sha256_file(ckpt_path)
    ckpt_bytes = ckpt_path.stat().st_size
    mh_issues = MH.check_record(json.loads(rec_path.read_text(encoding="utf-8")))
    mh_ok = len(mh_issues) == 0

    # 2. Val non_e180 bio/annotated vs PubChem-only decoy real & wrong-spectrum AUC audit
    z = np.load(SLATES_NPZ, allow_pickle=False)
    slate_is_bio = z["slate_is_bio"].copy()
    z.close()

    store = AtomPeakTrainingStore(PACK_DIR, SLATES_NPZ)
    model, _ = load_checkpoint(ckpt_path, device="cpu")
    model.eval()
    rng = np.random.default_rng(42)
    sel = store.val_non_e180_mols[:160]
    sel = sel[np.argsort(store.mol_mass[sel], kind="mergesort")]
    cache = GraphCache(maxsize=8192)

    buckets: dict[str, list[float]] = {
        "final_real_all": [], "final_real_bio": [], "final_real_pubchem": [],
        "final_wrong_all": [], "final_wrong_bio": [], "final_wrong_pubchem": [],
        "ind_real_bio": [], "ind_real_pubchem": [],
        "ind_wrong_bio": [], "ind_wrong_pubchem": [],
    }
    for i0 in range(0, len(sel), 32):
        mids = sel[i0 : i0 + 32]
        b = collate_slate_batch(
            mids, None, store, cache,
            rng=rng, max_spectra_per_query=1, max_peaks=48,
            adduct_drop=0.0, ce_drop=0.0, shuffle_candidates=False,
        )
        with torch.no_grad():
            out = model(b, compute_wrong_spec=True)
        sf = out["s_final"].numpy()
        sw = out["s_final_wrong"].numpy()
        si = out["s_ind"].numpy()
        siw = out["s_ind_wrong"].numpy()
        cv = b["cand_valid"].numpy()
        wv = b["wrong_valid"].numpy()
        for bi, m_id in enumerate(mids):
            k_n = int(cv[bi].sum())
            if k_n < 2:
                continue
            bio = slate_is_bio[m_id, 1:k_n].astype(bool)
            # Final head
            ra, rd = sf[bi, 0], sf[bi, 1:k_n]
            buckets["final_real_all"].append(float((ra > rd).mean() + 0.5 * (ra == rd).mean()))
            if bio.any():
                buckets["final_real_bio"].append(float((ra > rd[bio]).mean() + 0.5 * (ra == rd[bio]).mean()))
            if (~bio).any():
                buckets["final_real_pubchem"].append(float((ra > rd[~bio]).mean() + 0.5 * (ra == rd[~bio]).mean()))
            # Ind head
            ria, rid = si[bi, 0], si[bi, 1:k_n]
            if bio.any():
                buckets["ind_real_bio"].append(float((ria > rid[bio]).mean() + 0.5 * (ria == rid[bio]).mean()))
            if (~bio).any():
                buckets["ind_real_pubchem"].append(float((ria > rid[~bio]).mean() + 0.5 * (ria == rid[~bio]).mean()))
            if wv[bi]:
                wa, wd = sw[bi, 0], sw[bi, 1:k_n]
                buckets["final_wrong_all"].append(float((wa > wd).mean() + 0.5 * (wa == wd).mean()))
                if bio.any():
                    buckets["final_wrong_bio"].append(float((wa > wd[bio]).mean() + 0.5 * (wa == wd[bio]).mean()))
                if (~bio).any():
                    buckets["final_wrong_pubchem"].append(float((wa > wd[~bio]).mean() + 0.5 * (wa == wd[~bio]).mean()))
                wia, wid = siw[bi, 0], siw[bi, 1:k_n]
                if bio.any():
                    buckets["ind_wrong_bio"].append(float((wia > wid[bio]).mean() + 0.5 * (wia == wid[bio]).mean()))
                if (~bio).any():
                    buckets["ind_wrong_pubchem"].append(float((wia > wid[~bio]).mean() + 0.5 * (wia == wid[~bio]).mean()))

    val_bio_vs_pubchem = {k: {"n": len(v), "mean_auc": round(float(np.mean(v)), 5)} for k, v in buckets.items()}

    # 3. Phase-0 dev04 NP datasets standalone AUC/MRR & orthogonality vs GLACIER v2 / FIORA v2 / ens4 / FLARE v2
    ap = pq.read_table(scores_path).to_pandas()
    cand = pq.read_table(BUNDLE_DIR / "candidates.parquet").to_pandas()
    fi = pq.read_table(FIORA_PQ, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    ds_list = ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"]
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=[("dataset", "in", ds_list)]).to_pandas()
    ch_fl = pq.read_table(INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet", filters=[("dataset", "in", ds_list)]).to_pandas()

    df = ap.merge(cand[["dataset", "molecule_id", "key", "orig_row", "is_answer", "formula_key", "glacier_v2_bf"]], on=["dataset", "molecule_id", "key", "orig_row"])
    df = df.merge(fi, on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    df = df.merge(ch_rk[["dataset", "molecule_id", "key", "orig_row", "cos_ens4_zscore_mean"]], on=["dataset", "molecule_id", "key", "orig_row"], how="left")
    df = df.merge(ch_fl[["dataset", "molecule_id", "key", "orig_row", "flare_v2_score_fe"]], on=["dataset", "molecule_id", "key", "orig_row"], how="left")

    dev04_vs_existing: dict[str, Any] = {}
    for ds in ds_list:
        sub = df[df["dataset"] == ds]
        ds_rec: dict[str, Any] = {}
        for col in ("ap_final_sf_lse", "ap_ind_lse", "glacier_v2_bf", "fiora_u16_hybrid", "cos_ens4_zscore_mean", "flare_v2_score_fe"):
            aucs, mrrs, rhos = [], [], []
            for _, g in sub.groupby("molecule_id"):
                a = g[g["is_answer"]]
                if len(a) == 0:
                    continue
                sf = g[g["formula_key"] == a["formula_key"].iloc[0]]
                v = sf[col].to_numpy(dtype=np.float64)
                is_a = sf["is_answer"].to_numpy(dtype=bool)
                if not np.isfinite(v[is_a]).any():
                    continue
                av = float(np.nanmax(v[is_a]))
                dec = v[~is_a]
                dec = dec[np.isfinite(dec)]
                if len(dec) == 0:
                    continue
                aucs.append(float((av > dec).mean() + 0.5 * (av == dec).mean()))
                r = 1 + int((dec > av).sum())
                mrrs.append(1.0 / r if r <= 25 else 0.0)
                if col != "ap_final_sf_lse":
                    x = g["ap_final_sf_lse"].to_numpy(dtype=np.float64)
                    y = g[col].to_numpy(dtype=np.float64)
                    ok = np.isfinite(x) & np.isfinite(y)
                    if ok.sum() >= 5 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                        rhos.append(float(spearmanr(x[ok], y[ok]).statistic))
            ds_rec[col] = {
                "n_sf_mols": len(aucs),
                "sf_auc": round(float(np.mean(aucs)), 5),
                "sf_mrr25": round(float(np.mean(mrrs)), 5),
                "median_spearman_vs_ap_final_sf_lse": (round(float(np.median(rhos)), 5) if rhos else 1.0),
            }
        dev04_vs_existing[ds] = ds_rec

    # 4. S_sel exposure_did vs FLARE v2 on Phase-0 NP datasets (population="sel", ZERO S_conf, ZERO CASMI)
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sig_frame = ap[["dataset", "molecule_id", "key", "orig_row", "ap_final_sf_lse"]].rename(columns={"ap_final_sf_lse": "score"})
    aligned = U.align(sig_frame, "score")

    pm = pq.read_table(PACK_DIR / "molecules.parquet", columns=["ik14", "is_val", "has_non_e180"]).to_pandas()
    train_all = set(pm.loc[~pm["is_val"].astype(bool), "ik14"].astype(str))
    train_ne = set(pm.loc[(~pm["is_val"].astype(bool)) & pm["has_non_e180"].astype(bool), "ik14"].astype(str))

    did_df = U.rows[["dataset", "molecule_id", "key", "is_answer"]].copy()
    mol_scaf = dict(zip(U.molecules["molecule_id"].astype(str), U.molecules["scaffold_group_id"].astype(str)))
    did_df["scaffold_group_id"] = did_df["molecule_id"].astype(str).map(mol_scaf)
    did_df["sig"] = aligned
    did_df["flare_v2"] = U.rows["flare_v2"].to_numpy(dtype=np.float64)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is None:
            m = Chem.MolFromSmiles(smi)
            f = gen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = f
        return f

    smis = U.rows["smiles"].astype(str).to_numpy()
    tani = np.zeros(len(U.rows), dtype=np.float64)
    for mi in range(U.n_molecules):
        r0, r1 = int(U.group_ptr[mi]), int(U.group_ptr[mi + 1])
        afp = _fp(smis[int(U.answer_idx[mi])])
        if afp is None:
            continue
        for r in range(r0, r1):
            rfp = _fp(smis[r])
            if rfp is not None:
                tani[r] = DataStructs.TanimotoSimilarity(afp, rfp)
    did_df["tbin"] = pd.cut(tani, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)
    did_df = did_df[np.isfinite(did_df["sig"])].reset_index(drop=True)
    r_keys = did_df["key"].astype(str).str[:14]

    d1 = did_df.copy()
    d1["exposure"] = np.where(r_keys.isin(train_all), "train_pos", "unseen")
    exp_all = SS.exposure_did(d1, "sig", "flare_v2", n_boot=2000)

    d2 = did_df.copy()
    d2["exposure"] = np.where(r_keys.isin(train_ne), "train_pos", "unseen")
    exp_ne = SS.exposure_did(d2, "sig", "flare_v2", n_boot=2000)

    report = {
        "schema_version": "w19b_phase0_forensic_audit/v1",
        "casmi_files_read": 0,
        "s_conf_files_read": 0,
        "checkpoint": {
            "path": str(ckpt_path),
            "bytes": ckpt_bytes,
            "sha256": ckpt_sha,
            "model_health_pass": bool(mh_ok),
            "model_health_issues": list(mh_issues),
        },
        "val_non_e180_bio_vs_pubchem_160_slates": val_bio_vs_pubchem,
        "dev04_phase0_vs_existing_paradigms": dev04_vs_existing,
        "s_sel_phase0_np_exposure_did": {
            "n_aligned_rows": int(len(did_df)),
            "train_pos": exp_all,
            "real_non_e180": exp_ne,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {report['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
