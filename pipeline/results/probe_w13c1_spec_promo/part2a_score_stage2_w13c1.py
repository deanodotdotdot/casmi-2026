"""W13-C1 Probe 2 — Part 2A Step 1: Score Track 2 live Stage-2 pools with W13-C1 v2 on CPU.

Scores every `(dataset, molecule_id, smiles)` pair in the `dev04` (`enveda_0_4`, `timsbench`,
`public_np_0_4`, `gnps_0_4`) Track 2 `live` Stage-2 pools (`noref` union `twins`, after e180 filter)
using `W13-C1` v2 (`w13c1_subformula_v2_last.pt`) on local CPU (`nice -n 10`, max 8 workers,
`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).

Outputs `build/probe_w13c1_spec_promo/stage2_w13c1_v2_scores.parquet` with columns:
  - `dataset`, `molecule_id`, `smiles`, `h2_maxsim`, `h1_bce`, `h1_binT35`, `h1_soft_tani`

Strict rules:
- 0-CU local CPU only.
- ZERO CASMI reads (`casmi_files_read = 0`).
- ZERO `final_slice_t1.txt` overlap.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
import torch

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.subformula_ranker.data import encode_adduct_id, encode_energy_vec, encode_polarity_id
from pipeline.subformula_ranker.fp_targets import FP_TOTAL_BITS
from pipeline.subformula_ranker.model import score_candidates
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer, _unpack_fp5286, parse_collision_energy
from pipeline.subformula_ranker.tokenizer import tokenize_spectrum

CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
MODEL_CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
OUT_DIR = OUT / "probe_w13c1_spec_promo"
OUT_PQ = OUT_DIR / "stage2_w13c1_v2_scores.parquet"
N_WORKERS = 7

_WORKER_SCORER: SubformulaRankerScorer | None = None


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _worker_init() -> None:
    global _WORKER_SCORER
    mp_worker_initializer()
    torch.set_num_threads(1)
    _WORKER_SCORER = SubformulaRankerScorer(
        MODEL_CKPT, device="cpu", mol_batch_size=128, spec_batch_size=64, use_amp=False
    )


def _score_shard(shard: list[dict[str, Any]]) -> list[tuple[str, str, str, float, float, float, float]]:
    """Score a shard of molecules: each item has dataset, molecule_id, formula, spectra, smiles_list."""
    scorer = _WORKER_SCORER
    assert scorer is not None
    # Collect all unique SMILES in this shard and encode once
    all_smis: list[str] = []
    for item in shard:
        all_smis.extend(item["smiles_list"])
    scorer._ensure_smiles_encoded(all_smis)

    # Encode all spectra in this shard
    mol_spectra = {i: item["spectra"] for i, item in enumerate(shard)}
    mol_formulas = {i: item["formula"] for i, item in enumerate(shard)}

    # Also need mean_fp_probs (sigmoid(fp_logits).mean(dim=0)) for h1_binT35 and h1_soft_tani
    flat_toks: list[dict[str, Any]] = []
    flat_add: list[int] = []
    flat_pol: list[int] = []
    flat_en: list[np.ndarray] = []
    flat_stp: list[int] = []
    mol_slices: list[tuple[int, int, int]] = []
    for mi, recs in mol_spectra.items():
        if not recs:
            continue
        form = mol_formulas[mi]
        s0 = len(flat_toks)
        for rec in recs:
            tok = tokenize_spectrum(
                rec["mzs"], rec["intensities"], float(rec["precursor_mz"]), form, str(rec["adduct"]), cfg=scorer.tok_cfg
            )
            flat_toks.append(tok)
            flat_add.append(encode_adduct_id(str(rec["adduct"])))
            flat_pol.append(encode_polarity_id(str(rec["adduct"])))
            ce_v, stp_v = parse_collision_energy(rec.get("collision_energy_ev"))
            flat_en.append(encode_energy_vec(ce_v))
            flat_stp.append(stp_v)
        mol_slices.append((mi, s0, len(flat_toks)))

    if not flat_toks:
        return []

    spec_array_keys = (
        "cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag",
        "peak_mz", "peak_nl_mz", "peak_rel_inten", "peak_log_inten", "peak_mask",
    )
    all_pt, all_pm, all_pw, all_gv, all_fp = [], [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(flat_toks), scorer.spec_batch_size):
            j = min(i + scorer.spec_batch_size, len(flat_toks))
            chunk = flat_toks[i:j]
            sb = {k: torch.from_numpy(np.stack([t[k] for t in chunk], axis=0)) for k in spec_array_keys}
            sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in chunk], dtype=torch.float32)
            sb["adduct_id"] = torch.tensor(flat_add[i:j], dtype=torch.long)
            sb["polarity_id"] = torch.tensor(flat_pol[i:j], dtype=torch.long)
            sb["energy_vec"] = torch.from_numpy(np.stack(flat_en[i:j], axis=0))
            sb["is_stepped_ce"] = torch.tensor(flat_stp[i:j], dtype=torch.long)
            enc = scorer.model.encode_spectra(sb)
            all_pt.append(enc["peak_tokens"].detach().to(torch.float32))
            all_pm.append(enc["peak_mask"].detach())
            all_pw.append(enc["peak_weights"].detach().to(torch.float32))
            all_gv.append(enc["global_vec"].detach().to(torch.float32))
            all_fp.append(enc["fp_logits"].detach().to(torch.float32))

    pt_cat = torch.cat(all_pt, dim=0)
    pm_cat = torch.cat(all_pm, dim=0)
    pw_cat = torch.cat(all_pw, dim=0)
    gv_cat = torch.cat(all_gv, dim=0)
    fp_cat = torch.cat(all_fp, dim=0)

    rows: list[tuple[str, str, str, float, float, float, float]] = []
    with torch.inference_mode():
        for mi, s0, s1 in mol_slices:
            item = shard[mi]
            ds = item["dataset"]
            mid = item["molecule_id"]
            smis = item["smiles_list"]

            ok_smis: list[str] = []
            cached: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for smi in smis:
                c = scorer._smi_cache.get(smi)
                if c is not None:
                    ok_smis.append(smi)
                    cached.append(c)
            if not ok_smis:
                continue

            fp_logits_m = fp_cat[s0:s1]
            mean_logits = fp_logits_m.mean(dim=0).numpy().astype(np.float64)
            mean_probs = torch.sigmoid(fp_logits_m).mean(dim=0).numpy().astype(np.float64)
            p_bin35 = (mean_probs >= 0.35).astype(np.float64)
            p_bin35_sum = float(p_bin35.sum())
            p_prob_sum = float(mean_probs.sum())

            fp_packed = np.stack([c[2] for c in cached], axis=0)
            y_cand = _unpack_fp5286(fp_packed).astype(np.float64)
            y_sums = y_cand.sum(axis=1)

            h1_bce_vals = y_cand @ mean_logits
            inter_bin35 = y_cand @ p_bin35
            h1_bin35_vals = inter_bin35 / np.maximum(y_sums + p_bin35_sum - inter_bin35, 1.0)
            inter_soft = y_cand @ mean_probs
            h1_soft_vals = inter_soft / np.maximum(y_sums + p_prob_sum - inter_soft, 1e-8)

            n_cand = len(cached)
            max_atoms = max(c[0].shape[0] for c in cached)
            d_model = cached[0][0].shape[1]
            atom_toks_np = np.zeros((n_cand, max_atoms, d_model), dtype=np.float32)
            atom_mask_np = np.zeros((n_cand, max_atoms), dtype=bool)
            g_vecs_np = np.stack([c[1].astype(np.float32, copy=False) for c in cached], axis=0)
            for j, c in enumerate(cached):
                na = c[0].shape[0]
                atom_toks_np[j, :na] = c[0].astype(np.float32, copy=False)
                atom_mask_np[j, :na] = True

            sc_out = score_candidates(
                pt_cat[s0:s1],
                pm_cat[s0:s1],
                pw_cat[s0:s1],
                gv_cat[s0:s1],
                torch.from_numpy(atom_toks_np),
                torch.from_numpy(atom_mask_np),
                torch.from_numpy(g_vecs_np),
                alpha=scorer.alpha,
                gamma=scorer.gamma,
            )
            h2_vals = sc_out["score"].mean(dim=0).numpy().astype(np.float64)

            for smi, h2v, h1v, hb35, hsoft in zip(ok_smis, h2_vals, h1_bce_vals, h1_bin35_vals, h1_soft_vals):
                rows.append((ds, mid, smi, float(h2v), float(h1v), float(hb35), float(hsoft)))

    # Clear cache on worker to keep memory bounded
    scorer._smi_cache.clear()
    return rows


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PQ.is_file():
        t_exist = pq.read_table(OUT_PQ)
        _log(f"Existing cache found at {OUT_PQ} with {t_exist.num_rows:,} rows; delete to recompute.")
        return 0

    _log("Loading static Track 2 live Stage-2 pools (0 CASMI)...")
    st = P2.load_static(CACHE_DIR)
    e180 = R51A._load_e180()
    mols_df = st["molecules"]
    DC.assert_no_casmi(mols_df["dataset"].unique().tolist())

    mid_to_ds = dict(zip(mols_df["molecule_id"].astype(str), mols_df["dataset"].astype(str)))

    # Collect unique (dataset, molecule_id) -> set of candidate SMILES across noref & twins (novA + novB)
    mol_smis: dict[tuple[str, str], set[str]] = {}
    for mode in ("noref", "twins"):
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        for it in hyg_it:
            mid = str(it["molecule_id"])
            ds = mid_to_ds[mid]
            s_set = mol_smis.setdefault((ds, mid), set())
            for novs in (it["novA"], it["novB"]):
                for g in novs:
                    smi = str(g.get("smiles", "") or "")
                    if smi:
                        s_set.add(smi)

    total_pairs = sum(len(v) for v in mol_smis.values())
    total_unique_smis = len({s for v in mol_smis.values() for s in v})
    _log(f"Collected {total_pairs:,} (mol, smiles) pairs ({total_unique_smis:,} unique SMILES) across {len(mol_smis):,} molecules.")

    # Resolve neutral formula per (dataset, molecule_id) from dev04_cube base_candidates (exact match to eval_w13c1_dev04.py)
    cube_dir = DC.resolve_cube_dir()
    base_df = pq.read_table(cube_dir / "base_candidates.parquet", columns=["dataset", "molecule_id", "smiles"]).to_pandas()
    DC.assert_no_casmi(base_df["dataset"].unique().tolist())
    mid_to_form: dict[tuple[str, str], str] = {}
    for (ds, mid), grp in base_df.groupby(["dataset", "molecule_id"], sort=False):
        smi0 = str(grp["smiles"].iloc[0])
        m0 = Chem.MolFromSmiles(smi0)
        mid_to_form[(str(ds), str(mid))] = rdMolDescriptors.CalcMolFormula(m0) if m0 is not None else ""

    # Load spectra for dev04 datasets via evaluation/index.json (0 CASMI reads)
    with open(INPUTS / "evaluation" / "index.json", encoding="utf-8") as fh:
        eval_idx = json.load(fh)
    DC.assert_no_casmi(DC.DEV_DATASETS)
    mol_spectra: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in DC.DEV_DATASETS:
        ds_dir = Path(eval_idx["datasets"][ds]["dir"])
        sp_path = ds_dir / "queries" / "up_to_16_spectra.parquet"
        sdf = pq.read_table(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "collision_energy_ev"],
        ).to_pandas()
        want_mids = {m for d, m in mol_smis if d == ds}
        sdf = sdf[sdf["molecule_id"].astype(str).isin(want_mids)]
        for mid, grp in sdf.groupby("molecule_id", sort=False):
            recs = []
            for r in grp.itertuples(index=False):
                ce = r.collision_energy_ev
                if isinstance(ce, np.ndarray):
                    ce = ce.tolist()
                recs.append(
                    {
                        "mzs": np.asarray(r.ms2_mzs, dtype=np.float64),
                        "intensities": np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                        "precursor_mz": float(r.precursor_mz),
                        "adduct": str(r.adduct),
                        "collision_energy_ev": ce,
                    }
                )
            mol_spectra[(ds, str(mid))] = recs
    _log(f"Loaded spectra for {len(mol_spectra):,} molecules.")

    # Build molecule items and shard into small batches (e.g. 64 molecules per task for smooth progress)
    tasks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for (ds, mid), smi_set in sorted(mol_smis.items()):
        if not smi_set or (ds, mid) not in mol_spectra:
            continue
        cur.append(
            {
                "dataset": ds,
                "molecule_id": mid,
                "formula": mid_to_form.get((ds, mid), ""),
                "spectra": mol_spectra[(ds, mid)],
                "smiles_list": sorted(smi_set),
            }
        )
        if len(cur) >= 48:
            tasks.append(cur)
            cur = []
    if cur:
        tasks.append(cur)

    _log(f"Scoring {len(tasks)} shards ({len(mol_smis):,} mols, {total_pairs:,} pairs) on {N_WORKERS} CPU workers...")
    all_rows: list[tuple[str, str, str, float, float, float, float]] = []
    t_s = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init) as ex:
        for idx, part in enumerate(ex.map(_score_shard, tasks), start=1):
            all_rows.extend(part)
            if idx % 10 == 0 or idx == len(tasks):
                _log(f"  Shard {idx}/{len(tasks)}: {len(all_rows):,} pairs scored ({time.time() - t_s:.1f}s)")

    out_df = pd.DataFrame(
        all_rows,
        columns=["dataset", "molecule_id", "smiles", "h2_maxsim", "h1_bce", "h1_binT35", "h1_soft_tani"],
    )
    DC._atomic_write_parquet(OUT_PQ, out_df)
    _log(f"Wrote {len(out_df):,} rows to {OUT_PQ} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
