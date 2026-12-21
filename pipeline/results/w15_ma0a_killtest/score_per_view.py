"""MA-0A: per-spectrum ("per-view") re-scoring of shipped W13-C1 v2 + T07 on dev04 (folds 0..4 only, 0 CU).

For every shortlisted `(dataset, molecule_id, key, orig_row)` of the dev04 cube, and for every query spectrum
(view) of the molecule in `queries/up_to_16_spectra.parquet`, this script stores:

  - `h2_v`: Head-2 MaxSim+global score of the candidate against view `v` alone,
  - `h1_v`: Head-1 dot product `y_cand @ fp_logits_v` against view `v` alone.

The shipped scorer (`SubformulaRankerScorer.score_shortlist`, `per_candidate_formula=True`,
`infer_missing_adduct=True`) computes `h2 = mean_v h2_v` and `h1 = y @ mean_v fp_logits_v = mean_v h1_v`, so the
flat 1/K mean of these per-view values reproduces the shipped T07 cache (checked in `build_variants.py`).

Per view and per candidate formula it also stores the effective adduct (inferred when missing), polarity, collision
energy, number of peaks, and the fraction of the tokenized intensity that has no subformula assignment
(`unassigned_tic_v`).

LOCKS: reads only `fold in {"0","1","2","3","4"}` molecules (pyarrow predicate filters inside every read of the cube
and of the spectra files); refuses any dataset or path containing "casmi"; never reads `external_check` rows.
Writes only to this worktree's `build/w15_ma0a_killtest/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation.dev04_cube import DEFAULT_SHARED_CUBE, DEV_DATASETS, assert_no_casmi  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_FOLDS = ["0", "1", "2", "3", "4"]
CKPT_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
WORK_DIR = OUT / "w15_ma0a_killtest"
SCORES_OUT = WORK_DIR / "per_view_scores.parquet"
META_OUT = WORK_DIR / "per_view_meta.parquet"
RUN_JSON = Path(__file__).resolve().parent / "per_view_scoring_run.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi_path(paths) -> None:
    """Refuse any path naming a CASMI external-check set or the sealed board split."""
    for p in paths:
        low = str(p).lower()
        if "casmi" in low or "sealed" in low:
            raise PermissionError(f"STRICT LOCK: refused path {p!s}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev04_molecules() -> pd.DataFrame:
    """Cube molecules with `fold in 0..4` only (predicate pushed into the parquet read)."""
    p = DEFAULT_SHARED_CUBE / "molecules.parquet"
    assert_no_casmi_path([p])
    mols = pq.read_table(p, filters=[("fold", "in", DEV_FOLDS)]).to_pandas()
    assert set(mols["fold"].astype(str)) <= set(DEV_FOLDS)
    assert bool(mols["is_dev04"].all())
    assert_no_casmi(mols["dataset"].unique().tolist())
    return mols.reset_index(drop=True)


def load_dev04_shortlist(mols: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Shortlisted cube candidate rows of the fold 0..4 molecules only (predicates pushed into the read)."""
    p = DEFAULT_SHARED_CUBE / "base_candidates.parquet"
    cols = columns or ["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist", "is_answer", "has_glacier"]
    mids = sorted(set(mols["molecule_id"].astype(str)))
    tbl = pq.read_table(p, columns=cols, filters=[("molecule_id", "in", mids), ("in_shortlist", "==", True)])
    df = tbl.to_pandas()
    allowed = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    keep = np.fromiter(((d, m) in allowed for d, m in zip(df["dataset"].astype(str), df["molecule_id"].astype(str))), bool, len(df))
    df = df[keep].reset_index(drop=True)
    assert_no_casmi(df["dataset"].unique().tolist())
    return df


def spectra_path(ds: str) -> Path:
    assert_no_casmi([ds])
    idx = json.loads((INPUTS / "evaluation" / "index.json").read_text(encoding="utf-8"))
    p = Path(idx["datasets"][ds]["dir"]) / "queries" / "up_to_16_spectra.parquet"
    assert_no_casmi_path([p])
    return p


def load_dev04_spectra(mols: pd.DataFrame) -> pd.DataFrame:
    """All query spectra (up to 16 per molecule) of the fold 0..4 molecules, in file order, with `view_idx`."""
    parts = []
    for ds in DEV_DATASETS:
        mids = sorted(set(mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str)))
        if not mids:
            continue
        sdf = pq.read_table(
            spectra_path(ds),
            columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                     "adduct", "ionization_mode", "collision_energy_ev"],
            filters=[("molecule_id", "in", mids)],
        ).to_pandas()
        sdf["molecule_id"] = sdf["molecule_id"].astype(str)
        sdf = sdf[sdf["molecule_id"].isin(set(mids))].copy()
        sdf.insert(0, "dataset", ds)
        sdf["view_idx"] = sdf.groupby("molecule_id", sort=False).cumcount().astype(np.int32)
        parts.append(sdf)
    return pd.concat(parts, ignore_index=True)


def _score_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker: per-view scores for one shard of molecules (1 torch thread)."""
    import torch

    from pipeline.subformula_ranker.data import (
        UNKNOWN_ADDUCT_ID,
        encode_adduct_id,
        encode_energy_vec,
        encode_polarity_id,
    )
    from pipeline.subformula_ranker.model import score_candidates
    from pipeline.subformula_ranker.scorer import (
        _SPEC_ARRAY_KEYS,
        SubformulaRankerScorer,
        _unpack_fp5286,
        parse_collision_energy,
    )
    from pipeline.subformula_ranker.tokenizer import infer_adduct_from_precursor, tokenize_spectrum

    torch.set_num_threads(1)
    t0 = time.monotonic()
    scorer = SubformulaRankerScorer(Path(payload["ckpt"]), device="cpu", use_amp=False)
    model = scorer.model

    sc_rows: list[tuple] = []
    meta_rows: list[tuple] = []
    n_pairs = 0
    for mol in payload["mols"]:
        ds, mid = mol["dataset"], mol["molecule_id"]
        recs = mol["spectra"]
        smiles = mol["smiles"]
        row_ids = mol["rows"]  # list of (key, orig_row)
        scorer._ensure_smiles_encoded(smiles)
        groups: dict[str, list[int]] = {}
        for j, smi in enumerate(smiles):
            if scorer._smi_cache.get(smi) is None:
                continue
            form = scorer._get_smiles_formula(smi, neutralize=True)
            groups.setdefault(form, []).append(j)
        for form, js in groups.items():
            n_pairs += 1
            toks, adds, pols, ens, stps, stats = [], [], [], [], [], []
            for rec in recs:
                adduct = str(rec["adduct"])
                pol_hint = rec.get("polarity")
                eff = adduct
                if encode_adduct_id(adduct) == UNKNOWN_ADDUCT_ID:
                    inf = infer_adduct_from_precursor(float(rec["precursor_mz"]), form, polarity=pol_hint)
                    if inf is not None:
                        eff = inf
                tok = tokenize_spectrum(rec["mzs"], rec["intensities"], float(rec["precursor_mz"]), form, eff, cfg=scorer.tok_cfg)
                toks.append(tok)
                adds.append(encode_adduct_id(eff))
                pols.append(encode_polarity_id(eff, pol_hint))
                ce_v, stp_v = parse_collision_energy(rec.get("collision_energy_ev"))
                ens.append(encode_energy_vec(ce_v))
                stps.append(stp_v)
                pm = np.asarray(tok["peak_mask"], bool)
                ri = np.asarray(tok["peak_rel_inten"], np.float64)[pm]
                af = np.asarray(tok["assigned_flag"], bool)[pm]
                tic = float(ri.sum())
                unassigned = float(ri[~af].sum() / tic) if tic > 0 else 1.0
                stats.append((eff, int(tok["num_peaks"]), int(af.sum()), unassigned))
            with torch.inference_mode():
                sb = {k: torch.from_numpy(np.stack([t[k] for t in toks], axis=0)) for k in _SPEC_ARRAY_KEYS}
                sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32)
                sb["adduct_id"] = torch.tensor(adds, dtype=torch.long)
                sb["polarity_id"] = torch.tensor(pols, dtype=torch.long)
                sb["energy_vec"] = torch.from_numpy(np.stack(ens, axis=0))
                sb["is_stepped_ce"] = torch.tensor(stps, dtype=torch.long)
                enc = model.encode_spectra(sb)
                items = [scorer._smi_cache[smiles[j]] for j in js]
                n_c = len(items)
                max_atoms = max(it[0].shape[0] for it in items)
                d_model = items[0][0].shape[1]
                at = np.zeros((n_c, max_atoms, d_model), dtype=np.float32)
                am = np.zeros((n_c, max_atoms), dtype=bool)
                for q, it in enumerate(items):
                    at[q, : it[0].shape[0]] = it[0].astype(np.float32, copy=False)
                    am[q, : it[0].shape[0]] = True
                mg = np.stack([it[1].astype(np.float32, copy=False) for it in items], axis=0)
                sc = score_candidates(
                    enc["peak_tokens"].float(), enc["peak_mask"], enc["peak_weights"].float(), enc["global_vec"].float(),
                    torch.from_numpy(at), torch.from_numpy(am), torch.from_numpy(mg),
                    alpha=scorer.alpha, gamma=scorer.gamma,
                )
                h2_vk = sc["score"].detach().cpu().numpy().astype(np.float64)  # (V, K)
                fp_v = enc["fp_logits"].detach().float().cpu().numpy().astype(np.float64)  # (V, 5286)
            y = _unpack_fp5286(np.stack([it[2] for it in items], axis=0)).astype(np.float64)  # (K, 5286)
            h1_vk = fp_v @ y.T  # (V, K)
            for v, rec in enumerate(recs):
                eff, n_pk, n_as, un = stats[v]
                meta_rows.append((ds, mid, form, int(rec["view_idx"]), str(rec["spectrum_id"]), str(rec["adduct"]), eff,
                                  int(pols[v]), rec.get("collision_energy_ev"), n_pk, n_as, un))
                for q, j in enumerate(js):
                    key, orow = row_ids[j]
                    sc_rows.append((ds, mid, key, int(orow), form, int(rec["view_idx"]), float(h2_vk[v, q]), float(h1_vk[v, q])))
    return {
        "shard": payload["shard"],
        "sc_rows": sc_rows,
        "meta_rows": meta_rows,
        "n_pairs": n_pairs,
        "n_mols": len(payload["mols"]),
        "seconds": time.monotonic() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit-mols", type=int, default=0, help="debug: score only the first N molecules")
    ap.add_argument("--datasets", default=",".join(DEV_DATASETS))
    args = ap.parse_args()
    t0 = time.monotonic()

    mols = load_dev04_molecules()
    want = [d.strip() for d in args.datasets.split(",") if d.strip()]
    assert_no_casmi(want)
    mols = mols[mols["dataset"].isin(want)].reset_index(drop=True)
    cands = load_dev04_shortlist(mols)
    spec = load_dev04_spectra(mols)
    _log(f"dev04 folds 0..4: {len(mols):,} molecules, {len(cands):,} shortlist rows, {len(spec):,} spectra")

    spec_by = {}
    for (ds, mid), g in spec.groupby(["dataset", "molecule_id"], sort=False):
        recs = []
        for r in g.itertuples(index=False):
            ad = str(r.adduct)
            recs.append({
                "mzs": np.asarray(r.ms2_mzs, np.float64), "intensities": np.asarray(r.ms2_normalized_intensities, np.float64),
                "precursor_mz": float(r.precursor_mz), "adduct": ad, "polarity": None,  # T07 cache was scored without a polarity hint
                "collision_energy_ev": r.collision_energy_ev, "view_idx": int(r.view_idx), "spectrum_id": str(r.spectrum_id),
            })
        spec_by[(str(ds), str(mid))] = recs

    mol_items = []
    for (ds, mid), g in cands.groupby(["dataset", "molecule_id"], sort=False):
        recs = spec_by.get((str(ds), str(mid)))
        if not recs:
            continue
        mol_items.append({
            "dataset": str(ds), "molecule_id": str(mid), "spectra": recs,
            "smiles": g["smiles"].astype(str).tolist(),
            "rows": list(zip(g["key"].astype(str), g["orig_row"].astype(np.int64))),
        })
    if args.limit_mols:
        mol_items = mol_items[: args.limit_mols]
    # balance shards by (n_views x n_candidates)
    cost = np.array([len(m["spectra"]) * len(m["smiles"]) for m in mol_items], dtype=np.float64)
    n_sh = max(1, args.workers * 4)
    shards: list[list[dict]] = [[] for _ in range(n_sh)]
    load = np.zeros(n_sh)
    for i in np.argsort(-cost, kind="mergesort"):
        s = int(np.argmin(load))
        shards[s].append(mol_items[int(i)])
        load[s] += cost[int(i)]
    payloads = [{"shard": i, "ckpt": str(CKPT_PATH), "mols": sh} for i, sh in enumerate(shards) if sh]
    _log(f"Scoring {len(mol_items):,} molecules in {len(payloads)} shards on {args.workers} workers")

    sc_rows: list[tuple] = []
    meta_rows: list[tuple] = []
    shard_secs = []
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(_score_shard, payloads):
            sc_rows.extend(res["sc_rows"])
            meta_rows.extend(res["meta_rows"])
            shard_secs.append(res["seconds"])
            _log(f"shard {res['shard']:>3d}: {res['n_mols']:,} mols, {res['n_pairs']:,} (mol, formula) pairs in {res['seconds']:.1f}s")

    sc = pd.DataFrame(sc_rows, columns=["dataset", "molecule_id", "key", "orig_row", "formula", "view_idx", "h2_v", "h1_v"])
    meta = pd.DataFrame(meta_rows, columns=["dataset", "molecule_id", "formula", "view_idx", "spectrum_id", "adduct_raw",
                                            "adduct_eff", "polarity_id", "collision_energy_ev", "n_peaks", "n_assigned",
                                            "unassigned_tic"])
    meta["collision_energy_ev"] = meta["collision_energy_ev"].astype(str)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if not args.limit_mols and want == list(DEV_DATASETS) else ".debug"
    sc_path = SCORES_OUT.with_suffix(suffix + ".parquet") if suffix else SCORES_OUT
    mt_path = META_OUT.with_suffix(suffix + ".parquet") if suffix else META_OUT
    pq.write_table(pa.Table.from_pandas(sc, preserve_index=False), sc_path)
    pq.write_table(pa.Table.from_pandas(meta, preserve_index=False), mt_path)
    elapsed = time.monotonic() - t0
    run = {
        "casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False,
        "folds": DEV_FOLDS, "checkpoint": str(CKPT_PATH), "checkpoint_sha256": sha256_file(CKPT_PATH),
        "flags": {"per_candidate_formula": True, "infer_missing_adduct": True},
        "n_molecules": int(len(mol_items)), "n_shortlist_rows": int(len(cands)), "n_spectra": int(len(spec)),
        "n_score_rows": int(len(sc)), "n_meta_rows": int(len(meta)),
        "workers": int(args.workers), "wall_seconds": round(elapsed, 2),
        "cpu_seconds_sum_shards": round(float(np.sum(shard_secs)), 2),
        "outputs": {
            str(p.relative_to(ROOT)): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in (sc_path, mt_path)
        },
    }
    if not suffix:
        RUN_JSON.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    _log(json.dumps({k: v for k, v in run.items() if k != "outputs"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
