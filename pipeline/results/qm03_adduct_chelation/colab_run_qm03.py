"""Stage-0 / Stage-1 Colab `1x L4` (`<= 1.0 CU`) runner for `QM-03` (Adduct-Routed Chelation & Dehydration).

IMPORTANT (`AGENTS.md` Two-Role Rule):
  - Stage 0 runs `--prepare-only` / `--dry-run` ONLY (`0 CU`, zero Colab calls, zero CASMI reads).
  - `--run-colab` is coordinator-only AFTER fresh read-only reviewer `PASS`.
  - Clean-room `MIT` `aimnet` (`isayevlab/aimnetcentral`) ONLY; installed inside the remote
    Colab VM, NEVER into local `.venv`.

Workflow:
  1. Select ONLY `dev04` queries (`folds 0-4`, zero `external_check`/CASMI) that have at least
     one spectrum in `{[M+Na]+, [M+K]+, [M-H2O+H]+, [M-2H2O+H]+, [M+Cl]-}` across all 4
     `DEV_DATASETS`, extract their top-25 shortlist SMILES (stereo-stripped), and report exact
     molecule & unique-SMILES counts per adduct across `enveda_0_4`, `timsbench`, `public_np`,
     and `gnps_0_4`.
  2. Reuse read-only `build/qm_shared_cache/neutral_conformers_fast_kill_top25.parquet` and
     `build/qm_shared_cache/aimnet_cache_fast_kill_aimnet2.parquet` for any overlapping SMILES;
     embed only missing stereo-stripped neutral conformers via `pipeline/qm/conformers.py`
     (hard `3.0 s` worker-kill timeout).
  3. Build ONLY missing `AIMNet2` geometries needed for the routed adducts:
     - Neutral geometries (for `V_min` charges and `Cl-` baseline) where not already cached,
     - `[M+Cl]-` (`Z=17`, `charge=-1`) H-bond pocket geometries for `[M+Cl]-`-routed SMILES,
     - `[c - H2O + H]+` (`charge=+1`) neutral-anchored dehydration geometries + missing `+1`
       protomers (`K <= 3`) for `[M-H2O+H]+`/`[M-2H2O+H]+`-routed SMILES,
     - Reference `H2O` (`q=0`) and `Cl-` (`q=-1`).
  4. On Colab `1x L4` (`--run-colab`, zero RDKit dependency inside remote VM):
     - Install `aimnet pyarrow pandas` cleanly inside the remote VM.
     - Run zero-RDKit 5-molecule `run_aimnet_smoke_check()` AND probe whether `AIMNet2` natively
       supports `Z=11` (`Na+`), recording `na_z11_supported` in `smoke.json`.
     - Evaluate all `QM-03` geometries in ONE batched GPU pass and download
       `aimnet_cache_qm03_<model>.parquet` with SHA-256 verification.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import colab_client as CC
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.paths import INPUTS, OUT
from pipeline.qm.adduct_chelation import (
    ALKALI_ADDUCTS,
    CL_ADDUCTS,
    DEHYD_ADDUCTS,
    QM03_ROUTED_ADDUCTS,
    build_qm03_inputs_for_smiles,
    build_reference_qm03_inputs,
)
from pipeline.qm.aimnet_runner import validate_aimnet_model_name
from pipeline.qm.conformers import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MMFF_MAX_ITERS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TIMEOUT_S,
    ConformerResult,
    assert_no_casmi_datasets,
    generate_conformers_batch,
    load_conformer_cache,
    save_conformer_cache,
    strip_stereo_smiles,
)
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

WORK_BUILD = OUT / "qm03_adduct_chelation"
SHARED_NEUTRAL_CACHE = INPUTS / "qm_shared_cache" / "neutral_conformers_fast_kill_top25.parquet"
SHARED_AIMNET_CACHE = INPUTS / "qm_shared_cache" / "aimnet_cache_fast_kill_aimnet2.parquet"

REMOTE_WORKER_SCRIPT = r'''"""Remote Colab GPU worker for QM-03 AIMNet2 single-point evaluation (zero RDKit)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/content/qm_code")

from pipeline.qm.aimnet_runner import (
    QMInputItem,
    evaluate_aimnet_batch,
    load_aimnet_calculator,
    run_aimnet_smoke_check,
    save_aimnet_cache,
)


def _probe_na_z11(calc) -> dict:
    """Probe whether the installed MIT AIMNet2 model natively accepts Z=11 (Na+)."""
    try:
        data = {
            "coord": torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.763, -0.596], [0.0, -0.763, -0.596], [0.0, 0.0, 2.30]],
                dtype=torch.float32,
            ),
            "numbers": torch.tensor([8, 1, 1, 11], dtype=torch.long),
            "charge": torch.tensor([1.0], dtype=torch.float32),
        }
        res = calc(data)
        e = float(res["energy"].detach().cpu().reshape(-1)[0])
        ok = bool(np.isfinite(e))
        return {"na_z11_supported": ok, "h2o_na_energy_ev": round(e, 6) if ok else None, "error": ""}
    except Exception as exc:
        return {"na_z11_supported": False, "h2o_na_energy_ev": None, "error": str(exc)[:240]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-parquet", required=True)
    ap.add_argument("--out-parquet", required=True)
    ap.add_argument("--smoke-json", required=True)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    print(f"[qm03-remote] Loading MIT AIMNet2 model={args.model}", flush=True)
    calc, _ = load_aimnet_calculator(args.model)
    smoke = run_aimnet_smoke_check(args.model, calculator=calc)
    smoke["na_z11_probe"] = _probe_na_z11(calc)
    Path(args.smoke_json).write_text(json.dumps(smoke, indent=2, sort_keys=True) + "\n")
    print("[qm03-remote] Smoke check:", json.dumps(smoke), flush=True)

    df = pd.read_parquet(args.inputs_parquet)
    print(f"[qm03-remote] Loaded {len(df)} geometries from {args.inputs_parquet}", flush=True)

    items = []
    for row in df.itertuples(index=False):
        n = int(row.n_atoms)
        nums = np.frombuffer(row.numbers_bytes, dtype="<i2").astype(np.int16, copy=True)
        xyz = np.frombuffer(row.coords_bytes, dtype="<f4").reshape(n, 3).astype(np.float32, copy=True)
        items.append(
            QMInputItem(
                cache_key=str(row.cache_key),
                canonical_smiles=str(row.canonical_smiles),
                site_idx=int(row.site_idx),
                charge=int(row.charge),
                mult=int(row.mult),
                numbers=nums,
                coords=xyz,
            )
        )

    batch_mode = str(smoke.get("recommended_batch_mode", "exact_len"))
    print(f"[qm03-remote] Evaluating with batch_mode={batch_mode}, batch_size={args.batch_size}", flush=True)
    t0 = time.perf_counter()
    outputs = evaluate_aimnet_batch(
        items,
        calculator=calc,
        model_name=args.model,
        batch_size=int(args.batch_size),
        batch_mode=batch_mode,
    )
    dt = time.perf_counter() - t0
    n_ok = sum(1 for r in outputs if r.ok)
    print(
        f"[qm03-remote] Finished {n_ok}/{len(outputs)} geometries in {dt:.1f}s "
        f"({len(outputs)/max(dt, 1e-6):.1f} geom/s)",
        flush=True,
    )
    save_aimnet_cache(
        outputs,
        Path(args.out_parquet),
        meta_json=Path(args.out_parquet).with_suffix(".meta.json"),
    )


if __name__ == "__main__":
    main()
'''


def _extract_base_nolib_scores(cube_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Load `dev04_cube` and extract `wave_d_s4_t1a_v2_t1c` `nolib` scores (zero CASMI)."""
    _manifest, molecules, base, channels = DC.load_cube(cube_dir)
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    nolib_by_ds: dict[str, np.ndarray] = {}

    def _capture(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        if str(ctx["mode"]) == "nolib":
            nolib_by_ds[str(ds)] = tot.copy()
        return tot, lib_v, cut_v

    judge._evaluate_arrangement_on_cube(
        molecules,
        base,
        channels,
        spec,
        tier="dev04",
        modes=("nolib",),
        hook=_capture,
        cube_dir=cube_dir,
    )

    scores = np.zeros(len(base), dtype=np.float64)
    for ds, arr in nolib_by_ds.items():
        mask = base["dataset"].astype(str).to_numpy() == ds
        scores[mask] = arr
    return molecules, base, scores


def load_routed_adducts_by_molecule(
    molecules: pd.DataFrame,
    *,
    datasets: tuple[str, ...] = DC.DEV_DATASETS,
) -> dict[tuple[str, str], set[str]]:
    """Map each `dev04` `(dataset, molecule_id)` to its set of observed `QM03_ROUTED_ADDUCTS`."""
    assert_no_casmi_datasets(list(datasets))
    dev_mask = molecules["is_dev04"].astype(bool).to_numpy(copy=True)
    if "fold" in molecules.columns:
        dev_mask &= molecules["fold"].astype(str).to_numpy() != "external_check"
    dev_keys = set(
        zip(
            molecules.loc[dev_mask, "dataset"].astype(str),
            molecules.loc[dev_mask, "molecule_id"].astype(str),
        )
    )

    mol_adducts: dict[tuple[str, str], set[str]] = {}
    for ds in datasets:
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(p, columns=["molecule_id", "adduct"]).to_pandas()
        for mid, add in zip(df["molecule_id"].astype(str), df["adduct"].astype(str)):
            if add not in QM03_ROUTED_ADDUCTS:
                continue
            key = (str(ds), mid)
            if key in dev_keys:
                mol_adducts.setdefault(key, set()).add(add)
    return mol_adducts


def extract_routed_dev04_shortlist(
    molecules: pd.DataFrame,
    candidates: pd.DataFrame,
    scores: np.ndarray,
    mol_adducts: Mapping[tuple[str, str], set[str]],
    *,
    top_k: int = 25,
) -> tuple[list[str], pd.DataFrame, dict[str, Any]]:
    """Extract top-K shortlist for `dev04` queries with >=1 adduct in `QM03_ROUTED_ADDUCTS`."""
    assert_no_casmi_datasets(molecules["dataset"].astype(str).unique().tolist())
    assert_no_casmi_datasets(candidates["dataset"].astype(str).unique().tolist())

    selected_mols = set(mol_adducts.keys())
    cand_ds = candidates["dataset"].astype(str).to_numpy()
    cand_mid = candidates["molecule_id"].astype(str).to_numpy()
    in_scope = np.array([(d, m) in selected_mols for d, m in zip(cand_ds, cand_mid)], dtype=bool)

    sub = candidates.loc[in_scope, ["dataset", "molecule_id", "key", "orig_row", "smiles"]].copy()
    sub["_score"] = np.asarray(scores, dtype=np.float64)[in_scope]
    sub = sub.sort_values(
        by=["dataset", "molecule_id", "_score"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    sub["rank_base"] = sub.groupby(["dataset", "molecule_id"], sort=False).cumcount() + 1
    sub = sub.loc[sub["rank_base"] <= int(top_k)].drop(columns=["_score"]).reset_index(drop=True)

    cache_strip: dict[str, str] = {}
    canon_list: list[str] = []
    for s in sub["smiles"].astype(str).tolist():
        if s not in cache_strip:
            c = strip_stereo_smiles(s)
            cache_strip[s] = c if c is not None else ""
        canon_list.append(cache_strip[s])
    sub["canonical_smiles"] = canon_list

    uniq = sorted({c for c in canon_list if c})

    # Exact molecule & unique-SMILES breakdown per adduct and per dataset
    mols_by_ds: dict[str, int] = {}
    mols_by_adduct_ds: dict[str, dict[str, int]] = {}
    smiles_by_adduct: dict[str, set[str]] = {a: set() for a in sorted(QM03_ROUTED_ADDUCTS)}
    for (ds, mid), adds in mol_adducts.items():
        mols_by_ds[ds] = mols_by_ds.get(ds, 0) + 1
        for a in adds:
            mols_by_adduct_ds.setdefault(a, {})[ds] = mols_by_adduct_ds.get(a, {}).get(ds, 0) + 1

    for r in sub[["dataset", "molecule_id", "canonical_smiles"]].itertuples(index=False):
        can = str(r[2])
        if not can:
            continue
        for a in mol_adducts.get((str(r[0]), str(r[1])), ()):
            smiles_by_adduct[a].add(can)

    scope_stats = {
        "n_routed_molecules": len(selected_mols),
        "n_shortlist_rows": int(len(sub)),
        "n_unique_canonical_smiles": len(uniq),
        "molecules_by_dataset": dict(sorted(mols_by_ds.items())),
        "molecules_by_adduct_and_dataset": {
            a: dict(sorted(d.items())) for a, d in sorted(mols_by_adduct_ds.items())
        },
        "unique_smiles_by_adduct": {a: len(s) for a, s in sorted(smiles_by_adduct.items())},
    }
    return uniq, sub, scope_stats


def _infer_smiles_requirements(
    shortlist_df: pd.DataFrame,
    mol_adducts: Mapping[tuple[str, str], set[str]],
) -> dict[str, tuple[bool, bool, bool]]:
    """Map each `canonical_smiles` to `(need_alkali, need_cl, need_dehyd)`."""
    req: dict[str, list[bool]] = {}
    for r in shortlist_df[["dataset", "molecule_id", "canonical_smiles"]].itertuples(index=False):
        can = str(r[2])
        if not can:
            continue
        adds = mol_adducts.get((str(r[0]), str(r[1])), set())
        na = bool(adds & ALKALI_ADDUCTS)
        nc = bool(adds & CL_ADDUCTS)
        nd = bool(adds & DEHYD_ADDUCTS)
        if can not in req:
            req[can] = [na, nc, nd]
        else:
            req[can][0] = req[can][0] or na
            req[can][1] = req[can][1] or nc
            req[can][2] = req[can][2] or nd
    return {k: (v[0], v[1], v[2]) for k, v in req.items()}


def build_qm_code_tarball(out_tar: Path) -> Path:
    """Package lean zero-RDKit `pipeline/qm` runner files into a compact tarball for Colab."""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    files = [
        ROOT / "pipeline" / "__init__.py",
        ROOT / "pipeline" / "qm" / "__init__.py",
        ROOT / "pipeline" / "qm" / "aimnet_runner.py",
    ]
    with tarfile.open(out_tar, "w:gz") as tf:
        for p in files:
            rel = p.relative_to(ROOT)
            tf.add(p, arcname=str(rel))
    return out_tar


def _qm03_worker_chunk(
    args: tuple[
        list[tuple[str, ConformerResult | None, bool, bool, bool]],
        set[str],
        int,
        int,
        int,
        int,
    ],
) -> list[dict[str, Any]]:
    chunk, existing_keys, max_cl_sites, max_dehyd_sites, max_protomer_sites, ion_relax_iters = args
    os.environ["OMP_NUM_THREADS"] = "1"
    rows: list[dict[str, Any]] = []
    for smi, n_conf, need_alkali, need_cl, need_dehyd in chunk:
        items = build_qm03_inputs_for_smiles(
            smi,
            need_neutral=(need_alkali or need_cl),
            need_cl=need_cl,
            need_dehyd=need_dehyd,
            need_protomer=need_dehyd,
            existing_cache_keys=existing_keys,
            neutral_conformer=n_conf,
            max_cl_sites=max_cl_sites,
            max_dehyd_sites=max_dehyd_sites,
            max_protomer_sites=max_protomer_sites,
            ion_relax_iters=ion_relax_iters,
        )
        for it in items:
            rows.append(
                {
                    "cache_key": it.cache_key,
                    "canonical_smiles": it.canonical_smiles,
                    "site_idx": int(it.site_idx),
                    "charge": int(it.charge),
                    "mult": int(it.mult),
                    "n_atoms": int(len(it.numbers)),
                    "numbers_bytes": np.asarray(it.numbers, dtype="<i2").tobytes(),
                    "coords_bytes": np.asarray(it.coords, dtype="<f4").tobytes(),
                }
            )
    return rows


def prepare_local_geometries(
    *,
    top_k: int = 25,
    max_cl_sites: int = 4,
    max_dehyd_sites: int = 6,
    max_protomer_sites: int = 3,
    ion_relax_iters: int = 40,
    max_smiles: int | None = None,
    n_workers: int = 4,
    out_dir: Path = WORK_BUILD,
    cube_dir: Path | None = None,
    shared_neutral_cache: Path = SHARED_NEUTRAL_CACHE,
    shared_aimnet_cache: Path = SHARED_AIMNET_CACHE,
) -> dict[str, Any]:
    """Prepare routed `dev04` conformers & missing `QM-03` `AIMNet2` geometries (`0 CU`)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cube = DC.resolve_cube_dir(cube_dir)
    molecules, base, nolib_scores = _extract_base_nolib_scores(resolved_cube)

    mol_adducts = load_routed_adducts_by_molecule(molecules, datasets=DC.DEV_DATASETS)
    uniq_smiles, shortlist_df, scope_stats = extract_routed_dev04_shortlist(
        molecules, base, nolib_scores, mol_adducts, top_k=top_k
    )
    total_scope_smiles = len(uniq_smiles)
    req_map = _infer_smiles_requirements(shortlist_df, mol_adducts)

    if max_smiles is not None and max_smiles > 0:
        uniq_smiles = uniq_smiles[: int(max_smiles)]

    shortlist_path = out_dir / f"shortlist_qm03_routed_top{top_k}.parquet"
    shortlist_df.to_parquet(shortlist_path, index=False, compression="zstd")

    # 1. Load read-only shared neutral conformer cache & local cache (reuse overlapping SMILES!)
    t_neutral0 = time.perf_counter()
    neutral_map: dict[str, ConformerResult] = {}
    if shared_neutral_cache.is_file():
        neutral_map.update(load_conformer_cache(shared_neutral_cache))
    n_reused_neutral = sum(1 for s in uniq_smiles if s in neutral_map)

    local_neutral_path = out_dir / f"neutral_conformers_qm03_top{top_k}.parquet"
    if local_neutral_path.is_file():
        neutral_map.update(load_conformer_cache(local_neutral_path))

    missing_neutral = [s for s in uniq_smiles if s not in neutral_map]
    if missing_neutral:
        new_confs = generate_conformers_batch(
            missing_neutral,
            random_seed=DEFAULT_RANDOM_SEED,
            max_attempts=DEFAULT_MAX_ATTEMPTS,
            mmff_max_iters=DEFAULT_MMFF_MAX_ITERS,
            timeout_s=DEFAULT_TIMEOUT_S,
            n_workers=n_workers,
        )
        for c in new_confs:
            neutral_map[c.canonical_smiles] = c
    save_conformer_cache(
        [neutral_map[s] for s in uniq_smiles if s in neutral_map],
        local_neutral_path,
        meta_json=local_neutral_path.with_suffix(".meta.json"),
        scope="qm03_routed",
    )
    t_neutral1 = time.perf_counter()

    # 2. Load existing AIMNet2 cache keys from shared read-only cache so we never recompute them
    existing_keys: set[str] = set()
    if shared_aimnet_cache.is_file():
        ac_df = pq.read_table(shared_aimnet_cache, columns=["cache_key", "ok"]).to_pandas()
        existing_keys = set(ac_df.loc[ac_df["ok"].astype(bool), "cache_key"].astype(str))

    # 3. Build missing QM-03 geometries in parallel
    t_ion0 = time.perf_counter()
    work_items = [
        (smi, neutral_map.get(smi), *req_map.get(smi, (True, False, False)))
        for smi in uniq_smiles
    ]
    nw = max(1, int(n_workers))
    qm_rows: list[dict[str, Any]] = []
    # Prepend reference H2O and Cl-
    for ref_it in build_reference_qm03_inputs():
        if ref_it.cache_key not in existing_keys:
            qm_rows.append(
                {
                    "cache_key": ref_it.cache_key,
                    "canonical_smiles": ref_it.canonical_smiles,
                    "site_idx": int(ref_it.site_idx),
                    "charge": int(ref_it.charge),
                    "mult": int(ref_it.mult),
                    "n_atoms": int(len(ref_it.numbers)),
                    "numbers_bytes": np.asarray(ref_it.numbers, dtype="<i2").tobytes(),
                    "coords_bytes": np.asarray(ref_it.coords, dtype="<f4").tobytes(),
                }
            )

    if nw == 1 or len(work_items) < 8:
        qm_rows.extend(
            _qm03_worker_chunk(
                (work_items, existing_keys, max_cl_sites, max_dehyd_sites, max_protomer_sites, ion_relax_iters)
            )
        )
    else:
        chunk_size = max(4, (len(work_items) + nw * 4 - 1) // (nw * 4))
        chunks = [
            (
                work_items[i : i + chunk_size],
                existing_keys,
                max_cl_sites,
                max_dehyd_sites,
                max_protomer_sites,
                ion_relax_iters,
            )
            for i in range(0, len(work_items), chunk_size)
        ]
        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        with ctx.Pool(processes=min(nw, len(chunks))) as pool:
            for part in pool.map(_qm03_worker_chunk, chunks):
                qm_rows.extend(part)
    t_ion1 = time.perf_counter()

    inputs_parquet = out_dir / f"qm03_inputs_routed_top{top_k}.parquet"
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(qm_rows), preserve_index=False),
        inputs_parquet,
        compression="zstd",
    )

    n_ok_neutral = sum(1 for s in uniq_smiles if s in neutral_map and neutral_map[s].ok)
    neutral_s = t_neutral1 - t_neutral0
    ion_s = t_ion1 - t_ion0
    per_smi_s = (neutral_s + ion_s) / max(len(uniq_smiles), 1)
    summary = {
        "scope": "qm03_routed_dev04",
        "top_k": int(top_k),
        "n_workers": int(nw),
        "scope_stats": scope_stats,
        "total_scope_smiles": int(total_scope_smiles),
        "n_unique_smiles_processed": len(uniq_smiles),
        "n_reused_shared_neutral": int(n_reused_neutral),
        "n_newly_embedded_neutral": len(missing_neutral),
        "n_neutral_ok": int(n_ok_neutral),
        "n_existing_shared_aimnet_keys": len(existing_keys),
        "n_qm_geometries": len(qm_rows),
        "geometries_per_smiles": round(len(qm_rows) / max(len(uniq_smiles), 1), 2),
        "neutral_embed_s": round(neutral_s, 2),
        "ion_build_s": round(ion_s, 2),
        "total_prep_s": round(time.perf_counter() - t0, 2),
        "projected_full_scope_min_at_current_workers": round(
            (per_smi_s * total_scope_smiles) / 60.0, 2
        ),
        "shortlist_parquet": str(shortlist_path),
        "neutral_conformer_cache": str(local_neutral_path),
        "qm_inputs_parquet": str(inputs_parquet),
    }
    (out_dir / "prepare_summary_qm03.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_colab_aimnet(
    *,
    inputs_parquet: Path,
    out_parquet: Path,
    model_name: str = "aimnet2",
    gpu: str = "L4",
    fallback_gpu: str = "T4",
    timeout_seconds: int = 1800,
    max_cu_budget: float = 1.5,
    batch_size: int = 64,
    session_name: str = "qm03-aimnet2-l4",
    dry_run: bool = True,
    session_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute batched `AIMNet2` evaluation on Colab `1x L4` (or validate budget in `--dry-run`)."""
    model = validate_aimnet_model_name(model_name)
    budget = CC.compute_cu_budget_check(
        gpu=gpu,
        fallback_gpu=fallback_gpu,
        timeout_seconds=timeout_seconds,
        max_cu_budget=max_cu_budget,
    )
    if not budget["within_budget"]:
        raise RuntimeError(f"Colab CU budget check FAILED: {budget}")

    if dry_run:
        return {
            "dry_run": True,
            "model": model,
            "inputs_parquet": str(inputs_parquet),
            "out_parquet": str(out_parquet),
            "budget_check": budget,
            "session_name": session_name,
        }

    if not inputs_parquet.is_file():
        raise FileNotFoundError(f"Missing inputs parquet: {inputs_parquet}")

    gpus_tuple = tuple(budget["candidate_gpus"])
    out_dir = out_parquet.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    factory = session_factory if session_factory is not None else CC.ColabSession

    with tempfile.TemporaryDirectory(prefix="qm03_colab_") as tmpd:
        tmp = Path(tmpd)
        code_tar = build_qm_code_tarball(tmp / "qm_code.tar.gz")
        worker_py = tmp / "remote_qm03_worker.py"
        worker_py.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

        with factory(
            session_name,
            out_dir,
            gpus=gpus_tuple,
            ledger_path=out_dir / "colab_cu_ledger.jsonl",
        ) as sess:
            sess.upload_file_chunked(code_tar, "/content/qm_code.tar.gz")
            sess.upload_file_chunked(worker_py, "/content/remote_qm03_worker.py")
            sess.upload_file_chunked(inputs_parquet, "/content/qm03_inputs.parquet")

            setup_cmd = (
                "mkdir -p /content/qm_code && tar -xzf /content/qm_code.tar.gz -C /content/qm_code && "
                "pip install -q aimnet pyarrow pandas"
            )
            sess.exec_python(
                f"import subprocess; subprocess.run({setup_cmd!r}, shell=True, check=True)",
                remote_timeout=300,
                local_timeout=360,
            )

            remote_out = "/content/qm03_aimnet_out.parquet"
            remote_smoke = "/content/qm03_smoke.json"
            job_prefix = "/content/job/qm03_aimnet"
            job_cmd = (
                f"python3 /content/remote_qm03_worker.py "
                f"--inputs-parquet /content/qm03_inputs.parquet "
                f"--out-parquet {remote_out} "
                f"--smoke-json {remote_smoke} "
                f"--model {model} "
                f"--batch-size {int(batch_size)}"
            )
            sess.launch_detached(job_cmd, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=int(timeout_seconds),
                stall_timeout_seconds=600,
            )
            if poll_res.get("rc") != 0:
                raise RuntimeError(f"Remote QM-03 job failed: {poll_res}")

            sess.download_file_chunked(remote_out, out_parquet)
            smoke_local = out_parquet.with_suffix(".smoke.json")
            sess.download_file_chunked(remote_smoke, smoke_local)

    return {
        "dry_run": False,
        "model": model,
        "out_parquet": str(out_parquet),
        "out_sha256": CC.sha256_file(out_parquet) if out_parquet.is_file() else "",
        "budget_check": budget,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-03 local prep & Stage-1 Colab AIMNet2 runner")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--max-cl-sites", type=int, default=4)
    ap.add_argument("--max-dehyd-sites", type=int, default=6)
    ap.add_argument("--max-protomer-sites", type=int, default=3)
    ap.add_argument("--ion-relax-iters", type=int, default=40)
    ap.add_argument("--max-smiles", type=int, default=None)
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--prepare-only", action="store_true", help="Only build local 3D geometries (0 CU)")
    ap.add_argument("--dry-run", action="store_true", help="Check CU budget without launching Colab")
    ap.add_argument("--run-colab", action="store_true", help="Coordinator-only: allocate Colab GPU")
    ap.add_argument("--out-dir", type=Path, default=WORK_BUILD)
    args = ap.parse_args()

    if args.prepare_only:
        summary = prepare_local_geometries(
            top_k=args.top_k,
            max_cl_sites=args.max_cl_sites,
            max_dehyd_sites=args.max_dehyd_sites,
            max_protomer_sites=args.max_protomer_sites,
            ion_relax_iters=args.ion_relax_iters,
            max_smiles=args.max_smiles,
            n_workers=args.n_workers,
            out_dir=args.out_dir,
        )
        print(json.dumps(summary, indent=2))
        return

    inputs_parquet = args.out_dir / f"qm03_inputs_routed_top{args.top_k}.parquet"
    out_parquet = args.out_dir / f"aimnet_cache_qm03_{args.model}.parquet"

    if args.dry_run or not args.run_colab:
        res = run_colab_aimnet(
            inputs_parquet=inputs_parquet,
            out_parquet=out_parquet,
            model_name=args.model,
            dry_run=True,
        )
        print(json.dumps(res, indent=2))
        return

    res = run_colab_aimnet(
        inputs_parquet=inputs_parquet,
        out_parquet=out_parquet,
        model_name=args.model,
        dry_run=False,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
