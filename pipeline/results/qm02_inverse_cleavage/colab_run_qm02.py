"""Stage-1 Colab `1x L4` (`<= 1.0 CU`) runner for `QM-02` (Inverse Cleavage Enthalpy + Bond Stretch + Fukui).

IMPORTANT (`AGENTS.md` Two-Role Rule):
  - Stage 0 runs `--prepare-only` / `--dry-run` ONLY (`0 CU`, zero Colab calls).
  - `--run-colab` is coordinator-only AFTER fresh read-only reviewer `PASS`.
  - Clean-room `MIT` `aimnet` (`isayevlab/aimnetcentral`) ONLY; installed inside the remote
    Colab VM, NEVER into local `.venv`.

Workflow:
  1. Reuse read-only shared `build/qm_shared_cache/neutral_conformers_fast_kill_top25.parquet`
     (`16,961 / 16,973` stereo-stripped neutral 3D conformers) and
     `build/qm_shared_cache/aimnet_cache_fast_kill_aimnet2.parquet`.
  2. For each candidate SMILES in the `dev04` shortlist (`--scope fast_kill` or `full_dev04`,
     zero CASMI access), match 1-bond acyclic and 2-bond ring cleavages against observed top-8
     MS2 peaks (`max(15 ppm, 3 mDa)`), deduplicate unique stereo-stripped `(fragment_smiles, q)`
     and `(neutral_loss_smiles, 0)` (including Stevenson complementary pairs in scan range), and
     deduplicate matched stretched heavy-atom bonds (`<= max_stretch_bonds` per candidate).
  3. Locally embed 1 stereo-stripped `ETKDGv3 + MMFF94s` conformer per unique fragment/neutral
     (`OMP_NUM_THREADS=1`, hard `3.0 s` worker-kill timeout), generate `dr = +0.30 A` adiabatic
     bond-stretch coordinates directly on cached neutral 3D conformers, and build Fukui vertical
     `(q=0,m=1)`, `(q=+1,m=2)`, `(q=-1,m=2)` inputs on cached neutral 3D conformers.
  4. On Colab `1x L4` (`--run-colab`, zero RDKit dependency inside remote VM):
     - Evaluate fragments + bond stretches on `aimnet2` (`wB97M-D3`, `MIT`).
     - Probe `aimnet2-nse` for open-shell `mult=2` Fukui indices; if `aimnet2-nse` is unavailable
       in pip `aimnet`, fall back gracefully to closed-shell `aimnet2` (`q=+1/-1, mult=1`) and
       record `fukui_mode` in `smoke.json`.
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
from pipeline.qm.aimnet_runner import QMInputItem, validate_aimnet_model_name
from pipeline.qm.conformers import (
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MMFF_MAX_ITERS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TIMEOUT_S,
    ConformerResult,
    extract_dev04_top25_smiles,
    generate_conformers_batch,
    load_conformer_cache,
    save_conformer_cache,
)
from pipeline.qm.inverse_cleavage import (
    DEFAULT_MAX_STRETCH_BONDS,
    DEFAULT_MIN_SCAN_MZ,
    DEFAULT_STRETCH_DELTA_A,
    DEFAULT_TOP_PEAKS,
    build_bond_stretch_coords,
    build_fukui_inputs_for_conformer,
    enumerate_candidate_cleavage_paths,
    extract_top_ms2_peaks,
    make_frag_cache_key,
    make_stretch_cache_key,
    match_paths_to_peaks,
)
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

WORK_BUILD = OUT / "qm02_inverse_cleavage"
SHARED_QM_CACHE = INPUTS / "qm_shared_cache"
DEFAULT_SHARED_CONFORMERS = SHARED_QM_CACHE / "neutral_conformers_fast_kill_top25.parquet"
DEFAULT_SHARED_AIMNET = SHARED_QM_CACHE / "aimnet_cache_fast_kill_aimnet2.parquet"

REMOTE_WORKER_SCRIPT = r'''"""Remote Colab GPU worker for QM-02 AIMNet2 evaluation (zero RDKit)."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/content/qm_code")

from pipeline.qm.aimnet_runner import (
    QMInputItem,
    evaluate_aimnet_batch,
    load_aimnet_calculator,
    run_aimnet_smoke_check,
    save_aimnet_cache,
)


def _df_to_items(df: pd.DataFrame, *, force_mult: int | None = None) -> list[QMInputItem]:
    items: list[QMInputItem] = []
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
                mult=int(force_mult if force_mult is not None else row.mult),
                numbers=nums,
                coords=xyz,
            )
        )
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs-parquet", required=True)
    ap.add_argument("--fukui-parquet", default="")
    ap.add_argument("--out-parquet", required=True)
    ap.add_argument("--fukui-out-parquet", default="")
    ap.add_argument("--smoke-json", required=True)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--fukui-model", default="aimnet2-nse")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    print(f"[qm02-remote] Loading MIT AIMNet2 model={args.model}", flush=True)
    calc, _ = load_aimnet_calculator(args.model)
    smoke = run_aimnet_smoke_check(args.model, calculator=calc)
    batch_mode = str(smoke.get("recommended_batch_mode", "exact_len"))

    df = pd.read_parquet(args.inputs_parquet)
    print(f"[qm02-remote] Loaded {len(df)} fragment+stretch geometries from {args.inputs_parquet}", flush=True)
    items = _df_to_items(df)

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
        f"[qm02-remote] Finished {n_ok}/{len(outputs)} frag+stretch geometries in {dt:.1f}s "
        f"({len(outputs)/max(dt, 1e-6):.1f} geom/s)",
        flush=True,
    )
    save_aimnet_cache(
        outputs,
        Path(args.out_parquet),
        meta_json=Path(args.out_parquet).with_suffix(".meta.json"),
    )

    fukui_info = {"fukui_mode": "skipped", "n_fukui_total": 0, "n_fukui_ok": 0}
    if args.fukui_parquet and Path(args.fukui_parquet).is_file() and args.fukui_out_parquet:
        fdf = pd.read_parquet(args.fukui_parquet)
        print(f"[qm02-remote] Loaded {len(fdf)} Fukui geometries from {args.fukui_parquet}", flush=True)
        fukui_calc = None
        fukui_model_used = args.fukui_model
        force_mult = None
        try:
            fukui_calc, _ = load_aimnet_calculator(args.fukui_model)
            # Quick open-shell mult=2 probe on first item
            probe_items = _df_to_items(fdf.iloc[:3])
            probe_out = evaluate_aimnet_batch(
                probe_items,
                calculator=fukui_calc,
                model_name=args.fukui_model,
                batch_size=3,
                batch_mode=batch_mode,
            )
            if all(r.ok for r in probe_out):
                fukui_info["fukui_mode"] = f"open_shell_{args.fukui_model}"
            else:
                raise RuntimeError(f"aimnet2-nse probe failed: {[r.error for r in probe_out]}")
        except Exception as exc:
            print(
                f"[qm02-remote] {args.fukui_model} unavailable ({exc}); "
                f"falling back gracefully to closed-shell {args.model} (mult=1) for Fukui.",
                flush=True,
            )
            fukui_calc = calc
            fukui_model_used = args.model
            force_mult = 1
            fukui_info["fukui_mode"] = f"closed_shell_fallback_{args.model}"
            fukui_info["fukui_fallback_reason"] = str(exc)

        f_items = _df_to_items(fdf, force_mult=force_mult)
        tf0 = time.perf_counter()
        f_outputs = evaluate_aimnet_batch(
            f_items,
            calculator=fukui_calc,
            model_name=fukui_model_used,
            batch_size=int(args.batch_size),
            batch_mode=batch_mode,
        )
        tf1 = time.perf_counter()
        nf_ok = sum(1 for r in f_outputs if r.ok)
        fukui_info["n_fukui_total"] = len(f_outputs)
        fukui_info["n_fukui_ok"] = nf_ok
        fukui_info["fukui_elapsed_s"] = round(tf1 - tf0, 2)
        print(
            f"[qm02-remote] Finished {nf_ok}/{len(f_outputs)} Fukui geometries ({fukui_info['fukui_mode']}) "
            f"in {tf1 - tf0:.1f}s",
            flush=True,
        )
        save_aimnet_cache(
            f_outputs,
            Path(args.fukui_out_parquet),
            meta_json=Path(args.fukui_out_parquet).with_suffix(".meta.json"),
        )

    smoke.update(fukui_info)
    Path(args.smoke_json).write_text(json.dumps(smoke, indent=2, sort_keys=True) + "\n")
    print("[qm02-remote] Smoke + Fukui report:", json.dumps(smoke), flush=True)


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


def _load_dev_spectra_for_datasets(datasets: list[str]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Load MS2 spectra for requested `DEV_DATASETS` (strictly zero CASMI access)."""
    DC.assert_no_casmi(datasets)
    cols = [
        "molecule_id",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds in sorted(set(datasets)):
        p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(p, columns=cols).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            out[(str(ds), str(mid))] = grp.to_dict(orient="records")
    return out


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


def _match_worker_chunk(
    args: tuple[
        list[tuple[str, list[tuple[str, float, np.ndarray]]]],
        int,
    ],
) -> tuple[set[tuple[str, int]], dict[str, list[tuple[int, int]]]]:
    """Worker: enumerate cleavage paths and collect matched `(frag_smi, charge)` & `(u, v)` bonds."""
    chunk, max_stretch_bonds = args
    os.environ["OMP_NUM_THREADS"] = "1"
    uniq_frags: set[tuple[str, int]] = set()
    bonds_by_smi: dict[str, list[tuple[int, int]]] = {}

    for can_smi, query_peaks_list in chunk:
        need_pos = any(pol == "pos" for pol, _, _ in query_peaks_list)
        need_neg = any(pol == "neg" for pol, _, _ in query_peaks_list)
        if not (need_pos or need_neg):
            continue
        paths = enumerate_candidate_cleavage_paths(
            can_smi, include_pos=need_pos, include_neg=need_neg
        )
        if not paths:
            continue

        matched_bonds: dict[tuple[int, int], int] = {}
        for pol, prec_mz, peak_mzs in query_peaks_list:
            matched = match_paths_to_peaks(paths, pol, peak_mzs)
            for p_list in matched.values():
                for p in p_list:
                    uniq_frags.add((p.ion_smiles, int(p.ion_charge)))
                    uniq_frags.add((p.neutral_smiles, 0))
                    if (
                        p.comp_ion_smiles
                        and p.comp_neutral_smiles
                        and p.comp_ion_mz >= DEFAULT_MIN_SCAN_MZ
                        and (prec_mz <= 0.0 or p.comp_ion_mz < prec_mz - 0.5)
                    ):
                        uniq_frags.add((p.comp_ion_smiles, int(p.ion_charge)))
                        uniq_frags.add((p.comp_neutral_smiles, 0))
                    for b in p.bonds:
                        matched_bonds[b] = matched_bonds.get(b, 0) + 1

        if matched_bonds:
            top_bonds = sorted(matched_bonds.keys(), key=lambda b: (-matched_bonds[b], b))
            bonds_by_smi[can_smi] = top_bonds[: int(max_stretch_bonds)]

    return uniq_frags, bonds_by_smi


def _items_to_parquet(items: list[QMInputItem], out_path: Path) -> None:
    rows = [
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
        for it in items
    ]
    if not rows:
        schema = pa.schema(
            [
                ("cache_key", pa.string()),
                ("canonical_smiles", pa.string()),
                ("site_idx", pa.int64()),
                ("charge", pa.int64()),
                ("mult", pa.int64()),
                ("n_atoms", pa.int64()),
                ("numbers_bytes", pa.binary()),
                ("coords_bytes", pa.binary()),
            ]
        )
        pq.write_table(pa.Table.from_pydict({f.name: [] for f in schema}, schema=schema), out_path, compression="zstd")
        return
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False),
        out_path,
        compression="zstd",
    )


def prepare_local_qm02_geometries(
    *,
    scope: str = "fast_kill",
    top_k: int = 25,
    top_n_peaks: int = DEFAULT_TOP_PEAKS,
    max_stretch_bonds: int = DEFAULT_MAX_STRETCH_BONDS,
    stretch_delta_a: float = DEFAULT_STRETCH_DELTA_A,
    max_smiles: int | None = None,
    n_workers: int = 4,
    out_dir: Path = WORK_BUILD,
    shared_conformer_cache: Path = DEFAULT_SHARED_CONFORMERS,
    cube_dir: Path | None = None,
) -> dict[str, Any]:
    """Prepare deduplicated fragment conformers, stretched bonds, and Fukui inputs (`0 CU`)."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cube = DC.resolve_cube_dir(cube_dir)
    molecules, base, nolib_scores = _extract_base_nolib_scores(resolved_cube)
    elem_classes = DC.molecule_element_classes(molecules)

    uniq_smiles, shortlist_df = extract_dev04_top25_smiles(
        molecules,
        base,
        nolib_scores,
        scope=scope,
        top_k=top_k,
        element_classes=elem_classes,
    )
    total_scope_smiles = len(uniq_smiles)
    if max_smiles is not None and max_smiles > 0:
        uniq_smiles = uniq_smiles[: int(max_smiles)]
    selected_set = set(uniq_smiles)

    shortlist_path = out_dir / f"shortlist_{scope}_top{top_k}.parquet"
    shortlist_df.to_parquet(shortlist_path, index=False, compression="zstd")

    # 1. Load shared read-only neutral conformer cache (from QM-01) and embed any missing
    neutral_map: dict[str, ConformerResult] = {}
    if Path(shared_conformer_cache).is_file():
        neutral_map = load_conformer_cache(Path(shared_conformer_cache))

    missing_neutral = [s for s in uniq_smiles if s not in neutral_map]
    if missing_neutral:
        extra_confs = generate_conformers_batch(
            missing_neutral,
            random_seed=DEFAULT_RANDOM_SEED,
            max_attempts=DEFAULT_MAX_ATTEMPTS,
            mmff_max_iters=DEFAULT_MMFF_MAX_ITERS,
            timeout_s=DEFAULT_TIMEOUT_S,
            n_workers=n_workers,
        )
        for c in extra_confs:
            neutral_map[c.canonical_smiles] = c

    # 2. Load dev04 spectra (zero CASMI) & group observed top-8 peaks per candidate SMILES
    ds_list = sorted(shortlist_df["dataset"].astype(str).unique().tolist())
    spectra_by_mol = _load_dev_spectra_for_datasets(ds_list)

    peaks_by_smi: dict[str, list[tuple[str, float, np.ndarray]]] = {s: [] for s in uniq_smiles}
    seen_mol_smi: set[tuple[str, str, str]] = set()
    for row in shortlist_df[["dataset", "molecule_id", "canonical_smiles"]].itertuples(index=False):
        can = str(row[2])
        if can not in selected_set:
            continue
        key_ms = (str(row[0]), str(row[1]), can)
        if key_ms in seen_mol_smi:
            continue
        seen_mol_smi.add(key_ms)
        for sr in spectra_by_mol.get((str(row[0]), str(row[1])), []):
            pol, prec_mz, top_mzs, _ = extract_top_ms2_peaks(sr, top_n=top_n_peaks)
            if pol and len(top_mzs) > 0:
                peaks_by_smi[can].append((pol, prec_mz, top_mzs))

    # 3. Match candidate cleavages to observed top-8 peaks in parallel
    t_match0 = time.perf_counter()
    work_items = [(smi, peaks_by_smi[smi]) for smi in uniq_smiles]
    nw = max(1, int(n_workers))
    uniq_frags: set[tuple[str, int]] = set()
    bonds_by_smi: dict[str, list[tuple[int, int]]] = {}

    if nw == 1 or len(work_items) < 8:
        uf, bs = _match_worker_chunk((work_items, max_stretch_bonds))
        uniq_frags.update(uf)
        bonds_by_smi.update(bs)
    else:
        chunk_size = max(4, (len(work_items) + nw * 4 - 1) // (nw * 4))
        chunks = [
            (work_items[i : i + chunk_size], max_stretch_bonds)
            for i in range(0, len(work_items), chunk_size)
        ]
        ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
        with ctx.Pool(processes=min(nw, len(chunks))) as pool:
            for uf, bs in pool.map(_match_worker_chunk, chunks):
                uniq_frags.update(uf)
                bonds_by_smi.update(bs)
    t_match1 = time.perf_counter()

    # 4. Embed 1 stereo-stripped 3D conformer per unique fragment/neutral-loss SMILES
    t_frag0 = time.perf_counter()
    frag_smiles_only = sorted({smi for smi, _q in uniq_frags})
    frag_cache_path = out_dir / f"fragment_conformers_{scope}_top{top_k}.parquet"
    frag_conf_map: dict[str, ConformerResult] = {}
    if frag_cache_path.is_file():
        frag_conf_map = load_conformer_cache(frag_cache_path)
    missing_frags = [s for s in frag_smiles_only if s not in frag_conf_map]
    if missing_frags:
        new_fconfs = generate_conformers_batch(
            missing_frags,
            random_seed=DEFAULT_RANDOM_SEED,
            max_attempts=DEFAULT_MAX_ATTEMPTS,
            mmff_max_iters=DEFAULT_MMFF_MAX_ITERS,
            timeout_s=DEFAULT_TIMEOUT_S,
            n_workers=nw,
        )
        for c in new_fconfs:
            frag_conf_map[c.canonical_smiles] = c
        save_conformer_cache(
            [frag_conf_map[s] for s in frag_smiles_only if s in frag_conf_map],
            frag_cache_path,
            meta_json=frag_cache_path.with_suffix(".meta.json"),
            scope=f"{scope}_fragments",
        )
    t_frag1 = time.perf_counter()

    # 5. Assemble QMInputItems: fragments + adiabatic bond stretches + Fukui
    t_asm0 = time.perf_counter()
    main_items: list[QMInputItem] = []
    n_frag_items = 0
    for frag_smi, q in sorted(uniq_frags):
        fc = frag_conf_map.get(frag_smi)
        if fc is None or not fc.ok:
            continue
        main_items.append(
            QMInputItem(
                cache_key=make_frag_cache_key(frag_smi, q),
                canonical_smiles=frag_smi,
                site_idx=-1,
                charge=int(q),
                mult=1,
                numbers=fc.numbers,
                coords=fc.coords,
            )
        )
        n_frag_items += 1

    n_stretch_items = 0
    for can_smi, b_list in sorted(bonds_by_smi.items()):
        n_conf = neutral_map.get(can_smi)
        if n_conf is None or not n_conf.ok:
            continue
        for idx_b, (u, v) in enumerate(b_list):
            res = build_bond_stretch_coords(
                can_smi, n_conf, u, v, delta_angstrom=stretch_delta_a
            )
            if res is None:
                continue
            nums, xyz = res
            main_items.append(
                QMInputItem(
                    cache_key=make_stretch_cache_key(can_smi, u, v),
                    canonical_smiles=can_smi,
                    site_idx=idx_b,
                    charge=0,
                    mult=1,
                    numbers=nums,
                    coords=xyz,
                )
            )
            n_stretch_items += 1

    fukui_items: list[QMInputItem] = []
    for can_smi in uniq_smiles:
        n_conf = neutral_map.get(can_smi)
        if n_conf is None or not n_conf.ok:
            continue
        fukui_items.extend(build_fukui_inputs_for_conformer(n_conf, include_neutral=True))
    t_asm1 = time.perf_counter()

    inputs_parquet = out_dir / f"qm02_inputs_{scope}_top{top_k}.parquet"
    fukui_parquet = out_dir / f"qm02_fukui_inputs_{scope}_top{top_k}.parquet"
    _items_to_parquet(main_items, inputs_parquet)
    _items_to_parquet(fukui_items, fukui_parquet)

    n_ok_neutral = sum(1 for s in uniq_smiles if s in neutral_map and neutral_map[s].ok)
    n_ok_frag = sum(1 for s in frag_smiles_only if s in frag_conf_map and frag_conf_map[s].ok)
    total_geoms = len(main_items) + len(fukui_items)
    match_s = t_match1 - t_match0
    frag_s = t_frag1 - t_frag0
    asm_s = t_asm1 - t_asm0
    scale_factor = float(total_scope_smiles) / max(len(uniq_smiles), 1)

    summary = {
        "scope": scope,
        "top_k": int(top_k),
        "n_workers": int(nw),
        "total_scope_smiles": int(total_scope_smiles),
        "n_unique_smiles": len(uniq_smiles),
        "n_neutral_ok": int(n_ok_neutral),
        "n_unique_frag_smiles": len(frag_smiles_only),
        "n_frag_conformers_ok": int(n_ok_frag),
        "n_frag_qm_items": int(n_frag_items),
        "n_stretch_qm_items": int(n_stretch_items),
        "n_fukui_qm_items": len(fukui_items),
        "n_total_qm_geometries": int(total_geoms),
        "geometries_per_smiles": round(total_geoms / max(len(uniq_smiles), 1), 2),
        "match_s": round(match_s, 2),
        "frag_embed_s": round(frag_s, 2),
        "assemble_s": round(asm_s, 2),
        "total_prep_s": round(time.perf_counter() - t0, 2),
        "projected_full_scope_prep_min_at_current_workers": round(
            ((match_s + frag_s + asm_s) * scale_factor) / 60.0, 1
        ),
        "projected_full_scope_gpu_s_at_4787_geoms_per_s": round(
            (total_geoms * scale_factor) / 4787.0, 1
        ),
        "shortlist_parquet": str(shortlist_path),
        "qm_inputs_parquet": str(inputs_parquet),
        "qm_fukui_parquet": str(fukui_parquet),
    }
    (out_dir / f"prepare_summary_{scope}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def run_colab_aimnet_qm02(
    *,
    inputs_parquet: Path,
    fukui_parquet: Path | None,
    out_parquet: Path,
    fukui_out_parquet: Path | None = None,
    model_name: str = "aimnet2",
    fukui_model_name: str = "aimnet2-nse",
    gpu: str = "L4",
    fallback_gpu: str = "T4",
    timeout_seconds: int = 1800,
    max_cu_budget: float = 1.5,
    batch_size: int = 64,
    session_name: str = "qm02-aimnet2-l4",
    dry_run: bool = True,
    session_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute batched `AIMNet2` evaluation on Colab `1x L4` (or validate budget in `--dry-run`)."""
    model = validate_aimnet_model_name(model_name)
    fukui_model = validate_aimnet_model_name(fukui_model_name)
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
            "fukui_model": fukui_model,
            "inputs_parquet": str(inputs_parquet),
            "fukui_parquet": str(fukui_parquet) if fukui_parquet is not None else "",
            "out_parquet": str(out_parquet),
            "fukui_out_parquet": str(fukui_out_parquet) if fukui_out_parquet is not None else "",
            "budget_check": budget,
            "session_name": session_name,
        }

    if not inputs_parquet.is_file():
        raise FileNotFoundError(f"Missing inputs parquet: {inputs_parquet}")

    gpus_tuple = tuple(budget["candidate_gpus"])
    out_dir = out_parquet.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    factory = session_factory if session_factory is not None else CC.ColabSession
    use_fukui = fukui_parquet is not None and fukui_parquet.is_file() and fukui_out_parquet is not None

    with tempfile.TemporaryDirectory(prefix="qm02_colab_") as tmpd:
        tmp = Path(tmpd)
        code_tar = build_qm_code_tarball(tmp / "qm_code.tar.gz")
        worker_py = tmp / "remote_qm02_worker.py"
        worker_py.write_text(REMOTE_WORKER_SCRIPT, encoding="utf-8")

        with factory(
            session_name,
            out_dir,
            gpus=gpus_tuple,
            ledger_path=out_dir / "colab_cu_ledger.jsonl",
        ) as sess:
            sess.upload_file_chunked(code_tar, "/content/qm_code.tar.gz")
            sess.upload_file_chunked(worker_py, "/content/remote_qm02_worker.py")
            sess.upload_file_chunked(inputs_parquet, "/content/qm02_inputs.parquet")
            if use_fukui:
                sess.upload_file_chunked(fukui_parquet, "/content/qm02_fukui_inputs.parquet")

            setup_cmd = (
                "mkdir -p /content/qm_code && tar -xzf /content/qm_code.tar.gz -C /content/qm_code && "
                "pip install -q aimnet pyarrow pandas"
            )
            sess.exec_python(
                f"import subprocess; subprocess.run({setup_cmd!r}, shell=True, check=True)",
                remote_timeout=300,
                local_timeout=360,
            )

            remote_out = "/content/qm02_aimnet_out.parquet"
            remote_fukui_out = "/content/qm02_fukui_out.parquet"
            remote_smoke = "/content/qm02_smoke.json"
            job_prefix = "/content/job/qm02_aimnet"
            fukui_args = (
                f" --fukui-parquet /content/qm02_fukui_inputs.parquet "
                f"--fukui-out-parquet {remote_fukui_out} --fukui-model {fukui_model}"
                if use_fukui
                else ""
            )
            job_cmd = (
                f"python3 /content/remote_qm02_worker.py "
                f"--inputs-parquet /content/qm02_inputs.parquet "
                f"--out-parquet {remote_out} "
                f"--smoke-json {remote_smoke} "
                f"--model {model} "
                f"--batch-size {int(batch_size)}"
                f"{fukui_args}"
            )
            sess.launch_detached(job_cmd, job_prefix=job_prefix)
            poll_res = sess.poll_remote_job(
                job_prefix=job_prefix,
                timeout_seconds=int(timeout_seconds),
                stall_timeout_seconds=600,
            )
            if poll_res.get("rc") != 0:
                raise RuntimeError(f"Remote QM-02 job failed: {poll_res}")

            sess.download_file_chunked(remote_out, out_parquet)
            if use_fukui and fukui_out_parquet is not None:
                sess.download_file_chunked(remote_fukui_out, fukui_out_parquet)
            smoke_local = out_parquet.with_suffix(".smoke.json")
            sess.download_file_chunked(remote_smoke, smoke_local)

    return {
        "dry_run": False,
        "model": model,
        "fukui_model": fukui_model,
        "out_parquet": str(out_parquet),
        "out_sha256": CC.sha256_file(out_parquet) if out_parquet.is_file() else "",
        "fukui_out_parquet": str(fukui_out_parquet) if use_fukui else "",
        "budget_check": budget,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="QM-02 local prep & Stage-1 Colab AIMNet2 runner")
    ap.add_argument("--scope", choices=("fast_kill", "full_dev04"), default="fast_kill")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--top-n-peaks", type=int, default=DEFAULT_TOP_PEAKS)
    ap.add_argument("--max-stretch-bonds", type=int, default=DEFAULT_MAX_STRETCH_BONDS)
    ap.add_argument("--max-smiles", type=int, default=None)
    ap.add_argument("--n-workers", type=int, default=4)
    ap.add_argument("--model", default="aimnet2")
    ap.add_argument("--fukui-model", default="aimnet2-nse")
    ap.add_argument("--shared-conformers", type=Path, default=DEFAULT_SHARED_CONFORMERS)
    ap.add_argument("--prepare-only", action="store_true", help="Only build local 3D geometries (0 CU)")
    ap.add_argument("--dry-run", action="store_true", help="Check CU budget without launching Colab")
    ap.add_argument("--run-colab", action="store_true", help="Coordinator-only: allocate Colab GPU")
    ap.add_argument("--out-dir", type=Path, default=WORK_BUILD)
    args = ap.parse_args()

    if args.prepare_only:
        summary = prepare_local_qm02_geometries(
            scope=args.scope,
            top_k=args.top_k,
            top_n_peaks=args.top_n_peaks,
            max_stretch_bonds=args.max_stretch_bonds,
            max_smiles=args.max_smiles,
            n_workers=args.n_workers,
            out_dir=args.out_dir,
            shared_conformer_cache=args.shared_conformers,
        )
        print(json.dumps(summary, indent=2))
        return

    inputs_parquet = args.out_dir / f"qm02_inputs_{args.scope}_top{args.top_k}.parquet"
    fukui_parquet = args.out_dir / f"qm02_fukui_inputs_{args.scope}_top{args.top_k}.parquet"
    out_parquet = args.out_dir / f"qm02_aimnet_cache_{args.scope}_{args.model}.parquet"
    fukui_out_parquet = args.out_dir / f"qm02_fukui_cache_{args.scope}.parquet"

    if args.dry_run or not args.run_colab:
        res = run_colab_aimnet_qm02(
            inputs_parquet=inputs_parquet,
            fukui_parquet=fukui_parquet,
            out_parquet=out_parquet,
            fukui_out_parquet=fukui_out_parquet,
            model_name=args.model,
            fukui_model_name=args.fukui_model,
            dry_run=True,
        )
        print(json.dumps(res, indent=2))
        return

    res = run_colab_aimnet_qm02(
        inputs_parquet=inputs_parquet,
        fukui_parquet=fukui_parquet,
        out_parquet=out_parquet,
        fukui_out_parquet=fukui_out_parquet,
        model_name=args.model,
        fukui_model_name=args.fukui_model,
        dry_run=False,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
