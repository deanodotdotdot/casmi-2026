"""Batch scorer of the placer's candidate sets (local CPU smoke or Colab GPU), resumable and parity-checked.

Stages (each one resumable: a finished chunk's output file is never recomputed):
  * `spectral`: the wave_d_s4 neural stack for generated rows that have no Stage-2 cache (two-hop and plug-in rows):
    contrastive ens4, FLARE v1 + v2, GLACIER v2 (pos/neg routed), ICEBERG backfill, through the production function
    `virtual_np_stage.score_virtual_candidates_live` (the code that scored the one-hop Stage-2 cache).
  * `w13c1`: W13-C1 v2 with the T07 flags (`per_candidate_formula`, `infer_missing_adduct`) on the
    `up_to_16_spectra` source, for every generated row (one-hop and two-hop alike): the same checkpoint, flags and
    spectra as the T07 known-candidate cache (graveyard #122).
  * `anacross`: the 2-seed F7-AnaCross jobs of packed bundles (`anacross_pack.py`), z per checkpoint.

Parity rows ride along in the manifest: known rows with T07 cache values (W13-C1) and one-hop rows with Stage-2 cache
values (spectral). `parity_report` compares the fresh scores with the cached ones; the launcher refuses to finalize a
run whose parity fails.

Remote layout: every model file is uploaded under one INPUTS mirror (`MASS_SPEC_INPUTS`), listed with its size and
SHA-256 in the plan (`file_table`); the remote script verifies every SHA-256 before it imports a scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

SPECTRAL_FILES: tuple[str, ...] = (
    "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "isomer_rank/ranker/sim67.pt",
    "isomer_rank/ranker/final30B.pt",
    "flare/flare_v1_last.pt",
    "flare/flare_v2_ema.pt",
    "glacier/s3_arm3_v2.pt",
    "glacier/s3_neg_v2.pt",
    "iceberg/iceberg_timstof_inten_best.pt",
)
W13C1_FILE = "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
ANACROSS_FILES: tuple[str, ...] = ("orth_anacross/anacross_seed1.pt", "orth_anacross/anacross_seed2.pt")
SPECTRAL_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf")
PARITY_TOL = {"w13c1_h2": 1e-3, "glacier_v2": 2e-3, "flare_v1": 2e-3, "flare_v2": 2e-3}
# GLACIER's fragment proposals come from a discrete breakpoint inference on float32 logits: ~5e-6 rounding across
# batch composition or device flips one proposal on a fraction of molecules and moves the hybrid similarity by up to
# ~2.4e-3 (Phase-2 audit #215, 3; reproduced on CPU). Its gate is distributional; the continuous channels keep the
# max-abs gate.
PARITY_DIST = {"glacier_v2": {"median": 1e-4, "p95": 2e-3, "max": 1e-2}}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_table(inputs_root: Path, rels: Sequence[str], *, hash_files: bool = True) -> list[dict[str, Any]]:
    out = []
    for r in rels:
        p = Path(inputs_root) / r
        out.append({"rel": r, "bytes": p.stat().st_size if p.is_file() else None,
                    "sha256": sha256_file(p) if (hash_files and p.is_file()) else None, "exists": p.is_file()})
    return out


def build_manifest(queries: pd.DataFrame, cands: pd.DataFrame, *, known_w13c1: Mapping[tuple[str, str, str], float],
                   reach_cache: Mapping[tuple[str, str, str], Mapping[str, float]] | None = None,
                   parity_n: int = 200, seed: int = 0,
                   w13c1_done: set[tuple[str, str, str, str]] | None = None) -> pd.DataFrame:
    """Unique (dataset, molecule_id, key) rows to score.

    need_spectral: generated rows outside the one-hop Stage-2 cache. need_w13c1: every generated row.
    parity_kind: 'known_w13c1' (known rows with a T07 value: their W13-C1 must be reproduced) or 'reach_spectral'
    (one-hop rows with Stage-2 values: their spectral stack must be reproduced). Reference values ride in ref_*.
    w13c1_done: (dataset, molecule_id, key, smiles) of generated rows already scored by an earlier parity-checked run
    of the same checkpoint and flags; those rows get need_w13c1 = False (their scores are attached from that run)."""
    c = cands.copy()
    if "dataset" not in c.columns:
        e2 = queries.set_index("episode_id")[["dataset", "molecule_id"]]
        c = c.join(e2, on="episode_id")
    # Filter BEFORE de-duplicating (audit #157, blocker 2): a Class 3 answer is regenerated as a novel row under the
    # same key that is a known row in Cond A; de-duplicating first kept the known row and dropped the answer's novel
    # row from scoring, so an unscored novel row marked the answer.
    allnov = c[c["is_novel"].astype(bool)]
    # need_spectral per unique (dataset, molecule_id, key), decided over ALL its generated rows BEFORE
    # de-duplicating (Phase-2 audit #215, 1): a key can be a one-hop row (Stage-2 cache scores) in one condition and a
    # two-hop / de novo row (no cache scores) in another; the scored value fills every row of the key that lacks one.
    lacks = ~allnov["source"].isin(["reach1hop"]).to_numpy()
    for col in ("glacier_v2", "sp_neural"):
        if col in allnov.columns:
            lacks |= ~np.isfinite(pd.to_numeric(allnov[col], errors="coerce").to_numpy(np.float64))
    need_keys = set(zip(allnov["dataset"][lacks], allnov["molecule_id"][lacks], allnov["key"][lacks]))
    nov = allnov.drop_duplicates(["dataset", "molecule_id", "key"])
    rows = pd.DataFrame({"dataset": nov["dataset"], "molecule_id": nov["molecule_id"], "key": nov["key"],
                         "smiles": nov["smiles"], "formula_key": nov["formula_key"].astype("int64"),
                         "source": nov["source"]})
    rows["need_spectral"] = [(d, m, k) in need_keys for d, m, k in zip(rows["dataset"], rows["molecule_id"], rows["key"])]
    done = w13c1_done or set()
    rows["need_w13c1"] = [(d, m, k, sm) not in done for d, m, k, sm in
                          zip(rows["dataset"], rows["molecule_id"], rows["key"], rows["smiles"])]
    rows["parity_kind"] = ""
    rng = np.random.default_rng(seed)
    kn = c[~c["is_novel"].astype(bool)].drop_duplicates(["dataset", "molecule_id", "key"])
    kn = kn[[(d, m, k) in known_w13c1 for d, m, k in zip(kn["dataset"], kn["molecule_id"], kn["key"])]]
    if len(kn) and parity_n:
        pick = kn.iloc[rng.choice(len(kn), size=min(parity_n, len(kn)), replace=False)]
        pk = pd.DataFrame({"dataset": pick["dataset"], "molecule_id": pick["molecule_id"], "key": pick["key"],
                           "smiles": pick["smiles"], "formula_key": pick["formula_key"].astype("int64"),
                           "source": "known", "need_spectral": False, "need_w13c1": True,
                           "parity_kind": "known_w13c1"})
        pk["ref_w13c1_h2"] = [known_w13c1[(d, m, k)] for d, m, k in zip(pk["dataset"], pk["molecule_id"], pk["key"])]
        rows = pd.concat([rows, pk], ignore_index=True)
    if reach_cache and parity_n:
        r1 = rows[(rows["source"] == "reach1hop") & (rows["parity_kind"] == "") & ~rows["need_spectral"]]
        r1 = r1[[(d, m, k) in reach_cache for d, m, k in zip(r1["dataset"], r1["molecule_id"], r1["key"])]]
        if len(r1):
            idx = r1.index[rng.choice(len(r1), size=min(parity_n, len(r1)), replace=False)]
            rows.loc[idx, "need_spectral"] = True
            rows.loc[idx, "parity_kind"] = "reach_spectral"
            for col in ("glacier_v2", "flare_v1", "flare_v2"):
                rows.loc[idx, f"ref_{col}"] = [float(reach_cache[(d, m, k)][col]) for d, m, k in
                                               zip(rows.loc[idx, "dataset"], rows.loc[idx, "molecule_id"], rows.loc[idx, "key"])]
    return rows.reset_index(drop=True)


def manifest_coverage(cands: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, int]:
    """Every generated candidate row must get a W13-C1 value (scored now, or reused) and, when it has no cached
    spectral stack, a fresh one, through the (dataset, molecule_id, key) its scores attach by. Raises otherwise."""
    nov = cands[cands["is_novel"].astype(bool)]
    k = list(zip(nov["dataset"], nov["molecule_id"], nov["key"]))
    gen = manifest[manifest["parity_kind"] != "known_w13c1"]
    keys = set(zip(gen["dataset"], gen["molecule_id"], gen["key"]))
    spec = set(zip(gen["dataset"][gen["need_spectral"].astype(bool)], gen["molecule_id"][gen["need_spectral"].astype(bool)],
                   gen["key"][gen["need_spectral"].astype(bool)]))
    lacks = ~nov["source"].isin(["reach1hop"]).to_numpy()
    for col in ("glacier_v2", "sp_neural"):
        if col in nov.columns:
            lacks |= ~np.isfinite(pd.to_numeric(nov[col], errors="coerce").to_numpy(np.float64))
    no_w13 = sum(1 for x in k if x not in keys)
    no_spec = sum(1 for x, l in zip(k, lacks) if l and x not in spec)
    rep = {"generated_rows": len(k), "rows_without_w13c1_source": no_w13, "rows_without_spectral_source": no_spec,
           "rows_needing_fresh_spectral": int(lacks.sum())}
    if no_w13 or no_spec:
        raise AssertionError(f"manifest leaves generated rows unscored: {rep}")
    return rep


def attach_scores(cands: pd.DataFrame, *, w13: pd.DataFrame | None = None, spectral: pd.DataFrame | None = None,
                  anacross: pd.DataFrame | None = None) -> pd.DataFrame:
    """Candidate table with the fresh scores written in. W13-C1 and the spectral stack go to GENERATED rows only, by
    (dataset, molecule_id, key) (known rows keep their T07 / Stage-2 cache values); spectral values only fill rows
    that have none. AnaCross potentials go to every row, by (episode_id, key)."""
    c = cands.copy()
    nov = c["is_novel"].astype(bool).to_numpy()
    k3 = list(zip(c["dataset"].astype(str), c["molecule_id"].astype(str), c["key"].astype(str)))
    if w13 is not None and len(w13):
        # Only the appended known parity rows never attach; a reach_spectral parity row IS a generated row (#215, 2).
        w = w13[w13["parity_kind"] != "known_w13c1"] if "parity_kind" in w13.columns else w13
        w = w.drop_duplicates(["dataset", "molecule_id", "key"]).set_index(["dataset", "molecule_id", "key"])
        for col in ("w13c1_h2", "w13c1_h1_bce"):
            m = w[col].to_dict()
            vals = np.array([m.get(k, np.nan) for k in k3], np.float64)
            c[col] = np.where(nov, vals, pd.to_numeric(c[col], errors="coerce"))
    if spectral is not None and len(spectral):
        sp = spectral[spectral["parity_kind"] != "known_w13c1"] if "parity_kind" in spectral.columns else spectral
        sp = sp.drop_duplicates(["dataset", "molecule_id", "key"]).set_index(["dataset", "molecule_id", "key"])
        for col in ("glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "ranker_z", "sp_neural"):
            if col not in sp.columns:
                continue
            m = sp[col].to_dict()
            vals = np.array([m.get(k, np.nan) for k in k3], np.float64)
            old = pd.to_numeric(c[col], errors="coerce").to_numpy(np.float64)
            c[col] = np.where(nov & ~np.isfinite(old), vals, old)
    if anacross is not None:
        a = anacross.drop_duplicates(["episode_id", "key"]).set_index(["episode_id", "key"])["anacross_pot"].to_dict()
        c["anacross_pot"] = [a.get((e, k), np.nan) for e, k in zip(c["episode_id"].astype(str), c["key"].astype(str))]
    return c


def map_spectral_to_live_scale(spectral: pd.DataFrame, known_by_ds: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """`ranker_z` and `sp_neural` of freshly scored generated rows on each molecule's live scale: the same two
    functions (`_map_virtual_ranker_zscore`, `_compute_virtual_combiner_sp`) and per-molecule statistics
    (`BoardSimContext.known_by_ds`) that put the one-hop Stage-2 rows on that scale. A molecule absent from the
    statistics gets NaN (masked), never a borrowed scale."""
    from pipeline.isomer_rank import virtual_np_stage as VNS

    out = spectral.copy()
    out["ranker_z"] = np.nan
    out["sp_neural"] = np.nan
    for ds, idx in out.groupby("dataset").groups.items():
        kn = known_by_ds.get(str(ds))
        if kn is None:
            continue
        mp = {str(m): i for i, m in enumerate(kn["mols"])}
        sub = out.loc[idx]
        vmol = sub["molecule_id"].astype(str).map(mp)
        ok = vmol.notna().to_numpy()
        if not ok.any():
            continue
        sub = sub[ok]
        vm = vmol[ok].astype(np.int64).to_numpy()
        rk = VNS._map_virtual_ranker_zscore([sub[c].to_numpy(np.float64) for c in
                                             ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], vm, kn["rk_stats"])
        sp = VNS._compute_virtual_combiner_sp(vm, rk, sub["glacier_v2"].to_numpy(np.float64),
                                              sub["flare_v1"].to_numpy(np.float64), sub["flare_v2"].to_numpy(np.float64),
                                              sub["iceberg_bf"].to_numpy(np.float64), kn["cv2_cfg"], kn["comb_offsets"])
        out.loc[sub.index, "ranker_z"] = rk
        out.loc[sub.index, "sp_neural"] = sp
    return out


def _chunks(df: pd.DataFrame, size: int) -> list[pd.DataFrame]:
    return [df.iloc[s:s + size] for s in range(0, len(df), size)]


def score_spectral(manifest: pd.DataFrame, spectra_of: Mapping[str, Path], out_dir: Path, *, chunk: int = 4000,
                   processes: int | None = None, deadline: float | None = None, log: Callable = _log) -> pd.DataFrame:
    from pipeline.isomer_rank import virtual_np_stage as VNS

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = manifest[manifest["need_spectral"].astype(bool)].sort_values(["dataset", "molecule_id", "key"])
    frames = []
    for ds, g in todo.groupby("dataset"):
        mols = sorted(set(g["molecule_id"].astype(str)))
        for i, part in enumerate(_chunks(g, chunk)):
            dst = out_dir / f"spectral_{ds}_{i:04d}.parquet"
            if dst.is_file():
                frames.append(pd.read_parquet(dst))
                continue
            if deadline is not None and time.time() > deadline:
                log(f"  watchdog: deadline reached before spectral chunk {ds} {i}; stopping cleanly")
                return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            rows = part[["molecule_id", "key", "smiles"]].to_dict("records")
            res = VNS.score_virtual_candidates_live(ds, mols, rows, Path(spectra_of[ds]), cache_path=None,
                                                    processes=processes, log=log)
            res.insert(0, "dataset", ds)
            # Keep the row's identity: a parity row may share (dataset, molecule_id, key) with a generated row of a
            # different tautomer (audit #168).
            pk = part.drop_duplicates(["molecule_id", "key", "smiles"]).set_index(["molecule_id", "key", "smiles"])
            res["parity_kind"] = [pk["parity_kind"].get((m, k, s), "") for m, k, s in
                                  zip(res["molecule_id"], res["key"], res["smiles"])]
            tmp = dst.with_suffix(".tmp")
            res.to_parquet(tmp, index=False)
            os.replace(tmp, dst)
            frames.append(res)
            log(f"  spectral {ds} chunk {i}: {len(res)} rows")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_query_spectra(path: Path, mids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    sdf = pq.read_table(path, columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
                                       "collision_energy_ev"], filters=[("molecule_id", "in", list(mids))]).to_pandas()
    from pipeline.c3_placer.parent_pool import usable_spectrum

    out: dict[str, list[dict[str, Any]]] = {}
    for r in sdf.itertuples(index=False):
        if not usable_spectrum(r._asdict()):  # null precursor or peaks: skipped, never raised
            continue
        out.setdefault(str(r.molecule_id), []).append({
            "mzs": np.asarray(r.ms2_mzs, dtype=np.float64), "intensities": np.asarray(r.ms2_normalized_intensities, np.float64),
            "precursor_mz": float(r.precursor_mz), "adduct": str(r.adduct), "collision_energy_ev": r.collision_energy_ev})
    return out


def score_w13c1(manifest: pd.DataFrame, spectra16_of: Mapping[str, Path], ckpt: Path, out_dir: Path, *,
                device: str | None = None, chunk_mols: int = 200, deadline: float | None = None,
                log: Callable = _log) -> pd.DataFrame:
    """W13-C1 T07 scores (h2, h1_bce) of every need_w13c1 row; per-molecule z is irrelevant here (raw scores)."""
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = manifest[manifest["need_w13c1"].astype(bool)].sort_values(["dataset", "molecule_id", "key"])
    # use_amp=False: the T07 cache was scored in float32; parity is checked against it.
    scorer = SubformulaRankerScorer(ckpt, device=device, use_amp=False, spec_batch_size=16)
    frames = []
    for ds, g in todo.groupby("dataset"):
        mids = sorted(set(g["molecule_id"].astype(str)))
        for i in range(0, len(mids), chunk_mols):
            dst = out_dir / f"w13c1_{ds}_{i // chunk_mols:04d}.parquet"
            if dst.is_file():
                frames.append(pd.read_parquet(dst))
                continue
            if deadline is not None and time.time() > deadline:
                log(f"  watchdog: deadline reached before w13c1 chunk {ds} {i // chunk_mols}; stopping cleanly")
                return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            part_m = mids[i:i + chunk_mols]
            spectra = load_query_spectra(Path(spectra16_of[ds]), part_m)
            part = g[g["molecule_id"].isin(part_m)].reset_index(drop=True)
            mi = {m: j for j, m in enumerate(part_m)}
            sc = scorer.score_shortlist(mol_short=part["molecule_id"].map(mi).to_numpy(np.int64),
                                        smiles_short=part["smiles"].astype(str).tolist(),
                                        mol_spectra={mi[m]: spectra.get(m, []) for m in part_m}, n_mol=len(part_m),
                                        per_candidate_formula=True, infer_missing_adduct=True)
            res = pd.DataFrame({"dataset": ds, "molecule_id": part["molecule_id"], "key": part["key"],
                                "smiles": part["smiles"], "parity_kind": part["parity_kind"].astype(str),
                                "w13c1_h2": sc["h2"], "w13c1_h1_bce": sc["h1_bce"]})
            tmp = dst.with_suffix(".tmp")
            res.to_parquet(tmp, index=False)
            os.replace(tmp, dst)
            frames.append(res)
            log(f"  w13c1 {ds} chunk {i // chunk_mols}: {len(res)} rows")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parity_report(manifest: pd.DataFrame, spectral: pd.DataFrame | None, w13: pd.DataFrame | None) -> dict[str, Any]:
    """Max |fresh - cached| per parity channel; `passed` iff every scored channel has >= 5 rows within PARITY_TOL."""
    rep: dict[str, Any] = {"channels": {}}
    k = ["dataset", "molecule_id", "key"]
    if w13 is not None and len(w13) and "ref_w13c1_h2" in manifest.columns:
        w = w13[w13["parity_kind"] == "known_w13c1"] if "parity_kind" in w13.columns else w13
        kk = k + (["smiles"] if "smiles" in w.columns else [])
        m = manifest[manifest["parity_kind"] == "known_w13c1"].merge(w.drop(columns=["parity_kind"], errors="ignore"),
                                                                     on=kk, how="inner")
        d = (m["w13c1_h2"] - m["ref_w13c1_h2"]).abs()
        rep["channels"]["w13c1_h2"] = {"n": int(d.notna().sum()), "max_abs": float(d.max()) if len(d) else None}
    if spectral is not None and len(spectral):
        sp = spectral[spectral["parity_kind"] == "reach_spectral"] if "parity_kind" in spectral.columns else spectral
        kk = k + (["smiles"] if "smiles" in sp.columns else [])
        m = manifest[manifest["parity_kind"] == "reach_spectral"].merge(sp.drop(columns=["parity_kind"], errors="ignore"),
                                                                        on=kk, how="inner", suffixes=("", "_new"))
        for col in ("glacier_v2", "flare_v1", "flare_v2"):
            if f"ref_{col}" in m.columns and col in m.columns:
                d = (m[col] - m[f"ref_{col}"]).abs().dropna()
                rep["channels"][col] = {"n": int(len(d)), "max_abs": float(d.max()) if len(d) else None,
                                        "median_abs": float(d.median()) if len(d) else None,
                                        "p95_abs": float(d.quantile(0.95)) if len(d) else None}
    ok = True
    for ch, v in rep["channels"].items():
        # A channel passes only with >= 5 compared rows (no rows is a failure, not a pass).
        if v["n"] < 5 or v["max_abs"] is None:
            ok = False
        elif ch in PARITY_DIST:
            r = PARITY_DIST[ch]
            v["rule"] = r
            if v["median_abs"] > r["median"] or v["p95_abs"] > r["p95"] or v["max_abs"] > r["max"]:
                ok = False
        elif v["max_abs"] > PARITY_TOL.get(ch, 1e-3):
            ok = False
    rep["passed"] = bool(ok and rep["channels"])
    return rep


def verify_files(inputs_root: Path, table: Sequence[Mapping[str, Any]]) -> None:
    bad = []
    for r in table:
        p = Path(inputs_root) / r["rel"]
        if not p.is_file():
            bad.append(f"missing {r['rel']}")
        elif r.get("sha256") and sha256_file(p) != r["sha256"]:
            bad.append(f"sha256 mismatch {r['rel']}")
    if bad:
        raise RuntimeError("remote input verification failed: " + "; ".join(bad))


def remote_main(argv: Sequence[str] | None = None) -> int:
    """Entry point on the scoring machine. Every path is explicit; nothing outside --pack is read."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True, help="dir with plan.json, manifest.parquet, spectra/*.parquet")
    ap.add_argument("--inputs", type=Path, required=True, help="INPUTS mirror holding the model files of plan.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stages", default="w13c1,spectral,anacross")
    ap.add_argument("--device", default=None)
    ap.add_argument("--budget-seconds", type=float, default=0.0, help="watchdog: stop starting new chunks after this")
    a = ap.parse_args(argv)
    os.environ["MASS_SPEC_INPUTS"] = str(a.inputs)
    t0 = time.time()
    deadline = (t0 + a.budget_seconds) if a.budget_seconds > 0 else None
    plan = json.loads((a.pack / "plan.json").read_text())
    verify_files(a.inputs, plan["files"])
    man = pd.read_parquet(a.pack / "manifest.parquet")
    a.out.mkdir(parents=True, exist_ok=True)
    stages = [s for s in a.stages.split(",") if s]
    status: dict[str, Any] = {"stages": {}, "started": time.time()}
    w13 = spec = None
    if "w13c1" in stages:
        w13 = score_w13c1(man, {d: a.pack / p for d, p in plan["spectra16"].items()}, a.inputs / W13C1_FILE,
                          a.out / "w13c1", device=a.device, deadline=deadline)
        status["stages"]["w13c1"] = {"rows": int(len(w13))}
    if "spectral" in stages:
        spec = score_spectral(man, {d: a.pack / p for d, p in plan["spectra3"].items()}, a.out / "spectral",
                              deadline=deadline)
        status["stages"]["spectral"] = {"rows": int(len(spec))}
    if "anacross" in stages and plan.get("anacross_bundles"):
        from pipeline.c3_placer import anacross_pack as AP

        status["stages"]["anacross"] = AP.score_bundles_remote([a.pack / b for b in plan["anacross_bundles"]],
                                                               [a.inputs / f for f in ANACROSS_FILES], a.out / "anacross",
                                                               device=a.device, deadline=deadline)
    status["parity"] = parity_report(man, spec, w13)
    status["seconds"] = round(time.time() - t0, 1)
    status["complete"] = bool(deadline is None or time.time() <= deadline)
    (a.out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    _log(json.dumps({k: status[k] for k in ("stages", "parity", "seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(remote_main())
