"""Build compact, zero-leakage GLACIER v2 warm-start training pack for Wave 11 Idea #61
(Empirical (0.64, 0.24, 0.12) Stepped-Ramp Synthesis + Peak-Variance-Weighted CHO Isomer-Margin).

Writes ONLY into this worktree's `build/w11_glacier_stepped_cho/` (< 200 MB for fast Colab upload).
Strictly enforces:
  - ZERO banned / dev04 / final_slice_t1 keys (`collect_banned_keys()` + explicit assertions)
  - ZERO `enveda-180` synthetic rows (100% real experimental spectra + empirical stepped synthesis
    from real multi-CE spectra — structurally immune to `w9a-g2pack-50k-pilot-03dec`)
  - Includes W9-G real Bruker timsTOF Pro 2 standards (`metasci_clean.parquet`) + real timsTOF
    from `combined.parquet` + real CHO stepped/multi-CE & same-formula isomer groups + broad
    real non-CHO replay diversity (`hard-cho-real-only-finetune-01dec` guard).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.formula_rank.stage import sha256
from pipeline.glacier.timstof import simulable_smiles
from pipeline.paths import INPUTS, OUT
from pipeline.results.wave11_phase0_audits.audit_idea61_stepped import collect_banned_keys

CHO_RE = re.compile(r"^C\d*H\d*O\d*$")
EMPIRICAL_STEPPED_WEIGHTS = ((20.0, 0.64), (40.0, 0.24), (60.0, 0.12))
POS_ADDUCTS = ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+")
NEG_ADDUCTS = ("[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-")
TOP_K_PEAKS = 100
MERGE_TOL_DA = 0.02


def _parse_ce(val) -> tuple[float, bool]:
    """Return `(scalar_ce_ev, is_stepped)`. Null/empty -> `(35.0, False)`."""
    if val is None or isinstance(val, bool):
        return 35.0, False
    if isinstance(val, (list, tuple, np.ndarray)):
        pos = [float(x) for x in val if x is not None and np.isfinite(float(x)) and float(x) > 0.0]
        if not pos:
            return 35.0, False
        if len(pos) > 1:
            return float(np.mean(pos)), True
        return float(pos[0]), False
    try:
        fx = float(val)
        return (fx, False) if (np.isfinite(fx) and fx > 0.0) else (35.0, False)
    except (TypeError, ValueError):
        return 35.0, False


def _map_instrument(inst_class: str | None, inst_type: str | None) -> str:
    ic = str(inst_class or "").strip()
    it = str(inst_type or "").lower()
    if ic == "timsTOF" or "tims" in it:
        return "timsTOF"
    if ic == "Orbitrap" or "orbitrap" in it or "q exactive" in it or "exploris" in it:
        return "Orbitrap"
    return "QTOF"


def _top_k_peaks(mzs, ints, k: int = TOP_K_PEAKS) -> tuple[list[float], list[float]]:
    m = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(ints, dtype=np.float32)
    ok = np.isfinite(m) & np.isfinite(it) & (m > 0.0) & (it > 0.0)
    m, it = m[ok], it[ok]
    if len(m) == 0:
        return [], []
    if len(m) > k:
        top = np.argpartition(it, -k)[-k:]
        m, it = m[top], it[top]
    o = np.argsort(m)
    m, it = m[o], it[o]
    mx = float(it.max())
    if mx > 0.0:
        it = it / mx
    return m.tolist(), it.tolist()


def _merge_stepped_peaks(
    spectra_by_ev: dict[float, tuple[np.ndarray, np.ndarray]],
    weights: tuple[tuple[float, float], ...] = EMPIRICAL_STEPPED_WEIGHTS,
    tol: float = MERGE_TOL_DA,
    top_k: int = TOP_K_PEAKS,
) -> tuple[list[float], list[float]]:
    """Base-peak-normalize each energy spectrum, scale by empirical weights, and merge peaks within `tol` Da."""
    all_m, all_i = [], []
    for ev, w in weights:
        m, it = spectra_by_ev[ev]
        if len(m) == 0:
            continue
        mx = float(it.max())
        if mx <= 0.0:
            continue
        all_m.append(m)
        all_i.append((it / mx) * float(w))
    if not all_m:
        return [], []
    m = np.concatenate(all_m)
    it = np.concatenate(all_i)
    o = np.argsort(m)
    m, it = m[o], it[o]
    # Greedy merge adjacent peaks within tol Da (intensity-weighted m/z, summed intensity)
    out_m: list[float] = []
    out_i: list[float] = []
    cur_m = float(m[0])
    cur_i = float(it[0])
    for km, ki in zip(m[1:], it[1:]):
        if float(km) - cur_m <= tol:
            tot = cur_i + float(ki)
            cur_m = (cur_m * cur_i + float(km) * float(ki)) / tot
            cur_i = tot
        else:
            out_m.append(cur_m)
            out_i.append(cur_i)
            cur_m = float(km)
            cur_i = float(ki)
    out_m.append(cur_m)
    out_i.append(cur_i)
    return _top_k_peaks(out_m, out_i, k=top_k)


def _is_val_key(key: str) -> bool:
    h = int(hashlib.blake2b(key.encode("utf-8"), digest_size=4).hexdigest(), 16)
    return (h % 10) == 0  # deterministic 10% molecule-key-disjoint val split


def build_pack(
    *,
    polarity: str = "positive",
    out_dir: Path | None = None,
    max_replay_non_cho: int = 18000,
    max_specs_per_mol_adduct_ce: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    adducts = POS_ADDUCTS if polarity == "positive" else NEG_ADDUCTS
    if out_dir is None:
        out_dir = OUT / "w11_glacier_stepped_cho" / polarity
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict ban set: collect_banned_keys() | final_slice_t1 | dev04_cube/molecules
    banned_raw, banned_meta = collect_banned_keys()
    banned: set[str] = set(banned_raw)
    fs_path = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
    fs_keys = {ln.strip() for ln in fs_path.read_text().splitlines() if ln.strip()}
    banned |= fs_keys
    bc_ans = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["key", "is_answer"], filters=[("is_answer", "==", True)])
    dev_keys = {str(k) for k in bc_ans.column("key").to_pylist() if k}
    banned |= dev_keys
    assert len(banned) >= 15000, f"Ban set unexpectedly small: {len(banned)}"
    print(f"[{polarity}] Ban set: {len(banned):,} keys (final_slice_t1={len(fs_keys):,}, dev04={len(dev_keys):,})", flush=True)

    # 2. Load real non-e180 combined.parquet + W9-G MetaSci timsTOF
    cols = [
        "molecule_key", "normalized_smiles", "molecular_formula", "adduct",
        "instrument_class", "instrument_type", "ingest_lib", "collision_energy_ev",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    t_comb = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols)
    df = t_comb.to_pandas()
    df = df[(df["ingest_lib"] != "enveda-180") & (df["adduct"].isin(adducts)) & (~df["molecule_key"].isin(banned))].copy()
    df["source"] = "combined_real"

    ms_path = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    ms = pq.read_table(ms_path, columns=cols).to_pandas()
    ms = ms[(ms["adduct"].isin(adducts)) & (~ms["molecule_key"].isin(banned))].copy()
    ms["source"] = "metasci_timstof"
    ms["instrument_class"] = "timsTOF"

    df = pd.concat([df, ms], ignore_index=True)
    print(f"[{polarity}] Leak-free real rows ({len(adducts)} adducts): {len(df):,} ({df['molecule_key'].nunique():,} keys, metasci={len(ms):,})", flush=True)

    # 3. Map instrument, CE, CHO flag
    df["instrument"] = [_map_instrument(ic, it) for ic, it in zip(df["instrument_class"], df["instrument_type"])]
    ce_parsed = [_parse_ce(v) for v in df["collision_energy_ev"]]
    df["ce_ev"] = np.clip([c[0] for c in ce_parsed], 5.0, 120.0).astype(np.float32)
    df["is_stepped"] = [c[1] for c in ce_parsed]
    df["is_cho"] = df["molecular_formula"].fillna("").map(lambda f: bool(CHO_RE.match(f)))
    df["ce_bin"] = (np.round(df["ce_ev"] / 10.0) * 10.0).astype(np.int32)

    # 4. Identify same-formula CHO isomer groups (formula with >= 2 distinct molecule_keys)
    cho_mols = df[df["is_cho"]][["molecule_key", "molecular_formula"]].drop_duplicates()
    fc = cho_mols["molecular_formula"].value_counts()
    iso_forms = set(fc[fc >= 2].index)
    df["in_cho_isomer_group"] = df["is_cho"] & df["molecular_formula"].isin(iso_forms)

    # 5. Select training/val rows:
    #    (a) ALL real timsTOF rows (MetaSci + combined timsTOF)
    #    (b) ALL real CHO rows (capped at max_specs_per_mol_adduct_ce per (key, adduct, inst, ce_bin))
    #    (c) Broad real non-CHO replay sample (up to max_replay_non_cho rows)
    keep_tims = df["instrument"] == "timsTOF"
    keep_cho = df["is_cho"]
    prio = df[keep_tims | keep_cho].copy()
    # Deduplicate/cap per (molecule_key, adduct, instrument, ce_bin) for priority rows
    prio = prio.sample(frac=1.0, random_state=seed)
    prio["_rank"] = prio.groupby(["molecule_key", "adduct", "instrument", "ce_bin"]).cumcount()
    prio = prio[(prio["source"] == "metasci_timstof") | (prio["_rank"] < max_specs_per_mol_adduct_ce)].drop(columns=["_rank"])

    non_prio = df[~(keep_tims | keep_cho)].copy()
    if len(non_prio) > max_replay_non_cho:
        # Stratified-ish molecule-diverse sample
        non_prio = non_prio.sample(n=max_replay_non_cho, random_state=seed)

    sel = pd.concat([prio, non_prio], ignore_index=True)

    # 6. Simulable SMILES check (only on unique selected SMILES -> fast!)
    t_sim = time.time()
    uniq_smis = sel["normalized_smiles"].dropna().astype(str).unique().tolist()
    ok_smis = {s for s in uniq_smis if simulable_smiles(s) is not None}
    sel = sel[sel["normalized_smiles"].isin(ok_smis)].copy()
    print(f"[{polarity}] Simulable SMILES: {len(ok_smis):,}/{len(uniq_smis):,} ({time.time() - t_sim:.1f}s) -> {len(sel):,} rows", flush=True)

    # 7. Keep 100% real experimental spectra (multi-CE 20/40/60 eV, real stepped spectra under
    #    their true reported CEs, real CHO isomer groups, real W9-G MetaSci timsTOF Pro 2, and
    #    broad real non-CHO replay). No synthetic 35 eV QTOF/Orbitrap targets (avoids conflicting
    #    with real 35 eV spectra per pre-run review #22 Blocker #3).
    records: list[dict[str, Any]] = []
    for row in sel.itertuples(index=False):
        pmz, pit = _top_k_peaks(row.ms2_mzs, row.ms2_normalized_intensities)
        if len(pmz) < 2:
            continue
        records.append({
            "molecule_key": str(row.molecule_key),
            "smiles": str(row.normalized_smiles),
            "formula": str(row.molecular_formula),
            "adduct": str(row.adduct),
            "instrument": str(row.instrument),
            "ce_ev": np.float32(row.ce_ev),
            "is_stepped": bool(row.is_stepped),
            "is_cho": bool(row.is_cho),
            "in_cho_isomer_group": bool(row.in_cho_isomer_group),
            "source": str(row.source),
            "ingest_lib": str(row.ingest_lib),
            "mz": pmz,
            "intensity": pit,
        })
    full_df = pd.DataFrame(records)

    # 9. Leakage assertions (fail-closed)
    all_keys = set(full_df["molecule_key"].unique().tolist())
    assert len(all_keys & banned) == 0, "LEAKAGE: banned key found in pack!"
    assert len(all_keys & fs_keys) == 0, "LEAKAGE: final_slice_t1 key found in pack!"
    assert len(all_keys & dev_keys) == 0, "LEAKAGE: dev04 key found in pack!"
    assert int((full_df["ingest_lib"] == "enveda-180").sum()) == 0, "GRAVEYARD VIOLATION: enveda-180 found in pack!"

    # 10. Molecule-key disjoint train / val split
    val_mask = full_df["molecule_key"].map(_is_val_key).to_numpy(dtype=bool)
    train_df = full_df[~val_mask].reset_index(drop=True)
    val_df = full_df[val_mask].reset_index(drop=True)
    assert len(set(train_df["molecule_key"]) & set(val_df["molecule_key"])) == 0, "Train/val key overlap!"

    # 11. Build internal held-out val_cho_hard panel (strictly from val split, same-formula CHO isomers)
    val_cho = val_df[val_df["is_cho"]].copy()
    # Pool of all leak-free CHO structures (train+val) for same-formula rival candidates, excluding the query itself
    cho_struct_pool = full_df[full_df["is_cho"]][["molecule_key", "smiles", "formula"]].drop_duplicates("molecule_key")
    by_form: dict[str, list[tuple[str, str]]] = {}
    for r in cho_struct_pool.itertuples(index=False):
        by_form.setdefault(str(r.formula), []).append((str(r.molecule_key), str(r.smiles)))

    panel_rows: list[dict[str, Any]] = []
    # Pick up to 1 query spectrum per val CHO molecule that has >= 3 same-formula rivals
    for mk, g in val_cho.groupby("molecule_key", sort=False):
        r0 = g.iloc[0]
        rivals = [(k, s) for k, s in by_form.get(str(r0["formula"]), []) if k != str(mk)]
        if len(rivals) < 3:
            continue
        if len(rivals) > 15:
            pick_idx = rng.choice(len(rivals), size=15, replace=False)
            rivals = [rivals[int(i)] for i in pick_idx]
        panel_rows.append({
            "molecule_key": str(mk),
            "smiles": str(r0["smiles"]),
            "formula": str(r0["formula"]),
            "adduct": str(r0["adduct"]),
            "instrument": str(r0["instrument"]),
            "ce_ev": np.float32(r0["ce_ev"]),
            "is_stepped": bool(r0["is_stepped"]),
            "mz": r0["mz"],
            "intensity": r0["intensity"],
            "rival_keys": [k for k, _ in rivals],
            "rival_smiles": [s for _, s in rivals],
        })
        if len(panel_rows) >= 400:
            break
    panel_df = pd.DataFrame(panel_rows)

    # 12. Write compact Parquet files
    train_p = out_dir / "train_spectra.parquet"
    val_p = out_dir / "val_spectra.parquet"
    panel_p = out_dir / "val_cho_panel.parquet"
    pq.write_table(pa.Table.from_pandas(train_df, preserve_index=False), train_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(val_df, preserve_index=False), val_p, compression="zstd")
    pq.write_table(pa.Table.from_pandas(panel_df, preserve_index=False), panel_p, compression="zstd")

    total_bytes = sum(p.stat().st_size for p in (train_p, val_p, panel_p))
    manifest = {
        "schema_version": "w11_glacier_stepped_cho_pack/v1",
        "polarity": polarity,
        "empirical_stepped_weights": [[e, w] for e, w in EMPIRICAL_STEPPED_WEIGHTS],
        "leakage_proof": {
            "banned_keys_checked": len(banned),
            "final_slice_t1_overlap": 0,
            "dev04_overlap": 0,
            "banned_overlap": 0,
            "train_val_key_overlap": 0,
            "enveda_180_rows": 0,
            "casmi_files_read": 0,
        },
        "counts": {
            "train_rows": int(len(train_df)),
            "train_keys": int(train_df["molecule_key"].nunique()),
            "train_cho_rows": int(train_df["is_cho"].sum()),
            "train_cho_isomer_rows": int(train_df["in_cho_isomer_group"].sum()),
            "train_stepped_rows": int(train_df["is_stepped"].sum()),
            "train_by_instrument": {k: int(v) for k, v in train_df["instrument"].value_counts().items()},
            "train_by_source": {k: int(v) for k, v in train_df["source"].value_counts().items()},
            "train_by_adduct": {k: int(v) for k, v in train_df["adduct"].value_counts().items()},
            "val_rows": int(len(val_df)),
            "val_keys": int(val_df["molecule_key"].nunique()),
            "val_cho_panel_queries": int(len(panel_df)),
        },
        "files": {
            p.name: {"path": str(p), "bytes": int(p.stat().st_size), "sha256": sha256(p)}
            for p in (train_p, val_p, panel_p)
        },
        "total_bytes": int(total_bytes),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[{polarity}] Built pack in {manifest['seconds']}s: {manifest['total_mb']} MB | train={manifest['counts']['train_rows']:,} ({manifest['counts']['train_keys']:,} keys) | val={manifest['counts']['val_rows']:,} | val_cho_panel={manifest['counts']['val_cho_panel_queries']}", flush=True)
    print(f"  train_by_instrument={manifest['counts']['train_by_instrument']}", flush=True)
    print(f"  train_by_source={manifest['counts']['train_by_source']}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="positive")
    ap.add_argument("--max-replay-non-cho", type=int, default=18000)
    args = ap.parse_args()
    pols = ("positive", "negative") if args.polarity == "both" else (args.polarity,)
    for pol in pols:
        build_pack(polarity=pol, max_replay_non_cho=args.max_replay_non_cho)


if __name__ == "__main__":
    main()
