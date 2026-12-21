"""Leak-free training pack and dev04 scoring pack for FLARE-Cross-Stoich (`exp-w5-flare-cross-stoich`).

Writes two packs into THIS worktree's `build/track3_flare_cross_stoich/` (never into the main checkout's `build/`,
never reading a CASMI spectrum or answer file):

1. `train_pack/`
   - Real spectra of every leak-free molecule of `build/clean/combined.parquet` (all adducts of the ranker vocabulary,
     both polarities; the synthetic `enveda-180` library capped at `--max-e180-mols` molecules), up to
     `--max-spectra-per-mol` diverse spectra per molecule.
   - Simulated spectra of the WHOLE annotated-structure population that FLARE v2's simulated set was drawn from
     (`build/glacier/structures.parquet`, 831,511 structures; the same `net charge == 0` filter as
     `pipeline/results/timstof_downstream/scripts/prepare_manifests.py`, then the leakage scrub). No subset is drawn.
     Two sources are supported:
       * `--sim-source glacier_v1` (default, on this box): `build/glacier/simulations/MH_{20,35,60}eV`
         (GLACIER v1, `[M+H]+`, QTOF, three energies), cleaned with `clean.peaks.clean_peaks` and cut to the top 100
         peaks like the simulation factory did.
       * `--sim-source factory --sim-factory-dir DIR`: the 814k-molecule timsTOF simulation factory output
         (`simulated_s3_arm3_pos_mh.parquet`, `simulated_s2_neg_mh.parquet`, `simulated_s2_neg_formate.parquet`,
         `simulated_molecules.parquet`; `pipeline/results/sim_factory/README.md`). It is NOT on this box any more.
   - A disjoint internal validation panel of real molecules, split by 14-character key block.
   - Same-formula isomer pools from `build/formula_to_isomer/index` (`strip_stereo=False`), scrubbed of banned and
     validation keys, for hard negatives.
   - Spectra are stored flat: `spectra_meta.parquet` (one row per spectrum, `off`/`n_peaks` into the arrays) and
     `peaks_mz.npy` (float32) / `peaks_int.npy` (float16, relative intensity), so the trainer can memory-map
     2-3 million spectra.

2. `dev04_eval_pack/` (the four development datasets only): the shortlisted rows of `build/dev04_cube` with each
   row's formula key, and the raw query spectra read with `pipeline.isomer_rank.stage.read_spectra(...,
   ranker_columns=True)`, exactly what the production FLARE scorer reads.

Leakage audit (`leakage_audit.json`, also copied to `pipeline/results/track3_flare_cross_stoich/`): banned keys are
`exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` (via `load_protected`), protected and evaluation
keys of `identity_registry.parquet` (that is how CASMI answer keys are banned: no CASMI file is opened), and every
unseen development answer and every answer of the `dev04_cube`'s molecules, each by its `metric_key` AND its
`plain_ik14`. Every output table is checked by full key, 14-character block and `inchikey14`; train and validation
keys share no key of either kind. Development answers outside the cube may be trained on (as the shipped models were),
but never sit in the validation molecules or the validation panel; the audit counts them and
`dev_answers_trained_on.tsv` lists them (also copied beside the committed audit). Formula keys are uint64 end to end,
and the build fails unless every key decodes to its formula and every pool member has its pool's key.

Usage (from the worktree root):
  SWARM_MAX_CORES=5 nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross_stoich/prepare_pack.py --processes 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.flare.graph_data import check_simulable_smiles  # noqa: E402
from pipeline.formula.rules import KEY_MAX, pack_keys, parse_formula, unpack_keys  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB, N_ENERGY_BINS, N_PEAKS, energy_multihot  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
GLACIER_STRUCTURES = INPUTS / "glacier" / "structures.parquet"
GLACIER_SIM_DIR = INPUTS / "glacier" / "simulations"
GLACIER_V1_ENERGIES: tuple[tuple[str, float], ...] = (("MH_20eV", 20.0), ("MH_35eV", 35.0), ("MH_60eV", 60.0))
FACTORY_FILES: tuple[tuple[str, str], ...] = (
    ("simulated_s3_arm3_pos_mh.parquet", "[M+H]+"),
    ("simulated_s2_neg_mh.parquet", "[M-H]-"),
    ("simulated_s2_neg_formate.parquet", "[M+CH2O2-H]-"),
)

EXP = "track3_flare_cross_stoich"
OUT_PACK_DEFAULT = OUT / EXP / "train_pack"
OUT_DEV04_DEFAULT = OUT / EXP / "dev04_eval_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / EXP / "leakage_audit.json"

DEV_DATASETS: tuple[str, ...] = DC.DEV_DATASETS
NEG_ADDUCTS: frozenset[str] = frozenset({"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"})
PROTON_MASS = 1.007276466621
SIM_MAX_PEAKS = 100  # the simulation factory's TRACK2_N_PEAKS and the ranker's N_PEAKS
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
SEED = 20261202
PACK_SCHEMA = "flare_cross_stoich_pack/v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def element_class_of(formula: Any) -> str:
    if not isinstance(formula, str) or not formula:
        return "unknown"
    els = set(_FORMULA_EL_RE.findall(formula))
    if not els:
        return "unknown"
    if els <= {"C", "H", "O"}:
        return "CHO"
    if els <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def formula_to_key(formula: str) -> int | None:
    """The uint64 formula key of one formula as a Python int (exact), or None."""
    keys, ok = formula_keys([formula])
    return int(keys[0]) if ok[0] else None


def formula_keys(formulas) -> tuple[np.ndarray, np.ndarray]:
    """`(keys, ok)`: the uint64 formula keys of the formulas that parse and fit the key layout, in order, and the
    boolean mask of those formulas. The keys never pass through a float: a key above 2**53 keeps its low bits, which
    hold the Cl, Br and I counts (the bug of the first pack, where `Series.map` gave a float64 column)."""
    formulas = list(formulas)
    ok = np.zeros(len(formulas), dtype=bool)
    rows: list[np.ndarray] = []
    for i, f in enumerate(formulas):
        a = parse_formula(f)
        if a is None or (a < 0).any() or (a > KEY_MAX).any():
            continue
        ok[i] = True
        rows.append(a)
    if not rows:
        return np.zeros(0, dtype=np.uint64), ok
    keys = pack_keys(np.stack(rows)).astype(np.uint64)
    return keys, ok


def assert_formula_keys(formulas, keys, what: str) -> int:
    """Every key decodes to its formula's counts (fails on a key that lost bits)."""
    keys = np.asarray(keys)
    if keys.dtype != np.uint64:
        raise TypeError(f"{what}: formula keys are {keys.dtype}, not uint64")
    want = [parse_formula(f) for f in formulas]
    if any(w is None for w in want):
        raise ValueError(f"{what}: a formula does not parse")
    got = unpack_keys(keys)
    bad = np.flatnonzero((got != np.stack(want)).any(axis=1)) if len(want) else np.zeros(0, np.int64)
    if len(bad):
        i = int(bad[0])
        raise RuntimeError(f"{what}: {len(bad)} formula keys do not decode to their formula (first: {list(formulas)[i]} "
                           f"-> {got[i].tolist()})")
    return int(len(want))


def pack_energy_bits(ev_val: Any) -> int:
    vec = energy_multihot(ev_val)
    bits = 0
    for i in range(N_ENERGY_BINS + 1):
        if vec[i] > 0.5:
            bits |= 1 << i
    return int(bits)


def top_peaks_sorted(mz: np.ndarray, it: np.ndarray, max_peaks: int) -> tuple[np.ndarray, np.ndarray]:
    """Finite positive peaks; the `max_peaks` most intense (stable), returned in ascending m/z, intensity max 1."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    good = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[good], it[good]
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    if len(mz) > max_peaks:
        keep = np.argsort(-it, kind="stable")[:max_peaks]
        mz, it = mz[keep], it[keep]
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    return mz.astype(np.float32), (it / it.max()).astype(np.float32)


# --------------------------------------------------------------------------------------------- banned keys


def _clean_key(k: Any) -> str:
    s = "" if k is None else str(k).strip()
    return "" if s.lower() in ("", "none", "nan") else s


def collect_dev_answer_keys() -> dict[str, Any]:
    """The answers of the four development datasets (no CASMI file is read), by both of their keys (`metric_key`
    and `plain_ik14`):

    * `banned`: every unseen development answer and every answer of the dev04 cube's molecules (the cube's
      `is_answer` keys too). The model is read on the cube's molecules, so none of these may be trained on.
    * `all14`: the 14-character blocks of every development answer, of every fold.
    * `outside14`: the blocks of `all14` that are not banned: development answers outside the cube. The repository's
      practice (AGENTS.md; FLARE v2 did the same) trains on them; the pack counts and lists them, and keeps them out
      of the validation panel.
    """
    bc = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer"]).to_pandas()
    DC.assert_no_casmi(bc["dataset"].astype(str).unique().tolist())
    cube_ids = {ds: set(g["molecule_id"].astype(str)) for ds, g in bc.groupby("dataset")}
    cube_is_answer = {_clean_key(k) for k in bc.loc[bc["is_answer"].astype(bool), "key"]} - {""}
    unseen_metric: set[str] = set()
    unseen_plain: set[str] = set()
    cube_metric: set[str] = set()
    cube_plain: set[str] = set()
    all14_ds: dict[str, set[str]] = {}
    n_answers = 0
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        unseen_ids = set(pop.loc[~tr, "case_id"].astype(str).tolist())
        ans = catalog.answers(ds)
        n_answers += len(ans)
        case = ans["case_id"].astype(str)
        mk = [_clean_key(k) for k in ans["metric_key"]]
        pl = [_clean_key(k) for k in ans["plain_ik14"]]
        in_unseen = case.isin(unseen_ids).to_numpy()
        in_cube = case.isin(cube_ids.get(ds, set())).to_numpy()
        for m, p, u, c in zip(mk, pl, in_unseen, in_cube):
            for k in (m, p):
                if k:
                    all14_ds.setdefault(k[:14], set()).add(ds)
            if u:
                unseen_metric.add(m)
                unseen_plain.add(p)
            if c:
                cube_metric.add(m)
                cube_plain.add(p)
    for s in (unseen_metric, unseen_plain, cube_metric, cube_plain):
        s.discard("")
    without_plain = unseen_metric | cube_metric | cube_is_answer
    without_plain14 = {k[:14] for k in without_plain}
    banned = without_plain | unseen_plain | cube_plain
    banned14 = {k[:14] for k in banned}
    all14 = set(all14_ds)
    outside14 = all14 - banned14
    stats = {
        "dev_answer_rows": int(n_answers),
        "dev_unseen_metric_keys": len(unseen_metric),
        "dev_unseen_plain_ik14": len(unseen_plain),
        "cube_molecules": int(sum(len(v) for v in cube_ids.values())),
        "cube_answer_metric_keys": len(cube_metric),
        "cube_answer_plain_ik14": len(cube_plain),
        "cube_is_answer_keys": len(cube_is_answer),
        "cube_plain_ik14_not_covered_by_metric_keys": len({k[:14] for k in cube_plain} - without_plain14),
        "unseen_plain_ik14_not_covered_by_metric_keys": len({k[:14] for k in unseen_plain} - without_plain14),
        "dev_banned_keys": len(banned),
        "dev_banned_blocks14": len(banned14),
        "dev_answer_blocks14_all": len(all14),
        "dev_answer_blocks14_outside_cube_not_banned": len(outside14),
    }
    return {"banned": banned, "banned14": banned14, "all14": all14, "outside14": outside14,
            "datasets_of14": {k: sorted(v) for k, v in all14_ds.items()},
            "cube_metric": cube_metric, "cube_plain": cube_plain, "cube_is_answer": cube_is_answer, "stats": stats}


def build_strict_banned_set() -> tuple[set[str], set[str], dict[str, Any], dict[str, Any]]:
    dev = collect_dev_answer_keys()
    banned, counts = build_banned_key_set(FROZEN_DIR, dev_unseen_answer_keys=dev["banned"], require_identity_registry=True)
    verify_res = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN_DIR)
    banned14 = {k[:14] for k in banned if len(k) >= 14}
    missing = sorted(k for k in dev["cube_metric"] | dev["cube_plain"] | dev["cube_is_answer"] if k[:14] not in banned14)
    if missing:
        raise RuntimeError(f"{len(missing)} cube answer keys are not banned (first: {missing[:3]})")
    counts = {**counts, "dev_answers_banned_by_metric_key_and_plain_ik14": counts.pop("unseen_dev_answers")}
    return banned, banned14, {**counts, **dev["stats"], "holdout_verification": verify_res}, dev


# --------------------------------------------------------------------------------------------- RDKit workers


def _structure_worker(smiles_list: list[str]) -> list[tuple[str, str, int] | None]:
    """(canonical simulable SMILES with stereo kept, formula, net formal charge) or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, int] | None] = []
    for smi in smiles_list:
        try:
            m0 = Chem.MolFromSmiles(smi)
            if m0 is None:
                out.append(None)
                continue
            charge = int(Chem.GetFormalCharge(m0))
            canon = check_simulable_smiles(smi, strip_stereo=False)
            if canon is None:
                out.append(None)
                continue
            mol = Chem.MolFromSmiles(canon)
            if mol is None:
                out.append(None)
                continue
            out.append((canon, rdMolDescriptors.CalcMolFormula(mol), charge))
        except Exception:
            out.append(None)
    return out


def validate_structures_parallel(smiles_list: list[str], processes: int) -> list[tuple[str, str, int] | None]:
    n = len(smiles_list)
    if n == 0:
        return []
    procs = max(1, int(processes))
    if procs > 1 and n >= 2000:
        chunk = max(500, (n + procs * 8 - 1) // (procs * 8))
        slices = [smiles_list[i : i + chunk] for i in range(0, n, chunk)]
        with get_context("spawn").Pool(procs, initializer=mp_worker_initializer) as pool:
            parts = pool.map(_structure_worker, slices, chunksize=1)
        return [x for part in parts for x in part]
    return _structure_worker(smiles_list)


_SIM_KEY_MASS: dict[str, float] = {}


def _sim_init(key_mass: dict[str, float]) -> None:
    mp_worker_initializer()
    global _SIM_KEY_MASS
    _SIM_KEY_MASS = key_mass


def _glacier_v1_part_worker(part_name: str) -> dict[str, Any]:
    """Clean the three energies of one GLACIER v1 part for the selected structures."""
    from clean.peaks import clean_peaks

    keys_out: list[str] = []
    ev_out: list[float] = []
    n_out: list[int] = []
    mz_parts: list[np.ndarray] = []
    it_parts: list[np.ndarray] = []
    dropped = 0
    for ev_dir, ev in GLACIER_V1_ENERGIES:
        p = GLACIER_SIM_DIR / ev_dir / part_name
        if not p.is_file():
            continue
        t = pq.read_table(p, columns=["molecule_key", "mz", "intensity", "error"])
        keys = t.column("molecule_key").to_pylist()
        errs = t.column("error").to_pylist()
        sel = [i for i, (k, e) in enumerate(zip(keys, errs)) if k in _SIM_KEY_MASS and not e]
        if not sel:
            continue
        mz_col = t.column("mz")
        it_col = t.column("intensity")
        for i in sel:
            k = keys[i]
            pmz = float(_SIM_KEY_MASS[k]) + PROTON_MASS
            c = clean_peaks(mz_col[i].values.to_numpy(zero_copy_only=False), it_col[i].values.to_numpy(zero_copy_only=False), pmz)
            if c is None:
                dropped += 1
                continue
            mz_t, it_t = top_peaks_sorted(c[0], c[1], SIM_MAX_PEAKS)
            if len(mz_t) < 2:
                dropped += 1
                continue
            keys_out.append(k)
            ev_out.append(ev)
            n_out.append(len(mz_t))
            mz_parts.append(mz_t)
            it_parts.append(it_t)
    return {
        "keys": keys_out,
        "ev": np.asarray(ev_out, np.float32),
        "n": np.asarray(n_out, np.int32),
        "mz": np.concatenate(mz_parts) if mz_parts else np.zeros(0, np.float32),
        "it": np.concatenate(it_parts) if it_parts else np.zeros(0, np.float32),
        "dropped": dropped,
    }


# --------------------------------------------------------------------------------------------- real spectra


def select_diverse_spectra_for_molecule(df_mol: pd.DataFrame, max_spectra: int, rng: np.random.Generator) -> np.ndarray:
    """Up to `max_spectra` spectra: real timsTOF first, then one per adduct (negative first), then random."""
    n = len(df_mol)
    if n <= max_spectra:
        return df_mol["row_idx"].to_numpy(dtype=np.int64)
    inst = df_mol["instrument_class"].astype(str).to_numpy()
    lib = df_mol["ingest_lib"].astype(str).to_numpy()
    add = df_mol["adduct"].astype(str).to_numpy()
    n_peaks = df_mol["num_peaks"].to_numpy(dtype=np.int64)
    rows = df_mol["row_idx"].to_numpy(dtype=np.int64)
    chosen: list[int] = []
    taken: set[int] = set()
    tims = np.flatnonzero((inst == "timsTOF") & (lib != "enveda-180"))
    for p in tims[np.argsort(-n_peaks[tims], kind="stable")][: max(1, max_spectra // 2)]:
        chosen.append(int(p))
        taken.add(int(p))
    by_add: dict[str, list[int]] = {}
    for p, a in enumerate(add):
        if p not in taken:
            by_add.setdefault(a, []).append(p)
    order_add = sorted(by_add, key=lambda a: (a not in NEG_ADDUCTS, a))
    for a in order_add:
        if len(chosen) >= max_spectra:
            break
        cand = by_add[a]
        best = max(cand, key=lambda p: (lib[p] != "enveda-180", min(int(n_peaks[p]), 60), -p))
        chosen.append(int(best))
        taken.add(int(best))
    if len(chosen) < max_spectra:
        rem = [p for p in range(n) if p not in taken]
        pick = rng.choice(len(rem), size=min(max_spectra - len(chosen), len(rem)), replace=False)
        chosen.extend(int(rem[int(i)]) for i in pick)
    return np.sort(rows[np.asarray(chosen, dtype=np.int64)])


def build_real(
    banned: set[str],
    banned14: set[str],
    *,
    max_spectra_per_mol: int,
    max_e180_mols: int,
    n_val_cho: int,
    n_val_neg: int,
    n_val_tims: int,
    n_val_chno: int,
    processes: int,
    rng: np.random.Generator,
    seed: int,
    dev_all14: set[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    meta_cols = [
        "molecule_key", "inchikey14", "normalized_smiles", "molecular_formula", "adduct", "instrument_class",
        "ingest_lib", "num_peaks", "precursor_mz",
    ]
    df = pq.read_table(COMBINED_PARQUET, columns=meta_cols).to_pandas()
    df["row_idx"] = np.arange(len(df), dtype=np.int64)
    n_rows_in = len(df)
    valid_adducts = set(ADDUCT_VOCAB[:-1])
    pmz = df["precursor_mz"].to_numpy(dtype=np.float64, na_value=np.nan)
    ok = (
        df["molecule_key"].notna() & df["normalized_smiles"].notna() & (df["normalized_smiles"].astype(str).str.len() > 0)
        & df["molecular_formula"].notna() & df["adduct"].isin(valid_adducts) & np.isfinite(pmz) & (pmz > 0)
    )
    df = df[ok].copy()
    mk = df["molecule_key"].astype(str)
    ik = df["inchikey14"].fillna("").astype(str)
    clean_mask = ~mk.isin(banned) & ~mk.str[:14].isin(banned14) & ~ik.str[:14].isin(banned14)
    n_banned_rows = int((~clean_mask).sum())
    df = df[clean_mask].copy()
    df["el_class"] = df["molecular_formula"].map(element_class_of)
    df["is_non_e180"] = df["ingest_lib"].astype(str) != "enveda-180"
    df["is_real_timstof"] = (df["instrument_class"].astype(str) == "timsTOF") & df["is_non_e180"]
    df["is_negative"] = df["adduct"].astype(str).isin(NEG_ADDUCTS)
    agg = (
        df.groupby("molecule_key", sort=True)
        .agg(
            inchikey14=("inchikey14", "first"), smiles=("normalized_smiles", "first"),
            formula=("molecular_formula", "first"), el_class=("el_class", "first"),
            has_non_e180=("is_non_e180", "any"), has_real_timstof=("is_real_timstof", "any"),
            has_negative=("is_negative", "any"),
        )
        .reset_index()
    )
    non_e = agg[agg["has_non_e180"]]
    e_only = agg[~agg["has_non_e180"]]
    if len(e_only) > max_e180_mols:
        prio = e_only[(e_only["el_class"] == "CHO") | e_only["has_negative"]]
        rest = e_only[~((e_only["el_class"] == "CHO") | e_only["has_negative"])]
        if len(prio) >= max_e180_mols:
            e_keep = prio.iloc[np.sort(rng.choice(len(prio), size=max_e180_mols, replace=False))]
        else:
            need = max_e180_mols - len(prio)
            e_keep = pd.concat([prio, rest.iloc[np.sort(rng.choice(len(rest), size=min(need, len(rest)), replace=False))]])
    else:
        e_keep = e_only
    mols = pd.concat([non_e, e_keep], ignore_index=True)
    log(f"    real: {len(mols):,} candidate molecules (non-e180 {len(non_e):,}, e180-only kept {len(e_keep):,} of {len(e_only):,})")
    res = validate_structures_parallel(mols["smiles"].astype(str).tolist(), processes)
    keep = [i for i, r in enumerate(res) if r is not None and r[2] == 0]
    n_unsim = sum(1 for r in res if r is None)
    n_charged = sum(1 for r in res if r is not None and r[2] != 0)
    data_formula = mols["formula"].astype(str).to_numpy()
    mols = mols.iloc[keep].reset_index(drop=True)
    mols["smiles"] = [res[i][0] for i in keep]
    # the formula of the molecule's own (canonical, simulable) SMILES: the same formula its decoy pool is keyed by
    mols["formula"] = [res[i][1] for i in keep]
    n_formula_differs = int(sum(1 for j, i in enumerate(keep) if str(data_formula[i]) != str(mols.at[j, "formula"])))
    fk, fk_ok = formula_keys(mols["formula"].tolist())
    n_no_key = int((~fk_ok).sum())
    mols = mols[fk_ok].reset_index(drop=True)
    mols["formula_key"] = fk
    mols["el_class"] = mols["formula"].map(element_class_of)
    mols["prefix14"] = mols["molecule_key"].astype(str).str[:14]
    ik = mols["inchikey14"].fillna("").astype(str).str[:14]
    mols["inchikey14"] = np.where(ik.str.len() == 14, ik, mols["prefix14"])
    mols["is_dev_answer"] = mols["prefix14"].isin(dev_all14) | mols["inchikey14"].isin(dev_all14)

    # Disjoint validation panel by 14-character block (deterministic hash order). A block holding a development
    # answer (of any fold) is never a validation block: the panel holds no development answer.
    p14 = (
        mols.groupby("prefix14", sort=True)
        .agg(el_class=("el_class", "first"), has_real_timstof=("has_real_timstof", "any"),
             has_negative=("has_negative", "any"), has_non_e180=("has_non_e180", "any"), dev=("is_dev_answer", "any"))
        .reset_index()
    )
    p14["h"] = [key_hash(f"{seed}:{p}") % 1_000_003 for p in p14["prefix14"].tolist()]
    val_set: set[str] = set()
    for cond, n_take in (
        ((p14["el_class"] == "CHO") & p14["has_non_e180"], n_val_cho),
        (p14["has_negative"] & p14["has_non_e180"], n_val_neg),
        (p14["has_real_timstof"], n_val_tims),
        ((p14["el_class"] == "CHNO") & p14["has_non_e180"], n_val_chno),
    ):
        cand = p14[cond & ~p14["dev"] & ~p14["prefix14"].isin(val_set)].sort_values("h", kind="stable")
        val_set.update(cand["prefix14"].iloc[:n_take].tolist())
    mols["split"] = np.where(mols["prefix14"].isin(val_set), "val", "train")
    # Both keys of a validation molecule (its key block and its `inchikey14` alias) are validation keys: a training
    # molecule that carries one of them under either key leaves the pack.
    is_val = (mols["split"] == "val").to_numpy()
    val_keys = set(mols.loc[is_val, "prefix14"]) | set(mols.loc[is_val, "inchikey14"])
    alias_hit = ~is_val & (mols["prefix14"].isin(val_keys) | mols["inchikey14"].isin(val_keys)).to_numpy()
    n_alias_dropped = int(alias_hit.sum())
    mols = mols[~alias_hit].reset_index(drop=True)

    keep_keys = set(mols["molecule_key"].astype(str).tolist())
    df_s = df[df["molecule_key"].astype(str).isin(keep_keys)]
    chosen: list[np.ndarray] = []
    for _, grp in df_s.groupby("molecule_key", sort=False):
        chosen.append(select_diverse_spectra_for_molecule(grp, max_spectra_per_mol, rng))
    rows_sel = np.unique(np.concatenate(chosen)) if chosen else np.zeros(0, np.int64)
    log(f"    real: reading {len(rows_sel):,} selected spectra of {len(mols):,} molecules")
    full = pq.read_table(
        COMBINED_PARQUET,
        columns=["molecule_key", "precursor_mz", "adduct", "instrument_class", "ingest_lib", "collision_energy_ev",
                 "ms2_mzs", "ms2_normalized_intensities"],
    ).take(pa.array(rows_sel, type=pa.int64()))
    key_el = dict(zip(mols["molecule_key"].astype(str), mols["el_class"].astype(str)))
    r_mk = full.column("molecule_key").to_pylist()
    r_pmz = full.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    r_add = full.column("adduct").to_pylist()
    r_inst = full.column("instrument_class").to_pylist()
    r_lib = full.column("ingest_lib").to_pylist()
    r_ev = full.column("collision_energy_ev").to_pylist()
    mz_col = full.column("ms2_mzs")
    it_col = full.column("ms2_normalized_intensities")
    recs: list[dict[str, Any]] = []
    mz_parts: list[np.ndarray] = []
    it_parts: list[np.ndarray] = []
    for i in range(full.num_rows):
        mz_t, it_t = top_peaks_sorted(
            mz_col[i].values.to_numpy(zero_copy_only=False) if mz_col[i].is_valid else np.zeros(0),
            it_col[i].values.to_numpy(zero_copy_only=False) if it_col[i].is_valid else np.zeros(0),
            N_PEAKS,
        )
        if len(mz_t) < 2:
            continue
        a = str(r_add[i])
        is_tims = str(r_inst[i]) == "timsTOF" and str(r_lib[i]) != "enveda-180"
        is_neg = a in NEG_ADDUCTS
        is_cho = key_el.get(str(r_mk[i])) == "CHO"
        w = (3.0 if is_cho else 1.0) * (3.0 if is_tims else 1.0) * (2.0 if is_neg else 1.0)
        recs.append({
            "molecule_key": str(r_mk[i]),
            "precursor_mz": float(r_pmz[i]),
            "adduct": a,
            "instrument": str(r_inst[i] or "unknown"),
            "energy_bits": pack_energy_bits(r_ev[i]),
            "is_simulated": False,
            "is_real_timstof": bool(is_tims),
            "is_negative": bool(is_neg),
            "sample_weight": float(min(w, 12.0)),
            "n_peaks": int(len(mz_t)),
        })
        mz_parts.append(mz_t)
        it_parts.append(it_t)
    spec = pd.DataFrame(recs)
    with_spec = set(spec["molecule_key"].tolist())
    mols = mols[mols["molecule_key"].astype(str).isin(with_spec)].reset_index(drop=True)
    mols["is_simulated"] = False
    mols["in_coconut"] = False
    arrays = {"mz": np.concatenate(mz_parts), "it": np.concatenate(it_parts)}
    stats = {
        "combined_rows": n_rows_in,
        "combined_rows_banned": n_banned_rows,
        "real_unsimulable_molecules": n_unsim,
        "real_charged_molecules_dropped": n_charged,
        "real_formula_without_key": n_no_key,
        "real_smiles_formula_differs_from_data_formula": n_formula_differs,
        "train_molecules_dropped_alias_of_validation_key": n_alias_dropped,
        "e180_only_molecules_total": int(len(e_only)),
        "e180_only_molecules_kept": int(len(e_keep)),
    }
    return mols, {"spec": spec, **arrays}, stats


# --------------------------------------------------------------------------------------------- simulated spectra


def build_sim_glacier_v1(
    banned: set[str],
    banned14: set[str],
    exclude14: set[str],
    *,
    processes: int,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    st = pq.read_table(GLACIER_STRUCTURES, columns=["molecule_key", "smiles", "exact_mass", "in_coconut"]).to_pandas()
    n_in = len(st)
    mk = st["molecule_key"].astype(str)
    is_banned = mk.isin(banned) | mk.str[:14].isin(banned14)
    is_real_or_val = mk.str[:14].isin(exclude14)
    st = st[~is_banned & ~is_real_or_val].copy()
    st["prefix14"] = st["molecule_key"].astype(str).str[:14]
    n_before_dedupe = len(st)
    st = st.drop_duplicates(subset=["prefix14"], keep="first").reset_index(drop=True)
    log(f"    sim: {n_in:,} structures; banned {int(is_banned.sum()):,}; overlapping real/val blocks "
        f"{int((is_real_or_val & ~is_banned).sum()):,}; 14-char duplicates {n_before_dedupe - len(st):,}; validating {len(st):,}")
    res = validate_structures_parallel(st["smiles"].astype(str).tolist(), processes)
    ok_idx = [i for i, r in enumerate(res) if r is not None and r[2] == 0]
    n_unsim = sum(1 for r in res if r is None)
    n_charged = sum(1 for r in res if r is not None and r[2] != 0)
    st = st.iloc[ok_idx].reset_index(drop=True)
    st["smiles"] = [res[i][0] for i in ok_idx]
    st["formula"] = [res[i][1] for i in ok_idx]
    st["el_class"] = st["formula"].map(element_class_of)
    fk, fk_ok = formula_keys(st["formula"].tolist())
    st = st[fk_ok].reset_index(drop=True)
    st["formula_key"] = fk
    key_mass = dict(zip(st["molecule_key"].astype(str), st["exact_mass"].astype(float)))
    parts = sorted(p.name for p in (GLACIER_SIM_DIR / GLACIER_V1_ENERGIES[0][0]).glob("part-*.parquet"))
    log(f"    sim: {len(st):,} neutral simulable structures (unsimulable {n_unsim:,}, charged {n_charged:,}); cleaning {len(parts)} parts x 3 energies")
    with get_context("spawn").Pool(max(1, processes), initializer=_sim_init, initargs=(key_mass,)) as pool:
        outs = pool.map(_glacier_v1_part_worker, parts, chunksize=1)
    keys = [k for o in outs for k in o["keys"]]
    spec = pd.DataFrame({
        "molecule_key": keys,
        "energy_ev": np.concatenate([o["ev"] for o in outs]),
        "n_peaks": np.concatenate([o["n"] for o in outs]),
    })
    spec["adduct"] = "[M+H]+"
    spec["instrument"] = "simulated_glacier_v1_QTOF"
    spec["precursor_mz"] = spec["molecule_key"].map(key_mass).astype(np.float64) + PROTON_MASS
    spec["energy_bits"] = [pack_energy_bits(float(e)) for e in spec["energy_ev"].tolist()]
    spec["is_simulated"] = True
    spec["is_real_timstof"] = False
    spec["is_negative"] = False
    spec["sample_weight"] = 1.0
    spec = spec.drop(columns=["energy_ev"])
    arrays = {"mz": np.concatenate([o["mz"] for o in outs]), "it": np.concatenate([o["it"] for o in outs])}
    with_spec = set(keys)
    st = st[st["molecule_key"].astype(str).isin(with_spec)].reset_index(drop=True)
    mols = pd.DataFrame({
        "molecule_key": st["molecule_key"].astype(str),
        "inchikey14": st["molecule_key"].astype(str).str[:14],
        "smiles": st["smiles"].astype(str),
        "formula": st["formula"].astype(str),
        "el_class": st["el_class"].astype(str),
        "has_non_e180": True,
        "has_real_timstof": False,
        "has_negative": False,
        "formula_key": st["formula_key"].astype(np.uint64),
        "prefix14": st["prefix14"].astype(str),
        "split": "train",
        "is_simulated": True,
        "in_coconut": st["in_coconut"].astype(bool),
    })
    stats = {
        "source": "glacier_v1",
        "source_files": [str(GLACIER_SIM_DIR / d) for d, _ in GLACIER_V1_ENERGIES],
        "structures_in": n_in,
        "banned": int(is_banned.sum()),
        "overlap_real_or_val_block": int((is_real_or_val & ~is_banned).sum()),
        "dup14": int(n_before_dedupe - len(res)),
        "unsimulable": n_unsim,
        "charged": n_charged,
        "spectra_dropped_empty": int(sum(o["dropped"] for o in outs)),
        "molecules": int(len(mols)),
        "spectra": int(len(spec)),
    }
    return mols, {"spec": spec, **arrays}, stats


def build_sim_factory(
    factory_dir: Path,
    banned: set[str],
    banned14: set[str],
    exclude14: set[str],
    *,
    processes: int,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Read the 814k simulation factory output (TRACK2_SCHEMA), if it is supplied."""
    mol_t = pq.read_table(factory_dir / "simulated_molecules.parquet", columns=["molecule_key", "smiles"]).to_pandas()
    n_in = len(mol_t)
    mk = mol_t["molecule_key"].astype(str)
    is_banned = mk.isin(banned) | mk.str[:14].isin(banned14)
    excl = mk.str[:14].isin(exclude14)
    mol_t = mol_t[~is_banned & ~excl].copy()
    mol_t["prefix14"] = mol_t["molecule_key"].astype(str).str[:14]
    mol_t = mol_t.drop_duplicates(subset=["prefix14"], keep="first").reset_index(drop=True)
    res = validate_structures_parallel(mol_t["smiles"].astype(str).tolist(), processes)
    ok_idx = [i for i, r in enumerate(res) if r is not None and r[2] == 0]
    mol_t = mol_t.iloc[ok_idx].reset_index(drop=True)
    mol_t["smiles"] = [res[i][0] for i in ok_idx]
    mol_t["formula"] = [res[i][1] for i in ok_idx]
    mol_t["el_class"] = mol_t["formula"].map(element_class_of)
    fk, fk_ok = formula_keys(mol_t["formula"].tolist())
    mol_t = mol_t[fk_ok].reset_index(drop=True)
    mol_t["formula_key"] = fk
    keep = set(mol_t["molecule_key"].astype(str))
    recs: list[pd.DataFrame] = []
    mz_parts: list[np.ndarray] = []
    it_parts: list[np.ndarray] = []
    for fname, adduct in FACTORY_FILES:
        pf = pq.ParquetFile(factory_dir / fname)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["molecule_key", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities", "variant"])
            keys = t.column("molecule_key").to_pylist()
            sel = [i for i, k in enumerate(keys) if k in keep]
            if not sel:
                continue
            pmz = t.column("precursor_mz").to_numpy(zero_copy_only=False)
            evs = t.column("collision_energy_ev").to_pylist()
            mz_c, it_c = t.column("ms2_mzs"), t.column("ms2_normalized_intensities")
            rows = []
            for i in sel:
                mz_t, it_t = top_peaks_sorted(mz_c[i].values.to_numpy(zero_copy_only=False), it_c[i].values.to_numpy(zero_copy_only=False), SIM_MAX_PEAKS)
                if len(mz_t) < 2:
                    continue
                rows.append((keys[i], float(pmz[i]), pack_energy_bits(evs[i]), len(mz_t)))
                mz_parts.append(mz_t)
                it_parts.append(it_t)
            if rows:
                d = pd.DataFrame(rows, columns=["molecule_key", "precursor_mz", "energy_bits", "n_peaks"])
                d["adduct"] = adduct
                recs.append(d)
    spec = pd.concat(recs, ignore_index=True)
    spec["instrument"] = "simulated_factory_timsTOF"
    spec["is_simulated"] = True
    spec["is_real_timstof"] = False
    spec["is_negative"] = spec["adduct"].isin(NEG_ADDUCTS)
    spec["sample_weight"] = 1.0
    with_spec = set(spec["molecule_key"].tolist())
    mol_t = mol_t[mol_t["molecule_key"].astype(str).isin(with_spec)].reset_index(drop=True)
    neg_keys = set(spec.loc[spec["is_negative"], "molecule_key"].tolist())
    mols = pd.DataFrame({
        "molecule_key": mol_t["molecule_key"].astype(str),
        "inchikey14": mol_t["molecule_key"].astype(str).str[:14],
        "smiles": mol_t["smiles"].astype(str),
        "formula": mol_t["formula"].astype(str),
        "el_class": mol_t["el_class"].astype(str),
        "has_non_e180": True,
        "has_real_timstof": False,
        "has_negative": mol_t["molecule_key"].astype(str).isin(neg_keys),
        "formula_key": mol_t["formula_key"].astype(np.uint64),
        "prefix14": mol_t["prefix14"].astype(str),
        "split": "train",
        "is_simulated": True,
        "in_coconut": False,
    })
    stats = {"source": "factory", "source_dir": str(factory_dir), "structures_in": n_in, "molecules": len(mols), "spectra": len(spec)}
    return mols, {"spec": spec, "mz": np.concatenate(mz_parts), "it": np.concatenate(it_parts)}, stats


# --------------------------------------------------------------------------------------------- isomer pools


def build_pools(
    all_mols: pd.DataFrame,
    banned: set[str],
    banned14: set[str],
    val_keys14: set[str],
    *,
    max_isomers_per_formula: int,
    processes: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Same-formula isomer pools (annotated first, then PubChem at random) and the unified structures table.

    `val_keys14` holds both keys of every validation molecule; no training pool holds a structure under one of them.
    A decoy is kept only when the formula of its own canonical SMILES has the pool's key. Every structure carries its
    `formula_key` (an answer's from its molecule row, a decoy's from its SMILES)."""
    idx = Index()
    fkeys = np.unique(all_mols["formula_key"].to_numpy(dtype=np.uint64))
    spans = idx.spans(fkeys)
    log(f"    pools: {len(fkeys):,} formulas; {int((spans[:, 1] > spans[:, 0]).sum()):,} present in the isomer index")
    raw: dict[str, str] = {}
    raw_fk: dict[str, int] = {}
    fk_keys: dict[int, list[str]] = {}
    tbl = idx.table
    for fk, (a, b) in zip(fkeys.tolist(), spans.tolist()):
        if b <= a:
            continue
        rows = tbl.slice(a, b - a)
        keys = rows.column("key").to_pylist()
        smis = rows.column("smiles").to_pylist()
        bio = rows.column("biological").to_pylist()
        coco = rows.column("in_coconut").to_pylist()
        chg = rows.column("charge").to_pylist()
        lab = rows.column("labelled").to_pylist()
        ann: list[tuple[str, str]] = []
        pub: list[tuple[str, str]] = []
        seen14: set[str] = set()
        for k, s, bi, co, c, lb in zip(keys, smis, bio, coco, chg, lab):
            if not k or not s or int(c or 0) != 0 or bool(lb):
                continue
            k = str(k)
            k14 = k[:14]
            if k in banned or k14 in banned14 or k14 in seen14:
                continue
            seen14.add(k14)
            (ann if (bool(bi) or bool(co)) else pub).append((k, str(s)))
        picked = ann[:max_isomers_per_formula]
        rem = max_isomers_per_formula - len(picked)
        if rem > 0 and pub:
            if len(pub) > rem:
                sel = np.sort(rng.choice(len(pub), size=rem, replace=False))
                picked.extend(pub[int(i)] for i in sel)
            else:
                picked.extend(pub)
        if picked:
            fk_keys[int(fk)] = [k for k, _ in picked]
            for k, s in picked:
                if k not in raw:
                    raw[k] = s
                    raw_fk[k] = int(fk)
    known = dict(zip(all_mols["molecule_key"].astype(str), all_mols["smiles"].astype(str)))
    known_fk: dict[str, int] = {k: int(v) for k, v in zip(all_mols["molecule_key"].astype(str),
                                                          all_mols["formula_key"].to_numpy(dtype=np.uint64).tolist())}
    need = [k for k in raw if k not in known]
    log(f"    pools: validating {len(need):,} index decoy structures")
    res = validate_structures_parallel([raw[k] for k in need], processes)
    n_decoy_bad = 0
    n_decoy_charged = 0
    n_decoy_formula_mismatch = 0
    good_need: list[str] = []
    good_formula: list[str] = []
    for k, r in zip(need, res):
        if r is None:
            n_decoy_bad += 1
            continue
        if r[2] != 0:
            n_decoy_charged += 1
            continue
        good_need.append(k)
        good_formula.append(r[1])
        known[k] = r[0]
    dk, dk_ok = formula_keys(good_formula)
    dk_full = np.zeros(len(good_need), dtype=np.uint64)
    dk_full[dk_ok] = dk
    for k, ok_k, key in zip(good_need, dk_ok.tolist(), dk_full.tolist()):
        if not ok_k or int(key) != raw_fk[k]:
            n_decoy_formula_mismatch += 1
            known.pop(k, None)
            continue
        known_fk[k] = int(key)
    struct_keys = sorted(known)
    sid_of = {k: i for i, k in enumerate(struct_keys)}
    structs = pd.DataFrame({"struct_id": np.arange(len(struct_keys), dtype=np.int64), "molecule_key": struct_keys,
                            "smiles": [known[k] for k in struct_keys]})
    structs["formula_key"] = np.array([known_fk[k] for k in struct_keys], dtype=np.uint64)
    p_fk: list[int] = []
    p_tr: list[list[int]] = []
    p_va: list[list[int]] = []
    for fk, keys in sorted(fk_keys.items()):
        members = [k for k in keys if k in sid_of and known_fk.get(k) == int(fk)]
        tr = [sid_of[k] for k in members if k[:14] not in val_keys14]
        va = [sid_of[k] for k in members]
        if tr or va:
            p_fk.append(int(fk))
            p_tr.append(tr)
            p_va.append(va)
    # built from a uint64 array, never through a float column
    pools = pd.DataFrame({"formula_key": np.array(p_fk, dtype=np.uint64), "train_struct_ids": p_tr, "val_struct_ids": p_va})
    stats = {"formulas": int(len(fkeys)), "pools": int(len(pools)), "decoys_unsimulable": n_decoy_bad,
             "decoys_charged": n_decoy_charged, "decoys_smiles_formula_not_pool_formula": n_decoy_formula_mismatch,
             "structures": int(len(structs)), "max_isomers_per_formula": int(max_isomers_per_formula)}
    return structs, pools, stats


def check_formula_consistency(all_mols: pd.DataFrame, structs: pd.DataFrame, pools: pd.DataFrame) -> dict[str, int]:
    """Fails unless every molecule's key decodes to its formula, every structure of every pool has the pool's key,
    and every molecule's own structure has the molecule's key."""
    n_mols = assert_formula_keys(all_mols["formula"].astype(str).tolist(), all_mols["formula_key"].to_numpy(), "molecules")
    s_fk = structs["formula_key"].to_numpy()
    if s_fk.dtype != np.uint64:
        raise TypeError(f"structures.formula_key is {s_fk.dtype}")
    m_sid = all_mols["struct_id"].to_numpy(dtype=np.int64)
    bad_answer = int((s_fk[m_sid] != all_mols["formula_key"].to_numpy(dtype=np.uint64)).sum())
    if bad_answer:
        raise RuntimeError(f"{bad_answer} molecules: their structure's formula key differs from theirs")
    p_fk = pools["formula_key"].to_numpy()
    if p_fk.dtype != np.uint64:
        raise TypeError(f"isomer_pools.formula_key is {p_fk.dtype}")
    n_members = 0
    for fk, tr, va in zip(p_fk.tolist(), pools["train_struct_ids"], pools["val_struct_ids"]):
        ids = np.asarray(list(tr) + list(va), dtype=np.int64)
        n_members += len(ids)
        if len(ids) and (s_fk[ids] != np.uint64(fk)).any():
            raise RuntimeError(f"pool {fk}: a member's formula key differs from the pool's")
    mol_fk = all_mols["formula_key"].to_numpy(dtype=np.uint64)
    has_pool = np.isin(mol_fk, p_fk)
    return {"molecules_checked": n_mols, "pool_members_checked": int(n_members),
            "molecules_with_a_pool": int(has_pool.sum()), "molecules_without_a_pool": int((~has_pool).sum()),
            "other_class_molecules_with_a_pool": int((has_pool & (all_mols["el_class"].astype(str) == "other").to_numpy()).sum())}


# --------------------------------------------------------------------------------------------- dev04 eval pack


def build_dev04_eval_pack(out_dir: Path) -> dict[str, Any]:
    """Shortlisted rows of the four development datasets and their raw query spectra (no CASMI)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = pq.read_table(
        DEV04_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist"],
    ).to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    sl = base[base["in_shortlist"].astype(bool)].drop(columns=["in_shortlist"]).reset_index(drop=True)
    sl["mol_uid"] = sl["dataset"].astype(str) + "::" + sl["molecule_id"].astype(str)
    uids = sorted(sl["mol_uid"].unique().tolist())
    uid_idx = {u: i for i, u in enumerate(uids)}
    sl["eval_mol_idx"] = sl["mol_uid"].map(uid_idx).astype(np.int64)
    parts = []
    for ds in DEV_DATASETS:
        mols = sorted(sl.loc[sl["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        if not mols:
            continue
        sp = read_spectra(DC._spectra_parquet_for(ds), mols, ranker_columns=True)
        off = np.asarray(sp["off"], dtype=np.int64)
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float64)
        n = len(sp["mol"])
        parts.append(pd.DataFrame({
            "eval_mol_idx": [uid_idx[f"{ds}::{mols[int(m)]}"] for m in sp["mol"]],
            "dataset": ds,
            "precursor_mz": [float(x) for x in sp["precursor"]],
            "adduct": [str(a) for a in sp["adduct"]],
            "instrument": [None if x is None else str(x) for x in sp["instrument"]],
            "energies": [None if e is None else [float(v) for v in (e if isinstance(e, (list, tuple, np.ndarray)) else [e])] for e in sp["energies"]],
            "mz": [mz[off[i]:off[i + 1]].tolist() for i in range(n)],
            "it": [it[off[i]:off[i + 1]].tolist() for i in range(n)],
        }))
    spec = pd.concat(parts, ignore_index=True)
    spec = spec.sort_values(["eval_mol_idx"], kind="stable").reset_index(drop=True)
    sl_out = sl[["dataset", "molecule_id", "key", "orig_row", "eval_mol_idx", "smiles", "formula_key"]]
    pq.write_table(pa.Table.from_pandas(sl_out, preserve_index=False), out_dir / "shortlist.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(spec, preserve_index=False), out_dir / "spectra.parquet", compression="zstd")
    meta = {
        "datasets": list(DEV_DATASETS),
        "n_shortlist_rows": int(len(sl_out)),
        "n_eval_molecules": int(len(uids)),
        "n_unique_smiles": int(sl_out["smiles"].nunique()),
        "n_spectra": int(len(spec)),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out_dir.glob("*.parquet"))},
        "base_candidates_sha256": sha256_file(DEV04_CUBE / "base_candidates.parquet"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"    dev04_eval_pack: {meta['n_shortlist_rows']:,} rows, {meta['n_unique_smiles']:,} unique SMILES, {meta['n_spectra']:,} spectra")
    return meta


# --------------------------------------------------------------------------------------------- main build


def build_pack(args: argparse.Namespace) -> dict[str, Any]:
    # imported here: the module imports torch, which the spawned workers of this script do not need
    from pipeline.isomer_rank.flare_cross_stoich import EVALUATION_SCOPE

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    log("1/7 banned keys (no CASMI file is read)")
    banned, banned14, ban_stats, dev = build_strict_banned_set()
    log(f"    banned {len(banned):,} keys ({len(banned14):,} 14-character blocks); development answer blocks "
        f"{len(dev['all14']):,}, outside the cube and not banned {len(dev['outside14']):,}")

    log("2/7 real molecules and spectra from combined.parquet")
    real_mols, real, real_stats = build_real(
        banned, banned14,
        max_spectra_per_mol=args.max_spectra_per_mol, max_e180_mols=args.max_e180_mols,
        n_val_cho=args.n_val_cho, n_val_neg=args.n_val_neg, n_val_tims=args.n_val_tims, n_val_chno=args.n_val_chno,
        processes=args.processes, rng=rng, seed=args.seed, dev_all14=dev["all14"],
    )
    is_val_real = real_mols["split"] == "val"
    val_keys14 = set(real_mols.loc[is_val_real, "prefix14"].astype(str)) | set(real_mols.loc[is_val_real, "inchikey14"].astype(str))
    real_keys14 = set(real_mols["prefix14"].astype(str)) | set(real_mols["inchikey14"].astype(str))
    log(f"    real: {len(real_mols):,} molecules ({int(is_val_real.sum()):,} validation), {len(real['spec']):,} spectra")

    log(f"3/7 simulated spectra ({args.sim_source})")
    if args.sim_source == "factory":
        if args.sim_factory_dir is None or not (args.sim_factory_dir / "simulated_molecules.parquet").is_file():
            raise FileNotFoundError("--sim-source factory needs --sim-factory-dir holding the simulation factory's four parquets")
        sim_mols, sim, sim_stats = build_sim_factory(args.sim_factory_dir, banned, banned14, real_keys14, processes=args.processes)
    else:
        sim_mols, sim, sim_stats = build_sim_glacier_v1(banned, banned14, real_keys14, processes=args.processes)
    log(f"    sim: {len(sim_mols):,} molecules, {len(sim['spec']):,} spectra")

    cols = ["molecule_key", "inchikey14", "smiles", "formula", "formula_key", "el_class", "has_real_timstof",
            "has_negative", "split", "is_simulated", "in_coconut", "prefix14"]
    all_mols = pd.concat([real_mols[cols], sim_mols[cols]], ignore_index=True)
    if all_mols["formula_key"].dtype != np.uint64:
        raise TypeError(f"molecules.formula_key became {all_mols['formula_key'].dtype}")
    if all_mols["molecule_key"].duplicated().any():
        raise RuntimeError("duplicate molecule_key across real and simulated molecules")
    all_mols["mol_id"] = np.arange(len(all_mols), dtype=np.int64)
    all_mols["is_dev_answer"] = (all_mols["prefix14"].isin(dev["all14"]) | all_mols["inchikey14"].isin(dev["all14"])).to_numpy()
    mol_id_of = dict(zip(all_mols["molecule_key"].astype(str), all_mols["mol_id"]))

    log("4/7 same-formula isomer pools")
    structs, pools, pool_stats = build_pools(
        all_mols, banned, banned14, val_keys14,
        max_isomers_per_formula=args.max_isomers_per_formula, processes=args.processes, rng=rng,
    )
    sid_of = dict(zip(structs["molecule_key"].astype(str), structs["struct_id"]))
    all_mols["struct_id"] = all_mols["molecule_key"].map(sid_of).astype(np.int64)
    formula_checks = check_formula_consistency(all_mols, structs, pools)
    log(f"    formula keys: {formula_checks}")

    log("5/7 flat spectra arrays")
    spec = pd.concat([real["spec"], sim["spec"]], ignore_index=True)
    orphan = ~spec["molecule_key"].isin(mol_id_of)
    if orphan.any():
        raise RuntimeError(f"{int(orphan.sum())} spectra belong to no molecule of the pack")
    spec["mol_id"] = spec["molecule_key"].map(mol_id_of).astype(np.int64)
    n_peaks = spec["n_peaks"].to_numpy(dtype=np.int64)
    off = np.zeros(len(spec) + 1, dtype=np.int64)
    np.cumsum(n_peaks, out=off[1:])
    spec["off"] = off[:-1]
    peaks_mz = np.concatenate([real["mz"], sim["mz"]]).astype(np.float32)
    peaks_it = np.concatenate([real["it"], sim["it"]]).astype(np.float32)
    if len(peaks_mz) != int(off[-1]) or len(peaks_it) != int(off[-1]):
        raise RuntimeError(f"peak array length {len(peaks_mz)} != offsets total {int(off[-1])}")
    spec["spec_id"] = np.arange(len(spec), dtype=np.int64)

    # Validation panel: one spectrum per validation molecule + up to 31 same-formula decoys; no development answer,
    # as the answer or as a decoy
    s_key14 = structs["molecule_key"].astype(str).str[:14]
    struct_is_dev = s_key14.isin(dev["all14"]).to_numpy()
    pool_val = dict(zip(pools["formula_key"].to_numpy(dtype=np.uint64).tolist(), pools["val_struct_ids"].tolist()))
    val_mols = all_mols[all_mols["split"] == "val"]
    first_spec = spec[spec["mol_id"].isin(set(val_mols["mol_id"]))].groupby("mol_id", sort=True).first()
    vp_rows = []
    n_val_dev_answers = int(val_mols["is_dev_answer"].sum())
    n_val_dev_decoys_removed = 0
    for _, m in val_mols.iterrows():
        mid = int(m["mol_id"])
        if mid not in first_spec.index or bool(m["is_dev_answer"]):
            continue
        s = first_spec.loc[mid]
        pos = int(m["struct_id"])
        negs_all = [int(x) for x in pool_val.get(int(m["formula_key"]), []) if int(x) != pos]
        negs = [x for x in negs_all if not struct_is_dev[x]]
        n_val_dev_decoys_removed += len(negs_all) - len(negs)
        negs = negs[:31]
        if len(negs) < 3:
            continue
        vp_rows.append({"mol_id": mid, "molecule_key": str(m["molecule_key"]), "spec_id": int(s["spec_id"]),
                        "pos_struct_id": pos, "neg_struct_ids": negs, "el_class": str(m["el_class"]),
                        "is_real_timstof": bool(s["is_real_timstof"]), "is_negative": bool(s["is_negative"])})
    val_panel = pd.DataFrame(vp_rows)
    if n_val_dev_answers:
        raise RuntimeError(f"{n_val_dev_answers} validation molecules are development answers")

    log("6/7 zero-leakage assertions")
    leak = {
        "molecules": assert_zero_leakage("molecules", all_mols["molecule_key"].astype(str).tolist(), banned, banned14,
                                         ik14s=all_mols["inchikey14"].fillna("").astype(str).tolist()),
        "spectra": assert_zero_leakage("spectra", spec["molecule_key"].astype(str).tolist(), banned, banned14),
        "structures": assert_zero_leakage("structures", structs["molecule_key"].astype(str).tolist(), banned, banned14),
        "val_panel": assert_zero_leakage("val_panel", val_panel["molecule_key"].astype(str).tolist(), banned, banned14),
    }
    cube14 = {k[:14] for k in dev["banned"]}
    dev_hits = {
        "molecules": int((all_mols["prefix14"].isin(cube14) | all_mols["inchikey14"].isin(cube14)).sum()),
        "structures": int(s_key14.isin(cube14).sum()),
    }
    if any(dev_hits.values()):
        raise RuntimeError(f"a banned development answer (cube or unseen, metric_key or plain_ik14) is in the pack: {dev_hits}")
    is_tr = (all_mols["split"] == "train").to_numpy()
    train_keys = set(all_mols.loc[is_tr, "prefix14"]) | set(all_mols.loc[is_tr, "inchikey14"])
    val_keys = set(all_mols.loc[~is_tr, "prefix14"]) | set(all_mols.loc[~is_tr, "inchikey14"])
    if train_keys & val_keys:
        raise RuntimeError(f"train/validation overlap by prefix14 or inchikey14: {len(train_keys & val_keys)}")
    if val_keys != val_keys14:
        raise RuntimeError("validation keys of the pools differ from the validation molecules' keys")
    sid_val = {int(s) for s in all_mols.loc[~is_tr, "struct_id"]}
    train_pool_val_hits = int(sum(1 for lst in pools["train_struct_ids"] for s in lst if int(s) in sid_val))
    train_pool_val_key_hits = int(sum(1 for lst in pools["train_struct_ids"] for s in lst if s_key14.iat[int(s)] in val_keys))
    if train_pool_val_hits or train_pool_val_key_hits:
        raise RuntimeError(f"validation structures inside training pools: {train_pool_val_hits} by id, {train_pool_val_key_hits} by key")
    vp_dev = 0
    if len(val_panel):
        vp_dev = int(val_panel["molecule_key"].astype(str).str[:14].isin(dev["all14"]).sum())
        vp_dev += int(sum(1 for lst in val_panel["neg_struct_ids"] for x in lst if struct_is_dev[int(x)]))
    if vp_dev:
        raise RuntimeError(f"the validation panel holds {vp_dev} development answers")
    frozen_slice = {ln.strip() for ln in (FROZEN_DIR / "final_slice_t1.txt").read_text().splitlines() if ln.strip()}

    # Development answers outside the cube that are trained on (the repository's practice): counted and listed
    outside = dev["outside14"]
    m_out = (all_mols["prefix14"].isin(outside) | all_mols["inchikey14"].isin(outside)).to_numpy()
    if (m_out & ~is_tr).any():
        raise RuntimeError("a development answer outside the cube is a validation molecule")
    out_mol_ids = set(all_mols.loc[m_out, "mol_id"].tolist())
    spec_out_mask = spec["mol_id"].isin(out_mol_ids).to_numpy()
    pool_member_ids = {int(x) for lst in pools["train_struct_ids"] for x in lst}
    pool_out = [sid for sid in pool_member_ids if s_key14.iat[sid] in outside]
    dev_rows = []
    blocks_m = all_mols.loc[m_out, ["prefix14", "inchikey14", "mol_id", "is_simulated"]]
    blk_of_mol = {int(r.mol_id): (r.prefix14 if r.prefix14 in outside else r.inchikey14) for r in blocks_m.itertuples()}
    n_spec_by_mol = spec.loc[spec_out_mask].groupby("mol_id").size().to_dict()
    per_block: dict[str, dict[str, int]] = {}
    for mid, blk in blk_of_mol.items():
        d = per_block.setdefault(blk, {"molecules": 0, "spectra": 0, "pool_structures": 0})
        d["molecules"] += 1
        d["spectra"] += int(n_spec_by_mol.get(mid, 0))
    for sid in pool_out:
        d = per_block.setdefault(s_key14.iat[sid], {"molecules": 0, "spectra": 0, "pool_structures": 0})
        d["pool_structures"] += 1
    for blk in sorted(per_block):
        dev_rows.append({"key14": blk, "datasets": ",".join(dev["datasets_of14"].get(blk, [])), **per_block[blk]})
    dev_list = pd.DataFrame(dev_rows, columns=["key14", "datasets", "molecules", "spectra", "pool_structures"])
    by_ds: dict[str, int] = {}
    for blk in per_block:
        for ds in dev["datasets_of14"].get(blk, []):
            by_ds[ds] = by_ds.get(ds, 0) + 1
    dev_outside = {
        "description": "development answers outside the dev04 cube (any fold) that are in the training pack",
        "key_blocks": int(len(per_block)),
        "key_blocks_by_dataset": dict(sorted(by_ds.items())),
        "molecules": int(m_out.sum()),
        "molecules_real": int((m_out & ~all_mols["is_simulated"].to_numpy(dtype=bool)).sum()),
        "molecules_simulated": int((m_out & all_mols["is_simulated"].to_numpy(dtype=bool)).sum()),
        "spectra": int(spec_out_mask.sum()),
        "pool_structures": int(len(pool_out)),
        "in_validation_panel": 0,
        "list_file": "dev_answers_trained_on.tsv",
    }
    log(f"    development answers outside the cube, trained on: {dev_outside}")

    log("7/7 writing the pack")
    (out_dir / "banned_keys.txt").write_text("\n".join(sorted(banned)) + "\n")
    dev_list.to_csv(out_dir / "dev_answers_trained_on.tsv", sep="\t", index=False)
    pq.write_table(pa.Table.from_pandas(all_mols, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    meta_cols = ["spec_id", "mol_id", "molecule_key", "precursor_mz", "adduct", "instrument", "energy_bits",
                 "is_simulated", "is_real_timstof", "is_negative", "sample_weight", "off", "n_peaks"]
    spec_out = spec[meta_cols].copy()
    spec_out["precursor_mz"] = spec_out["precursor_mz"].astype(np.float64)
    spec_out["sample_weight"] = spec_out["sample_weight"].astype(np.float32)
    spec_out["n_peaks"] = spec_out["n_peaks"].astype(np.int32)
    pq.write_table(pa.Table.from_pandas(spec_out, preserve_index=False), out_dir / "spectra_meta.parquet", compression="zstd")
    np.save(out_dir / "peaks_mz.npy", peaks_mz)
    np.save(out_dir / "peaks_int.npy", peaks_it.astype(np.float16))  # relative intensities in [0, 1]: half the upload
    pq.write_table(pa.Table.from_pandas(structs, preserve_index=False), out_dir / "structures.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(pools, preserve_index=False), out_dir / "isomer_pools.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(val_panel, preserve_index=False), out_dir / "val_panel.parquet", compression="zstd")
    # read back: the written formula keys are still exact
    for name, col in (("molecules.parquet", "formula_key"), ("structures.parquet", "formula_key"), ("isomer_pools.parquet", "formula_key")):
        t = pq.read_table(out_dir / name, columns=[col]).column(col)
        if str(t.type) != "uint64":
            raise TypeError(f"{name}: {col} was written as {t.type}")
    back = pq.read_table(out_dir / "molecules.parquet", columns=["formula", "formula_key"]).to_pandas()
    assert_formula_keys(back["formula"].tolist(), back["formula_key"].to_numpy(), "molecules.parquet as written")

    tr = all_mols["split"] == "train"
    is_sim_spec = spec["is_simulated"].to_numpy(dtype=bool)
    el_spec = spec["mol_id"].map(dict(zip(all_mols["mol_id"], all_mols["el_class"])))
    files = {p.name: {"bytes": int(p.stat().st_size), "sha256": sha256_file(p)} for p in sorted(out_dir.iterdir())
             if p.is_file() and p.name not in ("leakage_audit.json", ".lock")}
    audit: dict[str, Any] = {
        "schema": PACK_SCHEMA,
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 1),
        "casmi_files_read": 0,
        "casmi_keys_banned_via": "identity_registry.parquet dataset membership (no CASMI spectrum or answer file opened)",
        "strip_stereo": False,
        "seed": int(args.seed),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "evaluation_scope": EVALUATION_SCOPE,
        "banned": ban_stats,
        "final_slice_t1_lines": len(frozen_slice),
        "leakage_hits": {
            "banned_keys_in_molecules_full_key14_ik14": 0, "banned_keys_in_spectra": 0, "banned_keys_in_structures": 0,
            "banned_keys_in_val_panel": 0,
            "banned_dev_answer_blocks_in_molecules": dev_hits["molecules"],
            "banned_dev_answer_blocks_in_structures": dev_hits["structures"],
            "train_val_overlap_prefix14_or_inchikey14": 0,
            "val_structures_in_train_pools": train_pool_val_hits + train_pool_val_key_hits,
            "dev_answers_in_validation_panel": vp_dev,
        },
        "dev_answers_outside_cube_trained_on": dev_outside,
        "validation_panel_dev_decoys_removed": int(n_val_dev_decoys_removed),
        "formula_checks": formula_checks,
        "leakage_checked": leak,
        "real": real_stats,
        "simulated": sim_stats,
        "pools": pool_stats,
        "counts": {
            "train_real_molecules": int((tr & ~all_mols["is_simulated"]).sum()),
            "train_sim_molecules": int((tr & all_mols["is_simulated"]).sum()),
            "train_cho_molecules": int((tr & (all_mols["el_class"] == "CHO")).sum()),
            "train_real_cho_molecules": int((tr & ~all_mols["is_simulated"] & (all_mols["el_class"] == "CHO")).sum()),
            "train_sim_cho_molecules": int((tr & all_mols["is_simulated"] & (all_mols["el_class"] == "CHO")).sum()),
            "train_other_class_molecules": int((tr & (all_mols["el_class"] == "other")).sum()),
            "val_molecules": int((~tr).sum()),
            "val_panel": int(len(val_panel)),
            "val_panel_cho": int((val_panel["el_class"] == "CHO").sum()) if len(val_panel) else 0,
            "val_panel_chno": int((val_panel["el_class"] == "CHNO").sum()) if len(val_panel) else 0,
            "val_panel_other": int((val_panel["el_class"] == "other").sum()) if len(val_panel) else 0,
            "val_panel_negative": int(val_panel["is_negative"].sum()) if len(val_panel) else 0,
            "val_panel_real_timstof": int(val_panel["is_real_timstof"].sum()) if len(val_panel) else 0,
            "real_spectra": int((~is_sim_spec).sum()),
            "sim_spectra": int(is_sim_spec.sum()),
            "real_cho_spectra": int(((~is_sim_spec) & (el_spec == "CHO").to_numpy()).sum()),
            "sim_cho_spectra": int((is_sim_spec & (el_spec == "CHO").to_numpy()).sum()),
            "real_timstof_spectra": int(spec["is_real_timstof"].sum()),
            "negative_spectra": int(spec["is_negative"].sum()),
            "total_peaks": int(off[-1]),
            "structures": int(len(structs)),
            "pools": int(len(pools)),
        },
        "pack_bytes": int(sum(v["bytes"] for v in files.values())),
        "files": files,
    }
    if args.dev04_out is not None:
        log("dev04 eval pack (four development datasets, no CASMI)")
        audit["dev04_eval_pack"] = build_dev04_eval_pack(args.dev04_out)
    (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if args.audit_out is not None:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(json.dumps(audit, indent=2) + "\n")
        # the list of the development answers trained on goes beside the committed audit
        shutil.copyfile(out_dir / "dev_answers_trained_on.tsv", args.audit_out.parent / "dev_answers_trained_on.tsv")
    log(f"DONE in {audit['elapsed_seconds']:.0f} s: {audit['counts']}")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--dev04-out", type=Path, default=OUT_DEV04_DEFAULT)
    ap.add_argument("--audit-out", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--sim-source", choices=("glacier_v1", "factory"), default="glacier_v1")
    ap.add_argument("--sim-factory-dir", type=Path, default=None)
    ap.add_argument("--max-spectra-per-mol", type=int, default=6)
    ap.add_argument("--max-e180-mols", type=int, default=12_000)
    ap.add_argument("--max-isomers-per-formula", type=int, default=24)
    ap.add_argument("--n-val-cho", type=int, default=400)
    ap.add_argument("--n-val-neg", type=int, default=250)
    ap.add_argument("--n-val-tims", type=int, default=200)
    ap.add_argument("--n-val-chno", type=int, default=200)
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    if str(args.out.resolve()).startswith(str((MAIN / "build").resolve())) and MAIN.resolve() != ROOT.resolve():
        raise RuntimeError(f"refusing to write into the main checkout's build/: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    with lock(args.out):
        build_pack(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
