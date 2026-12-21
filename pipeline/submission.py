"""A competition submission from a spectra file: the pipeline (pipeline/run.py), then submission.csv.

  .venv/bin/python -I pipeline/submission.py --spectra data/competition/test.parquet --out build/submission \\
        [--profile wave_d | --weights NAME] [--index build/formula_to_isomer/index] \\
        [--reference build/isomer_rank/reference | --no-library] [--top N] [--ranker CHECKPOINT] \\
        [--processes N] [--shuffle-seed N] [--probe first-only | --probe tail-shuffle|window-26-50|... --shuffle-seed N]

Writes <out>/submission.csv (molecule_id, smiles: up to 25 guesses joined by ";", best first) beside the spectra
step's and the four stages' directories. The input is always raw (--spectra-state raw) and precursors are read to
four decimals (--precision-decimals 4). All stack options and `--profile <name>` presets come from `pipeline/config.py`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402

MAX_GUESSES = 25
FALLBACK = "CCO"  # the sample submission's guess
FALLBACK_KEY = "LFQSCWFLJHTTHZ"  # its competition key (ethanol); pipeline/tests/test_isomer_rank.py checks it
PRECISION_DECIMALS = 4  # the competition's files
SPECTRA_STATE = "raw"  # the competition's files are raw spectra: cleaned once, first, by the spectra step

# Probes of the board, not rankings (`--probe`). Each writes exactly MAX_GUESSES guesses per molecule, so the list has
# the shape of a scored submission. Two keep every molecule's first guess at place 1:
#   first-only    the first guess, then PROBE_FILLERS: the score is the share of molecules whose first guess is right;
#   tail-shuffle  the first guess, then the other guesses (padded to 24 with PROBE_FILLERS) in a seeded random order:
#                 an answer among places 2 to 25 lands on each of those places equally often, so
#                 (score - first-only's score) / TAIL_SHUFFLE_MEAN is the share of molecules with the answer there.
# The window probes write none of the 25 guesses of a scored submission:
#   window-A-B    the ranked candidates at places A to B (PROBE_WINDOWS; padded to 25 with PROBE_FILLERS) in a seeded
#                 random order: score / SHUFFLE_MEAN is the share of molecules with the answer at places A to B.
PROBE_WINDOWS = {"window-26-50": (26, 50), "window-51-75": (51, 75), "window-76-100": (76, 100)}  # within the ranking stage's KEEP
PROBE_SUBSETS = ("bottom-40-spectral", "heavy-half")
PROBE_CLASS_ADDITIVE = (
    "generated-at-place",
    "generated-only",
    "unannotated-db-at-place",
    "non-promoted-at-place",
    "c3-generated-pool-only",
)
PROBE_RERANK = (
    "zero-prior-rerank",
    "preshortlist-rescues-only",
)
NO_SEED_PROBES = ("first-only", *PROBE_SUBSETS, *PROBE_CLASS_ADDITIVE, *PROBE_RERANK)
PROBES = ("first-only", "tail-shuffle", *PROBE_WINDOWS, *PROBE_SUBSETS, *PROBE_CLASS_ADDITIVE, *PROBE_RERANK)
_DB_SOURCES = frozenset({"index", "library", "known", "db"})
GENERATED_POOL_FILE = "c3_generated_pool.parquet"  # pipeline/c3_placer/live_stage.py writes it beside ranked.parquet
GENERATED_POOL_COLUMNS = ("molecule_id", "key", "smiles", "source", "p_live", "sp_neural", "is_novel")
BOTTOM_SPECTRAL_FRACTION = 0.40
TAIL_SHUFFLE_MEAN = sum(1.0 / k for k in range(2, MAX_GUESSES + 1)) / (MAX_GUESSES - 1)  # 0.11733: the mean of 1/k, k = 2..25
SHUFFLE_MEAN = sum(1.0 / k for k in range(1, MAX_GUESSES + 1)) / MAX_GUESSES  # 0.15264: the mean of 1/k, k = 1..25
# 25 structures no test molecule can be (16 to 88 Da; the test's molecules are 157 Da and heavier), each RDKit's
# canonical SMILES with its competition key; none is FALLBACK. pipeline/tests/test_probe_first_guess.py checks the keys.
# first-only and tail-shuffle take the first 24; a window probe takes all 25 for a molecule with no candidate there.
PROBE_FILLERS = (
    ("C", "VNWKTOKETHGBQD"), ("CC", "OTMSDBZUPAUEDD"), ("CCC", "ATUOYWHBWRKTHZ"), ("CCCC", "IJDNQMDRQITEOD"),
    ("CCCCC", "OFBQJSOFQDEBGM"), ("CCCCCC", "VLKZOEOYAKHREP"), ("CC(C)C", "NNPPMTNAJDCUHE"), ("CCC(C)C", "QWTDNUCVQCZILF"),
    ("CC(C)(C)C", "CRSOQBOWXPBRES"), ("CO", "OKKJLVBELUTLKV"), ("CCCO", "BDERNNFJNOPAEC"), ("CCCCO", "LRHPLDYGYMQRHN"),
    ("CC(C)O", "KFZMGEQAYNKOFK"), ("CN", "BAVYZALUXZFZLV"), ("CCN", "QUSNBJAOOMFDIB"), ("CCCN", "WGYKZJWCGVVSQN"),
    ("CCCCN", "HQABUPZFAYXKJW"), ("CC(C)N", "JJWLVOIRVHMVIS"), ("COC", "LCGLNKUTAGEVQW"), ("CCOC", "XOBKSJJDNFUZPF"),
    ("CCOCC", "RTZKZFJDLAIYFH"), ("C=C", "VGGSQFUCUMXWEO"), ("C=CC", "QQONPFPTGQHPMA"), ("C=CCC", "VXNZUUAINFGPBY"),
    ("CCCCCO", "AMQJEAYHLZJPGS"),
)


def shuffled(molecule_id: str, items: list, seed: int) -> list:
    """`items` in a random order fixed by `seed` and the molecule's id (the same permutation for lists of one length)."""
    order = np.random.default_rng([int(seed), zlib.crc32(molecule_id.encode())]).permutation(len(items))
    return [items[i] for i in order]


def check_probe(probe: str | None, shuffle_seed: int | None) -> None:
    """Raise unless `probe` is None or one of PROBES with the seed it needs: tail-shuffle and the window probes take
    `shuffle_seed`; first-only and subset probes take none (without a probe, `shuffle_seed` alone is the old probe)."""
    if probe is None:
        return
    if probe not in PROBES:
        raise ValueError(f"probe {probe!r}: one of {', '.join(PROBES)}")
    if probe not in NO_SEED_PROBES and shuffle_seed is None:
        raise ValueError(f"probe {probe} needs a shuffle seed (--shuffle-seed N)")
    if probe in NO_SEED_PROBES and shuffle_seed is not None:
        raise ValueError(f"probe {probe} takes no shuffle seed")


def _pad_with_fillers(smiles: list, keys: list, n: int = MAX_GUESSES) -> tuple[list, list]:
    """Keep `smiles`/`keys` (up to `n`) in order and pad any remaining places to `n` with distinct PROBE_FILLERS."""
    pairs = list(zip(smiles, keys))[:n]
    held_smiles, held_keys = {s for s, _ in pairs}, {k for _, k in pairs}
    fill = [(s, k) for s, k in PROBE_FILLERS if s not in held_smiles and k not in held_keys]
    out = (pairs + fill)[:n]
    return [s for s, _ in out], [k for _, k in out]


def _place_at_exact_ranks(kept_by_rank: dict[int, tuple[str, str]], n: int = MAX_GUESSES) -> tuple[list, list]:
    """Keep each `(smiles, key)` at its exact 1-based rank `r in 1..n` and fill every other slot with distinct PROBE_FILLERS."""
    held_smiles = {s for s, _ in kept_by_rank.values()}
    held_keys = {k for _, k in kept_by_rank.values()}
    fill_iter = iter((s, k) for s, k in PROBE_FILLERS if s not in held_smiles and k not in held_keys)
    out: list[tuple[str, str]] = []
    for r in range(1, n + 1):
        if r in kept_by_rank:
            out.append(kept_by_rank[r])
        else:
            out.append(next(fill_iter))
    return [s for s, _ in out], [k for _, k in out]


def _row_is_generated(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of generated (non-database) rows in a ranked table.

    Uses explicit `is_generated` when present; otherwise treats any non-null, non-empty `source` outside
    `_DB_SOURCES` (`index`, `library`, `known`, `db`) as generated (matching `deep_reach_stage.py` / `fusion.py`).
    """
    if "is_generated" in df.columns:
        return df["is_generated"].fillna(False).astype(bool).to_numpy()
    if "source" in df.columns:
        src = df["source"]
        return np.array(
            [bool(pd.notna(v) and str(v).strip() and str(v).strip().lower() not in _DB_SOURCES) for v in src],
            dtype=bool,
        )
    return np.zeros(len(df), dtype=bool)


def _row_is_promoted(df: pd.DataFrame) -> np.ndarray:
    """Boolean mask of library-promoted rows (`promoted == True`) in a ranked table."""
    if "promoted" in df.columns:
        return df["promoted"].fillna(False).astype(bool).to_numpy()
    return np.zeros(len(df), dtype=bool)


def _row_is_annotated(
    df: pd.DataFrame,
    ranked_dir: Path | None = None,
    candidates_dir: Path | None = None,
) -> np.ndarray:
    """Boolean mask of annotated (non-PubChem-only) rows in a ranked table.

    Resolution order:
      1. Explicit `pubchem_only` column on `df` (`~pubchem_only`).
      2. Explicit `is_annotated` or `annotated` column on `df`.
      3. Any `pipeline.isomer_rank.score.ANNOTATION_FLAGS` columns present on `df` (logical OR).
      4. Join `(molecule_id, key)` against `candidates_dir/candidates.parquet` (default
         `ranked_dir.parent / "formula_to_isomer" / "candidates.parquet"`) using `ANNOTATION_FLAGS`.
    """
    from pipeline.isomer_rank import score as rank_score

    if len(df) == 0:
        return np.zeros(0, dtype=bool)
    if "pubchem_only" in df.columns:
        return ~df["pubchem_only"].fillna(False).astype(bool).to_numpy()
    for col_name in ("is_annotated", "annotated"):
        if col_name in df.columns:
            return df[col_name].fillna(False).astype(bool).to_numpy()
    present_flags = [f for f in rank_score.ANNOTATION_FLAGS if f in df.columns]
    if present_flags:
        ann = np.zeros(len(df), dtype=bool)
        for f in present_flags:
            ann |= df[f].fillna(False).astype(bool).to_numpy()
        return ann

    if ranked_dir is None and candidates_dir is None:
        raise FileNotFoundError(
            "probe unannotated-db-at-place needs annotation columns in ranked.parquet or a candidates_dir"
        )
    cdir = Path(candidates_dir) if candidates_dir is not None else Path(ranked_dir).parent / "formula_to_isomer"
    cand_path = cdir / "candidates.parquet"
    if not cand_path.exists():
        raise FileNotFoundError(
            f"probe unannotated-db-at-place needs annotation columns in ranked.parquet or {cand_path}"
        )
    cand_schema = pq.read_schema(cand_path).names
    cand_flags = [f for f in rank_score.ANNOTATION_FLAGS if f in cand_schema]
    if not cand_flags:
        raise ValueError(f"{cand_path} has none of ANNOTATION_FLAGS needed by probe unannotated-db-at-place")
    mols_needed = sorted(set(df["molecule_id"].astype(str).tolist()))
    ct = pq.read_table(
        cand_path,
        columns=["molecule_id", "key", *cand_flags],
        filters=[("molecule_id", "in", mols_needed)] if mols_needed else None,
    ).to_pandas()
    if len(ct) == 0:
        return np.ones(len(df), dtype=bool)
    ct_ann = np.zeros(len(ct), dtype=bool)
    for f in cand_flags:
        ct_ann |= ct[f].fillna(False).astype(bool).to_numpy()
    ann_map = dict(zip(zip(ct["molecule_id"].astype(str), ct["key"].astype(str)), ct_ann.tolist()))
    return np.array(
        [bool(ann_map.get((str(m), str(k)), True)) for m, k in zip(df["molecule_id"], df["key"])],
        dtype=bool,
    )


def _generated_pool_probe(df_ranked: pd.DataFrame, molecules: list[str], ranked_dir: Path | None
                          ) -> tuple[list[tuple[list, list]], dict]:
    """`c3-generated-pool-only`: every molecule's whole C3 placer generated pool (the sidecar
    `c3_generated_pool.parquet`; promotion and the placer's admission threshold ignored), best first by
    `(-p_live, -sp_neural, key)` (non-finite last), one row per key, up to MAX_GUESSES, padded with PROBE_FILLERS.
    Raises FileNotFoundError without the sidecar and ValueError on a non-novel, database-source or known-key row."""
    path = Path(ranked_dir) / GENERATED_POOL_FILE if ranked_dir is not None else None
    if path is None or not path.is_file():
        raise FileNotFoundError(f"c3-generated-pool-only needs {GENERATED_POOL_FILE} beside ranked.parquet "
                                f"(written only when the C3 placer runs): {path}")
    pool = pq.read_table(path).to_pandas()
    missing = [c for c in GENERATED_POOL_COLUMNS if c not in pool.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = [i for i, (nov, src) in enumerate(zip(pool["is_novel"], pool["source"]))
           if not (pd.notna(nov) and bool(nov)) or str(src).strip().lower() in _DB_SOURCES]
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows not novel or from a database source (first row {bad[0]})")
    known: dict[str, set[str]] = {}
    rk = df_ranked.loc[~_row_is_generated(df_ranked)]
    for mid, key in zip(rk["molecule_id"].astype(str), rk["key"].astype(str)):
        known.setdefault(mid, set()).add(key)
    by_mol: dict[str, list[tuple[float, float, str, str]]] = {}
    for mid, key, smi, p, sp in zip(pool["molecule_id"].astype(str), pool["key"].astype(str),
                                    pool["smiles"].astype(str), pool["p_live"].to_numpy(np.float64),
                                    pool["sp_neural"].to_numpy(np.float64)):
        by_mol.setdefault(mid, []).append((-float(p) if np.isfinite(p) else float("inf"),
                                           -float(sp) if np.isfinite(sp) else float("inf"), key, smi))
    for mid, items in by_mol.items():
        leak = {k for _, _, k, _ in items} & known.get(mid, set())
        if leak:
            raise ValueError(f"{path}: molecule {mid}: {len(leak)} generated keys are known database rows: {sorted(leak)[:3]}")
    promoted_r1 = set()
    if "promoted" in df_ranked.columns:
        r1 = df_ranked[(df_ranked["rank"] == 1) & _row_is_promoted(df_ranked)]
        promoted_r1 = set(r1["molecule_id"].astype(str))
    rows_out: list[tuple[list, list]] = []
    n_gen = []
    for m in molecules:
        seen: set[str] = set()
        gs: list[str] = []
        gk: list[str] = []
        for _, _, k, s in sorted(by_mol.get(str(m), []), key=lambda x: (x[0], x[1], x[2])):
            if k in seen:
                continue
            seen.add(k)
            gs.append(s)
            gk.append(k)
            if len(gk) >= MAX_GUESSES:
                break
        n_gen.append(len(gk))
        rows_out.append(_pad_with_fillers(gs, gk, MAX_GUESSES))
    stats = {"n_mols_with_gen": int(sum(1 for x in n_gen if x)),
             "mean_gen_per_mol": float(np.mean(n_gen)) if n_gen else 0.0, "total_gen_slots": int(sum(n_gen)),
             "promoted_r1_with_gen": int(sum(1 for m, x in zip(molecules, n_gen) if x and str(m) in promoted_r1)),
             "n_molecules": len(molecules)}
    return rows_out, stats


def apply_class_probe(
    df_ranked: pd.DataFrame,
    molecules: list[str],
    probe: str,
    *,
    ranked_dir: Path | None = None,
    candidates_dir: Path | None = None,
) -> pd.DataFrame:
    """Apply one of the deterministic `PROBE_CLASS_ADDITIVE` probes to a ranked DataFrame.

    Every output row has exactly `MAX_GUESSES` (25) unique valid SMILES and unique `competition_key`s,
    filling all excluded slots with distinct `< 90 Da` `PROBE_FILLERS`:
      - `generated-at-place`: keep `is_generated == True` rows at their exact emitted rank `r in 1..25`.
      - `generated-only`: keep only `is_generated == True` rows sorted by `(-specialist_prob, -score, key)`
        at Ranks `1..k` (falling back to `(-score, key)` when `specialist_prob` is absent), padded to 25.
      - `unannotated-db-at-place`: keep only `is_generated == False & !promoted & PubChem-only` rows at
        their exact emitted rank `r in 1..25`.
      - `non-promoted-at-place`: blank molecules whose Rank 1 has `promoted == True` with 25 fillers,
        keeping `!promoted` molecules unchanged at their exact emitted ranks (padded to 25 if shorter).
      - `c3-generated-pool-only`: the C3 placer's whole generated pool from `ranked_dir/c3_generated_pool.parquet`
        (`_generated_pool_probe`), best first by `(-p_live, -sp_neural, key)`, padded to 25.
    """
    if probe not in PROBE_CLASS_ADDITIVE:
        raise ValueError(f"not a class-additive probe: {probe!r}")

    if probe == "c3-generated-pool-only":
        rows_out, st = _generated_pool_probe(df_ranked, molecules, ranked_dir)
        info = (f"{st['n_mols_with_gen']}/{st['n_molecules']} molecules with C3 generated-pool candidates "
                f"({st['total_gen_slots']} slots total, mean {st['mean_gen_per_mol']:.2f} per molecule; "
                f"{st['promoted_r1_with_gen']} promoted-Rank-1 molecules emit their pool)")
    elif probe == "generated-only":
        r = df_ranked
        is_gen = _row_is_generated(r)
        rg = r.loc[is_gen]
        has_sp = "specialist_prob" in rg.columns
        has_sc = "score" in rg.columns
        by_mol: dict[str, list[tuple[float, float, str, str]]] = {}
        if len(rg):
            mids = rg["molecule_id"].astype(str).tolist()
            keys_col = rg["key"].astype(str).tolist()
            smis_col = rg["smiles"].astype(str).tolist()
            sp_vals = rg["specialist_prob"].to_numpy(dtype=np.float64) if has_sp else np.zeros(len(rg), dtype=np.float64)
            sc_vals = rg["score"].to_numpy(dtype=np.float64) if has_sc else np.full(len(rg), float("-inf"), dtype=np.float64)
            for mid, key, smi, spv, scv in zip(mids, keys_col, smis_col, sp_vals, sc_vals):
                sp_sort = -float(spv) if np.isfinite(spv) else float("inf")
                sc_sort = -float(scv) if np.isfinite(scv) else float("inf")
                by_mol.setdefault(mid, []).append((sp_sort, sc_sort, key, smi))
        rows_out: list[tuple[list, list]] = []
        n_mols_with_gen = 0
        total_gen_slots = 0
        for m in molecules:
            items = by_mol.get(m, [])
            if items:
                items.sort(key=lambda x: (x[0], x[1], x[2]))
                seen_k: set[str] = set()
                gen_s: list[str] = []
                gen_k: list[str] = []
                for _, _, k, s in items:
                    if k in seen_k:
                        continue
                    seen_k.add(k)
                    gen_s.append(s)
                    gen_k.append(k)
                    if len(gen_k) >= MAX_GUESSES:
                        break
                n_mols_with_gen += 1
                total_gen_slots += len(gen_k)
                rows_out.append(_pad_with_fillers(gen_s, gen_k, MAX_GUESSES))
            else:
                rows_out.append(_pad_with_fillers([], [], MAX_GUESSES))
        info = f"{n_mols_with_gen}/{len(molecules)} molecules with generated candidates ({total_gen_slots} slots total)"
    else:
        r = df_ranked[df_ranked["rank"].between(1, MAX_GUESSES)]
        if probe == "generated-at-place":
            keep_mask = _row_is_generated(r)
            rk = r.loc[keep_mask]
            by_mol_rank: dict[str, dict[int, tuple[str, str]]] = {}
            for mid, rnk, smi, key in zip(rk["molecule_id"], rk["rank"], rk["smiles"], rk["key"]):
                by_mol_rank.setdefault(str(mid), {})[int(rnk)] = (str(smi), str(key))
            rows_out = [_place_at_exact_ranks(by_mol_rank.get(m, {}), MAX_GUESSES) for m in molecules]
            n_kept_mols = sum(1 for m in molecules if by_mol_rank.get(m))
            n_kept_slots = sum(len(by_mol_rank.get(m, {})) for m in molecules)
            info = f"{n_kept_mols}/{len(molecules)} molecules with generated slots ({n_kept_slots} kept at exact rank)"
        elif probe == "unannotated-db-at-place":
            is_gen = _row_is_generated(r)
            is_prom = _row_is_promoted(r)
            is_ann = _row_is_annotated(r, ranked_dir=ranked_dir, candidates_dir=candidates_dir)
            keep_mask = (~is_gen) & (~is_prom) & (~is_ann)
            rk = r.loc[keep_mask]
            by_mol_rank = {}
            for mid, rnk, smi, key in zip(rk["molecule_id"], rk["rank"], rk["smiles"], rk["key"]):
                by_mol_rank.setdefault(str(mid), {})[int(rnk)] = (str(smi), str(key))
            rows_out = [_place_at_exact_ranks(by_mol_rank.get(m, {}), MAX_GUESSES) for m in molecules]
            n_kept_mols = sum(1 for m in molecules if by_mol_rank.get(m))
            n_kept_slots = sum(len(by_mol_rank.get(m, {})) for m in molecules)
            info = f"{n_kept_mols}/{len(molecules)} molecules with unannotated DB slots ({n_kept_slots} kept at exact rank)"
        else:  # non-promoted-at-place
            is_prom = _row_is_promoted(r)
            promoted_mols = set(r.loc[(r["rank"] == 1) & is_prom, "molecule_id"].astype(str).tolist())
            by_mol_rank = {}
            for mid, rnk, smi, key in zip(r["molecule_id"], r["rank"], r["smiles"], r["key"]):
                mstr = str(mid)
                if mstr not in promoted_mols:
                    by_mol_rank.setdefault(mstr, {})[int(rnk)] = (str(smi), str(key))
            rows_out = [
                _pad_with_fillers([], [], MAX_GUESSES) if m in promoted_mols
                else _place_at_exact_ranks(by_mol_rank.get(m, {}), MAX_GUESSES)
                for m in molecules
            ]
            n_blanked = sum(1 for m in molecules if m in promoted_mols)
            info = f"blanked {n_blanked}/{len(molecules)} promoted-Rank-1 molecules; kept {len(molecules) - n_blanked} non-promoted molecules"

    df = pd.DataFrame({
        "molecule_id": molecules,
        "smiles": [";".join(s) for s, _ in rows_out],
        "keys": [list(k) for _, k in rows_out],
    })
    df.attrs["probe_class_info"] = info
    return df


def apply_rerank_probe(
    df_ranked: pd.DataFrame,
    molecules: list[str],
    probe: str,
    *,
    ranked_dir: Path | None = None,
    base_shortlist_keys_path: Path | None = None,
) -> pd.DataFrame:
    """Apply one of the two zero-noise rerank/rescue probes (`PROBE_RERANK`) to a ranked DataFrame.

    Every output row has exactly `MAX_GUESSES` (25) unique valid SMILES and unique `competition_key`s,
    padded with distinct `< 90 Da` `PROBE_FILLERS`:
      - `zero-prior-rerank`: exclude generated rows, compute exact `z_sp = score - prior` (non-finite -> `-inf`),
        keep `promoted == True` rows pinned first in emitted `rank` order, followed by `!promoted` DB rows
        sorted strictly by `(-z_sp, rank, key)`, deduplicated by `key`, top 25, padded with fillers.
      - `preshortlist-rescues-only`: load `base_shortlist_keys.parquet` (`S_base`; raises `FileNotFoundError`
        if missing), drop every `(molecule_id, key)` in `S_base` and all generated rows, rank remaining
        net-new candidates `R_new = S_zero_prior \\ S_base` strictly by `(-z_sp, rank, key)` (finite `z_sp`),
        deduplicated by `key`, top 25, padded with fillers; asserts zero overlap with `S_base`.
    """
    if probe not in PROBE_RERANK:
        raise ValueError(f"not a rerank probe: {probe!r}")

    if probe == "zero-prior-rerank":
        # Track baseline Rank 1 per molecule before filtering/reranking
        r1 = df_ranked[df_ranked["rank"] == 1]
        base_r1_map = dict(zip(r1["molecule_id"].astype(str), r1["key"].astype(str)))

        is_gen = _row_is_generated(df_ranked)
        rdb = df_ranked.loc[~is_gen]
        is_prom = _row_is_promoted(rdb)
        sc = rdb["score"].to_numpy(dtype=np.float64)
        pr = rdb["prior"].to_numpy(dtype=np.float64)
        z_sp = sc - pr
        z_sp = np.where(np.isfinite(z_sp), z_sp, float("-inf"))

        prom_by_mol: dict[str, list[tuple[int, str, str]]] = {}
        db_by_mol: dict[str, list[tuple[float, int, str, str]]] = {}
        if len(rdb):
            mids = rdb["molecule_id"].astype(str).tolist()
            rnks = rdb["rank"].to_numpy(dtype=np.int64).tolist()
            keys_col = rdb["key"].astype(str).tolist()
            smis_col = rdb["smiles"].astype(str).tolist()
            for mid, rnk, key, smi, prm, zv in zip(mids, rnks, keys_col, smis_col, is_prom.tolist(), z_sp.tolist()):
                if prm:
                    prom_by_mol.setdefault(mid, []).append((rnk, key, smi))
                else:
                    db_by_mol.setdefault(mid, []).append((-float(zv), rnk, key, smi))

        rows_out: list[tuple[list, list]] = []
        n_changed_r1 = 0
        n_promoted_r1 = 0
        for m in molecules:
            p_items = prom_by_mol.get(m, [])
            if p_items:
                p_items.sort(key=lambda x: (x[0], x[1]))
            d_items = db_by_mol.get(m, [])
            if d_items:
                d_items.sort(key=lambda x: (x[0], x[1], x[2]))
            seen_k: set[str] = set()
            out_s: list[str] = []
            out_k: list[str] = []
            r1_is_prom = False
            for _, k, s in p_items:
                if k in seen_k:
                    continue
                seen_k.add(k)
                if not out_k:
                    r1_is_prom = True
                out_s.append(s)
                out_k.append(k)
                if len(out_k) >= MAX_GUESSES:
                    break
            if len(out_k) < MAX_GUESSES:
                for _, _, k, s in d_items:
                    if k in seen_k:
                        continue
                    seen_k.add(k)
                    out_s.append(s)
                    out_k.append(k)
                    if len(out_k) >= MAX_GUESSES:
                        break
            if r1_is_prom:
                n_promoted_r1 += 1
            if m in base_r1_map and (not out_k or out_k[0] != base_r1_map[m]):
                n_changed_r1 += 1
            rows_out.append(_pad_with_fillers(out_s, out_k, MAX_GUESSES))
        info = f"{n_changed_r1}/{len(molecules)} changed Rank 1 vs baseline; {n_promoted_r1}/{len(molecules)} stayed promoted at Rank 1"
    else:  # preshortlist-rescues-only
        base_path = (
            Path(base_shortlist_keys_path)
            if base_shortlist_keys_path is not None
            else (Path(ranked_dir) / "base_shortlist_keys.parquet" if ranked_dir is not None else None)
        )
        if base_path is None or not base_path.is_file():
            raise FileNotFoundError(
                f"probe preshortlist-rescues-only requires base_shortlist_keys.parquet ({base_path}); "
                "run isomer_rank with shortlist_zero_prior_probe=True"
            )
        bt = pq.read_table(base_path, columns=["molecule_id", "key"]).to_pandas()
        base_by_mol: dict[str, set[str]] = {}
        for mid, key in zip(bt["molecule_id"].astype(str), bt["key"].astype(str)):
            base_by_mol.setdefault(mid, set()).add(key)

        is_gen = _row_is_generated(df_ranked)
        rdb = df_ranked.loc[~is_gen]
        sc = rdb["score"].to_numpy(dtype=np.float64)
        pr = rdb["prior"].to_numpy(dtype=np.float64)
        z_sp = sc - pr
        fin_mask = np.isfinite(z_sp)
        rdb = rdb.loc[fin_mask]
        z_sp = z_sp[fin_mask]

        cand_by_mol: dict[str, list[tuple[float, int, str, str]]] = {}
        if len(rdb):
            mids = rdb["molecule_id"].astype(str).tolist()
            rnks = rdb["rank"].to_numpy(dtype=np.int64).tolist()
            keys_col = rdb["key"].astype(str).tolist()
            smis_col = rdb["smiles"].astype(str).tolist()
            for mid, rnk, key, smi, zv in zip(mids, rnks, keys_col, smis_col, z_sp.tolist()):
                if key in base_by_mol.get(mid, ()):
                    continue
                cand_by_mol.setdefault(mid, []).append((-float(zv), rnk, key, smi))

        rows_out = []
        r_new_counts: list[int] = []
        n_with_r_new = 0
        for m in molecules:
            items = cand_by_mol.get(m, [])
            if items:
                items.sort(key=lambda x: (x[0], x[1], x[2]))
            seen_k = set()
            out_s = []
            out_k = []
            for _, _, k, s in items:
                if k in seen_k:
                    continue
                seen_k.add(k)
                out_s.append(s)
                out_k.append(k)
            n_r_new = len(out_k)
            r_new_counts.append(n_r_new)
            if n_r_new > 0:
                n_with_r_new += 1
            kept_s = out_s[:MAX_GUESSES]
            kept_k = out_k[:MAX_GUESSES]
            overlap = set(kept_k) & base_by_mol.get(m, set())
            assert len(overlap) == 0, f"preshortlist-rescues-only overlap with S_base on {m}: {sorted(overlap)[:3]}"
            rows_out.append(_pad_with_fillers(kept_s, kept_k, MAX_GUESSES))
        mean_r_new = float(np.mean(r_new_counts)) if r_new_counts else 0.0
        info = f"mean |R_new|={mean_r_new:.2f}; {n_with_r_new}/{len(molecules)} molecules with |R_new| > 0; 0 overlap with S_base"

    df = pd.DataFrame({
        "molecule_id": molecules,
        "smiles": [";".join(s) for s, _ in rows_out],
        "keys": [list(k) for _, k in rows_out],
    })
    df.attrs["probe_class_info"] = info
    return df


def _subset_selection(
    ranked_dir: Path,
    molecules: list[str],
    probe: str,
    formula_dir: Path | None = None,
) -> tuple[set[str], str]:
    """Select the subset of molecules that keep their real guesses under a subset probe (`PROBE_SUBSETS`).

    - `bottom-40-spectral`: bottom `round(0.40 * N)` molecules by zero-prior spectral+formula score
      `max(score - prior)` across ranked candidates (`-inf` for molecules with no finite candidate).
    - `heavy-half`: heaviest `N // 2` molecules by `consensus_mass` from `formula/molecules.parquet`
      (falling back to median `precursor_mz` from `spectra/spectra.parquet` if non-finite, else `-inf`).
    """
    n_mol = len(molecules)
    if probe == "bottom-40-spectral":
        rs = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "score", "prior"]).to_pandas()
        sp = rs["score"].to_numpy(dtype=np.float64) - rs["prior"].to_numpy(dtype=np.float64)
        rs = rs.assign(_sp=sp)
        fin = rs[np.isfinite(rs["_sp"])]
        q_map = fin.groupby("molecule_id", sort=False)["_sp"].max().to_dict() if len(fin) else {}
        vals = {m: float(q_map[m]) if m in q_map else float("-inf") for m in molecules}
        order = sorted(molecules, key=lambda m: (vals[m], m))
        k_keep = int(round(BOTTOM_SPECTRAL_FRACTION * n_mol))
        keep = set(order[:k_keep])
        kept_v = [vals[m] for m in order[:k_keep]]
        rest_v = [vals[m] for m in order[k_keep:]]
        n_inf = sum(not np.isfinite(v) for v in kept_v)
        info = (
            f"bottom {k_keep}/{n_mol} molecules by max(score-prior) "
            f"(kept range [{kept_v[0]:.2f}, {kept_v[-1]:.2f}], {n_inf} fallback; "
            f"filled range [{rest_v[0]:.2f}, {rest_v[-1]:.2f}])"
            if kept_v and rest_v
            else f"bottom {k_keep}/{n_mol} molecules by max(score-prior)"
        )
        return keep, info
    if probe == "heavy-half":
        fdir = Path(formula_dir) if formula_dir is not None else ranked_dir.parent / "formula"
        fm_path = fdir / "molecules.parquet"
        if not fm_path.exists():
            raise FileNotFoundError(f"probe heavy-half needs {fm_path} (consensus_mass per molecule)")
        fm = pq.read_table(fm_path, columns=["molecule_id", "consensus_mass"]).to_pandas()
        m_map = {
            str(mid): float(cm)
            for mid, cm in zip(fm["molecule_id"], fm["consensus_mass"])
            if pd.notna(cm) and np.isfinite(float(cm))
        }
        missing = [m for m in molecules if m not in m_map]
        if missing:
            sp_path = ranked_dir.parent / "spectra" / "spectra.parquet"
            if sp_path.exists():
                sp_df = pq.read_table(sp_path, columns=["molecule_id", "precursor_mz"]).to_pandas()
                med_mz = sp_df.groupby("molecule_id", sort=False)["precursor_mz"].median().to_dict()
                for m in missing:
                    v = med_mz.get(m)
                    if v is not None and pd.notna(v) and np.isfinite(float(v)):
                        m_map[m] = float(v)
        vals = {m: float(m_map[m]) if m in m_map else float("-inf") for m in molecules}
        order = sorted(molecules, key=lambda m: (-vals[m], m))
        k_keep = n_mol // 2
        keep = set(order[:k_keep])
        kept_v = [vals[m] for m in order[:k_keep]]
        rest_v = [vals[m] for m in order[k_keep:]]
        info = (
            f"heaviest {k_keep}/{n_mol} molecules by consensus_mass "
            f"(kept range [{kept_v[-1]:.2f}, {kept_v[0]:.2f}] Da; "
            f"filled range [{rest_v[-1]:.2f}, {rest_v[0]:.2f}] Da)"
            if kept_v and rest_v
            else f"heaviest {k_keep}/{n_mol} molecules by consensus_mass"
        )
        return keep, info
    raise ValueError(f"not a subset probe: {probe!r}")


def probed(molecule_id: str, smiles: list, keys: list, probe: str, seed: int | None) -> tuple[list, list]:
    """One molecule's guesses and keys under `probe` (PROBES), MAX_GUESSES of them. first-only and tail-shuffle keep
    the first of `smiles` at place 1: first-only takes the other 24 from PROBE_FILLERS; tail-shuffle takes the
    molecule's other guesses, pads them with PROBE_FILLERS and puts them in a random order fixed by `seed` and the
    molecule's id. A window probe keeps no place: `smiles` are the candidates of its window, padded with PROBE_FILLERS
    and all 25 put in that random order. A filler whose SMILES or key the molecule already holds is passed over."""
    pairs = list(zip(smiles, keys))
    if probe in PROBE_WINDOWS:
        first, rest = [], pairs[:MAX_GUESSES]
    else:
        first, rest = pairs[:1], (pairs[1:MAX_GUESSES] if probe == "tail-shuffle" else [])
    held_smiles, held_keys = {s for s, _ in first + rest}, {k for _, k in first + rest}
    fill = [(s, k) for s, k in PROBE_FILLERS if s not in held_smiles and k not in held_keys]
    tail = (rest + fill)[: MAX_GUESSES - len(first)]
    if probe != "first-only":
        tail = shuffled(molecule_id, tail, seed)
    out = first + tail
    return [s for s, _ in out], [k for _, k in out]


def guesses(
    ranked_dir,
    n: int = MAX_GUESSES,
    shuffle_seed: int | None = None,
    probe: str | None = None,
    *,
    formula_dir=None,
    candidates_dir=None,
) -> pd.DataFrame:
    """One row per molecule of the ranking stage's output (molecule_id, smiles, keys): its first `n` ranked candidates
    joined by ";" with their keys as a list, or FALLBACK when it has none. `shuffle_seed` alone puts every molecule's
    guesses in a seeded random order; `probe` (PROBES) keeps the first guess and replaces or shuffles the rest, writes
    a window of places, keeps real guesses for a deterministic subset of molecules, or applies a rank-preserving
    class-additive probe (`PROBE_CLASS_ADDITIVE`)."""
    check_probe(probe, shuffle_seed)
    window = PROBE_WINDOWS.get(probe)
    is_subset = probe in PROBE_SUBSETS
    is_class = probe in PROBE_CLASS_ADDITIVE
    is_rerank = probe in PROBE_RERANK
    if (window is not None or is_subset or is_class or is_rerank) and n != MAX_GUESSES:
        raise ValueError(f"probe {probe} writes {MAX_GUESSES} guesses, not {n}")
    lo, hi = window or (1, n)
    ranked_dir = Path(ranked_dir)
    molecules = pq.read_table(ranked_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist()
    if is_rerank:
        avail_cols = set(pq.read_schema(ranked_dir / "ranked.parquet").names)
        want_cols = ["molecule_id", "rank", "key", "smiles", "score", "prior"]
        for opt_col in ("is_generated", "source", "promoted"):
            if opt_col in avail_cols and opt_col not in want_cols:
                want_cols.append(opt_col)
        r_rr = pq.read_table(ranked_dir / "ranked.parquet", columns=want_cols).to_pandas()
        return apply_rerank_probe(r_rr, molecules, probe, ranked_dir=ranked_dir)
    if is_class:
        from pipeline.isomer_rank import score as rank_score

        avail_cols = set(pq.read_schema(ranked_dir / "ranked.parquet").names)
        want_cols = ["molecule_id", "rank", "key", "smiles"]
        for opt_col in (
            "is_generated",
            "source",
            "promoted",
            "specialist_prob",
            "score",
            "pubchem_only",
            "is_annotated",
            "annotated",
            *rank_score.ANNOTATION_FLAGS,
        ):
            if opt_col in avail_cols and opt_col not in want_cols:
                want_cols.append(opt_col)
        r_cls = pq.read_table(ranked_dir / "ranked.parquet", columns=want_cols).to_pandas()
        return apply_class_probe(
            r_cls,
            molecules,
            probe,
            ranked_dir=ranked_dir,
            candidates_dir=candidates_dir,
        )
    r = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles"]).to_pandas()
    r = r[r["rank"].between(lo, hi)]
    by = r.groupby("molecule_id", sort=False)
    smiles, keys = by.smiles.agg(list), by.key.agg(list)
    if shuffle_seed is not None and probe is None:
        smiles = pd.Series({m: shuffled(m, v, shuffle_seed) for m, v in smiles.items()}, dtype=object)
        keys = pd.Series({m: shuffled(m, v, shuffle_seed) for m, v in keys.items()}, dtype=object)
    if is_subset:
        keep_set, subset_info = _subset_selection(ranked_dir, molecules, probe, formula_dir=formula_dir)
        rows = [
            _pad_with_fillers(smiles[m], keys[m], MAX_GUESSES) if (m in keep_set and m in smiles.index)
            else _pad_with_fillers([], [], MAX_GUESSES)
            for m in molecules
        ]
        df = pd.DataFrame({
            "molecule_id": molecules,
            "smiles": [";".join(s) for s, _ in rows],
            "keys": [list(k) for _, k in rows],
        })
        df.attrs["probe_subset_info"] = subset_info
        return df
    none = ([], []) if window is not None else ([FALLBACK], [FALLBACK_KEY])  # no candidate at these places
    rows = [(smiles[m], keys[m]) if m in smiles.index else none for m in molecules]
    if probe is not None:
        rows = [probed(m, s, k, probe, shuffle_seed) for m, (s, k) in zip(molecules, rows)]
    return pd.DataFrame({
        "molecule_id": molecules,
        "smiles": [";".join(s) for s, _ in rows],
        "keys": [list(k) for _, k in rows],
    })


def check(submission: pd.DataFrame, spectra, parse: bool | None = None) -> None:
    """Raise unless the submission has exactly one row per molecule of the spectra file, each a non-empty cell of 1 to
    MAX_GUESSES distinct guesses without whitespace; with a `keys` column, each row's keys distinct and one per guess;
    with RDKit importable (and `parse` not False), every guess parsing."""
    want = set(pq.read_table(spectra, columns=["molecule_id"]).column("molecule_id").to_pylist())
    if len(submission) != len(want) or set(submission.molecule_id) != want or submission.molecule_id.duplicated().any():
        raise ValueError(f"the submission has {len(submission)} rows for the spectra file's {len(want)} molecules")
    cells = submission.smiles
    if not cells.map(lambda x: isinstance(x, str) and len(x) > 0).all():
        raise ValueError("a row has an empty or missing cell")
    if cells.str.contains(r"\s", regex=True).any():
        raise ValueError("a guess holds whitespace")
    parts = cells.str.split(";")
    if parts.map(lambda p: any(len(x) == 0 for x in p)).any():
        raise ValueError("a row has an empty guess (two ';' in a row, or one at an end)")
    n = parts.map(len)
    if not n.between(1, MAX_GUESSES).all():
        raise ValueError(f"a row has no guess or more than {MAX_GUESSES}")
    if parts.map(lambda p: len(set(p)) != len(p)).any():
        raise ValueError("a row repeats a SMILES")
    if "keys" in submission.columns:
        k = submission["keys"]
        if (k.map(len) != n).any():
            raise ValueError("a row's keys do not match its guesses one for one (a guess holding a ';'?)")
        if k.map(lambda x: len(set(x)) != len(x) or any(not isinstance(y, str) or not y for y in x)).any():
            raise ValueError("a row repeats a competition key, or a guess has none")
    if parse is False:
        return
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return
    RDLogger.DisableLog("rdApp.*")
    bad = [s for p in parts for s in p if Chem.MolFromSmiles(s) is None]
    if bad:
        raise ValueError(f"{len(bad)} guesses do not parse in RDKit (e.g. {bad[:3]})")


def write(submission: pd.DataFrame, path) -> Path:
    path = Path(path)
    submission[["molecule_id", "smiles"]].to_csv(path, index=False)
    return path


def run(
    spectra,
    out,
    index=INDEX_DIR,
    top: int | None = None,
    processes: int | None = None,
    log=print,
    reference=REFERENCE_DIR,
    weights=None,
    ranker=None,
    parse_guesses: bool | None = None,
    shuffle_seed: int | None = None,
    structures=None,
    simulations=None,
    glacier=None,
    simulation_cache=None,
    q: float | None = None,
    annotated_first: bool = False,
    embedding_library=None,
    obtainable=None,
    np_scores=None,
    index_np_score=None,
    *,
    profile: str | Path | CFG.PipelineConfig | None = None,
    probe: str | None = None,
    **options,
) -> Path:
    """The pipeline over `spectra` into `out`, then `out`/submission.csv; returns its path.

    All opt-in stack options from `pipeline/config.py` are accepted via `profile=` or explicit keyword arguments.
    `probe` (PROBES) changes only the order and the filling of the guesses written, never the pipeline's run.
    """
    from pipeline import run as pipeline

    check_probe(probe, shuffle_seed)  # refused before the pipeline runs
    out = Path(out)
    extra = dict(options)
    if index_np_score is not None:
        extra["index_np_score"] = index_np_score
    if profile is not None:
        extra["profile"] = profile
    if probe == "preshortlist-rescues-only":
        extra["shortlist_zero_prior_probe"] = True
    elif extra.get("shortlist_zero_prior_probe") or (
        profile is not None and (
            profile.shortlist_zero_prior_probe if isinstance(profile, CFG.PipelineConfig)
            else CFG.PipelineConfig.from_profile(profile).shortlist_zero_prior_probe
        )
    ):
        raise ValueError("shortlist_zero_prior_probe=True requires probe='preshortlist-rescues-only'")
    pipeline.run(
        spectra, out, top=top, index=index, processes=processes, log=log, precision_decimals=PRECISION_DECIMALS,
        spectra_state=SPECTRA_STATE, reference=reference, weights=weights, ranker=ranker, structures=structures,
        simulations=simulations, glacier=glacier, simulation_cache=simulation_cache, q=q, annotated_first=annotated_first,
        embedding_library=embedding_library, obtainable=obtainable, np_scores=np_scores, **extra,
    )
    submission = guesses(out / "isomer_rank", shuffle_seed=shuffle_seed, probe=probe)
    check(submission, spectra, parse_guesses)
    path = write(submission, out / "submission.csv")
    n_fallback = int(submission["keys"].map(lambda k: k[0] == FALLBACK_KEY).sum()) if probe is not None else int((submission.smiles == FALLBACK).sum())
    if probe in PROBE_WINDOWS:
        fillers = {k for _, k in PROBE_FILLERS}
        own = submission["keys"].map(lambda k: sum(x not in fillers for x in k))
        note = (f"; A PROBE ({probe}): each molecule's ranked candidates at places {PROBE_WINDOWS[probe][0]} to {PROBE_WINDOWS[probe][1]} "
                f"in a random order (seed {shuffle_seed}), {int((own == 0).sum())} molecules with none there and "
                f"{int(((own > 0) & (own < MAX_GUESSES)).sum())} with fewer than {MAX_GUESSES}; ")
    elif probe in PROBE_SUBSETS:
        subset_info = submission.attrs.get("probe_subset_info", "")
        note = f"; A PROBE ({probe}): {subset_info}; "
    elif probe in PROBE_CLASS_ADDITIVE or probe in PROBE_RERANK:
        class_info = submission.attrs.get("probe_class_info", "")
        note = f"; A PROBE ({probe}): {class_info}; "
    elif probe == "first-only":
        note = "; A PROBE (first-only): each molecule's first guess, then fillers that no test molecule can be; "
    elif probe == "tail-shuffle":
        note = f"; A PROBE (tail-shuffle): each molecule's first guess, then its other guesses in a random order (seed {shuffle_seed}); "
    elif shuffle_seed is not None:
        note = f"; A PROBE: each molecule's guesses in a random order (seed {shuffle_seed}); "
    else:
        note = ""
    log(
        f"wrote {path}: {len(submission):,} molecules, {n_fallback} with the fallback guess"
        + (note + f"guesses per molecule {submission['keys'].map(len).value_counts().sort_index().to_dict()}" if note else "")
    )
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    from pipeline.isomer_rank.stage import cache_args, obtainable_args, weights_args

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--spectra", required=True, help="a file in test.parquet's schema")
    ap.add_argument("--out", required=True, help="the output directory")
    CFG.add_profile_args(ap)
    weights_args(ap)
    ap.add_argument("--index", default=str(INDEX_DIR), help="the index directory (default %(default)s)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference file's directory (default %(default)s)")
    g.add_argument("--no-library", action="store_true", help="rank without the reference file")
    ap.add_argument("--top", type=int, default=None, help="the most formulas with a known structure handed on per molecule (default 100)")
    ap.add_argument("--ranker", default=None, help="the ranker's checkpoint (or directory for multi-checkpoint sets)")
    ap.add_argument("--glacier", default=None, help="GLACIER's release checkpoint (default build/glacier/glacier_msg.ckpt)")
    cache_args(ap)
    obtainable_args(ap)
    g_np = ap.add_mutually_exclusive_group()
    g_np.add_argument("--index-np-score", default=None, help="optional row-aligned index_np_score.npy for O(1) NP_Score attachment")
    g_np.add_argument("--no-index-np-score", action="store_true", help="disable auto-detection of index_np_score.npy beside index.arrow")
    ap.add_argument("--shuffle-seed", type=int, default=None, help="a probe: each molecule's guesses in a seeded random order")
    ap.add_argument("--probe", choices=PROBES, default=None, help="a probe, not a ranking: first-only keeps each molecule's first guess and "
                    "fills the other places with structures no test molecule can be; tail-shuffle keeps it and puts the other guesses in a "
                    "seeded random order; window-A-B writes the ranked candidates at places A to B in a seeded random order; "
                    "bottom-40-spectral keeps full top-25 only for the bottom 40%% spectral-strength molecules (filler elsewhere); "
                    "heavy-half keeps full top-25 only for the heaviest 50%% by consensus_mass (precursor_mz fallback; filler elsewhere); "
                    "generated-at-place keeps generated candidates at their exact emitted rank 1..25 (filler elsewhere); "
                    "generated-only keeps only generated candidates in specialist order (-specialist_prob, -score, key) padded to 25; "
                    "unannotated-db-at-place keeps only unannotated non-promoted DB candidates at their exact emitted rank 1..25; "
                    "non-promoted-at-place blanks promoted-Rank-1 molecules with 25 fillers and keeps non-promoted molecules unchanged; "
                    "zero-prior-rerank pins promoted rows first and sorts !promoted DB rows strictly by -(score - prior); "
                    "preshortlist-rescues-only enables shortlist_zero_prior_probe, drops S_base, and ranks R_new by -(score - prior). "
                    "tail-shuffle and window-* require --shuffle-seed; all other probes refuse --shuffle-seed.")
    ap.add_argument("--processes", type=int, default=None, help="default: the CPUs this process may use")
    return ap


def main(argv: list[str] | None = None) -> None:
    from pipeline.isomer_rank.stage import cache_choice

    ap = build_arg_parser()
    a = ap.parse_args(argv)
    pcfg = CFG.PipelineConfig.from_args(a)
    run_kw = pcfg.to_run_kwargs()
    eff_weights = run_kw.pop("weights", None)
    run(
        a.spectra, a.out, a.index, a.top, a.processes,
        reference=None if a.no_library else a.reference, weights=eff_weights, ranker=a.ranker,
        shuffle_seed=a.shuffle_seed, glacier=a.glacier, simulation_cache=cache_choice(a),
        obtainable=a.obtainable, index_np_score=False if a.no_index_np_score else a.index_np_score,
        probe=a.probe,
        **run_kw,
    )


if __name__ == "__main__":
    main()
