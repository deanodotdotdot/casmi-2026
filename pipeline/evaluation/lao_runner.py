"""Reusable Track 2 Leave-Answer-Out (LAO) evaluation harness (`lao_runner/v1`).

Wires together:
  - `pipeline/evaluation/frozen_baselines.py` (verified read-only baseline `ranked_dirs`)
  - `pipeline/evaluation/sim_cache.py` (read-through content-addressed score cache)
  - `pipeline/isomer_rank/colab_batch_score.py` (local / Colab GPU scoring of cache misses)
  - `pipeline/evaluation/judge.py` (`judge.py lao` + `judge.py dirs` gates)

A new Track 2 candidate generator only implements ONE callback:
    `generator_fn(molecule_id: str, base_ranked_df: pd.DataFrame, ctx: dict) -> list[dict]`
returning candidate dicts with at least `{"key": ..., "smiles": ...}` (plus optional `gen_rank`,
`score`, `adduct`, `energy_bucket`, or generator metadata).

Zero-harm admission contract (enforced fail-closed):
  - `0 <= kmax <= 2` and `min_place >= 3`
  - Zero prior (`prior = 0.0`, `source = "generated"`, `is_generated = True`) on generated candidates
  - Rank `1 .. min_place - 1` AND all library-promoted hits are unconditionally protected

STRICT CASMI LOCK:
  Refuses any CASMI dataset without BOTH `casmi_locked=True` AND a verified `reviewer_pass_record`
  with explicit `PASS` verdict.

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Colab & Kaggle bundles.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import frozen_baselines as FB  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation import sim_cache as SC  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

SCHEMA_VERSION = "lao_runner/v1"
DEFAULT_PROFILE = "wave_d_s4_t1a"
DEFAULT_MODES: tuple[str, ...] = ("noref", "twins")
DEFAULT_DATASETS: tuple[str, ...] = DC.DEV_DATASETS
VALID_SCORE_MODES: tuple[str, ...] = ("local", "colab", "plan")

GeneratorFn = Callable[[str, pd.DataFrame, dict[str, Any]], Sequence[Mapping[str, Any]]]
ScorerFn = Callable[[pd.DataFrame, dict[str, Any]], pd.DataFrame]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_generator(spec: str) -> GeneratorFn:
    """Dynamically load a generator callback from `'module.path:func_name'`."""
    if ":" not in spec:
        raise ValueError(f"--generator must be in 'module:func' format, got {spec!r}")
    mod_name, func_name = spec.split(":", 1)
    mod_name = mod_name.strip()
    func_name = func_name.strip()
    if not mod_name or not func_name:
        raise ValueError(f"invalid --generator specification: {spec!r}")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        raise TypeError(f"generator {spec!r} is not callable")
    return fn


def validate_admission_params(kmax: int, min_place: int) -> tuple[int, int]:
    """Validate Track 2 zero-harm admission bounds: `0 <= kmax <= 2` and `min_place >= 3`."""
    if isinstance(kmax, bool) or not isinstance(kmax, int) or not (0 <= kmax <= 2):
        raise ValueError(f"kmax must be an integer in [0, 2] (zero-harm cap), got {kmax!r}")
    if isinstance(min_place, bool) or not isinstance(min_place, int) or min_place < 3:
        raise ValueError(f"min_place must be an integer >= 3 (protects Rank 1..min_place-1), got {min_place!r}")
    return int(kmax), int(min_place)


def _is_promoted_row(row: Mapping[str, Any]) -> bool:
    for col in ("promoted", "is_promoted", "library_promoted"):
        if col in row:
            val = row[col]
            if isinstance(val, (bool, np.bool_)):
                if bool(val):
                    return True
            elif isinstance(val, (int, float, np.number)) and math.isfinite(float(val)) and float(val) != 0.0:
                return True
    src = str(row.get("source", "") or "").strip().lower()
    if src in ("library", "promoted", "library_promoted"):
        return True
    return False


def _remove_answers_from_base(base_df: pd.DataFrame, truth_keys: set[str]) -> pd.DataFrame:
    """Build Condition B base candidates by removing all ground-truth answer keys and re-ranking 1..N."""
    if base_df.empty or not truth_keys:
        out = base_df.copy()
    else:
        mask = ~base_df["key"].astype(str).isin(truth_keys)
        out = base_df.loc[mask].copy()
    out = out.sort_values("rank", kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1, dtype=np.int64)
    return out


def admit_generated_candidates(
    molecule_id: str,
    base_df: pd.DataFrame,
    gen_rows: Sequence[Mapping[str, Any]],
    *,
    kmax: int = 1,
    min_place: int = 4,
    keep: int = 100,
) -> pd.DataFrame:
    """Apply Track 2 zero-harm admission to one molecule's ranked candidates.

    Guarantees:
      - `0 <= kmax <= 2` generated candidates admitted at most.
      - Rank `1 .. min_place - 1` AND all library-promoted hits are unconditionally protected.
      - Generated candidates carry zero prior (`prior=0.0`), `source="generated"`, `is_generated=True`.
      - Generated candidates duplicating an existing base `key` are skipped.
    """
    kmax_i, min_place_i = validate_admission_params(kmax, min_place)
    base_sorted = base_df.sort_values("rank", kind="mergesort").reset_index(drop=True) if not base_df.empty else pd.DataFrame(
        columns=["molecule_id", "key", "rank"]
    )

    out_cols = list(base_sorted.columns)
    for req in ("molecule_id", "key", "rank"):
        if req not in out_cols:
            out_cols.append(req)
    for extra in ("source", "is_generated", "prior"):
        if extra not in out_cols:
            out_cols.append(extra)

    base_records: list[dict[str, Any]] = []
    existing_keys: set[str] = set()
    for _, r in base_sorted.iterrows():
        rec = dict(r)
        rec["molecule_id"] = str(molecule_id)
        rec["key"] = str(rec["key"])
        existing_keys.add(rec["key"])
        if "source" not in rec or pd.isna(rec.get("source")) or str(rec.get("source", "")).strip() == "":
            rec["source"] = "index"
        rec["is_generated"] = False
        if "prior" not in rec:
            rec["prior"] = np.nan
        base_records.append(rec)

    if kmax_i == 0 or not gen_rows:
        trimmed = base_records[:keep]
        for idx, rec in enumerate(trimmed, start=1):
            rec["rank"] = idx
        return pd.DataFrame(trimmed, columns=out_cols)

    # Deduplicate novel generated candidates by key and sort by neural score desc, then intra-generated rank asc
    dedup_gen: dict[str, dict[str, Any]] = {}
    for g_idx, g in enumerate(gen_rows):
        g_key = str(g.get("key") or "").strip()
        if not g_key or g_key in existing_keys:
            continue
        raw_score = g.get("neural_score", g.get("score", np.nan))
        try:
            score_val = float(raw_score)
        except (TypeError, ValueError):
            score_val = float("nan")
        raw_gr = g.get("gen_rank", g_idx + 1)
        try:
            gr_val = int(raw_gr)
        except (TypeError, ValueError):
            gr_val = g_idx + 1
        prev = dedup_gen.get(g_key)
        sort_key = (
            0 if math.isfinite(score_val) else 1,
            -score_val if math.isfinite(score_val) else 0.0,
            gr_val,
            g_key,
        )
        if prev is None or sort_key < prev["_sort_key"]:
            rec_g = {c: np.nan for c in out_cols}
            rec_g["molecule_id"] = str(molecule_id)
            rec_g["key"] = g_key
            if "smiles" in out_cols or "smiles" in g:
                rec_g["smiles"] = str(g.get("smiles") or "")
            if "score" in out_cols:
                rec_g["score"] = score_val if math.isfinite(score_val) else np.nan
            rec_g["source"] = "generated"
            rec_g["is_generated"] = True
            rec_g["prior"] = 0.0
            rec_g["_sort_key"] = sort_key
            rec_g["_score_val"] = score_val
            dedup_gen[g_key] = rec_g

    admitted = sorted(dedup_gen.values(), key=lambda d: d["_sort_key"])[:kmax_i]
    for d in admitted:
        d.pop("_sort_key", None)
        d.pop("_score_val", None)

    if not admitted:
        trimmed = base_records[:keep]
        for idx, rec in enumerate(trimmed, start=1):
            rec["rank"] = idx
        return pd.DataFrame(trimmed, columns=out_cols)

    # Partition base records into unconditionally protected vs tail:
    # Rank 1..(min_place - 1) AND any library-promoted hit are NEVER displaced.
    protected: list[dict[str, Any]] = []
    tail: list[dict[str, Any]] = []
    for pos_1based, rec in enumerate(base_records, start=1):
        if pos_1based < min_place_i or _is_promoted_row(rec):
            protected.append(rec)
        else:
            tail.append(rec)

    # Admit generated candidates right after the protected prefix (at slot >= min_place_i),
    # guaranteeing Rank 1..(min_place - 1) and all library-promoted hits keep their exact ranks.
    merged = [*protected, *admitted, *tail][:keep]
    for idx, rec in enumerate(merged, start=1):
        rec["rank"] = idx

    final_cols = list(out_cols)
    for rec in merged:
        for k in rec:
            if k not in final_cols:
                final_cols.append(k)
    return pd.DataFrame(merged, columns=final_cols)


def _model_cache_tag(
    profile: str,
    scorers_sel: Sequence[str],
    *,
    dataset: str,
    molecule_id: str,
) -> str:
    payload = f"lao_runner:{profile}:{','.join(sorted(scorers_sel))}:{dataset}:{molecule_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_neural_score(row: Mapping[str, Any]) -> float:
    """Collapse `colab_batch_score` score columns into one scalar ranking score for intra-generated ordering."""
    for col in ("neural_score", "score"):
        if col in row and row[col] is not None:
            try:
                v = float(row[col])
                if math.isfinite(v):
                    return v
            except (TypeError, ValueError):
                pass
    vals: list[float] = []
    for col in ("cos_ens4_combined", "cos_ens4_zscore_mean", "cos_ens4_mean", "glacier_v2_hybrid", "flare_v2_score", "flare_v1_score", "iceberg_hybrid"):
        if col in row and row[col] is not None:
            try:
                v = float(row[col])
                if math.isfinite(v):
                    vals.append(v)
            except (TypeError, ValueError):
                pass
    if not vals:
        return 0.0
    return float(np.mean(vals))


def _run_judge_in_process(argv: list[str], out_json: Path) -> dict[str, Any]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = J.main(argv)
    if rc != 0:
        raise RuntimeError(f"judge.py exited with rc={rc} for args {argv!r}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_lao_evaluation(
    generator_fn: GeneratorFn,
    *,
    profile: str = DEFAULT_PROFILE,
    datasets: Sequence[str] = DEFAULT_DATASETS,
    modes: Sequence[str] = DEFAULT_MODES,
    kmax: int = 1,
    min_place: int = 4,
    score_mode: str = "local",
    out_dir: str | Path,
    sim_cache: SC.SimCache | None = None,
    frozen_baselines_dir: str | Path | None = None,
    cube_dir: str | Path | None = None,
    scorers_sel: Sequence[str] = CBS.DEFAULT_SCORERS,
    scorer_fn: ScorerFn | None = None,
    truth_by_mol: Mapping[str, set[str]] | None = None,
    tier: str = "dev04",
    keep: int = 100,
    boot: int = 1000,
    casmi_locked: bool = False,
    reviewer_pass_record: str | Path | None = None,
    no_log: bool = True,
    colab_kwargs: Mapping[str, Any] | None = None,
    log=print,
) -> dict[str, Any]:
    """Run full Track 2 Leave-Answer-Out evaluation (Condition A Harm + Condition B Recovery) and judge gates."""
    kmax_i, min_place_i = validate_admission_params(kmax, min_place)
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"score_mode must be one of {VALID_SCORE_MODES}, got {score_mode!r}")
    ds_list = [DC._validate_safe_name(d, kind="dataset name") for d in datasets]
    if not ds_list:
        raise ValueError("datasets must not be empty")
    mode_list = FB._validate_modes(modes)
    rec_path = Path(reviewer_pass_record) if reviewer_pass_record is not None else None

    # 1. STRICT CASMI LOCK on datasets AND raw/resolved paths BEFORE touching any baseline, cube, or output directory!
    J.enforce_casmi_guard(ds_list, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)
    casmi_path_hits: list[str] = []
    for path_arg in (out_dir, frozen_baselines_dir, cube_dir):
        if path_arg is None:
            continue
        raw_s = str(path_arg)
        res_s = str(Path(path_arg).expanduser().resolve())
        if "casmi" in raw_s.lower():
            casmi_path_hits.append(raw_s)
        elif "casmi" in res_s.lower():
            casmi_path_hits.append(res_s)
    if casmi_path_hits:
        J.enforce_casmi_guard(casmi_path_hits, casmi_locked=bool(casmi_locked), reviewer_pass_record=rec_path)

    out_d = Path(out_dir).expanduser().resolve()
    DC._check_not_readonly_inputs(out_d)
    out_d.mkdir(parents=True, exist_ok=True)

    # 2. Resolve verified read-only frozen baselines
    base_dirs, base_meta = FB.resolve_baseline_dirs_with_meta(
        profile,
        ds_list,
        mode_list,
        root=frozen_baselines_dir,
        casmi_locked=bool(casmi_locked),
        reviewer_pass_record=rec_path,
        verify_hashes=True,
    )

    # 3. Load ground-truth answer keys (used ONLY to delete the true answer in Condition B and judge results)
    has_casmi = any("casmi" in d.lower() for d in ds_list)
    cdir: Path | None = None
    if truth_by_mol is not None:
        truth = {str(k): set(v) for k, v in truth_by_mol.items()}
        if not has_casmi:
            cdir = DC.resolve_cube_dir(cube_dir)
    elif has_casmi:
        truth = J._load_truth_keys(ds_list, base=None)
    else:
        cdir = DC.resolve_cube_dir(cube_dir)
        _, _, base_cube, _ = DC.load_cube(cdir, channels=[])
        truth = J._load_truth_keys(ds_list, base=base_cube)

    # 4. Initialize read-through SimCache
    cache = sim_cache if sim_cache is not None else SC.SimCache(local_dir=OUT / "sim_cache")

    # 5. Collect baseline ranked tables and invoke generator_fn for Condition A & Condition B
    base_tables: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
    gen_by_ctx: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}  # (ds, mode, cond, mid) -> list[dict]
    unique_to_score: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}  # (ds, mid, key, smiles, cache_key_str)

    for ds in ds_list:
        for mode in mode_list:
            bdir = base_dirs[(ds, mode)]
            mols_df = pq.read_table(bdir / "molecules.parquet").to_pandas()
            rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
            base_tables[(ds, mode)] = (mols_df, rk_df)

            by_mid: dict[str, pd.DataFrame] = {
                str(mid): grp.reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            mids = mols_df["molecule_id"].astype(str).tolist()
            for mid in mids:
                mol_tag = _model_cache_tag(profile, scorers_sel, dataset=ds, molecule_id=mid)
                df_a = by_mid.get(mid, pd.DataFrame(columns=rk_df.columns))
                df_b = _remove_answers_from_base(df_a, truth.get(mid, set()))
                for cond, b_df in (("A", df_a), ("B", df_b)):
                    ctx = {
                        "dataset": ds,
                        "mode": mode,
                        "condition": cond,
                        "profile": profile,
                        "kmax": kmax_i,
                        "min_place": min_place_i,
                    }
                    raw_gen = list(generator_fn(mid, b_df, ctx) or ())
                    norm_gen: list[dict[str, Any]] = []
                    seen_k: set[str] = set()
                    for g_idx, item in enumerate(raw_gen):
                        g_key = str(item.get("key") or "").strip()
                        g_smi = str(item.get("smiles") or "").strip()
                        if not g_key or g_key in seen_k:
                            continue
                        seen_k.add(g_key)
                        rec = dict(item)
                        rec["key"] = g_key
                        rec["smiles"] = g_smi
                        rec.setdefault("gen_rank", g_idx + 1)
                        adduct = rec.get("adduct", "ANY")
                        energy = rec.get("energy_bucket", "any")
                        ckey = SC.normalize_key(g_key, mol_tag, adduct, energy)
                        rec["_cache_key"] = ckey
                        norm_gen.append(rec)
                        if g_smi:
                            uk = (ds, mid, g_key, g_smi, "|".join(ckey))
                            if uk not in unique_to_score:
                                unique_to_score[uk] = {
                                    "dataset": ds,
                                    "molecule_id": mid,
                                    "key": g_key,
                                    "smiles": g_smi,
                                    "cache_key": ckey,
                                }
                    gen_by_ctx[(ds, mode, cond, mid)] = norm_gen

    # 6. Lookup SimCache and score ONLY cache misses
    all_items = list(unique_to_score.values())
    all_ckeys = [it["cache_key"] for it in all_items]
    cached_hits = cache.lookup_many(all_ckeys) if all_ckeys else {}
    miss_items = [it for it in all_items if it["cache_key"] not in cached_hits]
    n_cache_hits = len(all_items) - len(miss_items)
    n_cache_misses = len(miss_items)
    log(
        f"[lao_runner] novel candidates: {len(all_items):,} unique "
        f"(cache_hits={n_cache_hits:,}, cache_misses={n_cache_misses:,})"
    )

    scored_map: dict[SC.CacheKey, dict[str, Any]] = dict(cached_hits)
    if miss_items:
        # Score misses grouped by dataset (each dataset has its own spectra parquet)
        by_ds: dict[str, list[dict[str, Any]]] = {}
        for it in miss_items:
            by_ds.setdefault(it["dataset"], []).append(it)

        new_cache_entries: dict[SC.CacheKey, dict[str, Any]] = {}
        for ds, ds_items in sorted(by_ds.items()):
            cand_df = pd.DataFrame([
                {"molecule_id": it["molecule_id"], "key": it["key"], "smiles": it["smiles"]}
                for it in ds_items
            ])
            if scorer_fn is not None:
                scored_df = scorer_fn(cand_df, {"dataset": ds, "profile": profile, "scorers": list(scorers_sel), "score_mode": score_mode})
            else:
                score_dir = out_d / "scoring" / ds
                score_dir.mkdir(parents=True, exist_ok=True)
                cand_p = score_dir / "candidates.parquet"
                DC._atomic_write_parquet(cand_p, cand_df)
                if score_mode == "plan":
                    CBS.build_plan(
                        cand_p,
                        score_dir,
                        dataset=ds,
                        profile=profile,
                        scorers_sel=scorers_sel,
                        casmi_locked=bool(casmi_locked),
                        reviewer_pass_record=rec_path,
                    )
                    scored_df = cand_df.copy()
                    scored_df["neural_score"] = 0.0
                elif score_mode == "local":
                    CBS.score_candidates_local(
                        cand_p,
                        score_dir,
                        dataset=ds,
                        profile=profile,
                        scorers_sel=scorers_sel,
                        casmi_locked=bool(casmi_locked),
                        reviewer_pass_record=rec_path,
                    )
                    scored_df = pq.read_table(score_dir / "scores.parquet").to_pandas()
                else:
                    CBS.run_colab_mode(
                        cand_p,
                        score_dir,
                        dataset=ds,
                        profile=profile,
                        scorers_sel=scorers_sel,
                        casmi_locked=bool(casmi_locked),
                        reviewer_pass_record=rec_path,
                        **dict(colab_kwargs or {}),
                    )
                    scored_df = pq.read_table(score_dir / "scores.parquet").to_pandas()

            if len(scored_df) != len(ds_items):
                raise RuntimeError(f"scorer returned {len(scored_df)} rows for {len(ds_items)} miss candidates on {ds}")
            for it, (_, srow) in zip(ds_items, scored_df.iterrows()):
                sdict = {
                    k: (float(v) if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)) else None)
                    for k, v in srow.items()
                    if k not in ("molecule_id", "key", "smiles")
                }
                sdict["neural_score"] = _extract_neural_score(srow)
                ckey = it["cache_key"]
                scored_map[ckey] = sdict
                new_cache_entries[ckey] = sdict

        if new_cache_entries and score_mode != "plan":
            cache.put_many(new_cache_entries)

    # 7. Apply zero-harm admission and write Condition A & Condition B ranked_dirs
    cond_a_root = out_d / "cond_a"
    cond_b_root = out_d / "cond_b"
    for ds in ds_list:
        for mode in mode_list:
            mols_df, rk_df = base_tables[(ds, mode)]
            by_mid = {
                str(mid): grp.reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            mids = mols_df["molecule_id"].astype(str).tolist()

            for cond, root_c in (("A", cond_a_root), ("B", cond_b_root)):
                parts: list[pd.DataFrame] = []
                for mid in mids:
                    df_base = by_mid.get(mid, pd.DataFrame(columns=rk_df.columns))
                    if cond == "B":
                        df_base = _remove_answers_from_base(df_base, truth.get(mid, set()))
                    g_list = []
                    for g in gen_by_ctx[(ds, mode, cond, mid)]:
                        g_copy = dict(g)
                        ckey = g_copy.pop("_cache_key")
                        if ckey in scored_map:
                            g_copy["neural_score"] = scored_map[ckey].get("neural_score", g_copy.get("score", 0.0))
                        g_list.append(g_copy)
                    parts.append(
                        admit_generated_candidates(
                            mid,
                            df_base,
                            g_list,
                            kmax=kmax_i,
                            min_place=min_place_i,
                            keep=keep,
                        )
                    )
                out_rk = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
                dest_d = root_c / mode / ds
                dest_d.mkdir(parents=True, exist_ok=True)
                DC._atomic_write_parquet(dest_d / "ranked.parquet", out_rk)
                DC._atomic_write_parquet(dest_d / "molecules.parquet", mols_df)

    # 8. Run judge.py lao (per mode, on dev datasets) + judge.py dirs (on Condition A)
    judge_dir = out_d / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    lao_reports: dict[str, Any] = {}
    if not has_casmi:
        assert cdir is not None
        for mode in mode_list:
            lao_json = judge_dir / f"lao_{mode}.json"
            lao_argv = [
                "lao",
                "--cube", str(cdir),
                "--tier", str(tier),
                "--baseline-profile", str(profile),
                "--cond-a-dir", str(cond_a_root / mode),
                "--cond-b-dir", str(cond_b_root / mode),
                "--mode", str(mode),
                "--boot", str(int(boot)),
                "--out-json", str(lao_json),
                "--json",
            ]
            if frozen_baselines_dir is not None:
                lao_argv.extend(["--frozen-baselines-dir", str(Path(frozen_baselines_dir).expanduser().resolve())])
            if no_log:
                lao_argv.append("--no-log")
            lao_reports[mode] = _run_judge_in_process(lao_argv, lao_json)

    dirs_report: dict[str, Any] | None = None
    if "noref" in mode_list:
        dirs_json = judge_dir / "dirs_cond_a.json"
        dirs_argv = [
            "dirs",
            "--tier", str(tier),
            "--baseline-profile", str(profile),
            "--noref-dir", str(cond_a_root / "noref"),
            "--datasets", ",".join(ds_list),
            "--boot", str(int(boot)),
            "--out-json", str(dirs_json),
            "--json",
        ]
        if cdir is not None:
            dirs_argv.extend(["--cube", str(cdir)])
        if "twins" in mode_list:
            dirs_argv.extend(["--twins-dir", str(cond_a_root / "twins")])
        if "nolib" in mode_list:
            dirs_argv.extend(["--nolib-dir", str(cond_a_root / "nolib")])
        if frozen_baselines_dir is not None:
            dirs_argv.extend(["--frozen-baselines-dir", str(Path(frozen_baselines_dir).expanduser().resolve())])
        if casmi_locked:
            dirs_argv.append("--casmi-locked")
        if rec_path is not None:
            dirs_argv.extend(["--reviewer-pass-record", str(rec_path)])
        if no_log:
            dirs_argv.append("--no-log")
        dirs_report = _run_judge_in_process(dirs_argv, dirs_json)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "built_utc": _utc_now(),
        "profile": profile,
        "baseline_meta": base_meta,
        "datasets": ds_list,
        "modes": mode_list,
        "admission": {
            "kmax": kmax_i,
            "min_place": min_place_i,
            "generated_prior": 0.0,
            "protect_library_promoted": True,
        },
        "score_mode": score_mode,
        "cache_stats": {
            "unique_novel_candidates": len(all_items),
            "cache_hits": n_cache_hits,
            "cache_misses": n_cache_misses,
            **cache.stats(),
        },
        "outputs": {
            "cond_a_dir": str(cond_a_root),
            "cond_b_dir": str(cond_b_root),
            "judge_dir": str(judge_dir),
        },
        "lao": lao_reports,
        "dirs": dirs_report,
    }
    DC._atomic_write_json(out_d / "lao_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reusable Track 2 Leave-Answer-Out evaluation harness (lao_runner/v1).")
    p.add_argument("--generator", required=True, help="Generator callback in 'module:func' format")
    p.add_argument("--profile", default=DEFAULT_PROFILE, help="Frozen baseline profile name (default: wave_d_s4_t1a)")
    p.add_argument("--datasets", default=",".join(DEFAULT_DATASETS), help="Comma-separated datasets")
    p.add_argument("--modes", default=",".join(DEFAULT_MODES), help="Comma-separated library modes")
    p.add_argument("--kmax", type=int, default=1, help="Max admitted generated candidates per molecule (0..2)")
    p.add_argument("--min-place", type=int, default=4, help="Earliest slot for generated candidates (>= 3)")
    p.add_argument("--score-mode", choices=VALID_SCORE_MODES, default="local", help="Scoring backend: local, colab, or plan")
    p.add_argument("--scorers", default=",".join(CBS.DEFAULT_SCORERS), help="Comma-separated neural scorers")
    p.add_argument("--out", type=Path, required=True, help="Output directory for LAO Condition A/B dirs and judge reports")
    p.add_argument("--frozen-baselines-dir", type=Path, default=None, help="Optional frozen baselines root directory")
    p.add_argument("--cube", type=Path, default=None, help="Optional dev04_cube directory")
    p.add_argument("--sim-cache-shared", type=Path, default=SC.DEFAULT_SHARED_DIR)
    p.add_argument("--sim-cache-local", type=Path, default=SC.DEFAULT_LOCAL_DIR)
    p.add_argument("--tier", choices=("fast", "dev04"), default="dev04")
    p.add_argument("--keep", type=int, default=100)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--casmi-locked", action="store_true")
    p.add_argument("--reviewer-pass-record", type=Path, default=None)
    p.add_argument("--log-to-swarm", action="store_true", help="Allow judge.py to log runs to swarm ledger")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gen_fn = load_generator(args.generator)
    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    mode_list = [m.strip() for m in args.modes.split(",") if m.strip()]
    scorers_sel = CBS.parse_scorers(args.scorers)
    cache = SC.SimCache(shared_dir=args.sim_cache_shared, local_dir=args.sim_cache_local)

    summary = run_lao_evaluation(
        gen_fn,
        profile=args.profile,
        datasets=ds_list,
        modes=mode_list,
        kmax=args.kmax,
        min_place=args.min_place,
        score_mode=args.score_mode,
        out_dir=args.out,
        sim_cache=cache,
        frozen_baselines_dir=args.frozen_baselines_dir,
        cube_dir=args.cube,
        scorers_sel=scorers_sel,
        tier=args.tier,
        keep=args.keep,
        boot=args.boot,
        casmi_locked=args.casmi_locked,
        reviewer_pass_record=args.reviewer_pass_record,
        no_log=not args.log_to_swarm,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
