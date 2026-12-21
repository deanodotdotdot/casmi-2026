"""A scorer's score table on the benchmark (rankers/README.md): every row of a candidate table (S4's first 100 per
condition and molecule) scored by predict/scorers/<name>.py through the same call the prediction path makes.

  .venv/bin/python -I rankers/score.py --scorer example --tier 1 --limit 50     # a smoke run
  .venv/bin/python -I rankers/score.py --scorer example --tier 1                # build/rankers/example/scores_t1.parquet
  .venv/bin/python -I rankers/score.py --scorer example --tier 1 --retier       # the would-be-B table (class2 only)
  .venv/bin/python -I rankers/score.py --scorer example --tier 2
  .venv/bin/python -I rankers/score.py --scorer example --tier 2 --retier --variant resample   # a regrouped table (rankers/regroup.py)

Per condition the scorer gets each molecule's raw query rows, its candidate keys (in S4's order) and their SMILES,
and a Context whose library index holds only the rows the condition leaves visible (benchmark.conditions.library_mask),
exactly as benchmark/baselines.py's end-to-end run gives it; so a condition-dependent scorer (uses_library) sees the
condition's library and nothing else. The output has one row per table row: condition, molecule_id, candidate_key and
the scorer's columns (float32), and a manifest beside it (build/rankers/<name>/scores_<table>.json). A regrouped table
(`--variant keep|resample`: build/merge/rerank_t2_retier_<variant>.parquet, every molecule's accepted answers in tier B)
is scored the same way; its keys that the shared SMILES cache lacks come from rankers.regroup.key_smiles.

`--fold k` (frag2, tier 2 only; rankers/folds.py) scores only the test molecules of fold k of the tier-2
cross-validation, with the loss table fitted without them (build/rankers/hygiene/frag2_losses_fold<k>.json, passed through
Context.extra), to build/rankers/frag2/scores_<table>_fold<k>.parquet: what rankers/stack.py's out-of-fold readings
take for each fold's test rows. For frag2, a full score table with matching input fingerprints supplies the 19
loss-independent columns; only the three loss columns are recomputed. Missing or stale provenance falls back to
the full calculation. Full frag2 runs record this provenance in their usual JSON manifest.

`--top N` scores a table of another scope (build/merge/rerank_<table>_top<N>.parquet, rankers/scope.py) to
scores_<table>_top<N>.parquet, never over an existing file; its keys' SMILES come from rankers.scope.key_smiles and
GLACIER's simulation cache is build/rankers/scope/sim_cache/ (GLACIER_SIM_CACHE, unless already set). `--glacier-top G`
passes GLACIER's scope G (Context.extra["glacier_top_positions"]; default 40), `--iceberg-top G` ICEBERG's
(Context.extra["iceberg_top_positions"]; predict/scorers/iceberg), `--molecules <file>` scores only the listed molecules
(the manifest records them).

`--tag TAG` (with `--top`) scores a table built with another ranker checkpoint (build/merge/rerank_<table>_top<N>_TAG.parquet,
benchmark/rerank_features.py --tag; results/rankers/b75/README.md) to scores_<table>_top<N>_TAG.parquet; its keys' SMILES
are cached under build/rankers/TAG/, and GLACIER reads and appends its default cache build/rankers/glacier/sim_cache/
(GLACIER_SIM_CACHE, when set, still wins). `--fold k` works with it (frag2's fold reuse reads the tagged full table).

A tier-C table (benchmark/rerank_features.py --tier-c; results/rankers/tierc/README.md) also holds the class-3 condition:
its library mask is class 2's (benchmark.conditions.library_mask), and it is scored like the others.

`--external NAME` (no --tier) scores a table outside the benchmark's tiers, registered in rankers.casmidiag.EXTERNAL
(`casmi`: the CASMI 2022 new molecules' table at the submitted scope, rankers/casmidiag/tables.py), to
build/rankers/<name>/scores_<table>.parquet. Its molecules have no library rows, so every library row is visible and
the condition is class2; GLACIER reads and appends its default cache, the one the served CASMI runs filled.

A matrix scorer (Scorer.matrix_inputs, e.g. predict/scorers/gate.py) gets its columns of each row as MoleculeInput.matrix:
the FEATURES ones from the candidate table, the others from the score table (full, never a _limit one) of the scorer
that computes them, joined by key (`matrix_inputs`); the manifest records those sources and their md5s, so rebuild a
matrix scorer's table whenever a source changes.
"""
from __future__ import annotations

import os
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import (CONDITIONS, MERGE_BUILD, RETIER_VARIANTS, candidate_table, dump, git_commit, key_smiles, log, raw_rows,  # noqa: E402
                            score_path, table_name, write_atomic)


def score_table(name: str, tier: int, retier: bool = False, limit: int | None = None, conditions=None, processes: int = 4,
                chunk: int = 256, variant: str | None = None, fold: int | None = None, top: int | None = None, glacier_top: int | None = None,
                molecules_file: str | None = None, iceberg_top: int | None = None, tag: str | None = None,
                external: str | None = None) -> pd.DataFrame:
    from predict.scorers import Context, MoleculeInput, check_output, load
    scope_doc = {}
    ext = None
    if external is not None:  # a table outside the tiers (rankers.casmidiag.EXTERNAL)
        if retier or variant is not None or fold is not None or top is not None or tag is not None:
            raise SystemExit("--external takes none of --retier, --variant, --fold, --top and --tag")
        from rankers.casmidiag import external_table
        ext = external_table(external)
        target = ext["score_path"](name, limit)
        if target.exists():
            raise SystemExit(f"{target} exists; not overwritten")
        scope_doc["external"] = external
    if tag is not None and top is None:
        raise SystemExit("--tag goes with --top (the tagged tables are built at a scope)")
    if top is not None:  # another scope (rankers/scope.py)
        import os
        from rankers import scope as SC
        from predict.scorers.glacier._scorer import SIM_CACHE_ENV, sim_cache_dir
        if name == "glacier":
            if tag is None:
                os.environ.setdefault(SIM_CACHE_ENV, str(SC.SIM_CACHE))
                scope_doc["glacier_sim_cache"] = os.environ[SIM_CACHE_ENV]
            else:  # a tagged table: GLACIER's default cache unless GLACIER_SIM_CACHE is set
                scope_doc["glacier_sim_cache"] = str(sim_cache_dir())
        target = score_path(name, tier, retier, limit, variant, fold, top, tag)
        if target.exists():
            raise SystemExit(f"{target} exists; not overwritten")
    scorer = load(name)
    table = ext["table"] if ext is not None else candidate_table(tier, retier, ["condition", "molecule_id", "candidate_key", "position", "tier_b"], variant, top, tag)
    has_tier = "tier_b" in table.columns  # the tables carry it (predict.rerank.FEATURES); a scorer gets it as MoleculeInput.tier_b
    if limit:
        keep = sorted(table["molecule_id"].unique())[:limit]
        table = table[table["molecule_id"].isin(keep)]
    if molecules_file:
        from rankers.common import read_ids
        table = table[table["molecule_id"].isin(read_ids(molecules_file))]
        scope_doc["molecules_file"] = molecules_file
    extra = {}
    if glacier_top is not None:
        from predict.scorers.glacier._scorer import TOP_POSITIONS_KEY
        extra[TOP_POSITIONS_KEY] = int(glacier_top)
        scope_doc["glacier_top_positions"] = int(glacier_top)
    if iceberg_top is not None:
        from predict.scorers.iceberg._scorer import TOP_POSITIONS_KEY as ICEBERG_TOP_KEY
        extra[ICEBERG_TOP_KEY] = int(iceberg_top)
        scope_doc["iceberg_top_positions"] = int(iceberg_top)
    if fold is not None:  # a fold table (rankers/folds.py): the fold's test molecules, the loss table fitted without them
        from rankers import folds as FO
        if name not in FO.FOLD_SCORERS or tier != 2 or limit:
            raise SystemExit(f"--fold is for {' and '.join(FO.FOLD_SCORERS)} on tier 2 (no --limit)")
        LOSS_OVERRIDE = FO.loss_override_key(name)
        losses = FO.loss_table(fold, name)
        if not losses.exists():
            raise SystemExit(f"{losses} is missing: rankers/{name}/losses.py --tier 2 --fit --molecules {FO.HYGIENE / f'train_fold{fold}.txt'} --out {losses}")
        table = table[table["molecule_id"].isin(set(FO.folds()[fold]))]
        extra = {**extra, LOSS_OVERRIDE: str(losses)}
    conds = [c for c in (conditions or (ext["conditions"] if ext is not None else CONDITIONS + ("class3",))) if c in set(table["condition"])]  # class3: tier C's tables
    table = table[table["condition"].isin(conds)].sort_values(["condition", "molecule_id", "position"], kind="stable").reset_index(drop=True)
    matrix = None
    if scorer.matrix_inputs:  # a matrix scorer: its columns of the candidate table and of the earlier scorers' score tables
        if fold is not None:
            raise SystemExit(f"{name} reads other scorers' columns; it has no fold tables")
        matrix, sources = matrix_inputs(scorer, table, tier, retier, variant, top, tag, ext)
        scope_doc["matrix_inputs"] = sources
    if ext is not None:
        smiles = ext["smiles"]
    elif top is not None:
        smiles = SC.key_smiles(tier, retier, variant, top, tag)
    elif variant is None:
        smiles = key_smiles()
    else:
        from rankers.regroup import key_smiles as regroup_key_smiles
        smiles = regroup_key_smiles(tier, variant)
    rows = ext["rows"] if ext is not None else raw_rows(tier)
    tname = ext["name"] if ext is not None else table_name(tier, retier, variant, top, tag)  # the table's name (`tag` is the ranker checkpoint's table tag)
    reuse = None
    input_digests = {}
    if name == "frag2":
        from rankers import frag2_reuse as FR
        if fold is not None:
            reuse = FR.FullScores(score_path(name, tier, retier, None, variant, None, top, tag), scorer.version, tname,
                                  table["molecule_id"].unique(), log)
    lib = None
    if scorer.uses_library:
        from predict import LIBRARY
        from predict.search import Library
        t = time.time()
        lib = Library(LIBRARY)
        log(f"library {lib.n:,} rows ({time.time() - t:.0f} s)")
    out, timing = [], {}
    for cond in conds:
        t0 = time.time()
        index = visible = None
        if lib is not None and ext is not None:  # an external table's molecules have no library rows: nothing hidden
            index = lib.index(None)
        elif lib is not None:
            from benchmark.conditions import library_mask
            visible = library_mask(lib.molecule_key, lib.observation_key, tier, cond)
            index = lib.index(visible)
        ctx = Context("benchmark", library=lib, index=index, visible=visible, smiles_of=smiles.get, processes=processes, log=log,
                      key=(external if ext is not None else tier, cond), extra=dict(extra))
        scorer.prepare(ctx)
        sub = table[table["condition"] == cond]
        groups = [(mid, g["candidate_key"].astype(str).tolist(), g["tier_b"].to_numpy(np.float64) if has_tier else None, g.index.to_numpy())
                  for mid, g in sub.groupby("molecule_id", sort=False)]
        cols = []
        for i in range(0, len(groups), chunk):
            batch = [MoleculeInput(mid, rows.get(mid, pd.DataFrame()), keys, [smiles[k] for k in keys], tier_b=tb,
                                   matrix=matrix[ix] if matrix is not None else None) for mid, keys, tb, ix in groups[i:i + chunk]]
            if reuse is None:
                res = check_output(scorer, batch, scorer.score(batch, ctx))
            else:
                res = {m.molecule_id: reuse.lookup(cond, m) for m in batch}
                missing = [m for m in batch if res[m.molecule_id] is None]
                kept = [m for m in batch if res[m.molecule_id] is not None]
                if missing:
                    res.update(scorer.score(missing, ctx))
                if kept:
                    losses = scorer.score_losses(kept, ctx)
                    for m in kept:
                        res[m.molecule_id][:, FR.LOSS_INDEX] = losses[m.molecule_id]
                res = check_output(scorer, batch, res)
            if name == "frag2" and fold is None:
                input_digests.setdefault(cond, {}).update({m.molecule_id: FR.input_digest(m) for m in batch})
            cols += [res[m.molecule_id] for m in batch]
            log(f"{name} {tname} {cond}: {min(i + chunk, len(groups))}/{len(groups)} molecules")
        X = np.vstack(cols) if cols else np.zeros((0, len(scorer.columns)))
        if np.isinf(X).any():
            raise ValueError(f"scorer {name} returned an infinite value under {cond}")
        part = sub[["condition", "molecule_id", "candidate_key"]].reset_index(drop=True)
        part[list(scorer.columns)] = X.astype(np.float32)
        out.append(part)
        timing[cond] = round(time.time() - t0, 1)
    df = pd.concat(out, ignore_index=True)
    path = ext["score_path"](name, limit) if ext is not None else score_path(name, tier, retier, limit, variant, fold, top, tag)
    write_atomic(df, path)
    nan = {c: round(float(df[c].isna().mean()), 4) for c in scorer.columns}
    rec = {"scorer": name, "version": scorer.version, "columns": list(scorer.columns), "table": tname, "limit": limit,
           "rows": len(df), "molecules": int(df["molecule_id"].nunique()), "conditions": conds, "seconds": timing, "nan_share": nan,
           "git_commit": git_commit(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    if fold is not None:
        rec["fold"] = {"k": fold, "loss_table": str(extra[LOSS_OVERRIDE]), "molecules": int(df["molecule_id"].nunique())}
    if name == "frag2" and fold is None:
        rec["frag2_reuse"] = FR.manifest(path, input_digests)
    if reuse is not None:
        rec["frag2_fold_reuse"] = reuse.record()
    if top is not None or scope_doc:
        rec["scope"] = {"top": top, "processes": processes, **scope_doc} | ({"tag": tag} if tag is not None else {})
    if hasattr(scorer, "timing"):  # e.g. glacier's simulation count and seconds (cumulative over this process)
        rec["scorer_timing"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in scorer.timing.items()}
    from labtools.paths import active, output_path, file_hash
    if active():
        import json
        rec["lab_manifest"] = json.loads(output_path("manifest.json").read_text())
        rec["output_sha256"] = file_hash(path)
    dump(rec, path.with_suffix(".json"))
    log(f"wrote {path}: {len(df):,} rows; NaN shares {nan}")
    return df


def matrix_inputs(scorer, table: pd.DataFrame, tier, retier, variant, top, tag, ext) -> tuple[np.ndarray, dict]:
    """A matrix scorer's inputs (Scorer.matrix_inputs) for every row of `table` (condition, molecule_id, candidate_key),
    in its row order: FEATURES columns from the candidate table, other columns from the score table of the scorer that
    computes them (the full table, also for a --limit run), joined by key as rankers.stack.StackTier joins them; and the
    sources with their md5s. Raises when a row has no score-table row (a score table of another table or scope)."""
    import hashlib
    from predict.rerank import FEATURES
    from predict.scorers import load
    key = ["condition", "molecule_id", "candidate_key"]
    idx = pd.MultiIndex.from_frame(table[key].astype({"molecule_id": str, "candidate_key": str}))
    inputs = list(scorer.matrix_inputs)
    out = np.full((len(table), len(inputs)), np.nan)
    by_source: dict = {}
    for c in inputs:
        if c in FEATURES:
            by_source.setdefault(None, []).append(c)
        else:
            owner = c.split("_", 1)[0]
            if c not in load(owner).columns:
                raise SystemExit(f"{scorer.name} reads {c}, which no scorer named {owner!r} computes")
            by_source.setdefault(owner, []).append(c)
    sources = {}
    for owner, cols in by_source.items():
        if owner is None:
            path = ext["table_path"] if ext is not None else MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, top, tag)}.parquet"
        else:
            from rankers.common import score_input_path
            from labtools.paths import active
            reader = score_input_path if active() else score_path
            path = ext["score_path"](owner) if ext is not None else reader(owner, tier, retier, None, variant, None, top, tag)
        df = pd.read_parquet(path, columns=key + cols)
        df["molecule_id"] = df["molecule_id"].astype(str)
        df["_present"] = 1.0
        aligned = df.set_index(key)[cols + ["_present"]].reindex(idx)
        if aligned["_present"].isna().any():
            raise SystemExit(f"{int(aligned['_present'].isna().sum())} rows of the table have no row in {path}")
        for c in cols:
            out[:, inputs.index(c)] = aligned[c].to_numpy(np.float64)
        sources[owner or "candidate table"] = {"path": str(path), "md5": hashlib.md5(Path(path).read_bytes()).hexdigest(), "columns": cols}
        del df, aligned
    return out, sources


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--tier", type=int, choices=(1, 2), default=None, help="the benchmark tier (or --external)")
    ap.add_argument("--retier", action="store_true", help="tier 1's would-be-B table (class2 only)")
    ap.add_argument("--variant", default=None, choices=RETIER_VARIANTS, help="with --retier: a regrouped table (rerank_t<tier>_retier_<variant>.parquet)")
    ap.add_argument("--limit", type=int, default=None, help="the first N molecules (a smoke run; written with a _limitN suffix)")
    ap.add_argument("--conditions", nargs="+", default=None, choices=CONDITIONS + ("class3",))
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)), help="the worker budget the scorer may use")
    ap.add_argument("--fold", type=int, default=None, choices=range(5), help="frag2 or frag3, tier 2: fold k's test molecules with its loss table (rankers/folds.py)")
    ap.add_argument("--top", type=int, default=None, help="a table of another scope, rerank_<table>_top<N>.parquet (rankers/scope.py)")
    ap.add_argument("--glacier-top", type=int, default=None, help="glacier: the scope G, the first G keys' same-formula groups (default 40)")
    ap.add_argument("--molecules", default=None, help="score only these molecules (a file of ids; recorded in the manifest)")
    ap.add_argument("--iceberg-top", type=int, default=None, help="iceberg: the scope G, the first G keys' same-formula groups")
    ap.add_argument("--tag", default=None, help="with --top: a table built with another ranker checkpoint, rerank_<table>_top<N>_<tag>.parquet")
    ap.add_argument("--external", default=None, help="a table outside the tiers (rankers.casmidiag.EXTERNAL: casmi); no --tier")
    a = ap.parse_args()
    if a.variant and not a.retier:
        raise SystemExit("--variant needs --retier")
    if (a.tier is None) == (a.external is None):
        raise SystemExit("give --tier or --external")
    score_table(a.scorer, a.tier, a.retier, a.limit, a.conditions, a.processes, variant=a.variant, fold=a.fold, top=a.top, glacier_top=a.glacier_top,
                molecules_file=a.molecules, iceberg_top=a.iceberg_top, tag=a.tag, external=a.external)


if __name__ == "__main__":
    main()
