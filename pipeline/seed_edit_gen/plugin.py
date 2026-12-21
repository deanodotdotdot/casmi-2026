"""The seed-edit pools as Big 1C plug-in rows (`c3_placer_episode/v1`, `schema.PluginCandidate`).

Pool parquet (`build/w16b_y4_seed_edit_gen/seed_edit_pools_dev23.parquet`): one row per (dataset, molecule_id,
condition, gen_rank), best first, Top-25 per pool, `in_top12` flag. It holds no answer, cluster, fold, similarity or
label column (`FORBIDDEN_COLUMNS`); answer flags live in a separate evaluation parquet.

Per-row placer fields, all present on every row (so no mask bit differs between rows):
  key, smiles, formula_key, source               the `PluginCandidate` identity fields (source "editor")
  ranker_z                                       ens4 on the molecule's known zscore_mean scale (same as Reach rows)
  formula_llr                                    the blind formula's LLR (same value as the known rows of that formula)
  min_parent_rank                                best (lowest) rank of a seed that produced the row
  n_routes                                       (seed, edit kind) routes that produced the row
  edit_hops                                      1 (C1 local move, C2 MMP swap) or 2 (C4 round trip only)
  editor_n_parents                               distinct seeds that produced the row
  editor_beam_rank                               the row's rank in its pool (1 = best)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

SOURCE = "editor"
PLACER_FIELDS: tuple[str, ...] = ("key", "smiles", "formula_key", "ranker_z", "formula_llr", "min_parent_rank",
                                  "n_routes", "edit_hops", "editor_n_parents", "editor_beam_rank")
SCORE_FIELDS: tuple[str, ...] = PLACER_FIELDS[3:]
POOL_COLUMNS: tuple[str, ...] = ("dataset", "molecule_id", "condition", "gen_rank", "in_top12", "source", "rank_score",
                                 "edit_kinds", *PLACER_FIELDS)
# Lookup keys of a pool (as in the Big 1B-SYM two-hop parquet). They select the pool of an episode and are never passed
# as row fields: `plugin_row` keeps only PLACER_FIELDS and the source.
BOOKKEEPING: tuple[str, ...] = ("dataset", "molecule_id", "condition")
FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
    "is_truth", "is_answer", "truth", "truth_keys", "answer", "answer_smiles", "cluster_id", "fold", "tanimoto_to_truth",
    "tanimoto_to_truth_eval_only", "label", "stratum", "board_split"})


def plugin_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """The `PluginCandidate.from_mapping` input of one pool row (identity fields, source and scores only)."""
    out = {k: row[k] for k in PLACER_FIELDS}
    out["formula_key"] = int(out["formula_key"])
    out["source"] = SOURCE
    return out


def placer_pools(path: str | Path | None = None, top: int = 12, ids: Iterable[str] | None = None
                 ) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """{(dataset, molecule_id, condition): [row, ...]} best first, each row holding only `PluginCandidate` fields, for
    `episodes.build_episode(..., other_pools={"editor": rows})` of the SAME condition."""
    import pandas as pd
    import pyarrow.parquet as pq
    from pipeline.paths import OUT
    path = Path(path or OUT / "w16b_y4_seed_edit_gen" / "seed_edit_pools_dev23.parquet")
    filters = [("gen_rank", "<=", int(top))]
    if ids is not None:
        filters.append(("molecule_id", "in", sorted(set(ids))))
    df = pq.read_table(path, columns=["dataset", "molecule_id", "condition", "gen_rank", *PLACER_FIELDS],
                       filters=filters).to_pandas()
    df = df.sort_values(["dataset", "molecule_id", "condition", "gen_rank"], kind="stable")
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for (ds, mid, cond), g in df.groupby(["dataset", "molecule_id", "condition"], sort=False):
        out[(str(ds), str(mid), str(cond))] = [plugin_row(r) for r in g.to_dict("records")]
    return out
