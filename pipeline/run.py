"""The pipeline from a spectra file to ranked candidate structures: the spectra step, then the four stages in turn, each
writing its own directory under --out with its own record.json, each reading only the previous step's directory and
the one cleaned spectra file the spectra step names.

  .venv/bin/python -I pipeline/run.py --spectra build/benchmark/tier1_queries.parquet --out build/formula_to_isomer/tier1 \\
        --spectra-state cleaned [--profile wave_d | --weights NAME] [--exclude legacy-pipeline/benchmark/frozen/final_slice_t1.txt] \\
        [--precision-decimals 4] [--cut share|top] [--top N] [--index build/formula_to_isomer/index] \\
        [--reference build/isomer_rank/reference | --no-library] [--ranker CHECKPOINT] [--processes N]

All stack options (formula, formula_rank, formula_to_isomer, ranker, GLACIER, FLARE, ICEBERG, combiner, library,
shortlist) and declarative `--profile <name>` presets are defined in `pipeline/config.py`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script under `python -I`

from pipeline import config as CFG  # noqa: E402
from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402
from pipeline.paths import writes  # noqa: E402 (one writer per output directory)

TOP = 20
SPECTRA_STATES = ("raw", "cleaned")
_RUN_OPTION_KEYS = frozenset(s.key for s in CFG.OPTION_SPECS if not s.stage_only)


def _split_stage_options(profile, weights, options: dict) -> tuple[object, dict, dict, dict, dict]:
    """Merge optional `profile` with explicit `run()` kwargs, validate upfront via `PipelineConfig`, and split per stage."""
    unknown = sorted(k for k in options if k not in _RUN_OPTION_KEYS)
    if unknown:
        raise TypeError(f"pipeline.run() got unexpected keyword argument(s): {', '.join(unknown)}")
    base = (
        profile if isinstance(profile, CFG.PipelineConfig)
        else (CFG.PipelineConfig.from_profile(profile) if profile is not None else CFG.PipelineConfig())
    )
    overrides = dict(options)
    if weights is not None:
        overrides["weights"] = weights
    if profile is not None or overrides:
        merged = CFG.PipelineConfig(**{**base.to_dict(include_defaults=True), **overrides}).validate()
    else:
        merged = base
    return (
        merged.weights,
        merged.to_formula_kwargs(),
        merged.to_formula_rank_kwargs(),
        merged.to_isomer_kwargs(),
        {k: v for k, v in merged.to_stage_kwargs().items() if k != "weights"},
    )


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(
    spectra,
    out,
    top: int | None = None,
    index=INDEX_DIR,
    exclude=None,
    processes: int | None = None,
    log=print,
    precision_decimals: int | None = None,
    *,
    spectra_state: str,
    reference=REFERENCE_DIR,
    weights=None,
    ranker=None,
    cut: str | None = None,
    min_share: float | None = None,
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
    profile: str | Path | CFG.PipelineConfig | None = None,
    **options,
) -> dict:
    """The spectra step and the four stages over `spectra` into `out`/{spectra,formula,formula_rank,formula_to_isomer,isomer_rank}.

    All opt-in stack options from `pipeline/config.py` are accepted either via `profile=` or explicit keyword arguments
    (explicit keyword arguments override profile values).
    """
    from pipeline.formula import stage as formula
    from pipeline.formula_rank import stage as formula_rank
    from pipeline.formula_to_isomer import stage as formula_to_isomer
    from pipeline.formula_to_isomer.index import KEYS_FILE
    from pipeline.isomer_rank import stage as isomer_rank
    from pipeline.spectra import stage as spectra_step

    if spectra_state not in SPECTRA_STATES:
        raise ValueError(f"spectra_state {spectra_state!r}: one of {SPECTRA_STATES}")
    eff_weights, f_kw, fr_kw, iso_kw, ir_kw = _split_stage_options(profile, weights, options)

    t0 = time.time()
    out = Path(out)
    cleaned = out / "spectra"
    records = {"spectra": spectra_step.run(spectra, cleaned, spectra_state, log=log)}
    records["formula"] = formula.run(
        cleaned, out / "formula", exclude=exclude, processes=processes, log=log,
        precision_decimals=precision_decimals, **f_kw,
    )
    records["formula_rank"] = formula_rank.run(
        out / "formula", cleaned, out / "formula_rank", restrict_to=Path(index) / KEYS_FILE,
        processes=processes, log=log, **fr_kw,
    )
    if min_share is not None:
        iso_kw["min_share"] = min_share
    if index_np_score is not None:
        iso_kw["index_np_score"] = index_np_score
    records["formula_to_isomer"] = formula_to_isomer.run(
        out / "formula_rank", out / "formula_to_isomer", index=index, top=top, log=log, rule=cut, **iso_kw,
    )

    kw = dict(ir_kw)
    if ranker is not None:
        kw["ranker"] = ranker
    if structures is not None:
        kw["structures"] = structures
    if embedding_library is not None:
        kw["embedding_library"] = embedding_library
    if obtainable is not None:
        kw["obtainable"] = obtainable
    if np_scores is not None:
        kw["np_scores"] = np_scores
    if q is not None:
        kw["q"] = q
    if annotated_first:
        kw["annotated_first"] = True
    records["isomer_rank"] = isomer_rank.run(
        out / "formula_to_isomer", cleaned, out / "isomer_rank", reference=reference, log=log, weights=eff_weights,
        threads=processes, processes=processes, simulations=simulations, glacier=glacier, simulation_cache=simulation_cache, **kw,
    )
    log(f"pipeline: {out} in {time.time() - t0:.1f} s (" + ", ".join(f"{k} {r['timing_s']['total']} s" for k, r in records.items()) + ")")
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    from pipeline.isomer_rank.stage import cache_args, obtainable_args, weights_args

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--spectra", required=True, help="a file in test.parquet's schema")
    ap.add_argument("--out", required=True, help="the output directory: one subdirectory per step")
    ap.add_argument("--spectra-state", required=True, choices=SPECTRA_STATES,
                    help="raw: clean the spectra once, first (the competition's files); cleaned: rows of the cleaned table, passed through")
    CFG.add_profile_args(ap)
    weights_args(ap)
    ap.add_argument("--exclude", default=None, help="a file of molecule ids to leave out (legacy-pipeline/benchmark/frozen/final_slice_t1.txt)")
    ap.add_argument("--precision-decimals", type=int, default=None,
                    help="the decimals the input's precursor m/z is written with (4 for the competition's files); default: inferred per molecule")
    ap.add_argument("--top", type=int, default=None, help=f"the most formulas with a known structure handed on per molecule (default 100; {TOP} under --cut top)")
    ap.add_argument("--index", default=str(INDEX_DIR), help="the index directory (default %(default)s)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference file's directory (default %(default)s)")
    g.add_argument("--no-library", action="store_true", help="rank without the reference file")
    ap.add_argument("--ranker", default=None, help="the ranker's checkpoint (or directory for multi-checkpoint sets)")
    ap.add_argument("--glacier", default=None, help="GLACIER's release checkpoint (default build/glacier/glacier_msg.ckpt)")
    cache_args(ap)
    obtainable_args(ap)
    g_np = ap.add_mutually_exclusive_group()
    g_np.add_argument("--index-np-score", default=None, help="optional row-aligned index_np_score.npy for O(1) NP_Score attachment in formula_to_isomer")
    g_np.add_argument("--no-index-np-score", action="store_true", help="disable auto-detection of index_np_score.npy beside index.arrow")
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
        a.spectra, a.out, a.top, a.index, a.exclude, a.processes,
        precision_decimals=a.precision_decimals, spectra_state=a.spectra_state,
        reference=None if a.no_library else a.reference, weights=eff_weights, ranker=a.ranker,
        glacier=a.glacier, simulation_cache=cache_choice(a), obtainable=a.obtainable,
        index_np_score=False if a.no_index_np_score else a.index_np_score,
        **run_kw,
    )


if __name__ == "__main__":
    main()
