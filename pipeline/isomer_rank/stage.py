"""The isomer re-ranking stage (pipeline/isomer_rank/README.md): every known isomer the isomer stage handed on
scored, each molecule's candidates sorted once with its library hits first, and the first --keep written.

It orchestrates four steps under one set of weights (combiner.py) or declarative `--profile <name>` (pipeline/config.py):
  set of weights  `--weights NAME` (weights.COMBINER; default weights.DEFAULT) or a dev weights file
  shortlist       each molecule's first candidates by the ranker's score, the library off (shortlist.py)
  scorers         formula fit, contrastive ranker cosine, GLACIER, ICEBERG, fragments/losses, analogues, FLARE, APRIOR
  fusion & order  combiner (plus optional combiner_v2 / meta_reranker / ListNet), library matching (library_match.py),
                  ordering and ranked/v4 output writing (fusion.py)

  .venv/bin/python -I pipeline/isomer_rank/stage.py --candidates <run>/formula_to_isomer \\
        --spectra <run>/spectra --out <dir> [--profile wave_d | --weights NAME] [--no-library]
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline import config as CFG  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    RANKER_DIR,
    REFERENCE_DIR,
    combiner,
    fusion,
    library_match,
    score,
    scorers,
    shipped_ranker_file,
    shortlist,
)
from pipeline.isomer_rank import weights as W  # noqa: E402
from pipeline.isomer_rank.combiner import organism_exponent, read_weights  # noqa: E402,F401
from pipeline.isomer_rank.fusion import (  # noqa: E402,F401
    MAX_GUESSES,
    MOLECULE_SCHEMA,
    RANKED_SCHEMA,
    RANKED_SCHEMA_V1,
    RANKED_SCHEMA_V2_EVIDENCE,
    RANKED_SCHEMA_V2_SIMULATED,
    SOURCE,
    STATUSES,
    changed_seed_molecules,
)
from pipeline.isomer_rank.library_match import (  # noqa: E402,F401
    COMPATIBLE_ADDUCTS,
    E180_LIBRARY_POLICIES,
    LIBRARY_METRICS,
    LIBRARY_MODES,
    _pair_metric,
    library_cosines,
    library_matches,
    read_hide,
)
from pipeline.isomer_rank.scorers import fill_missing_cosines, ranker_text  # noqa: E402,F401
from pipeline.paths import lock, writes  # noqa: E402 (one writer per output directory)
from pipeline.spectra import resolve  # noqa: E402

VERSION = "4"
CONTRACT = "ranked/v4"
KEEP = 100
SPECTRA_COLUMNS = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
RANKER_COLUMNS = ["instrument_type", "collision_energy_ev"]
CHECKPOINT = RANKER_DIR / shipped_ranker_file()
CANDIDATE_COLUMNS = ["molecule_id", "formula_key", "formula_rank", "formula_llr", "key", "pmid_count", "patent_count", "n_taxa", *score.ANNOTATION_FLAGS]
OUTPUTS = ("ranked.parquet", "molecules.parquet", "record.json")

_STAGE_OPTION_KEYS = frozenset(s.key for s in CFG.OPTION_SPECS if s.stage_target == "isomer_rank")
_COMBINER_CFG_KEYS = (
    "centring", "pooling", "adduct_weights", "shortlist_strategy", "shortlist_pubchem", "shortlist_max_annotated",
    "npflag_before_shortlist", "npobt_before_shortlist", "shortlist_size", "shortlist_adaptive_threshold",
    "shortlist_large_size", "shortlist_annotated_quota", "npflag_shortlist_scale", "loss_weight_floor",
    "fragment_rules_v2", "ranker_combine", "ranker_instrument_override",
)


def _kw_for(fn, opts: dict) -> dict:
    """Slice `opts` to keyword arguments accepted by `fn`."""
    params = inspect.signature(fn).parameters
    return {k: opts[k] for k in params if k in opts}


# ------------------------------------------------------------------------------------------------------- the spectra


def usable_precursor(p) -> bool:
    """A precursor m/z the ranker can read: present, finite and positive (pipeline/formula/stage.py's own rule)."""
    try:
        x = float(p)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(x) and x > 0)


def read_spectra(path, molecules: list[str], ranker_columns: bool = False) -> dict:
    """The cleaned query spectra of `molecules` (sorted ids), flat: mol, adduct, off, mz, it, precursor_mz, counts."""
    names = pq.read_schema(path).names
    extra = [c for c in RANKER_COLUMNS if c in names] if ranker_columns else []
    t = pq.read_table(path, columns=SPECTRA_COLUMNS + extra, filters=[("molecule_id", "in", list(molecules))] if molecules else None)
    pos = {m: i for i, m in enumerate(molecules)}
    mids, adducts = t.column("molecule_id").to_pylist(), t.column("adduct").to_pylist()
    mz_col, it_col = t.column("ms2_mzs").to_pylist(), t.column("ms2_normalized_intensities").to_pylist()
    prec_col = t.column("precursor_mz").to_pylist()
    inst_col = t.column("instrument_type").to_pylist() if "instrument_type" in extra else [None] * t.num_rows
    ener_col = t.column("collision_energy_ev").to_pylist() if "collision_energy_ev" in extra else [None] * t.num_rows
    counts = {"rows": t.num_rows, "unknown_adduct": 0, "empty": 0, "sorted_here": 0, "dropped_peaks": 0}
    if ranker_columns:
        counts["no_usable_precursor"] = 0
    mol, add, mzs, its, prec, inst, ener = [], [], [], [], [], [], []
    seen = set()
    for mid, a, mz, it, p, ins, en in zip(mids, adducts, mz_col, it_col, prec_col, inst_col, ener_col):
        if mid not in pos:
            continue
        seen.add(mid)
        a = norm_adduct(a)
        if a not in ADDUCTS:
            counts["unknown_adduct"] += 1
            continue
        if ranker_columns and not usable_precursor(p):
            counts["no_usable_precursor"] += 1
            continue
        mz = np.asarray(mz if mz is not None else [], np.float64)
        it = np.asarray(it if it is not None else [], np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        if not ok.all():
            counts["dropped_peaks"] += int((~ok).sum())
            mz, it = mz[ok], it[ok]
        if len(mz) > 1 and (np.diff(mz) < 0).any():
            o = np.argsort(mz, kind="stable")
            mz, it = mz[o], it[o]
            counts["sorted_here"] += 1
        if len(mz) == 0:
            counts["empty"] += 1
        mol.append(pos[mid]); add.append(a); mzs.append(mz); its.append(it); prec.append(p); inst.append(ins); ener.append(en)
    missing = [m for m in molecules if m not in seen]
    if missing:
        raise ValueError(f"{path} holds no spectrum of {len(missing)} molecules of the candidates (e.g. {missing[:3]}); pass the spectra file the chain read")
    lens = np.array([len(x) for x in mzs], np.int64)
    prec_mz = np.array([float(p) if usable_precursor(p) else np.nan for p in prec], np.float64)
    out = {
        "mol": np.array(mol, np.int64), "adduct": add, "off": np.r_[0, np.cumsum(lens)].astype(np.int64),
        "mz": np.concatenate(mzs) if mzs else np.zeros(0), "it": np.concatenate(its) if its else np.zeros(0),
        "precursor_mz": prec_mz, "counts": counts,
    }
    if ranker_columns:
        out.update({"precursor": prec, "instrument": inst, "energies": ener, "ranker_columns": extra})
    return out


# ------------------------------------------------------------------------------------------------------------ helpers


def plain(o):
    """numpy scalars as JSON's own types."""
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"{type(o)} is not JSON serialisable")


def smiles_of(path: Path, rows: np.ndarray) -> np.ndarray:
    """The smiles of the given rows of candidates.parquet (sorted), read one row group at a time."""
    return column_of(path, rows, "smiles")


def column_of(path: Path, rows: np.ndarray, column: str) -> np.ndarray:
    """One column's values at the given rows of candidates.parquet (sorted), read one row group at a time."""
    f = pq.ParquetFile(path)
    out = np.empty(len(rows), object)
    a = 0
    for g in range(f.metadata.num_row_groups):
        b = a + f.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(rows, [a, b])
        if hi > lo:
            col = f.read_row_group(g, columns=[column]).column(column)
            out[lo:hi] = col.take(pa.array(rows[lo:hi] - a)).to_pylist()
        a = b
    return out


def _pick(opts: dict, keys: tuple[str, ...]) -> dict:
    return {k: opts[k] for k in keys}


def _resolve_stage_options(profile, explicit: dict) -> dict:
    """Merge optional `profile` defaults with explicit `stage.run()` option overrides."""
    unknown = sorted(k for k in explicit if k not in _STAGE_OPTION_KEYS)
    if unknown:
        raise TypeError(f"stage.run() got unexpected keyword argument(s): {', '.join(unknown)}")
    opts = {s.key: s.default for s in CFG.OPTION_SPECS if s.stage_target == "isomer_rank"}
    if profile is not None:
        pcfg = profile if isinstance(profile, CFG.PipelineConfig) else CFG.PipelineConfig.from_profile(profile)
        opts.update(pcfg.to_stage_kwargs(include_defaults=True))
    opts.update(explicit)
    return opts


def _times(*parts):
    parts = [p for p in parts if p is not None]
    return None if not parts else (parts[0] if len(parts) == 1 else np.prod(parts, axis=0))


# ------------------------------------------------------------------------------------------------------------ stage


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(
    candidates,
    spectra,
    out,
    reference=REFERENCE_DIR,
    hide=None,
    weights=None,
    q: float = score.Q,
    keep: int = KEEP,
    cutoff: float = score.CUTOFF,
    log=print,
    ranker=None,
    cosines=None,
    threads: int | None = None,
    processes: int | None = None,
    analogue_reference=None,
    analogue_hide=None,
    structures=None,
    simulations=None,
    glacier=None,
    simulation_cache=None,
    centring: str | None = None,
    pooling: str | None = None,
    adduct_weights: str | None = None,
    annotated_first: bool = False,
    embedding_library=None,
    obtainable=None,
    np_scores=None,
    *,
    profile: str | Path | CFG.PipelineConfig | None = None,
    glacier_instrument: str | None = None,
    allow_custom_glacier: bool = False,
    allow_custom_ranker: bool = False,
    extra_hides: dict[str, tuple[str | Path | bool | None, str | Path]] | None = None,
    virtual_np_index=None,
    virtual_scorer_fn=None,
    **options,
) -> dict:
    """The isomer ranking stage over `candidates` and `spectra`: writes ranked.parquet, molecules.parquet, and
    record.json under `out` and returns the record. All stack options from `pipeline/config.py` are accepted as keyword
    arguments or via `profile=` (explicit keyword arguments override profile values).

    Primary `hide=False` disables the reference library for the primary output while keeping `reference` available for
    `extra_hides` entries and `analogue`. Optional `extra_hides` (`{label: (hide_spec, target_out)}`) writes additional
    library-mode outputs in one pass reusing all pre-library in-memory scorers (`formula`, `cosine`, `GLACIER`,
    `ICEBERG`, `FLARE`, `frag`, `loss`, `ana`, `combiner_v2`, `APRIOR`): `hide_spec=False` runs nolib
    (`reference=None, hide=None`), `None` runs unhidden full `reference`, and a path runs `reference` with
    `hide=hide_spec`. The `analogue` term is NOT mutated by `extra_hides` (it always uses `analogue_hide` /
    `analogue_reference`, matching the repo's noref/twins/nolib convention)."""
    t0, timing = time.time(), {}

    explicit = dict(options)
    for k, v in (("weights", weights), ("centring", centring), ("pooling", pooling), ("adduct_weights", adduct_weights)):
        if v is not None:
            explicit[k] = v
    opts = _resolve_stage_options(profile, explicit)
    use_zero_prior_probe = bool(opts.get("shortlist_zero_prior_probe", False))
    primary_nolib, primary_hide = (True, None) if use_zero_prior_probe else fusion.normalize_primary_hide(hide)
    if use_zero_prior_probe:
        opts["deep_reach"], opts["virtual_np_kmax"], opts["batch_delta_net"] = False, 0, False
    extra_specs = fusion.validate_extra_hides(extra_hides, primary_out=Path(out), reference=reference)

    if int(keep) < 1:
        raise ValueError(f"keep {keep}: at least 1")
    if not 0.0 < float(q) < 1.0:
        raise ValueError(
            f"q {q}: the PubChem-only class's share is strictly between 0 and 1 (at 0 every PubChem-only candidate would score minus "
            "infinity, losing their order and their other terms); for the limit of a share of 0 use --annotated-first"
        )
    if np_scores is not None and not Path(np_scores).is_file():
        raise FileNotFoundError(f"{np_scores}: NP_Score sidecar file does not exist")
    if not isinstance(opts.get("batch_delta_net", False), (bool, np.bool_)):
        raise ValueError(f"batch_delta_net {opts.get('batch_delta_net')!r}: boolean required")
    vnp_kmax = int(opts.get("virtual_np_kmax") or 0)
    if not (0 <= vnp_kmax <= 2):
        raise ValueError(f"virtual_np_kmax {vnp_kmax}: integer in [0, 2]")
    if vnp_kmax > 0 and int(opts.get("virtual_np_min_place", 4)) < 3:
        raise ValueError(f"virtual_np_min_place {opts.get('virtual_np_min_place')}: integer >= 3 when active")
    use_deep_reach = bool(opts.get("deep_reach", False))
    if use_deep_reach and vnp_kmax > 0:
        raise ValueError("deep_reach=True and virtual_np_kmax > 0 are mutually exclusive (deep_reach already includes Track 2A vnp_1step)")
    if use_deep_reach:
        dr_kmax = int(opts.get("deep_reach_kmax", 2))
        if not (1 <= dr_kmax <= 2):
            raise ValueError(f"deep_reach_kmax {dr_kmax}: integer in [1, 2]")
        if int(opts.get("deep_reach_min_place", 4)) < 3:
            raise ValueError(f"deep_reach_min_place {opts.get('deep_reach_min_place')}: integer >= 3 when active")
        dr_s1 = str(opts.get("deep_reach_stage1_mode", "ens4"))
        if dr_s1 not in ("ens4", "flare_v2"):
            raise ValueError(f"deep_reach_stage1_mode {dr_s1!r}: one of ('ens4', 'flare_v2')")

    val_ref = None if (primary_nolib and not any(nh is not False for _, nh, _ in extra_specs)) else reference
    lib_v = library_match.validate_library_options(reference=val_ref, hide=primary_hide, **_kw_for(library_match.validate_library_options, opts))
    opts["library_min_matched"] = lib_v["library_min_matched"]
    opts["library_light_cutoff"] = lib_v["library_light_cutoff"]
    opts["library_light_precursor_mz"] = lib_v["library_light_precursor_mz"]
    opts["library_polarity_blend"] = lib_v["library_polarity_blend"]
    opts["library_min_linear_cosine"] = lib_v["library_min_linear_cosine"]
    opts["e180_high_gate_min_matched"] = lib_v["e180_high_gate_min_matched"]
    if lib_v["library_cutoff"] is not None:
        cutoff = float(lib_v["library_cutoff"])
    eff_e180_policy = lib_v["eff_e180_policy"]

    gv = fusion.validate_glacier_routing(opts)
    opts["glacier_batch_size"] = gv["glacier_batch_size"]
    eff_neg_null_energy = gv["eff_neg_null_energy"]

    fctx = fusion.validate_fusion_options(**_kw_for(fusion.validate_fusion_options, opts))
    eff_weights = fctx["weights"]
    meta_reranker_cfg, combiner_v2_cfg = fctx["meta_reranker_cfg"], fctx["combiner_v2_cfg"]
    aprior_obj, aprior_weight = fctx["aprior_obj"], fctx["aprior_weight"]
    listnet_cfg, use_flare, use_iceberg = fctx["listnet_cfg"], fctx["use_flare"], fctx["use_iceberg"]

    use_routed_glacier = (
        listnet_cfg is not None
        or (meta_reranker_cfg is not None and bool(meta_reranker_cfg.get("include_rich_glacier", True)))
        or opts["glacier_pos_checkpoint"] is not None or gv["has_pos_sims"] or opts["glacier_pos_cache"] is not None
        or opts["glacier_pos_mode"] != "mh" or gv["use_native_neg"] or bool(opts["glacier_energy_match"])
        or eff_neg_null_energy != "35ev" or opts["glacier_ion_loss_mode"] != "legacy"
        or opts["glacier_metric"] != "cosine" or opts["glacier_metric_scope"] != "all"
        or float(opts["glacier_entropy_weight"]) != 0.5
    )

    keep = int(keep)
    candidates, out = Path(candidates), Path(out)
    with contextlib.ExitStack() as _extra_locks:
        for _lbl, _nh, _tout in extra_specs:
            _extra_locks.enter_context(lock(_tout))
        out.mkdir(parents=True, exist_ok=True)
        for old in (*OUTPUTS, "base_shortlist_keys.parquet"):
            (out / old).unlink(missing_ok=True)
        c_record = json.loads((candidates / "record.json").read_text())
        if c_record.get("contract") != "candidates/v1":
            raise ValueError(f"{candidates} is not an isomer stage's output (contract {c_record.get('contract')}); run pipeline/formula_to_isomer/stage.py")
        spectra = resolve(spectra)
        spectra_sha256 = sha256(spectra)
        chain_sha256 = c_record["input"].get("spectra_sha256")
        if chain_sha256 is not None and chain_sha256 != spectra_sha256:
            raise ValueError(
                f"{spectra} is not the spectra file the chain read ({c_record['input'].get('spectra')}): its SHA-256 is {spectra_sha256[:12]}..., "
                f"the candidates' record names {chain_sha256[:12]}...; pass the spectra step's directory of the same run"
            )
        mols = pq.read_table(candidates / "molecules.parquet", columns=["molecule_id", "status"]).to_pandas()
        molecules = sorted(mols.molecule_id)
        if len(set(molecules)) != len(molecules):
            raise ValueError(f"{candidates}/molecules.parquet names a molecule twice")

        # Configure weight set & validate cross-artifact compatibility
        eff_w13c1_w, eff_w13c1_mode, eff_w13c1_wpub, w13c1_active = fusion.resolve_subformula_ranker_external_opts(opts)
        cfg = combiner.configure(eff_weights, molecules, q, log, **_pick(opts, _COMBINER_CFG_KEYS))
        cfg = fusion.validate_fusion_against_cfg(
            fctx, cfg, library_mode=opts["library_mode"], eff_e180_policy=eff_e180_policy,
            flare_mode=opts["flare_mode"], flare_adduct_weights=opts["flare_adduct_weights"],
            flare_v2_adduct_weights=opts["flare_v2_adduct_weights"],
            subformula_ranker_file=opts.get("subformula_ranker_file"), subformula_ranker_external_active=w13c1_active,
            subformula_ranker_h1_frac=float(opts.get("subformula_ranker_h1_frac", 0.0)), w13c1_extra_checkpoints=opts.get("w13c1_extra_checkpoints"),
        )
        if cosines is not None and "cosine" not in cfg.scorers:
            raise ValueError(f"a cosine cache is the ranker's; the set {cfg.name!r} has no ranker weight")
        if use_routed_glacier and ("glacier" not in cfg.scorers or cfg.glacier is None):
            raise ValueError(f"routed GLACIER options require a set with the glacier scorer; {cfg.name!r} has none")
        cfg, cosines = fusion.apply_custom_overrides(
            cfg, allow_custom_glacier=allow_custom_glacier, glacier_instrument=glacier_instrument, glacier=glacier,
            allow_custom_ranker=allow_custom_ranker, cosines=cosines, ranker_combine=opts["ranker_combine"],
        )
        if ranker is None:
            ranker = RANKER_DIR if (cfg.ranker or {}).get("ranker_files") else CHECKPOINT
        needs_kw = {
            **({"glacier_pos_checkpoint": opts["glacier_pos_checkpoint"]} if opts["glacier_pos_checkpoint"] is not None else {}),
            **({"glacier_neg_checkpoint": opts["glacier_neg_checkpoint"]} if opts["glacier_neg_checkpoint"] is not None else {}),
            **({"glacier_pos_simulations": opts["glacier_pos_simulations"]} if gv["has_pos_sims"] else {}),
            **({"glacier_neg_simulations": opts["glacier_neg_simulations"]} if gv["has_neg_sims"] else {}),
            **({"iceberg_replace": True} if (use_iceberg and opts["iceberg_mode"] == "replace") else {}),
        }
        combiner.refuse_missing(cfg, combiner.needs(cfg, ranker, cosines, glacier, simulations, simulation_cache, obtainable, **needs_kw))
        weights_file, w_info = (Path(eff_weights) if cfg.per_molecule else None), cfg.info
        if annotated_first and cfg.centring == shortlist.PROBABILITY:
            raise ValueError(
                f"the set {cfg.name!r} has the probability centring: its limit at a share of 0 would need other centring weights, and "
                "--annotated-first runs a set with the equal centring or without the fragment and analogue terms"
            )
        log(
            f"  set of weights: {cfg.name} ({', '.join(cfg.scorers)})"
            + (f", the {cfg.centring} centring" if cfg.centring else "")
            + ("; annotated candidates first (the limit of a PubChem-only share of 0)" if annotated_first else "")
        )

        # Read & deduplicate candidates
        t = pq.read_table(candidates / "candidates.parquet", columns=CANDIDATE_COLUMNS)
        mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string()))
        if mol.null_count:
            raise ValueError(f"{candidates}/candidates.parquet holds molecules its molecules.parquet does not list; re-run pipeline/formula_to_isomer/stage.py")
        mol = mol.to_numpy().astype(np.int64)
        if (np.diff(mol) < 0).any():
            raise ValueError(f"{candidates}/candidates.parquet is not in molecule_id order (the candidates/v1 contract)")
        keys = t.column("key").combine_chunks().cast(pa.string())
        if keys.null_count:
            raise ValueError(f"{candidates}/candidates.parquet holds a candidate without a key")
        ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
        _, first_idx = np.unique(mol * (int(ki.max()) + 1 if len(ki) else 1) + ki, return_index=True)
        rows = np.sort(first_idx)
        duplicates = len(mol) - len(rows)
        if duplicates:
            log(f"  {duplicates} candidates repeat a key within their molecule; the first of each is kept")
        mol = mol[rows]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys = keys.take(pa.array(rows))
        del t
        n_mol = len(molecules)
        timing["read_candidates"] = round(time.time() - t0, 1)
        log(f"isomer_rank: {len(rows):,} candidates of {n_mol:,} molecules ({timing['read_candidates']} s)")

        # Optional extra reference parquet overlay (opened ONCE before analogue / library / deep_reach / virtual_np)
        extra_ref_path = opts.get("extra_reference_parquet")
        extra_ref_info = None
        opened_ref = reference
        if extra_ref_path is not None:
            if not Path(extra_ref_path).is_file():
                raise FileNotFoundError(f"{extra_ref_path}: extra_reference_parquet does not exist")
            if reference is not None:
                from pipeline.isomer_rank.reference import Reference
                t_xref = time.time()
                base_ref = reference if isinstance(reference, Reference) else Reference(reference)
                opened_ref = base_ref.with_extra_parquet(extra_ref_path)
                extra_ref_info = dict(opened_ref.extra_parquet_info or {})
                timing["extra_reference_parquet"] = round(time.time() - t_xref, 2)
                log(
                    f"  extra_reference_parquet: +{extra_ref_info['added_spectra']:,} spectra, "
                    f"+{extra_ref_info['added_keys']:,} keys from {extra_ref_path} ({timing['extra_reference_parquet']} s)"
                )

        # Optional T27 0-isomer external library gap-fill overlay (loaded ONCE; queried ONLY on unpromoted molecules)
        extlib_path = opts.get("extlib_gapfill_parquet")
        extlib_ref = None
        extlib_load_info = None
        if extlib_path is not None:
            if not Path(extlib_path).is_file():
                raise FileNotFoundError(f"{extlib_path}: extlib_gapfill_parquet does not exist")
            if reference is not None:
                from pipeline.isomer_rank.reference import Reference
                t_egf = time.time()
                extlib_ref = Reference.from_parquet(extlib_path)
                extlib_load_info = dict(extlib_ref.extra_parquet_info or {})
                timing["extlib_gapfill_load"] = round(time.time() - t_egf, 2)
                log(
                    f"  extlib_gapfill_parquet: loaded {extlib_load_info['spectra']:,} spectra, "
                    f"{extlib_load_info['keys']:,} keys from {extlib_path} ({timing['extlib_gapfill_load']} s)"
                )

        # Read query spectra
        t1 = time.time()
        with_candidates = sorted(set(np.array(molecules, object)[np.unique(mol)].tolist())) if len(mol) else []
        spec = read_spectra(spectra, molecules)
        timing["read_spectra"] = round(time.time() - t1, 1)

        # All-row scorers: formula fit & ranker cosine
        scores = {"formula": scorers.formula_fit(col)}
        cos, spectral_info, without_cosine = None, None, None
        queries = {} if "emb" in cfg.scorers else None
        per_ckpt_cos: dict | None = {} if (listnet_cfg is not None or meta_reranker_cfg is not None or vnp_kmax > 0 or use_deep_reach) else None
        if "cosine" in cfg.scorers:
            cos, without_cosine, spectral_info = scorers.ranker_cosine(
                cfg.ranker, candidates, spectra, molecules, mol, rows, ki[rows], ranker, cosines, threads,
                processes, log, queries=queries, per_checkpoint=per_ckpt_cos,
            )
            timing["spectral"] = spectral_info["seconds"]
            if without_cosine.any():
                cfg, cos = combiner.no_cosine_rule(cfg, without_cosine, cos, mol)
                log(f"  {int(without_cosine.sum())} molecules have no cosine for any candidate: scored by the formula-only set's a and lambda")
            scores["cosine"] = cos

        # Prior, structure/annotation spreads, and shortlist
        t1 = time.time()
        ann = score.annotated(col)
        organism, organism_info = organism_exponent(weights_file, molecules)
        w_info["organism"] = organism_info
        share, share_info = None, None
        if {"np_annotated", "np_pubchem_only"} & set(cfg.scorers):
            from pipeline.isomer_rank import structure_prior
            t2 = time.time()
            values, np_src = structure_prior.resolve_np_scores(
                candidates / "candidates.parquet", rows, keys=keys, np_scores=np_scores, processes=processes or 1,
                smiles_loader=lambda idx: smiles_of(candidates / "candidates.parquet", idx),
            )
            wa, wp = float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"])
            share = structure_prior.share_spread(mol, ann, values, wa, wp)
            share_info = {
                "np_annotated": wa, "np_pubchem_only": wp, "before_shortlist": cfg.info["np_before_shortlist"],
                "rule": structure_prior.SHARE_RULE, "candidates": int(len(rows)),
                "without_a_value": int((~np.isfinite(values)).sum()), "np_source": np_src, "seconds": round(time.time() - t2, 1),
            }
            timing["natural_product_likeness_share"] = share_info["seconds"]
            log(f"  natural-product-likeness of {len(rows):,} candidates in {share_info['seconds']} s (the class-share form, source={np_src['source']})")
            del values

        flag, flag_np, flag_obt, flag_info = None, None, None, None
        if {"npflag", "npobt"} & set(cfg.scorers):
            from pipeline.isomer_rank import annotation_kind
            fl = annotation_kind.flagged(col)
            flag_np = annotation_kind.spread(ann, fl, cfg.weights["npflag"])
            flag = flag_np
            flag_info = {
                "npflag": float(cfg.weights["npflag"]), "before_shortlist": cfg.info["npflag_before_shortlist"],
                "rule": annotation_kind.RULE, "annotated": int(ann.sum()), "annotated_flagged": int((ann & fl).sum()),
            }
            log(f"  {flag_info['annotated_flagged']:,} of {flag_info['annotated']:,} annotated candidates in_coconut or in_taxonomy (npflag {flag_info['npflag']:.4f})")
            if "npobt" in cfg.scorers:
                table = Path(obtainable) if obtainable is not None else annotation_kind.default_table()
                ob = annotation_kind.obtainable(keys, table)
                flag_obt = annotation_kind.spread(ann, ob, cfg.weights["npobt"])
                flag = flag * flag_obt
                flag_info.update({
                    "npobt": float(cfg.weights["npobt"]),
                    "npobt_before_shortlist": cfg.info.get("npobt_before_shortlist", flag_info["before_shortlist"]),
                    "obtainable_rule": annotation_kind.OBTAINABLE_RULE, "table": str(table),
                    "annotated_obtainable": int((ann & ob).sum()),
                })
                log(f"  {flag_info['annotated_obtainable']:,} annotated candidates in two or more COCONUT collections and obtainable (npobt {flag_info['npobt']:.4f})")

        prior = score.prior(ann, mol, col["pmid_count"], col["patent_count"], cfg.lam, q, n_mol, n_taxa=col["n_taxa"], organism=organism, spread=_times(share, flag))
        first = ann if annotated_first else None

        short, centre, zero_prior_probe_info = None, None, None
        if use_zero_prior_probe and cfg.shortlist is None:
            raise ValueError(f"shortlist_zero_prior_probe requires a weight set with a shortlist scorer (got {cfg.name!r})")
        if cfg.shortlist is not None:
            sw = cfg.shortlist_weights
            flag_sl = _times(
                flag_np if (flag_info and flag_info["before_shortlist"]) else None,
                flag_obt if (flag_info and flag_info.get("npobt_before_shortlist", False)) else None,
            )
            if flag_sl is not None and cfg.npflag_shortlist_scale is not None and cfg.npflag_shortlist_scale < 1.0:
                flag_sl = flag_sl ** float(cfg.npflag_shortlist_scale)
            s1 = score.terms(
                ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"], sw["a"], sw["lambda"], q, n_mol,
                cosine=cos, b=sw["b"], n_taxa=col["n_taxa"], organism=organism,
                spread=_times(share if share_info and share_info["before_shortlist"] else None, flag_sl),
            )["score"]
            if cfg.shortlist_strategy == shortlist.STRATIFIED:
                short = shortlist.rows_stratified(
                    mol, s1, col["formula_rank"], ann,
                    n_pubchem=cfg.shortlist_pubchem if cfg.shortlist_pubchem is not None else shortlist.DEFAULT_PUBCHEM,
                    all_annotated=True, max_annotated=cfg.shortlist_max_annotated,
                )
            else:
                short = shortlist.rows(
                    mol, s1, col["formula_rank"], cfg.shortlist, first=first,
                    adaptive_threshold=cfg.shortlist_adaptive_threshold, large_n=cfg.shortlist_large_size,
                    annotated=ann if cfg.shortlist_annotated_quota is not None else None,
                    annotated_quota=cfg.shortlist_annotated_quota,
                )
            if use_zero_prior_probe:
                short, s1, zero_prior_probe_info = shortlist.apply_zero_prior_probe(out_dir=out, molecules=molecules, mol=mol, keys=keys, short_base=short, sw=sw, formula_llr=col["formula_llr"], formula_rank=col["formula_rank"], cos=cos, k=cfg.shortlist, adaptive_threshold=cfg.shortlist_adaptive_threshold, large_n=cfg.shortlist_large_size, log=log)
            if {"frag", "loss", "ana", "emb"} & set(cfg.scorers):
                centre = shortlist.centring_weights(mol, short, s1, cfg.centring)
            del s1
        timing["score"] = round(time.time() - t1, 1)

        # Shortlist scorers: GLACIER, ICEBERG, fragments/losses, analogues, embedding analogues, NP term
        sim_info = frag_info = ana_info = emb_info = np_info = None
        rich_out: dict | None = {} if (listnet_cfg is not None or (meta_reranker_cfg is not None and bool(meta_reranker_cfg.get("include_rich_glacier", True)))) else None
        if "glacier" in cfg.scorers:
            if use_iceberg and opts["iceberg_mode"] == "replace":
                scores["glacier"] = np.full(len(mol), np.nan, dtype=np.float64)
            else:
                procs = processes or len(os.sched_getaffinity(0))
                from pipeline.isomer_rank import simulated as sim_module
                stores = sim_module.default_stores() if simulations is None else list(simulations)
                cache = sim_module.default_cache() if simulation_cache is None else (
                    None if (isinstance(simulation_cache, (bool, np.bool_)) and not bool(simulation_cache)) else Path(simulation_cache)
                )
                if use_routed_glacier:
                    scores["glacier"], g_info = scorers.glacier_routed(
                        cfg.glacier, candidates, spectra, molecules, mol, rows, short, stores, glacier, procs, log,
                        cache=cache, pos_checkpoint=opts["glacier_pos_checkpoint"], pos_simulations=opts["glacier_pos_simulations"],
                        pos_instrument=opts["glacier_pos_instrument"], pos_cache=opts["glacier_pos_cache"], pos_mode=opts["glacier_pos_mode"],
                        neg_checkpoint=opts["glacier_neg_checkpoint"], neg_simulations=opts["glacier_neg_simulations"],
                        neg_instrument=opts["glacier_neg_instrument"], neg_cache=opts["glacier_neg_cache"], neg_mode=opts["glacier_neg_mode"],
                        neg_null_energy=eff_neg_null_energy, energy_match=bool(opts["glacier_energy_match"]),
                        null_energy=opts["glacier_null_energy"], merge_mode=opts["glacier_merge_mode"],
                        metric=opts["glacier_metric"], metric_scope=opts["glacier_metric_scope"],
                        entropy_weight=float(opts["glacier_entropy_weight"]), rich_out=rich_out,
                        batch_size=opts["glacier_batch_size"], ion_loss_mode=opts["glacier_ion_loss_mode"],
                    )
                else:
                    scores["glacier"], g_info = scorers.glacier_cosine(
                        cfg.glacier, candidates, spectra, molecules, mol, rows, short, stores, glacier, procs, log,
                        cache=cache, batch_size=opts["glacier_batch_size"],
                    )
                c_w = cfg.weights["glacier"]
                sim_info = {
                    "c": float(c_w) if np.ndim(c_w) == 0 else "per molecule", "top": cfg.shortlist, **g_info,
                    **({"shortlist_strategy": cfg.shortlist_strategy, "shortlist_rows": int(len(short))} if cfg.shortlist_strategy == shortlist.STRATIFIED else {}),
                    "provenance": W.COMBINER[combiner.holder("c")].get("provenance") if combiner.holder("c") else None,
                }
                timing["simulated"] = sim_info["seconds"]

        iceberg_info, raw_ice_short = None, None
        raw_glacier_before_iceberg = scores["glacier"].copy() if ((combiner_v2_cfg is not None or meta_reranker_cfg is not None) and "glacier" in scores) else None
        if use_iceberg:
            raw_ice_short, iceberg_info = fusion.score_iceberg_channel(
                candidates=candidates, spectra=spectra, molecules=molecules, mol=mol, rows=rows, keys=keys, short=short,
                scores=scores, smiles_loader=smiles_of, combiner_v2_cfg=combiner_v2_cfg,
                threads=threads, processes=processes, log=log, **_kw_for(fusion.score_iceberg_channel, opts),
            )
            timing["iceberg"] = iceberg_info["seconds"]

        if {"frag", "loss", "ana", "batch"} & set(cfg.scorers):
            fspec, of_mol, fcounts = scorers.query_spectra(spectra, molecules)
        if {"frag", "loss"} & set(cfg.scorers):
            t1 = time.time()
            scores["frag"], scores["loss"], frag_info = scorers.fragments(
                candidates, rows, mol, short, centre, col["formula_key"], fspec, of_mol, cfg.shortlist,
                cfg.eps["frag"], processes, log, water=cfg.eps.get("frag_water", 0), rules_v2=bool(cfg.eps.get("frag_rules_v2", False)),
            )
            f_w, l_w = cfg.weights["frag"], cfg.weights["loss"]
            frag_info.update({
                "f": f_w if np.ndim(f_w) == 0 else "per molecule", "l": l_w if np.ndim(l_w) == 0 else "per molecule",
                "spectra_counts": fcounts, "centring": cfg.centring,
                **({"shortlist_strategy": cfg.shortlist_strategy} if cfg.shortlist_strategy == shortlist.STRATIFIED else {}),
            })
            timing["fragment"] = round(time.time() - t1, 1)
        if "ana" in cfg.scorers:
            t1 = time.time()
            a_ref = analogue_reference if analogue_reference is not None else (opened_ref if opened_ref is not None else REFERENCE_DIR)
            scores["ana"], ana_info = scorers.analogues(
                candidates, rows, mol, short, centre, col["formula_key"], keys.to_numpy(zero_copy_only=False), molecules,
                fspec, of_mol, a_ref, analogue_hide, structures, cfg.shortlist, cfg.eps["ana"], processes, log, form=cfg.eps.get("ana_form"),
            )
            an_w = cfg.weights["ana"]
            ana_info.update({
                "an": an_w if np.ndim(an_w) == 0 else "per molecule", "centring": cfg.centring,
                **({"shortlist_strategy": cfg.shortlist_strategy} if cfg.shortlist_strategy == shortlist.STRATIFIED else {}),
            })
            timing["analogue"] = round(time.time() - t1, 1)
        if "emb" in cfg.scorers:
            t1 = time.time()
            scores["emb"], emb_info = scorers.embedding_analogues(
                candidates, rows, mol, short, centre, col["formula_key"], keys.to_numpy(zero_copy_only=False),
                molecules, queries, embedding_library, analogue_hide, structures, cfg.eps["emb"], log,
            )
            e_w = cfg.weights["emb"]
            emb_info.update({"e": e_w if np.ndim(e_w) == 0 else "per molecule", "centring": cfg.centring})
            timing["embedding_analogue"] = round(time.time() - t1, 1)
        if "np" in cfg.scorers:
            from pipeline.isomer_rank import structure_prior
            t1 = time.time()
            values, np_src = structure_prior.resolve_np_scores(
                candidates / "candidates.parquet", rows[short], keys=keys.take(pa.array(short)), np_scores=np_scores,
                processes=processes or 1, smiles_loader=lambda idx: smiles_of(candidates / "candidates.parquet", idx),
            )
            prior = prior + structure_prior.term(mol, short, values, cfg.weights["np"])
            np_w = cfg.weights["np"]
            np_info = {
                "np": float(np_w) if np.ndim(np_w) == 0 else "per molecule", "rule": structure_prior.TERM_RULE,
                "rows": int(len(short)), "np_source": np_src, "without_a_value": int((~np.isfinite(values)).sum()),
                "seconds": round(time.time() - t1, 1),
            }
            timing["natural_product_likeness"] = np_info["seconds"]
            log(f"  natural-product-likeness of {len(short):,} shortlisted candidates in {np_info['seconds']} s (source={np_src['source']})")

        # Optional FLARE v1/v2, APRIOR, and batch channels
        flare_info = aprior_info = batch_info = None
        raw_ranker_cos_before_flare = scores["cosine"].copy() if ((combiner_v2_cfg is not None or meta_reranker_cfg is not None) and "cosine" in scores) else None
        raw_fl_v1_short = raw_fl_v2_short = aprior_centered_short = None
        if use_flare:
            raw_fl_v1_short, raw_fl_v2_short, flare_info, timing["flare"] = fusion.score_flare_channels(
                candidates=candidates, spectra=spectra, molecules=molecules, mol=mol, rows=rows, keys=keys, short=short,
                n_mol=n_mol, cfg=cfg, scores=scores, ann=ann, col=col, q=q, organism=organism, spread=_times(share, flag),
                first=first, without_cosine=without_cosine, read_spectra_fn=read_spectra, smiles_loader=smiles_of,
                combiner_v2_cfg=combiner_v2_cfg, spectra_sha256=spectra_sha256, threads=threads, processes=processes, log=log,
                **_kw_for(fusion.score_flare_channels, opts),
            )
        if aprior_obj is not None:
            aprior_centered_short, aprior_info, timing["aprior"] = fusion.score_aprior_channel(
                aprior_obj=aprior_obj, combiner_v2_cfg=combiner_v2_cfg, aprior_weight=aprior_weight,
                candidates=candidates, rows=rows, mol=mol, short=short, spec=spec, n_mol=n_mol,
                smiles_loader=smiles_of, processes=processes, log=log,
            )
        if "batch" in cfg.scorers:
            t1 = time.time()
            _, first_pass = combiner.combine(cfg, prior, {**scores, "batch": np.zeros(len(mol))}, mol, without_cosine)
            perm0, _ = combiner.order(cfg, mol, first_pass, col["formula_rank"], None, cutoff, short=short, first=first)
            scores["batch"], batch_info = scorers.batch(
                candidates, rows, mol, perm0, n_mol, col["formula_key"], keys.to_numpy(zero_copy_only=False),
                fspec, of_mol, cfg.eps["batch"], processes, log,
            )
            b_w = cfg.weights["batch"]
            batch_info.update({"ba": b_w if np.ndim(b_w) == 0 else "per molecule"})
            timing["batch"] = round(time.time() - t1, 1)
            del first_pass, perm0

        # Combiner + optional Wave D combiner_v2 / APRIOR (with optional Subformula-Ranker inside combiner_v2)
        s, total = combiner.combine(cfg, prior, scores, mol, without_cosine)
        s["prior"], s["score"] = prior, total
        term = s["simulated"] if s["simulated"] is not None else np.full(len(mol), np.nan)
        raw_sfr_short, subformula_info, sfr_cv2_secs = fusion.maybe_score_subformula_ranker_for_cv2(
            combiner_v2_cfg=combiner_v2_cfg, opts=opts, candidates=candidates, spectra=spectra, molecules=molecules,
            mol=mol, rows=rows, short=short, n_mol=n_mol, s=s, read_spectra_fn=read_spectra, smiles_loader=smiles_of, log=log,
        )
        if sfr_cv2_secs is not None:
            timing["subformula_ranker"] = sfr_cv2_secs
        cv2_out: dict = {}
        combiner_v2_info, cv2_secs = fusion.apply_combiner_v2_and_aprior(
            combiner_v2_cfg=combiner_v2_cfg, combiner_v2_path=fctx["combiner_v2_path"], combiner_v2_sha=fctx["combiner_v2_sha"],
            s=s, prior=prior, total=total, mol=mol, short=short, n_mol=n_mol, spec=spec, scores=scores,
            raw_ranker_cos_before_flare=raw_ranker_cos_before_flare, raw_glacier_before_iceberg=raw_glacier_before_iceberg,
            raw_fl_v1_short=raw_fl_v1_short, raw_fl_v2_short=raw_fl_v2_short, raw_ice_short=raw_ice_short,
            raw_subformula_ranker_short=raw_sfr_short,
            without_cosine=without_cosine, aprior_centered_short=aprior_centered_short, aprior_weight=aprior_weight,
            cv2_out=cv2_out, log=log,
        )
        if cv2_secs is not None:
            timing["spectral_combiner_v2"] = cv2_secs

        # Optional W13-C1 Subformula-Ranker external variance-locked blend (opt-in when NOT routed inside combiner_v2)
        if w13c1_active and raw_sfr_short is None:
            from pipeline.subformula_ranker.scorer import apply_stage_subformula_ranker
            subformula_info, timing["subformula_ranker"] = apply_stage_subformula_ranker(
                ckpt_path=opts["subformula_ranker_file"], extra_ckpt_paths=opts.get("w13c1_extra_checkpoints"), weight=eff_w13c1_w,
                h1_frac=float(opts.get("subformula_ranker_h1_frac", 0.25)), candidates_dir=candidates,
                spectra_path=spectra, molecules=molecules, mol=mol, rows=rows, short=short, n_mol=n_mol,
                prior=prior, s=s, cv2_out=cv2_out, read_spectra_fn=read_spectra, smiles_loader=smiles_of,
                ann=ann,
                per_candidate_formula=bool(opts.get("w13c1_use_per_candidate_formula", False)),
                infer_missing_adduct=bool(opts.get("w13c1_infer_missing_adduct", False)),
                cond_weight_mode=eff_w13c1_mode,
                weight_pubchem=eff_w13c1_wpub,
                log=log,
            )

        # Library matching, optional meta_reranker & Wave 2 ListNet, ordering & output writing (primary + optional extra_hides)
        if use_zero_prior_probe:
            prior, first = shortlist.finalize_zero_prior_probe_scores(s, prior, short, len(mol)), None
        base_score = s["score"]
        if opened_ref is reference and reference is not None and extra_specs and any(nh is not False for _, nh, _ in extra_specs):
            from pipeline.isomer_rank.reference import Reference
            opened_ref = reference if isinstance(reference, Reference) else Reference(reference)

        finalize_common = dict(
            base_score=base_score, s=s, term=term, contract=CONTRACT, version=VERSION, outputs=OUTPUTS, cfg=cfg, opts=opts,
            fctx=fctx, eff_e180_policy=eff_e180_policy, q=q, annotated_first=annotated_first, cutoff=cutoff, keep=keep,
            candidates=candidates, c_record=c_record, spectra=spectra, spectra_sha256=spectra_sha256, chain_sha256=chain_sha256,
            weights_file=weights_file, cosines=cosines, ranker=ranker, molecules=molecules, mols=mols, mol=mol, rows=rows,
            keys=keys, col=col, n_mol=n_mol, short=short, first=first, spec=spec, scores=scores, cos=cos,
            per_ckpt_cos=per_ckpt_cos, raw_ranker_cos_before_flare=raw_ranker_cos_before_flare,
            raw_glacier_before_iceberg=raw_glacier_before_iceberg, rich_out=rich_out, raw_fl_v1_short=raw_fl_v1_short,
            raw_fl_v2_short=raw_fl_v2_short, raw_ice_short=raw_ice_short, without_cosine=without_cosine, prior=prior,
            w_info=w_info, sim_info=sim_info, spectral_info=spectral_info, frag_info=frag_info, ana_info=ana_info,
            np_info=np_info, share_info=share_info, flag_info=flag_info, emb_info=emb_info, batch_info=batch_info,
            flare_info=flare_info, iceberg_info=iceberg_info, combiner_v2_info=combiner_v2_info, aprior_info=aprior_info,
            with_candidates=with_candidates, duplicates=duplicates, ann=ann, base_timing=timing, smiles_loader=smiles_of,
            plain_fn=plain, kw_for_fn=_kw_for, glacier=glacier, cv2_new_sp_short=cv2_out.get("new_sp_short"),
            eff_neg_null_energy=eff_neg_null_energy, threads=threads, processes=processes,
            virtual_np_index=virtual_np_index, virtual_scorer_fn=virtual_scorer_fn, bdn_cache={},
            extlib_ref=extlib_ref, extlib_load_info=extlib_load_info, log=log,
        )
        record = fusion.finalize_and_write_mode(
            target_out=out, mode_reference=(None if primary_nolib else opened_ref), mode_hide=primary_hide, t0=t0, **finalize_common,
        )
        if extra_ref_info is not None or subformula_info is not None or zero_prior_probe_info is not None:
            if extra_ref_info is not None:
                record["input"]["extra_reference_parquet"] = extra_ref_info
            if subformula_info is not None:
                record["input"]["subformula_ranker"] = subformula_info
            if zero_prior_probe_info is not None:
                record["input"]["shortlist_zero_prior_probe"] = zero_prior_probe_info
            (out / "record.json").write_text(json.dumps(record, indent=1, default=plain) + "\n")
        for label, norm_hide, target_out in extra_specs:
            m_ref = None if norm_hide is False else opened_ref
            m_hide = None if norm_hide in (False, None) else norm_hide
            log(f"  extra_hides[{label}]: finalizing -> {target_out} (reference={'off' if m_ref is None else 'on'}, hide={m_hide})")
            ex_rec = fusion.finalize_and_write_mode(target_out=target_out, mode_reference=m_ref, mode_hide=m_hide, t0=time.time(), **finalize_common)
            if (extra_ref_info is not None and m_ref is not None) or subformula_info is not None:
                if extra_ref_info is not None and m_ref is not None:
                    ex_rec["input"]["extra_reference_parquet"] = extra_ref_info
                if subformula_info is not None:
                    ex_rec["input"]["subformula_ranker"] = subformula_info
                (Path(target_out) / "record.json").write_text(json.dumps(ex_rec, indent=1, default=plain) + "\n")
        return record


def read_ranked(out, columns=None) -> pa.Table:
    """ranked.parquet of a stage output, checked against the contract (ranked/v4, v1, or v2)."""
    out = Path(out)
    if not (out / "record.json").exists():
        raise FileNotFoundError(f"{out} holds no complete isomer_rank output (no record.json); run pipeline/isomer_rank/stage.py")
    t = pq.read_table(out / "ranked.parquet")
    schema = t.schema.remove_metadata()
    if schema in (RANKED_SCHEMA_V1, RANKED_SCHEMA_V2_EVIDENCE, RANKED_SCHEMA_V2_SIMULATED):
        t = pa.table({f.name: (t.column(f.name) if f.name in schema.names else pa.nulls(t.num_rows, f.type)) for f in RANKED_SCHEMA}, schema=RANKED_SCHEMA)
    elif schema != RANKED_SCHEMA:
        raise ValueError(f"{out}/ranked.parquet does not have the {CONTRACT} schema (or that of ranked/v1 or v2)")
    d = t.select(["molecule_id", "rank", "key"]).to_pandas()
    mid = d.molecule_id.to_numpy(object)
    new = np.r_[True, mid[1:] != mid[:-1]] if len(d) else np.zeros(0, bool)
    expect = np.arange(len(d)) - np.maximum.accumulate(np.where(new, np.arange(len(d)), 0)) + 1
    if len(d) and ((mid[1:] < mid[:-1]).any() or not np.array_equal(d["rank"].to_numpy(), expect) or d.duplicated(["molecule_id", "key"]).any()):
        raise ValueError(f"{out}/ranked.parquet breaks the ranked order (molecule_id, then rank 1, 2, ...) or repeats a key within a molecule")
    return t if columns is None else t.select(columns)


# ------------------------------------------------------------------------------------------------------------ CLI


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--candidates", required=True, help="the isomer stage's output directory (pipeline/formula_to_isomer/stage.py --out)")
    ap.add_argument("--spectra", required=True, help="the spectra step's output directory of the chain, or the cleaned file it read")
    ap.add_argument("--out", required=True, help="the output directory")
    CFG.add_profile_args(ap)
    weights_args(ap)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--reference", default=str(REFERENCE_DIR), help="the reference file's directory (default %(default)s)")
    g.add_argument("--no-library", action="store_true", help="run without the reference file: no library cosine, nothing promoted")
    ap.add_argument("--ranker", default=None, help=f"the ranker's checkpoint (default {CHECKPOINT}); or directory for multi-checkpoint sets ({RANKER_DIR})")
    ap.add_argument("--cosines", default=None, help="dev readings only: the candidates' cosine cache (pipeline/isomer_rank/cosine_cache.py)")
    ap.add_argument("--glacier", default=None, help="GLACIER's release checkpoint (default build/glacier/glacier_msg.ckpt)")
    ap.add_argument("--simulations", nargs="*", default=None, help="GLACIER's stores of simulations, read before simulating (default: this box's)")
    cache_args(ap)
    ap.add_argument("--structures", default=None, help="the analogue term: the library molecules' fingerprints (default analogue.py's STRUCTURES_FILE)")
    obtainable_args(ap)
    ap.add_argument("--np-scores", default=None, help="optional precomputed np_scores.parquet sidecar (key or smiles -> np_score)")
    ap.add_argument("--hide", default=None, help="dev readings only: (molecule_id, observation_key) of reference spectra to hide per molecule")
    ap.add_argument("--keep", type=int, default=KEEP, help="candidates written per molecule (default %(default)s)")
    ap.add_argument("--threads", type=int, default=None, help="the ranker: torch threads (default: this process's CPUs)")
    ap.add_argument("--processes", type=int, default=None, help="the ranker's fingerprint processes, GLACIER/ICEBERG workers (default: this process's CPUs)")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    pcfg = CFG.PipelineConfig.from_args(a)
    stage_kw = pcfg.to_stage_kwargs(include_defaults=True)
    run(
        a.candidates, a.spectra, a.out, None if a.no_library else a.reference, a.hide,
        stage_kw.pop("weights"), score.Q, a.keep, score.CUTOFF,
        ranker=a.ranker, cosines=a.cosines, threads=a.threads, processes=a.processes,
        analogue_reference=a.reference, structures=a.structures, simulations=a.simulations,
        glacier=a.glacier, simulation_cache=cache_choice(a), obtainable=a.obtainable,
        np_scores=a.np_scores, **stage_kw,
    )


def weights_args(ap) -> None:
    """--weights NAME | FILE (the stage's, run.py's and submission.py's)."""
    ap.add_argument("--weights", default=None, help="set of weights: shipped set name, shipped sets joined by '+', or dev weights parquet")


def share_args(ap) -> None:
    """--q Q and --annotated-first (shared helper for evaluation scripts)."""
    ap.add_argument("--q", type=float, default=None, help="the ranking stage's PubChem-only class share, strictly between 0 and 1 (default: one third)")
    ap.add_argument("--annotated-first", action="store_true", help="the ranking stage's limit of a share of 0: annotated candidates first (off by default)")


def obtainable_args(ap) -> None:
    """--obtainable FILE (the stage's, run.py's and submission.py's)."""
    ap.add_argument("--obtainable", default=None, help="npobt's table of keys (default the built inputs' isomer_rank/coconut_obtainable.parquet)")


def cache_args(ap) -> None:
    """--simulation-cache DIR and --no-simulation-cache (the stage's, run.py's, submission.py's and the readings')."""
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--simulation-cache", default=None, help="GLACIER's cache: read first, appended to (default: build/glacier/cache/MH_35eV on this box)")
    g.add_argument("--no-simulation-cache", action="store_true", help="neither read nor append to GLACIER's cache")


def cache_choice(a):
    """run()'s simulation_cache from cache_args: None (the default), False or the directory."""
    return False if a.no_simulation_cache else a.simulation_cache


if __name__ == "__main__":
    main()
