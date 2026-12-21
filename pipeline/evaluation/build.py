"""Build the six evaluation datasets from source records (pipeline/evaluation/README.md).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/evaluation/build.py --inputs INPUTS.json [--out build/evaluation]
        [--processes N]

INPUTS.json names every shared input by its real path (read-only): competition_train, cleaned_library, pool,
msg_labels, msg_split, frozen_dir, casmi2022_archive, casmi2017_dir, tims_plant, boku, cembio, massbank_msp,
tuebingen, mona_dir, multiplex_dir, casmi2022_legacy_molecules, casmi2022_reads_log. Every file is hashed into the
definition hashes.

Writes, under --out (never overwriting a completed directory):
  <dataset>/<definition_hash>/   one directory per dataset: manifest.json, definition.json, census, population and
                                 answers (judge side), acquisitions and their peaks, query selections and queries/
                                 (model side), splits, exposure, manifests/ (identity, twin, reference-subset and
                                 source-provenance exclusions), subsets/ (named exposure-restricted subsets), summary.json
  _global/<global_hash>/         the identity registry, global groups with folds, scaffold and source groups, the
                                 deduplicated combined population, overlap and reconciliation tables, scaffold report
  _builds/<build_hash>.json      the build record: inputs, code, definitions, every directory written, timings
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

from pipeline.evaluation import BUILD_OUT as BUILD, BUILD_VERSION, DATASETS, DEFINITIONS, PACKAGE, ROOT  # noqa: E402
from pipeline.evaluation import enrollment as EN  # noqa: E402
from pipeline.evaluation import exposure as EX  # noqa: E402
from pipeline.evaluation import splits as SP  # noqa: E402
from pipeline.evaluation import views as VW  # noqa: E402
from pipeline.evaluation.identity import InchikeyResolver, load_protected  # noqa: E402
from pipeline.evaluation.organizer_identity import IDENTITY_VERSION, SOURCE as METRIC_SOURCE, check_rdkit  # noqa: E402
from pipeline.evaluation.provenance import (HashCache, ImmutableDir, code_digests, git_state, json_digest, runtime,  # noqa: E402
                                            sha256_text, utc_now)
from pipeline.evaluation.sources import casmi2017, casmi2022, competition, public_np, tims_bench  # noqa: E402

ADAPTER_DATASET = {"enveda_np_examples": "enveda_natural_products", "gnps_timstof": "gnps_timstof_stress", "timsbench_plant": "timsbench_plant_standards",
                   "mona": "public_natural_products", "boku": "public_natural_products", "massbank_cyanometdb": "public_natural_products",
                   "tuebingen": "public_natural_products", "cembio": "public_natural_products", "casmi2022": "casmi2022_transfer",
                   "casmi2017": "casmi2017"}
AUDIT = {"enveda_natural_products": (250, 176), "timsbench_plant_standards": (39, 28), "public_natural_products": (3760, 3677),
         "casmi2022_transfer": (497, 493), "gnps_timstof_stress": (8834, 8404), "casmi2017": (170, 168)}
CLEAN_MODULES = ["clean/chem.py", "clean/readers.py", "clean/adducts.py", "clean/energy.py", "clean/instruments.py", "clean/peaks.py", "clean/casmi2022.py"]
REQUIRED_INPUTS = ["competition_train", "cleaned_library", "pool", "msg_labels", "msg_split", "frozen_dir", "casmi2022_archive", "casmi2017_dir",
                   "tims_plant", "boku", "cembio", "massbank_msp", "tuebingen", "mona_dir", "multiplex_dir", "casmi2022_legacy_molecules",
                   "casmi2022_reads_log"]


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_definitions():
    common = json.loads((DEFINITIONS / "common.json").read_text())
    defs = {d: json.loads((DEFINITIONS / f"{d}.json").read_text()) for d in DATASETS}
    return common, defs


def input_files(inputs: dict) -> dict:
    """Every file the build reads, by role."""
    p = {k: Path(v) for k, v in inputs.items()}
    files = {k: p[k] for k in ("competition_train", "cleaned_library", "pool", "msg_labels", "msg_split", "casmi2022_archive", "tims_plant",
                               "boku", "cembio", "massbank_msp", "tuebingen", "casmi2022_legacy_molecules", "casmi2022_reads_log")}
    for name in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "tier2.json"):
        files[f"frozen/{name}"] = p["frozen_dir"] / name
    for name in (casmi2017.SOLUTIONS, casmi2017.SUMMARY_1_45, *casmi2017.ARCHIVES.values()):
        files[f"casmi2017/{name}"] = p["casmi2017_dir"] / name
    for export in public_np.MONA:
        files[f"mona/{export}"] = p["mona_dir"] / f"MoNA-export-{export}-msp.zip"
    for f in sorted(p["multiplex_dir"].glob("MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-*.mgf")):
        files[f"multiplex/{f.name}"] = f
    return files


def read_sources(inputs: dict, hashes: dict):
    """(acquisition records by adapter, challenge rows by adapter, side tables)."""
    p = {k: Path(v) for k, v in inputs.items()}
    recs, challenges, side = {}, {}, {}
    log("reading competition train rows (Enveda, GNPS timsTOF)")
    sel = competition.select_rows(p["competition_train"])
    side["gnps_instrument_rule"] = sel["instrument_rule"]
    for adapter in ("enveda_np_examples", "gnps_timstof"):
        recs[adapter] = list(competition.records(p["competition_train"], hashes["competition_train"], adapter, sel[adapter]))
    log("reading TIMS-Bench plant standards")
    recs["timsbench_plant"] = list(tims_bench.records(p["tims_plant"], hashes["tims_plant"]))
    log("reading public natural-product collections")
    recs["mona"] = [r for export in public_np.MONA for r in public_np.mona_records(p["mona_dir"] / f"MoNA-export-{export}-msp.zip",
                                                                                    hashes[f"mona/{export}"], export)]
    recs["boku"] = list(public_np.boku_records(p["boku"], hashes["boku"]))
    recs["massbank_cyanometdb"] = list(public_np.cyanometdb_records(p["massbank_msp"], hashes["massbank_msp"]))
    recs["tuebingen"] = list(public_np.tuebingen_records(p["tuebingen"], hashes["tuebingen"]))
    recs["cembio"] = list(public_np.cembio_records(p["cembio"], hashes["cembio"]))
    log("reading CASMI 2022 runs and key")
    ch, acq, per_row = casmi2022.records(p["casmi2022_archive"], hashes["casmi2022_archive"])
    challenges["casmi2022"], recs["casmi2022"], side["casmi2022_matching"] = ch, acq, per_row
    log("reading CASMI 2017 challenges")
    c17 = {name.split("/", 1)[1]: hashes[name] for name in hashes if name.startswith("casmi2017/")}
    ch, acq, ext = casmi2017.records(p["casmi2017_dir"], c17)
    challenges["casmi2017"], recs["casmi2017"], side["casmi2017_extraction"] = ch, acq, ext
    return recs, challenges, side


def records_frame(recs: dict) -> tuple[pd.DataFrame, dict]:
    """One frame of every acquisition record with its dataset and stable acquisition id; peaks kept aside."""
    rows, peaks = [], {}
    for adapter, rs in recs.items():
        for r in rs:
            aid = "a-" + sha256_text(f"{r['raw_sha256']}|{r['locator']}")[:20]
            peaks[aid] = (np.asarray(r["mz"], float), np.asarray(r["intensity"], float))
            rows.append({**{k: v for k, v in r.items() if k not in ("mz", "intensity")}, "acquisition_id": aid,
                         "dataset_id": ADAPTER_DATASET[adapter]})
    df = pd.DataFrame(rows)
    if df["acquisition_id"].duplicated().any():
        raise ValueError("duplicate acquisition ids (locators must be unique)")
    return df, peaks


def challenges_frame(challenges: dict) -> pd.DataFrame:
    rows = []
    for adapter, cs in challenges.items():
        for c in cs:
            rows.append({**c, "extra": json.dumps(c["extra"], sort_keys=True, default=str), "dataset_id": ADAPTER_DATASET[adapter]})
    return pd.DataFrame(rows)


def _list_str(v):
    return ";".join(v) if isinstance(v, (list, tuple)) else v


def _parquet_ready(df: pd.DataFrame) -> pd.DataFrame:
    """Columns arrow can store deterministically: key lists joined, mixed-object columns to strings."""
    out = df.copy()
    for c in out.columns:
        if c in ("record_keys",):
            out[c] = out[c].map(_list_str)
        elif c == "energy_ev":
            out[c] = out[c].map(lambda v: [float(x) for x in v] if v is not None and not (isinstance(v, float) and np.isnan(v)) else None)
        elif out[c].dtype == object:
            vals = [v for v in out[c] if v is not None and not (isinstance(v, float) and np.isnan(v))]
            types = {type(v) for v in vals}
            if types and not (types <= {str} or types <= {bool} or types <= {int, np.int64} or types <= {float, int, np.float64, np.int64}
                              or types <= {list}):
                out[c] = out[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True, help="JSON file of input paths (see the module docstring)")
    ap.add_argument("--out", default=str(BUILD), help="output root (default %(default)s)")
    ap.add_argument("--processes", type=int, default=min(24, len(os.sched_getaffinity(0))))
    a = ap.parse_args()
    t0 = time.time()
    check_rdkit()
    out_root = Path(a.out)
    inputs = json.loads(Path(a.inputs).read_text())
    missing = [k for k in REQUIRED_INPUTS if k not in inputs]
    if missing:
        ap.error(f"inputs missing: {missing}")
    common, defs = load_definitions()
    hc = HashCache(out_root / "_hash_cache.json")
    log("hashing inputs")
    files = input_files(inputs)
    file_hashes = {k: hc.file(v) for k, v in sorted(files.items())}
    hashes = {k: v["sha256"] for k, v in file_hashes.items()}
    # the modules the build runs (validate.py and catalog.py read outputs and do not change them)
    code_paths = sorted(f for f in PACKAGE.rglob("*.py") if f.name not in ("validate.py", "catalog.py")) + \
        sorted(DEFINITIONS.glob("*.json")) + [ROOT / m for m in CLEAN_MODULES]
    code = {str(Path(k).relative_to(ROOT)): v for k, v in code_digests(code_paths).items()}
    protected = load_protected(Path(inputs["frozen_dir"]))
    protected_keys = set(protected["keys"])
    protected_digest = json_digest(protected["keys"])
    deps = {"inputs": hashes, "code": code, "common": common, "protected_keys_digest": protected_digest, "identity": IDENTITY_VERSION,
            "build_version": BUILD_VERSION}
    def_hash = {d: json_digest({**deps, "dataset": defs[d]})[:16] for d in DATASETS}
    global_hash = json_digest({**deps, "datasets": defs})[:16]
    for d in DATASETS:
        if ImmutableDir.sealed(out_root / d / def_hash[d]):
            raise SystemExit(f"{out_root / d / def_hash[d]} is complete: completed artifacts are not rebuilt in place "
                             "(use a new --out to check a rebuild)")
    timings = {}

    # ---------------------------------------------------------------- sources
    recs, chal, side = read_sources(inputs, hashes)
    acq, peaks = records_frame(recs)
    ch = challenges_frame(chal)
    timings["sources_s"] = round(time.time() - t0, 1)
    log(f"{len(acq):,} acquisition records, {len(ch):,} challenge rows")

    # ---------------------------------------------------------------- corpora, identities, alias graph, protected
    log("comparison corpora (competition train, cleaned library, MassSpecGym)")
    cache_dir = out_root / "_cache"
    norm_code = json_digest({k: code[k] for k in ("clean/chem.py",)} | {"rdkit": runtime()["rdkit"]})
    corp = EX.corpus_identities(inputs["competition_train"], inputs["cleaned_library"], inputs["msg_labels"], inputs["msg_split"], a.processes, log,
                                cache=cache_dir / f"corpus_norm_{json_digest([hashes[k] for k in ('competition_train', 'cleaned_library', 'msg_labels')] + [norm_code])[:16]}.parquet")
    resolver = InchikeyResolver(corp["resolver_rows"])
    log("resolving structures")
    resolved, lookups = EN.resolve_identities({"acq": acq, "ch": ch}, resolver, a.processes)
    acq = EN.attach_identity(acq, resolved, lookups)
    ch = EN.attach_identity(ch, resolved, lookups)
    uf = EN.alias_graph([acq, ch])
    pcomps, n_protected_records = EN.protected_components([acq, ch], uf, protected_keys)

    def comp_of(k):
        return "g_" + uf.find(k)
    timings["identity_s"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- enrollment per dataset
    per = {}
    for d in DATASETS:
        dd = defs[d]
        a_d = acq[acq["dataset_id"] == d].copy()
        a_d = EN.judge_diagnostics(a_d, common, dd.get("inference_tolerance_ppm", 10.0))
        calc_groups = EN.calculation_spikes(a_d, common["suspected_calculated"])[2]
        a_d = EN.acquisition_eligibility(a_d, common, dd["adduct_mode"], dd.get("label_mass_check_gates_query_pool", True))
        gate = "precursor_label_mass_inconsistent"
        a_d["selection_dependency"] = [
            ((s + "; ") if isinstance(s, str) and s else "") + "removed from the query pool by the precursor-versus-answer label mass check "
            "(more than 50 ppm beyond the written precision from the answer's theoretical m/z)" if gate in (lr or "") else s
            for s, lr in zip(a_d["selection_dependency"], a_d["label_reasons"])]
        if dd["adduct_mode"] != "reported":
            a_d["selection_dependency"] = [
                ((s + "; ") if isinstance(s, str) and s else "") + f"answer_mass_adduct_inference (unique within {dd['inference_tolerance_ppm']} ppm) "
                "decides the acquisition's competition-adduct eligibility and its conditional query adduct"
                for s in a_d["selection_dependency"]]
        c_d = ch[ch["dataset_id"] == d].copy() if dd["population_unit"] == "challenge" else None
        census, census_ch, cases, answers = EN.enroll(dd, common, a_d, c_d, comp_of, pcomps, protected_keys)
        if census_ch is not None:  # CASMI subgroups: AnalytiCon / eMolecules collection, or the 2017 acquisition group
            sub = census_ch[census_ch["case_id"].notna()].groupby("case_id")["source_subcollection"].agg(lambda s: ";".join(sorted(set(s))))
            cases["challenge_subgroups"] = cases["case_id"].map(sub)
            nch = census_ch[census_ch["case_id"].notna()].groupby("case_id").size()
            cases["n_challenges"] = cases["case_id"].map(nch).fillna(0).astype(int)
            fl = census_ch[census_ch["case_id"].notna()].groupby("case_id")["flags"].agg(lambda s: ",".join(sorted({x for v in s for x in str(v).split(",") if x})))
            cases["challenge_flags"] = cases["case_id"].map(fl)
        removed = census[census["query_pool_reason"].isna() & census["label_reasons"].str.contains(gate, regex=False) & census["case_id"].notna()]
        cases["n_acquisitions_removed_by_answer_mass_check"] = cases["case_id"].map(removed.groupby("case_id").size()).fillna(0).astype(int)
        census["spectrum_id"] = ["s-" + sha256_text("spectrum|" + x)[:16] for x in census["acquisition_id"]]
        census = VW.prepare(census, peaks, common, dd)
        census, case_sel, selection = VW.select(census, cases, common)
        cases = cases.merge(case_sel, on="case_id", how="left")
        per[d] = {"census": census, "census_ch": census_ch, "cases": cases, "answers": answers, "selection": selection, "calc_groups": calc_groups}
        log(f"{d}: {len(cases):,} cases; " + ", ".join(f"{k} {v}" for k, v in Counter(cases["enrollment_status"]).most_common()))
    timings["enrollment_s"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- global groups, availability, folds, scaffolds
    all_cases = pd.concat([per[d]["cases"] for d in DATASETS], ignore_index=True)
    all_answers = pd.concat([per[d]["answers"].assign(component_id=per[d]["answers"]["case_id"].map(
        dict(zip(per[d]["cases"]["case_id"], per[d]["cases"]["component_id"])))) for d in DATASETS], ignore_index=True)
    log("structure availability in the pool snapshot")
    avail_keys = set(all_answers["metric_key"]) | set(all_answers["plain_ik14"])
    avail = EX.pool_availability(inputs["pool"], avail_keys)
    strata = EX.availability_strata(all_cases, all_answers, avail)
    all_cases = all_cases.merge(strata, on="case_id", how="left")
    evaluated = all_cases[all_cases["enrollment_status"].isin(SP.EVALUATED)]
    prec = common["combined_view_precedence"]
    grp_rows = []
    for comp, g in evaluated.groupby("component_id", sort=True):
        ds = sorted(set(g["dataset_id"]), key=prec.index)
        primary = g[g["dataset_id"] == ds[0]].iloc[0]
        study = (primary["ordinary_bundle"] or primary["source_studies"] or "none").split("|")[0] if isinstance(primary["ordinary_bundle"], str) \
            else (primary["source_studies"] or "none").split(";")[0]
        grp_rows.append({"component_id": comp, "datasets": ";".join(ds), "primary_dataset": ds[0], "primary_case_id": primary["case_id"],
                         "primary_source_study": study, "mass_band": primary["mass_band"], "availability": primary["structure_availability"]})
    groups = pd.DataFrame(grp_rows)
    folds = SP.molecule_folds(groups, common)
    groups = groups.merge(folds, on="component_id")
    sg, answer_scaffolds = SP.scaffold_groups(all_answers, set(groups["component_id"]))
    sg = SP.scaffold_folds(sg.merge(groups[["component_id", "fold"]], on="component_id", how="left"), common["n_folds"]).drop(columns=["fold"])
    groups = groups.merge(sg, on="component_id", how="left")
    allrec = pd.concat([per[d]["census"] for d in DATASETS], ignore_index=True)
    src_groups = SP.source_groups(allrec[allrec["case_id"].notna()])
    gcols = ["component_id", "fold", "stratum", "scaffold_group_id", "scaffold_fold", "scaffold_group_has_acyclic"]
    all_cases = all_cases.merge(groups[gcols], on="component_id", how="left")
    timings["splits_s"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- exposure, twins, reference subsets, multiplex
    log("corpus overlap")
    corpus = EX.corpus_flags(all_cases, all_answers, corp["sets"])
    all_cases = all_cases.merge(corpus, on="case_id", how="left")
    log("cleaned-library twins: target references, near-identical copies, fingerprints and source records")
    attached = allrec[allrec["case_id"].notna()]
    case_keys = all_answers.groupby("case_id")["metric_key"].agg(set).to_dict()
    refs = EX.target_references(inputs["cleaned_library"], case_keys)
    near = EX.near_twins(attached, peaks, refs, inputs["cleaned_library"], common["twin_rule"], a.processes, log)
    precursors = dict(zip(allrec["acquisition_id"], allrec["precursor_mz"]))
    fps = EX.acquisition_fingerprints({k: peaks[k] for k in allrec["acquisition_id"] if len(peaks[k][0])}, precursors, a.processes)
    lib = EX.library_index(inputs["cleaned_library"], set(fps.values()), set(allrec["source_record_id"]), log, wanted_rows=set(near["library_row"]))
    tw = EX.twins(allrec, fps, lib, case_keys, near)
    # twin rows excluded for reference_available: every acquisition of the case's query pool, in every source bundle
    # (the source-bundle query files carry the alternate bundles), with its export copies and accession duplicates
    pooled = attached[attached["in_case_pool"].astype(bool)]
    ex_rows = tw[tw["acquisition_id"].isin(set(pooled["acquisition_id"]))].groupby("case_id")["library_row"].agg(set).to_dict()
    ref_counts, ref_subsets = EX.reference_subsets(refs, ex_rows, common["seeds"]["reference_permutation"], common["reference_limits"])
    all_cases = all_cases.merge(ref_counts, on="case_id", how="left")
    for c in ("n_target_references", "n_target_reference_twins_removed", "n_target_references_surviving"):
        all_cases[c] = all_cases[c].fillna(0).astype(int)
    log("GNPS multiplex chemistry groups")
    mpaths = sorted(Path(inputs["multiplex_dir"]).glob("MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-*.mgf"))
    mp = EX.multiplex_structures(mpaths, a.processes, log, cache=cache_dir / f"multiplex_norm_{json_digest([hashes[k] for k in sorted(hashes) if k.startswith('multiplex/')] + [norm_code])[:16]}.parquet")
    gn = all_cases[(all_cases["dataset_id"] == "gnps_timstof_stress") & all_cases["primary_answer_smiles"].notna()]
    mgroups = EX.multiplex_groups(gn, all_answers[all_answers["case_id"].isin(set(gn["case_id"]))], mp, common["analogue"]["tanimoto_threshold"], a.processes)
    all_cases = all_cases.merge(mgroups, on="case_id", how="left")
    # CASMI 2022 historical membership (the legacy record's frozen columns, by metric key)
    legacy = pd.read_csv(inputs["casmi2022_legacy_molecules"])
    hist_absent = set(legacy.loc[~legacy["in_cleaned_table"].astype(bool), "metric_key"])
    hist_all = set(legacy["metric_key"])
    reads = [line for line in Path(inputs["casmi2022_reads_log"]).read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    all_cases["casmi2022_historical_census_member"] = [bool(case_keys.get(c, set()) & hist_all) if d == "casmi2022_transfer" else None
                                                       for c, d in zip(all_cases["case_id"], all_cases["dataset_id"])]
    all_cases["casmi2022_historical_absent_from_cleaned_table"] = [bool(case_keys.get(c, set()) & hist_absent) if d == "casmi2022_transfer" else None
                                                                   for c, d in zip(all_cases["case_id"], all_cases["dataset_id"])]
    all_cases["casmi2022_prior_reads_logged"] = [len(reads) if d == "casmi2022_transfer" else None for d in all_cases["dataset_id"]]
    # legacy benchmark crosswalk (provenance only)
    fz = Path(inputs["frozen_dir"])
    t1 = json.loads((fz / "tier1.json").read_text())["molecules"]
    t2 = json.loads((fz / "tier2.json").read_text())["molecules"]
    t1k = {v["molecule_key"] for v in t1.values()}
    t2k = {v["molecule_key"] for v in t2.values()}
    all_cases["in_legacy_tier1"] = [bool(case_keys.get(c, set()) & t1k) for c in all_cases["case_id"]]
    all_cases["in_legacy_tier2"] = [bool(case_keys.get(c, set()) & t2k) for c in all_cases["case_id"]]
    timings["exposure_s"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- strata from the ordinary bundles
    strat = []
    for d in DATASETS:
        c = per[d]["census"]
        o = c[c["ordinary_bundle"]]
        for case_id, g in o.groupby("case_id"):
            strat.append({"case_id": case_id, "query_polarities": ";".join(sorted(set(g["polarity"].dropna()))),
                          "query_adducts_reported": ";".join(sorted(set(g["adduct_reported"].dropna()))),
                          "query_precursor_origins": ";".join(sorted(set(g["precursor_origin_final"].dropna()))),
                          "query_energy_available": bool(g["energy_ev"].map(lambda v: v is not None and len(v) > 0).any()),
                          "query_instrument_classes": ";".join(sorted(set(g["instrument_class"])))})
    all_cases = all_cases.merge(pd.DataFrame(strat), on="case_id", how="left") if strat else all_cases

    # ---------------------------------------------------------------- write datasets
    comp_keys = {}
    for node in list(uf.parent):
        comp_keys.setdefault("g_" + uf.find(node), set()).add(node)
    comp_record_keys = {}  # every key any record of the group carries, in any dataset (salt blocks, alternatives)
    for f in (acq, ch):
        res = f[(f["identity_status"] == "resolved") & f["metric_key"].notna()]
        for k, keys in zip(res["metric_key"], res["record_keys"]):
            comp_record_keys.setdefault(comp_of(k), set()).update(keys if isinstance(keys, (list, tuple, set)) else [])
    built = {}
    for d in DATASETS:
        built[d] = write_dataset(out_root, d, def_hash[d], defs[d], common, deps, per[d], all_cases[all_cases["dataset_id"] == d], all_answers,
                                 peaks, tw, ref_subsets, refs, side, file_hashes, comp_keys, comp_record_keys).resolve()
        log(f"wrote {built[d]}")
    gdir = write_global(out_root, global_hash, deps, defs, common, acq, ch, uf, protected, n_protected_records, pcomps, per, all_cases, groups,
                        answer_scaffolds, src_groups, corp, side, lib, tw, attached, def_hash)
    gdir = gdir.resolve()
    log(f"wrote {gdir}")
    timings["total_s"] = round(time.time() - t0, 1)
    build_hash = json_digest({"datasets": {d: str(built[d]) for d in DATASETS}, "global": str(gdir)})[:16]
    rec = {"build_hash": build_hash, "created_utc": utc_now(), "command": sys.argv, "inputs": file_hashes, "code": code,
           "definitions": {d: def_hash[d] for d in DATASETS}, "global_hash": global_hash, "dataset_dirs": {d: str(built[d]) for d in DATASETS},
           "global_dir": str(gdir), "timings": timings, "runtime": runtime(), "git": git_state(ROOT),
           "protected": {"ids": protected["n_ids"], "keys": protected["n_keys"], "keys_digest": protected_digest}}
    (out_root / "_builds").mkdir(parents=True, exist_ok=True)
    (out_root / "_builds" / f"{build_hash}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    write_index(out_root, build_hash, rec)
    log(f"build {build_hash} complete in {timings['total_s']} s; index {out_root / 'index.json'}")


def write_index(out_root: Path, build_hash: str, rec: dict):
    """<out>/index.json: the current build and, per dataset, the absolute paths of its files (pipeline/evaluation/catalog.py
    reads it). A pointer, not an artifact: the build directories it names stay immutable; earlier builds stay listed."""
    path = out_root / "index.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    datasets = {}
    for d, ddir in rec["dataset_dirs"].items():
        ddir = Path(ddir).resolve()
        m = json.loads((ddir / "manifest.json").read_text())
        datasets[d] = {"dir": str(ddir), "definition_hash": rec["definitions"][d],
                       "queries": {Path(f).stem: str(ddir / f) for f in m["model_facing_files"]},
                       "solutions": {Path(f).stem: str(ddir / f) for f in m["files"] if f.startswith("solution")},
                       "population": str(ddir / "population.parquet"), "answers": str(ddir / "answers.parquet"),
                       "acquisitions": str(ddir / "acquisitions.parquet"), "splits": str(ddir / "splits.parquet"),
                       "exposure": str(ddir / "exposure.parquet"), "summary": str(ddir / "summary.json")}
    index = {"current": build_hash, "updated_utc": utc_now(), "global_dir": str(Path(rec["global_dir"]).resolve()),
             "build_record": str((out_root / "_builds" / f"{build_hash}.json").resolve()), "datasets": datasets,
             "builds": sorted(set(old.get("builds", [])) | {build_hash})}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


CENSUS_COLUMNS = ["acquisition_id", "dataset_id", "adapter", "source_study", "source_subcollection", "source_record_id", "locator", "raw_sha256",
                  "challenge_id", "identity_status", "structure_route", "metric_key", "plain_ik14", "source_ik14", "record_keys", "component_id",
                  "protected", "case_id", "case_status", "census_status", "query_pool_reason", "label_reasons"]


def write_dataset(root, d, h, dd, common, deps, p, cases, all_answers, peaks, tw, ref_subsets, refs, side, file_hashes, comp_keys,
                  comp_record_keys):
    out = ImmutableDir(root / d / h).open()
    census = p["census"]
    answers = p["answers"]
    out.write_json("definition.json", {"dataset": dd, "common": common, "definition_hash": h, "dependencies": {
        "inputs": deps["inputs"], "code": deps["code"], "protected_keys_digest": deps["protected_keys_digest"], "identity": deps["identity"]}})
    out.write_frame("census_records.parquet", _parquet_ready(census[CENSUS_COLUMNS]))
    if p["census_ch"] is not None:
        cc = p["census_ch"]
        cols = [c for c in ["challenge_id", "dataset_id", "acquisition_group", "source_study", "source_subcollection", "locator", "raw_sha256",
                            "structure_smiles", "structure_inchi", "source_inchikey", "adduct_text", "adduct_reported", "adduct_origin",
                            "key_precursor_mz", "flags", "extra", "identity_status", "structure_route", "normalized_smiles", "metric_key",
                            "plain_ik14", "record_keys", "structure_fields_conflict", "source_inchikey_conflict", "component_id", "protected",
                            "case_id", "case_status", "census_status"] if c in cc.columns]
        out.write_frame("census_challenges.parquet", _parquet_ready(cc[cols]))
    out.write_frame("population.parquet", _parquet_ready(cases.sort_values("case_id")))
    out.write_frame("answers.parquet", _parquet_ready(answers.sort_values(["case_id", "answer_smiles"])))
    attached = census[census["case_id"].notna()].sort_values("acquisition_id")
    drop = {"record_keys"}
    out.write_frame("acquisitions.parquet", _parquet_ready(attached[[c for c in attached.columns if c not in drop]]))
    pk = pa.table({"acquisition_id": attached["acquisition_id"].tolist(),
                   "mz": [peaks[a][0].tolist() for a in attached["acquisition_id"]],
                   "intensity": [peaks[a][1].tolist() for a in attached["acquisition_id"]]})
    out.write_table("acquisition_peaks.parquet", pk)
    sel = p["selection"]
    out.write_frame("precursor_calculation_groups.parquet", p["calc_groups"])
    out.write_frame("query_selection.parquet", sel.sort_values(["view", "case_id", "bundle_source", "rank"]) if len(sel) else sel)
    spectrum_ids = dict(zip(census["acquisition_id"], census["spectrum_id"]))
    status = dict(zip(cases["case_id"], cases["enrollment_status"]))
    conditional = dd["adduct_mode"] != "reported"
    view_counts = {}
    if len(sel):
        ordsel = sel[sel["ordinary"]]
        for view in common["query_views"]:
            vs = ordsel[ordsel["view"] == view]
            groups_ = {"primary": vs[vs["case_id"].map(status) == "enrolled"],
                       "label_uncertain": vs[vs["case_id"].map(status) == "enrolled_label_uncertain"],
                       "comparison_outside_mass_scope": vs[vs["case_id"].map(status) == "comparison_outside_mass_scope"]}
            for gname, gsel in groups_.items():
                if not len(gsel):
                    continue
                suffix = "" if gname == "primary" else f"__{gname}"
                out.write_table(f"queries/{view}{suffix}.parquet", VW.query_table(gsel, census, peaks, common, False, spectrum_ids))
                if conditional:
                    out.write_table(f"queries/{view}{suffix}__conditional_adducts.parquet",
                                    VW.query_table(gsel, census, peaks, common, True, spectrum_ids))
            per_case = vs.groupby("case_id").size()
            enrolled = cases[cases["enrollment_status"] == "enrolled"]["case_id"]
            hist = Counter(int(per_case.get(c, 0)) for c in enrolled)
            view_counts[view] = {"primary_cases": int(len(enrolled)), "spectra": int(len(groups_["primary"])),
                                 "spectra_per_case_histogram": {str(k): v for k, v in sorted(hist.items())},
                                 "cases_without_spectrum": int(hist.get(0, 0))}
        # source bundles (paired source reads): the default view of every bundle with a usable acquisition
        dv = sel[(sel["view"] == common["default_query_view"]) & sel["case_id"].map(status).eq("enrolled")]
        if dv["bundle_source"].nunique() and (dv.groupby("case_id")["bundle_source"].nunique() > 1).any():
            mids = {(c, b): f"{c}~{VW._h('bundle', c, b)[:8]}" for c, b in set(zip(dv["case_id"], dv["bundle_source"]))}
            out.write_table(f"queries/source_bundles__{common['default_query_view']}.parquet",
                            VW.query_table(dv, census, peaks, common, False, spectrum_ids, mids))
            if conditional:
                out.write_table(f"queries/source_bundles__{common['default_query_view']}__conditional_adducts.parquet",
                                VW.query_table(dv, census, peaks, common, True, spectrum_ids, mids))
            out.write_frame("source_bundle_cases.parquet", pd.DataFrame(
                [{"bundle_molecule_id": m, "case_id": c, "bundle_source": b, "ordinary": b == cases.set_index("case_id").at[c, "ordinary_bundle"]}
                 for (c, b), m in sorted(mids.items())]))
    sp_cols = ["case_id", "component_id", "fold", "stratum", "scaffold_group_id", "scaffold_fold", "scaffold_group_has_acyclic", "source_studies"]
    out.write_frame("splits.parquet", cases[[c for c in sp_cols if c in cases.columns]].sort_values("case_id"))
    ex_cols = [c for c in cases.columns if c.startswith("in_") or c in ("case_id", "absent_train_reference_msg", "checkpoint_exposure",
                                                                         "structure_availability", "pubchem_only", "max_pmid_count",
                                                                         "n_target_references", "n_target_reference_twins_removed",
                                                                         "n_target_references_surviving") or c.startswith("casmi2022_")]
    out.write_frame("exposure.parquet", _parquet_ready(cases[ex_cols].sort_values("case_id")))
    # ---- exclusion manifests
    ans = all_answers[all_answers["case_id"].isin(set(cases["case_id"]))]
    idrows = []
    for r in ans.itertuples(index=False):
        idrows.append({"case_id": r.case_id, "key": r.metric_key, "key_kind": "metric_key"})
        idrows.append({"case_id": r.case_id, "key": r.plain_ik14, "key_kind": "plain_inchikey_first_block"})
    for r in attached[attached["source_ik14"].notna()].itertuples(index=False):
        idrows.append({"case_id": r.case_id, "key": r.source_ik14, "key_kind": "source_inchikey_first_block"})
    for r in attached.itertuples(index=False):  # every key a record of the case carries (cleaned key, desalted parent, alternatives)
        for k in (r.record_keys or []):
            idrows.append({"case_id": r.case_id, "key": k, "key_kind": "record_key"})
    for r in cases.itertuples(index=False):  # every key of the case's identity group, and every key its records carry anywhere
        for k in sorted(comp_keys.get(r.component_id, ())):
            idrows.append({"case_id": r.case_id, "key": k, "key_kind": "identity_group_key"})
        for k in sorted(comp_record_keys.get(r.component_id, ())):
            idrows.append({"case_id": r.case_id, "key": k, "key_kind": "identity_group_record_key"})
    idt = pd.DataFrame(idrows).drop_duplicates().sort_values(["case_id", "key_kind", "key"])
    out.write_frame("manifests/identity_exclusion.parquet", idt)
    twd = tw[tw["case_id"].isin(set(cases["case_id"]))].merge(
        attached[["acquisition_id", "ordinary_bundle", "export_copy_of", "source_study"]], on="acquisition_id", how="left")
    out.write_frame("manifests/acquisition_twins.parquet", _parquet_ready(twd.sort_values(["case_id", "acquisition_id", "library_row"])))
    # source provenance: library rows deriving from any record of each source study of this dataset (attached or not)
    twall = tw[tw["acquisition_id"].isin(set(census["acquisition_id"]))].merge(census[["acquisition_id", "source_study"]], on="acquisition_id")
    rs = ref_subsets[ref_subsets["case_id"].isin(set(cases["case_id"]))] if len(ref_subsets) else ref_subsets
    out.write_frame("manifests/reference_subsets.parquet", rs.sort_values(["case_id", "rank"]) if len(rs) else rs)
    spx = twall[["source_study", "library_row", "library_source_id", "library_ingest_lib", "link"]].drop_duplicates().sort_values(
        ["source_study", "library_row", "link"])
    out.write_frame("manifests/source_provenance_exclusion.parquet", spx)
    # ---- named exposure-restricted subsets (the full population stays the primary read)
    enrolled = cases[cases["enrollment_status"] == "enrolled"]
    subsets = {"absent_from_train_reference_massspecgym": enrolled[enrolled["absent_train_reference_msg"].astype(bool)],
               "absent_from_train_and_reference": enrolled[~enrolled["in_competition_train"].astype(bool) & ~enrolled["in_cleaned_reference"].astype(bool)],
               "not_in_massspecgym_test": enrolled[~enrolled["in_massspecgym_test"].astype(bool)],
               "at_least_one_surviving_reference": enrolled[enrolled["n_target_references_surviving"] > 0]}
    if d == "casmi2022_transfer":
        subsets["historical_absent_from_cleaned_table"] = enrolled[enrolled["casmi2022_historical_absent_from_cleaned_table"].astype(bool)]
    sub_counts = {}
    for name, sdf in subsets.items():
        out.write_frame(f"subsets/{name}.parquet", sdf[["case_id"]].sort_values("case_id"))
        sub_counts[name] = int(len(sdf))
    # ---- summary
    cen = census
    summary = {
        "dataset_id": d, "report_name": dd["report_name"], "definition_hash": h, "role": dd["role"],
        "source_records": int(len(cen)), "source_records_by_adapter": dict(Counter(cen["adapter"])),
        "record_census_status": dict(Counter(s.split(":")[0] for s in cen["census_status"])),
        "record_census_status_detail": dict(Counter(cen["census_status"]).most_common()),
        "challenge_rows": int(len(p["census_ch"])) if p["census_ch"] is not None else None,
        "challenge_census_status": dict(Counter(p["census_ch"]["census_status"])) if p["census_ch"] is not None else None,
        "cases_by_status": dict(Counter(cases["enrollment_status"])),
        "enrolled_primary": int((cases["enrollment_status"] == "enrolled").sum()),
        "enrolled_label_uncertain": int((cases["enrollment_status"] == "enrolled_label_uncertain").sum()),
        "excluded_reasons": dict(Counter(f"{s}:{(r or '').split(';')[0]}" for s, r in zip(cases["enrollment_status"], cases["status_reason"])
                                         if str(s).startswith("excluded")).most_common()),
        "acquisitions_attached": int(len(attached)), "acquisitions_in_case_pools": int(attached["in_case_pool"].sum()),
        "acquisitions_usable": int((attached["in_case_pool"] & (attached["query_status"] == "ok")).sum()),
        "export_copies_collapsed": int(attached["export_copy_of"].notna().sum()),
        "duplicates_collapsed_by_evidence": dict(Counter(attached["duplicate_evidence"].dropna())),
        "query_failures": dict(Counter(cases.loc[cases["enrollment_status"] == "enrolled", "query_failure"].fillna("none"))),
        "views": view_counts, "subsets": sub_counts,
        "adduct_condition": dict(Counter(cases.loc[cases["enrollment_status"] == "enrolled", "adduct_condition"])),
        "precursor_origins_in_pools": dict(Counter(attached.loc[attached["in_case_pool"], "precursor_origin_final"])),
        "adduct_origins_in_pools": dict(Counter(attached.loc[attached["in_case_pool"], "query_adduct_origin"].fillna("none"))),
        "folds": dict(Counter(cases.loc[cases["enrollment_status"] == "enrolled", "fold"].fillna("none"))),
        "structure_availability": dict(Counter(cases.loc[cases["enrollment_status"] == "enrolled", "structure_availability"].fillna("none"))),
        "model_facing_files": sorted(k for k in out.files if k.startswith("queries/")),
    }
    if d == "gnps_timstof_stress":
        out.write_json("gnps_instrument_rule.json", {"rule": "clean.instruments.instrument_class(train instrument_type) == 'timsTOF'",
                                                     "instrument_type_values_classed_timsTOF": side["gnps_instrument_rule"]})
        summary["gnps_chemistry_groups"] = dict(Counter(cases.loc[cases["enrollment_status"] == "enrolled", "gnps_chemistry_group"].fillna("none")))
    if d == "casmi2017":
        ext = pd.DataFrame(side["casmi2017_extraction"])
        out.write_frame("casmi2017_ms1_precursor_extraction.parquet", ext.drop(columns=[]))
        summary["ms1_extraction_status"] = dict(Counter(ext["status"]))
        summary["by_acquisition_group"] = {g: dict(Counter(cases.loc[cases["source_studies"].str.contains(g), "enrollment_status"]))
                                           for g in casmi2017.GROUP.values()}
    if d == "casmi2022_transfer":
        out.write_frame("casmi2022_key_row_matching.parquet", pd.DataFrame(side["casmi2022_matching"]))
        summary["key_row_matching"] = dict(Counter(r["status"] for r in side["casmi2022_matching"]))
    if p["census_ch"] is not None:
        summary["by_challenge_subgroup"] = {k: dict(Counter(g["enrollment_status"])) for k, g in cases.groupby("challenge_subgroups")}
    # organiser-format solutions (judge side): one row per case, accepted SMILES comma-separated as the metric reads them
    for gname, st in (("", "enrolled"), ("__label_uncertain", "enrolled_label_uncertain"), ("__comparison_outside_mass_scope", "comparison_outside_mass_scope")):
        ids = set(cases.loc[cases["enrollment_status"] == st, "case_id"])
        if not ids:
            continue
        sol = answers[answers["case_id"].isin(ids)].groupby("case_id")["answer_smiles"].agg(lambda s: ",".join(sorted(set(s))))
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")  # a cell of several accepted SMILES is quoted: "A,B"
        w.writerow(["molecule_id", "smiles"])
        w.writerows(sorted(sol.items()))
        out.write_text(f"solution{gname}.csv", buf.getvalue())
    out.write_json("summary.json", summary)
    out.seal({"kind": "evaluation_dataset", "dataset_id": d, "definition_hash": h, "created_utc": utc_now(),
              "judge_side_files": sorted(k for k in out.files if not k.startswith("queries/")),
              "model_facing_files": summary["model_facing_files"], "inputs": file_hashes, "code": deps["code"]})
    return out.path


def write_global(root, h, deps, defs, common, acq, ch, uf, protected, n_protected_records, pcomps, per, all_cases, groups, answer_scaffolds,
                 src_groups, corp, side, lib, tw, attached, def_hash):
    out = ImmutableDir(root / "_global" / h).open()
    # identity registry: every key node, its group and where it occurs
    occ = {}
    for f in (acq, ch):
        for r in f[f["identity_status"] == "resolved"].itertuples(index=False):
            for kind, k in (("metric_key", r.metric_key), ("plain_ik14", r.plain_ik14)):
                occ.setdefault(k, set()).add((kind, r.dataset_id))
    reg = pd.DataFrame([{"key": k, "component_id": "g_" + uf.find(k), "kinds": ";".join(sorted({x for x, _ in v})),
                         "datasets": ";".join(sorted({d for _, d in v})), "protected_group": uf.find(k) in pcomps}
                        for k, v in sorted(occ.items())])
    out.write_frame("identity_registry.parquet", reg)
    out.write_frame("identity_groups.parquet", groups.sort_values("component_id"))
    out.write_frame("answer_scaffolds.parquet", answer_scaffolds.sort_values(["component_id", "answer_smiles"]))
    out.write_frame("source_groups.parquet", src_groups)
    studies = sorted(set(src_groups["source_study"]))
    out.write_frame("source_held_out_exclusions.parquet", src_groups[["source_study", "component_id"]].drop_duplicates().sort_values(
        ["source_study", "component_id"]))
    # cross-study copies among our own acquisitions (identical query-processed peaks in different studies)
    cp = attached[attached["copy_signature"].notna()].groupby("copy_signature")["source_study"].agg(lambda s: sorted(set(s)))
    cross = [{"copy_signature": k, "source_studies": ";".join(v)} for k, v in cp.items() if len(v) > 1]
    out.write_frame("cross_study_copies.parquet", pd.DataFrame(cross, columns=["copy_signature", "source_studies"]))
    # combined deduplicated population and the Enveda + plant standards union
    ev = all_cases[all_cases["enrollment_status"] == "enrolled"]
    prec = common["combined_view_precedence"]
    comb = []
    for comp, g in ev.groupby("component_id", sort=True):
        ds = sorted(set(g["dataset_id"]), key=prec.index)
        prim = g[g["dataset_id"] == ds[0]].iloc[0]
        comb.append({"component_id": comp, "datasets": ";".join(ds), "n_datasets": len(ds), "primary_dataset": ds[0],
                     "primary_case_id": prim["case_id"], "primary_ordinary_bundle": prim["ordinary_bundle"],
                     "case_ids": ";".join(sorted(g["case_id"])), "fold": prim["fold"]})
    comb = pd.DataFrame(comb)
    out.write_frame("combined_population.parquet", comb)
    ep = comb[comb["datasets"].str.contains("enveda_natural_products|timsbench_plant_standards")].copy()
    ep["primary_dataset"] = ["enveda_natural_products" if "enveda_natural_products" in d else "timsbench_plant_standards" for d in ep["datasets"]]
    out.write_frame("enveda_and_plant_standards.parquet", ep)
    # protected exclusion record (identities are in the frozen files; only counts and digests here)
    prot = {"protected_ids": protected["n_ids"], "protected_keys": protected["n_keys"], "protected_primary_keys": len(protected["primary_keys"]),
            "protected_alias_keys": len(protected["alias_keys"]), "keys_digest": deps["protected_keys_digest"],
            "records_carrying_a_protected_key": n_protected_records, "protected_identity_groups_in_sources": len(pcomps),
            "excluded_records_by_dataset": {d: int((per[d]["census"]["census_status"] == "excluded_protected_identity").sum()) for d in per},
            "excluded_challenges_by_dataset": {d: int((per[d]["census_ch"]["census_status"] == "excluded_protected_identity").sum())
                                               for d in per if per[d]["census_ch"] is not None}}
    out.write_json("protected_exclusion.json", prot)
    # census reconciliation against the six-source audit (distinct metric keys and identity groups)
    rec = {}
    for d in per:
        units = per[d]["census_ch"] if per[d]["census_ch"] is not None else per[d]["census"]
        res = units[units["identity_status"] == "resolved"]
        keys_all = set(res["metric_key"])
        keys_after = set(res.loc[~res["protected"].astype(bool), "metric_key"])
        comps_after = set(res.loc[~res["protected"].astype(bool), "component_id"])
        cases = per[d]["cases"]
        rec[d] = {"audit_before_protected": AUDIT[d][0], "audit_after_protected": AUDIT[d][1],
                  "metric_keys_before_protected": len(keys_all), "metric_keys_after_protected": len(keys_after),
                  "identity_groups_after_protected": len(comps_after), "cases": int(len(cases)),
                  "cases_by_status": dict(Counter(cases["enrollment_status"])),
                  "unresolved_source_units": dict(Counter(units.loc[units["identity_status"] != "resolved", "identity_status"]))}
    # corpus overlap of enrolled cases and pairwise overlap (identity groups)
    corpus_tab = {}
    for d, g in ev.groupby("dataset_id"):
        corpus_tab[d] = {"molecules": int(len(g)), **{k: int(g[f"in_{k}"].sum()) for k in (
            "competition_train", "cleaned_reference", "massspecgym_any_split", "massspecgym_train", "massspecgym_val", "massspecgym_test")},
            "absent_from_all_three": int(g["absent_train_reference_msg"].sum())}
    comps = {d: set(g["component_id"]) for d, g in ev.groupby("dataset_id")}
    pair = {a: {b: len(comps[a] & comps[b]) for b in comps} for a in comps}
    census_comps = {}
    for d in per:
        units = per[d]["census_ch"] if per[d]["census_ch"] is not None else per[d]["census"]
        census_comps[d] = set(units.loc[(units["identity_status"] == "resolved") & ~units["protected"].astype(bool), "component_id"])
    pair_census = {a: {b: len(census_comps[a] & census_comps[b]) for b in census_comps} for a in census_comps}
    out.write_json("overlap.json", {"corpus_overlap_enrolled": corpus_tab, "pairwise_enrolled_identity_groups": pair,
                                    "pairwise_census_identity_groups_after_protected": pair_census,
                                    "corpus_sizes": {k: len(v) for k, v in corp["sets"].items()}, "census_reconciliation": rec})
    sc_cases = all_cases[all_cases["enrollment_status"] == "enrolled"]
    out.write_json("scaffold_report.json", SP.scaffold_report(sc_cases, common["n_folds"]))
    out.write_json("fold_report.json", {
        "groups_by_fold": dict(Counter(groups["fold"])),
        "enrolled_cases_by_dataset_and_fold": {d: dict(Counter(g["fold"].fillna("none"))) for d, g in ev.groupby("dataset_id")},
        "external_check_groups": int((groups["fold"] == "external_check").sum()),
        "external_check_groups_also_in_development_datasets": int(((groups["fold"] == "external_check") &
                                                                    groups["datasets"].str.contains("enveda|public|gnps|timsbench")).sum())})
    out.write_json("definitions.json", {"common": common, "datasets": defs, "definition_hashes": def_hash})
    out.seal({"kind": "evaluation_global", "global_hash": h, "created_utc": utc_now(), "inputs": deps["inputs"], "code": deps["code"]})
    return out.path


if __name__ == "__main__":
    main()
