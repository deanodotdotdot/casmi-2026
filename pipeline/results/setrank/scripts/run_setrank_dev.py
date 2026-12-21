"""Scientific Dev Evaluator for Structure 3: Two-Stage Zero-Identity SetRank + Soft-Capped Prior.

STRICT EXTERNAL-CHECK LOCK:
  - Evaluates ONLY on unseen molecules (`trained_on == False`) of development folds 0-4:
    `enveda_natural_products` (171), `timsbench_plant_standards` (17),
    `public_natural_products` (867), `gnps_timstof_stress` (2,347);
    `NP pooled` (1,055), `Dev pooled` (3,402).
  - Strictly excludes ANY row with `fold == 'external_check'` from every training/validation split.
  - NEVER reads `casmi2022_transfer` or `casmi2017` anywhere.
  - Runs 100% on CPU (0 Colab/Modal GPU compute units).

Supports `--ranker-cosines NAME:DIR` (repeatable) so any new ranker cosine cache (e.g.
`ranker_v2_mp50_35_15_clean`) plugs directly into `SPECTRAL_FEATURE_SCHEMA`.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import (  # noqa: E402
    annotation_kind,
    combiner,
    score,
    scorers,
    setrank as SR,
    simulated,
    stage,
    structure_prior,
    weights as W,
)
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.cosine_cache import Cache  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402
from pipeline.results.pos_energy.scripts.prepare_eval_packs import (  # noqa: E402
    CAPTURES,
    DEFAULT_SET,
    resolve_cosine_cache,
)

# Strictly development datasets ONLY — CASMI external check is HARD-LOCKED OUT!
DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
FORBIDDEN_EXTERNAL: frozenset[str] = frozenset({"casmi2022_transfer", "casmi2017"})

# Read-only precomputed Wave 1 inputs (dev-only — NEVER loads CASMI stores!)
EXP0_BUILD = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy")
W1_S3_STORES = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
W1_S2_NEG_DELTA = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s2_neg_delta/s2_neg_delta_sims.parquet")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
CKPT_S3_ARM3 = Path("/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt")

CUT = 25
BOOT = 10000
DELTA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, float("inf"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _hide_path(dataset: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def _load_dev_neg_sims() -> dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]]:
    """Load native negative s2_neg store strictly from dev + delta parquets (NEVER reads CASMI!)."""
    paths = [EXP3_NEG_DEV]
    if W1_S2_NEG_DELTA.exists():
        paths.append(W1_S2_NEG_DELTA)
    out: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}
    for p in paths:
        if "casmi" in p.name.lower():
            raise RuntimeError(f"External-check lock violation: refusing to load {p}")
        t = pq.read_table(p)
        gs = t["glacier_smiles"].to_pylist()
        ad = t["adduct"].to_pylist()
        en = t["energy"].to_numpy(zero_copy_only=False)
        ins = t["instrument"].to_pylist()
        mz_c = t["mz"].combine_chunks()
        it_c = t["intensity"].combine_chunks()
        om, vm = mz_c.offsets.to_numpy(), mz_c.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        oi, vi = it_c.offsets.to_numpy(), it_c.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        for i in range(len(gs)):
            key = (str(gs[i]), str(ad[i]), float(en[i]), str(ins[i]))
            if key not in out:
                out[key] = (vm[om[i] : om[i + 1]], vi[oi[i] : oi[i + 1]])
    log(f"Loaded dev-only s2_neg store: {len(out):,} entries from {len(paths)} files")
    return out


def _build_neg_sims_by_key(
    want_smiles_by_key: dict[tuple[str, float, str], set[str]],
    neg_master: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]],
    gs_map: dict[str, str | None],
) -> dict[tuple[str, float, str], dict]:
    empty = (np.zeros(0, np.float64), np.zeros(0, np.float64))
    out: dict[tuple[str, float, str], dict] = {}
    for (ad, ev, inst), smis in sorted(want_smiles_by_key.items()):
        d: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for s in smis:
            gs = gs_map[s]
            if gs is None:
                d[s] = empty
                continue
            v = neg_master.get((gs, ad, ev, inst))
            if v is not None:
                d[s] = v
            else:
                v2 = neg_master.get((gs, "[M-H]-", 35.0, inst)) or neg_master.get((gs, "[M-H]-", 35.0, "timsTOF"))
                d[s] = v2 if v2 is not None else empty
        out[(ad, ev, inst)] = d
    return out


def _compute_exact_prior_and_formula(
    ds: str,
    dfp: pd.DataFrame,
    inp: dict,
    cfg: combiner.Configuration,
    processes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Wave 1 `prior`, `formula_llr`, and `formula_key` for every row of `dfp`."""
    cand_dir = Path(inp["candidates"])
    mols_df = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).to_pandas()
    all_molecules = sorted(mols_df.molecule_id)
    target_set = set(dfp["molecule_id"].unique())

    t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
    full_mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_molecules, pa.string())).to_numpy().astype(np.int64)
    full_keys = t.column("key").combine_chunks().cast(pa.string())
    full_ki = pc.dictionary_encode(full_keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(full_mol * (int(full_ki.max()) + 1 if len(full_ki) else 1) + full_ki, return_index=True)
    full_rows = np.sort(first)

    target_codes = {i for i, m in enumerate(all_molecules) if m in target_set}
    rows = full_rows[np.isin(full_mol[full_rows], list(target_codes))]
    old_mol = full_mol[rows]
    code_map = {old_i: new_i for new_i, old_i in enumerate(sorted(target_codes))}
    mol_s = np.array([code_map[int(x)] for x in old_mol], dtype=np.int64)
    molecules = [all_molecules[old_i] for old_i in sorted(target_codes)]

    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys_s = full_keys.take(pa.array(rows))
    del t, full_mol, full_keys, full_ki, full_rows

    ann = score.annotated(col)
    np_vals, _ = structure_prior.resolve_np_scores(
        cand_dir / "candidates.parquet", rows, keys=keys_s, np_scores=None, processes=processes,
        smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
    )
    wa, wp = float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"])
    share = structure_prior.share_spread(mol_s, ann, np_vals, wa, wp)
    del np_vals

    fl = annotation_kind.flagged(col)
    flag = annotation_kind.spread(ann, fl, cfg.weights["npflag"])
    ob = annotation_kind.obtainable(keys_s, Path(inp["obtainable"]))
    flag = flag * annotation_kind.spread(ann, ob, cfg.weights["npobt"])
    pr_all = score.prior(
        ann, mol_s, col["pmid_count"], col["patent_count"], cfg.lam, score.Q, len(molecules),
        n_taxa=col["n_taxa"], organism=0.0, spread=share * flag,
    )

    orig_rows = dfp["orig_row"].to_numpy(np.int64)
    idx_in_rows = np.searchsorted(rows, orig_rows)
    if not (rows[idx_in_rows] == orig_rows).all():
        raise RuntimeError(f"[{ds}] orig_row alignment failed against candidates.parquet")
    return (
        pr_all[idx_in_rows].astype(np.float64),
        col["formula_llr"][idx_in_rows].astype(np.float64),
        col["formula_key"][idx_in_rows].astype(np.uint64),
    )


def build_or_load_dev_cache(cache_dir: Path, processes: int, rebuild: bool = False) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Build (once) or load the compact dev feature cache (~60 MB) for all 4 dev datasets."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.parquet"
    ds_paths = {ds: cache_dir / f"{ds}.parquet" for ds in DEV_DATASETS}
    if not rebuild and meta_path.exists() and all(p.exists() for p in ds_paths.values()):
        log(f"Reusing cached dev tables from {cache_dir}")
        dfs = {ds: pq.read_table(ds_paths[ds]).to_pandas() for ds in DEV_DATASETS}
        meta = pq.read_table(meta_path).to_pandas()
        return dfs, meta

    log(f"Building dev feature cache in {cache_dir} (strictly dev unseen folds 0-4, zero CASMI)...")
    ref = Reference()
    neg_master = _load_dev_neg_sims()
    s3_sha = sha256(CKPT_S3_ARM3)
    cfg_proto = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    table = cfg_proto.ranker.get("adduct_weights_table")
    pooling = cfg_proto.ranker["pooling"]
    a_w = float(cfg_proto.weights["formula"])
    b_w = float(cfg_proto.weights["cosine"])
    f_w = float(cfg_proto.weights["frag"])
    l_w = float(cfg_proto.weights["loss"])
    an_w = float(cfg_proto.weights["ana"])

    meta_frames = []
    dfs: dict[str, pd.DataFrame] = {}

    for ds in DEV_DATASETS:
        if ds in FORBIDDEN_EXTERNAL:
            raise RuntimeError(f"External-check lock violation: {ds}")
        t0 = time.time()
        dfp = pq.read_table(EXP0_BUILD / "packs" / "t2_cross" / f"{ds}.parquet").to_pandas()
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        cand_dir = Path(inp["candidates"])
        spectra_path = Path(inp["spectra"])

        # Population & answers (exact match to eval_wave1_stack.py!)
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator].set_index("case_id")
        if ds in ("public_natural_products", "gnps_timstof_stress"):
            tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
            pop = pop[~tr]
        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

        # Polarity tags on all pop molecules
        st = pq.read_table(spectra_path, columns=["molecule_id", "adduct"]).to_pandas()
        st["na"] = st["adduct"].map(norm_adduct)
        st["fam"] = st["na"].map(simulated.FAMILY).fillna("OTHER")
        pos_mols = set(st.loc[st["fam"] == "H", "molecule_id"])
        neg_mols = set(st.loc[st["fam"] == "N", "molecule_id"])

        mols = sorted(dfp["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = dfp["molecule_id"].map(mp).to_numpy(np.int64)
        orig_rows = dfp["orig_row"].to_numpy(np.int64)
        keys = dfp["key"].tolist()
        cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)

        # 1. Exact prior + formula_llr + formula_key
        pr_arr, fllr_arr, fkey_arr = _compute_exact_prior_and_formula(ds, dfp, inp, cfg, processes)

        # 2. Individual ranker cosines (sim67, sim67_timstof, final30b)
        c_s67t = Cache(resolve_cosine_cache("sim67_timstof", ds)).combine(table, pooling=pooling)[orig_rows]
        c_s67 = Cache(resolve_cosine_cache("sim67", ds)).combine(table, pooling=pooling)[orig_rows]
        try:
            c_f30b = Cache(resolve_cosine_cache("final30B", ds)).combine(table, pooling=pooling)[orig_rows]
        except FileNotFoundError:
            # Recover bit-exact final30B from pfs = prior + a*formula_llr + b*(s67t + s67 + f30b)/3
            c_f30b = 3.0 * ((dfp["pfs"].to_numpy(np.float64) - pr_arr - a_w * fllr_arr) / b_w) - c_s67t - c_s67
        # Sanity check exact pfs reconstruction
        c_mean = (c_s67t + c_s67 + c_f30b) / 3.0
        pfs_err = float(np.max(np.abs(dfp["pfs"].to_numpy(np.float64) - (pr_arr + a_w * fllr_arr + b_w * c_mean))))
        if pfs_err > 1e-8:
            raise RuntimeError(f"[{ds}] pfs reconstruction drift {pfs_err:.3e}")

        # 3. Separate raw_frag_water (water=2) and raw_loss (exact parity with dfp.frag)
        fspec, of_mol, _ = scorers.query_spectra(spectra_path, mols)
        short = np.flatnonzero(dfp["in_shortlist"].to_numpy(bool))
        centre = np.ones(len(short), dtype=np.float64)  # DEFAULT_SET centring == 'equal'
        raw_frag, raw_loss, _ = scorers.fragments(
            cand_dir, orig_rows, mol_arr, short, centre, fkey_arr, fspec, of_mol,
            cfg.shortlist, cfg.eps["frag"], processes, log=lambda *a: None, water=cfg.eps["frag_water"],
        )
        frag_err = float(np.max(np.abs((f_w * raw_frag + l_w * raw_loss) - dfp["frag"].to_numpy(np.float64))))
        if frag_err > 1e-10:
            raise RuntimeError(f"[{ds}] frag reconstruction drift {frag_err:.3e}")
        raw_ana = dfp["ana"].to_numpy(np.float64) / an_w

        # 4. Rich polarity-separated GLACIER peak metrics (exact Wave 1 W1_t2_ae_ts routing!)
        null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
        spectra_routed, _ = simulated.query_spectra_routed(
            spectra_path, mols, null_policy=null_pol, merge_mode="bpi",
            energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF",
        )
        has_sp = np.zeros(len(mols), dtype=bool)
        has_sp[list(spectra_routed)] = True
        in_short = dfp["in_shortlist"].to_numpy(bool)
        sel = np.flatnonzero(in_short & has_sp[mol_arr])
        sm_sel = dfp["smiles"].to_numpy(object)[sel]

        # Load required positive s3_arm3 stores
        need_pos_es: set[float] = set()
        pos_smis: set[str] = set()
        want_neg_by_key: dict[tuple[str, float, str], set[str]] = {}
        neg_smis: set[str] = set()
        for m_code, s_val in zip(mol_arr[sel].tolist(), sm_sel.tolist()):
            for entry in spectra_routed[m_code]:
                if entry[4] == "H":
                    pos_smis.add(s_val)
                    for ev, _ in entry[5]:
                        need_pos_es.add(float(ev))
                else:
                    neg_smis.add(s_val)
                    for ev, _ in entry[5]:
                        want_neg_by_key.setdefault((entry[6], float(ev), entry[7]), set()).add(s_val)

        pos_sims: dict[float, dict] = {}
        for ev in sorted(need_pos_es):
            etag = f"e{int(round(ev))}"
            got = simulated.store_lookup(
                [W1_S3_STORES / etag], pos_smis, glacier_sha256=s3_sha,
                adduct="[M+H]+", energy=ev, instrument="timsTOF",
            )
            miss = pos_smis - set(got)
            if miss:
                raise RuntimeError(f"[{ds}/s3_arm3/{etag}] missing {len(miss)} SMILES")
            pos_sims[ev] = got

        gs_map = {s: normalize_smiles(s) for s in neg_smis}
        neg_by_key = _build_neg_sims_by_key(want_neg_by_key, neg_master, gs_map)

        rich_sel = SR.routed_rich_metrics(
            mol_arr[sel], sm_sel, spectra_routed, pos_sims, {},
            processes=processes, neg_sims_by_key=neg_by_key, entropy_weight=0.5,
        )
        rich_all = np.zeros((len(dfp), len(SR.RICH_GLACIER_COLS)), dtype=np.float64)
        rich_all[sel] = rich_sel
        # Store exact NaN mask flag (`has_glacier_score`) for exact Wave 1 parity
        has_glacier = np.zeros(len(dfp), dtype=bool)
        has_glacier[sel] = True

        # 5. Library similarities (S5 fragment_max + entropy, exact-adduct AND cross-adduct, twins AND noref)
        spec_lib = stage.read_spectra(spectra_path, mols)
        key_index = ref.key_index(keys)
        libs = {}
        for cond in ("twins", "noref"):
            hidden, _ = stage.read_hide(_hide_path(ds, cond), mols, ref)
            lib_ex, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=False, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )
            lib_any, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index, spec_lib, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR, min_matched_peaks=2,
            )
            libs[f"{cond}_exact"] = lib_ex
            libs[f"{cond}_any"] = lib_any

        # 6. Answer labels per row
        is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(dfp["molecule_id"].tolist(), keys)], dtype=bool)

        # Build compact output dataframe (no SMILES stored to keep disk tiny and zero-identity clean!)
        out_df = pd.DataFrame({
            "molecule_id": dfp["molecule_id"].astype(str),
            "key": dfp["key"].astype(str),
            "formula_key": fkey_arr,
            "formula_rank": dfp["formula_rank"].to_numpy(np.int32),
            "orig_row": orig_rows,
            "in_shortlist": in_short,
            "has_ref": dfp["has_ref"].to_numpy(bool),
            "has_glacier": has_glacier,
            "is_answer": is_ans,
            "pfs": dfp["pfs"].to_numpy(np.float64),
            "prior": pr_arr,
            "formula_llr": fllr_arr,
            "frag": dfp["frag"].to_numpy(np.float64),
            "raw_frag_water": raw_frag.astype(np.float64),
            "raw_loss": raw_loss.astype(np.float64),
            "ana": dfp["ana"].to_numpy(np.float64),
            "raw_ana": raw_ana.astype(np.float64),
            "cos_sim67": c_s67.astype(np.float64),
            "cos_sim67_timstof": c_s67t.astype(np.float64),
            "cos_final30b": c_f30b.astype(np.float64),
            "lib_twins_exact": libs["twins_exact"].astype(np.float64),
            "lib_twins_any": libs["twins_any"].astype(np.float64),
            "lib_noref_exact": libs["noref_exact"].astype(np.float64),
            "lib_noref_any": libs["noref_any"].astype(np.float64),
        })
        for ci, cname in enumerate(SR.RICH_GLACIER_COLS):
            out_df[cname] = rich_all[:, ci].astype(np.float64)

        pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), ds_paths[ds], compression="zstd")
        dfs[ds] = out_df

        # Query context per molecule (aligned to ALL pop.index molecules!)
        qctx_mols = SR.extract_query_context_per_molecule(spectra_routed, len(mols))
        qctx_map = {m: {k: float(v[i]) for k, v in qctx_mols.items()} for i, m in enumerate(mols)}
        m_df = pd.DataFrame(index=pop.index)
        m_df.index.name = "molecule_id"
        m_df["dataset"] = ds
        m_df["fold"] = pop["fold"].astype(str)
        m_df["pubchem_only"] = pop["pubchem_only"].astype(bool)
        m_df["has_pos"] = m_df.index.isin(pos_mols)
        m_df["has_neg"] = m_df.index.isin(neg_mols)
        m_df["polarity"] = np.where(
            m_df["has_pos"] & m_df["has_neg"], "both",
            np.where(m_df["has_pos"], "pos_only", np.where(m_df["has_neg"], "neg_only", "other")),
        )
        m_df["in_pack"] = m_df.index.isin(set(mols))
        for k in qctx_mols:
            m_df[k] = [qctx_map.get(mid, {}).get(k, 0.0) for mid in m_df.index]
        meta_frames.append(m_df.reset_index())
        log(
            f"  [{ds}] cached {len(out_df):,} rows ({int(in_short.sum()):,} shortlist) for {len(pop)} pop mols "
            f"in {time.time() - t0:.1f}s ({ds_paths[ds].stat().st_size / 1e6:.1f} MB)"
        )

    meta = pd.concat(meta_frames, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(meta, preserve_index=False), meta_path, compression="zstd")
    return dfs, meta


def attach_custom_rankers(
    dfs: dict[str, pd.DataFrame],
    ranker_specs: list[str],
    replace_rankers: bool,
) -> tuple[list[str], dict[str, dict[str, np.ndarray]]]:
    """Resolve ranker cosines per dataset, plugging in any `--ranker-cosines NAME:DIR` caches."""
    default_names = list(SR.DEFAULT_RANKER_NAMES)
    extra_pairs: list[tuple[str, Path]] = []
    for spec in ranker_specs:
        if ":" not in spec:
            raise ValueError(f"--ranker-cosines expects NAME:DIR, got {spec!r}")
        name, dstr = spec.split(":", 1)
        name = name.strip()
        SR.validate_feature_columns([f"cos_{name}"])
        extra_pairs.append((name, Path(dstr.strip())))

    cfg_proto = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    table = cfg_proto.ranker.get("adduct_weights_table")
    pooling = cfg_proto.ranker["pooling"]

    ranker_names = [n for n, _ in extra_pairs] if (replace_rankers and extra_pairs) else (default_names + [n for n, _ in extra_pairs])
    out: dict[str, dict[str, np.ndarray]] = {}
    for ds, df in dfs.items():
        d_map: dict[str, np.ndarray] = {}
        if not (replace_rankers and extra_pairs):
            for rn in default_names:
                d_map[rn] = df[f"cos_{rn}"].to_numpy(np.float64)
        orig_rows = df["orig_row"].to_numpy(np.int64)
        for rn, rdir in extra_pairs:
            cpath = rdir / ds if (rdir / ds / "record.json").exists() else rdir
            cobj = Cache(cpath)
            vals = cobj.combine(table, pooling=pooling)[orig_rows]
            # Fill missing cosines with molecule minimum (matching scorers.fill_missing_cosines)
            mols = df["molecule_id"].unique()
            mp = {m: i for i, m in enumerate(mols)}
            ma = df["molecule_id"].map(mp).to_numpy(np.int64)
            vals_filled, _, _ = scorers.fill_missing_cosines(vals, ma, len(mols))
            d_map[rn] = np.nan_to_num(vals_filled, nan=0.0)
        out[ds] = d_map
    return ranker_names, out


# ---------------------------------------------------------------------------- Evaluation & Bootstrap Utilities

def eval_scores_on_pack(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_col: str | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    """Compute per-molecule `(place, rr@25)` aligned to `pop_mids` using exact `score.order`."""
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)
    lib_v = None if lib_col is None else df[lib_col].to_numpy(np.float64)

    perm, _ = score.order(mol_arr, scores_all, fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]

    place = {}
    for mi, mid in enumerate(mols):
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                p = float(k_idx + 1)
                break
        place[mid] = p

    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def embed_shortlist_scores_into_pack(
    df: pd.DataFrame,
    sl_scores: np.ndarray,
    fallback_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Place shortlist scores onto full pack rows, setting non-shortlist rows strictly below shortlist min."""
    in_sl = df["in_shortlist"].to_numpy(bool)
    n = len(df)
    out = np.full(n, -1e9, dtype=np.float64)
    out[in_sl] = sl_scores

    # Keep non-shortlist rows below shortlist minimum (they still get promoted if library hit >= 0.7)
    if (~in_sl).any():
        fb = df["pfs"].to_numpy(np.float64) if fallback_scores is None else np.asarray(fallback_scores, np.float64)
        fb = np.nan_to_num(fb, nan=-1e6)
        mols = df["molecule_id"].to_numpy(object)
        # Compute min shortlist score per molecule
        sl_df = pd.DataFrame({"m": mols[in_sl], "s": sl_scores})
        min_map = sl_df.groupby("m")["s"].min().to_dict()
        non_idx = np.flatnonzero(~in_sl)
        # Compress fallback scores into [-100, 0] strictly below (min_sl - 1000)
        fb_non = fb[non_idx]
        fb_scaled = 10.0 * np.tanh(fb_non / 20.0)
        mins = np.array([min_map.get(mols[i], 0.0) for i in non_idx], dtype=np.float64)
        out[non_idx] = mins - 1000.0 + fb_scaled
    return out


def eval_within_formula_isomers(
    df_sl: pd.DataFrame,
    sl_scores: np.ndarray,
) -> dict:
    """Pure same-formula isomer ranking MRR@25 among shortlisted candidates sharing the answer's formula."""
    mols = df_sl["molecule_id"].to_numpy(object)
    fkeys = df_sl["formula_key"].to_numpy(np.uint64)
    is_ans = df_sl["is_answer"].to_numpy(bool)

    rr_all = []
    rr_multi = []  # molecules with >= 2 same-formula isomers in shortlist
    order = np.argsort(mols, kind="mergesort")
    sm = mols[order]
    bounds = np.flatnonzero(np.r_[True, sm[1:] != sm[:-1], True])
    for b in range(len(bounds) - 1):
        idx = order[bounds[b] : bounds[b + 1]]
        ans_local = np.flatnonzero(is_ans[idx])
        if len(ans_local) == 0:
            continue
        ans_fkeys = set(fkeys[idx[ans_local]].tolist())
        same_f = np.array([fk in ans_fkeys for fk in fkeys[idx]], dtype=bool)
        sub_idx = idx[same_f]
        sc = sl_scores[sub_idx]
        ya = is_ans[sub_idx]
        ord_s = np.argsort(-sc, kind="mergesort")
        hits = np.flatnonzero(ya[ord_s[:CUT]])
        rr = (1.0 / float(hits[0] + 1)) if len(hits) else 0.0
        rr_all.append(rr)
        if len(sub_idx) >= 2:
            rr_multi.append(rr)
    return {
        "n_with_ans_in_sl": len(rr_all),
        "mrr25_all_ans_in_sl": round(float(np.mean(rr_all)), 4) if rr_all else 0.0,
        "n_multi_isomer": len(rr_multi),
        "mrr25_multi_isomer": round(float(np.mean(rr_multi)), 4) if rr_multi else 0.0,
    }


def paired_summary(
    rr_base: pd.Series,
    rr_var: pd.Series,
    p_base: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict:
    a = rr_base.to_numpy(np.float64)
    b = rr_var.to_numpy(np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "better": int((x > 0).sum()),
        "worse": int((x < 0).sum()),
        "first_place_base": int((p_base == 1).sum()),
        "first_place_variant": int((p_var == 1).sum()),
    }


def evaluate_all_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
    subset_mask: pd.Series | None = None,
) -> dict:
    """Evaluate paired MRR@25 across all dev datasets, pooled slices, folds 0-4 only, polarity, and annotation."""
    m = meta.set_index("molecule_id")
    if subset_mask is not None:
        m = m[subset_mask.reindex(m.index).fillna(False).to_numpy(bool)]

    slices: dict[str, pd.Index] = {
        "dev_pooled": m.index,
        "dev_folds_0_4_only": m.index[m["fold"] != "external_check"],
        "np_pooled": m.index[m["dataset"].isin(NP_DATASETS)],
        "np_folds_0_4_only": m.index[m["dataset"].isin(NP_DATASETS) & (m["fold"] != "external_check")],
    }
    for ds in DEV_DATASETS:
        idx = m.index[m["dataset"] == ds]
        if len(idx):
            slices[ds] = idx
    for pol in ("pos_only", "both", "neg_only"):
        idx = m.index[m["polarity"] == pol]
        if len(idx):
            slices[f"dev_{pol}"] = idx
        idx_np = m.index[m["dataset"].isin(NP_DATASETS) & (m["polarity"] == pol)]
        if len(idx_np):
            slices[f"np_{pol}"] = idx_np
    slices["dev_annotated"] = m.index[~m["pubchem_only"]]
    slices["dev_pubchem_only"] = m.index[m["pubchem_only"]]
    slices["np_annotated"] = m.index[m["dataset"].isin(NP_DATASETS) & (~m["pubchem_only"])]
    slices["np_pubchem_only"] = m.index[m["dataset"].isin(NP_DATASETS) & m["pubchem_only"]]

    out = {}
    for sname, sidx in slices.items():
        if len(sidx) == 0:
            continue
        out[sname] = paired_summary(
            rr_base.reindex(sidx), rr_var.reindex(sidx),
            p_base.reindex(sidx), p_var.reindex(sidx),
            rng,
        )
    return out


# ---------------------------------------------------------------------------- Packed Dataset Construction & CV Runners

def build_combined_shortlists(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    ranker_names: list[str],
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    include_library: bool = False,
    lib_mode: str = "twins",  # "twins" or "noref"
    include_analogue: bool = False,
) -> tuple[SR.PackedShortlists, pd.DataFrame, np.ndarray]:
    """Assemble strictly zero-identity packed shortlists across all 4 dev datasets."""
    sl_frames = []
    X_parts = []
    mol_ids_all: list[str] = []
    mol_ds_all: list[str] = []
    mol_fold_all: list[str] = []
    mol_code_parts = []
    is_ans_parts = []
    meta_idx = meta.set_index("molecule_id")

    mol_offset = 0
    feat_names: list[str] = []
    feat_groups: dict[str, list[str]] = {}

    for ds in DEV_DATASETS:
        df = dfs[ds]
        in_sl = df["in_shortlist"].to_numpy(bool)
        df_sl = df.loc[in_sl].copy()
        mols = sorted(df_sl["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        local_mol = df_sl["molecule_id"].map(mp).to_numpy(np.int64)

        rcos_sl = {rn: rankers_by_ds[ds][rn][in_sl] for rn in ranker_names}
        rich_sl = df_sl[list(SR.RICH_GLACIER_COLS)].to_numpy(np.float64)
        qctx_ds = {
            k: meta_idx.loc[mols, k].to_numpy(np.float64)
            for k in (
                "log1p_n_pos_spectra",
                "log1p_n_neg_spectra",
                "log1p_mean_pos_peaks",
                "log1p_mean_neg_peaks",
                "mean_query_entropy",
                "has_pos_query",
                "has_neg_query",
            )
        }
        lib_ex = df_sl[f"lib_{lib_mode}_exact"].to_numpy(np.float64) if include_library else None
        lib_any = df_sl[f"lib_{lib_mode}_any"].to_numpy(np.float64) if include_library else None
        ana_v = df_sl["raw_ana"].to_numpy(np.float64) if include_analogue else None

        X_ds, feat_names, feat_groups = SR.build_shortlist_features(
            mol_codes=local_mol,
            ranker_cosines=rcos_sl,
            rich_glacier=rich_sl,
            formula_llr=df_sl["formula_llr"].to_numpy(np.float64),
            formula_key=df_sl["formula_key"].to_numpy(np.uint64),
            frag_water=df_sl["raw_frag_water"].to_numpy(np.float64),
            loss=df_sl["raw_loss"].to_numpy(np.float64),
            query_ctx=qctx_ds,
            ranker_names=ranker_names,
            lib_exact_sim=lib_ex,
            lib_any_sim=lib_any,
            analogue_sim=ana_v,
        )

        X_parts.append(X_ds)
        mol_code_parts.append(local_mol + mol_offset)
        is_ans_parts.append(df_sl["is_answer"].to_numpy(bool))
        df_sl["dataset"] = ds
        df_sl["global_mol"] = local_mol + mol_offset
        sl_frames.append(df_sl)

        mol_ids_all.extend(mols)
        mol_ds_all.extend([ds] * len(mols))
        mol_fold_all.extend(meta_idx.loc[mols, "fold"].astype(str).tolist())
        mol_offset += len(mols)

    X_flat = np.concatenate(X_parts, axis=0)
    mol_flat = np.concatenate(mol_code_parts, axis=0)
    ans_flat = np.concatenate(is_ans_parts, axis=0)
    df_sl_all = pd.concat(sl_frames, ignore_index=True)

    packed = SR.pack_shortlists(
        X_flat=X_flat,
        mol_codes=mol_flat,
        is_answer=ans_flat,
        mol_ids=mol_ids_all,
        mol_datasets=mol_ds_all,
        mol_folds=mol_fold_all,
        feature_names=feat_names,
        feature_groups=feat_groups,
    )
    return packed, df_sl_all, mol_flat


def _train_predict_job(job: tuple) -> tuple:
    """Spawn-safe worker: train one SetRank model and predict all requested view subsets."""
    (
        tag, packed_X, packed_mask, packed_labels, packed_fnames,
        tr_idx, va_idx, te_idx, ext_idx, cfg_dict, feature_mask,
        views_te, views_ext, run_null, null_seed, torch_threads,
    ) = job
    torch.set_num_threads(int(torch_threads))
    M = packed_X.shape[0]
    packed_min = SR.PackedShortlists(
        X=packed_X, mask=packed_mask, labels=packed_labels,
        row_indices=np.zeros((M, packed_X.shape[1]), dtype=np.int64),
        mol_ids=[""] * M, datasets=np.array([""] * M, dtype=object),
        folds=np.array([""] * M, dtype=object), feature_names=packed_fnames,
    )
    cfg = SR.TrainConfig(**cfg_dict)
    model, info = SR.train_setrank_model(packed_min, tr_idx, va_idx, cfg, feature_mask=feature_mask)
    te_out = {
        vn: SR.predict_setrank_padded(model, vX, vm, feature_mask=feature_mask)
        for vn, (vX, vm) in views_te.items()
    }
    ext_out = {
        vn: SR.predict_setrank_padded(model, vX, vm, feature_mask=feature_mask)
        for vn, (vX, vm) in views_ext.items()
    } if len(ext_idx) else {}
    nc_out = None
    if run_null:
        first_vn = next(iter(views_te.keys()))
        vX, vm = views_te[first_vn]
        # Build minimal PackedShortlists for null control over te_idx
        sub_M = len(te_idx)
        pk_sub = SR.PackedShortlists(
            X=vX, mask=vm, labels=packed_labels[te_idx],
            row_indices=np.zeros((sub_M, vX.shape[1]), dtype=np.int64),
            mol_ids=[""] * sub_M, datasets=np.array([""] * sub_M, dtype=object),
            folds=np.array([""] * sub_M, dtype=object), feature_names=packed_fnames,
        )
        nc_out = SR.null_query_control(model, pk_sub, np.arange(sub_M), feature_mask=feature_mask, seed=null_seed)
    return tag, info, te_out, ext_out, nc_out


def run_oof_cv(
    packed: SR.PackedShortlists,
    n_flat_rows: int,
    base_cfg: SR.TrainConfig,
    seeds: Sequence[int] = (42,),
    feature_mask: np.ndarray | None = None,
    eval_packeds: dict[str, SR.PackedShortlists] | None = None,
    run_null_control: bool = False,
    workers: int = 1,
    torch_threads: int = 2,
) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
    """Run strict nested 5-fold OOF CV (inner-val fold held out inside each outer fold!).

    Rows with `fold == 'external_check'` are STRICTLY EXCLUDED from all train/inner_val splits
    and scored via the average of the 5 outer fold models (never trained or validated on them).
    When `eval_packeds` is a dict of `{view_name: PackedShortlists}`, predicts every view using
    the exact same trained fold models (zero redundant training).
    """
    splits = SR.make_nested_cv_splits(packed.folds)
    multi = eval_packeds is not None
    views = eval_packeds if multi else {"default": packed}
    M, K = packed.mask.shape
    oof_by_view = {vn: np.zeros((M, K), dtype=np.float64) for vn in views}
    ext_idx = np.flatnonzero(packed.folds == "external_check")
    ext_by_view = {vn: np.zeros((len(ext_idx), K), dtype=np.float64) for vn in views}

    jobs = []
    for fk in ("0", "1", "2", "3", "4"):
        sp = splits[fk]
        tr_idx, va_idx, te_idx = sp["train"], sp["inner_val"], sp["outer_test"]
        views_te = {vn: (vp.X[te_idx], vp.mask[te_idx]) for vn, vp in views.items()}
        views_ext = {vn: (vp.X[ext_idx], vp.mask[ext_idx]) for vn, vp in views.items()} if len(ext_idx) else {}
        for si, sd in enumerate(seeds):
            cfg_dict = {**base_cfg.__dict__, "seed": int(sd) + int(fk) * 100}
            jobs.append((
                (fk, si), packed.X, packed.mask, packed.labels, packed.feature_names,
                tr_idx, va_idx, te_idx, ext_idx, cfg_dict, feature_mask,
                views_te, views_ext, bool(run_null_control and si == 0), 1000 + int(fk), torch_threads,
            ))

    if workers > 1 and len(jobs) > 1:
        n_w = min(int(workers), len(jobs))
        with mp.get_context("spawn").Pool(n_w) as pool:
            job_results = pool.map(_train_predict_job, jobs)
    else:
        job_results = [_train_predict_job(j) for j in jobs]

    fold_infos: dict[str, dict] = {
        f"fold_{fk}": {"val_fold": splits[fk]["val_fold"], "n_outer_test": int(len(splits[fk]["outer_test"])), "seeds": []}
        for fk in ("0", "1", "2", "3", "4")
    }
    null_controls: dict[str, dict] = {}
    te_acc = {fk: {vn: np.zeros((len(splits[fk]["outer_test"]), K), dtype=np.float64) for vn in views} for fk in ("0", "1", "2", "3", "4")}

    for (fk, _si), info, te_out, ext_out, nc_out in job_results:
        fold_infos[f"fold_{fk}"]["seeds"].append(info)
        for vn in views:
            te_acc[fk][vn] += te_out[vn] / float(len(seeds))
            if len(ext_idx):
                ext_by_view[vn] += ext_out[vn] / (5.0 * float(len(seeds)))
        if nc_out is not None:
            null_controls[f"fold_{fk}"] = nc_out

    for fk in ("0", "1", "2", "3", "4"):
        te_idx = splits[fk]["outer_test"]
        for vn in views:
            oof_by_view[vn][te_idx] = te_acc[fk][vn]

    flat_by_view: dict[str, np.ndarray] = {}
    for vn, vp in views.items():
        if len(ext_idx):
            oof_by_view[vn][ext_idx] = ext_by_view[vn]
        fl = SR.unpack_padded_scores(oof_by_view[vn], vp, n_flat_rows)
        if np.isnan(fl).any():
            raise RuntimeError(f"OOF CV view={vn} left {int(np.isnan(fl).sum())} NaN shortlist rows")
        flat_by_view[vn] = fl

    summary = {"folds": fold_infos, "n_external_check_excluded_from_train": int(len(ext_idx))}
    if run_null_control:
        tot_m = sum(v["molecules"] for v in null_controls.values())
        summary["null_query_control"] = {
            "per_fold": null_controls,
            "max_zeroed_logit_spread": max(v["zeroed_max_logit_spread"] for v in null_controls.values()),
            "pooled_analytic_random_mrr25": round(sum(v["analytic_random_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "pooled_zeroed_random_tie_mrr25": round(sum(v["zeroed_random_tie_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "pooled_permuted_features_mrr25": round(sum(v["permuted_features_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "all_folds_passed": all(v["passed"] for v in null_controls.values()),
        }
    return (flat_by_view if multi else flat_by_view["default"]), summary


def run_lodo_transfer(
    packed: SR.PackedShortlists,
    n_flat_rows: int,
    train_datasets: Sequence[str],
    test_datasets: Sequence[str],
    base_cfg: SR.TrainConfig,
    seeds: Sequence[int] = (42,),
    workers: int = 1,
    torch_threads: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run strict Leave-One-Dataset-Out zero-shot transfer.

    Trains 5 models strictly inside `train_datasets` (each holding out 1 inner-val fold `0..4`,
    strictly excluding `external_check` and 100% blind to `test_datasets`!).
    Returns `(ens5_flat_scores_on_test, single_val4_flat_scores_on_test, info)`.
    """
    te_idx = SR.make_lodo_split(packed.datasets, packed.folds, train_datasets, test_datasets, val_fold="4")["outer_test"]
    K = packed.mask.shape[1]
    views_te = {"default": (packed.X[te_idx], packed.mask[te_idx])}
    jobs = []
    for vf in ("0", "1", "2", "3", "4"):
        sp = SR.make_lodo_split(packed.datasets, packed.folds, train_datasets, test_datasets, val_fold=vf)
        tr_idx, va_idx = sp["train"], sp["inner_val"]
        for si, sd in enumerate(seeds):
            cfg_dict = {**base_cfg.__dict__, "seed": int(sd) + int(vf) * 100}
            jobs.append((
                (vf, si), packed.X, packed.mask, packed.labels, packed.feature_names,
                tr_idx, va_idx, te_idx, np.zeros(0, dtype=np.int64), cfg_dict, None,
                views_te, {}, False, 0, torch_threads,
            ))

    if workers > 1 and len(jobs) > 1:
        n_w = min(int(workers), len(jobs))
        with mp.get_context("spawn").Pool(n_w) as pool:
            job_results = pool.map(_train_predict_job, jobs)
    else:
        job_results = [_train_predict_job(j) for j in jobs]

    ens_preds = np.zeros((len(te_idx), K), dtype=np.float64)
    single_preds = np.zeros((len(te_idx), K), dtype=np.float64)
    val_infos: dict[str, list] = {f"val_fold_{vf}": [] for vf in ("0", "1", "2", "3", "4")}

    for (vf, _si), info, te_out, _, _ in job_results:
        val_infos[f"val_fold_{vf}"].append(info)
        pred = te_out["default"]
        ens_preds += pred / (5.0 * float(len(seeds)))
        if vf == "4":
            single_preds += pred / float(len(seeds))

    ens_flat = SR.unpack_padded_scores(ens_preds, packed, n_flat_rows, mol_indices=te_idx)
    single_flat = SR.unpack_padded_scores(single_preds, packed, n_flat_rows, mol_indices=te_idx)
    return ens_flat, single_flat, {
        "train_datasets": list(train_datasets),
        "test_datasets": list(test_datasets),
        "n_test_molecules": int(len(te_idx)),
        "inner_cv_folds": val_infos,
    }


def score_flat_across_datasets(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    df_sl_all: pd.DataFrame,
    sl_scores_flat: np.ndarray,
    lib_cond: str = "nolib",
    cutoff: float = score.CUTOFF,
    datasets: Sequence[str] = DEV_DATASETS,
) -> tuple[pd.Series, pd.Series]:
    """Evaluate a flat shortlist score vector across `datasets`, returning `(place, rr@25)` indexed by `molecule_id`."""
    lib_col = None if lib_cond == "nolib" else f"lib_{lib_cond}_any"
    p_parts, rr_parts = [], []
    ds_col = df_sl_all["dataset"].to_numpy(object)
    for ds in datasets:
        pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
        ds_sl_scores = sl_scores_flat[ds_col == ds]
        full_scores = embed_shortlist_scores_into_pack(dfs[ds], ds_sl_scores)
        p_s, rr_s = eval_scores_on_pack(dfs[ds], full_scores, pop_mids, lib_col=lib_col, cutoff=cutoff)
        p_parts.append(p_s)
        rr_parts.append(rr_s)
    return pd.concat(p_parts), pd.concat(rr_parts)


def compute_w1_baselines(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    ranker_names: list[str],
) -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Compute exact Wave 1 `W1_t2_ae_ts` (`0.461`), `W1_no_ana`, `W1_spectral_only`, and `W1_spectral_plus_ana`."""
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w = float(cfg.weights["formula"])
    b_w = float(cfg.weights["cosine"])
    c_w = float(cfg.weights["glacier"])

    out: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {
        "W1_t2_ae_ts": {},
        "W1_t2_ae_ts_no_ana": {},
        "W1_spectral_only": {},
        "W1_spectral_plus_ana": {},
    }
    for cond in ("nolib", "twins", "noref"):
        lib_col = None if cond == "nolib" else f"lib_{cond}_any"
        acc = {k: ([], []) for k in out}
        for ds in DEV_DATASETS:
            df = dfs[ds]
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            in_sl = df["in_shortlist"].to_numpy(bool)
            has_gl = df["has_glacier"].to_numpy(bool)
            g_term = np.where(has_gl, c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
            cos_mean = np.mean(np.stack([rankers_by_ds[ds][rn] for rn in ranker_names], axis=0), axis=0)
            pfs_cur = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * cos_mean
            frag = df["frag"].to_numpy(np.float64)
            ana = df["ana"].to_numpy(np.float64)

            s_w1 = ((pfs_cur + g_term) + frag) + ana
            s_w1_noana = (pfs_cur + g_term) + frag
            # Pure spectral (ZERO prior!) restricted identically to shortlist for clean apples-to-apples Stage A
            spec_sl = a_w * df["formula_llr"].to_numpy(np.float64)[in_sl] + b_w * cos_mean[in_sl] + g_term[in_sl] + frag[in_sl]
            s_spec = embed_shortlist_scores_into_pack(df, spec_sl)
            s_spec_ana = embed_shortlist_scores_into_pack(df, spec_sl + ana[in_sl])

            for k, sc in (
                ("W1_t2_ae_ts", s_w1),
                ("W1_t2_ae_ts_no_ana", s_w1_noana),
                ("W1_spectral_only", s_spec),
                ("W1_spectral_plus_ana", s_spec_ana),
            ):
                p_s, rr_s = eval_scores_on_pack(df, sc, pop_mids, lib_col=lib_col)
                acc[k][0].append(p_s)
                acc[k][1].append(rr_s)
        for k in out:
            out[k][cond] = (pd.concat(acc[k][0]), pd.concat(acc[k][1]))
    return out


def compute_parameter_free_scores(
    df_sl_all: pd.DataFrame,
    mol_flat: np.ndarray,
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    ranker_names: list[str],
    dfs: dict[str, pd.DataFrame],
    include_lib_cond: str | None = None,
) -> dict[str, np.ndarray]:
    """Compute zero-parameter Rank-Product, RRF (k=60 & k=10), and Equal-Weight Z-Score Sum."""
    cos_parts = []
    for ds in DEV_DATASETS:
        in_sl = dfs[ds]["in_shortlist"].to_numpy(bool)
        cm = np.mean(np.stack([rankers_by_ds[ds][rn][in_sl] for rn in ranker_names], axis=0), axis=0)
        cos_parts.append(cm)
    cos_mean = np.concatenate(cos_parts, axis=0)

    g_hyb = df_sl_all["glacier_hybrid"].to_numpy(np.float64)
    # Polarity-aware coverage minus missing peaks (falls back smoothly for neg_only & both!)
    g_cov_miss = df_sl_all["glacier_fwd_cov"].to_numpy(np.float64) - df_sl_all["glacier_rev_miss"].to_numpy(np.float64)
    fllr = df_sl_all["formula_llr"].to_numpy(np.float64)
    frag_w = df_sl_all["raw_frag_water"].to_numpy(np.float64)

    modalities: dict[str, np.ndarray] = {
        "cos_mean": cos_mean,
        "glacier_hybrid": g_hyb,
        "glacier_cov_minus_miss": g_cov_miss,
        "formula_llr": fllr,
        "frag_water": frag_w,
    }
    if include_lib_cond is not None:
        raw_lib = np.nan_to_num(df_sl_all[f"lib_{include_lib_cond}_any"].to_numpy(np.float64), nan=0.0)
        modalities["lib_sim_floored"] = np.maximum(0.0, raw_lib - 0.45)

    return {
        "rank_product": SR.rank_product_score(mol_flat, modalities),
        "rrf_k60": SR.rrf_score(mol_flat, modalities, k=60.0),
        "rrf_k10": SR.rrf_score(mol_flat, modalities, k=10.0),
        "zscore_sum": SR.zscore_sum_score(mol_flat, modalities),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--workers", type=int, default=15, help="Parallel spawn workers for fold x seed training")
    ap.add_argument("--torch-threads", type=int, default=2, help="PyTorch threads per training worker")
    ap.add_argument("--ranker-cosines", action="append", default=[], help="Extra ranker cache NAME:DIR (repeatable)")
    ap.add_argument("--replace-rankers", action="store_true", help="Replace default 3 rankers with --ranker-cosines")
    ap.add_argument("--seeds", type=int, default=3, help="Number of seeds averaged per CV fold (default: 3)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--cache-dir", default=str(OUT / "setrank" / "dev_cache"))
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "setrank" / "setrank_dev.json"))
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--only-cache", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(int(args.torch_threads))
    t_start = time.time()
    rng = np.random.default_rng(0)

    # 1. Build/load compact dev feature cache (strictly dev unseen folds 0-4, zero CASMI)
    cache_dir = Path(args.cache_dir)
    dfs, meta = build_or_load_dev_cache(cache_dir, processes=args.processes, rebuild=args.rebuild_cache)
    ranker_names, rankers_by_ds = attach_custom_rankers(dfs, args.ranker_cosines, args.replace_rankers)
    log(f"Active rankers ({len(ranker_names)}): {ranker_names}")

    # 2. Exact Wave 1 W1_t2_ae_ts baseline parity check
    w1 = compute_w1_baselines(dfs, meta, rankers_by_ds, ranker_names)
    m_idx = meta.set_index("molecule_id")
    env_ids = m_idx.index[m_idx["dataset"] == "enveda_natural_products"]
    np_ids = m_idx.index[m_idx["dataset"].isin(NP_DATASETS)]
    log(
        f"Baseline parity W1_t2_ae_ts (0.461): "
        f"Dev={w1['W1_t2_ae_ts']['nolib'][1].mean():.4f} (nolib) / {w1['W1_t2_ae_ts']['twins'][1].mean():.4f} (S5 tw) / {w1['W1_t2_ae_ts']['noref'][1].mean():.4f} (S5 nr) | "
        f"NP={w1['W1_t2_ae_ts']['nolib'][1].reindex(np_ids).mean():.4f} | "
        f"Enveda={w1['W1_t2_ae_ts']['nolib'][1].reindex(env_ids).mean():.4f} (nolib) / "
        f"{w1['W1_t2_ae_ts']['twins'][1].reindex(env_ids).mean():.4f} (S5 tw) / "
        f"{w1['W1_t2_ae_ts']['noref'][1].reindex(env_ids).mean():.4f} (S5 nr)"
    )
    log(
        f"Baseline W1_spectral_only (ZERO prior): "
        f"Dev={w1['W1_spectral_only']['nolib'][1].mean():.4f} | "
        f"NP={w1['W1_spectral_only']['nolib'][1].reindex(np_ids).mean():.4f} | "
        f"Enveda={w1['W1_spectral_only']['nolib'][1].reindex(env_ids).mean():.4f}"
    )

    if args.only_cache:
        log("Cache built and baseline parity verified (--only-cache). Exiting.")
        return

    # 3. Build Pure Spectral (nolib) packed shortlists
    packed_nolib, df_sl_all, mol_flat = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=False, include_analogue=False,
    )
    n_flat = len(df_sl_all)
    prior_flat = df_sl_all["prior"].to_numpy(np.float64)
    log(
        f"Packed Pure Spectral shortlists: M={len(packed_nolib.mol_ids):,} mols, "
        f"K_max={packed_nolib.X.shape[1]}, D={packed_nolib.X.shape[2]} features "
        f"(external_check rows in dev={int((packed_nolib.folds == 'external_check').sum())}, strictly excluded from training)"
    )

    seed_list = [42 + 17 * i for i in range(max(1, int(args.seeds)))]
    results: dict = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rankers": ranker_names,
        "feature_schema_nolib": packed_nolib.feature_names,
        "feature_groups_nolib": packed_nolib.feature_groups,
        "seeds": seed_list,
        "n_molecules": {
            "dev_pooled": int(len(meta)),
            "dev_folds_0_4_only": int((meta["fold"] != "external_check").sum()),
            "np_pooled": int(meta["dataset"].isin(NP_DATASETS).sum()),
            **{ds: int((meta["dataset"] == ds).sum()) for ds in DEV_DATASETS},
        },
        "baselines_w1": {},
    }
    for bname in ("W1_t2_ae_ts", "W1_t2_ae_ts_no_ana", "W1_spectral_only", "W1_spectral_plus_ana"):
        results["baselines_w1"][bname] = {}
        for cond in ("nolib", "twins", "noref"):
            p_b, rr_b = w1[bname][cond]
            results["baselines_w1"][bname][cond] = evaluate_all_slices(meta, rr_b, p_b, rr_b, p_b, rng)

    # ======================================================================== TEST 1: PURE SPECTRAL (ZERO PRIOR, NOLIB)
    log("=== TEST 1: Pure Spectral Comparison (ZERO priors, ZERO library) ===")
    p_w1spec, rr_w1spec = w1["W1_spectral_only"]["nolib"]
    pf_scores = compute_parameter_free_scores(df_sl_all, mol_flat, rankers_by_ds, ranker_names, dfs, include_lib_cond=None)

    # Extract W1_spectral_only flat shortlist scores for within-formula isomer parity
    cfg_w = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    cos_sl_parts = [
        np.mean(np.stack([rankers_by_ds[ds][rn][dfs[ds]["in_shortlist"].to_numpy(bool)] for rn in ranker_names], axis=0), axis=0)
        for ds in DEV_DATASETS
    ]
    w1_spec_flat = (
        float(cfg_w.weights["formula"]) * df_sl_all["formula_llr"].to_numpy(np.float64)
        + float(cfg_w.weights["cosine"]) * np.concatenate(cos_sl_parts)
        + np.where(df_sl_all["has_glacier"].to_numpy(bool), float(cfg_w.weights["glacier"]) * df_sl_all["glacier_hybrid"].to_numpy(np.float64), 0.0)
        + df_sl_all["frag"].to_numpy(np.float64)
    )

    test1: dict = {
        "within_formula_isomers": {
            "W1_spectral_only": eval_within_formula_isomers(df_sl_all, w1_spec_flat),
        },
        "vs_W1_spectral_only": {},
        "vs_rank_product": {},
    }
    pf_eval: dict[str, tuple[pd.Series, pd.Series]] = {}
    for pname, sc in pf_scores.items():
        p_s, rr_s = score_flat_across_datasets(dfs, meta, df_sl_all, sc, lib_cond="nolib")
        pf_eval[pname] = (p_s, rr_s)
        test1["vs_W1_spectral_only"][pname] = evaluate_all_slices(meta, rr_w1spec, p_w1spec, rr_s, p_s, rng)
        test1["within_formula_isomers"][pname] = eval_within_formula_isomers(df_sl_all, sc)
        log(
            f"  [Test 1 / {pname:16s}] Dev={rr_s.mean():.4f} ({rr_s.mean()-rr_w1spec.mean():+.4f}) | "
            f"NP={rr_s.reindex(np_ids).mean():.4f} ({rr_s.reindex(np_ids).mean()-rr_w1spec.reindex(np_ids).mean():+.4f}) | "
            f"Enveda={rr_s.reindex(env_ids).mean():.4f} | Iso-multi={test1['within_formula_isomers'][pname]['mrr25_multi_isomer']:.4f}"
        )

    p_rp, rr_rp = pf_eval["rank_product"]

    # Train 6 clean Stage A variants (from-scratch vs residual-to-zscore vs linear-gated SetRank x ListNet CE vs LambdaRank MRR, + pure linear zero-ID control!)
    stage_a_variants = {
        "linear_zero_id": SR.TrainConfig(
            loss_name="listnet_ce", residual_mode="linear_gated", n_layers=0,
            lr_lin=2e-2, weight_decay_lin=1e-2, batch_size=128, max_epochs=40, patience=10,
        ),
        "setrank_ce": SR.TrainConfig(
            loss_name="listnet_ce", residual_mode="none", d_model=64, n_heads=4, n_layers=2, dim_ff=128,
            batch_size=128, lr=1.5e-3, dropout=0.20, weight_decay=1e-2, max_epochs=args.epochs, patience=8,
        ),
        "setrank_lambda": SR.TrainConfig(
            loss_name="lambdarank_mrr", residual_mode="none", d_model=64, n_heads=4, n_layers=2, dim_ff=128,
            batch_size=128, lr=1.5e-3, dropout=0.20, weight_decay=1e-2, max_epochs=args.epochs, patience=8,
        ),
        "setrank_res_zscore_ce": SR.TrainConfig(
            loss_name="listnet_ce", residual_mode="zscore", d_model=64, n_heads=4, n_layers=2, dim_ff=128,
            batch_size=128, lr=1.5e-3, dropout=0.20, weight_decay=1e-2, max_epochs=args.epochs, patience=8,
        ),
        "setrank_gated_ce": SR.TrainConfig(
            loss_name="listnet_ce", residual_mode="linear_gated", d_model=64, n_heads=4, n_layers=2, dim_ff=128,
            batch_size=128, lr_lin=2e-2, weight_decay_lin=1e-2, lr=5e-4, dropout=0.30, weight_decay=1e-1,
            max_epochs=args.epochs, patience=8,
        ),
        "setrank_gated_lambda": SR.TrainConfig(
            loss_name="lambdarank_mrr", residual_mode="linear_gated", d_model=64, n_heads=4, n_layers=2, dim_ff=128,
            batch_size=128, lr_lin=2e-2, weight_decay_lin=1e-2, lr=5e-4, dropout=0.30, weight_decay=1e-1,
            max_epochs=args.epochs, patience=8,
        ),
    }
    oof_scores_by_var: dict[str, np.ndarray] = {}
    oof_info_by_var: dict[str, dict] = {}
    oof_eval_by_var: dict[str, tuple[pd.Series, pd.Series]] = {}

    for vname, vcfg in stage_a_variants.items():
        t_v = time.time()
        sc_oof, vinfo = run_oof_cv(
            packed_nolib, n_flat, vcfg, seeds=seed_list,
            run_null_control=(vname in ("setrank_ce", "setrank_gated_ce")),
            workers=args.workers, torch_threads=args.torch_threads,
        )
        oof_scores_by_var[vname] = sc_oof
        oof_info_by_var[vname] = vinfo
        p_s, rr_s = score_flat_across_datasets(dfs, meta, df_sl_all, sc_oof, lib_cond="nolib")
        oof_eval_by_var[vname] = (p_s, rr_s)
        test1["vs_W1_spectral_only"][vname] = evaluate_all_slices(meta, rr_w1spec, p_w1spec, rr_s, p_s, rng)
        test1["vs_rank_product"][vname] = evaluate_all_slices(meta, rr_rp, p_rp, rr_s, p_s, rng)
        test1["within_formula_isomers"][vname] = eval_within_formula_isomers(df_sl_all, sc_oof)
        log(
            f"  [Test 1 / {vname:22s}] ({time.time()-t_v:.1f}s) "
            f"Dev={rr_s.mean():.4f} ({rr_s.mean()-rr_w1spec.mean():+.4f} vs W1sp, {rr_s.mean()-rr_rp.mean():+.4f} vs RP) | "
            f"NP={rr_s.reindex(np_ids).mean():.4f} ({rr_s.reindex(np_ids).mean()-rr_w1spec.reindex(np_ids).mean():+.4f}) | "
            f"Enveda={rr_s.reindex(env_ids).mean():.4f} | Iso-multi={test1['within_formula_isomers'][vname]['mrr25_multi_isomer']:.4f}"
        )

    # Pick best Transformer SetRank Stage A variant by pooled Dev folds 0-4 OOF MRR@25
    dev04_ids = m_idx.index[m_idx["fold"] != "external_check"]
    setrank_only_names = [k for k in stage_a_variants if k != "linear_zero_id"]
    best_stage_a_name = max(
        setrank_only_names,
        key=lambda vn: oof_eval_by_var[vn][1].reindex(dev04_ids).mean(),
    )
    best_stage_a_cfg = stage_a_variants[best_stage_a_name]
    log(f"Selected primary Stage A variant on dev folds 0-4 OOF: {best_stage_a_name}")
    # Also ensure null control was run on the selected winner
    if "null_query_control" not in oof_info_by_var[best_stage_a_name]:
        _, nc_info = run_oof_cv(
            packed_nolib, n_flat, best_stage_a_cfg, seeds=(seed_list[0],),
            run_null_control=True, workers=args.workers, torch_threads=args.torch_threads,
        )
        oof_info_by_var[best_stage_a_name]["null_query_control"] = nc_info["null_query_control"]

    test1["selected_stage_a"] = best_stage_a_name
    test1["training_info"] = oof_info_by_var
    results["test1_pure_spectral"] = test1

    # ======================================================================== TEST 2: LODO ZERO-SHOT TRANSFER
    log("=== TEST 2: Leave-One-Dataset-Out (LODO) Zero-Shot Transfer ===")
    lodo_specs = {
        "LODO1_pub_gnps_to_enveda_timsbench": (
            ("public_natural_products", "gnps_timstof_stress"),
            ("enveda_natural_products", "timsbench_plant_standards"),
        ),
        "LODO2_gnps_to_np_pooled": (
            ("gnps_timstof_stress",),
            ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
        ),
        "LODO3_np_to_gnps": (
            ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
            ("gnps_timstof_stress",),
        ),
    }
    test2: dict = {}
    lodo_flat_by_name: dict[str, tuple[np.ndarray, Sequence[str]]] = {}
    for lname, (tr_ds, te_ds) in lodo_specs.items():
        t_l = time.time()
        ens_flat, single_flat, linfo = run_lodo_transfer(
            packed_nolib, n_flat, tr_ds, te_ds, best_stage_a_cfg, seeds=seed_list,
            workers=args.workers, torch_threads=args.torch_threads,
        )
        lodo_flat_by_name[lname] = (ens_flat, te_ds)
        p_ens, rr_ens = score_flat_across_datasets(dfs, meta, df_sl_all, ens_flat, lib_cond="nolib", datasets=te_ds)
        p_sgl, rr_sgl = score_flat_across_datasets(dfs, meta, df_sl_all, single_flat, lib_cond="nolib", datasets=te_ds)
        te_ids = m_idx.index[m_idx["dataset"].isin(te_ds)]
        te_mask = meta["dataset"].isin(te_ds)

        # Also evaluate Stage B soft-capped prior on LODO zero-shot across nolib, S5 twins, S5 noref!
        lodo_stage_b = {}
        p_w1_full, rr_w1_full = w1["W1_t2_ae_ts"]["nolib"]
        for dmax in (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, float("inf")):
            dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
            sc_b = SR.apply_bounded_prior(
                np.nan_to_num(ens_flat, nan=0.0), prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True,
            )
            p_b, rr_b = score_flat_across_datasets(dfs, meta, df_sl_all, sc_b, lib_cond="nolib", datasets=te_ds)
            p_btw, rr_btw = score_flat_across_datasets(dfs, meta, df_sl_all, sc_b, lib_cond="twins", datasets=te_ds)
            p_bnr, rr_bnr = score_flat_across_datasets(dfs, meta, df_sl_all, sc_b, lib_cond="noref", datasets=te_ds)
            p_w1_tw, rr_w1_tw = w1["W1_t2_ae_ts"]["twins"]
            p_w1_nr, rr_w1_nr = w1["W1_t2_ae_ts"]["noref"]
            lodo_stage_b[dkey] = {
                "vs_W1_t2_ae_ts": paired_summary(rr_w1_full.reindex(te_ids), rr_b.reindex(te_ids), p_w1_full.reindex(te_ids), p_b.reindex(te_ids), rng),
                "vs_W1_t2_ae_ts_S5_twins": paired_summary(rr_w1_tw.reindex(te_ids), rr_btw.reindex(te_ids), p_w1_tw.reindex(te_ids), p_btw.reindex(te_ids), rng),
                "vs_W1_t2_ae_ts_S5_noref": paired_summary(rr_w1_nr.reindex(te_ids), rr_bnr.reindex(te_ids), p_w1_nr.reindex(te_ids), p_bnr.reindex(te_ids), rng),
                "vs_W1_spectral_only": paired_summary(rr_w1spec.reindex(te_ids), rr_b.reindex(te_ids), p_w1spec.reindex(te_ids), p_b.reindex(te_ids), rng),
                "by_slice_vs_W1_t2_ae_ts": evaluate_all_slices(meta, rr_w1_full, p_w1_full, rr_b, p_b, rng, subset_mask=te_mask),
            }

        test2[lname] = {
            "info": linfo,
            "pure_spectral_ens5_vs_W1_spectral": paired_summary(rr_w1spec.reindex(te_ids), rr_ens.reindex(te_ids), p_w1spec.reindex(te_ids), p_ens.reindex(te_ids), rng),
            "pure_spectral_ens5_vs_rank_product": paired_summary(rr_rp.reindex(te_ids), rr_ens.reindex(te_ids), p_rp.reindex(te_ids), p_ens.reindex(te_ids), rng),
            "pure_spectral_single_val4_vs_W1_spectral": paired_summary(rr_w1spec.reindex(te_ids), rr_sgl.reindex(te_ids), p_w1spec.reindex(te_ids), p_sgl.reindex(te_ids), rng),
            "pure_spectral_ens5_by_slice": evaluate_all_slices(meta, rr_w1spec, p_w1spec, rr_ens, p_ens, rng, subset_mask=te_mask),
            "stage_b_delta_sweep_nolib": lodo_stage_b,
        }
        r_spec = test2[lname]["pure_spectral_ens5_vs_W1_spectral"]
        r_rp = test2[lname]["pure_spectral_ens5_vs_rank_product"]
        r_b3 = lodo_stage_b["3"]["vs_W1_t2_ae_ts"]
        log(
            f"  [Test 2 / {lname}] ({time.time()-t_l:.1f}s, n={len(te_ids)}): "
            f"PureSpec={r_spec['variant']:.4f} ({r_spec['difference']:+.4f} vs W1sp, {r_rp['difference']:+.4f} vs RP) | "
            f"+StageB(d=3)={r_b3['variant']:.4f} ({r_b3['difference']:+.4f} vs W1_0461)"
        )
    results["test2_lodo_zero_shot"] = test2

    # ======================================================================== TEST 3: FULL TWO-STAGE + DELTA SWEEP + LIB/ANA ABLATIONS
    log("=== TEST 3: Full Two-Stage Pipeline (Stage A + Stage B Soft-Capped Prior) ===")
    test3: dict = {"delta_sweep": {}, "norm_and_centering_ablation": {}, "library_and_analogue_ablations": {}}

    # Stage A candidates to sweep across delta_max:
    # - Selected OOF SetRank (and runner-up CE/Lambda if different)
    # - Rank-Product (raw & global_std normalized)
    # - RRF-60 (global_std normalized) & Z-score sum (raw)
    # - W1_spectral_only + Stage B soft-capped prior (control isolating soft-cap prior on linear W1!)
    stage_a_for_b = {
        f"oof_{best_stage_a_name}": (oof_scores_by_var[best_stage_a_name], "none"),
        "oof_linear_zero_id": (oof_scores_by_var["linear_zero_id"], "none"),
        "oof_setrank_ce": (oof_scores_by_var["setrank_ce"], "none"),
        "oof_setrank_gated_ce": (oof_scores_by_var["setrank_gated_ce"], "none"),
        "rank_product_raw": (pf_scores["rank_product"], "none"),
        "rank_product_gstd": (pf_scores["rank_product"], "global_std"),
        "rank_product_pmstd": (pf_scores["rank_product"], "per_molecule_std"),
        "rrf_k60_gstd": (pf_scores["rrf_k60"], "global_std"),
        "rrf_k10_gstd": (pf_scores["rrf_k10"], "global_std"),
        "zscore_sum_raw": (pf_scores["zscore_sum"], "none"),
        "W1_spectral_softcap": (w1_spec_flat, "none"),
    }

    # First compute Rank-Product + Stage B at every delta_max so we can also pair SetRank directly against RP+StageB!
    rp_stage_b_eval: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {}
    for dmax in DELTA_GRID:
        dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
        sc_rp_b = SR.apply_bounded_prior(pf_scores["rank_product"], prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True, stage_a_norm="none")
        rp_stage_b_eval[dkey] = {}
        for cond in ("nolib", "twins", "noref"):
            rp_stage_b_eval[dkey][cond] = score_flat_across_datasets(dfs, meta, df_sl_all, sc_rp_b, lib_cond=cond)

    for mname, (sa_flat, sa_norm) in stage_a_for_b.items():
        test3["delta_sweep"][mname] = {}
        # Global scale estimated strictly on non-external_check rows
        non_ext_rows = df_sl_all["molecule_id"].isin(set(dev04_ids)).to_numpy(bool)
        g_scale = float(np.std(sa_flat[non_ext_rows])) if sa_norm == "global_std" else None
        for dmax in DELTA_GRID:
            dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
            sc_b = SR.apply_bounded_prior(
                sa_flat, prior_flat, delta_max=dmax, mol_codes=mol_flat,
                center_prior=True, stage_a_norm=sa_norm, global_scale=g_scale,
            )
            test3["delta_sweep"][mname][dkey] = {}
            for cond in ("nolib", "twins", "noref"):
                p_v, rr_v = score_flat_across_datasets(dfs, meta, df_sl_all, sc_b, lib_cond=cond)
                p_w1c, rr_w1c = w1["W1_t2_ae_ts"][cond]
                entry = {
                    "vs_W1_t2_ae_ts": evaluate_all_slices(meta, rr_w1c, p_w1c, rr_v, p_v, rng),
                }
                if mname == f"oof_{best_stage_a_name}":
                    # Also pair against W1_no_ana and best RP+StageB!
                    p_na, rr_na = w1["W1_t2_ae_ts_no_ana"][cond]
                    p_rpb, rr_rpb = rp_stage_b_eval[dkey][cond]
                    entry["vs_W1_no_ana"] = evaluate_all_slices(meta, rr_na, p_na, rr_v, p_v, rng)
                    entry["vs_rank_product_same_delta"] = evaluate_all_slices(meta, rr_rpb, p_rpb, rr_v, p_v, rng)
                test3["delta_sweep"][mname][dkey][cond] = entry
        # Compact summary print across delta_max for nolib
        line = " | ".join(
            f"d={dk}:{test3['delta_sweep'][mname][dk]['nolib']['vs_W1_t2_ae_ts']['np_pooled']['variant']:.4f}"
            for dk in ("0", "1", "2", "3", "5", "8", "inf")
        )
        log(f"  [Test 3 NP nolib / {mname:20s}] {line}")

    # Stage A normalization (none / global_std / per_molecule_std) & prior centering (True / False) ablation
    sa_best = oof_scores_by_var[best_stage_a_name]
    g_scale_best = float(np.std(sa_best[df_sl_all["molecule_id"].isin(set(dev04_ids)).to_numpy(bool)]))
    for sa_norm in ("none", "global_std", "per_molecule_std"):
        for c_pr in (True, False):
            tag = f"norm_{sa_norm}__center_{int(c_pr)}"
            test3["norm_and_centering_ablation"][tag] = {}
            for dmax in (1.0, 2.0, 3.0, 5.0, float("inf")):
                dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
                sc_b = SR.apply_bounded_prior(
                    sa_best, prior_flat, delta_max=dmax, mol_codes=mol_flat,
                    center_prior=c_pr, stage_a_norm=sa_norm,
                    global_scale=g_scale_best if sa_norm == "global_std" else None,
                )
                p_v, rr_v = score_flat_across_datasets(dfs, meta, df_sl_all, sc_b, lib_cond="nolib")
                p_w1c, rr_w1c = w1["W1_t2_ae_ts"]["nolib"]
                test3["norm_and_centering_ablation"][tag][dkey] = {
                    "dev_pooled": paired_summary(rr_w1c, rr_v, p_w1c, p_v, rng),
                    "np_pooled": paired_summary(rr_w1c.reindex(np_ids), rr_v.reindex(np_ids), p_w1c.reindex(np_ids), p_v.reindex(np_ids), rng),
                    "enveda": paired_summary(rr_w1c.reindex(env_ids), rr_v.reindex(env_ids), p_w1c.reindex(env_ids), p_v.reindex(env_ids), rng),
                }

    # Pick optimal delta_max for primary OOF SetRank on Dev folds 0-4 nolib (excluding inf to also inspect finite cap)
    best_dkey_all = max(
        ("0.5", "1", "2", "3", "5", "8", "inf"),
        key=lambda dk: test3["delta_sweep"][f"oof_{best_stage_a_name}"][dk]["nolib"]["vs_W1_t2_ae_ts"]["dev_folds_0_4_only"]["variant"],
    )
    best_dkey_finite = max(
        ("0.5", "1", "2", "3", "5", "8"),
        key=lambda dk: test3["delta_sweep"][f"oof_{best_stage_a_name}"][dk]["nolib"]["vs_W1_t2_ae_ts"]["dev_folds_0_4_only"]["variant"],
    )
    best_d_finite = float(best_dkey_finite)
    test3["selected_delta_max_all"] = best_dkey_all
    test3["selected_delta_max_finite"] = best_dkey_finite
    # Also pick best delta_max on NP pooled (and best Rank-Product + Stage B!) for clean paired comparison
    best_rp_key, best_rp_dkey = max(
        ((mk, dk) for mk in ("rank_product_raw", "rank_product_gstd", "rank_product_pmstd") for dk in ("0.5", "1", "2", "3", "5", "8", "inf")),
        key=lambda pair: test3["delta_sweep"][pair[0]][pair[1]]["nolib"]["vs_W1_t2_ae_ts"]["dev_folds_0_4_only"]["variant"],
    )
    test3["best_rank_product_stage_b"] = {"method": best_rp_key, "delta_max": best_rp_dkey}
    # Pair best OOF SetRank + Stage B (at finite & inf caps) directly against best Rank-Product + Stage B!
    best_rp_norm = {"rank_product_raw": "none", "rank_product_gstd": "global_std", "rank_product_pmstd": "per_molecule_std"}[best_rp_key]
    best_rp_dval = float("inf") if best_rp_dkey == "inf" else float(best_rp_dkey)
    non_ext_rows = df_sl_all["molecule_id"].isin(set(dev04_ids)).to_numpy(bool)
    rp_gscale = float(np.std(pf_scores["rank_product"][non_ext_rows])) if best_rp_norm == "global_std" else None
    sc_best_rp = SR.apply_bounded_prior(
        pf_scores["rank_product"], prior_flat, delta_max=best_rp_dval, mol_codes=mol_flat,
        center_prior=True, stage_a_norm=best_rp_norm, global_scale=rp_gscale,
    )
    test3["best_setrank_vs_best_rp_stage_b"] = {}
    for dk in (best_dkey_finite, "5", "8", "inf"):
        dv = float("inf") if dk == "inf" else float(dk)
        sc_sr = SR.apply_bounded_prior(sa_best, prior_flat, delta_max=dv, mol_codes=mol_flat, center_prior=True)
        test3["best_setrank_vs_best_rp_stage_b"][dk] = {}
        for cond in ("nolib", "twins", "noref"):
            p_rp_b, rr_rp_b = score_flat_across_datasets(dfs, meta, df_sl_all, sc_best_rp, lib_cond=cond)
            p_sr_b, rr_sr_b = score_flat_across_datasets(dfs, meta, df_sl_all, sc_sr, lib_cond=cond)
            test3["best_setrank_vs_best_rp_stage_b"][dk][cond] = evaluate_all_slices(meta, rr_rp_b, p_rp_b, rr_sr_b, p_sr_b, rng)

    log(f"Selected Stage B delta_max (dev folds 0-4 nolib): best_all={best_dkey_all}, best_finite={best_dkey_finite} | best_RP={best_rp_key}@{best_rp_dkey}")

    # Continuous Library & Analogue Stage A ablations (with library-dropout & target-reference-dropout mix!)
    log("--- Running Continuous Library & Analogue Stage A Ablations ---")
    packed_lib_twins, _, _ = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=True, lib_mode="twins", include_analogue=False,
    )
    packed_lib_noref, _, _ = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=True, lib_mode="noref", include_analogue=False,
    )
    packed_ana, _, _ = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=False, include_analogue=True,
    )
    packed_lib_ana_tw, _, _ = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=True, lib_mode="twins", include_analogue=True,
    )
    packed_lib_ana_nr, _, _ = build_combined_shortlists(
        dfs, meta, ranker_names, rankers_by_ds, include_library=True, lib_mode="noref", include_analogue=True,
    )

    lib_idx_only = tuple(packed_lib_twins.feature_names.index(c) for c in packed_lib_twins.feature_groups["library"])
    lib_idx_ana = tuple(packed_lib_ana_tw.feature_names.index(c) for c in packed_lib_ana_tw.feature_groups["library"])

    lib_ablation_specs = [
        ("with_ana_nolib", packed_ana, packed_ana, SR.TrainConfig(**{**best_stage_a_cfg.__dict__}), False),
        ("with_lib_nodrop", packed_lib_twins, packed_lib_noref, SR.TrainConfig(**{**best_stage_a_cfg.__dict__}), True),
        ("with_lib_drop50", packed_lib_twins, packed_lib_noref, SR.TrainConfig(**{**best_stage_a_cfg.__dict__, "lib_dropout_prob": 0.5, "lib_feature_indices": lib_idx_only}), True),
        ("with_lib_noref_mix50", packed_lib_twins, packed_lib_noref, SR.TrainConfig(**{**best_stage_a_cfg.__dict__, "alt_X_train": packed_lib_noref.X, "alt_mix_prob": 0.5, "lib_dropout_prob": 0.2, "lib_feature_indices": lib_idx_only}), True),
        ("with_lib_noref_mix50_ana", packed_lib_ana_tw, packed_lib_ana_nr, SR.TrainConfig(**{**best_stage_a_cfg.__dict__, "alt_X_train": packed_lib_ana_nr.X, "alt_mix_prob": 0.5, "lib_dropout_prob": 0.2, "lib_feature_indices": lib_idx_ana}), True),
    ]
    for aname, pk_tw, pk_nr, acfg, is_lib in lib_ablation_specs:
        t_a = time.time()
        if is_lib:
            views_out, _ = run_oof_cv(
                pk_tw, n_flat, acfg, seeds=seed_list,
                eval_packeds={"twins": pk_tw, "noref": pk_nr},
                workers=args.workers, torch_threads=args.torch_threads,
            )
            sc_tw, sc_nr = views_out["twins"], views_out["noref"]
        else:
            sc_tw, _ = run_oof_cv(
                pk_tw, n_flat, acfg, seeds=seed_list,
                workers=args.workers, torch_threads=args.torch_threads,
            )
            sc_nr = sc_tw
        ab_res = {}
        for dmax in (0.0, best_d_finite, float("inf")):
            dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
            sc_tw_b = SR.apply_bounded_prior(sc_tw, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
            sc_nr_b = SR.apply_bounded_prior(sc_nr, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
            ab_res[dkey] = {}
            # Evaluate BOTH with S5 cutoff=0.7 promotion AND pure continuous (no hard 0.7 cutoff!)
            for label, sc_use, lcond, use_cut in (
                ("nolib", sc_tw_b, "nolib", score.CUTOFF),
                ("S5_twins_with_cutoff", sc_tw_b, "twins", score.CUTOFF),
                ("S5_noref_with_cutoff", sc_nr_b, "noref", score.CUTOFF),
                ("S5_twins_continuous_only", sc_tw_b, "nolib", score.CUTOFF),
                ("S5_noref_continuous_only", sc_nr_b, "nolib", score.CUTOFF),
            ):
                if label == "nolib" and is_lib:
                    continue
                if "continuous_only" in label and not is_lib:
                    continue
                p_v, rr_v = score_flat_across_datasets(dfs, meta, df_sl_all, sc_use, lib_cond=lcond, cutoff=use_cut)
                base_cond = "nolib" if label == "nolib" else ("twins" if "twins" in label else "noref")
                p_w1c, rr_w1c = w1["W1_t2_ae_ts"][base_cond]
                ab_res[dkey][label] = evaluate_all_slices(meta, rr_w1c, p_w1c, rr_v, p_v, rng)
        test3["library_and_analogue_ablations"][aname] = ab_res
        dk = best_dkey_finite
        if is_lib:
            tw_np = ab_res[dk]["S5_twins_with_cutoff"]["np_pooled"]
            nr_np = ab_res[dk]["S5_noref_with_cutoff"]["np_pooled"]
            tw_c = ab_res[dk]["S5_twins_continuous_only"]["np_pooled"]
            nr_c = ab_res[dk]["S5_noref_continuous_only"]["np_pooled"]
            log(
                f"  [LibAbl / {aname:24s}] ({time.time()-t_a:.1f}s, d={dk}) NP: "
                f"S5_tw={tw_np['variant']:.4f} ({tw_np['difference']:+.4f}) | S5_nr={nr_np['variant']:.4f} ({nr_np['difference']:+.4f}) | "
                f"cont_tw={tw_c['variant']:.4f} | cont_nr={nr_c['variant']:.4f}"
            )
        else:
            nl_np = ab_res[dk]["nolib"]["np_pooled"]
            nl_dv = ab_res[dk]["nolib"]["dev_pooled"]
            log(
                f"  [AnaAbl / {aname:24s}] ({time.time()-t_a:.1f}s, d={dk}): "
                f"Dev={nl_dv['variant']:.4f} ({nl_dv['difference']:+.4f}) | NP={nl_np['variant']:.4f} ({nl_np['difference']:+.4f})"
            )

    results["test3_two_stage"] = test3

    # ======================================================================== TEST 4: NULL-QUERY CONTROL & FEATURE ATTRIBUTION
    log("=== TEST 4: Null-Query Control & Leave-One-Feature-Group-Out Attribution ===")
    nc_summary = oof_info_by_var[best_stage_a_name]["null_query_control"]
    log(
        f"  [Null-Query Control ({best_stage_a_name})]: "
        f"max_zeroed_spread={nc_summary['max_zeroed_logit_spread']:.2e} | "
        f"analytic_rand={nc_summary['pooled_analytic_random_mrr25']:.4f} | "
        f"zeroed_mrr={nc_summary['pooled_zeroed_random_tie_mrr25']:.4f} | "
        f"permuted_mrr={nc_summary['pooled_permuted_features_mrr25']:.4f} | "
        f"ALL_PASSED={nc_summary['all_folds_passed']}"
    )

    fnames = packed_nolib.feature_names
    fgroups = packed_nolib.feature_groups
    indiv_ranker_cols = {c for c in fgroups["rankers"] if not c.startswith("cos_mean")}
    frag_loss_cols = {"frag_water", "frag_water_z", "frag_water_gap_to_max", "loss", "loss_z"}

    ablation_defs = {
        "drop_glacier_cov_miss": (np.array([c not in set(fgroups["glacier_cov_miss"]) for c in fnames], bool), True, best_stage_a_cfg.n_layers),
        "drop_indiv_rankers": (np.array([c not in indiv_ranker_cols for c in fnames], bool), True, best_stage_a_cfg.n_layers),
        "drop_query_context": (np.array([c not in set(fgroups["query_context"]) for c in fnames], bool), True, best_stage_a_cfg.n_layers),
        "drop_frag_loss": (np.array([c not in frag_loss_cols for c in fnames], bool), True, best_stage_a_cfg.n_layers),
        "drop_self_attention_mlp_only": (np.ones(len(fnames), bool), False, best_stage_a_cfg.n_layers),
        "drop_transformer_linear_only": (np.ones(len(fnames), bool), False, 0),
    }

    p_full_sp, rr_full_sp = oof_eval_by_var[best_stage_a_name]
    sc_full_b = SR.apply_bounded_prior(sa_best, prior_flat, delta_max=best_d_finite, mol_codes=mol_flat, center_prior=True)
    p_full_b, rr_full_b = score_flat_across_datasets(dfs, meta, df_sl_all, sc_full_b, lib_cond="nolib")

    attr_res: dict = {}
    for ab_name, (fmask, use_attn, n_lay) in ablation_defs.items():
        t_ab = time.time()
        ab_cfg = SR.TrainConfig(**{**best_stage_a_cfg.__dict__, "use_attention": use_attn, "n_layers": n_lay})
        sc_ab, ab_info = run_oof_cv(
            packed_nolib, n_flat, ab_cfg, seeds=seed_list, feature_mask=fmask,
            workers=args.workers, torch_threads=args.torch_threads,
        )
        p_ab_sp, rr_ab_sp = score_flat_across_datasets(dfs, meta, df_sl_all, sc_ab, lib_cond="nolib")
        sc_ab_b = SR.apply_bounded_prior(sc_ab, prior_flat, delta_max=best_d_finite, mol_codes=mol_flat, center_prior=True)
        p_ab_b, rr_ab_b = score_flat_across_datasets(dfs, meta, df_sl_all, sc_ab_b, lib_cond="nolib")
        attr_res[ab_name] = {
            "n_features": int(fmask.sum()),
            "use_attention": bool(use_attn),
            "n_layers": int(n_lay),
            "pure_spectral_vs_full_setrank": evaluate_all_slices(meta, rr_full_sp, p_full_sp, rr_ab_sp, p_ab_sp, rng),
            "stage_b_vs_full_setrank": evaluate_all_slices(meta, rr_full_b, p_full_b, rr_ab_b, p_ab_b, rng),
        }
        ds_sp = attr_res[ab_name]["pure_spectral_vs_full_setrank"]["dev_pooled"]
        np_sp = attr_res[ab_name]["pure_spectral_vs_full_setrank"]["np_pooled"]
        np_b = attr_res[ab_name]["stage_b_vs_full_setrank"]["np_pooled"]
        log(
            f"  [Test 4 / {ab_name:30s}] ({time.time()-t_ab:.1f}s, D={int(fmask.sum())}): "
            f"PureSpec Dev={ds_sp['variant']:.4f} ({ds_sp['difference']:+.4f}) | "
            f"NP={np_sp['variant']:.4f} ({np_sp['difference']:+.4f}) | "
            f"+StageB NP={np_b['variant']:.4f} ({np_b['difference']:+.4f})"
        )

    results["test4_control_and_attribution"] = {
        "null_query_control": nc_summary,
        "feature_ablations": attr_res,
    }
    results["elapsed_seconds"] = round(time.time() - t_start, 1)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=1) + "\n")
    log(f"Wrote complete SetRank dev results -> {out_p} (total elapsed {results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
