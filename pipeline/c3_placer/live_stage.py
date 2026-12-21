"""Live W16 Big 1C Class 3 placer: the `C3Placer` set model on the production pipeline's final list (default OFF).

Triggered only by `opts["c3_placer_config"]` (a bundle config JSON, schema `c3_placer_live/v1`) and only together
with `deep_reach`. It runs after the deep-reach post-stage, on that stage's final list, exactly as the placer was
trained and read offline: the offline `base` was the replayed live list after the one-hop specialist's admissions, and
the placer moved generated rows into slots 1..3 of it (`placement.place`). The deep-reach output is therefore kept as
the base, and the placer only moves rows on top of it. With `c3_placer_config` unset nothing here runs and the
pipeline's output is bit-exact.

Per molecule (one episode, `episodes.build_episode`, the offline builder itself, so the features have one definition):
  * known rows: the top-5 index rows of the pre-reach list, with the live channel scores (GLACIER v2, FLARE v1 + v2,
    ICEBERG backfill, contrastive ens4 z, formula LLR, prior, library similarity);
  * one-hop Reach rows: the deep-reach stage's scored pool (`capture["novels_ready_by_mol"]`): rows already in the
    final list first, then by the raw spectral sum `sp_neural` (the unbiased Phase-2 order; the in-sample specialist
    probability is never read), up to `m_reach`;
  * plug-in generator rows (`generators` in the config; `twohop` = `live_twohop.py`): scored live by the same
    Stage-2 stack, then deduplicated against every row above and every index key of the molecule.
Then W13-C1 v2 (T07 flags: per-candidate formula, inferred adduct; float32) for every row of the episode, the 2-seed
F7-AnaCross potential of every row (contexts = the episode's formula groups; relatives exclude the molecule's whole
shortlist and every episode row: `anacross_pack.pack`, the offline packer), the model's joint probabilities and
admission probability, and `placement.place` with the configured policy. Library-promoted rows never move; with
`rank23_strict` slot 1 never moves.

Bundle config (`c3_placer_live/v1`; relative file names resolve against the config's own directory, then `$INPUTS`,
then a unique match under /kaggle/input):
  {"schema": "c3_placer_live/v1",
   "checkpoint": "c3_placer_gpu_p2_reach.pt", "checkpoint_sha256": "...",
   "policy": {"mode": "rank23_strict", "theta": 0.2, "gamma": 1.5, "kmax_top": 2, "admit_gate": 0.0},
             # or {"from_checkpoint": "rank13_cal", ...pins}: the checkpoint's deployment policy, pins checked
   "episode": {"m_reach": 12, "m_other": 12, "n_known": 5, "reach_order": "sp_neural"},
   "generators": {"twohop": {"enabled": false, ...}},     # plug-in sources (GENERATORS registry)
   "anacross": true, "w13c1": true, "fail_open": true}
"""
from __future__ import annotations

import importlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa

from pipeline.c3_placer import episodes as EP
from pipeline.c3_placer import features as FE
from pipeline.c3_placer import placement as P
from pipeline.c3_placer import schema as S

SCHEMA = "c3_placer_live/v1"
LIVE_CONDITION = "A_noref"  # a bookkeeping label only: the condition is never a model input (schema.FORBIDDEN_INPUTS)
LIVE_DATASET = "live"
# Plug-in generator registry: source name -> "module:function". A generator returns {molecule_id: [row dicts]} with at
# least key, smiles, formula_key (PluginCandidate fields; optional provenance / plug-in scores). Adding a generator
# (Submission #2: de novo v2, seed-edit, derivatives) is one line here and one block in the config.
GENERATORS: dict[str, str] = {
    "twohop": "pipeline.c3_placer.live_twohop:generate",
    "other": "pipeline.c3_placer.live_glacier_search:generate",
}
EPISODE_DEFAULTS = {"m_reach": 12, "m_other": 12, "n_known": S.N_KNOWN, "reach_order": "sp_neural"}


# ----------------------------------------------------------------------------- config


def resolve_file(name: str, base: Path | None) -> Path:
    """A file named by the bundle config: absolute; else beside the config; else under $INPUTS; else the unique match
    under /kaggle/input (the offline notebook's layout)."""
    raw = str(name)
    if raw.startswith("$INPUTS/") or raw.startswith("$ROOT/"):
        from pipeline.paths import INPUTS, OUT, ROOT

        p = Path(raw.replace("$INPUTS", str(INPUTS), 1).replace("$ROOT", str(ROOT), 1))
        if p.is_file():
            return p
        if raw.startswith("$INPUTS/") and (OUT / raw[len("$INPUTS/"):]).is_file():  # a branch's own build/, before install
            return OUT / raw[len("$INPUTS/"):]
        raw = p.name
    p = Path(raw)
    if p.is_absolute() and p.is_file():
        return p
    if base is not None and (base / raw).is_file():
        return base / raw
    import glob

    hits = sorted(glob.glob(f"/kaggle/input/**/{Path(raw).name}", recursive=True))
    if len(hits) == 1:
        return Path(hits[0])
    raise FileNotFoundError(f"c3_placer: cannot resolve {name!r} (config dir {base}, /kaggle/input hits {hits})")


def policy_of(spec: Mapping[str, Any], checkpoint: Path) -> "P.Policy":
    """The placement policy: written out in the config, or `{"from_checkpoint": rule}`, the deployment policy the
    training run chose for that rule (`meta["deploy_policies"][rule]["policy"]`, policy grid v2 checkpoints)."""
    if "from_checkpoint" not in spec:
        return P.Policy(**spec)
    from pipeline.c3_placer import model as M

    rule = str(spec["from_checkpoint"])
    _, meta = M.load_checkpoint(checkpoint)
    dep = (meta or {}).get("deploy_policies") or {}
    if rule not in dep:
        raise ValueError(f"c3_placer checkpoint {checkpoint} has no deployment policy {rule!r} (has {sorted(dep)})")
    pol = P.Policy(**dep[rule]["policy"])
    extra = {k: v for k, v in spec.items() if k != "from_checkpoint"}
    if extra and any(getattr(pol, k) != v for k, v in extra.items()):
        raise ValueError(f"c3_placer policy {rule!r} from the checkpoint is {pol.to_dict()}, the config pins {extra}")
    return pol


def load_config(path: str | Path) -> dict[str, Any]:
    """The bundle config with every file resolved, the policy validated and the checkpoint's SHA-256 checked."""
    from pipeline.c3_placer.gpu_score import sha256_file

    p = Path(path)
    cfg = json.loads(p.read_text())
    if cfg.get("schema") != SCHEMA:
        raise ValueError(f"{p}: schema {cfg.get('schema')!r} != {SCHEMA}")
    base = p.parent
    ck = resolve_file(cfg["checkpoint"], base)
    sha = sha256_file(ck)
    if cfg.get("checkpoint_sha256") and sha != cfg["checkpoint_sha256"]:
        raise ValueError(f"c3_placer checkpoint {ck}: SHA-256 {sha} != {cfg['checkpoint_sha256']}")
    pol = policy_of(cfg["policy"], ck)
    ep = {**EPISODE_DEFAULTS, **(cfg.get("episode") or {})}
    if ep["reach_order"] != "sp_neural":
        raise ValueError("the live placer orders one-hop rows by sp_neural only (the specialist order is in-sample)")
    gens = {}
    for name, g in (cfg.get("generators") or {}).items():
        if name not in GENERATORS:
            raise ValueError(f"unknown c3_placer generator {name!r}; registered: {sorted(GENERATORS)}")
        if name not in S.NOVEL_SOURCES or name == "reach1hop":
            raise ValueError(f"generator {name!r} is not an isolated plug-in source of schema.NOVEL_SOURCES")
        if bool((g or {}).get("enabled", False)):
            import importlib.util

            if importlib.util.find_spec(GENERATORS[name].split(":")[0]) is None:
                raise ValueError(f"c3_placer generator {name!r} is registered but not in this build")
            gens[name] = {**g, "_base": str(base)}
    return {"path": str(p), "checkpoint": str(ck), "checkpoint_sha256": sha, "policy": pol, "episode": ep,
            "generators": gens, "anacross": bool(cfg.get("anacross", True)), "w13c1": bool(cfg.get("w13c1", True)),
            "fail_open": bool(cfg.get("fail_open", True)), "raw": cfg}


def bundle_files(path: str | Path) -> list[Path]:
    """The config and every file it names (checkpoint, enabled generators' files), resolved and checked: what the
    Kaggle ranker dataset must carry (`deploy/kaggle_upload.py`), each under its own file name."""
    cfg = load_config(path)
    files = [Path(cfg["path"]), Path(cfg["checkpoint"])]
    for name, g in cfg["generators"].items():
        g_base = Path(g["_base"])
        for k, v in g.items():
            if k.endswith("_file") and v:
                files.append(resolve_file(v, g_base))
        coco = g.get("coconut_enz")
        if isinstance(coco, Mapping) and bool(coco.get("enabled", False)):
            from pipeline.c3_placer import live_glacier_search as LGS

            store_ref = coco.get("store_file") or LGS.DEFAULTS["coconut_enz"]["store_file"]
            if store_ref:
                files.append(resolve_file(str(store_ref), g_base))
            extra_ref = coco.get("extra_store_file")
            if extra_ref:
                files.append(resolve_file(str(extra_ref), g_base))
    dedup: list[Path] = []
    by_name: dict[str, Path] = {}
    for f in files:
        prev = by_name.get(f.name)
        if prev is not None:
            if prev.resolve() != f.resolve():
                raise ValueError(f"c3_placer bundle file names collide: {[p.name for p in files]}")
            continue
        by_name[f.name] = f
        dedup.append(f)
    return dedup


# ----------------------------------------------------------------------------- per-molecule inputs


def _f(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def query_meta(spectra_path: Path, molecules: Sequence[str], candidates_dir: Path | None) -> dict[str, dict[str, Any]]:
    """Per-molecule query context as `build_episodes.py` reads it from the dev04 cube: neutral mass (the formula
    stage's consensus mass; the cube's catalog exact mass when it has one), spectrum count, polarity flags and the
    first spectrum's adduct, instrument and collision energy (file order)."""
    import pyarrow.parquet as pq

    from clean.adducts import norm_adduct

    names = set(pq.read_schema(spectra_path).names)
    cols = [c for c in ("molecule_id", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev")
            if c in names]
    t = pq.read_table(spectra_path, columns=cols, filters=[("molecule_id", "in", list(molecules))]).to_pandas()
    mass: dict[str, float] = {}
    if candidates_dir is not None:
        fm = Path(candidates_dir).parent / "formula" / "molecules.parquet"
        if fm.is_file() and "consensus_mass" in pq.read_schema(fm).names:
            d = pq.read_table(fm, columns=["molecule_id", "consensus_mass"]).to_pandas()
            mass = {str(m): _f(v) for m, v in zip(d["molecule_id"], d["consensus_mass"])}
    out: dict[str, dict[str, Any]] = {}
    for mid, g in t.groupby("molecule_id", sort=False):
        ads = [str(a) for a in g["adduct"]] if "adduct" in g else []
        modes = [str(x).lower() for x in g["ionization_mode"]] if "ionization_mode" in g else []
        pos = any(a.strip().endswith("+") for a in ads) or any(m.startswith("pos") for m in modes)
        neg = any(a.strip().endswith("-") for a in ads) or any(m.startswith("neg") for m in modes)
        a0 = ads[0] if ads else None
        out[str(mid)] = {"neutral_mass": mass.get(str(mid), float("nan")), "n_spectra": float(len(g)),
                         "has_pos": pos, "has_neg": neg,
                         "adduct": (norm_adduct(a0) or a0) if a0 else None,
                         "instrument": g["instrument_type"].iloc[0] if "instrument_type" in g else None,
                         "collision_energy_ev": g["collision_energy_ev"].iloc[0] if "collision_energy_ev" in g else None}
    return out


def _full(arr: np.ndarray | None, short: np.ndarray | None, n: int) -> np.ndarray:
    out = np.full(n, np.nan, np.float64)
    if arr is None:
        return out
    a = np.asarray(arr, np.float64)
    if len(a) == n:
        return a.copy()
    if short is not None and len(a) == len(short):
        out[np.asarray(short)] = a
    return out


def known_frames(*, molecules: Sequence[str], mol: np.ndarray, keys, col: Mapping[str, np.ndarray],
                 short: np.ndarray | None, s: Mapping[str, Any], library: np.ndarray | None,
                 formula_llr: np.ndarray | None, raw: Mapping[str, np.ndarray | None]) -> dict[str, pd.DataFrame]:
    """Per molecule: every candidate row with the channel columns `episodes.KNOWN_COLS` reads (cube names)."""
    n = len(mol)
    sl = np.zeros(n, bool)
    if short is None:
        sl[:] = True
    else:
        sa = np.asarray(short)
        if sa.dtype == bool:
            sl = sa.copy()
        else:
            sl[sa.astype(np.int64)] = True
    # The formula LLR term itself (scorers.formula_fit, the cube's formula_llr), not its weighted column.
    fllr = np.nan_to_num(np.asarray(formula_llr, np.float64), nan=0.0) if formula_llr is not None else np.zeros(n)
    cols = {
        "glacier_v2": _full(raw.get("glacier"), short, n), "flare_v1": _full(raw.get("flare_v1"), short, n),
        "flare_v2": _full(raw.get("flare_v2"), short, n), "iceberg_bf": _full(raw.get("iceberg"), short, n),
        "cos_ens4": _full(raw.get("ranker"), short, n),
    }
    prior = np.nan_to_num(np.asarray(s["prior"], np.float64), nan=0.0)
    lib = np.asarray(library, np.float64) if library is not None else np.full(n, np.nan)
    keys_l = keys.to_pylist() if hasattr(keys, "to_pylist") else list(keys)
    order = np.argsort(mol, kind="mergesort")
    st = np.searchsorted(mol[order], np.arange(len(molecules)))
    en = np.r_[st[1:], len(order)]
    out: dict[str, pd.DataFrame] = {}
    fk = np.asarray(col["formula_key"], np.uint64)
    for mi, mid in enumerate(molecules):
        r = order[st[mi]:en[mi]]
        df = pd.DataFrame({"cand": r, "key": [str(keys_l[i]) for i in r], "formula_key": fk[r],
                           "formula_llr": fllr[r], "prior": prior[r], "in_shortlist": sl[r], "lib": lib[r],
                           **{c: v[r] for c, v in cols.items()}})
        out[str(mid)] = df.reset_index(drop=True)
    return out


def ranked_rows_by_mol(ranked: pa.Table) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for r in ranked.to_pylist():
        out.setdefault(str(r["molecule_id"]), []).append(r)
    return out


def build_rep(mid: str, df: pd.DataFrame, pre_rows: list[dict[str, Any]], post_rows: list[dict[str, Any]],
              novels: list[dict[str, Any]], known_sp: np.ndarray) -> tuple[dict[str, Any], dict[str, float]]:
    """(`replay.replay_molecule`-shaped dict, raw_sp) of one molecule from the live state."""
    df = df.copy()
    k2i = {k: i for i, k in enumerate(df["key"])}
    smi = {str(r["key"]): str(r["smiles"]) for r in pre_rows}
    df["smiles"] = [smi.get(k, "") for k in df["key"]]
    known_rows = []
    for rnk, r in enumerate(pre_rows[:25], start=1):
        k = str(r["key"])
        i = k2i.get(k)
        if i is None:
            continue
        ci = int(df["cand"].iat[i])
        known_rows.append({"key": k, "rank": rnk, "row": i, "promoted": bool(r["promoted"]),
                           "sp_plus_f": float(known_sp[ci]) + _f(r.get("formula") or 0.0),
                           "formula_key": int(r["formula_key"])})
    nov = []
    for g in novels:
        gc = dict(g)
        gc.setdefault("min_seed_rank", g.get("min_parent_rank"))
        nov.append(gc)
    lib = df["lib"].to_numpy(np.float64)
    rep = {"dataset": LIVE_DATASET, "molecule_id": mid, "truth_keys": [], "excluded_keys": [], "df": df,
           "base": [str(r["key"]) for r in post_rows[:P.CUT]], "known_rows": known_rows, "novels": nov,
           "probs": np.zeros(0), "promoted": any(k["promoted"] for k in known_rows), "lib": lib}
    raw_sp = {str(k): float(known_sp[int(c)]) for k, c in zip(df["key"], df["cand"])}
    return rep, raw_sp


# ----------------------------------------------------------------------------- scorers


def score_w13c1_rows(cands: pd.DataFrame, spectra_path: Path, ckpt: str | Path, *, device=None,
                     multispec_pool_mode: str = "linear", log=print
                     ) -> dict[tuple[str, str], tuple[float, float]]:
    """(episode_id, key) -> (h2, h1_bce): W13-C1 v2 with the T07 flags, float32 (`gpu_score.score_w13c1`'s call)."""
    from pipeline.c3_placer.gpu_score import load_query_spectra
    from pipeline.isomer_rank.contrastive import lse_v1_params
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer

    if not len(cands):
        return {}
    mp = lse_v1_params(multispec_pool_mode)
    u = cands.drop_duplicates(["molecule_id", "key", "smiles"]).reset_index(drop=True)
    mids = sorted(set(u["molecule_id"].astype(str)))
    spectra = load_query_spectra(Path(spectra_path), mids)
    mi = {m: j for j, m in enumerate(mids)}
    scorer = SubformulaRankerScorer(Path(ckpt), device=device, use_amp=False, spec_batch_size=16)
    sc = scorer.score_shortlist(mol_short=u["molecule_id"].map(mi).to_numpy(np.int64),
                                smiles_short=u["smiles"].astype(str).tolist(),
                                mol_spectra={mi[m]: spectra.get(m, []) for m in mids}, n_mol=len(mids),
                                per_candidate_formula=True, infer_missing_adduct=True,
                                adduct_weights_table=mp["adduct_weights"],
                                unknown_adduct_weight=(mp["unknown_adduct_weight"] if mp["active"] else None))
    by = {(m, k, s_): (float(h2), float(h1)) for m, k, s_, h2, h1 in
          zip(u["molecule_id"], u["key"], u["smiles"], sc["h2"], sc["h1_bce"])}
    return {(e, k): by[(m, k, s_)] for e, m, k, s_ in
            zip(cands["episode_id"], cands["molecule_id"], cands["key"], cands["smiles"])}


def score_anacross_rows(queries: pd.DataFrame, cands: pd.DataFrame, *, opts: Mapping[str, Any], spectra_path: Path,
                        mode_reference, mode_hide, shortlist_keys: Mapping[str, set[str]], cache: dict | None,
                        n_proc: int, device=None, log=print) -> dict[tuple[str, str], float]:
    """(episode_id, key) -> 2-seed F7-AnaCross potential through the offline packer, scorer and finalizer."""
    from pipeline.c3_placer import anacross_pack as AP

    if not len(queries) or not opts.get("anacross_checkpoints") or mode_reference is None:
        return {}
    from pipeline.isomer_rank.reference import Reference

    reference = mode_reference if hasattr(mode_reference, "spectrum_key") else Reference(mode_reference)
    cks = [str(c) for c in ([opts["anacross_checkpoints"]] if isinstance(opts["anacross_checkpoints"], (str, Path))
                            else opts["anacross_checkpoints"])]
    with tempfile.TemporaryDirectory(prefix="c3_anacross_") as td:
        stem = Path(td) / "bundle"
        info = AP.pack(queries, cands, shortlist_keys={(LIVE_DATASET, m): v for m, v in shortlist_keys.items()},
                       answer_smiles={}, spectra_of={LIVE_DATASET: Path(spectra_path)},
                       hide_of=({(LIVE_DATASET, "noref"): mode_hide} if mode_hide is not None else {}), stem=stem,
                       n_proc=n_proc, reference=reference, ref_structs=opts.get("anacross_ref_structs"),
                       ref_meta=opts.get("anacross_ref_meta"), log=log, cache=cache)
        if not info["jobs"]:
            return {}
        res = AP.score_bundles_remote([stem.with_suffix(".npz")], [Path(c) for c in cks], Path(td) / "z",
                                      device=device, log=lambda *_: None)
        zf = [Path(td) / "z" / f for f in res["done"]]
        pot = AP.finalize(stem, zf, cands)
    return {(e, k): float(v) for e, k, v in zip(pot["episode_id"], pot["key"], pot["anacross_pot"])}


def score_plugin_rows(rows_by_mol: Mapping[str, list[dict[str, Any]]], *, molecules: Sequence[str],
                      capture: Mapping[str, Any], spectra_path: Path, scorer_kw: Mapping[str, Any],
                      log=print) -> dict[str, list[dict[str, Any]]]:
    """Plug-in generator rows through the deep-reach Stage-2 stack (ens4 + GLACIER v2 + FLARE v1/v2 + ICEBERG +
    combiner_v2 offsets): the scorer and calibration statistics that scored the one-hop rows."""
    from pipeline.isomer_rank import virtual_np_stage as VNS

    flat = [{**r, "molecule_id": m} for m in molecules for r in rows_by_mol.get(m, ())]
    if not flat:
        return {}
    if scorer_kw.get("virtual_scorer_fn") is not None:
        res = scorer_kw["virtual_scorer_fn"](flat, rk_stats=capture.get("rk_stats"), comb_offsets=capture.get("comb_offsets"))
        sp, gl, det = (res if len(res) == 3 else (*res, None))
    else:
        kw = {k: v for k, v in scorer_kw.items() if k != "virtual_scorer_fn"}
        sp, gl, det = VNS._score_virtual_candidates_runtime(
            molecules=list(molecules), virt_rows=flat, spectra_path=spectra_path, rk_stats=capture.get("rk_stats"),
            comb_offsets=capture.get("comb_offsets"), return_details=True, log=log, **kw)
    out: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(flat):
        rc = {**{k: v for k, v in r.items() if k != "molecule_id"}, "sp_neural": float(sp[i]), "glacier_v2": float(gl[i])}
        if det is not None:
            for dk in ("ranker_z", "flare_v1", "flare_v2", "iceberg_bf"):
                if dk in det:
                    rc[dk] = float(det[dk][i])
            if "rk_v" in det and "ranker_z" not in rc:
                rc["ranker_z"] = float(det["rk_v"][i])
        out.setdefault(str(r["molecule_id"]), []).append(rc)
    return out


# ----------------------------------------------------------------------------- ranked rewrite


def _novel_ranked_row(mid: str, g: Mapping[str, Any], fk_to_f: Mapping[tuple[str, int], tuple[float, int]],
                      default_f: tuple[float, int], source: str) -> dict[str, Any]:
    fk = int(g["formula_key"])
    f_val, f_rnk = fk_to_f.get((mid, fk), default_f)
    f_val = float(f_val) if math.isfinite(float(f_val)) else 0.0
    sp = _f(g.get("sp_neural"))
    sp = sp if math.isfinite(sp) else 0.0
    return {"molecule_id": mid, "rank": 0, "key": str(g["key"]), "smiles": str(g["smiles"]), "formula_key": fk,
            "formula_rank": int(g.get("formula_rank") or f_rnk), "score": sp + f_val, "prior": 0.0, "formula": f_val,
            "spectral": sp, "fragment": None, "analogue": None, "library_cosine": float("nan"), "library_spectra": 0,
            "promoted": False, "source": source, "simulated": _f(g.get("glacier_v2"))}


def rewrite_ranked(ranked: pa.Table, mt: pa.Table, final_by_mol: Mapping[str, list[str]],
                   novel_rows: Mapping[str, Mapping[str, dict[str, Any]]], keep: int) -> tuple[pa.Table, pa.Table]:
    from pipeline.isomer_rank.fusion import MAX_GUESSES, MOLECULE_SCHEMA, RANKED_SCHEMA

    rows = ranked_rows_by_mol(ranked)
    order = list(dict.fromkeys(ranked.column("molecule_id").to_pylist()))
    out: list[dict[str, Any]] = []
    n_written: dict[str, int] = {}
    for mid in order:
        cur = rows[mid]
        fin = final_by_mol.get(mid)
        if fin is None:
            out += cur
            continue
        by_k = {str(r["key"]): r for r in cur}
        keys = list(fin) + [str(r["key"]) for r in cur if str(r["key"]) not in set(fin)]
        cap = max(len(cur), min(int(keep), len(keys)))
        new = []
        for rnk, k in enumerate(keys[:cap], start=1):
            r = dict(by_k[k]) if k in by_k else dict(novel_rows[mid][k])
            r["rank"] = rnk
            new.append(r)
        out += new
        n_written[mid] = len(new)
    tbl = pa.Table.from_pylist(out, schema=RANKED_SCHEMA)
    mt_rows = mt.to_pylist()
    for row in mt_rows:
        nw = n_written.get(row["molecule_id"])
        if nw:
            row["status"] = "ranked"
            row["n_guesses"] = int(min(nw, MAX_GUESSES))
    return tbl, pa.Table.from_pylist(mt_rows, schema=MOLECULE_SCHEMA)


# ----------------------------------------------------------------------------- generated-pool sidecar (probe only)

GENERATED_POOL_FILE = "c3_generated_pool.parquet"
GENERATED_POOL_COLUMNS = ("molecule_id", "key", "smiles", "source", "p_live", "sp_neural", "is_novel")
GENERATED_POOL_SCHEMA = pa.schema([("molecule_id", pa.string()), ("key", pa.string()), ("smiles", pa.string()),
                                   ("source", pa.string()), ("p_live", pa.float64()), ("sp_neural", pa.float64()),
                                   ("is_novel", pa.bool_())])
_POOL_REFUSED_SOURCES = frozenset({"known", "index", "library", "db"})


def generated_pool_table(episode_rows: Sequence[Mapping[str, Any]], *, molecules: Sequence[str],
                         frames: Mapping[str, pd.DataFrame], episode_mols: set[str],
                         novels_by_mol: Mapping[str, list[dict[str, Any]]],
                         plug: Mapping[str, Mapping[str, list[dict[str, Any]]]]) -> tuple[pa.Table, dict[str, int]]:
    """Every novel generated row the placer saw (all episodes, promoted or moved or not, theta ignored), with its
    placer probability `p_live`; molecules without an episode add their one-hop and plug-in rows with p_live -1.
    A row whose key is any of the molecule's known candidate keys, or whose source is a database source, or that is
    not novel, is dropped (counted). One row per (molecule_id, key): the best (-p_live, -sp_neural, key)."""
    rows = [dict(r) for r in episode_rows]
    for mid in [str(m) for m in molecules]:
        if mid in episode_mols:
            continue
        for g in novels_by_mol.get(mid, ()):
            rows.append({"molecule_id": mid, "key": g.get("key"), "smiles": g.get("smiles"), "source": "reach1hop",
                         "p_live": -1.0, "sp_neural": _f(g.get("sp_neural")), "is_novel": True})
        for name in plug:
            for g in plug[name].get(mid, ()):
                rows.append({"molecule_id": mid, "key": g.get("key"), "smiles": g.get("smiles"), "source": str(name),
                             "p_live": -1.0, "sp_neural": _f(g.get("sp_neural")), "is_novel": True})
    known = {m: set(df["key"].astype(str)) for m, df in frames.items()}
    best: dict[tuple[str, str], tuple[tuple[float, float, str], dict[str, Any]]] = {}
    n_drop = 0
    for r in rows:
        mid, k, src = str(r["molecule_id"]), str(r.get("key") or ""), str(r.get("source") or "").strip().lower()
        if (not k or not str(r.get("smiles") or "") or not bool(r.get("is_novel")) or src in _POOL_REFUSED_SOURCES
                or k in known.get(mid, ())):
            n_drop += 1
            continue
        p, sp = _f(r.get("p_live")), _f(r.get("sp_neural"))
        o = (-p if math.isfinite(p) else math.inf, -sp if math.isfinite(sp) else math.inf, k)
        cur = best.get((mid, k))
        if cur is None or o < cur[0]:
            best[(mid, k)] = (o, {"molecule_id": mid, "key": k, "smiles": str(r["smiles"]), "source": str(r["source"]),
                                  "p_live": p, "sp_neural": sp, "is_novel": True})
    pos = {str(m): i for i, m in enumerate(molecules)}
    out = [v[1] for _, v in sorted(best.items(), key=lambda kv: (pos.get(kv[0][0], len(pos)), kv[0][0], kv[1][0]))]
    tbl = pa.Table.from_pylist(out, schema=GENERATED_POOL_SCHEMA)
    return tbl, {"rows": tbl.num_rows, "molecules": len({r["molecule_id"] for r in out}), "dropped": n_drop}


def write_generated_pool(out_dir: Path, tbl: pa.Table) -> Path:
    """Atomic write of the sidecar beside ranked.parquet (a temporary file in the same directory, then os.replace)."""
    import pyarrow.parquet as pq

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".c3_generated_pool.", suffix=".tmp", dir=d)
    os.close(fd)
    try:
        pq.write_table(tbl, tmp, compression="zstd")
        os.replace(tmp, d / GENERATED_POOL_FILE)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return d / GENERATED_POOL_FILE


def _emit_generated_pool(out_dir: Path | None, episode_rows, *, log, **kw) -> None:
    """Write the sidecar when `out_dir` is set; a failure is logged and never touches the ranked list (the probe
    then fails loudly on the missing file)."""
    if out_dir is None:
        return
    try:
        tbl, st = generated_pool_table(episode_rows, **kw)
        path = write_generated_pool(Path(out_dir), tbl)
        log(f"  c3_placer: generated pool sidecar {path.name}: {st['rows']} rows, {st['molecules']} molecules, "
            f"{st['dropped']} known/DB/non-novel rows dropped")
    except Exception as e:  # noqa: BLE001
        log(f"  c3_placer: generated pool sidecar NOT written ({type(e).__name__}: {e})")


# ----------------------------------------------------------------------------- the stage


def resolve_debug_dir(raw: str) -> Path:
    from pipeline.paths import OUT

    d = Path(str(raw).replace("$OUT", str(OUT), 1))
    d.mkdir(parents=True, exist_ok=True)
    return d


def apply_c3_placer_post_stage(*, ranked_pre: pa.Table, ranked: pa.Table, mt: pa.Table, capture: Mapping[str, Any],
                               molecules: Sequence[str], mol: np.ndarray, keys, col: Mapping[str, np.ndarray],
                               s: Mapping[str, Any], short: np.ndarray | None, library: np.ndarray | None,
                               raw: Mapping[str, np.ndarray | None], formula_llr: np.ndarray | None, spectra_path: Path,
                               candidates_dir: Path | None, opts: Mapping[str, Any], mode_reference, mode_hide,
                               keep: int, scorer_kw: Mapping[str, Any], anacross_cache: dict | None = None,
                               processes: int | None = None, device=None, log: Callable[[str], None] = print,
                               debug: dict | None = None, out_dir: Path | None = None
                               ) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """(ranked, molecules table, telemetry). `ranked_pre`: the list before deep reach (the known rows); `ranked`:
    the deep-reach output (the base the placer edits). `debug` (tests and parity runs) receives the episode tables,
    the probabilities and the per-molecule lists. `out_dir` (the ranking stage's output directory): when set, the
    probe sidecar `c3_generated_pool.parquet` is written there (`generated_pool_table`); it never changes the list."""
    t0 = time.time()
    cfg = load_config(opts["c3_placer_config"])
    tm: dict[str, float] = {}
    info: dict[str, Any] = {"schema": SCHEMA, "config": cfg["path"], "checkpoint": cfg["checkpoint"],
                            "checkpoint_sha256": cfg["checkpoint_sha256"], "policy": cfg["policy"].to_dict(),
                            "episode": cfg["episode"], "generators": sorted(cfg["generators"]), "timing_s": tm}
    try:
        return _run(cfg, info, tm, t0, ranked_pre=ranked_pre, ranked=ranked, mt=mt, capture=capture,
                    molecules=molecules, mol=mol, keys=keys, col=col, s=s, short=short, library=library, raw=raw,
                    formula_llr=formula_llr, spectra_path=Path(spectra_path), candidates_dir=candidates_dir,
                    opts=opts, mode_reference=mode_reference, mode_hide=mode_hide, keep=keep, scorer_kw=scorer_kw,
                    anacross_cache=anacross_cache, processes=processes, device=device, log=log, debug=debug,
                    out_dir=out_dir)
    except Exception as e:  # noqa: BLE001
        if not cfg["fail_open"]:
            raise
        info.update(failed=f"{type(e).__name__}: {e}", molecules_moved=0, seconds=round(time.time() - t0, 2))
        log(f"  c3_placer: FAILED OPEN, the deep-reach list is kept unchanged ({info['failed']})")
        return ranked, mt, info


def _run(cfg, info, tm, t0, *, ranked_pre, ranked, mt, capture, molecules, mol, keys, col, s, short, library, raw,
         formula_llr, spectra_path, candidates_dir, opts, mode_reference, mode_hide, keep, scorer_kw,
         anacross_cache, processes, device, log, debug, out_dir=None):
    from pipeline.c3_placer import model as M

    t = time.time()
    model, meta = M.load_checkpoint(cfg["checkpoint"])
    tm["load"] = round(time.time() - t, 3)
    pre = ranked_rows_by_mol(ranked_pre)
    post = ranked_rows_by_mol(ranked)
    frames = known_frames(molecules=molecules, mol=mol, keys=keys, col=col, short=short, s=s, library=library,
                          formula_llr=formula_llr, raw=raw)
    known_sp = np.asarray(capture.get("known_sp_all") if capture.get("known_sp_all") is not None
                          else np.zeros(len(mol)), np.float64)
    # The offline episodes' known sp_neural is the cube's combiner_v2 sp without the W13-C1 blend (`sp_all`):
    # the shortlist takes the pre-blend value when the run blended W13-C1 into combiner_v2's sp.
    # Generated rows are scored as raw linear sp + a per-molecule offset taken from the blended shortlist sp
    # (`virtual_np_stage._compute_cv2_anchor_offsets`), so they are shifted back by the blend's per-molecule mean.
    sp_pre = s.get("w13c1_sp_base_short")
    novels_by_mol = capture.get("novels_ready_by_mol") or {}
    if sp_pre is not None and short is not None and len(np.asarray(sp_pre)) == len(np.asarray(short)):
        sh = np.asarray(short)
        shift = np.zeros(len(molecules), np.float64)
        d = known_sp[sh] - np.asarray(sp_pre, np.float64)
        for mi in range(len(molecules)):
            sel = np.asarray(mol)[sh] == mi
            if sel.any():
                shift[mi] = float(np.mean(d[sel]))
        known_sp = known_sp.copy()
        known_sp[sh] = np.asarray(sp_pre, np.float64)
        mi_of = {str(m): i for i, m in enumerate(molecules)}
        novels_by_mol = {m: [{**g, "sp_neural": float(g["sp_neural"]) - shift[mi_of[str(m)]]} if g.get("sp_neural") is not None
                             else g for g in v] for m, v in novels_by_mol.items()}
        if capture.get("comb_offsets") is not None:
            capture = {**capture, "comb_offsets": np.asarray(capture["comb_offsets"], np.float64) - shift}
        info["sp_pre_w13c1"] = {"max_abs_shift": float(np.max(np.abs(shift))) if len(shift) else 0.0}
    t = time.time()
    qm = query_meta(spectra_path, [str(m) for m in molecules], candidates_dir)
    tm["query_meta"] = round(time.time() - t, 3)

    # Plug-in generators (two-hop, other, ...): generate, then score through the Stage-2 stack.
    plug: dict[str, dict[str, list[dict[str, Any]]]] = {}
    gen_info: dict[str, Any] = {}
    shared_ctx: dict[str, Any] = {}
    if "other" in cfg["generators"]:
        og = cfg["generators"]["other"]
        k_req = [50]
        for tier_k in ("deep", "standard"):
            if isinstance(og.get(tier_k), Mapping) and og[tier_k].get("k_parents"):
                k_req.append(int(og[tier_k]["k_parents"]))
        shared_ctx["min_parent_top_out"] = max(k_req)
    for name, gcfg in cfg["generators"].items():
        t = time.time()
        mod, fn = GENERATORS[name].split(":")
        gen = getattr(importlib.import_module(mod), fn)
        gen_kw: dict[str, Any] = {
            "molecules": [str(m) for m in molecules],
            "frames": frames,
            "pre": pre,
            "capture": capture,
            "opts": opts,
            "spectra_path": spectra_path,
            "processes": processes,
            "device": device,
            "log": log,
        }
        try:
            sig = inspect.signature(gen)
            params = sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_varkw or "shared_ctx" in params:
                gen_kw["shared_ctx"] = shared_ctx
            if has_varkw or "plug_so_far" in params:
                gen_kw["plug_so_far"] = plug
        except (TypeError, ValueError):
            pass
        try:
            rows_by_mol, ginfo = gen(gcfg, **gen_kw)
            tm[f"{name}_generate"] = round(time.time() - t, 3)
            t = time.time()
            scored = score_plugin_rows(rows_by_mol, molecules=[str(m) for m in molecules], capture=capture,
                                       spectra_path=spectra_path, scorer_kw=scorer_kw, log=log)
        except Exception as e:  # noqa: BLE001 - a failed generator drops its rows only; the placer goes on
            if not cfg["fail_open"]:
                raise
            log(f"  c3_placer: generator {name} FAILED ({type(e).__name__}: {e}); placing without its rows")
            gen_info[name] = {"failed": f"{type(e).__name__}: {e}"}
            continue
        tm[f"{name}_stage2"] = round(time.time() - t, 3)
        # The generator's own order (its pre-rank), every row kept: the offline episodes took the pool before scoring.
        plug[name] = {m: list(v) for m, v in scored.items()}
        gen_info[name] = {**ginfo, "rows_scored": int(sum(len(v) for v in scored.values()))}
    info["generator_info"] = gen_info

    t = time.time()
    qrows, crows, reps = [], [], {}
    ep = cfg["episode"]
    for mid in [str(m) for m in molecules]:
        if mid not in pre or mid not in post or mid not in frames:
            continue
        rep, raw_sp = build_rep(mid, frames[mid], pre[mid], post[mid], novels_by_mol.get(mid, []), known_sp)
        if not rep["known_rows"]:
            continue
        pools = {name: plug[name].get(mid, []) for name in plug}
        q, c = EP.build_episode(rep, condition=LIVE_CONDITION, episode_id=f"{LIVE_DATASET}:{mid}",
                                cluster_id=mid, fold="live", raw_sp=raw_sp, w13c1={}, w13c1_novel={},
                                other_pools=pools, query_meta=qm.get(mid, {}), m_reach=int(ep["m_reach"]),
                                m_other=int(ep["m_other"]), n_known=int(ep["n_known"]), reach_order="sp_neural")
        if not any(r["is_novel"] for r in c):
            continue
        for r in c:
            r.update(dataset=LIVE_DATASET, molecule_id=mid)
        qrows.append(q)
        crows += c
        reps[mid] = rep
    tm["episodes"] = round(time.time() - t, 3)
    info["episodes"] = len(qrows)
    pool_kw = dict(molecules=[str(m) for m in molecules], frames=frames, episode_mols=set(reps),
                   novels_by_mol=novels_by_mol, plug=plug, log=log)
    if not qrows:
        _emit_generated_pool(out_dir, [], **pool_kw)
        info.update(molecules_moved=0, seconds=round(time.time() - t0, 2))
        log(f"  c3_placer: 0 episodes with generated rows ({info['seconds']} s)")
        return ranked, mt, info
    queries = pd.DataFrame(qrows)
    cands = pd.DataFrame(crows)

    # W13-C1 (T07 flags) for every episode row, known and generated alike (one scorer, one scale).
    if cfg["w13c1"] and opts.get("subformula_ranker_file"):
        t = time.time()
        w13_spec = cfg["raw"].get("w13c1_spectra_file")  # parity runs only: the offline T07 cache read up_to_16
        w = score_w13c1_rows(cands, Path(w13_spec) if w13_spec else spectra_path, opts["subformula_ranker_file"],
                             device=device, multispec_pool_mode=opts.get("multispec_pool_mode", "linear"), log=log)
        cands["w13c1_h2"] = [w.get((e, k), (np.nan, np.nan))[0] for e, k in zip(cands["episode_id"], cands["key"])]
        cands["w13c1_h1_bce"] = [w.get((e, k), (np.nan, np.nan))[1] for e, k in zip(cands["episode_id"], cands["key"])]
        tm["w13c1"] = round(time.time() - t, 3)
    if cfg["anacross"]:
        t = time.time()
        sk: dict[str, set[str]] = {}
        emu = json.loads(Path(cfg["raw"]["emulate_file"]).read_text()) if cfg["raw"].get("emulate_file") else {}
        for mid, df in frames.items():
            sk[mid] = set(df.loc[df["in_shortlist"].astype(bool), "key"].astype(str))
            # Parity runs only: the offline packer kept the answer (and the condition's deleted keys) out of the
            # relatives; the live run never knows them.
            sk[mid] |= set(emu.get(mid, {}).get("exclude_parent", ())) | set(emu.get(mid, {}).get("delete_known", ()))
        a = score_anacross_rows(queries, cands, opts=opts, spectra_path=spectra_path, mode_reference=mode_reference,
                                mode_hide=mode_hide, shortlist_keys=sk, cache=anacross_cache,
                                n_proc=max(1, int(processes or 4)), device=device, log=log)
        cands["anacross_pot"] = [a.get((e, k), np.nan) for e, k in zip(cands["episode_id"], cands["key"])]
        tm["anacross"] = round(time.time() - t, 3)

    t = time.time()
    import torch

    with torch.no_grad():
        b = FE.collate(queries, cands)
        out = model(b)
        prob = torch.softmax(out["logits"], -1)[:, 1:].numpy().astype(np.float64)
        adm = torch.sigmoid(out["admit"]).numpy().astype(np.float64)
    tm["model"] = round(time.time() - t, 3)
    if out_dir is not None:  # the probe sidecar: every novel episode row with its placer probability
        p_of = {(e, k): float(p) for i, e in enumerate(b["episode_id"]) for k, p in zip(b["keys"][i], prob[i])}
        nv = cands[cands["is_novel"].astype(bool)]
        _emit_generated_pool(out_dir, [
            {"molecule_id": str(m), "key": str(k), "smiles": s_, "source": src, "is_novel": True,
             "p_live": p_of.get((e, str(k)), float("nan")), "sp_neural": _f(sp)}
            for e, m, k, s_, src, sp in zip(nv["episode_id"], nv["molecule_id"], nv["key"], nv["smiles"],
                                            nv["source"], nv["sp_neural"] if "sp_neural" in nv else [None] * len(nv))],
            **pool_kw)

    t = time.time()
    pol = cfg["policy"]
    final_by_mol: dict[str, list[str]] = {}
    novel_rows: dict[str, dict[str, dict[str, Any]]] = {}
    per_mol = []
    by_ep = {k: g.sort_values("slot") for k, g in cands.groupby("episode_id", sort=False)}
    fk_to_f = capture.get("mol_fk_to_f") or {}
    for i, e in enumerate(b["episode_id"]):
        g = by_ep[e]
        mid = e.split(":", 1)[1]
        ks = b["keys"][i]
        probs = {k: float(p) for k, p in zip(ks, prob[i, :len(ks)])}
        nov = g.loc[g["is_novel"].astype(bool), "key"].astype(str).tolist()
        q = queries.iloc[i]
        base = reps[mid]["base"]
        fin = P.place(base, probs, nov, pol, promoted_keys=json.loads(q["promoted_json"]), p_admit=float(adm[i]))
        if pol.mode == "rank23_strict":
            P.assert_rank1_locked(base, fin)
        moved = fin != base[:len(fin)]
        per_mol.append({"molecule_id": mid, "p_admit": float(adm[i]),
                        "max_p_novel": max([probs.get(k, 0.0) for k in nov] or [0.0]), "moved": bool(moved),
                        "placed": [k for k in fin[:3] if k in set(nov) and k not in set(base[:3])]})
        if not moved:
            continue
        final_by_mol[mid] = fin
        src_of = dict(zip(g["key"].astype(str), g["source"].astype(str)))
        pool = {str(r["key"]): r for r in reps[mid]["novels"]}
        for name in plug:
            for r in plug[name].get(mid, []):
                pool.setdefault(str(r["key"]), r)
        post_keys = {str(r["key"]) for r in post[mid]}
        pr0 = post[mid][0] if post[mid] else {}
        default_f = (_f(pr0.get("formula") or 0.0), int(pr0.get("formula_rank") or 1))
        novel_rows[mid] = {k: _novel_ranked_row(mid, pool[k], fk_to_f, default_f, f"c3_placer:{src_of.get(k, 'other')}")
                           for k in fin if k not in post_keys}
    tm["placement"] = round(time.time() - t, 3)
    new_ranked, new_mt = (rewrite_ranked(ranked, mt, final_by_mol, novel_rows, keep) if final_by_mol else (ranked, mt))
    n_rows = cands.groupby("source").size().to_dict()
    info.update(molecules_moved=len(final_by_mol), rows_by_source={k: int(v) for k, v in n_rows.items()},
                rows_placed=int(sum(len(x["placed"]) for x in per_mol)),
                mean_p_admit=float(np.mean(adm)) if len(adm) else 0.0,
                w13c1_coverage=float(np.isfinite(pd.to_numeric(cands.get("w13c1_h2"), errors="coerce")).mean())
                if "w13c1_h2" in cands else 0.0,
                anacross_coverage=float(np.isfinite(pd.to_numeric(cands.get("anacross_pot"), errors="coerce")).mean())
                if "anacross_pot" in cands else 0.0, seconds=round(time.time() - t0, 2))
    dbg_dir = cfg["raw"].get("debug_dir")
    if dbg_dir:  # parity runs only: the episode tables and the model outputs, as the offline tables hold them
        d = resolve_debug_dir(dbg_dir)
        c2 = cands.copy()
        pm = {(e, k): float(p) for i, e in enumerate(b["episode_id"]) for k, p in zip(b["keys"][i], prob[i])}
        c2["p_live"] = [pm.get((e, k), np.nan) for e, k in zip(c2["episode_id"], c2["key"])]
        q2 = queries.copy()
        q2["p_admit_live"] = adm
        q2["final_json"] = [json.dumps(final_by_mol.get(e.split(":", 1)[1], reps[e.split(":", 1)[1]]["base"]))
                            for e in q2["episode_id"]]
        q2["base_json"] = [json.dumps(list(reps[e.split(":", 1)[1]]["base"])) for e in q2["episode_id"]]
        c2.to_parquet(d / "cands.parquet", index=False)
        q2.to_parquet(d / "queries.parquet", index=False)
        prow = [{"source": n, "molecule_id": m, **r} for n, pm_ in plug.items() for m, rs in pm_.items() for r in rs]
        if prow:  # every generator row as scored, before the episode cap (m_other)
            pd.DataFrame(prow).to_parquet(d / "plugin_rows.parquet", index=False)
    if debug is not None:
        debug.update(queries=queries, cands=cands, prob=prob, admit=adm, keys=b["keys"], episode_id=b["episode_id"],
                     final_by_mol=final_by_mol, per_mol=per_mol, reps=reps)
    log(f"  c3_placer ({pol.mode}): {len(qrows)} episodes, {len(cands)} rows {info['rows_by_source']}, "
        f"{info['molecules_moved']} molecules moved, {info['rows_placed']} rows into slots 1-3; "
        f"W13-C1 {info['w13c1_coverage']:.2f}, AnaCross {info['anacross_coverage']:.2f} ({info['seconds']} s)")
    return new_ranked, new_mt, info
