"""The dev readings of the isomer re-ranking stage: the only module of the package that opens the answer files. Where
does the answer land in each molecule's ranked list, under three readings of the library?

  1. library off (`nolib`): the spectrum-blind score alone (stage.py --no-library); also at q = 0.15 and 0.50
     (`nolib_q15`, `nolib_q50`), each with weights fitted at that q.
  2. no public spectrum (`hide_answer`): every reference spectrum of the answer's key hidden from the molecule.
  3. with public spectra (`hide_queries`): only the molecule's own query spectra and their twins hidden (the same peak
     list under another observation key: build/benchmark/peak_twins.parquet, as the legacy benchmark's conditions
     define them); read over the molecules that still have a reference spectrum of the answer (any adduct, the legacy
     convention), with the count of those molecules, and over those with one under a query spectrum's adduct.
  The set `ranker` (`t1_nolib`, `t1_hide_answer`, `t1_hide_queries`: the readings keep the names of the day they were
     made, when the set was tier 1): the same three readings with the contrastive cosine in the score, the cosines read
     from the dev set's cache (pipeline/isomer_rank/cosine_cache.py), each molecule with its cross-fitted a, lambda and b
     (weights_t1_legacy_q33.parquet, fit.py --fit ranker); each is also read against the `formula-only` run of its
     condition, paired by molecule (`minus_tier0`).

  .venv/bin/python -I pipeline/isomer_rank/recall.py prepare --tier 1   # the hide files, build/isomer_rank/dev/tier1/
  .venv/bin/python -I pipeline/isomer_rank/recall.py stages --tier 1    # the stage, once per reading, beside the chain
  .venv/bin/python -I pipeline/isomer_rank/recall.py read --tier 1      # pipeline/results/isomer_rank/recall_t1.{csv,json}, recall.md
  .venv/bin/python -I pipeline/isomer_rank/recall.py all --tier 1       # the three in turn

`stages` runs pipeline/isomer_rank/stage.py on build/formula_to_isomer/tier<T>/formula_to_isomer with the tier's query
file (rows of the cleaned table, read as they are, as the chain's spectra step passes them through) into
build/formula_to_isomer/tier<T>/isomer_rank_<reading>/, each molecule with its cross-fitted weights
(build/isomer_rank/dev/tier<T>/weights_q<NN>.parquet, written by fit.py).

The answer is the candidate whose key equals the answer's `molecule_key` (build/benchmark/tier<T>_answers.parquet),
exactly. Denominators as on the recall page: every molecule of the set; an answer not among the candidates is a miss,
and so is one ranked below --keep; the GNPS uploads in no database are misses by definition (the list holds them only
through the library that measured them). Tier 1 is read without its held-out slice
(legacy-pipeline/benchmark/frozen/final_slice_t1.txt): answers, query metadata and labels are filtered as they are
read, and a stage output that holds a held-out molecule is refused.

Each reading: hit@1, hit@5, hit@25 and MRR@25 with bootstrap intervals (2,000 resamples of molecules, seed 0), per set
(tier 1 test-like; the GNPS uploads in a database and its halves A, in COCONUT or a biological source, and B, in
PubChem only, by the legacy benchmark's `would_be`; the GNPS uploads in no database; tier 1 all; tier 2 all); by the
answer's PubMed stratum and re-weighted to the documentation mix of COCONUT's structures without a library spectrum
(documentation_mix.json, as prior_baseline.py does); by ion mode; and the promotions (molecules with a candidate
promoted by the library rule, and of those how many promote a wrong candidate).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import ADDUCTS, norm_adduct  # noqa: E402
from pipeline.formula_to_isomer import BUILD as CHAIN, FINAL_SLICE, ROOT  # noqa: E402
from pipeline.formula_to_isomer.recall import answers as tier_answers, held_out, set_of  # noqa: E402
from pipeline.isomer_rank import DEV, INPUTS, REFERENCE_DIR, RESULTS, score  # noqa: E402

KS = (1, 5, 25)
CUT = 25
BOOTSTRAP = 2000
STRATA = ("0", "1-9", "10-99", "100+")
MIX = "coconut_no_library"
FIT_SETS = ("tier2", "tier1_gnps_in_a_database")  # set_of's labels of the molecules the weights are fitted on
SETS = {"tier1_test_like": "**tier 1, test-like**", "tier1_gnps_in_a_database": "tier 1, GNPS uploads in a database",
        "tier1_gnps_A": "… A: in COCONUT or a biological source", "tier1_gnps_B": "… B: in PubChem only",
        "tier1_gnps_in_no_database": "tier 1, GNPS uploads in no database", "tier1_all": "**tier 1, all**", "tier2_all": "**tier 2, all**"}
Q_RUNS = {"nolib_q15": 0.15, "nolib": score.Q, "nolib_q50": 0.50}
READINGS = {"nolib": "1. library off", "hide_answer": "2. no public spectrum", "hide_queries": "3. with public spectra"}
RANKER_WEIGHTS = "weights_t1_legacy_q33.parquet"  # fit.py --fit ranker: the shipped configuration's cross-fitted weights
RUNS = {"nolib": {"q": score.Q, "library": False, "hide": None, "tier": 0}, "nolib_q15": {"q": 0.15, "library": False, "hide": None, "tier": 0},
        "nolib_q50": {"q": 0.50, "library": False, "hide": None, "tier": 0}, "hide_answer": {"q": score.Q, "library": True, "hide": "hide_answer", "tier": 0},
        "hide_queries": {"q": score.Q, "library": True, "hide": "hide_queries", "tier": 0},
        "t1_nolib": {"q": score.Q, "library": False, "hide": None, "tier": 1}, "t1_hide_answer": {"q": score.Q, "library": True, "hide": "hide_answer", "tier": 1},
        "t1_hide_queries": {"q": score.Q, "library": True, "hide": "hide_queries", "tier": 1}}
TIER0_RUNS = ("nolib", "nolib_q15", "nolib_q50", "hide_answer", "hide_queries")


def condition_of(run: str) -> str:
    """The reading a run belongs to: nolib, hide_answer or hide_queries (a tier-1 run's without its prefix)."""
    return run[3:] if run.startswith("t1_") else run


def q_tag(q: float) -> str:
    return f"q{round(100 * q):02d}"


def dev_dir(tier: int) -> Path:
    return DEV / f"tier{tier}"


def run_dir(tier: int, run: str) -> Path:
    return CHAIN / f"tier{tier}" / f"isomer_rank_{run}"


def candidates_dir(tier: int) -> Path:
    return CHAIN / f"tier{tier}" / "formula_to_isomer"


def queries_path(tier: int) -> Path:
    return INPUTS / "benchmark" / f"tier{tier}_queries.parquet"


# -------------------------------------------------------------------------------------------------------- the answers

def answers(tier: int) -> pd.DataFrame:
    """The tier's answers (tier 1 without the held-out slice, filtered as the file is read) with their set."""
    a = tier_answers(tier)
    a["set"] = [set_of(tier, s, w) for s, w in zip(a.slice, a.would_be)]
    return a.reset_index(drop=True)


def answer_rows(tier: int, candidates=None) -> pd.DataFrame:
    """answers(tier) with `answer_row`, the answer's row in the candidates' contract order (-1 when it is not among
    them), and the answer's pmid_count there."""
    candidates = Path(candidates or candidates_dir(tier))
    names = pq.read_table(candidates / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist()
    if tier == 1 and set(held_out()) & set(names):
        raise RuntimeError(f"{candidates} holds held-out molecules; run the chain with --exclude {FINAL_SLICE}")
    a = answers(tier)
    missing = set(a.molecule_id) - set(names)
    if missing:
        raise RuntimeError(f"{len(missing)} molecules of tier {tier} are not in {candidates}; run the chain on the whole tier")
    t = pq.read_table(candidates / "candidates.parquet", columns=["molecule_id", "key", "pmid_count"])
    keys = pa.table({"molecule_id": t.column("molecule_id").cast(pa.string()), "key": t.column("key").cast(pa.string()),
                     "row": pa.array(np.arange(t.num_rows)), "pmid_count": t.column("pmid_count")})
    ans = pa.table({"molecule_id": pa.array(a.molecule_id, pa.string()), "key": pa.array(a.molecule_key, pa.string())})
    hits = keys.join(ans, keys=["molecule_id", "key"], join_type="inner").to_pandas()
    if hits.molecule_id.duplicated().any():
        raise RuntimeError("an answer's key is among a molecule's candidates twice")
    h = hits.set_index("molecule_id")
    a["answer_row"] = a.molecule_id.map(h.row).fillna(-1).astype(np.int64)
    a["answer_pmid_count"] = a.molecule_id.map(h.pmid_count)
    return a


def stratum_of(pmid: pd.Series) -> pd.Series:
    return pd.cut(pmid, [-1, 0, 9, 99, np.inf], labels=list(STRATA)).astype(object)


# ------------------------------------------------------------------------------------------------------- hide files

def prepare(tier: int, reference=REFERENCE_DIR, log=print) -> dict:
    """The two hide files of the tier under build/isomer_rank/dev/tier<T>/: hide_answer.parquet (every reference
    spectrum of the answer's key) and hide_queries.parquet (the molecule's own query spectra and their twins)."""
    from pipeline.isomer_rank.reference import Reference
    t0 = time.time()
    ref = Reference(reference)
    a = answers(tier)
    out = dev_dir(tier)
    out.mkdir(parents=True, exist_ok=True)
    # 2: every spectrum filed under the answer's key
    ki = ref.key_index(a.molecule_key.tolist())
    sk = np.asarray(ref.spectrum_key, np.int64)
    rows_of = {}
    order = np.argsort(sk, kind="stable")
    bounds = np.searchsorted(sk[order], np.arange(len(ref.keys) + 1))
    obs = np.asarray(ref.spectrum_observation_key)
    recs = []
    for m, k in zip(a.molecule_id, ki):
        if k < 0:
            continue
        rows_of[m] = order[bounds[k]:bounds[k + 1]]
        recs += [(m, o.decode()) for o in obs[rows_of[m]]]
    hide_answer = pd.DataFrame(recs, columns=["molecule_id", "observation_key"])
    hide_answer.to_parquet(out / "hide_answer.parquet", index=False)
    # 3: the query spectra and their twins
    final = held_out() if tier == 1 else []
    meta = pq.read_table(INPUTS / "benchmark" / f"tier{tier}_meta.parquet", columns=["molecule_id", "observation_key"],
                         filters=[("molecule_id", "not in", final)] if final else None).to_pandas()
    meta = meta[meta.molecule_id.isin(set(a.molecule_id))]
    tw = pq.read_table(INPUTS / "benchmark" / "peak_twins.parquet", columns=["tier", "query_observation_key", "twin_observation_key"]).to_pandas()
    tw = tw[(tw.tier == tier) & tw.query_observation_key.isin(set(meta.observation_key))]
    twins = meta.merge(tw, left_on="observation_key", right_on="query_observation_key")[["molecule_id", "twin_observation_key"]]
    hide_queries = pd.concat([meta, twins.rename(columns={"twin_observation_key": "observation_key"})]).drop_duplicates().sort_values(["molecule_id", "observation_key"])
    hide_queries.to_parquet(out / "hide_queries.parquet", index=False)
    in_ref = ref.spectra_of_observation_keys(hide_queries.observation_key.tolist()) >= 0
    info = {"tier": tier, "reference": str(ref.path), "hide_answer": {"rows": int(len(hide_answer)), "molecules": int(hide_answer.molecule_id.nunique()),
                                                                     "answers_without_a_reference_key": int((ki < 0).sum())},
            "hide_queries": {"rows": int(len(hide_queries)), "molecules": int(hide_queries.molecule_id.nunique()), "query_spectra": int(len(meta)),
                             "twins": int(len(twins)), "rows_not_in_the_reference": int((~in_ref).sum())},
            "seconds": round(time.time() - t0, 1)}
    (out / "hide.json").write_text(json.dumps(info, indent=1) + "\n")
    log(f"tier {tier}: hide files in {out}: {info}")
    return info


# --------------------------------------------------------------------------------------------------------- the runs

def stages(tier: int, reference=REFERENCE_DIR, runs=tuple(RUNS), log=print) -> dict:
    """The stage once per reading, each into build/formula_to_isomer/tier<T>/isomer_rank_<run>."""
    from pipeline.isomer_rank import stage
    from pipeline.isomer_rank.cosine_cache import cache_dir
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(reference)
    out = {}
    for name in runs:
        cfg = RUNS[name]
        w = dev_dir(tier) / (RANKER_WEIGHTS if cfg["tier"] == 1 else f"weights_{q_tag(cfg['q'])}.parquet")
        if not w.exists():
            raise FileNotFoundError(f"{w} is missing: run pipeline/isomer_rank/fit.py --fit {'ranker' if cfg['tier'] == 1 else 'formula-only'} first")
        hide = dev_dir(tier) / f"{cfg['hide']}.parquet" if cfg["hide"] else None
        if hide is not None and not hide.exists():
            raise FileNotFoundError(f"{hide} is missing: run `recall.py prepare --tier {tier}` first")
        t0 = time.time()
        kw = {"cosines": cache_dir(tier)} if cfg["tier"] == 1 else {}  # the weights file's columns name its scorers (b: the ranker's)
        rec = stage.run(candidates_dir(tier), queries_path(tier), run_dir(tier, name), ref if cfg["library"] else None, hide, w, cfg["q"], log=log, **kw)
        out[name] = {"seconds": round(time.time() - t0, 1), "stage_seconds": rec["timing_s"]["total"]}
        log(f"tier {tier} {name}: {out[name]['seconds']} s")
    return out


# ------------------------------------------------------------------------------------------------------ the reading

def metrics(place) -> dict:
    """hit@k and MRR@25 over every molecule given (NaN: a miss)."""
    place = np.asarray(place, float)
    rr = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
    rr[np.isnan(place)] = 0.0
    out = {f"hit@{k}": round(float(np.mean(place <= k)), 4) if len(place) else None for k in KS}
    out[f"mrr@{CUT}"] = round(float(rr.mean()), 4) if len(place) else None
    return out


def intervals(place, rng) -> dict:
    place = np.asarray(place, float)
    if not len(place):
        return {}
    rr = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
    rr[np.isnan(place)] = 0.0
    idx = rng.integers(0, len(rr), (BOOTSTRAP, len(rr)))
    out = {f"mrr@{CUT}": [round(float(x), 4) for x in np.quantile(rr[idx].mean(1), [0.025, 0.975])]}
    for k in KS:
        hit = (np.nan_to_num(place, nan=np.inf) <= k).astype(float)
        out[f"hit@{k}"] = [round(float(x), 4) for x in np.quantile(hit[idx].mean(1), [0.025, 0.975])]
    return out


def paired(a, b, rng) -> dict:
    def rr(place):
        place = np.asarray(place, float)
        x = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
        x[np.isnan(place)] = 0.0
        return x
    d = rr(a) - rr(b)
    if not len(d):
        return {}
    means = d[rng.integers(0, len(d), (BOOTSTRAP, len(d)))].mean(1)
    return {"delta": round(float(d.mean()), 4), "interval": [round(float(x), 4) for x in np.quantile(means, [0.025, 0.975])]}


def reweighted(g: pd.DataFrame, col: str, mix: dict) -> dict:
    """The reading re-weighted so that the answers' PubMed strata have `mix`'s shares (over the molecules whose
    answer is counted as among the candidates; their share kept), as prior_baseline.py does."""
    f = g[g.found]
    if not len(f):
        return {"not_estimable": "no answer among the candidates"}
    s = stratum_of(f.answer_pmid_count)
    n = np.array([(s == k).sum() for k in STRATA])
    w = np.array([mix[k] for k in STRATA])
    need = [k for k, nk, wk in zip(STRATA, n, w) if wk > 0.005 and nk == 0]
    if need:
        return {"not_estimable": f"no molecule in stratum {need}"}
    out = {"effective_molecules": round(float(w[n > 0].sum() ** 2 / (w[n > 0] ** 2 / n[n > 0]).sum()), 1), "smallest_weighted_stratum": int(n[w > 0.005].min())}
    by = {k: metrics(f[s == k][col]) for k in STRATA if (s == k).any()}
    share = len(f) / len(g)
    for m in (*[f"hit@{k}" for k in KS], f"mrr@{CUT}"):
        out[m] = round(share * float(sum(mix[k] * by[k][m] for k in by) / sum(mix[k] for k in by)), 4)
    return out


def ion_modes(tier: int, molecules) -> pd.Series:
    final = held_out() if tier == 1 else []
    q = pq.read_table(queries_path(tier), columns=["molecule_id", "adduct"], filters=[("molecule_id", "not in", final)] if final else None).to_pandas()
    q = q[q.molecule_id.isin(set(molecules))]
    sign = q.adduct.map(lambda x: np.sign(ADDUCTS[norm_adduct(x)][0]) if norm_adduct(x) in ADDUCTS else 0)
    pos = sign.gt(0).groupby(q.molecule_id).any()
    neg = sign.lt(0).groupby(q.molecule_id).any()
    mode = np.where(pos & neg, "both", np.where(pos, "positive only", np.where(neg, "negative only", "none")))
    return pd.Series(mode, index=pos.index)


def query_adducts(tier: int, molecules) -> dict:
    final = held_out() if tier == 1 else []
    q = pq.read_table(queries_path(tier), columns=["molecule_id", "adduct"], filters=[("molecule_id", "not in", final)] if final else None).to_pandas()
    q = q[q.molecule_id.isin(set(molecules))]
    return q.assign(adduct=q.adduct.map(norm_adduct)).groupby("molecule_id").adduct.agg(lambda x: set(x.dropna()))


def references_left(tier: int, a: pd.DataFrame, reference) -> pd.DataFrame:
    """Per molecule: does a reference spectrum of the answer's key survive hide_queries.parquet (any adduct; under one
    of the molecule's query adducts)."""
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(reference)
    ki = ref.key_index(a.molecule_key.tolist())
    hidden = pq.read_table(dev_dir(tier) / "hide_queries.parquet").to_pandas()
    hidden_rows = hidden.assign(row=ref.spectra_of_observation_keys(hidden.observation_key.tolist())).groupby("molecule_id").row.agg(set)
    sk = np.asarray(ref.spectrum_key, np.int64)
    order = np.argsort(sk, kind="stable")
    bounds = np.searchsorted(sk[order], np.arange(len(ref.keys) + 1))
    sa = np.asarray(ref.spectrum_adduct, np.int64)
    adducts = query_adducts(tier, a.molecule_id)
    any_left, same_left, n_left = [], [], []
    for m, k in zip(a.molecule_id, ki):
        if k < 0:
            any_left.append(False); same_left.append(False); n_left.append(0)
            continue
        rows = [r for r in order[bounds[k]:bounds[k + 1]] if r not in hidden_rows.get(m, set())]
        codes = {ref.adduct_code[x] for x in adducts.get(m, set()) if x in ref.adduct_code}
        any_left.append(len(rows) > 0); same_left.append(any(sa[r] in codes for r in rows)); n_left.append(len(rows))
    return pd.DataFrame({"reference_left": any_left, "reference_left_same_adduct": same_left, "references_left": n_left}, index=a.molecule_id)


def per_molecule(tier: int, reference=REFERENCE_DIR, runs=tuple(RUNS)) -> tuple[pd.DataFrame, dict]:
    """One row per molecule of the tier: its set, whether the answer is among the candidates, its PubMed stratum, ion
    mode, and per run the answer's place (NaN beyond --keep, not among the candidates, or a miss by definition), its
    library cosine, whether it was promoted, and the molecule's promoted candidates."""
    from pipeline.isomer_rank.stage import read_ranked
    a = answer_rows(tier)
    a["miss_by_definition"] = a.set == "tier1_gnps_in_no_database"
    a["among_candidates"] = a.answer_row >= 0
    a["found"] = a.among_candidates & ~a.miss_by_definition
    a["stratum"] = stratum_of(a.answer_pmid_count)
    a["ion_mode"] = a.molecule_id.map(ion_modes(tier, a.molecule_id)).fillna("none")
    d = a.drop(columns=["answer_row"]).set_index("molecule_id")
    records = {}
    for name in runs:
        out = run_dir(tier, name)
        rec = json.loads((out / "record.json").read_text())
        records[name] = rec
        mols = pq.read_table(out / "molecules.parquet").to_pandas().set_index("molecule_id")
        if tier == 1 and set(held_out()) & set(mols.index):
            raise RuntimeError(f"{out} holds held-out molecules")
        r = read_ranked(out, ["molecule_id", "rank", "key", "library_cosine", "promoted"]).to_pandas()
        hit = r.merge(a[["molecule_id", "molecule_key"]], left_on=["molecule_id", "key"], right_on=["molecule_id", "molecule_key"]).set_index("molecule_id")
        place = d.index.map(hit["rank"]).astype(float)
        d[f"place_{name}"] = np.where(d.found, place, np.nan)
        d[f"answer_library_cosine_{name}"] = d.index.map(hit.library_cosine)
        d[f"answer_promoted_{name}"] = d.index.map(hit.promoted).fillna(False).astype(bool)
        d[f"n_promoted_{name}"] = d.index.map(mols.n_promoted).astype(int)
        d[f"n_with_reference_{name}"] = d.index.map(mols.n_with_reference).astype(int)
        d[f"status_{name}"] = d.index.map(mols.status)
        top = r[r["rank"] == 1].set_index("molecule_id")
        d[f"first_promoted_{name}"] = d.index.map(top.promoted).fillna(False).astype(bool)
    if "hide_queries" in runs or "t1_hide_queries" in runs:
        d = d.join(references_left(tier, a, reference))
    return d.reset_index(), records


def sets_of(d: pd.DataFrame, tier: int) -> dict:
    if tier == 2:
        return {"tier2_all": d}
    g = d[d.set == "tier1_gnps_in_a_database"]
    return {"tier1_test_like": d[d.set == "tier1_test_like"], "tier1_gnps_in_a_database": g, "tier1_gnps_A": g[g.would_be == "A"],
            "tier1_gnps_B": g[g.would_be == "B"], "tier1_gnps_in_no_database": d[d.set == "tier1_gnps_in_no_database"], "tier1_all": d}


def read_set(g: pd.DataFrame, runs, mix: dict, rng) -> dict:
    out = {"molecules": int(len(g)), "answer_among_candidates": int(g.among_candidates.sum()), "counted_found": int(g.found.sum()), "readings": {}}
    for name in runs:
        col = f"place_{name}"
        cond = condition_of(name)
        h = g
        r = {}
        if cond == "hide_queries":
            h = g[g.reference_left]
            r["molecules_with_a_reference_of_the_answer_left"] = int(len(h))
            same = g[g.reference_left_same_adduct]
            r["under_a_query_adduct"] = {"molecules": int(len(same)), **metrics(same[col]), "intervals": intervals(same[col], rng)}
            rest = g[~g.reference_left]
            r["molecules_without_one"] = {"molecules": int(len(rest)), **metrics(rest[col])}
        r.update({"molecules": int(len(h)), **metrics(h[col]), "intervals": intervals(h[col], rng)})
        r["by_answer_pmid_stratum"] = {k: {"molecules": int((h.found & (h.stratum == k)).sum()), **metrics(h[h.found & (h.stratum == k)][col])} for k in STRATA}
        r["reweighted_to_" + MIX] = reweighted(h, col, mix)
        r["by_ion_mode"] = {k: {"molecules": int((h.ion_mode == k).sum()), **metrics(h[h.ion_mode == k][col])} for k in ("positive only", "negative only", "both")
                            if (h.ion_mode == k).any()}
        if name.startswith("t1_") and cond in runs:
            r["minus_tier0"] = paired(h[col], h[f"place_{cond}"], rng)
        if cond in ("hide_answer", "hide_queries"):
            prom = h[h[f"n_promoted_{name}"] > 0]
            wrong = prom[f"n_promoted_{name}"] - prom[f"answer_promoted_{name}"].astype(int)
            r["promotions"] = {"molecules_with_a_promoted_candidate": int(len(prom)), "molecules_whose_first_place_is_promoted": int(h[f"first_promoted_{name}"].sum()),
                               "molecules_with_a_wrong_promotion": int((wrong > 0).sum()), "wrong_promoted_candidates": int(wrong.sum()),
                               "molecules_whose_answer_is_promoted": int(h[f"answer_promoted_{name}"].sum()),
                               "molecules_whose_first_place_is_a_wrong_promotion": int((h[f"first_promoted_{name}"] & ~((h[col] == 1) & h[f"answer_promoted_{name}"])).sum())}
            off = "t1_nolib" if name.startswith("t1_") else "nolib"
            if off in runs:
                r["minus_library_off"] = paired(h[col], h[f"place_{off}"], rng)
        out["readings"][name] = r
    return out


def read(tier: int, out=RESULTS, reference=REFERENCE_DIR, runs=tuple(RUNS), log=print) -> dict:
    t0 = time.time()
    d, records = per_molecule(tier, reference, runs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["molecule_key", "smiles"], errors="ignore").to_csv(out / f"recall_t{tier}.csv", index=False)
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][MIX]["share_by_pmid_stratum"]
    rng = np.random.default_rng(0)
    summary = {"tier": tier, "held_out_excluded": tier == 1, "match": "candidate key == answers.molecule_key, exact", "cut": CUT,
               "denominator": "every molecule of the set; an answer not among the candidates, or ranked below --keep, is a miss; the GNPS uploads in no database are misses by definition",
               "readings": {k: v for k, v in {**READINGS, "nolib_q15": "1, at q = 0.15", "nolib_q50": "1, at q = 0.50",
                                              **{f"t1_{c}": f"{label}, tier 1" for c, label in READINGS.items()}}.items() if k in runs},
               "mix": {MIX: mix}, "runs": {}, "sets": {}}
    for name, rec in records.items():
        summary["runs"][name] = {"path": str(run_dir(tier, name)), "tier": rec["config"].get("tier", rec["config"].get("weights_set")), "q": rec["config"]["q"], "cutoff": rec["config"]["cutoff"], "keep": rec["config"]["keep"],
                                 "weights": {k: v for k, v in rec["config"]["weights"].items() if k != "provenance"}, "hide": rec["input"]["hide"],
                                 "reference": None if rec["input"]["reference"] is None else {k: rec["input"]["reference"][k] for k in ("path", "git_commit", "key", "spectra", "keys")},
                                 "spectra": rec["input"]["spectra"], "counts": rec["counts"], "timing_s": rec["timing_s"], "git_commit": rec["git_commit"],
                                 "candidates_git_commit": rec["input"]["candidates_git_commit"]}
    for name, g in sets_of(d, tier).items():
        summary["sets"][name] = read_set(g, runs, mix, rng)
    summary["seconds_reading"] = round(time.time() - t0, 1)
    (out / f"recall_t{tier}.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    for name, s_ in summary["sets"].items():
        log(f"  {name:28s} {s_['molecules']:5,}: " + "; ".join(
            f"{k} {v['mrr@25']:.3f}" + (f" ({v['molecules']})" if condition_of(k) == "hide_queries" else "") for k, v in s_["readings"].items()))
    return summary


# ------------------------------------------------------------------------------------------------------ the tables

def table(rows: list[list], head: list[str]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|", *["| " + " | ".join(str(c) for c in r) + " |" for r in rows]])


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f} %"


def mrr(r: dict) -> str:
    i = r.get("intervals", {}).get(f"mrr@{CUT}")
    return "–" if r.get(f"mrr@{CUT}") is None else f"{r[f'mrr@{CUT}']:.3f}" + (f" [{i[0]:.3f}, {i[1]:.3f}]" if i else "")


def hits(r: dict) -> list[str]:
    return [pct(r.get(f"hit@{k}")) for k in KS]


def render(out=RESULTS) -> str | None:
    """recall.md from recall_t1.json and recall_t2.json (and fit.json), when both exist."""
    out = Path(out)
    paths = [out / f"recall_t{t}.json" for t in (1, 2)]
    if not all(p.exists() for p in paths):
        return None
    recs = [json.loads(p.read_text()) for p in paths]
    sets = {k: v for r in recs for k, v in r["sets"].items()}
    runs = {f"tier {r['tier']}": r["runs"] for r in recs}
    fit = json.loads((out / "fit.json").read_text()) if (out / "fit.json").exists() else None
    L = ["# The isomer re-ranking stage on the dev sets", "",
         "Written by `pipeline/isomer_rank/recall.py` from `recall_t1.json` and `recall_t2.json` (and `fit.json`). Tier 0: the class prior, "
         "the literature counts and the formula score, library hits first; tier 1 (its own section) adds the contrastive cosine. Sections 1 to 3 "
         "and those after them are tier 0's. The denominator is every molecule of the set: an answer not among the "
         "candidates is a miss, and so is one ranked below the stage's `--keep` (100); the GNPS uploads in no database are misses by definition. "
         "Tier 1 is read without its held-out slice. Intervals: 2,000 bootstrap resamples of the set's molecules. The test-like slice and the GNPS "
         "uploads in no database are read with the shipped weights; tier 2 and the GNPS uploads in a database with weights cross-fitted without "
         "their fold.", ""]
    L += ["## 1. Library off (spectrum-blind)", "",
          table([[SETS[s], f"{v['molecules']:,}", pct(v["answer_among_candidates"] / v["molecules"]), *hits(v["readings"]["nolib"]), mrr(v["readings"]["nolib"])]
                 for s, v in sets.items()], ["set", "molecules", "answer among the candidates", "hit@1", "hit@5", "hit@25", "MRR@25 [95 % interval]"]), "",
          "The GNPS uploads in no database have their answer among the candidates only through the library entry that measured them, and "
          "count as misses here (and in tier 1's total).", ""]
    L += ["## 2. No public spectrum (every reference spectrum of the answer's key hidden)", "",
          table([[SETS[s], f"{v['molecules']:,}", *hits(v["readings"]["hide_answer"]), mrr(v["readings"]["hide_answer"]),
                  f"{v['readings']['hide_answer']['promotions']['molecules_with_a_promoted_candidate']:,}",
                  f"{v['readings']['hide_answer']['promotions']['molecules_with_a_wrong_promotion']:,}",
                  "{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(delta=v["readings"]["hide_answer"]["minus_library_off"]["delta"],
                                                            lo=v["readings"]["hide_answer"]["minus_library_off"]["interval"][0],
                                                            hi=v["readings"]["hide_answer"]["minus_library_off"]["interval"][1])]
                 for s, v in sets.items()],
                ["set", "molecules", "hit@1", "hit@5", "hit@25", "MRR@25 [95 % interval]", "molecules with a promoted candidate", "of those, a wrong one",
                 "MRR@25 minus library off"]), "",
          "With the answer's spectra hidden every promoted candidate is a wrong one: the column counts the molecules whose list a wrong library "
          "hit heads.", ""]
    L += ["## 3. With public spectra (the query spectra and their twins hidden)", "",
          table([[SETS[s], f"{v['molecules']:,}", f"{v['readings']['hide_queries']['molecules']:,}", *hits(v["readings"]["hide_queries"]),
                  mrr(v["readings"]["hide_queries"]), f"{v['readings']['hide_queries']['promotions']['molecules_whose_answer_is_promoted']:,}",
                  f"{v['readings']['hide_queries']['promotions']['molecules_whose_first_place_is_a_wrong_promotion']:,}",
                  f"{v['readings']['hide_queries']['under_a_query_adduct']['molecules']:,}: {mrr(v['readings']['hide_queries']['under_a_query_adduct'])}"]
                 for s, v in sets.items()],
                ["set", "molecules", "read: a reference of the answer left", "hit@1", "hit@5", "hit@25", "MRR@25 [95 % interval]", "answer promoted",
                 "a wrong promotion first", "with one under a query adduct: MRR@25"]), ""]
    if all("t1_nolib" in v["readings"] for v in sets.values()):
        rows = []
        for st, v in sets.items():
            for c in READINGS:
                t0_, t1_ = v["readings"].get(c), v["readings"].get(f"t1_{c}")
                if t0_ is None or t1_ is None:
                    continue
                d = t1_.get("minus_tier0", {})
                rows.append([SETS[st], READINGS[c], f"{t1_['molecules']:,}", f"{t0_[f'mrr@{CUT}']:.3f}", mrr(t1_),
                             "–" if not d else f"{d['delta']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]",
                             f"{pct(t0_['hit@1'])} → {pct(t1_['hit@1'])}", f"{pct(t0_['hit@25'])} → {pct(t1_['hit@25'])}"])
        L += ["## Tier 1 beside tier 0", "",
              "Tier 1: the same score with the contrastive cosine (the archived `final30`, adduct-weighted mean over the molecule's spectra) "
              "times b, each molecule with its cross-fitted a, lambda and b (`fit_tier1.json`); the cosines from the tier's cosine cache. The "
              "difference is paired by molecule, its interval 2,000 bootstrap resamples of the set's molecules.", "",
              table(rows, ["set", "reading", "molecules", "tier 0 MRR@25", "tier 1 MRR@25 [95 % interval]", "tier 1 − tier 0 [95 % interval]",
                           "hit@1", "hit@25"]), ""]
    L += ["## The class share q, library off", "",
          table([[SETS[s], *[f"{v['readings'][r][f'mrr@{CUT}']:.3f}" for r in ("nolib_q15", "nolib", "nolib_q50") if r in v["readings"]]] for s, v in sets.items()],
                ["set", "MRR@25 at q = 0.15", "1/3", "0.50"]), "", "Each q with its own weights, fitted (and cross-fitted) at that q.", ""]
    L += ["## By the answer's PubMed records, and re-weighted to COCONUT's structures without a library spectrum", "",
          f"Re-weighted: each set's molecules weighted so that the answers' PubMed strata have the shares of `{MIX}` "
          "(`documentation_mix.json`), the share of answers among the candidates kept; `n_eff` is the effective number of molecules.", ""]
    for r in ("nolib", "hide_answer", "hide_queries"):
        rows = []
        for s, v in sets.items():
            x = v["readings"][r]
            rw = x[f"reweighted_to_{MIX}"]
            rows.append([SETS[s], *[f"{x['by_answer_pmid_stratum'][k]['molecules']:,}: {x['by_answer_pmid_stratum'][k][f'mrr@{CUT}']:.3f}"
                                    if x["by_answer_pmid_stratum"][k]["molecules"] else "–" for k in STRATA],
                         "not estimable" if "not_estimable" in rw else f"{rw[f'mrr@{CUT}']:.3f} (hit@1 {pct(rw['hit@1'])}, hit@25 {pct(rw['hit@25'])}; n_eff {rw['effective_molecules']:.0f})"])
        L += [f"### {READINGS[r]}", "", table(rows, ["set", *[f"PubMed {k}: molecules: MRR@25" for k in STRATA], "re-weighted MRR@25"]), ""]
    L += ["## By ion mode", "", "MRR@25 by the modes of the molecule's query spectra (molecules).", ""]
    rows = []
    for s, v in sets.items():
        for r in ("nolib", "hide_answer", "hide_queries"):
            b = v["readings"][r]["by_ion_mode"]
            rows.append([SETS[s], READINGS[r], *[f"{b[m][f'mrr@{CUT}']:.3f} ({b[m]['molecules']:,})" if m in b else "–" for m in ("positive only", "negative only", "both")]])
    L += [table(rows, ["set", "reading", "positive only", "negative only", "both"]), ""]
    L += ["## The runs", "", table([[t, n, f"{x['q']:.3f}", "yes" if x["reference"] else "no", "none" if isinstance(x["hide"], str) else f"{x['hide']['rows']:,} rows",
                                     f"{x['counts']['candidates']:,}", f"{(x['counts']['library'] or {}).get('cosines_computed', 0):,}",
                                     f"{x['counts']['candidates_promoted']:,}", f"{x['timing_s']['total']}"]
                                    for t, rr in runs.items() for n, x in rr.items()],
                                   ["tier", "run", "q", "library", "hide file", "candidates", "cosines", "promoted", "seconds"]), ""]
    if fit is not None:
        L += ["## The weights (`fit.json`)", "",
              f"Fitted on {fit['shipped']['molecules']:,} molecules ({', '.join(f'{k} {v:,}' for k, v in fit['shipped']['by_tier'].items())}: "
              "tier 2 and tier 1's GNPS uploads in a database whose answer is among their candidates), weighted to "
              f"`{MIX}`; {fit['folds']} cross-fitting folds.", "",
              table([[f"{b['q']:.3f}", f"{b['all']['a']:.3f}", f"{b['all']['lambda']:.4f}", f"{b['spread_between_folds']['a']['min']:.3f} to {b['spread_between_folds']['a']['max']:.3f}",
                      f"{b['spread_between_folds']['a']['sd']:.3f}", f"{b['spread_between_folds']['lambda']['min']:.4f} to {b['spread_between_folds']['lambda']['max']:.4f}",
                      f"{b['spread_between_folds']['lambda']['sd']:.4f}"] for b in fit["by_q"].values()],
                    ["q", "a (all)", "lambda (all)", "a over the folds", "sd", "lambda over the folds", "sd"]), ""]
    text = "\n".join(L)
    (out / "recall.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("prepare", "stages", "read", "all"))
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--reference", default=str(REFERENCE_DIR))
    ap.add_argument("--runs", default=",".join(RUNS), help="the readings to run or read (default: all of them)")
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    runs = tuple(a.runs.split(","))
    if a.what in ("prepare", "all"):
        prepare(a.tier, a.reference)
    if a.what in ("stages", "all"):
        timing = stages(a.tier, a.reference, runs)
        path = dev_dir(a.tier) / "stages.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **timing}, indent=1) + "\n")
    if a.what in ("read", "all"):
        read(a.tier, a.out, a.reference, runs)
        render(a.out)


if __name__ == "__main__":
    main()
