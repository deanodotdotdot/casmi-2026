"""Priors on the candidate's structure and documentation, read on top of the default set of weights
(ranker-glacier-fragments-analogues) by re-ranking the default's own ranked lists: the experiment of
pipeline/results/isomer_rank/structure_prior.md.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py prepare [--runs DIR] [--processes 5]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py develop     # the development folds
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_prior.py external --variant NAME   # once

What it reads: the default set's library-off runs of the evaluation datasets (`--runs`, default the reading of branch
pubchem-only-share, whose runs hold the default set as it is today), each molecule's kept list of 100 with its score;
formula-only's runs with the twins hidden for the library hits (the board-like condition, assembled as
pipeline_readings.py assembles it); the isomer stage's candidates for each candidate's class flags and n_taxa (the
organism prior's class sums run over every candidate of the molecule, as the stage's); the answers and strata of the
evaluation build.

**The harness re-ranks inside the default's kept 100 only.** A new term moves the candidates of the kept list among
themselves; it cannot bring in a candidate the default placed after 100, and it does not re-shortlist (GLACIER's,
the fragment and the analogue terms stay on the candidates that had them, beyond-shortlist rows keep none). With
every new weight 0 it gives the default's places exactly (checked by `prepare` and `develop`).

The fit: the conditional log-likelihood of the answer among its molecule's kept candidates (softmax), the default's
score a fixed offset, an L2 penalty of 1e-4 as pipeline/isomer_rank/fit.py's, the library off; the development
molecules of folds 0 to 4 that the ranker never saw (Enveda natural products, TIMS Bench plant standards, Public natural
products), each held-out fold read with weights fitted on the other four. With `mix` the molecules are weighted so
that their answers' PubMed-record strata (0, 1-9, 10-99, 100+) have CASMI 2022 transfer's composition.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402

RUNS = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
READING = ROOT / "pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv"
OUT = ROOT / "build/structure_prior"
VIEW = "up_to_3_spectra"
D = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXT = ("casmi2022_transfer", "casmi2017")
FOLDS = ("0", "1", "2", "3", "4")
ORG_W = (0.25, 0.5, 1.0)  # the organism exponents tabled (1: the organism prior as recorded)
CUT = 25
BOOT = 2000
L2 = 1e-4


def strata() -> pd.DataFrame:
    d = pd.read_csv(READING, low_memory=False)
    d = d[d.view == VIEW].set_index("case_id")
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["noref"] = d.n_target_references_surviving.fillna(0) == 0
    d["pubchem_only"] = d.pubchem_only.fillna(False).astype(bool)
    d["fold"] = d.fold.astype(str)
    return d


# ---------------------------------------------------------------------------------------------------------- prepare

def prepare_one(ds: str, runs: Path, st: pd.DataFrame, processes: int, log=print) -> pd.DataFrame:
    from pipeline.isomer_rank import structure_prior as SP
    d = runs / ds / VIEW
    mols = st[st.dataset == ds]
    if ds == "public_natural_products":  # the development reading: the molecules the ranker never saw
        mols = mols[~mols.trained_on]
    if ds == GUARD:  # the guard: never seen, folds 0 to 4
        mols = guard_mols(st)
    keep = set(mols.index)
    r = pq.read_table(d / f"isomer_rank_{D}_nolib" / "ranked.parquet",
                      columns=["molecule_id", "rank", "key", "smiles", "formula_rank", "score", "prior", "simulated"]).to_pandas()
    r = r[r.molecule_id.isin(keep)].reset_index(drop=True)
    r["shortlisted"] = r.simulated.notna()  # GLACIER's term is written on the shortlisted rows only (ranked/v4)
    r = r.drop(columns="simulated")
    tw = pq.read_table(d / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    tw = tw[tw.promoted & tw.molecule_id.isin(keep)]
    flags = ["n_taxa", *S.ANNOTATION_FLAGS]
    t = pq.read_table(d / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", *flags],
                      filters=pc.field("molecule_id").isin(list(keep))).to_pandas()
    t = t.drop_duplicates(["molecule_id", "key"])  # the stage keeps the first of a repeated key
    t["annotated"] = S.annotated({f: t[f].fillna(False).to_numpy(bool) for f in S.ANNOTATION_FLAGS})
    t["ltaxa"] = np.log1p(np.maximum(t.n_taxa.fillna(0).to_numpy(np.float64), 0))
    # the organism prior's class sums over every candidate of the molecule (the stage's class term), per exponent
    sums = {"n": t.groupby(["molecule_id", "annotated"]).size()}
    for w in ORG_W:
        sums[w] = t.assign(x=np.exp(w * t.ltaxa)).groupby(["molecule_id", "annotated"]).x.sum()
    r = r.merge(t[["molecule_id", "key", "annotated", "ltaxa"]], on=["molecule_id", "key"], how="left", validate="one_to_one")
    if r.annotated.isna().any():
        raise RuntimeError(f"{ds}: {int(r.annotated.isna().sum())} ranked rows without a candidate row")
    r["annotated"] = r.annotated.astype(bool)
    idx = pd.MultiIndex.from_arrays([r.molecule_id, r.annotated])
    n_k = sums["n"].reindex(idx).to_numpy(np.float64)
    r["cls"] = np.where(r.annotated, np.log(1 - S.Q), np.log(S.Q)) - np.log(n_k)  # the class term, divided equally (the default's)
    for w in ORG_W:
        r[f"org_{w:g}"] = w * r.ltaxa - np.log(sums[w].reindex(idx).to_numpy()) + np.log(n_k)  # the spread's class term minus the equal one
    # the check that the class term is the stage's: the prior minus lambda * pop is the equal class term
    r["promoted"] = pd.MultiIndex.from_arrays([r.molecule_id, r.key]).isin(pd.MultiIndex.from_arrays([tw.molecule_id, tw.key]))
    tw_first = {m: g.sort_values("rank").key.tolist() for m, g in tw.groupby("molecule_id")}
    r["promoted_order"] = [tw_first.get(m, []).index(k) if k in tw_first.get(m, []) else -1 for m, k in zip(r.molecule_id, r.key)]
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    r["is_answer"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
    t0 = time.time()
    v = SP.columns(r.smiles.tolist(), processes)
    r["np"], r["sa"] = v[:, 0], v[:, 1]
    log(f"{ds}: {r.molecule_id.nunique()} molecules, {len(r):,} kept rows, {r.smiles.nunique():,} SMILES scored in {time.time() - t0:.1f} s, "
        f"{int(np.isnan(v).any(1).sum())} without a value")
    # the twins' library hits the kept list lacks (placed after 100 by the score): rows of their own, first by the rule
    have = set(zip(r.molecule_id, r.key))
    extra = [(m, k, i) for m, ks in tw_first.items() for i, k in enumerate(ks) if (m, k) not in have]
    if extra:
        x = pd.DataFrame(extra, columns=["molecule_id", "key", "promoted_order"])
        x = x.assign(rank=10_000, formula_rank=10_000, score=-np.inf, prior=np.nan, annotated=True, ltaxa=0.0, promoted=True, shortlisted=False, cls=0.0,
                     is_answer=[k in acc.get(m, ()) for m, k in zip(x.molecule_id, x.key)], np=np.nan, sa=np.nan,
                     **{f"org_{w:g}": 0.0 for w in ORG_W})
        r = pd.concat([r, x], ignore_index=True)
    r.attrs["promoted_missing"] = len(extra)
    return r


def prepare(a) -> None:
    st = strata()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    for ds in a.datasets:
        r = prepare_one(ds, Path(a.runs), st, a.processes)
        r.to_parquet(OUT / f"{ds}.parquet")
        rec[ds] = {"molecules": int(r.molecule_id.nunique()), "rows": int(len(r)), "promoted_missing": r.attrs["promoted_missing"]}
    old = json.loads((OUT / "prepare.json").read_text())["datasets"] if (OUT / "prepare.json").exists() else {}
    (OUT / "prepare.json").write_text(json.dumps({"runs": str(a.runs), "datasets": {**old, **rec}}, indent=1))


# ------------------------------------------------------------------------------------------------ the order and read

def load(ds: str) -> pd.DataFrame:
    r = pd.read_parquet(OUT / f"{ds}.parquet")
    r["pub"] = (~r.annotated).astype(np.float64)
    for c in ("np", "sa"):  # a SMILES without a value: the molecule's mean, so that it is neutral
        r[c] = r[c].fillna(r.groupby("molecule_id")[c].transform("mean")).fillna(0.0)
    return r


SCOPE = {"kept": "every row of the kept 100 (the reading of the choice)", "shortlist": "the shortlisted rows of the kept 100 only, as the stage's scorer np"}


def features(r: pd.DataFrame, names, scope: str = "kept") -> np.ndarray:
    if scope == "shortlist":
        return features(r, names) * r.shortlisted.to_numpy(bool)[:, None]
    cols = []
    for n in names:
        if n == "np":
            cols.append(r.np.to_numpy())
        elif n == "sa":
            cols.append(r.sa.to_numpy())
        elif n == "np_pub":
            cols.append(r.np.to_numpy() * r.pub.to_numpy())
        elif n == "sa_pub":
            cols.append(r.sa.to_numpy() * r.pub.to_numpy())
        elif n == "lt":  # the organism exponent fitted as a weight on log1p(n_taxa) is not the spread; not used
            raise ValueError(n)
        else:
            raise ValueError(n)
    return np.stack(cols, 1) if cols else np.zeros((len(r), 0))


def places(r: pd.DataFrame, new_score: np.ndarray) -> pd.Series:
    """The board-like place of the first accepted answer per molecule: the twins' library hits first (formula-only's
    promoted order), then the kept list by the new score, ties to the formula's rank and the default's place."""
    r = r.assign(ns=new_score)
    r = r.sort_values(["molecule_id", "promoted", "promoted_order", "ns", "formula_rank", "rank"], ascending=[True, False, True, False, True, True])
    r["place"] = r.groupby("molecule_id").cumcount() + 1
    return r[r.is_answer].groupby("molecule_id").place.min()


def promoted_missing() -> dict:
    p = OUT / "prepare.json"
    return {ds: v["promoted_missing"] for ds, v in json.loads(p.read_text())["datasets"].items()} if p.exists() else {}


def rr(place: pd.Series, mols: pd.DataFrame) -> pd.Series:
    p = place.reindex(mols.index)
    return (1 / p.where(p <= CUT)).fillna(0.0).where(mols.reachable, 0.0)


def mean_ci(x, rng) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    b = rng.choice(x, (BOOT, len(x))).mean(1)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "lo": round(float(np.quantile(b, 0.025)), 4), "hi": round(float(np.quantile(b, 0.975)), 4),
            "up": int((x > 1e-12).sum()), "down": int((x < -1e-12).sum())}


# --------------------------------------------------------------------------------------------------------------- fit

def fit(rows: pd.DataFrame, names, offset: np.ndarray, weight: pd.Series | None = None) -> np.ndarray:
    """The weights of `names` by the weighted conditional log-likelihood of the answer among each molecule's kept
    candidates, the offset fixed, L2 1e-4. Molecules without the answer in the kept list take no part."""
    kept = np.isfinite(offset)  # the kept list (a library hit added after it for the twins' order has no score)
    rows, offset = rows[kept], offset[kept]
    has = rows.groupby("molecule_id").is_answer.transform("any").to_numpy()
    rows, offset = rows[has], offset[has]
    if not names:
        return np.zeros(0)
    X = features(rows, names)
    mol = pd.factorize(rows.molecule_id)[0]
    m = mol.max() + 1
    ans = rows.is_answer.to_numpy()
    w_m = np.ones(m) if weight is None else weight.reindex(pd.unique(rows.molecule_id)).fillna(0).to_numpy(np.float64)
    w_m = w_m / w_m.mean()

    def f(beta):
        s = offset + X @ beta
        mx = np.full(m, -np.inf)
        np.maximum.at(mx, mol, s)
        e = np.exp(s - mx[mol])
        z = np.bincount(mol, e, m)
        za = np.bincount(mol, e * ans, m)
        ll = np.log(za) - np.log(z)
        p = e / z[mol]
        pa = np.where(ans, e / za[mol], 0.0)
        g = -((pa - p)[:, None] * X * w_m[mol][:, None]).sum(0) / m + 2 * L2 * beta
        return -(w_m * ll).sum() / m + L2 * beta @ beta, g

    res = minimize(f, np.zeros(len(names)), jac=True, method="L-BFGS-B")
    return res.x


VARIANTS = {  # name: (structure terms, organism exponent)
    "default": ((), 0.0),
    "a_np": (("np",), 0.0),
    "b_sa": (("sa",), 0.0),
    "c_np_sa": (("np", "sa"), 0.0),
    "d_pub_np_sa": (("np_pub", "sa_pub"), 0.0),
    "e_organism": ((), 1.0),
    "f_organism_np": (("np",), 1.0),
    "f_organism_np_sa": (("np", "sa"), 1.0),
    "f_organism_pub_np_sa": (("np_pub", "sa_pub"), 1.0),
    "g_organism_0.5": ((), 0.5),
    "g_organism_0.5_np_sa": (("np", "sa"), 0.5),
}


def offset(r: pd.DataFrame, w_org: float) -> np.ndarray:
    return r.score.to_numpy() + (r[f"org_{w_org:g}"].to_numpy() if w_org else 0.0)


def mix_weights(st: pd.DataFrame, mols) -> pd.Series:
    """Per molecule: CASMI 2022 transfer's share of the answer's PubMed-record stratum over the fit molecules' share."""
    target = st[st.dataset == "casmi2022_transfer"].pm.value_counts(normalize=True)
    s = st.loc[list(mols)]
    have = s.pm.value_counts(normalize=True)
    return (s.pm.map(target) / s.pm.map(have)).fillna(0.0)


def dev_rows(st) -> dict:
    out = {}
    for ds in DEV:
        r = load(ds)
        ms = st[(st.dataset == ds) & st.fold.isin(FOLDS) & ~st.trained_on]
        out[ds] = (r[r.molecule_id.isin(ms.index)].reset_index(drop=True), ms)
    return out


def develop(a) -> None:
    st = strata()
    rng = np.random.default_rng(0)
    data = dev_rows(st)
    pooled = pd.concat([r for r, _ in data.values()], ignore_index=True)
    pooled_mols = pd.concat([m for _, m in data.values()])
    # the check: every new weight 0 gives the default's board-like places
    for ds, (r, ms) in data.items():
        got = rr(places(r, r.score.to_numpy()), ms)
        want = (1 / ms[f"place_{D}_twins"].where(ms[f"place_{D}_twins"] <= CUT)).fillna(0.0).where(ms.reachable, 0.0)
        bad = int((np.abs(got - want) > 1e-12).sum())
        print(f"{ds}: {len(ms)} molecules, the default reproduced: board-like MRR@25 {got.mean():.4f} against the reading's {want.mean():.4f}, {bad} differ")
        if bad:
            raise SystemExit("the harness does not reproduce the default")
    mixw = mix_weights(st, pooled_mols.index)
    print("the fit molecules' PubMed strata:", pooled_mols.pm.value_counts(normalize=True).round(3).to_dict(),
          "; CASMI 2022 transfer's:", st[st.dataset == "casmi2022_transfer"].pm.value_counts(normalize=True).round(3).to_dict())
    rec = {"variants": {}, "fits": {}}
    per_mol = {}
    for name, (terms, w_org) in VARIANTS.items():
        for weighting in ("flat", "mix"):
            if name == "default" and weighting == "mix":
                continue
            wt = mixw if weighting == "mix" else None
            off_all = offset(pooled, w_org)
            full = fit(pooled, terms, off_all, wt)
            folds = {}
            new = {}
            for k in FOLDS:
                trn = pooled.molecule_id.map(pooled_mols.fold).ne(k).to_numpy()
                beta = fit(pooled[trn], terms, off_all[trn], wt)
                folds[k] = [round(float(b), 4) for b in beta]
                for ds, (r, ms) in data.items():
                    sel = r.molecule_id.map(ms.fold).eq(k).to_numpy()
                    rk = r[sel]
                    s = offset(rk, w_org) + (features(rk, terms) @ beta if terms else 0.0)
                    new.setdefault(ds, []).append(places(rk, s))
            key = f"{name}/{weighting}"
            rec["fits"][key] = {"terms": list(terms), "organism": w_org, "all_folds": [round(float(b), 4) for b in full], "by_held_out_fold": folds}
            rec["variants"][key] = {}
            line = []
            for ds, (r, ms) in data.items():
                base = rr(places(r, r.score.to_numpy()), ms)
                got = rr(pd.concat(new[ds]), ms)
                rec["variants"][key][ds] = {"default": round(float(base.mean()), 4), "variant": round(float(got.mean()), 4), "difference": mean_ci(got - base, rng)}
                c = rec["variants"][key][ds]["difference"]
                line.append(f"{ds[:6]} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['up']}/{c['down']})")
            pooled_base = pd.concat([rr(places(r, r.score.to_numpy()), ms) for r, ms in data.values()])
            pooled_new = pd.concat([rr(pd.concat(new[ds]), data[ds][1]) for ds in data])
            c = mean_ci(pooled_new - pooled_base, rng)
            rec["variants"][key]["pooled"] = {"difference": c}
            diff = pooled_new - pooled_base
            per_mol[key] = diff
            rec["variants"][key]["pooled_by_pubmed_records"] = {pm: mean_ci(diff[pooled_mols.pm.reindex(diff.index) == pm], rng) for pm in ("0", "1-9", "10-99", "100+")}
            w_mix = mixw.reindex(diff.index).fillna(0).to_numpy()
            rec["variants"][key]["pooled_weighted_to_the_mix"] = round(float((diff.to_numpy() * w_mix).sum() / w_mix.sum()), 4)
            print(f"{key:28s} w={rec['fits'][key]['all_folds']}  " + "  ".join(line) + f"  pooled {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]", flush=True)
    (OUT / "develop.json").write_text(json.dumps(rec, indent=1))
    pd.DataFrame(per_mol).join(pooled_mols[["dataset", "pm", "pubchem_only", "fold"]]).to_parquet(OUT / "develop_per_molecule.parquet")
    print("by the answer's PubMed records (pooled; 0, 1-9, 10-99, 100+) and the pooled gain weighted to CASMI 2022 transfer's mix:")
    for key, v in rec["variants"].items():
        b = v["pooled_by_pubmed_records"]
        print(f"  {key:28s} " + "  ".join(f"{pm} {b[pm]['mean']:+.4f} [{b[pm]['lo']:+.4f}, {b[pm]['hi']:+.4f}] n={b[pm]['n']}" for pm in b)
              + f"  mix-weighted {v['pooled_weighted_to_the_mix']:+.4f}")


# ---------------------------------------------------------------------------------------------- the external check

def external(a) -> None:
    st = strata()
    rng = np.random.default_rng(0)
    terms, w_org = VARIANTS[a.variant]
    data = dev_rows(st)
    pooled = pd.concat([r for r, _ in data.values()], ignore_index=True)
    pooled_mols = pd.concat([m for _, m in data.values()])
    wt = mix_weights(st, pooled_mols.index) if a.weighting == "mix" else None
    beta = fit(pooled, terms, offset(pooled, w_org), wt)
    print(f"{a.variant}/{a.weighting}: weights {dict(zip(terms, np.round(beta, 4)))}, organism exponent {w_org}")
    out = {"variant": a.variant, "weighting": a.weighting, "scope": a.scope, "terms": list(terms), "weights": [float(b) for b in beta], "organism": w_org, "rows": {}}
    for ds in EXT:
        r = load(ds)
        ms = st[st.dataset == ds]
        base_p = places(r, r.score.to_numpy())
        base = rr(base_p, ms)
        want = (1 / ms[f"place_{D}_twins"].where(ms[f"place_{D}_twins"] <= CUT)).fillna(0.0).where(ms.reachable, 0.0)
        bad = int((np.abs(base - want) > 1e-12).sum())
        print(f"{ds}: the default reproduced, {bad} of {len(ms)} differ ({base.mean():.4f} against {want.mean():.4f})")
        if bad:
            raise SystemExit("the harness does not reproduce the default")
        if a.form == "share_two":  # the class-share form with develop2's two weights (every development fold)
            w2 = json.loads((OUT / "develop2.json").read_text())["weights_all_folds"]
            s = r.score.to_numpy() + share_delta(r, Norm(ds), w2["w_annotated"], w2["w_pubchem_only"])
            out["weights_share_two"] = {"w_annotated": w2["w_annotated"], "w_pubchem_only": w2["w_pubchem_only"]}
        else:
            s = offset(r, w_org) + (features(r, terms, a.scope) @ beta if terms else 0.0)
        new_p = places(r, s)
        got = rr(new_p, ms)
        hit = lambda p: ((p.reindex(ms.index) <= CUT) & ms.reachable).astype(float)  # noqa: E731 (board-like hit@25)
        base_hit, new_hit = hit(base_p), hit(new_p)
        in_short = answers_in_shortlist(ds).reindex(ms.index).fillna(False)
        stratum = ~ms.trained_on & ms.reachable & ms.noref
        rows = {"whole dataset": ms.index == ms.index, "never seen, no reference left (stratum)": stratum,
                "key row: stratum, annotated answer": stratum & ~ms.pubchem_only, "stratum, PubChem-only answer": stratum & ms.pubchem_only}
        out["rows"][ds] = {}
        for label, sel in rows.items():
            sel = np.asarray(sel, bool)
            c = mean_ci((got - base)[sel], rng)
            h = mean_ci((new_hit - base_hit)[sel], rng)
            out["rows"][ds][label] = {"default": round(float(base[sel].mean()), 4), "variant": round(float(got[sel].mean()), 4), "difference": c,
                                      "hit@25": {"default": round(float(base_hit[sel].mean()), 4), "variant": round(float(new_hit[sel].mean()), 4), "difference": h},
                                      "answer_in_the_shortlist": round(float(in_short[sel].mean()), 4)}
            print(f"  {label:44s} n={c['n']:4d}  {base[sel].mean():.4f} -> {got[sel].mean():.4f}  {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['up']} up, {c['down']} down)"
                  f"  hit@25 {base_hit[sel].mean():.3f} -> {new_hit[sel].mean():.3f}  in the shortlist {in_short[sel].mean():.3f}")
    tag = a.tag or f"{a.variant}_{a.weighting}{'' if a.scope == 'kept' else '_' + a.scope}"
    (OUT / f"external_{tag}.json").write_text(json.dumps(out, indent=1))


CHOSEN = "a_np/mix"  # chosen on the development folds before the external check (the page says by which rule)
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "pooled"}
LABELS = {"a_np": "(a) w_np · NP-likeness", "b_sa": "(b) w_sa · SA score", "c_np_sa": "(c) both", "d_pub_np_sa": "(d) both, PubChem-only class only",
          "e_organism": "(e) the organism prior as recorded (exponent 1)", "f_organism_np": "(f) organism + (a)", "f_organism_np_sa": "(f) organism + (c)",
          "f_organism_pub_np_sa": "(f) organism + (d)", "g_organism_0.5": "organism, exponent 0.5", "g_organism_0.5_np_sa": "organism 0.5 + (c)"}


def cell(c: dict) -> str:
    return f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['up']} up, {c['down']} down)"


def tables() -> str:
    """The development tables of the page, from develop.json."""
    rec = json.loads((OUT / "develop.json").read_text())
    L = ["| variant | weighting | weights (all folds) | " + " | ".join(NAMES.values()) + " | weighted to CASMI 2022's mix |", "|---|---|---|" + "---|" * (len(NAMES) + 1)]
    for key, v in rec["variants"].items():
        name, weighting = key.split("/")
        if name == "default":
            continue
        f = rec["fits"][key]
        w = ", ".join(f"{t} {b:+.3f}" for t, b in zip(f["terms"], f["all_folds"])) or "none fitted"
        L.append(f"| {LABELS.get(name, name)} | {weighting} | {w} | " + " | ".join(cell(v[ds]["difference"]) for ds in NAMES) + f" | {v['pooled_weighted_to_the_mix']:+.4f} |")
    L += ["", "By the answer's PubMed records (pooled development molecules, the variant's own weighting):", "",
          "| variant | weighting | 0 | 1-9 | 10-99 | 100+ |", "|---|---|---|---|---|---|"]
    for key, v in rec["variants"].items():
        name, weighting = key.split("/")
        if name == "default":
            continue
        b = v["pooled_by_pubmed_records"]
        L.append(f"| {LABELS.get(name, name)} | {weighting} | " + " | ".join(f"{b[pm]['mean']:+.4f} [{b[pm]['lo']:+.4f}, {b[pm]['hi']:+.4f}] (n {b[pm]['n']})" for pm in b) + " |")
    return "\n".join(L)


def external_table(f: Path) -> str:
    e = json.loads(f.read_text())
    L = [f"Variant `{e['variant']}/{e['weighting']}`: weights {dict(zip(e['terms'], [round(w, 4) for w in e['weights']]))}, organism exponent {e['organism']}.", "",
         "| dataset | row | molecules | default | variant | paired difference [95 %] |", "|---|---|---:|---:|---:|---|"]
    for ds, rows in e["rows"].items():
        for label, v in rows.items():
            L.append(f"| {ds} | {label} | {v['difference']['n']} | {v['default']:.4f} | {v['variant']:.4f} | {cell(v['difference'])} |")
    return "\n".join(L)


def page(a) -> None:
    print(tables())
    for f in sorted(OUT.glob("external_*.json")):
        print()
        print(external_table(f))


GUARD = "gnps_timstof_stress"  # the development guard for PubChem-only answers: never seen, folds 0 to 4; read, never fitted


def guard_mols(st: pd.DataFrame) -> pd.DataFrame:
    return st[(st.dataset == GUARD) & st.fold.isin(FOLDS) & ~st.trained_on]


def np_all(a) -> None:
    """NP-likeness of every candidate (the stage keeps the first of a repeated key) of the molecules read: the
    development molecules, the guard's and the external datasets', with each candidate's class; one file per dataset."""
    from pipeline.isomer_rank import structure_prior as SP
    st = strata()
    (OUT / "np_all").mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        f = OUT / "np_all" / f"{ds}.parquet"
        if f.exists():
            continue
        if ds in DEV:
            keep = st[(st.dataset == ds) & st.fold.isin(FOLDS) & ~st.trained_on].index
        elif ds == GUARD:
            keep = guard_mols(st).index
        else:
            keep = st[st.dataset == ds].index
        t0 = time.time()
        t = pq.read_table(Path(a.runs) / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "smiles", *S.ANNOTATION_FLAGS],
                          filters=pc.field("molecule_id").isin(list(keep))).to_pandas()
        t = t.drop_duplicates(["molecule_id", "key"])
        t["annotated"] = S.annotated({c: t[c].fillna(False).to_numpy(bool) for c in S.ANNOTATION_FLAGS})
        t["weight"] = 1.0
        if a.sample:  # up to `sample` candidates of each molecule's class, each standing for its share of the class (the guard only)
            n = t.groupby(["molecule_id", "annotated"]).key.transform("size")
            u = np.random.default_rng(0).random(len(t))
            rank = pd.Series(u).groupby([t.molecule_id.to_numpy(), t.annotated.to_numpy()]).rank(method="first").to_numpy()
            t = t[rank <= a.sample].copy()
            t["weight"] = (n[rank <= a.sample] / np.minimum(n[rank <= a.sample], a.sample)).to_numpy()
        v = SP.columns(t.smiles.tolist(), a.processes, sa=False)[:, 0]
        out = pd.DataFrame({"molecule_id": t.molecule_id.to_numpy(), "key": t.key.to_numpy(), "annotated": t.annotated.to_numpy(), "np": v,
                            "weight": t.weight.to_numpy()})
        out.to_parquet(f.with_suffix(".tmp"))
        f.with_suffix(".tmp").rename(f)  # whole or not at all
        print(f"{ds}: {out.molecule_id.nunique()} molecules, {len(out):,} candidates, {t.smiles.nunique():,} SMILES, {int(np.isnan(v).sum())} without a value, "
              f"{time.time() - t0:.0f} s", flush=True)
        del t, out


# ------------------------------------------------------------------- the follow-up: the class-share form (17 November)

class Norm:
    """Every candidate's NP-likeness of a dataset's molecules (np_all), coded by (molecule, class): the class-share
    form's normaliser, log of the sum over the molecule's candidates of the class of exp(w_class * NP)."""

    def __init__(self, ds: str):
        a = pd.read_parquet(OUT / "np_all" / f"{ds}.parquet")
        a["np"] = a.np.fillna(a.groupby("molecule_id").np.transform("mean")).fillna(0.0)
        self.codes, uniq = pd.factorize(pd.MultiIndex.from_arrays([a.molecule_id, a.annotated]))
        self.index = uniq
        self.ann = a.annotated.to_numpy(bool)
        self.np = a.np.to_numpy(np.float64)
        self.w = a.weight.to_numpy(np.float64) if "weight" in a else np.ones(len(a))  # a sampled candidate stands for its share of the class
        self.n = np.bincount(self.codes, self.w)
        self.table = a

    def log_mean_exp(self, w_ann: float, w_pub: float, select=None) -> pd.Series:
        """(molecule, class) -> log(sum of exp(w * NP) / n): the class term's change for a candidate is w * NP(c) minus it."""
        x = np.where(self.ann, w_ann, w_pub) * self.np
        k = len(self.n)
        mx = np.full(k, -np.inf)
        np.maximum.at(mx, self.codes, x)
        e = np.bincount(self.codes, self.w * np.exp(x - mx[self.codes]), k)
        return pd.Series(mx + np.log(e) - np.log(self.n), index=self.index)


def with_cls(r: pd.DataFrame, norm: Norm) -> pd.DataFrame:
    """The kept rows with the default's class term (the share divided equally over every candidate of the class)."""
    n = pd.Series(norm.n, index=norm.index).reindex(pd.MultiIndex.from_arrays([r.molecule_id, r.annotated])).to_numpy(np.float64)
    return r.assign(cls=np.where(r.annotated, np.log(1 - S.Q), np.log(S.Q)) - np.log(np.nan_to_num(n, nan=1.0)))


def share_delta(r: pd.DataFrame, norm: Norm, w_ann: float, w_pub: float) -> np.ndarray:
    """The class-share form's change of each kept row's prior: w_class * NP(c) - log(mean over its class of exp(w_class * NP))."""
    lme = norm.log_mean_exp(w_ann, w_pub)
    idx = pd.MultiIndex.from_arrays([r.molecule_id, r.annotated])
    c = lme.reindex(idx).to_numpy()
    d = np.where(r.annotated, w_ann, w_pub) * r.np.to_numpy() - c
    return np.where(np.isfinite(r.score.to_numpy()), np.nan_to_num(d), 0.0)


def fit1(rows: pd.DataFrame, offset: np.ndarray, x: np.ndarray, weight=None) -> float:
    """One weight on x by the conditional log-likelihood of the answer among the rows of its molecule (fit()'s
    objective), the offset fixed."""
    r = rows.assign(np=x)
    return float(fit(r, ("np",), offset, weight)[0])


def fit_share_one(rows: pd.DataFrame, norm: Norm, weight=None) -> float:
    """The class-share form with one weight for both classes, by the conditional log-likelihood over the kept list."""
    from scipy.optimize import minimize_scalar
    kept = np.isfinite(rows.score.to_numpy())
    r = rows[kept]
    r = r[r.groupby("molecule_id").is_answer.transform("any")]
    mol = pd.factorize(r.molecule_id)[0]
    m = mol.max() + 1
    ans = r.is_answer.to_numpy()
    w_m = np.ones(m) if weight is None else weight.reindex(pd.unique(r.molecule_id)).fillna(0).to_numpy(np.float64)
    w_m = w_m / w_m.mean()

    def nll(w):
        s = r.score.to_numpy() + share_delta(r, norm, w, w)
        mx = np.full(m, -np.inf)
        np.maximum.at(mx, mol, s)
        e = np.exp(s - mx[mol])
        ll = np.log(np.bincount(mol, e * ans, m)) - np.log(np.bincount(mol, e, m))
        return -(w_m * ll).sum() / m + L2 * w * w

    return float(minimize_scalar(nll, bounds=(-2.0, 4.0), method="bounded").x)


def pub_rows(r: pd.DataFrame) -> pd.DataFrame:
    """Step 1's comparisons: each answer row with its molecule's PubChem-only kept candidates only."""
    return r[np.isfinite(r.score.to_numpy()) & (r.is_answer | ~r.annotated)]


def pub_rows_all(ds: str, norm: Norm, mols) -> pd.DataFrame:
    """Step 1 without the offset: each answer with every PubChem-only candidate of its molecule (np_all)."""
    a = norm.table[norm.table.molecule_id.isin(list(mols))]
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    a = a.assign(is_answer=[k in acc.get(m, ()) for m, k in zip(a.molecule_id, a.key)], score=0.0)
    return a[a.is_answer | ~a.annotated]


def develop2(a) -> None:
    """The follow-up's development reading: the recorded additive form against the class-share form with one weight
    and with two (w_annotated inside the annotated class; w_pubchem_only on each answer against its molecule's
    PubChem-only candidates), after the shortlist (the kept 100 re-ranked), cross-fitted by fold, the mix weighting;
    then the guard (GNPS timsTOF stress, never seen, folds 0 to 4) with the weights fitted on every development fold."""
    st = strata()
    rng = np.random.default_rng(0)
    norms = {ds: Norm(ds) for ds in DEV}
    data = {ds: (with_cls(r, norms[ds]), ms) for ds, (r, ms) in dev_rows(st).items()}
    pooled = pd.concat([r.assign(ds=ds) for ds, (r, _) in data.items()], ignore_index=True)
    pooled_mols = pd.concat([m for _, m in data.values()])
    mixw = mix_weights(st, pooled_mols.index)
    fold_of = pooled.molecule_id.map(pooled_mols.fold)

    def weights_on(sel) -> dict:
        tr = pooled[sel]
        off = tr.score.to_numpy()
        w = {"additive": fit(tr, ("np",), off, mixw)[0]}
        ann = tr[~np.isfinite(off) | tr.annotated | tr.is_answer]  # the annotated class: the answer among its annotated competitors
        w["w_annotated"] = fit1(ann, ann.score.to_numpy(), ann.np.to_numpy(), mixw)
        pr = pub_rows(tr)
        w["w_pubchem_only"] = fit1(pr, (pr.score - pr.cls).to_numpy(), pr.np.to_numpy(), mixw)
        pa = pd.concat([pub_rows_all(ds, norms[ds], tr.molecule_id[tr.ds == ds].unique()) for ds in DEV], ignore_index=True)
        w["w_pubchem_only_no_offset"] = fit1(pa, np.zeros(len(pa)), pa.np.to_numpy(), mixw)
        w["share_one"] = 0.0
        parts = [(tr[tr.ds == ds], norms[ds]) for ds in DEV]
        # one weight for the class-share form: fitted over the pooled kept lists, each dataset's normaliser its own
        from scipy.optimize import minimize_scalar

        def nll(x):
            tot, cnt = 0.0, 0
            for rr_, nm in parts:
                k = rr_[np.isfinite(rr_.score.to_numpy())]
                k = k[k.groupby("molecule_id").is_answer.transform("any")]
                if not len(k):
                    continue
                mol = pd.factorize(k.molecule_id)[0]
                m = mol.max() + 1
                s = k.score.to_numpy() + share_delta(k, nm, x, x)
                mx = np.full(m, -np.inf)
                np.maximum.at(mx, mol, s)
                e = np.exp(s - mx[mol])
                ll = np.log(np.bincount(mol, e * k.is_answer.to_numpy(), m)) - np.log(np.bincount(mol, e, m))
                wm = mixw.reindex(pd.unique(k.molecule_id)).fillna(0).to_numpy()
                tot += (wm * ll).sum()
                cnt += wm.sum()
            return -tot / cnt + L2 * x * x
        w["share_one"] = float(minimize_scalar(nll, bounds=(-2.0, 4.0), method="bounded").x)
        return {k: round(float(v), 4) for k, v in w.items()}

    full = weights_on(np.ones(len(pooled), bool))
    print("weights on every development fold:", full, flush=True)
    by_fold = {k: weights_on((fold_of != k).to_numpy()) for k in FOLDS}
    for k, v in by_fold.items():
        print(f"  fold {k} held out: {v}", flush=True)

    def scores(r, nm, w, form):
        if form == "default":
            return r.score.to_numpy()
        if form == "additive":
            return r.score.to_numpy() + w["additive"] * r.np.to_numpy()
        if form == "share_one":
            return r.score.to_numpy() + share_delta(r, nm, w["share_one"], w["share_one"])
        if form == "share_two":
            return r.score.to_numpy() + share_delta(r, nm, w["w_annotated"], w["w_pubchem_only"])
        if form == "share_two_no_offset":
            return r.score.to_numpy() + share_delta(r, nm, w["w_annotated"], w["w_pubchem_only_no_offset"])
        raise ValueError(form)

    FORMS = ("additive", "share_one", "share_two", "share_two_no_offset")
    rec = {"weights_all_folds": full, "weights_by_held_out_fold": by_fold, "development": {}, "guard": {}}
    for form in FORMS:
        new, base = [], []
        for ds, (r, ms) in data.items():
            parts = []
            for k in FOLDS:
                rk = r[r.molecule_id.map(ms.fold).eq(k).to_numpy()]
                parts.append(places(rk, scores(rk, norms[ds], by_fold[k], form)))
            new.append(rr(pd.concat(parts), ms))
            base.append(rr(places(r, r.score.to_numpy()), ms))
        diff = pd.concat(new) - pd.concat(base)
        wm = mixw.reindex(diff.index).fillna(0).to_numpy()
        out = {"pooled": mean_ci(diff, rng), "weighted_to_the_mix": round(float((diff.to_numpy() * wm).sum() / wm.sum()), 4),
               **{ds: mean_ci(diff[pooled_mols.dataset.reindex(diff.index) == ds], rng) for ds in DEV},
               "by_pubmed_records": {pm: mean_ci(diff[pooled_mols.pm.reindex(diff.index) == pm], rng) for pm in ("0", "1-9", "10-99", "100+")}}
        rec["development"][form] = out
        c = out["pooled"]
        print(f"{form:22s} pooled {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['up']}/{c['down']})  mix-weighted {out['weighted_to_the_mix']:+.4f}  "
              + "  ".join(f"{pm} {v['mean']:+.4f}" for pm, v in out["by_pubmed_records"].items()), flush=True)
    if (OUT / f"{GUARD}.parquet").exists() and (OUT / "np_all" / f"{GUARD}.parquet").exists():
        gn = Norm(GUARD)
        g = with_cls(load(GUARD), gn)
        gm = guard_mols(st)
        base = rr(places(g, g.score.to_numpy()), gm)
        for form in FORMS:
            got = rr(places(g, scores(g, gn, full, form)), gm)
            rec["guard"][form] = {lab: mean_ci((got - base)[sel.to_numpy()], rng) for lab, sel in
                                  (("annotated answers", ~gm.pubchem_only), ("PubChem-only answers", gm.pubchem_only))}
            print(f"guard {form:22s} " + "  ".join(f"{lab} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] n={v['n']}" for lab, v in rec["guard"][form].items()), flush=True)
    (OUT / "develop2.json").write_text(json.dumps(rec, indent=1))


def answers_in_shortlist(ds: str, w_ann: float | None = None, w_pub: float | None = None, runs: Path = RUNS) -> pd.Series:
    """Per molecule: whether an accepted answer is among the default set's shortlist (its first 100 by the ranker's
    score), drawn as the stage draws it (stage.run's reading of the candidates, the cosine cache, score.terms,
    shortlist.rows), and with the class-share form's spread (w_ann, w_pub) in that score when given: the shortlist of a
    set that applies the form before the shortlist. Molecules without every candidate's NP-likeness (np_all) keep the
    equal division."""
    import pyarrow as pa
    from pipeline.isomer_rank import combiner, scorers, shortlist
    from pipeline.isomer_rank import stage as IR
    from pipeline.isomer_rank import structure_prior as SP
    from pipeline.spectra import resolve
    cand = runs / ds / VIEW / "formula_to_isomer"
    spectra = resolve(SPECTRA_RUNS / ds / VIEW / "spectra")
    molecules = sorted(pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
    cfg = combiner.configure(None, molecules, S.Q, log=lambda *x: None)
    t = pq.read_table(cand / "candidates.parquet", columns=IR.CANDIDATE_COLUMNS)
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    keys = t.column("key").combine_chunks().cast(pa.string())
    ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(mol * (int(ki.max()) + 1) + ki, return_index=True)
    rows = np.sort(first)
    mol = mol[rows]
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in IR.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
    keys = np.asarray(keys.take(pa.array(rows)).to_pylist(), object)
    del t
    cos, without, _ = scorers.ranker_cosine(cfg.ranker, cand, spectra, molecules, mol, rows, ki[rows], None, COSINES / ds, 1, 1, lambda *x: None)
    if without.any():
        cfg, cos = combiner.no_cosine_rule(cfg, without, cos, mol)
    ann = S.annotated(col)
    spread = None
    names = np.array(molecules, object)
    if w_ann is not None:
        a = pd.read_parquet(OUT / "np_all" / f"{ds}.parquet")
        v = pd.Series(a.np.to_numpy(), index=pd.MultiIndex.from_arrays([a.molecule_id, a.key])).reindex(pd.MultiIndex.from_arrays([names[mol], keys])).to_numpy()
        have = set(a.molecule_id)
        spread = SP.share_spread(mol, ann, v, w_ann, w_pub)
        spread = np.where(np.isin(names[mol], list(have)), spread, 1.0)
    sw = cfg.shortlist_weights
    s1 = S.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"], sw["a"], sw["lambda"], S.Q, len(molecules), cosine=cos, b=sw["b"],
                 n_taxa=col["n_taxa"], organism=0.0, spread=spread)["score"]
    short = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    hit = {}
    for m, k in zip(names[mol[short]], keys[short]):
        if k in acc.get(m, ()):
            hit[m] = True
    return pd.Series({m: hit.get(m, False) for m in molecules})


def shortlist_share(a) -> None:
    """The share of answers inside the shortlist, the default's and with the class-share form before the shortlist
    (develop2's weights on every development fold), per dataset and class of the answer."""
    st = strata()
    w = json.loads((OUT / "develop2.json").read_text())["weights_all_folds"]
    f = OUT / "shortlist_share.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for ds in a.datasets:
        ms = st[st.dataset == ds]
        if ds in DEV:
            ms = ms[ms.fold.isin(FOLDS) & ~ms.trained_on]
        elif ds in EXT:
            ms = ms[~ms.trained_on & ms.reachable & ms.noref]  # the stratum: the key row and the PubChem-only row
        base = answers_in_shortlist(ds).reindex(ms.index).fillna(False)
        new = answers_in_shortlist(ds, w["w_annotated"], w["w_pubchem_only"]).reindex(ms.index).fillna(False)
        out[ds] = {lab: {"molecules": int(sel.sum()), "default": round(float(base[sel].mean()), 4), "class_share_before_shortlist": round(float(new[sel].mean()), 4)}
                   for lab, sel in (("annotated answers", ~ms.pubchem_only), ("PubChem-only answers", ms.pubchem_only)) if sel.sum()}
        print(ds, json.dumps(out[ds]), flush=True)
    f.write_text(json.dumps(out, indent=1))


def answers_np(a) -> None:
    """The check that needs no rank: NP-likeness of the answers' structures (a property of the answers) on the
    development folds against CASMI 2022 transfer's PubChem-only and annotated answers, beside the development
    molecules' PubChem-only and annotated candidates (every candidate, np_all)."""
    from pipeline.isomer_rank import structure_prior as SP
    st = strata()
    groups = {}
    dev = pd.concat([m for _, m in dev_rows(st).values()])
    for ds in (*DEV, "casmi2022_transfer"):
        ans = catalog.answers(ds).drop_duplicates("case_id").set_index("case_id")
        v = pd.Series(SP.columns(ans.answer_smiles.tolist(), 1)[:, 0], index=ans.index)
        if ds in DEV:
            groups.setdefault("development answers (never seen, folds 0 to 4)", []).append(v.reindex(dev.index[dev.dataset == ds]).dropna())
        else:
            c = st[st.dataset == ds]
            stratum = ~c.trained_on & c.reachable & c.noref
            for lab, sel in (("CASMI 2022 transfer, stratum, PubChem-only answers (201)", stratum & c.pubchem_only),
                             ("CASMI 2022 transfer, stratum, annotated answers (172)", stratum & ~c.pubchem_only),
                             ("CASMI 2022 transfer, every PubChem-only answer", c.pubchem_only)):
                groups[lab] = [v.reindex(c.index[sel]).dropna()]
    for ds in DEV:
        t = pd.read_parquet(OUT / "np_all" / f"{ds}.parquet")
        groups.setdefault("development molecules' PubChem-only candidates", []).append(t.np[~t.annotated])
        groups.setdefault("development molecules' annotated candidates", []).append(t.np[t.annotated])
    out = {}
    for lab, parts in groups.items():
        x = pd.concat(parts).to_numpy()
        out[lab] = {"n": int(len(x)), **{f"q{int(q * 100)}": round(float(np.quantile(x, q)), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                    "share_above_1": round(float((x > 1).mean()), 3)}
        print(f"{lab:62s} " + json.dumps(out[lab]))
    (OUT / "answers_np.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------ the second follow-up: a pseudo-PubChem-only view and the weight grid

CAPTURE = Path("/tmp/claude-1001/-home-dean-mass-spec/aad20408-a4ae-4883-aa43-4fe5c59ed357/scratchpad/loss/runs")  # every candidate's scorer values
# (the manager's loss-decomposition rerun of the default set on the reading's inputs, its order checked equal to the reading's)
GRID_PUB = (0.0, 0.5, 1.0, 1.5, 2.0, 2.47, 3.0)
GRID_ANN = ("fitted", 0.0)  # w_annotated: develop2's, fitted on the other folds (0.565 on every fold), or 0


class Full:
    """Every candidate of a dataset's development molecules with the default's scorer values (CAPTURE), its NP-likeness
    (np_all), formula-only's library hits with the twins hidden, and the answers. Views: the real one, and the
    pseudo-PubChem-only one (every accepted answer re-classed PubChem-only, its literature counts 0)."""

    def __init__(self, ds: str, mols: pd.DataFrame):
        from pipeline.isomer_rank import weights as W
        t = pq.read_table(CAPTURE / f"{ds}_all.parquet", filters=pc.field("molecule_id").isin(list(mols.index))).to_pandas()
        npa = pd.read_parquet(OUT / "np_all" / f"{ds}.parquet", columns=["molecule_id", "key", "np"])
        t = t.merge(npa, on=["molecule_id", "key"], how="left", validate="one_to_one")
        t["np"] = t.np.fillna(t.groupby("molecule_id").np.transform("mean")).fillna(0.0)
        self.mol_ids, self.mol = np.unique(t.molecule_id.to_numpy(), return_inverse=True)
        self.n_mol = len(self.mol_ids)
        self.idx = np.arange(len(t))  # the contract's order (the capture keeps the candidates' row order)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        self.answer = np.array([k in acc.get(m, ()) for m, k in zip(t.molecule_id, t.key)])
        tw = pq.read_table(RUNS / ds / VIEW / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        tw = tw[tw.promoted].sort_values(["molecule_id", "rank"])
        tw["order"] = tw.groupby("molecule_id").cumcount()
        po = t[["molecule_id", "key"]].merge(tw[["molecule_id", "key", "order"]], on=["molecule_id", "key"], how="left").order.to_numpy()
        self.promoted_order = np.where(np.isfinite(po), po, 1e9)
        self.lam = float(W.COMBINER["ranker"]["lambda"])
        self.formula_rank = t.formula_rank.to_numpy()
        self.ann = t.annotated.to_numpy(bool)
        self.pop = S.pop(t.pmid_count.to_numpy(), t.patent_count.to_numpy())
        self.np = t.np.to_numpy(np.float64)
        self.spec = (t.formula + t.spectral.fillna(0.0)).to_numpy()  # a * formula fit + b * cosine
        self.T = (t.score - t.prior - t.formula - t.spectral.fillna(0.0)).to_numpy()  # GLACIER's, the fragment and analogue terms
        self.short = t.shortlisted.to_numpy(bool)
        self.T = np.where(self.short, self.T, 0.0)
        prior_check = S.prior(self.ann, self.mol, t.pmid_count.to_numpy(), t.patent_count.to_numpy(), self.lam, S.Q, self.n_mol)
        self.max_prior_error = float(np.abs(prior_check - t.prior.to_numpy()).max())
        self.reach = mols.reachable.reindex(self.mol_ids).to_numpy(bool)
        self.fold = mols.fold.reindex(self.mol_ids).to_numpy()
        self.default_score = t.score.to_numpy()

    def view(self, pseudo: bool):
        ann = self.ann & ~(self.answer if pseudo else False)
        pop = np.where(self.answer, 0.0, self.pop) if pseudo else self.pop
        return ann, S.class_term(ann, self.mol, S.Q, self.n_mol) + self.lam * pop

    def top(self, s: np.ndarray, n: int = 100) -> np.ndarray:
        perm = np.lexsort((self.idx, self.formula_rank, -s, self.mol))
        pm = self.mol[perm]
        pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
        out = np.zeros(len(s), bool)
        out[perm[pos < n]] = True
        return out

    def delta(self, ann: np.ndarray, w_ann, w_pub) -> np.ndarray:
        """The class-share form's change of every candidate's class term: w_class * NP - log(mean over its class of exp(w_class * NP))."""
        wa = w_ann[self.mol] if np.ndim(w_ann) else w_ann
        x = np.where(ann, wa, w_pub) * self.np
        code = self.mol * 2 + ann
        k = 2 * self.n_mol
        mx = np.full(k, -np.inf)
        np.maximum.at(mx, code, x)
        e = np.bincount(code, np.exp(x - mx[code]), k)
        n = np.bincount(code, minlength=k)
        return x - (mx + np.log(np.maximum(e, 1e-300)) - np.log(np.maximum(n, 1)))[code]

    def read(self, pseudo: bool, form: str, w_ann=0.0, w_pub=0.0) -> dict:
        """Each molecule's board-like reciprocal rank (twins hidden; library hits first) and whether an answer is in the
        shortlist, under the view and the form ("default", "B" after the shortlist, "C" before it). A candidate in the
        view's shortlist keeps the default's GLACIER, fragment and analogue terms if the default shortlisted it, and
        has none if it did not (a new entrant, not simulated); a candidate out of the view's shortlist has none."""
        ann, prior = self.view(pseudo)
        s1 = prior + self.spec
        d = self.delta(ann, w_ann, w_pub) if form != "default" else 0.0
        if form == "C":
            s1 = s1 + d
        short = self.short if (not pseudo and form != "C") else self.top(s1)
        score = s1 + (d if form == "B" else 0.0) + np.where(short & self.short, self.T, 0.0)
        perm = np.lexsort((self.idx, self.formula_rank, -score, self.promoted_order, self.mol))
        pm = self.mol[perm]
        pos = np.empty(len(perm), np.int64)
        pos[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
        place = np.full(self.n_mol, np.inf)
        np.minimum.at(place, self.mol[self.answer], pos[self.answer])
        rr_ = np.where((place <= CUT) & self.reach, 1.0 / place, 0.0)
        ins = np.zeros(self.n_mol, bool)
        np.logical_or.at(ins, self.mol[self.answer], short[self.answer])
        entrants = int((short & ~self.short).sum())
        return {"rr": rr_, "in_shortlist": ins, "new_entrants": entrants, "hit": ((place <= CUT) & self.reach).astype(float)}


def pseudo(a) -> None:
    """The second follow-up: the pseudo-PubChem-only view's check against CASMI 2022 transfer's PubChem-only row, then
    the weight grid of the class-share form after (B) and before (C) the shortlist on the real and the pseudo view."""
    st = strata()
    rng = np.random.default_rng(0)
    w2 = json.loads((OUT / "develop2.json").read_text())
    data = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        ms = st[(st.dataset == ds) & st.fold.isin(FOLDS) & ~st.trained_on]
        f = Full(ds, ms)
        data[ds] = f
        print(f"{ds}: {f.n_mol} molecules, {len(f.mol):,} candidates; the prior recomputed from the flags, largest difference {f.max_prior_error:.2e}", flush=True)
        r0 = f.read(False, "default")
        want = (1 / ms[f"place_{D}_twins"].where(ms[f"place_{D}_twins"] <= CUT)).fillna(0.0).where(ms.reachable, 0.0).reindex(f.mol_ids).to_numpy()
        print(f"  the default reproduced: {int((np.abs(r0['rr'] - want) > 1e-12).sum())} of {f.n_mol} differ (MRR@25 {r0['rr'].mean():.4f} against {want.mean():.4f})", flush=True)
    rec = {"check": {}, "grid": []}
    allm = {ds: f.n_mol for ds, f in data.items()}
    for ds, f in data.items():
        r0, p0 = f.read(False, "default"), f.read(True, "default")
        rec["check"][ds] = {"molecules": f.n_mol, "real_mrr": round(float(r0["rr"].mean()), 4), "real_in_shortlist": round(float(r0["in_shortlist"].mean()), 4),
                            "pseudo_mrr": round(float(p0["rr"].mean()), 4), "pseudo_in_shortlist": round(float(p0["in_shortlist"].mean()), 4),
                            "pseudo_hit25": round(float(p0["hit"].mean()), 4), "pseudo_new_entrants": p0["new_entrants"]}
        print(ds, "check:", rec["check"][ds], flush=True)
    rr0 = {(ds, v): f.read(v, "default") for ds, f in data.items() for v in (False, True)}
    for form in ("B", "C"):
        for wa in GRID_ANN:
            for wp in GRID_PUB:
                row = {"form": form, "w_annotated": wa, "w_pubchem_only": wp}
                for v, lab in ((False, "real"), (True, "pseudo")):
                    diffs, ins, ent = [], [], 0
                    for ds, f in data.items():
                        if wa == "fitted":
                            w_ann = np.array([w2["weights_by_held_out_fold"][str(k)]["w_annotated"] for k in f.fold])
                        else:
                            w_ann = 0.0
                        got = f.read(v, form, w_ann, wp)
                        diffs.append(got["rr"] - rr0[(ds, v)]["rr"])
                        ins.append(got["in_shortlist"])
                        ent += got["new_entrants"]
                    dd = np.concatenate(diffs)
                    row[lab] = {**mean_ci(dd, rng), "in_shortlist": round(float(np.concatenate(ins).mean()), 4), "new_entrants": ent}
                for k, (x, y) in {"objective_0.64": (0.64, 0.36), "objective_0.5": (0.5, 0.5), "objective_0.8": (0.8, 0.2)}.items():
                    row[k] = round(x * row["real"]["mean"] + y * row["pseudo"]["mean"], 5)
                rec["grid"].append(row)
                print(f"{form} w_ann {wa!s:6} w_pub {wp:4}: real {row['real']['mean']:+.4f} [{row['real']['lo']:+.4f}, {row['real']['hi']:+.4f}]  "
                      f"pseudo {row['pseudo']['mean']:+.4f} [{row['pseudo']['lo']:+.4f}, {row['pseudo']['hi']:+.4f}] in-shortlist {row['pseudo']['in_shortlist']:.3f}  "
                      f"obj.64 {row['objective_0.64']:+.4f} obj.5 {row['objective_0.5']:+.4f} obj.8 {row['objective_0.8']:+.4f}", flush=True)
    (OUT / "pseudo.json").write_text(json.dumps(rec, indent=1))


RECORD = ROOT / "pipeline/results/isomer_rank/structure_prior.json"
NEW_SET = "ranker-glacier-fragments-analogues-nplike"


def record(a) -> None:
    """The committed record: the development reading, the choice, its fit on every development fold and the external
    check read with it (the first reading, the harness's)."""
    from pipeline.isomer_rank.reference import git_commit
    dev = json.loads((OUT / "develop.json").read_text())
    name, weighting = CHOSEN.split("/")
    ext = json.loads((OUT / f"external_{name}_{weighting}.json").read_text())
    st = strata()
    mols = pd.concat([m for _, m in dev_rows(st).values()])
    rec = {"experiment": "priors on the candidate's structure and documentation, on the default set (pipeline/results/isomer_rank/structure_prior.md)",
           "baseline_runs": str(RUNS), "baseline_reading": str(READING.relative_to(ROOT)), "default_set": "ranker-glacier-fragments-analogues",
           "harness": "re-ranks inside the default's kept 100, library off; board-like: twins hidden, unreachable 0, MRR@25",
           "fit": {"objective": "conditional log-likelihood of the answer among its molecule's kept candidates, the default's score a fixed offset, L2 1e-4",
                   "molecules": int(len(mols)), "by_dataset": mols.dataset.value_counts().to_dict(), "pubchem_only_answers": int(mols.pubchem_only.sum()),
                   "weighting": "mix: each molecule weighted by CASMI 2022 transfer's share of its answer's PubMed-record stratum over the fit molecules' share",
                   "strata_fit": mols.pm.value_counts(normalize=True).round(4).to_dict(),
                   "strata_casmi2022_transfer": st[st.dataset == "casmi2022_transfer"].pm.value_counts(normalize=True).round(4).to_dict()},
           "choice": {"variant": CHOSEN, "rule": "the largest development gain weighted to CASMI 2022 transfer's documentation mix, leaving out the variants "
                                                  "whose terms act on the PubChem-only class alone (the fit molecules hold one PubChem-only answer)",
                      "np": round(float(ext["weights"][0]), 4), "fitted_on": "every development fold (0 to 4), the mix weighting"},
           "development": dev, "external": ext, "git_commit": git_commit()}
    for f in sorted(OUT.glob("stage_*.json")):  # the stage's own readings (stage_run), the weight fitted on every development fold
        rec.setdefault("stage", {})[f.stem[len("stage_"):]] = json.loads(f.read_text())
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {RECORD}")


def write_set(a) -> None:
    """weight_sets/<NEW_SET>.json: the default set's own block (its weights, constants, centring and the ranker's weights
    it was fitted on, copied from its file) and np from the record's choice. No number is typed."""
    from pipeline.isomer_rank.reference import git_commit
    from pipeline.isomer_rank import weights as W
    rec = json.loads(RECORD.read_text())
    base_name = rec["default_set"]
    base = json.loads(W.set_file(base_name).read_text())
    if rec["choice"]["variant"] != "a_np/mix" or rec["external"]["terms"] != ["np"]:
        raise SystemExit(f"{RECORD}: the choice is {rec['choice']['variant']}, not natural-product-likeness alone")
    block = {k: v for k, v in base.items() if k != "provenance"}
    block["np"] = rec["choice"]["np"]
    block["provenance"] = {
        "fitted_by": "pipeline/results/isomer_rank/scripts/structure_prior.py (np on every development fold, the mix weighting, the default's score a fixed offset)",
        "written_by": "pipeline/results/isomer_rank/scripts/structure_prior.py write-set (from the record: nothing fitted, no number typed)",
        "record": str(RECORD.relative_to(ROOT)), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "the_default_set": f"every other entry is {base_name}'s own block, copied from weight_sets/{base_name}.json",
        "rule": "pipeline/isomer_rank/structure_prior.py TERM_RULE: np * natural-product-likeness of the shortlisted rows, in the prior once the shortlist is drawn",
        "decision": "not the default: a candidate set (pipeline/results/isomer_rank/structure_prior.md)"}
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")  # as fit.write_weights_py writes a set
    print(f"wrote {path}")


SPECTRA_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")  # the spectra step's outputs the baseline's chain read (its reading.json: reused_from)
COSINES = Path("/home/dean/mass-spec/build/evaluation_cosines/sim67")  # the ranker's cosine caches the baseline's runs read


SHARE_BEFORE = "dev-share-two-before-shortlist"  # the class-share form with two weights, before the shortlist (develop2's weights)
SHARE_AFTER = "dev-share-two-after-shortlist"  # the same after the shortlist: every candidate's prior, the shortlist drawn without it


def stage_run(a) -> None:
    """The ranking stage end to end with a set of weights, the library off, on the baseline's candidates and inputs (the
    cosine caches, the analogue search's reference and the noref hide file as the baseline's runs read them); then its
    board-like reading (formula-only's library hits with the twins hidden first, as pipeline_readings.py assembles it)
    against the default's, and against the harness's reading of the same weights."""
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank import stage as isomer_rank
    from pipeline.isomer_rank import weights as W
    if a.weights in (SHARE_BEFORE, SHARE_AFTER) and a.weights not in W.COMBINER:  # a development configuration, held in memory only (no set file)
        w = json.loads((OUT / "develop2.json").read_text())["weights_all_folds"]
        W.COMBINER[a.weights] = {**{k: v for k, v in W.COMBINER[W.DEFAULT].items() if k != "provenance"}, "np_annotated": w["w_annotated"],
                                 "np_pubchem_only": w["w_pubchem_only"], "np_before_shortlist": a.weights == SHARE_BEFORE,
                                 "provenance": {"development configuration": "structure_prior.py develop2's weights on every development fold"}}
    st = strata()
    rng = np.random.default_rng(0)
    out_rec = {}
    for ds in a.datasets:
        base = Path(a.runs) / ds / VIEW
        o = OUT / "stage" / ds / f"isomer_rank_{a.weights.replace('-', '_')}_nolib"
        if not (o / "record.json").exists():
            isomer_rank.run(base / "formula_to_isomer", SPECTRA_RUNS / ds / VIEW / "spectra", o, reference=None, weights=a.weights,
                            cosines=COSINES / ds, analogue_reference=REFERENCE_DIR, analogue_hide=base / "hide_noref.parquet",
                            threads=a.processes, processes=a.processes, log=lambda *x: None)
        rec = json.loads((o / "record.json").read_text())
        got = pq.read_table(o / "ranked.parquet", columns=["molecule_id", "rank", "key", "prior"]).to_pandas()
        tw = pq.read_table(base / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        tw = tw[tw.promoted].sort_values(["molecule_id", "rank"])
        first = tw.groupby("molecule_id").key.agg(list).to_dict()
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        place = {}
        for m, g in got.sort_values(["molecule_id", "rank"]).groupby("molecule_id"):
            f = first.get(m, [])
            keys = f + [k for k in g.key if k not in set(f)]
            place[m] = next((i + 1 for i, k in enumerate(keys) if k in acc.get(m, ())), np.nan)
        ms = st[st.dataset == ds]
        if ds in DEV:
            ms = ms[ms.fold.isin(FOLDS) & ~ms.trained_on]
        new = rr(pd.Series(place, dtype=float), ms)
        default = (1 / ms[f"place_{D}_twins"].where(ms[f"place_{D}_twins"] <= CUT)).fillna(0.0).where(ms.reachable, 0.0)
        line = {"molecules": int(len(ms)), "default": round(float(default.mean()), 4), "stage": round(float(new.mean()), 4),
                "difference": mean_ci(new - default, rng), "seconds": rec["timing_s"]["total"],
                "natural_product_likeness": rec["config"].get("natural_product_likeness")}
        if a.weights in (NEW_SET, SHARE_AFTER):  # the harness's reading of the same weights, every kept row
            r = load(ds)
            if a.weights == NEW_SET:
                beta = json.loads(RECORD.read_text())["choice"]["np"]
                h = rr(places(r, r.score.to_numpy() + beta * r.np.to_numpy()), ms)
            else:
                w2 = json.loads((OUT / "develop2.json").read_text())["weights_all_folds"]
                h = rr(places(r, r.score.to_numpy() + share_delta(r, Norm(ds), w2["w_annotated"], w2["w_pubchem_only"])), ms)
            line["harness"] = round(float(h.mean()), 4)
            line["stage_minus_harness"] = mean_ci(new - h, rng)
            line["molecules_whose_place_differs_from_the_harness"] = int((np.abs(new - h) > 1e-12).sum())
        if ds in EXT:  # the external rows, with board-like hit@25 and the share of answers inside the shortlist (the set's, drawn as the stage draws it)
            from pipeline.isomer_rank import weights as W
            blk = W.COMBINER.get(a.weights, {})
            pl = pd.Series(place, dtype=float).reindex(ms.index)
            hit_new = ((pl <= CUT) & ms.reachable).astype(float)
            pd_ = ms[f"place_{D}_twins"]
            hit_old = ((pd_ <= CUT) & ms.reachable).astype(float)
            short_old = answers_in_shortlist(ds).reindex(ms.index).fillna(False)
            short_new = (answers_in_shortlist(ds, blk["np_annotated"], blk["np_pubchem_only"]) if blk.get("np_before_shortlist") else short_old).reindex(ms.index).fillna(False)
            stratum = ~ms.trained_on & ms.reachable & ms.noref
            line["rows"] = {}
            for lab, sel in (("whole dataset", ms.index == ms.index), ("never seen, no reference left (stratum)", stratum.to_numpy()),
                             ("key row: stratum, annotated answer", (stratum & ~ms.pubchem_only).to_numpy()), ("stratum, PubChem-only answer", (stratum & ms.pubchem_only).to_numpy())):
                line["rows"][lab] = {"default": round(float(default[sel].mean()), 4), "set": round(float(new[sel].mean()), 4), "difference": mean_ci((new - default)[sel], rng),
                                     "hit@25": [round(float(hit_old[sel].mean()), 4), round(float(hit_new[sel].mean()), 4)],
                                     "in_shortlist": [round(float(short_old[sel].mean()), 4), round(float(short_new[sel].mean()), 4)]}
                v = line["rows"][lab]
                print(f"  {lab:42s} n={v['difference']['n']:4d} {v['default']:.4f} -> {v['set']:.4f} {v['difference']['mean']:+.4f} [{v['difference']['lo']:+.4f}, "
                      f"{v['difference']['hi']:+.4f}] ({v['difference']['up']} up, {v['difference']['down']} down) hit@25 {v['hit@25']} in shortlist {v['in_shortlist']}", flush=True)
        out_rec[ds] = line
        print(ds, json.dumps({k: v for k, v in line.items() if k != "rows"}), flush=True)
    (OUT / f"stage_{a.weights}.json").write_text(json.dumps(out_rec, indent=1))


FOLLOWUP = ROOT / "pipeline/results/isomer_rank/structure_prior_followup.json"
FOLLOWUP2 = ROOT / "pipeline/results/isomer_rank/structure_prior_followup2.json"


def share_block(w_ann: float, w_pub: float, before: bool, record: Path, how: str) -> dict:
    """A set of the class-share form: the default set's block entry for entry, with np_annotated, np_pubchem_only and
    np_before_shortlist, the numbers read from a committed record."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    base = json.loads(W.set_file(W.DEFAULT).read_text())
    block = {k: v for k, v in base.items() if k != "provenance"}
    block.update({"np_annotated": w_ann, "np_pubchem_only": w_pub, "np_before_shortlist": before})
    block["provenance"] = {"fitted_by": how, "written_by": "pipeline/results/isomer_rank/scripts/structure_prior.py write-share-sets (from the record: no number typed)",
                           "record": str(record.relative_to(ROOT)), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
                           "the_default_set": f"every other entry is {W.DEFAULT}'s own block, copied from weight_sets/{W.DEFAULT}.json",
                           "rule": "pipeline/isomer_rank/structure_prior.py SHARE_RULE", "decision": "not the default: a candidate set (pipeline/results/isomer_rank/structure_prior.md)"}
    return block


def write_share_sets(a) -> None:
    """The second follow-up's sets: the chosen form at the chosen weights (FOLLOWUP2's choice) and the class-share form
    after the shortlist at the development fit's weights (FOLLOWUP's, w_pubchem_only 2.47), when the two differ."""
    from pipeline.isomer_rank import weights as W
    f1 = json.loads(FOLLOWUP.read_text())["development_and_guard"]["weights_all_folds"]
    ch = json.loads(FOLLOWUP2.read_text())["choice"]
    sets = {"ranker-glacier-fragments-analogues-npshare": share_block(f1["w_annotated"], f1["w_pubchem_only"], False, FOLLOWUP,
                                                                       "structure_prior.py develop2: w_annotated inside the annotated class, w_pubchem_only on each answer "
                                                                       "against its molecule's PubChem-only candidates, every development fold")}
    w_ann = f1["w_annotated"] if ch["w_annotated"] == "fitted" else float(ch["w_annotated"])
    chosen = share_block(w_ann, float(ch["w_pubchem_only"]), ch["form"] == "C", FOLLOWUP2,
                         "structure_prior.py pseudo: the grid's choice by 0.64 x the real view's change + 0.36 x the pseudo-PubChem-only view's (w_annotated "
                         "develop2's on every development fold)")
    name = ch["set"]
    if name in sets and {k: v for k, v in sets[name].items() if k != "provenance"} != {k: v for k, v in chosen.items() if k != "provenance"}:
        raise SystemExit(f"{name}: the chosen set and the 2.47 set differ but share a name")
    sets[name] = chosen if name not in sets else sets[name]
    for n, b in sets.items():
        W.set_file(n).write_text(json.dumps(b, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {W.set_file(n)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--runs", default=str(RUNS))
    p.add_argument("--processes", type=int, default=5)
    p.add_argument("--datasets", nargs="+", default=[*DEV, *EXT])
    sub.add_parser("develop")
    sub.add_parser("develop2")
    sub.add_parser("answers-np")
    sub.add_parser("pseudo")
    sub.add_parser("write-share-sets")
    h = sub.add_parser("shortlist-share")
    h.add_argument("--datasets", nargs="+", default=list(DEV))
    e = sub.add_parser("external")
    e.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    e.add_argument("--weighting", default="flat", choices=("flat", "mix"))
    e.add_argument("--form", default="additive", choices=("additive", "share_two"))
    e.add_argument("--tag", default=None, help="the output's name (external_<tag>.json): a second reading must not replace the first")
    e.add_argument("--scope", default="kept", choices=tuple(SCOPE), help="where the structure terms apply: " + "; ".join(f"{k}: {v}" for k, v in SCOPE.items()))
    sub.add_parser("page")
    sub.add_parser("record")
    n = sub.add_parser("np-all")
    n.add_argument("--datasets", nargs="+", default=[*DEV, *EXT, GUARD])
    n.add_argument("--runs", default=str(RUNS))
    n.add_argument("--processes", type=int, default=6)
    n.add_argument("--sample", type=int, default=0, help="up to N candidates of each molecule's class (0: every candidate)")
    g = sub.add_parser("stage")
    g.add_argument("--weights", default=NEW_SET)
    g.add_argument("--datasets", nargs="+", default=["enveda_natural_products"])
    g.add_argument("--runs", default=str(RUNS))
    g.add_argument("--processes", type=int, default=5)
    sub.add_parser("write-set")
    a = ap.parse_args()
    {"prepare": prepare, "develop": develop, "external": external, "page": page, "record": record, "write-set": write_set, "stage": stage_run, "np-all": np_all, "develop2": develop2, "answers-np": answers_np, "shortlist-share": shortlist_share, "pseudo": pseudo, "write-share-sets": write_share_sets}[a.cmd](a)


if __name__ == "__main__":
    main()
