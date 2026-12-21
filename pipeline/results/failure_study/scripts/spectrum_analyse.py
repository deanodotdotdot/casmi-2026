"""The failure study, part `spectrum`: the tables of pipeline/results/failure_study/spectrum.md, from the captures
(spectrum_capture.py), the per-spectrum values (spectrum_per_spectrum.py) and the reference comparisons
(spectrum_reference.py) under build/failure_study/spectrum/. Writes pipeline/results/failure_study/spectrum_per_molecule.csv
(key: dataset, molecule_id) and the tables into pipeline/results/failure_study/spectrum.md, between its two markers.

  .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_analyse.py

Definitions:
  place          the answer's place in the library-off order of the default set (the best place of an accepted key)
  outcome        answer first; places 2 to 5; places 6 to 25; in the first 100 but beyond place 25; outside the first 100;
                 not a candidate
  within-formula place of a term  among the shortlisted candidates of the answer's formula (the answer included; at
                 least two), the share of the other candidates the term puts above the answer, a tie counting half: 0
                 the answer is the term's first, 1 its last, 0.5 a random order. Only for a shortlisted answer.
  adduct group   well read: [M+H]+, [M-H]-, [M+NH4]+; poorly read: the formate adduct [M+CH2O2-H]-, [M+Cl]-, [M+Na]+,
                 [M+K]+ (an earlier look at 147 molecules of CASMI 2022 transfer). A molecule is "well-read adducts
                 only", "poorly read adducts only" or "both"; another adduct ([M-H2O+H]+ ...) is counted as neither
  intervals      95 % bootstrap over molecules, 2,000 resamples, seed 0
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clean.instruments import instrument_class  # noqa: E402
from spectrum_capture import OUT, SAVED, spectra_path  # noqa: E402
from clean.adducts import norm_adduct  # noqa: E402

PAGE_DIR = ROOT / "pipeline" / "results" / "failure_study"
PER_MOLECULE = ROOT / "pipeline" / "results" / "evaluation" / "readings" / "exp-combined" / "per_molecule.csv"
DATASETS = {"casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017", "enveda_natural_products": "Enveda natural products"}
WELL = ("[M+H]+", "[M-H]-", "[M+NH4]+")
POOR = ("[M+CH2O2-H]-", "[M+Cl]-", "[M+Na]+", "[M+K]+")
GROUPS = ("well-read adducts only", "both", "poorly read adducts only")
OUTCOMES = ("answer first", "places 2 to 5", "places 6 to 25", "in the first 100, beyond 25", "outside the first 100", "not a candidate")
TERMS = {"cosine": "ranker cosine (mean of three)", "sim67": "sim67 alone", "sim50": "sim50 alone", "final30": "final30 alone",
         "glacier": "GLACIER", "frag": "fragment", "ana": "analogue", "prior": "prior", "score": "whole score"}
TERM_COL = {"cosine": "raw_cosine", "sim67": "cos_sim67", "sim50": "cos_sim50", "final30": "cos_final30", "glacier": "raw_glacier",
            "frag": "raw_frag", "ana": "raw_ana", "prior": "prior", "score": "score"}
B, SEED = 2000, 0
BEGIN, END = "<!-- the tables: written by scripts/spectrum_analyse.py -->", "<!-- end of the tables -->"
SET_COLUMN = "place_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable"


def _recorded(ds):
    p = pd.read_csv(PER_MOLECULE)
    return p[p.dataset == ds].set_index("case_id")[SET_COLUMN + "__set_nolib"]


SAVED_PLACES = {  # the places the saved runs' readings recorded (within the 100 kept rows)
    "casmi2022_transfer": lambda: _recorded("casmi2022_transfer"),
    "casmi2017": lambda: _recorded("casmi2017"),
    "enveda_natural_products": lambda: pd.read_parquet("/home/dean/mass-spec/build/evaluation_runs/enveda_natural_products/up_to_3_spectra/per_molecule.parquet")
    [SET_COLUMN + "_nolib"]}


# ------------------------------------------------------------------------------------------------- statistics

def rr(place):
    p = np.asarray(place, float)
    return np.where(np.isfinite(p) & (p <= 25), 1.0 / np.where(np.isfinite(p), p, 1.0), 0.0)


def boot(x, stat=np.mean, b=B, seed=SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    s = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(b)])
    return float(stat(x)), float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)), len(x)


def boot_diff(x, y, b=B, seed=SEED):
    """mean(x) - mean(y), the two groups resampled apart."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    s = np.array([x[rng.integers(0, len(x), len(x))].mean() - y[rng.integers(0, len(y), len(y))].mean() for _ in range(b)])
    return float(x.mean() - y.mean()), float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def fmt(m, lo=None, hi=None, n=None, d=2):
    if m is None or not np.isfinite(m):
        return "not measured" if n == 0 or n is None else "n/a"
    s = f"{m:.{d}f}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.{d}f}, {hi:.{d}f}]"
    return s


def fmt_b(t, d=2):
    m, lo, hi, n = t
    return fmt(m, lo, hi, n, d)


def pct(values, a):
    """The answer's within-formula place: share of the other candidates above it, ties half."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not np.isfinite(a) or len(v) < 2:
        return np.nan
    return float(((v > a).sum() + 0.5 * ((v == a).sum() - 1)) / (len(v) - 1))


def place_in(values: pd.Series, key) -> float:
    """The place of `key` among the values (1 best), a tie counting half."""
    v = values.to_numpy(float)
    a = float(values[key])
    return 1 + int((v > a).sum()) + 0.5 * int((v == a).sum() - 1)


def ols_boot(y, X, groups, b=B, seed=SEED):
    """OLS coefficients and their 95 % intervals, bootstrap over groups (molecules)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X, groups = y[ok], X[ok], np.asarray(groups)[ok]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(b):
        pick = np.concatenate([idx[g] for g in ug[rng.integers(0, len(ug), len(ug))]])
        bs.append(np.linalg.lstsq(X[pick], y[pick], rcond=None)[0])
    bs = np.array(bs)
    return beta, np.quantile(bs, 0.025, axis=0), np.quantile(bs, 0.975, axis=0), int(ok.sum()), len(ug)


# ------------------------------------------------------------------------------------------------- the tables

def outcome(place, found):
    if not found:
        return "not a candidate"
    if place == 1:
        return OUTCOMES[0]
    if place <= 5:
        return OUTCOMES[1]
    if place <= 25:
        return OUTCOMES[2]
    if place <= 100:
        return OUTCOMES[3]
    return OUTCOMES[4]


def strata(ds, pm):
    d = pm[pm.dataset == ds].set_index("case_id")
    if ds == "casmi2022_transfer":
        key = (~d.trained_on.astype(bool)) & (d.n_target_references_surviving.fillna(0) == 0) & d.reachable.astype(bool)  # the standard page's 172 and 201
        s = np.where(key & ~d.pubchem_only.astype(bool), "never seen, no reference left, annotated answer",
                     np.where(key & d.pubchem_only.astype(bool), "never seen, no reference left, PubChem-only answer", "the other 95"))
    elif ds == "casmi2017":
        s = np.where(~d.trained_on.astype(bool), "never seen by the ranker", "seen by the ranker")
    else:
        s = np.full(len(d), "all")
    return pd.Series(s, index=d.index)


def adduct_group(adducts):
    a = set(adducts)
    w, p = bool(a & set(WELL)), bool(a & set(POOR))
    return "both" if w and p else ("well-read adducts only" if w else ("poorly read adducts only" if p else "other adducts only"))


def molecules(ds, pm):
    cap = pd.read_parquet(OUT / f"{ds}_all.parquet")
    cap["row"] = np.arange(len(cap))
    spec = pd.read_parquet(OUT / f"{ds}_spectra.parquet")
    pairs = pd.read_parquet(OUT / f"{ds}_pairs.parquet")
    peaks = pd.read_parquet(OUT / f"{ds}_peaks.parquet")
    refp = pd.read_parquet(OUT / f"{ds}_reference_pairs.parquet")
    st = strata(ds, pm)
    ans = cap[cap.is_answer].sort_values("rank").drop_duplicates("molecule_id").set_index("molecule_id")
    short = cap[cap.shortlisted]
    rows = []
    sp_by = dict(tuple(spec.groupby("molecule_id")))
    import json as _json
    _raw = pd.read_parquet(spectra_path(_json.loads((SAVED[ds] / "record.json").read_text())), columns=["molecule_id", "adduct"])
    raw_adducts = {m: [norm_adduct(a) for a in g.adduct] for m, g in _raw.groupby("molecule_id")}
    short_by = dict(tuple(short.groupby("molecule_id")))
    cap_by = cap.groupby("molecule_id")
    for m in st.index:
        r = {"dataset": ds, "molecule_id": m, "stratum": st[m]}
        s = sp_by.get(m)
        if s is None and m in raw_adducts:  # a molecule without candidates: its spectra were not read by the per-spectrum step
            r.update({"adduct_set": " + ".join(sorted(set(raw_adducts[m]))), "adduct_group": adduct_group(raw_adducts[m]), "n_spectra": len(raw_adducts[m])})
        if s is not None:
            r.update({"adduct_set": " + ".join(sorted(set(s.adduct))), "adduct_group": adduct_group(s.adduct), "modes": "".join(sorted(set(s["mode"]))),
                      "n_spectra": len(s), "instrument": s.instrument.iloc[0], "precursor_mz": float(s.precursor_mz.iloc[0]),
                      "peaks_mean": float(s.n_peaks.mean()), "fragment_peaks_mean": float(s.n_fragment_peaks.mean()),
                      "fragment_peaks_max": int(s.n_fragment_peaks.max()), "precursor_share_mean": float(s.precursor_share.mean()),
                      "above_fragment_region_share_mean": float(s.above_fragment_region_share.mean()),
                      "fragment_scorer_peaks_mean": float(s.fragment_scorer_peaks.mean()),
                      "fragment_scorer_intact_weight_mean": float(s.fragment_scorer_intact_weight.mean()),
                      "energy_max": float(s.energy_max.max()) if s.energy_max.notna().any() else np.nan,
                      "glacier_compares_a_spectrum": bool(s.glacier_compared.any())})
        found = m in ans.index
        a = ans.loc[m] if found else None
        place = float(a["rank"]) if found else np.nan
        r.update({"found": found, "place": place, "outcome": outcome(place, found), "rr": float(rr([place])[0]) if found else 0.0,
                  "answer_shortlisted": bool(a.shortlisted) if found else False, "answer_annotated": bool(a.annotated) if found else np.nan,
                  "answer_glacier_cosine": float(a.raw_glacier) if found else np.nan})
        if found and a.shortlisted:
            g = short_by[m]
            iso = g[g.formula_key == a.formula_key]
            r["n_isomers_shortlisted"] = len(iso)
            for k, c in TERM_COL.items():
                r["pct_" + k] = pct(iso[c].to_numpy(float), float(a[c]))
            allf = cap_by.get_group(m)
            allf = allf[allf.formula_key == a.formula_key]
            r["n_isomers_all"] = len(allf)
            r["pct_cosine_all_isomers"] = pct(allf.raw_cosine.to_numpy(float), float(a.raw_cosine))
            first = g[g["rank"] == 1]
            if len(first):
                f = first.iloc[0]
                r.update({"first_key": f.key, "first_same_formula": bool(f.formula_key == a.formula_key),
                          **{"gap_" + k: float(f[c] - a[c]) for k, c in (("score", "score"), ("prior", "prior"), ("spectral", "spectral"),
                                                                            ("simulated", "simulated"), ("fragment", "fragment"), ("analogue", "analogue"))}})
        rows.append(r)
    mt = pd.DataFrame(rows).set_index("molecule_id")
    for k in ("gap_simulated", "gap_fragment", "gap_analogue"):
        if k in mt:
            mt[k] = mt[k].fillna(0.0)

    # per spectrum: the answer's within-formula place by each spectral term read on that spectrum alone
    pairs = pairs.merge(cap[["row", "formula_key", "is_answer"]], on="row")
    ps = []
    ans_fk = ans.formula_key.to_dict()
    for (m, pos), g in pairs.groupby(["molecule_id", "position"]):
        if m not in ans.index or not ans.loc[m].shortlisted:
            continue
        iso = g[g.formula_key == ans_fk[m]]
        x = iso[iso.is_answer]
        if not len(x):
            continue
        x = x.iloc[0]
        ps.append({"molecule_id": m, "position": pos, **{"pct_" + k: pct(iso[c].to_numpy(float), float(x[c]))
                                                          for k, c in (("cosine", "cos_mean"), ("sim67", "cos_sim67"), ("sim50", "cos_sim50"),
                                                                       ("final30", "cos_final30"), ("glacier", "glacier"), ("frag", "frag"))}})
    # a molecule with both kinds of adduct: each term pooled as the score pools it (the ranker's adduct-weighted mean, GLACIER's
    # plain mean over the spectra it compares, the fragment term's plain mean) over all its spectra, its well-read ones only and
    # its poorly read ones only
    both = mt.index[mt.adduct_group == "both"]
    pw = pairs[pairs.molecule_id.isin(both)].merge(spec[["molecule_id", "position", "adduct", "ranker_adduct_weight", "n_peaks"]],
                                                   on=["molecule_id", "position"])
    dec = []
    for m, g in pw.groupby("molecule_id"):
        if m not in ans.index or not ans.loc[m].shortlisted:
            continue
        g = g[g.formula_key == ans_fk[m]]
        r = {"molecule_id": m}
        for lab, sel in (("all", g), ("well", g[g.adduct.isin(WELL)]), ("poor", g[g.adduct.isin(POOR)])):
            if not len(sel):
                continue
            s = sel[sel.n_peaks > 0].assign(wc=lambda x: x.cos_mean * x.ranker_adduct_weight)
            agg = s.groupby("row").agg(wc=("wc", "sum"), w=("ranker_adduct_weight", "sum"), ans=("is_answer", "first"))
            cosv = agg.wc / agg.w
            if agg.ans.any():
                r[f"mix_cosine_{lab}"] = pct(cosv.to_numpy(float), float(cosv[agg.ans].iloc[0]))
            gl = sel.groupby("row").agg(v=("glacier", "mean"), ans=("is_answer", "first"))
            if gl.ans.any() and np.isfinite(gl.v).any():
                r[f"mix_glacier_{lab}"] = pct(gl.v.to_numpy(float), float(gl.v[gl.ans].iloc[0]))
            fr = sel.groupby("row").agg(v=("frag", "mean"), ans=("is_answer", "first"))
            if fr.ans.any() and np.isfinite(fr.v).any():
                r[f"mix_frag_{lab}"] = pct(fr.v.to_numpy(float), float(fr.v[fr.ans].iloc[0]))
        dec.append(r)
    if dec:
        mt = mt.join(pd.DataFrame(dec).set_index("molecule_id"))
    ps = pd.DataFrame(ps).merge(spec, on=["molecule_id", "position"])
    ps["dataset"] = ds
    ps["poor"] = ps.adduct.isin(POOR)
    ps = ps.merge(mt[["stratum", "adduct_group", "outcome", "rr"]], left_on="molecule_id", right_index=True)

    # question 3: the answer and the candidate placed first, peak by peak (the fragment scorer's explanations)
    q3 = []
    for m, g in peaks.groupby("molecule_id"):
        ea, ef = g.E_answer.to_numpy(), g.E_first.to_numpy()
        w, it = g.w.to_numpy(), g.intensity_share.to_numpy()
        nsp = g.position.nunique()
        ao, fo, both = (ea > 0) & (ef == 0), (ef > 0) & (ea == 0), (ea > 0) & (ef > 0)
        expl_a = ea > 0
        q3.append({"molecule_id": m, "q3_spectra": nsp, "q3_peaks": len(g), "q3_answer_only_peaks": int(ao.sum()), "q3_first_only_peaks": int(fo.sum()),
                   "q3_both_peaks": int(both.sum()), "q3_neither_peaks": int(((ea == 0) & (ef == 0)).sum()),
                   "q3_answer_only_w": float((w * ao).sum() / nsp), "q3_first_only_w": float((w * fo).sum() / nsp), "q3_both_w": float((w * both).sum() / nsp),
                   "q3_answer_explained_w": float((w * expl_a).sum() / nsp), "q3_first_explained_w": float((w * (ef > 0)).sum() / nsp),
                   "q3_answer_only_intensity": float((it * ao).sum() / nsp), "q3_first_only_intensity": float((it * fo).sum() / nsp),
                   "q3_both_intensity": float((it * both).sum() / nsp), "q3_answer_explained_intensity": float((it * expl_a).sum() / nsp),
                   "q3_weight_differs_peaks": int((ea != ef).sum()),
                   "q3_isomers_share_on_answer_peaks": float((w * expl_a * g.share_isomers_explaining.to_numpy()).sum() / (w * expl_a).sum())
                   if (w * expl_a).sum() > 0 and np.isfinite(g.share_isomers_explaining.to_numpy()).all() else np.nan,
                   "q3_some_isomer_explains_answer_peaks": float((w * expl_a * (g.E_isomers_max.to_numpy() > 0)).sum() / (w * expl_a).sum())
                   if (w * expl_a).sum() > 0 and np.isfinite(g.E_isomers_max.to_numpy()).all() else np.nan,
                   "q3_n_isomers": int(g.n_isomers.iloc[0])})
    q3 = pd.DataFrame(q3).set_index("molecule_id") if q3 else pd.DataFrame()
    mt = mt.join(q3)

    # question 4: real reference spectra (the query's own twins hidden)
    refp = refp[~refp.twin].copy()
    qi = spec.set_index(["molecule_id", "position"]).instrument.map(instrument_class)
    refp["query_instrument"] = qi.reindex(list(zip(refp.molecule_id, refp.position))).to_numpy()
    refp["same_adduct"] = refp.query_adduct == refp.ref_adduct
    refp["query_mode"] = refp.query_adduct.map(lambda x: "+" if x.endswith("+") else "-")
    refp["same_mode"] = refp.query_mode == refp.ref_mode
    refp["same_instrument"] = refp.query_instrument == refp.ref_instrument
    refp = refp.merge(cap[["molecule_id", "key", "formula_key"]], on=["molecule_id", "key"])
    q4 = []
    for m, g in refp.groupby("molecule_id"):
        a = g[g.is_answer]
        r = {"molecule_id": m, "q4_answer_has_reference": len(a) > 0, "q4_answer_references": int(a.ref_row.nunique()),
             "q4_answer_references_same_adduct": int(a[a.same_adduct].ref_row.nunique())}
        if len(a):
            for lab, sel in (("any", a), ("same_adduct", a[a.same_adduct]), ("same_adduct_instrument", a[a.same_adduct & a.same_instrument])):
                best = sel.groupby("position")[["cosine", "entropy", "glacier_style"]].max()
                for k in ("cosine", "entropy", "glacier_style"):
                    r[f"q4_answer_{k}_{lab}"] = float(best[k].mean()) if len(best) else np.nan
        # the ranking by real spectra among the answer's formula's candidates that have one, and on the same candidates the
        # pipeline's score, the ranker's cosine and (on those GLACIER scores) GLACIER's simulated cosine
        cm = cap_by.get_group(m).set_index("key")
        for lab, sel in (("same_adduct", g[g.same_adduct]), ("same_mode", g[g.same_mode])):
            for k in ("cosine", "entropy", "glacier_style"):
                lib = sel.groupby(["key", "position"])[k].max().groupby("key").mean().dropna()
                if (a.key.iloc[0] if len(a) else None) in lib.index and len(lib) >= 2:
                    ak = a.key.iloc[0]
                    r[f"q4_rank_{k}_{lab}"] = place_in(lib, ak)
                    r[f"q4_n_with_reference_{lab}"] = len(lib)
                    if k == "cosine":
                        sub = cm.loc[lib.index]
                        r[f"q4_pipeline_rank_{lab}"] = place_in(sub.score, ak)
                        r[f"q4_ranker_rank_{lab}"] = place_in(sub.raw_cosine, ak)
                    if k == "glacier_style":
                        sub = cm.loc[lib.index]
                        sub = sub[np.isfinite(sub.raw_glacier.to_numpy(float))]
                        if ak in sub.index and len(sub) >= 2:
                            r[f"q4_glacier_rank_{lab}"] = place_in(sub.raw_glacier, ak)
                            r[f"q4_real_glacier_style_rank_{lab}"] = place_in(lib[sub.index], ak)
                            r[f"q4_n_glacier_{lab}"] = len(sub)
        q4.append(r)
    q4 = pd.DataFrame(q4).set_index("molecule_id") if q4 else pd.DataFrame()
    mt = mt.join(q4)
    mt["q4_answer_has_reference"] = mt.q4_answer_has_reference.astype("boolean").fillna(False).astype(bool)
    return mt.reset_index(), ps, refp


# ------------------------------------------------------------------------------------------------- the report

def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    pm = pd.read_csv(PER_MOLECULE)
    M, P, R = [], [], []
    for ds in DATASETS:
        mt, ps, refp = molecules(ds, pm)
        M.append(mt)
        P.append(ps)
        refp["dataset"] = ds
        R.append(refp)
        print(f"{ds}: {len(mt)} molecules, {len(ps)} spectra with a within-formula place", flush=True)
    M = pd.concat(M, ignore_index=True)
    P = pd.concat(P, ignore_index=True)
    R = pd.concat(R, ignore_index=True)
    M.to_csv(PAGE_DIR / "spectrum_per_molecule.csv", index=False)
    P.to_csv(OUT / "per_spectrum.csv", index=False)
    L = []

    # --- 0. reproduction
    L.append("## Reproduction of the saved runs\n")
    import json
    rows = []
    for ds in DATASETS:
        c = json.loads((OUT / f"{ds}_capture.json").read_text())
        rec = SAVED_PLACES[ds]()
        mine = M[M.dataset == ds].set_index("molecule_id").place
        j = pd.concat([mine.rename("mine"), rec.rename("saved")], axis=1)
        kept = j.saved.notna()
        same = int((j.mine[kept] == j.saved[kept]).sum())
        beyond = int((~kept & j.mine.notna()).sum())
        rows.append([DATASETS[ds], c["rows"], "yes" if c["same_places"] else "NO", f"{c['max_score_difference']:.1e}", f"{same} of {int(kept.sum())}",
                     f"{beyond} (all beyond place 100: {bool((j.mine[~kept & j.mine.notna()] > 100).all())})", int(j.mine.isna().sum())])
    L.append(md_table(["dataset", "candidates", "every kept row's key at its saved place", "largest score difference",
                       "molecules whose recorded place this run gives", "molecules placed beyond the 100 kept rows (no recorded place)", "not a candidate"], rows) + "\n")

    # --- 1. the adduct: outcomes and within-formula places by adduct group
    L.append("## 1. The adduct\n")
    L.append("### Outcome by adduct group (library off)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        for gname in GROUPS + ("other adducts only",):
            g = d[d.adduct_group == gname]
            if not len(g):
                continue
            sh = g.outcome.value_counts(normalize=True)
            rows.append([name, gname, len(g), fmt_b(boot(g.rr), 3)] + [f"{100 * sh.get(o, 0):.0f} %" for o in OUTCOMES])
        g1, g0 = d[d.adduct_group == "poorly read adducts only"], d[d.adduct_group == "well-read adducts only"]
        if len(g1) and len(g0):
            m_, lo, hi = boot_diff(g1.rr, g0.rr)
            rows.append([name, "difference: poorly read only minus well-read only", "", fmt(m_, lo, hi, d=3)] + [""] * len(OUTCOMES))
    L.append(md_table(["dataset", "adduct group", "molecules", "MRR@25 [95 % interval]", *OUTCOMES], rows) + "\n")

    L.append("### Outcome by adduct (molecules whose spectra are all of one adduct)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & ~M.adduct_set.fillna("").str.contains(r" \+ ", regex=True)]
        for ad, g in d.groupby("adduct_set"):
            sh = g.outcome.value_counts(normalize=True)
            rows.append([name, ad, len(g), fmt_b(boot(g.rr), 3), f"{100 * sh.get(OUTCOMES[0], 0):.0f} %",
                         f"{100 * (sh.get(OUTCOMES[1], 0) + sh.get(OUTCOMES[2], 0)):.0f} %", f"{100 * (1 - sh.get(OUTCOMES[0], 0) - sh.get(OUTCOMES[1], 0) - sh.get(OUTCOMES[2], 0)):.0f} %",
                         fmt_b(boot(g.pct_cosine)), fmt_b(boot(g.pct_glacier)), fmt_b(boot(g.pct_frag)), fmt_b(boot(g.pct_ana)), fmt_b(boot(g.pct_prior)),
                         fmt(g.fragment_peaks_mean.median(), d=0)])
    L.append(md_table(["dataset", "adduct", "molecules", "MRR@25", "first", "places 2 to 25", "beyond 25 or absent",
                       "ranker cosine", "GLACIER", "fragment", "analogue", "prior", "fragment peaks per spectrum (median)"], rows))
    L.append("\nThe columns from 'ranker cosine' to 'prior': the answer's mean within-formula place by that term alone (0 first, 1 last, 0.5 "
             "random), with its 95 % interval, over the molecules whose answer is shortlisted with at least one isomer.\n")

    L.append("### The answer's within-formula place by each term alone, by adduct group\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        for gname in GROUPS:
            g = d[d.adduct_group == gname]
            if not len(g):
                continue
            rows.append([name, gname, int(g.pct_score.notna().sum())] + [fmt_b(boot(g["pct_" + k])) for k in TERMS])
        g1, g0 = d[d.adduct_group == "poorly read adducts only"], d[d.adduct_group == "well-read adducts only"]
        if len(g1) and len(g0):
            rows.append([name, "difference: poorly read only minus well-read only", ""] + [fmt(*boot_diff(g1["pct_" + k], g0["pct_" + k])) for k in TERMS])
    L.append(md_table(["dataset", "adduct group", "molecules", *TERMS.values()], rows))
    L.append("\nMean within-formula place (0 first, 1 last, 0.5 random) [95 % interval]. GLACIER's mean is over the molecules it scores: "
             "it scores none whose spectra are all [M+Na]+ or [M+K]+.\n")

    L.append("### Per spectrum: the answer's within-formula place by each spectral term read on one spectrum alone\n")
    rows = []
    for ds, name in DATASETS.items():
        d = P[P.dataset == ds]
        for ad, g in d.groupby("adduct"):
            rows.append([name, ad, len(g), g.molecule_id.nunique()] + [fmt_b(boot(g["pct_" + k])) for k in ("cosine", "sim67", "sim50", "final30", "glacier", "frag")]
                        + [fmt(g.n_fragment_peaks.median(), d=0), fmt(g.precursor_share.median(), d=2)])
    L.append(md_table(["dataset", "spectrum's adduct", "spectra", "molecules", "ranker cosine", "sim67", "sim50", "final30", "GLACIER", "fragment",
                       "fragment peaks (median)", "precursor's share of the intensity (median)"], rows))
    L.append("\nIntervals: bootstrap over spectra (a molecule's spectra are not independent; the per-molecule tables above are the ones to draw "
             "conclusions from).\n")

    L.append("### The same molecule's well-read and poorly read spectra (molecules with both)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = P[(P.dataset == ds) & (P.adduct_group == "both")]
        if not len(d):
            continue
        for k in ("cosine", "glacier", "frag"):
            w = d[~d.poor & d.adduct.isin(WELL)].groupby("molecule_id")["pct_" + k].mean()
            p = d[d.poor].groupby("molecule_id")["pct_" + k].mean()
            j = pd.concat([w.rename("w"), p.rename("p")], axis=1).dropna()
            rows.append([name, TERMS[k], len(j), fmt(j.w.mean()), fmt(j.p.mean()), fmt_b(boot(j.p - j.w))])
    L.append(md_table(["dataset", "term", "molecules", "well-read spectra: mean place", "poorly read spectra: mean place",
                       "paired difference, poorly read minus well-read [95 % interval]"], rows))
    L.append("\nEach spectrum read alone, then the mean over the molecule's spectra of each kind; the difference is paired by molecule.\n")

    L.append("### The ranker's adduct input: the same spectra read under another adduct token (a diagnostic, not a fix)\n")
    rows = []
    for ds, name in DATASETS.items():
        f = OUT / f"{ds}_token_pairs.parquet"
        if not f.exists():
            rows.append([name, "not measured"] + [""] * 8)
            continue
        tp = pd.read_parquet(f)
        cap = pd.read_parquet(OUT / f"{ds}_all.parquet", columns=["formula_key", "is_answer", "rank"])
        cap["row"] = np.arange(len(cap))
        tp = tp.merge(cap[["row", "formula_key", "is_answer"]], on="row")
        spec = pd.read_parquet(OUT / f"{ds}_spectra.parquet")[["molecule_id", "position", "adduct"]]
        out = []
        for (m, pos, v), g in tp.groupby(["molecule_id", "position", "variant"]):
            a = g[g.is_answer]
            if not len(a):
                continue
            iso = g[g.formula_key == a.formula_key.iloc[0]]
            out.append((m, pos, v, pct(iso.cos_mean.to_numpy(float), float(a.cos_mean.iloc[0])),
                        *(pct(iso[c].to_numpy(float), float(a[c].iloc[0])) for c in ("cos_sim67", "cos_sim50", "cos_final30"))))
        o = pd.DataFrame(out, columns=["molecule_id", "position", "variant", "p", "p67", "p50", "p30"]).merge(spec, on=["molecule_id", "position"])
        w = o.pivot_table(index=["molecule_id", "position", "adduct"], columns="variant", values=["p", "p30"]).reset_index()
        w.columns = ["_".join(c).strip("_") for c in w.columns]
        for ad, g in w.groupby("adduct"):
            if len(g) < 3:
                continue
            per_m = g.groupby("molecule_id")[["p_as_read", "p_unknown", "p_protonated", "p_intact", "p30_as_read", "p30_protonated"]].mean()
            rows.append([name, ad, len(g), len(per_m), fmt(per_m.p_as_read.mean()),
                         fmt_b(boot((per_m.p_unknown - per_m.p_as_read).to_numpy())),
                         fmt_b(boot((per_m.p_protonated - per_m.p_as_read).to_numpy())),
                         fmt_b(boot((per_m.p_intact - per_m.p_as_read).to_numpy())) if ad in ("[M+NH4]+", "[M+CH2O2-H]-", "[M+Cl]-") else "",
                         fmt(per_m.p30_as_read.mean()), fmt_b(boot((per_m.p30_protonated - per_m.p30_as_read).to_numpy()))])
    L.append(md_table(["dataset", "spectrum's adduct", "spectra", "molecules", "ranker cosine place as read", "token `unknown` minus as read",
                       "token of the protonated or deprotonated molecule minus as read", "as the intact ion minus as read",
                       "final30 alone as read", "final30: protonated token minus as read"], rows))
    L.append("\nThe answer's within-formula place by the mean of the three checkpoints' cosines on one spectrum, the spectrum embedded with "
             "its own adduct token (as read), with `unknown`, with [M+H]+ or [M-H]- by mode (peaks and precursor kept), or as the intact molecule's "
             "ion ([M+NH4]+ as [M+H]+, the formate adduct and [M+Cl]- as [M-H]-, the precursor moved and the peaks above it dropped). Negative is "
             "better. Differences paired by molecule (each molecule's spectra of that adduct averaged).\n")

    L.append("### Which spectrum decides when a molecule has both? (each term pooled as the score pools it)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & (M.adduct_group == "both")]
        for k, lab in (("cosine", "ranker cosine (adduct-weighted mean: 1 for [M+H]+ and [M-H]-, 0.4 [M+NH4]+, 0.3 formate, 0.2 [M+Na]+, [M+K]+, [M+Cl]-)"),
                       ("glacier", "GLACIER (plain mean over the spectra it compares; [M+Na]+ and [M+K]+ left out)"), ("frag", "fragment (plain mean over usable spectra)")):
            c_all, c_w, c_p = f"mix_{k}_all", f"mix_{k}_well", f"mix_{k}_poor"
            if c_all not in d:
                continue
            g = d[d[c_all].notna() & d[c_w].notna() & d[c_p].notna()]
            if not len(g):
                continue
            rows.append([name, lab, len(g), fmt(g[c_all].mean()), fmt(g[c_w].mean()), fmt(g[c_p].mean()), fmt_b(boot(np.abs(g[c_all] - g[c_w]))),
                         fmt_b(boot(np.abs(g[c_all] - g[c_p])))])
    L.append(md_table(["dataset", "term", "molecules", "all spectra: mean place", "well-read spectra only", "poorly read spectra only",
                       "|all - well-read only| (mean)", "|all - poorly read only| (mean)"], rows) + "\n")

    # --- 1b. the lost score
    L.append("### The lost score by adduct group\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        lost = (1 - d.rr).sum()
        for gname in GROUPS + ("other adducts only",):
            g = d[d.adduct_group == gname]
            if len(g):
                rows.append([name, gname, len(g), f"{100 * len(g) / len(d):.0f} %", f"{(1 - g.rr).sum():.1f}", f"{100 * (1 - g.rr).sum() / lost:.0f} %",
                             fmt(1 - g.rr.mean(), d=3)])
        rows.append([name, "all", len(d), "100 %", f"{lost:.1f}", "100 %", fmt(1 - d.rr.mean(), d=3)])
    L.append(md_table(["dataset", "adduct group", "molecules", "share of molecules", "lost score (sum of 1 - reciprocal place)", "share of the lost score",
                       "lost score per molecule"], rows))
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        p_, w_ = d[d.adduct_group == "poorly read adducts only"], d[d.adduct_group == "well-read adducts only"]
        if len(p_) and len(w_):
            m_, lo, hi = boot_diff(1 - p_.rr, 1 - w_.rr)
            lost = (1 - d.rr).sum()
            rows.append([name, len(p_), fmt(m_, lo, hi, d=3), f"{len(p_) * m_:.1f} [{len(p_) * lo:.1f}, {len(p_) * hi:.1f}]",
                         f"{100 * len(p_) * m_ / lost:.0f} % [{100 * len(p_) * lo / lost:.0f}, {100 * len(p_) * hi / lost:.0f}]",
                         fmt(len(p_) * m_ / len(d), d=3)])
    L.append("\nThe excess: what the poorly read molecules lose beyond the well-read molecules' rate.\n")
    L.append(md_table(["dataset", "molecules of poorly read adducts only", "lost score per molecule beyond the well-read ones",
                       "excess lost score", "share of the dataset's lost score", "MRR@25 the dataset would gain at the well-read rate"], rows) + "\n")

    L.append("### CASMI 2022 transfer: what else differs between the adduct groups (possible markers)\n")
    d = M[M.dataset == "casmi2022_transfer"]
    rows = []
    for gname in ("well-read adducts only", "poorly read adducts only"):
        g = d[d.adduct_group == gname]
        rows.append([gname, len(g), fmt(g.precursor_mz.median(), d=0), fmt(g.n_isomers_all.median(), d=0), fmt(g.n_isomers_shortlisted.median(), d=0),
                     f"{100 * g.answer_annotated.astype(float).mean():.0f} %", fmt(g.fragment_peaks_mean.median(), d=0), fmt(g.pct_prior.mean()),
                     f"{100 * (g.stratum == 'the other 95').mean():.0f} %"])
    L.append(md_table(["adduct group", "molecules", "precursor m/z (median)", "candidates of the answer's formula (median)",
                       "of them shortlisted (median)", "annotated answer", "fragment peaks per spectrum (median)", "prior's place (mean)",
                       "seen by the ranker or with a reference left"], rows) + "\n")

    # --- strata of CASMI 2022 and 2017
    L.append("### By stratum\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        for s_, g in d.groupby("stratum"):
            for gname in GROUPS:
                h = g[g.adduct_group == gname]
                if len(h):
                    rows.append([name, s_, gname, len(h), fmt_b(boot(h.rr), 3), fmt_b(boot(h.pct_cosine)), fmt_b(boot(h.pct_glacier)), fmt_b(boot(h.pct_frag))])
            p_, w_ = g[g.adduct_group == "poorly read adducts only"], g[g.adduct_group == "well-read adducts only"]
            if len(p_) and len(w_):
                rows.append([name, s_, "difference: poorly read only minus well-read only", "", fmt(*boot_diff(p_.rr, w_.rr), d=3),
                             fmt(*boot_diff(p_.pct_cosine, w_.pct_cosine)), fmt(*boot_diff(p_.pct_glacier, w_.pct_glacier)), fmt(*boot_diff(p_.pct_frag, w_.pct_frag))])
    L.append(md_table(["dataset", "stratum", "adduct group", "molecules", "MRR@25", "ranker cosine place", "GLACIER place", "fragment place"], rows) + "\n")

    # --- 2. content
    L.append("## 2. The spectrum's content\n")
    L.append("### Content by spectrum adduct\n")
    rows = []
    for ds, name in DATASETS.items():
        s = pd.read_parquet(OUT / f"{ds}_spectra.parquet")
        for ad, g in s.groupby("adduct"):
            rows.append([name, ad, len(g), fmt(g.n_peaks.median(), d=0), fmt(g.n_fragment_peaks.median(), d=0), fmt(g.fragment_scorer_peaks.median(), d=0),
                         fmt(g.precursor_share.median()), fmt(g.above_fragment_region_share.median()), fmt(g.fragment_scorer_intact_weight.mean()),
                         fmt(g.precursor_mz.median(), d=0), fmt(g.energy_max.median(), d=0) if g.energy_max.notna().any() else "not recorded"])
    L.append(md_table(["dataset", "adduct", "spectra", "peaks (median)", "fragment peaks (median)", "peaks the fragment scorer keeps (median)",
                       "precursor's share of the intensity (median)", "share above the fragment region (median)",
                       "fragment scorer's weight on the intact ion (mean)", "precursor m/z (median)", "highest collision energy, eV (median)"], rows))
    L.append("\nFragment peaks: at or above 1 % of the base peak and below the intact molecule's ion minus 1.5 Da (the [M+H]+ of an [M+NH4]+ "
             "spectrum, the [M-H]- of a formate or chloride spectrum). The share above the fragment region holds the precursor and the intact ion.\n")

    L.append("### Does the place depend on the content once the adduct is held? (per spectrum, linear fits)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = P[P.dataset == ds].copy()
        d["log_frag_peaks"] = np.log1p(d.n_fragment_peaks)
        d["above"] = d.above_fragment_region_share
        d["mz100"] = d.precursor_mz / 100
        for k in ("cosine", "glacier", "frag"):
            base = ["log_frag_peaks", "above", "mz100"]
            if d.poor.any() and (~d.poor).any():
                X0 = np.column_stack([np.ones(len(d)), d.poor.astype(float)])
                b0, lo0, hi0, n0, g0 = ols_boot(d["pct_" + k], X0, d.molecule_id.values)
                X = np.column_stack([np.ones(len(d)), d.poor.astype(float), d[base].to_numpy(float)])
                b1, lo1, hi1, n1, g1 = ols_boot(d["pct_" + k], X, d.molecule_id.values)
                rows.append([name, TERMS[k], n1, g1, fmt(b0[1], lo0[1], hi0[1]), fmt(b1[1], lo1[1], hi1[1])]
                            + [fmt(b1[i], lo1[i], hi1[i], d=3) for i in (2, 3, 4)])
            else:
                X = np.column_stack([np.ones(len(d)), d[base].to_numpy(float)])
                b1, lo1, hi1, n1, g1 = ols_boot(d["pct_" + k], X, d.molecule_id.values)
                rows.append([name, TERMS[k], n1, g1, "no poorly read adduct", "no poorly read adduct"] + [fmt(b1[i], lo1[i], hi1[i], d=3) for i in (1, 2, 3)])
    L.append(md_table(["dataset", "term", "spectra", "molecules", "poorly read adduct: effect alone", "poorly read adduct: effect with the content held",
                       "log(1 + fragment peaks)", "share above the fragment region", "precursor m/z / 100"], rows))
    L.append("\nCoefficients of a linear fit of the answer's within-formula place (0 first, 1 last) on one spectrum; positive is worse; "
             "intervals by bootstrap over molecules.\n")
    rows = []
    for ds, name in DATASETS.items():
        d = P[P.dataset == ds].copy()
        d["log_frag_peaks"] = np.log1p(d.n_fragment_peaks)
        d["above"] = d.above_fragment_region_share
        for k in ("cosine", "glacier", "frag"):
            e = d[np.isfinite(d["pct_" + k])]
            e = e[e.groupby("molecule_id").poor.transform("nunique") == 2]  # molecules with spectra of both kinds
            if e.molecule_id.nunique() < 5:
                continue
            cols = ["poor", "log_frag_peaks", "above"]
            y = e["pct_" + k] - e.groupby("molecule_id")["pct_" + k].transform("mean")
            X = np.column_stack([(e[c].astype(float) - e.groupby("molecule_id")[c].transform("mean").astype(float)).to_numpy() for c in cols])
            b, lo, hi, n, g = ols_boot(y, X, e.molecule_id.values)
            b0, lo0, hi0, _, _ = ols_boot(y, X[:, :1], e.molecule_id.values)
            rows.append([name, TERMS[k], n, g, fmt(b0[0], lo0[0], hi0[0]), fmt(b[0], lo[0], hi[0]), fmt(b[1], lo[1], hi[1], d=3), fmt(b[2], lo[2], hi[2], d=3)])
    L.append("\nWithin the molecule (molecules with spectra of both kinds; each molecule's mean taken out, so the compound is held):\n")
    L.append(md_table(["dataset", "term", "spectra", "molecules", "poorly read adduct: effect alone", "with the content held", "log(1 + fragment peaks)",
                       "share above the fragment region"], rows) + "\n")

    L.append("### Outcome by the number of spectra (per molecule)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.n_spectra.notna()]
        for (gname, n), g in d.groupby(["adduct_group", "n_spectra"]):
            if len(g) >= 5:
                rows.append([name, gname, int(n), len(g), fmt_b(boot(g.rr), 3), fmt_b(boot(g.pct_cosine)), fmt_b(boot(g.pct_glacier)), fmt_b(boot(g.pct_frag)),
                             ", ".join(f"{k} ({v})" for k, v in g.modes.value_counts().sort_index().items())])
    L.append(md_table(["dataset", "adduct group", "spectra", "molecules", "MRR@25", "ranker cosine place", "GLACIER place", "fragment place", "modes of the molecules (+, -, or both)"], rows))
    L.append("\nGroups of at least 5 molecules. CASMI 2022 transfer has three spectra for 455 of its molecules, all of one adduct; CASMI 2017's "
             "two-spectrum molecules have one spectrum of each mode.\n")

    L.append("### Outcome by fragment-peak tertile, adduct group held (per molecule)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.fragment_peaks_mean.notna()].copy()
        cuts = np.quantile(d.fragment_peaks_mean, [1 / 3, 2 / 3])
        d["tertile"] = np.digitize(d.fragment_peaks_mean, cuts)
        lab = {0: f"fewest (up to {cuts[0]:.0f})", 1: f"middle ({cuts[0]:.0f} to {cuts[1]:.0f})", 2: f"most (above {cuts[1]:.0f})"}
        for gname in GROUPS:
            for t_ in (0, 1, 2):
                g = d[(d.adduct_group == gname) & (d.tertile == t_)]
                if len(g):
                    rows.append([name, gname, lab[t_], len(g), fmt_b(boot(g.rr), 3), fmt_b(boot(g.pct_cosine)), fmt_b(boot(g.pct_glacier)), fmt_b(boot(g.pct_frag))])
    L.append(md_table(["dataset", "adduct group", "fragment peaks per spectrum (tertile of the dataset)", "molecules", "MRR@25", "ranker cosine place",
                       "GLACIER place", "fragment place"], rows))
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.fragment_peaks_mean.notna()].copy()
        cuts = np.quantile(d.fragment_peaks_mean, [1 / 3, 2 / 3])
        d["tertile"] = np.digitize(d.fragment_peaks_mean, cuts)
        for t_, lab in ((0, "fewest"), (1, "middle"), (2, "most")):
            p_ = d[(d.adduct_group == "poorly read adducts only") & (d.tertile == t_)]
            w_ = d[(d.adduct_group == "well-read adducts only") & (d.tertile == t_)]
            if len(p_) >= 5 and len(w_) >= 5:
                rows.append([name, lab, len(p_), len(w_), fmt(*boot_diff(p_.rr, w_.rr), d=3), fmt(*boot_diff(p_.pct_cosine, w_.pct_cosine)),
                             fmt(*boot_diff(p_.pct_glacier, w_.pct_glacier))])
    L.append("\nThe difference, poorly read adducts only minus well-read adducts only, at the same fragment-peak tertile:\n")
    L.append(md_table(["dataset", "tertile", "poorly read molecules", "well-read molecules", "MRR@25 difference", "ranker cosine place difference",
                       "GLACIER place difference"], rows) + "\n")

    if M.energy_max.notna().any():
        L.append("### Collision energy (CASMI 2017 and Enveda natural products; not recorded for CASMI 2022 transfer)\n")
        rows = []
        for ds, name in DATASETS.items():
            d = P[(P.dataset == ds) & P.energy_max.notna()]
            if not len(d):
                continue
            for lo_, hi_ in ((0, 30), (30, 50), (50, 1000)):
                g = d[(d.energy_max >= lo_) & (d.energy_max < hi_)]
                if len(g):
                    rows.append([name, f"{lo_} to {hi_ if hi_ < 1000 else 'more'} eV", len(g), g.molecule_id.nunique(), fmt_b(boot(g.pct_cosine)),
                                 fmt_b(boot(g.pct_glacier)), fmt_b(boot(g.pct_frag)), fmt(g.n_fragment_peaks.median(), d=0)])
        L.append(md_table(["dataset", "highest energy of the spectrum", "spectra", "molecules", "ranker cosine place", "GLACIER place", "fragment place",
                           "fragment peaks (median)"], rows))
        L.append("\nIntervals over spectra.\n")

    # --- 3. distinguishing evidence
    L.append("## 3. Distinguishing evidence: the answer against the candidate placed first (answer at places 2 to 25)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.place.between(2, 25) & M.q3_peaks.notna()]
        if not len(d):
            continue
        none_ = (d.q3_answer_only_peaks + d.q3_first_only_peaks) == 0
        none_w = (d.q3_weight_differs_peaks == 0)
        rows.append([name, len(d), int(d.first_same_formula.sum()), f"{100 * none_.mean():.0f} % ({int(none_.sum())})", f"{100 * none_w.mean():.0f} % ({int(none_w.sum())})",
                     fmt((d.q3_peaks / d.q3_spectra).median(), d=0),
                     fmt((d.q3_answer_only_peaks / d.q3_spectra).median(), d=1), fmt((d.q3_first_only_peaks / d.q3_spectra).median(), d=1),
                     fmt_b(boot(d.q3_answer_only_w)), fmt_b(boot(d.q3_first_only_w)), fmt_b(boot(d.q3_both_w)),
                     fmt_b(boot(d.q3_answer_only_intensity)), fmt_b(boot(d.q3_first_only_intensity)),
                     f"{100 * (d.q3_answer_only_w > d.q3_first_only_w).mean():.0f} %"])
    L.append(md_table(["dataset", "molecules", "first-placed candidate of the answer's formula", "no peak explained by one and not the other",
                       "no peak explained differently at all", "kept peaks per spectrum (median)", "peaks only the answer explains, per spectrum (median)",
                       "peaks only the first explains, per spectrum (median)", "weight only the answer explains (mean)", "weight only the first explains (mean)",
                       "weight both explain (mean)", "intensity only the answer explains (mean)", "intensity only the first explains (mean)",
                       "molecules where the answer explains more weight alone than the first"], rows))
    L.append("\nWeight: the fragment scorer's peak weight (square-root intensity, summing to 1 over a spectrum's kept peaks), per spectrum, "
             "averaged over the molecule's usable spectra. Intensity: the peak's share of the spectrum's raw intensity.\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.place.between(2, 25) & M.q3_peaks.notna()]
        if not len(d):
            continue
        none_ = (d.q3_answer_only_peaks + d.q3_first_only_peaks) == 0
        rows.append([name, len(d), fmt_b(boot(d.gap_fragment)), f"{100 * (d.gap_fragment > 0).mean():.0f} %", f"{100 * (d.gap_fragment < 0).mean():.0f} %",
                     f"{100 * (d.gap_fragment == 0).mean():.0f} %", fmt_b(boot(d.gap_score)), fmt_b(boot(d.gap_spectral)), fmt_b(boot(d.gap_simulated)),
                     fmt_b(boot(d.gap_analogue)), fmt_b(boot(d.gap_prior)), fmt_b(boot(d.gap_score[none_]))])
    L.append(md_table(["dataset", "molecules", "fragment term: first minus answer (score units)", "favours the first", "favours the answer", "level",
                       "whole lead of the first", "of it: ranker cosine", "GLACIER", "analogue", "prior", "whole lead where no peak tells them apart"], rows) + "\n")

    L.append("### The answer and its isomers share the explained peaks (every molecule with a shortlisted answer)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[(M.dataset == ds) & M.q3_peaks.notna()]
        for lab, g in (("all", d), ("answer first", d[d.place == 1]), ("answer beaten (places 2 to 25)", d[d.place.between(2, 25)])):
            if len(g):
                rows.append([name, lab, len(g), fmt_b(boot(g.q3_answer_explained_w)), fmt_b(boot(g.q3_answer_explained_intensity)),
                             fmt_b(boot(g.q3_isomers_share_on_answer_peaks)), fmt_b(boot(g.q3_some_isomer_explains_answer_peaks))])
    L.append(md_table(["dataset", "molecules", "n", "weight the answer explains", "intensity the answer explains",
                       "share of the isomers that explain the answer's explained peaks (weighted)", "the answer's explained weight that some isomer also explains"], rows) + "\n")

    L.append("### The lost score these findings touch\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        lost = (1 - d.rr).sum()
        b = d[d.place.between(2, 25)]
        nd = b[(b.q3_answer_only_peaks + b.q3_first_only_peaks) == 0]
        p_, w_ = d[d.adduct_group == "poorly read adducts only"], d[d.adduct_group == "well-read adducts only"]
        neg, pos = d[d.modes == "-"], d[d.modes == "+"]
        rows.append([name, len(d), f"{lost:.1f}", f"{100 * (1 - b.rr).sum() / lost:.0f} % ({len(b)})", f"{100 * (1 - nd.rr).sum() / lost:.0f} % ({len(nd)})",
                     f"{100 * (1 - p_.rr).sum() / lost:.0f} % ({len(p_)})",
                     f"{100 * len(p_) * (w_.rr.mean() - p_.rr.mean()) / lost:.0f} %" if len(p_) and len(w_) else "none",
                     f"{100 * (1 - neg.rr).sum() / lost:.0f} % ({len(neg)})",
                     f"{100 * len(neg) * (pos.rr.mean() - neg.rr.mean()) / lost:.0f} %" if len(neg) and len(pos) else "none"])
    L.append(md_table(["dataset", "molecules", "lost score (sum of 1 - reciprocal place)", "answer beaten at places 2 to 25",
                       "of them, no peak tells the answer from the first", "poorly read adducts only", "their excess over the well-read rate",
                       "negative mode only", "its excess over the positive-only rate"], rows))
    L.append("\nEach cell: the share of the dataset's lost score on those molecules (their number). The groups overlap; an excess is what "
             "the group loses beyond the comparison group's rate, the part a cause of that group could account for.\n")

    # --- 4. the ceiling
    L.append("## 4. The ceiling from real spectra (the query's own twins hidden)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        h = d[d.q4_answer_has_reference]
        rows.append([name, len(d), len(h), int((d.q4_answer_references_same_adduct.fillna(0) > 0).sum()),
                     fmt_b(boot(h.q4_answer_cosine_any)), fmt_b(boot(h.q4_answer_cosine_same_adduct)), fmt_b(boot(h.q4_answer_cosine_same_adduct_instrument)),
                     fmt_b(boot(h.q4_answer_entropy_same_adduct)), fmt_b(boot(h.q4_answer_glacier_style_same_adduct)),
                     fmt_b(boot(h.answer_glacier_cosine[h.q4_answer_glacier_style_same_adduct.notna()]))])
    L.append(md_table(["dataset", "molecules", "answer with a reference spectrum (any adduct)", "under the query's adduct",
                       "best cosine, any adduct (mean)", "best cosine, same adduct", "best cosine, same adduct and instrument class",
                       "best entropy similarity, same adduct", "GLACIER's comparison with the real spectrum, same adduct",
                       "GLACIER's comparison with its simulation of the answer (the same molecules)"], rows))
    L.append("\nPer query spectrum, the best over the answer's reference spectra, then the mean over the molecule's spectra; the mean over molecules [95 % interval].\n")

    L.append("### Real reference spectra by adduct and instrument match (pairs of a query spectrum and the answer's reference spectra)\n")
    rows = []
    for ds, name in DATASETS.items():
        r = R[(R.dataset == ds) & R.is_answer]
        for (sa, si), g in r.groupby(["same_adduct", "same_instrument"]):
            best = g.groupby(["molecule_id", "position"])[["cosine", "entropy", "glacier_style"]].max()
            rows.append([name, "same" if sa else "other", "same" if si else "other", len(g), g.molecule_id.nunique(), fmt(best.cosine.median()),
                         fmt(best.entropy.median()), fmt(best.glacier_style.median()), f"{100 * (best.cosine >= 0.7).mean():.0f} %"])
    L.append(md_table(["dataset", "adduct", "instrument class", "pairs", "molecules", "best cosine per query spectrum (median)", "best entropy (median)",
                       "GLACIER's comparison (median)", "best cosine at 0.7 or more"], rows) + "\n")

    L.append("### What a perfect [M+H]+ simulation can read of each adduct (GLACIER's term's own comparison, the query's twins hidden)\n")
    rows = []
    for ds, name in DATASETS.items():
        r = R[R.dataset == ds]
        for qa, g in r.groupby("query_adduct"):
            a = g[g.is_answer]
            mh = a[a.ref_adduct == "[M+H]+"].groupby(["molecule_id", "position"]).glacier_term_from_mh.max()
            same = a[a.same_adduct].groupby(["molecule_id", "position"]).glacier_style.max()
            j = pd.concat([mh.rename("mh"), same.rename("same")], axis=1).dropna()
            # per query spectrum: the answer first among the candidates with an [M+H]+ reference, by the term's comparison with it
            c = g[g.ref_adduct == "[M+H]+"].groupby(["molecule_id", "position", "key"]).agg(v=("glacier_term_from_mh", "max"), ans=("is_answer", "first"))
            firsts, n_first = [], 0
            for (m, pos), h in c.groupby(level=[0, 1]):
                if h.ans.any() and len(h) >= 2 and np.isfinite(h.v).all():
                    av = float(h.v[h.ans].iloc[0])
                    firsts.append(float((h.v > av).sum() == 0 and (h.v == av).sum() == 1))
            cs = g[g.same_adduct].groupby(["molecule_id", "position", "key"]).agg(v=("glacier_style", "max"), ans=("is_answer", "first"))
            firsts_s = []
            for (m, pos), h in cs.groupby(level=[0, 1]):
                if h.ans.any() and len(h) >= 2 and np.isfinite(h.v).all():
                    av = float(h.v[h.ans].iloc[0])
                    firsts_s.append(float((h.v > av).sum() == 0 and (h.v == av).sum() == 1))
            cc = g[g.same_adduct].groupby(["molecule_id", "position", "key"]).agg(v=("cosine", "max"), ans=("is_answer", "first"))
            firsts_c = []
            for (m, pos), h in cc.groupby(level=[0, 1]):
                if h.ans.any() and len(h) >= 2 and np.isfinite(h.v).all():
                    av = float(h.v[h.ans].iloc[0])
                    firsts_c.append(float((h.v > av).sum() == 0 and (h.v == av).sum() == 1))
            if len(mh) or len(same) or firsts_c:
                rows.append([name, qa, len(mh), mh.index.get_level_values(0).nunique() if len(mh) else 0, fmt(mh.mean()), fmt(same.mean()), len(j),
                             fmt_b(boot((j.same - j.mh).to_numpy())) if len(j) else "not measured",
                             f"{100 * np.mean(firsts):.0f} % ({len(firsts)})" if firsts else "not measured",
                             f"{100 * np.mean(firsts_s):.0f} % ({len(firsts_s)})" if firsts_s else "not measured",
                             f"{100 * np.mean(firsts_c):.0f} % ({len(firsts_c)})" if firsts_c else "not measured"])
    L.append(md_table(["dataset", "query adduct", "query spectra with an [M+H]+ reference of the answer", "molecules",
                       "best comparison with an [M+H]+ reference, as the term reads it (mean)", "best comparison with a reference of the query's own adduct (mean)",
                       "spectra with both", "own adduct minus [M+H]+ (paired, per spectrum)", "answer first by its [M+H]+ references (query spectra)",
                       "answer first by references of the query's adduct (query spectra)",
                       "the same by the plain cosine (every adduct read)"], rows))
    L.append("\nGLACIER's term compares every comparable query spectrum with an [M+H]+ simulation (moved by -2 protons for a negative-mode query) "
             "and leaves [M+Na]+ and [M+K]+ out. Here a real [M+H]+ spectrum of each candidate stands in for the simulation: the best a perfect "
             "[M+H]+ simulator could do under the term's rule. Intervals over spectra.\n")

    L.append("### Would ranking by real reference spectra put the answer first among its formula's candidates that have one?\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        for lab in ("same_adduct", "same_mode"):
            for k in ("cosine", "entropy", "glacier_style"):
                c = f"q4_rank_{k}_{lab}"
                if c not in d:
                    continue
                g = d[d[c].notna()]
                if not len(g):
                    rows.append([name, lab.replace("_", " "), k, 0, "not measured", "", "", ""])
                    continue
                rows.append([name, "the query's adduct" if lab == "same_adduct" else "any adduct of the query's mode", k.replace("_", " "), len(g),
                             f"{100 * (g[c] == 1).mean():.0f} %", fmt(g[f"q4_n_with_reference_{lab}"].median(), d=0), f"{100 * (g.place == 1).mean():.0f} %",
                             f"{100 * ((g.place == 1) & (g[c] == 1)).mean():.0f} %"])
    L.append(md_table(["dataset", "reference spectra read", "similarity", "molecules (answer and at least one isomer with a reference)",
                       "answer first by the real spectra", "candidates with a reference (median)", "answer first in the pipeline (library off)",
                       "first in both"], rows) + "\n")

    L.append("### The same candidates, ranked by the pipeline and by real spectra (like for like)\n")
    rows = []
    for ds, name in DATASETS.items():
        d = M[M.dataset == ds]
        for lab, lab_t in (("same_adduct", "the query's adduct"), ("same_mode", "any adduct of the query's mode")):
            g = d[d[f"q4_rank_cosine_{lab}"].notna()] if f"q4_rank_cosine_{lab}" in d else d.iloc[:0]
            if len(g):
                rows.append([name, lab_t, "every candidate of the answer's formula with a reference", len(g), fmt(g[f"q4_n_with_reference_{lab}"].median(), d=0),
                             f"{100 * (g[f'q4_rank_cosine_{lab}'] == 1).mean():.0f} %", f"{100 * (g[f'q4_pipeline_rank_{lab}'] == 1).mean():.0f} %",
                             f"{100 * (g[f'q4_ranker_rank_{lab}'] == 1).mean():.0f} %", "", ""])
            c = f"q4_glacier_rank_{lab}"
            g = d[d[c].notna()] if c in d else d.iloc[:0]
            if len(g):
                rows.append([name, lab_t, "of them, those GLACIER scores", len(g), fmt(g[f"q4_n_glacier_{lab}"].median(), d=0), "", "", "",
                             f"{100 * (g[c] == 1).mean():.0f} %", f"{100 * (g[f'q4_real_glacier_style_rank_{lab}'] == 1).mean():.0f} %"])
    L.append(md_table(["dataset", "reference spectra read", "candidates", "molecules", "candidates per molecule (median)", "answer first by the real spectra (cosine)",
                       "answer first by the pipeline's score", "answer first by the ranker's cosine", "answer first by GLACIER's simulations",
                       "answer first by GLACIER's comparison with the real spectra"], rows))
    L.append("\nThe last two columns hold the comparison of GLACIER's term fixed and change only the spectrum compared: GLACIER's simulation, or a real "
             "reference spectrum of each candidate (a perfect simulator of that spectrum).\n")
    page = PAGE_DIR / "spectrum.md"
    text = page.read_text()
    a, b = text.index(BEGIN) + len(BEGIN), text.index(END)
    body = ("\n" + "\n".join(L)).replace("\n### ", "\n#### ").replace("\n## ", "\n### ")  # one level below the page's "The tables"
    page.write_text(text[:a] + "\n" + body + "\n" + text[b:])
    print(f"wrote the tables into {page} and {PAGE_DIR / 'spectrum_per_molecule.csv'}")


if __name__ == "__main__":
    main()
