"""Which adducts a molecule formed, as evidence about its structure (the branch exp-adduct-propensity).

  describe          the host's timsTOF library (enveda-180) and its natural-product examples: the adduct sets per
                    molecule, and how well a Morgan fingerprint predicts each adduct's presence (logistic regression,
                    5-fold cross-validated by molecule; AUC per adduct), and the transfer from enveda-180 to the
                    natural-product examples.
  train             the model of P(adduct present | structure) per monomer adduct of the test's vocabulary, trained on
                    enveda-180 without any evaluation answer (all six datasets, all folds) and without the held-out list.
  dev               the term t(m) = log P(S | m) added to the vendor set's score of the shortlisted rows, w fitted out of
                    fold (folds 0 to 4); paired against the vendor set.

The cleaned table is read with parquet readers only. Read-only on every build/ but this checkout's.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
OUT = ROOT / "build" / "adduct_propensity"
RECORD = ROOT / "pipeline/results/isomer_rank"
# the test's vocabulary (the placeholder test file holds these seven and no other)
ADDUCTS = {"positive": ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+"], "negative": ["[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]}
ALL = ADDUCTS["positive"] + ADDUCTS["negative"]
NBITS = 2048


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def fingerprints(smiles: list[str]):
    """Morgan radius 2, 2048 bits, binary, as a CSR matrix; a row that does not parse is empty (ok False)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from scipy import sparse
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    indptr, idx, ok = [0], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            ok.append(False)
        else:
            on = list(gen.GetFingerprint(m).GetOnBits())
            idx.extend(on)
            ok.append(True)
        indptr.append(len(idx))
    X = sparse.csr_matrix((np.ones(len(idx), np.float32), np.array(idx, np.int32), np.array(indptr, np.int64)), shape=(len(smiles), NBITS))
    return X, np.array(ok)


def library_labels() -> pd.DataFrame:
    """One row per molecule (inchikey14) of enveda-180 and enveda-np-examples: its SMILES, the modes and adducts it was
    listed under."""
    t = pq.read_table(MAIN / "build/clean/combined.parquet", columns=["ingest_lib", "inchikey14", "normalized_smiles", "ionization_mode", "adduct"],
                      filters=[("ingest_lib", "in", ["enveda-180", "enveda-np-examples"])]).to_pandas()
    t = t[t.inchikey14.notna()]
    g = t.groupby(["ingest_lib", "inchikey14"])
    d = g.normalized_smiles.first().to_frame("smiles")
    sets = g.adduct.agg(lambda x: frozenset(a for a in x if isinstance(a, str)))
    modes = g.ionization_mode.agg(lambda x: frozenset(x))
    d["set"] = sets
    d["modes"] = modes
    for a in ALL + ["[2M+H]+", "[2M+Na]+", "[2M-H]-"]:
        d[a] = d["set"].map(lambda s, a=a: a in s)
    d["positive"] = d.modes.map(lambda s: "positive" in s)
    d["negative"] = d.modes.map(lambda s: "negative" in s)
    return d.reset_index()


def excluded_keys() -> set:
    """Every answer of the six evaluation datasets (all folds) and every structure of the held-out list (inchikey14)."""
    from pipeline.evaluation import catalog
    keys = set()
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress",
               "casmi2022_transfer", "casmi2017"):
        a = catalog.answers(ds)
        keys |= set(a.plain_ik14.dropna()) | set(a.metric_key.dropna())
    held = [x.strip() for x in (MAIN / "legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read_text().splitlines() if x.strip() and not x.startswith("#")]
    t1 = pd.read_parquet(MAIN / "build/benchmark/tier1_answers.parquet")
    col = "molecule_id" if "molecule_id" in t1.columns else t1.columns[0]
    ik = [c for c in t1.columns if "ik14" in c or "inchikey14" in c or c == "metric_key"]
    h = t1[t1[col].isin(set(held))]
    for c in ik:
        keys |= set(h[c].dropna().astype(str))
    log(f"excluded keys: {len(keys):,} (held-out molecules found: {h[col].nunique()} of {len(held)}, columns {ik})")
    return keys


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def describe(a) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    OUT.mkdir(parents=True, exist_ok=True)
    d = library_labels()
    lib = d[d.ingest_lib == "enveda-180"].reset_index(drop=True)
    npx = d[d.ingest_lib == "enveda-np-examples"].reset_index(drop=True)
    log(f"enveda-180 {len(lib):,} molecules, np-examples {len(npx)}")
    res = {"molecules": {"enveda-180": len(lib), "enveda-np-examples": len(npx)}}
    mono = lambda s: "|".join(sorted(x for x in s if x in ALL)) or "(no monomer adduct)"  # noqa: E731
    for name, x in (("enveda-180", lib), ("enveda-np-examples", npx)):
        vc = x.set.map(mono).value_counts()
        res[f"monomer sets, {name}"] = {"distinct": int(len(vc)), "top": {k: int(v) for k, v in vc.head(12).items()}}
        res[f"presence, {name}"] = {c: round(float(x[c].mean()), 4) for c in ALL + ["[2M+H]+", "[2M+Na]+", "[2M-H]-", "positive", "negative"]}
    X, ok = fingerprints(lib.smiles.tolist())
    Xn, okn = fingerprints(npx.smiles.tolist())
    lib, X = lib[ok].reset_index(drop=True), X[ok]
    npx, Xn = npx[okn].reset_index(drop=True), Xn[okn]
    log(f"fingerprints: {X.shape}, unparsed {int((~ok).sum())}")
    targets = ALL + ["positive", "negative", "[2M+Na]+", "[2M+H]+"]
    cv = {}
    kf = KFold(5, shuffle=True, random_state=0)
    for c in targets:
        y = lib[c].to_numpy(bool)
        if y.sum() < 50:
            cv[c] = {"positives": int(y.sum())}
            continue
        p = np.zeros(len(y))
        for tr, te in kf.split(X):
            m = LogisticRegression(C=0.1, max_iter=300, solver="liblinear")
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        m = LogisticRegression(C=0.1, max_iter=300, solver="liblinear").fit(X, y)
        yn = npx[c].to_numpy(bool)
        cv[c] = {"positives": int(y.sum()), "share": round(float(y.mean()), 4), "auc_cv_enveda180": round(auc(y, p), 4),
                 "auc_transfer_np_examples": round(auc(yn, m.predict_proba(Xn)[:, 1]), 4), "np_examples_positives": int(yn.sum())}
        log(f"{c}: {cv[c]}")
    res["auc"] = cv
    (OUT / "describe.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ the model

MIN_POSITIVES = 200  # an adduct with fewer positive training molecules gets no model: it adds nothing to t (constant)
MODEL = OUT / "model.npz"


def train(a) -> None:
    """One logistic regression per adduct of the test's vocabulary (and per ion mode), Morgan 2048 bits, on enveda-180
    without the excluded keys. Saved as coefficients (float32): the stage would need only numpy and RDKit."""
    from sklearn.linear_model import LogisticRegression
    OUT.mkdir(parents=True, exist_ok=True)
    d = library_labels()
    lib = d[d.ingest_lib == "enveda-180"].reset_index(drop=True)
    ex = excluded_keys()
    keep = ~lib.inchikey14.isin(ex)
    log(f"enveda-180: {len(lib):,} molecules, {int((~keep).sum()):,} excluded (evaluation answers, held-out list)")
    lib = lib[keep].reset_index(drop=True)
    X, ok = fingerprints(lib.smiles.tolist())
    lib, X = lib[ok].reset_index(drop=True), X[ok]
    names, coef, icpt, info = [], [], [], {}
    for c in ALL + ["positive", "negative"]:
        y = lib[c].to_numpy(bool)
        info[c] = {"positives": int(y.sum()), "share": round(float(y.mean()), 4)}
        if y.sum() < MIN_POSITIVES:
            info[c]["model"] = "none (fewer than %d positives): constant, adds nothing" % MIN_POSITIVES
            continue
        m = LogisticRegression(C=0.1, max_iter=300, solver="liblinear").fit(X, y)
        names.append(c)
        coef.append(m.coef_[0].astype(np.float32))
        icpt.append(np.float32(m.intercept_[0]))
        log(f"{c}: {info[c]}")
    np.savez(MODEL, names=np.array(names), coef=np.stack(coef), intercept=np.array(icpt), nbits=NBITS)
    (OUT / "model.json").write_text(json.dumps({"training_molecules": len(lib), "excluded": int((~keep).sum()), "adducts": info,
                                                "file_bytes": MODEL.stat().st_size}, indent=1) + "\n")
    log(f"wrote {MODEL} ({MODEL.stat().st_size:,} bytes)")


def load_model(path: Path = MODEL) -> dict:
    z = np.load(path)
    return {"names": [str(x) for x in z["names"]], "coef": z["coef"].astype(np.float64), "intercept": z["intercept"].astype(np.float64)}


def log_probs(model: dict, smiles: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """log p and log(1 - p) per adduct of the model, per SMILES."""
    X, ok = fingerprints(smiles)
    z = X @ model["coef"].T + model["intercept"]
    lp = -np.logaddexp(0, -z)
    lq = -np.logaddexp(0, z)
    cols = {}
    for i, n in enumerate(model["names"]):
        cols[f"lp|{n}"] = lp[:, i]
        cols[f"lq|{n}"] = lq[:, i]
    return pd.DataFrame(cols), ok


def query_sets(ds: str) -> pd.DataFrame:
    """Per query molecule of the reading's view: the adducts and the ion modes of its spectra."""
    from pipeline.evaluation import catalog
    q = pq.read_table(catalog.query_path(ds), columns=["molecule_id", "adduct", "ionization_mode"]).to_pandas()
    g = q.groupby("molecule_id")
    return pd.DataFrame({"adducts": g.adduct.agg(lambda x: frozenset(a for a in x if isinstance(a, str))),
                         "modes": g.ionization_mode.agg(lambda x: frozenset(m for m in x if isinstance(m, str)))})


VARIANTS = ("query_modes", "both_modes")


def term(lpq: pd.DataFrame, model: dict, adducts: frozenset, modes: frozenset, variant: str) -> np.ndarray:
    """t = sum over the modelled adducts of log p (observed) or log(1 - p) (not observed).
    query_modes: the adducts of the query's own ion modes only. both_modes: every modelled adduct of both modes, and
    the presence of each ion mode. An adduct outside the vocabulary or without a model adds nothing."""
    t = np.zeros(len(lpq))
    if not modes:  # a query without ion mode or adduct (TIMS Bench plant standards): nothing is known
        return t
    use_modes = set(modes) if variant == "query_modes" else {"positive", "negative"}
    for mode in use_modes:
        for a in ADDUCTS.get(mode, []):
            if a in model["names"]:
                t += lpq[f"lp|{a}"].to_numpy() if a in adducts else lpq[f"lq|{a}"].to_numpy()
    if variant == "both_modes":
        for mode in ("positive", "negative"):
            if mode in model["names"]:
                t += lpq[f"lp|{mode}"].to_numpy() if mode in modes else lpq[f"lq|{mode}"].to_numpy()
    return t


# ------------------------------------------------------------------------------------------- the development reading

COMBINED = Path("/home/dean/mass-spec-exp-combined/build/combined")  # the captures (read only)
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
FOLDS = ("0", "1", "2", "3", "4")
RULE = ("Written before any external reading (18 November 2026, 13:18): the term is proposed only if (1) its out-of-fold gain "
        "in board-like MRR@25 on Enveda natural products plus TIMS Bench plant standards (pooled, paired against the vendor set) "
        "has a 95 % bootstrap interval that excludes zero, (2) its weight w, fitted with the vendor set's other weights held, is "
        "positive in every fold, and (3) Public natural products never-seen does not lose (its mean paired difference >= 0). "
        "Of the two variants (query_modes, the task's; both_modes), the one that meets the rule with the larger gain on Enveda "
        "plus TIMS is read on the external check; if neither meets it, nothing is read.")


def vendor_reading(processes: int, obtainable: bool = True):
    """The vendor set's development reading as combined.py dev_obtainable computes it (base e11, npobt on), with every
    shortlisted row's score parts kept; obtainable False: the same set without npobt (the reproduction's check)."""
    import combined as C
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    C.OUT = COMBINED
    AVR.CAPTURED = OUT / "combined"  # a copy of the library flags' cache
    C.install(C.PROVISIONAL, C.provisional_block())
    mols = {ds: C.dev_molecules(ds) for ds in DEV}
    fulls = {ds: C.Full(ds, mols[ds]) for ds in DEV}
    setname = C.PAIR[0]
    w = W.COMBINER[setname + "-obtainable"]
    nps = (float(w["np_annotated"]), float(w["np_pubchem_only"]))
    obt_w = float(w["npobt"])
    data = [C.Data(ds, "e11", mols[ds]) for ds in DEV]
    Ks = AVR.compute_K(data, {f: AVR.VARIANTS[f] for f in C.FORMS}, processes)
    out = {}
    for d in data:
        f = fulls[d.ds]
        f.obt_w = obt_w if obtainable else None
        dd = C.view_data(d, f, nps, float(w["npflag"]))
        f.obt_w = None
        valid, k = Ks[d.ds]
        ana = AVR.ana_of(dd.short, valid, k[:, 1], AVR.EPS)
        out[d.ds] = (dd, ana, (float(w["f"]), float(w["l"]), float(w["an"])))
    return out


def dev(a) -> None:
    import copy
    import analogue_variants_read as AVR
    model = load_model()
    vr = vendor_reading(a.processes)
    log("vendor set's captures read")
    shorts, places0 = [], {}
    for ds, (dd, ana, (wf, wl, wan)) in vr.items():
        s = dd.short.copy()
        s["dataset"] = ds
        s["ana_v"] = ana
        s["fold"] = dd.info.fold.reindex(s.molecule_id).astype(str).to_numpy()
        s["fitted"] = (~dd.info.trained_on.astype(bool) & ~dd.info.glacier_seen).reindex(s.molecule_id).to_numpy(bool)
        s["base"] = (s.prior + s.formula + s.spectral + s.simulated).to_numpy() + wf * s.raw_frag.to_numpy() + wl * s.raw_loss.to_numpy() + wan * ana
        lpq, ok = log_probs(model, s.smiles.tolist())
        qs = query_sets(ds).reindex(s.molecule_id.unique())
        for v in VARIANTS:
            t = np.zeros(len(s))
            for m, idx in s.groupby("molecule_id").indices.items():
                if m in qs.index and isinstance(qs.loc[m, "adducts"], frozenset):
                    t[idx] = term(lpq.iloc[idx], model, qs.loc[m, "adducts"], qs.loc[m, "modes"], v)
            t = np.where(ok, t, np.nan)
            t = np.where(np.isnan(t), pd.Series(t).groupby(s.molecule_id.to_numpy()).transform("mean").to_numpy(), t)
            t = np.nan_to_num(t)
            s[f"t_{v}"] = t - pd.Series(t).groupby(s.molecule_id.to_numpy()).transform("mean").to_numpy()  # centred per molecule
        shorts.append(s)
        p = AVR.places(dd, ana, {m: (wf, wl, wan) for m in dd.info.index}).reindex(dd.info.index)
        places0[ds] = p
        log(f"{ds}: {s.molecule_id.nunique()} molecules, {len(s):,} shortlisted rows, unparsed {int((~ok).sum())}")
    sh = pd.concat(shorts, ignore_index=True)
    first = pd.concat([vr[ds][0].rows[vr[ds][0].rows.accepted].groupby("molecule_id").row.min().rename("first_row").reset_index().assign(dataset=ds) for ds in DEV])
    sh = sh.merge(first, on=["dataset", "molecule_id"], how="left")
    sh["first_accepted"] = sh.row == sh.first_row
    sh.drop(columns=[c for c in sh.columns if c.startswith("raw_emb") or c == "smiles"]).to_parquet(OUT / "dev_rows.parquet", index=False)
    res = {"rule": RULE, "variants": {}}
    # the term alone: the answer's place by t among the shortlisted rows (ties half), as a fraction (0 first, 1 last)
    for v in VARIANTS:
        alone = {}
        for scope, x in (("Enveda + TIMS", sh[sh.dataset != "public_natural_products"]), ("Public natural products", sh[sh.dataset == "public_natural_products"])):
            fr, top10 = [], []
            for (ds_, m), g in x.groupby(["dataset", "molecule_id"]):
                if not g.first_accepted.any() or len(g) < 2:
                    continue
                ta = g.loc[g.first_accepted, f"t_{v}"].iloc[0]
                o = g.loc[~g.first_accepted, f"t_{v}"].to_numpy()
                gt, eq = (o > ta + 1e-12).sum(), (np.abs(o - ta) <= 1e-12).sum()
                fr.append((gt + eq / 2) / len(o))
                top10.append((gt + eq / 2) < 0.1 * len(o))
            fr = np.array(fr)
            lo, hi = AVR.boot(fr - 0.5)
            alone[scope] = {"molecules": len(fr), "mean_fraction_above": round(float(fr.mean()), 4), "chance": 0.5,
                            "interval_of_difference": [round(lo, 4), round(hi, 4)], "share_in_first_tenth": round(float(np.mean(top10)), 4), "chance_first_tenth": 0.1}
        res["variants"][v] = {"term_alone": alone}
        log(f"{v} alone: {alone}")
    # the fits: w alone (the vendor set's weights held), by fold; and every weight free (f, l, an, w)
    s_fit = AVR.comparison_sets(sh[sh.fitted & sh.fold.isin(FOLDS)])

    def fit(t, cols, offcols):
        code = pd.factorize(t.dataset + "|" + t.molecule_id)[0]
        seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        ans = np.flatnonzero(t.is_answer.to_numpy())
        lens = np.diff(np.r_[seg, len(code)])
        X = t[cols].to_numpy(np.float64)
        off = t[offcols].sum(axis=1).to_numpy(np.float64)
        r = AVR.maximise(X, off, ans, seg, lens, np.full(len(seg), 1.0 / len(seg)))
        return {c: round(float(x), 4) for c, x in zip(cols, r.x)} | {"sets": int(len(seg))}

    per = []
    for v in VARIANTS:
        col = f"t_{v}"
        by_fold = {k: fit(s_fit[s_fit.fold != k], [col], ["base"]) for k in FOLDS}
        allf = fit(s_fit, [col], ["base"])
        free = fit(s_fit, ["raw_frag", "raw_loss", "ana_v", col], ["prior", "formula", "spectral", "simulated"])
        res["variants"][v]["fits"] = {"w_by_fold": by_fold, "w_all_folds": allf, "every_weight_free": free}
        log(f"{v}: w by fold {[by_fold[k][col] for k in FOLDS]}, all {allf[col]}, free {free}")
        for ds, (dd, ana, (wf, wl, wan)) in vr.items():
            x = sh[sh.dataset == ds]
            wrow = np.array([by_fold[f][col] if f in by_fold else 0.0 for f in x.fold])
            d2 = copy.copy(dd)
            d2.short = dd.short.assign(simulated=dd.short.simulated.to_numpy() + wrow * x[col].to_numpy())
            p = AVR.places(d2, ana, {m: (wf, wl, wan) for m in dd.info.index}).reindex(dd.info.index)
            p0 = places0[ds]
            per.append(pd.DataFrame({"dataset": ds, "molecule_id": p.index, "variant": v, "fold": dd.info.fold.astype(str).to_numpy(),
                                     "rr_twins_vendor": AVR.rr(p0.twins.to_numpy()), "rr_noref_vendor": AVR.rr(p0.noref.to_numpy()),
                                     "rr_twins": AVR.rr(p.twins.to_numpy()), "rr_noref": AVR.rr(p.noref.to_numpy())}))
    per = pd.concat(per, ignore_index=True)
    dflt = pd.read_parquet(COMBINED / "dev3_per_molecule.parquet")
    dflt = dflt[dflt.config == "default"].set_index(["dataset", "molecule_id"])
    per = per.join(dflt[["rr_twins", "rr_noref"]].rename(columns={"rr_twins": "rr_twins_default", "rr_noref": "rr_noref_default"}), on=["dataset", "molecule_id"])
    per.to_parquet(OUT / "dev_per_molecule.parquet", index=False)
    for v in VARIANTS:
        x = per[per.variant == v]
        rows = {}
        for scope, y in (("Enveda + TIMS", x[x.dataset != "public_natural_products"]), ("enveda_natural_products", x[x.dataset == "enveda_natural_products"]),
                         ("timsbench_plant_standards", x[x.dataset == "timsbench_plant_standards"]), ("public_natural_products", x[x.dataset == "public_natural_products"])):
            for col in ("rr_twins", "rr_noref"):
                for ref in ("vendor", "default"):
                    dl = (y[col] - y[f"{col}_{ref}"]).to_numpy()
                    lo, hi = AVR.boot(dl)
                    rows[f"{scope} | {col} | vs {ref}"] = {"n": int(len(dl)), "mrr": round(float(y[col].mean()), 4), f"mrr_{ref}": round(float(y[f'{col}_{ref}'].mean()), 4),
                                                         "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                                         "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
        res["variants"][v]["reading"] = rows
        r1 = rows["Enveda + TIMS | rr_twins | vs vendor"]
        ws = [res["variants"][v]["fits"]["w_by_fold"][k][f"t_{v}"] for k in FOLDS]
        met = (r1["lo"] > 0) and all(w_ > 0 for w_ in ws) and rows["public_natural_products | rr_twins | vs vendor"]["diff"] >= 0
        res["variants"][v]["rule_met"] = bool(met)
        for k, r in rows.items():
            log(f"{v} {k:55s} {r}")
        log(f"{v}: rule met: {met}")
    (OUT / "dev.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


# --------------------------------------------------------------------------------------------- the external reading

RUNS = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # the vendor set's runs (read only)
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"


def external(a) -> None:
    """Once, with the variant the rule chose: the vendor set's first 100 per molecule (its library-off run of the external
    datasets) re-scored with w * t (w fitted on every development fold), assembled board-like as combined.board_places
    does, paired against the vendor set and the default set."""
    import combined as C
    import analogue_variants_read as AVR
    from pipeline.evaluation import catalog
    devj = json.loads((OUT / "dev.json").read_text())
    v = a.variant
    if not devj["variants"][v]["rule_met"] and not a.anyway:
        raise SystemExit(f"{v}: the rule is not met; nothing is read")
    w = float(devj["variants"][v]["fits"]["w_all_folds"][f"t_{v}"])
    model = load_model()
    res = {"variant": v, "w": w, "datasets": {}}
    t_lab = C.treatment_label(VENDOR)
    for ds in C.EXTERNAL:
        r = pd.read_parquet(RUNS / ds / C.VIEW / f"isomer_rank_{t_lab}_nolib" / "ranked.parquet").sort_values(["molecule_id", "rank"]).reset_index(drop=True)
        lpq, ok = log_probs(model, r.smiles.tolist())
        qs = query_sets(ds)
        t = np.zeros(len(r))
        for m, idx in r.groupby("molecule_id").indices.items():
            if m in qs.index:
                t[idx] = term(lpq.iloc[idx], model, qs.loc[m, "adducts"], qs.loc[m, "modes"], v)
        t = np.where(ok, t, np.nan)
        t = np.where(np.isnan(t), pd.Series(t).groupby(r.molecule_id.to_numpy()).transform("mean").to_numpy(), t)
        t = np.nan_to_num(t)
        r["t"] = t - pd.Series(t).groupby(r.molecule_id.to_numpy()).transform("mean").to_numpy()
        r["score2"] = r.score + w * r.t
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        prom = AVR.promoted(ds, "twins")
        d = C.molecules(ds)

        def places(col):
            out = {}
            for m, g in r.groupby("molecule_id"):
                g = g.sort_values([col, "formula_rank", "rank"], ascending=[False, True, True]) if col else g.sort_values("rank")
                ks = g.key.tolist()
                aa = acc.get(m, set())
                p = prom.get(m, [])
                pi = [i for i, k in enumerate(p) if k in aa]
                if pi:
                    out[m] = pi[0] + 1
                    continue
                ps = set(p)
                rest = [k for k in ks if k not in ps]
                j = next((i for i, k in enumerate(rest) if k in aa), None)
                out[m] = len(p) + j + 1 if j is not None else np.inf
            return pd.Series(out).reindex(d.index).fillna(np.inf)

        p_new, p_vendor_mine = places("score2"), places(None)
        pm = pd.read_parquet(RUNS / ds / C.VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        p_vendor = pm[f"place_{t_lab}_twins"].reindex(d.index).fillna(np.inf)
        info = AVR.reading()
        p_default = info[info.dataset == ds]["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf)
        same = int((C.rr_of(p_vendor_mine) == C.rr_of(p_vendor)).sum())
        log(f"[{ds}] the vendor set's places from its first 100 against its recorded reading: {same} of {len(d)} equal")
        rows = []
        for lab, sel in C.rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x = np.where(reach, C.rr_of(p_new.reindex(ids)), 0.0)
            row = {"row": lab, "n": int(len(ids)), "with_term": round(float(x.mean()), 4)}
            for ref, pr in (("vendor", p_vendor), ("default", p_default)):
                y = np.where(reach, C.rr_of(pr.reindex(ids)), 0.0)
                lo, hi = AVR.boot(x - y)
                row[ref] = round(float(y.mean()), 4)
                row[f"diff_vs_{ref}"] = round(float((x - y).mean()), 4)
                row[f"interval_vs_{ref}"] = [round(lo, 4), round(hi, 4)]
                row[f"up_down_vs_{ref}"] = [int((x > y).sum()), int((x < y).sum())]
            rows.append(row)
            log(f"[{ds}] {row}")
        res["datasets"][ds] = {"rows": rows, "vendor_reproduced": {"equal": same, "molecules": int(len(d))}}
    key = res["datasets"]["casmi2022_transfer"]["rows"][0]
    res["forecast"] = {"vs_default_key_row_gain": key["diff_vs_default"],
                       "board_range": [round(0.409 + 0.26 * key["diff_vs_default"], 3), round(0.409 + 0.57 * key["diff_vs_default"], 3)]}
    (OUT / f"external_{v}.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"forecast: {res['forecast']}")


def check(a) -> None:
    """(1) The harness reproduces the recorded development reading: the vendor set minus the same set without npobt, per
    dataset, against combined_dev_obtainable.json. (2) In sample, not for choosing: the term at fixed weights. (3) The
    seconds of the term for 40,000 candidates (400 molecules x their first 100)."""
    import copy
    import analogue_variants_read as AVR
    res = {}
    vr1, vr0 = vendor_reading(a.processes, True), vendor_reading(a.processes, False)
    rec = json.loads((RECORD / "combined_dev_obtainable.json").read_text())
    rec = rec[next(k for k in rec if k.startswith("ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable minus"))]
    rep = {}
    pl = {}
    for ds in DEV:
        for lab, vr in (("vendor", vr1), ("without", vr0)):
            dd, ana, w = vr[ds]
            pl[(ds, lab)] = AVR.places(dd, ana, {m: w for m in dd.info.index}).reindex(dd.info.index)
        for c in ("twins", "noref"):
            dl = AVR.rr(pl[(ds, "vendor")][c].to_numpy()) - AVR.rr(pl[(ds, "without")][c].to_numpy())
            rep[f"{ds} {c}"] = {"harness": round(float(dl.mean()), 4), "recorded": rec[f"rr_{c} | {ds}"]["diff"],
                                "up_down_harness": [int((dl > 0).sum()), int((dl < 0).sum())],
                                "up_down_recorded": [rec[f"rr_{c} | {ds}"]["up"], rec[f"rr_{c} | {ds}"]["down"]]}
    res["reproduction"] = rep
    log(f"reproduction: {rep}")
    sh = pd.read_parquet(OUT / "dev_rows.parquet")
    sens = {}
    for v in VARIANTS:
        for wv in (0.03, 0.1, 0.3, 1.0):
            diffs = {}
            for ds in DEV:
                dd, ana, w = vr1[ds]
                x = sh[sh.dataset == ds]
                assert (x.row.to_numpy() == dd.short.row.to_numpy()).all()
                d2 = copy.copy(dd)
                d2.short = dd.short.assign(simulated=dd.short.simulated.to_numpy() + wv * x[f"t_{v}"].to_numpy())
                p = AVR.places(d2, ana, {m: w for m in dd.info.index}).reindex(dd.info.index)
                diffs[ds] = AVR.rr(p.twins.to_numpy()) - AVR.rr(pl[(ds, "vendor")].twins.to_numpy())
            et = np.r_[diffs["enveda_natural_products"], diffs["timsbench_plant_standards"]]
            pn = diffs["public_natural_products"]
            sens[f"{v} w={wv}"] = {"Enveda + TIMS": [round(float(et.mean()), 4), *[round(z, 4) for z in AVR.boot(et)]],
                                   "Public natural products": [round(float(pn.mean()), 4), *[round(z, 4) for z in AVR.boot(pn)]]}
            log(f"in sample {v} w={wv}: {sens[f'{v} w={wv}']}")
    res["in_sample_fixed_weights"] = sens
    model = load_model()
    smi = sh.smiles.tolist()[:40000] if "smiles" in sh.columns else None
    if smi is None:
        dd = vr1["public_natural_products"][0]
        smi = dd.short.smiles.tolist()[:40000]
    t0 = time.time()
    lpq, ok = log_probs(model, smi)
    res["seconds_40000_candidates_one_core"] = round(time.time() - t0, 1)
    log(f"term for {len(smi):,} candidates: {res['seconds_40000_candidates_one_core']} s on one core")
    (OUT / "check.json").write_text(json.dumps(res, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("describe")
    sub.add_parser("train")
    d = sub.add_parser("dev")
    d.add_argument("--processes", type=int, default=6)
    c = sub.add_parser("check")
    c.add_argument("--processes", type=int, default=6)
    e = sub.add_parser("external")
    e.add_argument("--variant", required=True, choices=VARIANTS)
    e.add_argument("--anyway", action="store_true", help="read even when the rule is not met (not used)")
    a = ap.parse_args()
    {"describe": describe, "train": train, "dev": dev, "check": check, "external": external}[a.cmd](a)


if __name__ == "__main__":
    main()
