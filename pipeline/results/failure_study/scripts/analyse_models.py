"""The failure study, part `models`: the tables of pipeline/results/failure_study/models.md and its per-molecule CSV,
from molecules.py, novelty.py and simulator.py.

  .venv/bin/python -I pipeline/results/failure_study/scripts/analyse_models.py

Writes pipeline/results/failure_study/models_tables.md (every table, in the page's order),
pipeline/results/failure_study/models_per_molecule.csv (key: dataset, molecule_id) and models_numbers.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import OUT  # noqa: E402
from molecules import OUTCOMES, DATASETS  # noqa: E402

PAGE = ROOT / "pipeline/results/failure_study"
MAIN_RUNS = Path("/home/dean/mass-spec/build/evaluation_runs")
HIGH_RES = ("Orbitrap", "QTOF", "timsTOF")  # reference spectra of these classes only in the simulator test (QQQ and ion trap are low resolution)
B = 2000
RNG = np.random.default_rng(0)
POOR = 0.30  # GLACIER's cosine of the answer below which its simulation counts as poor (see the page)
UNLIKE = 0.40  # nearest Tanimoto to every training list below which the answer counts as unlike anything in training
NAMES = {"casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017", "enveda_natural_products": "Enveda natural products"}
MISSING_2022 = "ev-08845653671037ac"  # in the dataset (468) but not in the run: no query spectrum, so no candidate
POS = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+"}
NEG = {"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"}

lines: list[str] = []
numbers: dict = {}


def out(s: str = "") -> None:
    lines.append(s)


def table(df: pd.DataFrame) -> None:
    cols = list(df.columns)
    out("| " + " | ".join(str(c) for c in cols) + " |")
    out("|" + "|".join("---" if df[c].dtype == object else "---:" for c in cols) + "|")
    for r in df.itertuples(index=False):
        out("| " + " | ".join(fmt(v) for v in r) + " |")
    out()


def fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.0f}"
    return str(v)


def boot_ci(x: np.ndarray, stat=np.mean) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), (B, len(x)))
    s = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(axis=1)
    return float(stat(x)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def ci_text(v) -> str:
    m, lo, hi = v
    return "" if not np.isfinite(m) else f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def rr(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(np.isfinite(p) & (p <= 25), 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def family(adducts) -> str:
    if not isinstance(adducts, str) or not adducts:
        return "unknown"
    a = set(x.strip() for x in adducts.replace(",", ";").split(";") if x.strip())
    if a & POS:
        return "[M+H]+ family"
    if a & NEG:
        return "negative family"
    return "not compared (" + ";".join(sorted(a)) + ")"


def query_info() -> pd.DataFrame:
    """Per molecule: the adduct family of its query spectra as GLACIER's term reads them ([M+H]+ family only, negative
    family only, both, or none compared), the adducts, and the mean recorded collision energy of the query spectra."""
    import pyarrow.parquet as pq
    from clean.adducts import norm_adduct
    rows = []
    for ds in DATASETS:
        s = pq.read_table(MAIN_RUNS / ds / "up_to_3_spectra/spectra/spectra.parquet", columns=["molecule_id", "adduct", "collision_energy_ev"]).to_pandas()
        s["a"] = s.adduct.map(norm_adduct)
        s["e"] = [float(np.mean(e)) if e is not None and len(np.atleast_1d(e)) else np.nan for e in s.collision_energy_ev]
        for m, g in s.groupby("molecule_id"):
            a = set(g.a.dropna())
            p, n = bool(a & POS), bool(a & NEG)
            fam = "both families" if p and n else "[M+H]+ family only" if p else "negative family only" if n else "not compared (" + ";".join(sorted(a)) + ")"
            rows.append({"dataset": ds, "molecule_id": m, "query_family": fam, "query_adducts": ";".join(sorted(a)), "query_energy": g.e.mean()})
    return pd.DataFrame(rows)


def descriptors(smiles: pd.Series) -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors as D
    RDLogger.DisableLog("rdApp.*")
    sugar = Chem.MolFromSmarts("[OX2;R][CX4;R]([OX2;!R])[CX4;R]([OX2])[CX4;R]([OX2])")  # a sugar ring: the ring O, the anomeric C with an exocyclic O, two ring C bearing O
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            rows.append({})
            continue
        n = lambda sym: sum(1 for a in m.GetAtoms() if a.GetSymbol() == sym)  # noqa: E731
        rows.append({"heavy_atoms": m.GetNumHeavyAtoms(), "rings": D.CalcNumRings(m), "aromatic_rings": D.CalcNumAromaticRings(m),
                     "fraction_sp3": D.CalcFractionCSP3(m), "n_N": n("N"), "n_O": n("O"), "n_S": n("S"), "n_P": n("P"),
                     "n_halogen": sum(n(x) for x in ("F", "Cl", "Br", "I")), "stereocentres": len(Chem.FindMolChiralCenters(m, includeUnassigned=True)),
                     "glycoside_like": bool(m.HasSubstructMatch(sugar)), "logp": Descriptors.MolLogP(m),
                     "rotatable_bonds": D.CalcNumRotatableBonds(m)})
    return pd.DataFrame(rows, index=smiles.index)


def load() -> pd.DataFrame:
    d = pd.read_parquet(OUT / "molecules.parquet")
    nov = pd.read_parquet(OUT / "novelty.parquet").drop(columns=["answer_key", "answer_smiles", "winner_key", "winner_smiles", "winner_is_answer"])
    d = d.merge(nov, on=["dataset", "molecule_id"], how="left")
    if MISSING_2022 not in set(d.molecule_id):
        pm = pd.read_csv(ROOT / "pipeline/results/evaluation/readings/exp-combined/per_molecule.csv")
        pm = pm[(pm.view == "up_to_3_spectra") & (pm.case_id == MISSING_2022)]
        st = "never seen, no reference, PubChem-only answer" if bool(pm.pubchem_only.iloc[0]) else "never seen, no reference, annotated answer"
        if bool(pm.trained_on.iloc[0]) or pm.n_target_references_surviving.fillna(0).iloc[0] > 0 or not bool(pm.reachable.iloc[0]):
            st = "the other molecules"
        d = pd.concat([d, pd.DataFrame([{"dataset": "casmi2022_transfer", "molecule_id": MISSING_2022, "stratum": st, "outcome": "not a candidate",
                                         "place": np.nan, "n_candidates": 0}])], ignore_index=True)
    q = query_info()
    d = d.merge(q, on=["dataset", "molecule_id"], how="left")
    d["family"] = d.query_family.fillna("no query spectrum")
    from pipeline.evaluation import catalog
    ms = pd.concat([catalog.population(ds)[["case_id", "in_massspecgym_train", "in_massspecgym_any_split"]].assign(dataset=ds) for ds in DATASETS])
    d = d.merge(ms.rename(columns={"case_id": "molecule_id"}), on=["dataset", "molecule_id"], how="left")
    d["has_glacier"] = d.answer_glacier.notna()
    d["beaten"] = d.place > 1
    # the place of the answer by the ranker's cosine alone among all its candidates (every formula)
    extra = []
    for ds in DATASETS:
        t = pd.read_parquet(OUT / f"{ds}_all.parquet", columns=["molecule_id", "key", "raw_cosine", "cos_sim67", "cos_sim50", "cos_final30"])
        a = d[d.dataset == ds][["molecule_id", "answer_key"]]
        t = t.merge(a, on="molecule_id")
        for c in ("raw_cosine", "cos_final30"):
            t[f"{c}_rank"] = t.groupby("molecule_id")[c].rank(ascending=False, method="average")
        x = t[t.key == t.answer_key][["molecule_id", "raw_cosine_rank", "cos_final30_rank"]]
        extra.append(x.assign(dataset=ds))
    e = pd.concat(extra).rename(columns={"raw_cosine_rank": "ranker_place_every_candidate", "cos_final30_rank": "final30_place_every_candidate"})
    d = d.merge(e, on=["dataset", "molecule_id"], how="left")
    desc = descriptors(d.answer_smiles)
    d = pd.concat([d, desc.add_prefix("answer_")], axis=1)
    return d


def outcomes_table(d):
    out("### The outcomes of the frame (library off), per dataset and stratum")
    out()
    g = d.groupby(["dataset", "stratum"]).outcome.value_counts().unstack(fill_value=0)
    g = g.reindex(columns=OUTCOMES, fill_value=0)
    g["molecules"] = g.sum(axis=1)
    g["MRR@25"] = d.assign(r=rr(d.place)).groupby(["dataset", "stratum"]).r.mean()
    g = g.reset_index()
    g["dataset"] = g.dataset.map(NAMES)
    table(g)


def q1(d, refs, pairs):
    out("## 1. Is the simulator the limit?")
    out()
    out("### 1a. GLACIER's cosine with the query: the answer, the first-placed candidate, and the answer's place among its shortlisted isomers")
    out()
    rows = []
    for ds in DATASETS:
        for name, sel in (("every molecule with the answer a candidate", d.place.notna()), ("answer first", d.place == 1),
                          ("beaten (places 2 and beyond)", d.place > 1)):
            x = d[(d.dataset == ds) & sel]
            xg = x[x.has_glacier]
            b = xg[xg.place > 1]
            rows.append({"dataset": NAMES[ds], "molecules": name, "n": len(x), "with GLACIER's term": len(xg),
                         "answer's cosine, median": xg.answer_glacier.median(),
                         "answer's cosine on [M+H]+-family spectra, median (n)": f"{fmt(xg.answer_glacier_pos.median())} ({xg.answer_glacier_pos.notna().sum()})",
                         "first-placed candidate's cosine, median": xg.winner_glacier.median() if name != "answer first" else np.nan,
                         "answer's percentile among isomers, median": xg.glacier_pct_short.median(),
                         "answer in GLACIER's best 10 %": (xg.glacier_pct_short <= 0.10).mean(),
                         "GLACIER puts the answer first among isomers": (xg.glacier_place_short == 1).mean(),
                         "winner's cosine >= answer's (beaten only)": (b.winner_glacier >= b.answer_glacier).mean() if name.startswith("beaten") else np.nan})
    table(pd.DataFrame(rows))
    out("Paired difference, beaten answers with GLACIER's term: the first-placed candidate's GLACIER cosine minus the answer's (mean, 95 % bootstrap "
        "interval), and the share of beaten answers whose own simulation matches the [M+H]+-family query spectra below 0.30 and 0.20.")
    out()
    rows = []
    for ds in DATASETS + ("all",):
        b = d[(d.place > 1) & d.has_glacier] if ds == "all" else d[(d.dataset == ds) & (d.place > 1) & d.has_glacier]
        bp = b[b.answer_glacier_pos.notna()]
        rows.append({"dataset": NAMES.get(ds, "the three"), "beaten with the term": len(b), "winner - answer": ci_text(boot_ci((b.winner_glacier - b.answer_glacier).values)),
                     "with [M+H]+-family spectra": len(bp), "answer's [M+H]+ cosine < 0.30": (bp.answer_glacier_pos < POOR).mean(),
                     "< 0.20": (bp.answer_glacier_pos < 0.2).mean()})
    table(pd.DataFrame(rows))
    numbers["q1_paired"] = rows

    out("Beaten answers by the structural similarity of the winner to the answer (Tanimoto, Morgan radius 2, 2,048 bits): is the winner's "
        "simulation as good a match because the winner is a near-twin of the answer?")
    out()
    b = d[(d.place > 1) & d.has_glacier & d.winner_same_formula.astype(bool)].copy()
    b["tw"] = pair_tanimoto(b.answer_smiles, b.winner_smiles)
    b["tb"] = pd.cut(b.tw, [-0.01, 0.3, 0.5, 0.7, 1.01], labels=["under 0.30", "0.30-0.50", "0.50-0.70", "0.70 and over"]).astype(str)
    rows = []
    for lab in ["under 0.30", "0.30-0.50", "0.50-0.70", "0.70 and over"]:
        z = b[b.tb == lab]
        rows.append({"winner-answer similarity": lab, "beaten (same formula)": len(z), "winner's GLACIER cosine >= answer's": ci_text(boot_ci((z.winner_glacier >= z.answer_glacier).astype(float).values)),
                     "winner - answer cosine": ci_text(boot_ci((z.winner_glacier - z.answer_glacier).values)),
                     "ranker prefers the winner": (z.winner_ranker > z.answer_ranker).mean()})
    table(pd.DataFrame(rows))
    numbers["q1_twins"] = rows
    numbers["q1_twin_median"] = float(b.tw.median())

    out("### 1b. GLACIER's place for the answer by the query's adduct family")
    out()
    rows = []
    for ds in DATASETS:
        for f, x in d[(d.dataset == ds) & d.place.notna()].groupby("family"):
            xg = x[x.has_glacier]
            rows.append({"dataset": NAMES[ds], "query spectra": f, "n": len(x), "with GLACIER's term": len(xg),
                         "answer's cosine, median": xg.answer_glacier.median(), "GLACIER: answer's percentile, mean": ci_text(boot_ci(xg.glacier_pct_short.values)),
                         "ranker: answer's percentile, mean": ci_text(boot_ci(x.ranker_pct_short.values)), "MRR@25": rr(x.place).mean()})
    table(pd.DataFrame(rows))
    out("By whether GLACIER trained on the answer (MassSpecGym's training split; GLACIER was trained on MassSpecGym):")
    out()
    rows = []
    for ds in DATASETS + ("all",):
        x = d[d.place.notna() & d.has_glacier] if ds == "all" else d[(d.dataset == ds) & d.place.notna() & d.has_glacier]
        a, o = x[x.in_massspecgym_train == True], x[x.in_massspecgym_train != True]  # noqa: E712
        rows.append({"dataset": NAMES.get(ds, "the three"), "GLACIER trained on the answer (n)": len(a), "GLACIER: answer's percentile": ci_text(boot_ci(a.glacier_pct_short.values)),
                     "not trained on it (n)": len(o), "GLACIER: answer's percentile ": ci_text(boot_ci(o.glacier_pct_short.values)),
                     "difference (not trained - trained)": ci_text(boot_diff(o.glacier_pct_short.values, a.glacier_pct_short.values, np.mean)),
                     "ranker, the same split: difference": ci_text(boot_diff(o.ranker_pct_short.values, a.ranker_pct_short.values, np.mean))})
    table(pd.DataFrame(rows))
    numbers["q1_massspecgym"] = rows
    out("By the query's recorded collision energy (mean over its spectra; CASMI 2022 records none; GLACIER simulates 35 eV):")
    out()
    rows = []
    x = d[d.place.notna() & d.has_glacier].copy()
    x["eb"] = pd.cut(x.query_energy, [-1, 25, 45, 70, 1e9], labels=["up to 25 eV", "25-45 eV", "45-70 eV", "over 70 eV"]).astype(str)
    x.loc[x.query_energy.isna(), "eb"] = "not recorded"
    for ds in DATASETS:
        for e in ["up to 25 eV", "25-45 eV", "45-70 eV", "over 70 eV", "not recorded"]:
            z = x[(x.dataset == ds) & (x.eb == e)]
            if not len(z):
                continue
            rows.append({"dataset": NAMES[ds], "query energy": e, "n": len(z), "answer's cosine, median": z.answer_glacier.median(),
                         "GLACIER: answer's percentile": ci_text(boot_ci(z.glacier_pct_short.values)), "ranker: answer's percentile": ci_text(boot_ci(z.ranker_pct_short.values))})
    table(pd.DataFrame(rows))
    numbers["q1_query_energy"] = rows

    out("### 1c. GLACIER by itself: real [M+H]+ reference spectra against GLACIER's simulations")
    out()
    hr = refs[refs.instrument_class.isin(HIGH_RES)]
    hp = pairs[pairs.instrument_i.isin(HIGH_RES) & pairs.instrument_j.isin(HIGH_RES)]
    out(f"Reference [M+H]+ spectra of high-resolution instruments ({', '.join(HIGH_RES)}; {len(hr):,} of {len(refs):,} spectra; the QQQ and ion-trap "
        "spectra are left out, since their nominal masses fail the term's 0.01 Da match), at most 8 per molecule. The answer's percentile is its "
        "place among its same-formula isomers' simulations when the reference spectrum is the query. Real against real: pairs of different "
        "high-resolution reference [M+H]+ spectra of the same molecule (exact duplicates left out).")
    out()
    rows = []
    for ds in ["casmi2022_transfer", "casmi2017", "enveda_natural_products", "public_natural_products", "all"]:
        r = hr if ds == "all" else hr[hr.dataset == ds]
        p = hp if ds == "all" else hp[hp.dataset == ds]
        if not len(r):
            continue
        m = r.groupby("molecule_id").agg(cos_answer=("cos_answer", "mean"), cos_best=("cos_best_isomer", "mean"), ent_answer=("ent_answer", "mean"),
                                          ent_best=("ent_best_isomer", "mean"), cos_pct=("cos_pct", "mean"), ent_pct=("ent_pct", "mean"),
                                          first=("cos_place", lambda s: (s == 1).mean()))
        pm = p.groupby("molecule_id")[["cos", "ent"]].mean()
        rows.append({"dataset": NAMES.get(ds, "Public natural products (sample)" if ds == "public_natural_products" else "all four"),
                     "molecules": len(m), "spectra": len(r), "real vs the answer's simulation: cosine": m.cos_answer.median(),
                     "entropy": m.ent_answer.median(), "real vs real (same molecule): cosine": pm.cos.median() if len(pm) else np.nan,
                     "entropy ": pm.ent.median() if len(pm) else np.nan, "molecules with a pair": len(pm),
                     "real vs the best isomer's simulation: cosine": m.cos_best.median(), "entropy  ": m.ent_best.median(),
                     "answer's percentile among isomers (cosine), mean": ci_text(boot_ci(m.cos_pct.values)),
                     "(entropy), mean": ci_text(boot_ci(m.ent_pct.values)), "answer first among isomers (cosine)": m["first"].mean()})
    table(pd.DataFrame(rows))
    numbers["q1_simulator"] = rows
    out("Quantiles over spectra (all four datasets, high resolution): the real-vs-simulation cosine of the answer, and the real-vs-real cosine "
        "of pairs of the same molecule:")
    out()
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    table(pd.DataFrame({"quantile": qs, "real vs the answer's simulation": hr.cos_answer.quantile(qs).values,
                        "real vs the best isomer's simulation": hr.cos_best_isomer.quantile(qs).values, "real vs real": hp.cos.quantile(qs).values}))
    numbers["q1_quantiles"] = {"sim": hr.cos_answer.quantile(qs).tolist(), "real": hp.cos.quantile(qs).tolist()}
    out("By the reference spectrum's collision energy (all four datasets, high resolution; GLACIER simulates 35 eV; a stepped energy counts as its mean):")
    out()
    r = hr.copy()
    r["energy_ev"] = pd.to_numeric(r.energy_ev, errors="coerce")
    r["energy"] = pd.cut(r.energy_ev, [-1, 15, 25, 45, 70, 1e9], labels=["0-15 eV", "15-25 eV", "25-45 eV", "45-70 eV", "over 70 eV"]).astype(str)
    r.loc[r.energy_ev.isna(), "energy"] = "not recorded"
    rows = []
    for e in ["0-15 eV", "15-25 eV", "25-45 eV", "45-70 eV", "over 70 eV", "not recorded"]:
        x = r[r.energy == e]
        if not len(x):
            continue
        rows.append({"reference energy": e, "spectra": len(x), "molecules": x.molecule_id.nunique(), "cosine with the answer's simulation, median": x.cos_answer.median(),
                     "answer's percentile among isomers, mean": ci_text(boot_ci(x.cos_pct.values)), "answer first": (x.cos_place == 1).mean()})
    table(pd.DataFrame(rows))
    rows = []
    for ic, x in refs.groupby(refs.instrument_class.fillna("not recorded")):
        rows.append({"reference instrument class": ic, "spectra": len(x), "molecules": x.molecule_id.nunique(), "cosine with the answer's simulation, median": x.cos_answer.median(),
                     "answer's percentile among isomers, mean": ci_text(boot_ci(x.cos_pct.values)), "answer first": (x.cos_place == 1).mean()})
    out("By the reference spectrum's instrument class (every reference spectrum):")
    out()
    table(pd.DataFrame(rows))

    out("### 1d. The same molecules with the dataset's query and with a reference [M+H]+ spectrum")
    out()
    out("For molecules of the three datasets whose answer has a high-resolution reference [M+H]+ spectrum: GLACIER's percentile of the answer "
        "among the same shortlisted isomers when the query is the dataset's spectrum, and when it is the reference spectrum (mean over the "
        "references). Paired by molecule; a positive difference means the dataset's query places the answer worse than a reference [M+H]+ "
        "spectrum does. Caution: a reference spectrum can be the query itself or its twin (Enveda's spectra are in the cleaned table).")
    out()
    m = hr[hr.dataset.isin(DATASETS)].groupby(["dataset", "molecule_id"]).agg(ref_pct=("cos_pct", "mean"), ref_cos=("cos_answer", "mean")).reset_index()
    x = d.merge(m, on=["dataset", "molecule_id"])
    x = x[x.has_glacier]
    rows = []
    for ds in DATASETS + ("all",):
        y = x if ds == "all" else x[x.dataset == ds]
        for name, sel in (("every molecule", y.place.notna()), ("beaten", y.place > 1)):
            z = y[sel]
            if not len(z):
                continue
            rows.append({"dataset": NAMES.get(ds, "the three"), "molecules": name, "n": len(z), "query: answer's percentile": z.glacier_pct_short.mean(),
                         "reference: answer's percentile": z.ref_pct.mean(), "query - reference": ci_text(boot_ci((z.glacier_pct_short - z.ref_pct).values)),
                         "query: answer's cosine": z.answer_glacier.median(), "reference: answer's cosine": z.ref_cos.median()})
    table(pd.DataFrame(rows))
    numbers["q1_query_vs_reference"] = rows
    rows = []
    for f, z in x.groupby("family"):
        rows.append({"query spectra": f, "n": len(z), "query - reference (percentile)": ci_text(boot_ci((z.glacier_pct_short - z.ref_pct).values))})
    out("By the query's adduct family (every molecule of 1d):")
    out()
    table(pd.DataFrame(rows))


def pair_tanimoto(a: pd.Series, b: pd.Series) -> np.ndarray:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    RDLogger.DisableLog("rdApp.*")
    gen = G.GetMorganGenerator(radius=2, fpSize=2048)
    out_ = []
    for x, y in zip(a, b):
        mx = Chem.MolFromSmiles(x) if isinstance(x, str) else None
        my = Chem.MolFromSmiles(y) if isinstance(y, str) else None
        out_.append(np.nan if mx is None or my is None else DataStructs.TanimotoSimilarity(gen.GetFingerprint(mx), gen.GetFingerprint(my)))
    return np.array(out_)


def bins(v, edges, labels):
    return pd.cut(v, edges, labels=labels, right=False).astype(str)


def q2(d):
    out("## 2. Novelty")
    out()
    out("Nearest Tanimoto similarity (Morgan radius 2, 2,048 bits) of the answer to the rankers' measured training molecules and to GLACIER's "
        "simulated training list. 1.0 means the answer itself (or a structure with the same fingerprint) is in the list.")
    out()
    rows = []
    for ds in DATASETS:
        for st, x in d[(d.dataset == ds) & d.answer_nearest_measured.notna()].groupby("stratum"):
            rows.append({"dataset": NAMES[ds], "stratum": st, "n": len(x), "nearest measured, median": x.answer_nearest_measured.median(),
                         "answer itself measured": x.answer_in_measured.mean(), "nearest simulated, median": x.answer_nearest_simulated.median(),
                         "answer itself in the simulated list": x.answer_in_simulated.mean(), "nearest of either < 0.4": (x.answer_nearest_any < UNLIKE).mean()})
    table(pd.DataFrame(rows))
    edges = [0, 0.4, 0.55, 0.7, 0.999, 1.01]
    labels = ["under 0.40", "0.40-0.55", "0.55-0.70", "0.70-0.999", "1 (itself)"]
    for which, col in (("either list (the higher of the two)", "answer_nearest_any"), ("the measured training molecules", "answer_nearest_measured"),
                       ("the simulated training list", "answer_nearest_simulated")):
        out(f"**By the nearest similarity to {which}**, the three datasets pooled (molecules with the answer a candidate):")
        out()
        x = d[d.place.notna() & d[col].notna()].copy()
        x["bin"] = bins(x[col], edges, labels)
        rows = []
        for lab in labels:
            z = x[x.bin == lab]
            if not len(z):
                continue
            zg = z[z.has_glacier]
            rows.append({"nearest similarity": lab, "n": len(z), "CASMI 2022 / 2017 / Enveda": "/".join(str(int((z.dataset == ds).sum())) for ds in DATASETS),
                         "answer first": ci_text(boot_ci((z.place == 1).astype(float).values)), "MRR@25": ci_text(boot_ci(rr(z.place))),
                         "ranker: answer's percentile": ci_text(boot_ci(z.ranker_pct_short.values)),
                         "GLACIER: answer's percentile": ci_text(boot_ci(zg.glacier_pct_short.values)),
                         "outside the first 100": (z.place > 100).mean()})
        table(pd.DataFrame(rows))
        if col == "answer_nearest_any":
            numbers["q2_bins"] = rows
    out("**Within one population**: CASMI 2022 transfer, the 373 molecules the ranker never saw with no reference spectrum left, by the "
        "nearest similarity to the measured training molecules (none of them is itself measured):")
    out()
    x = d[(d.dataset == "casmi2022_transfer") & d.stratum.str.startswith("never seen") & d.place.notna()].copy()
    x["bin"] = bins(x.answer_nearest_measured, [0, 0.4, 0.5, 0.6, 0.7, 1.01], ["under 0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70 and over"])
    rows = []
    for lab in ["under 0.40", "0.40-0.50", "0.50-0.60", "0.60-0.70", "0.70 and over"]:
        z = x[x.bin == lab]
        zg = z[z.has_glacier]
        rows.append({"nearest measured similarity": lab, "n": len(z), "annotated / PubChem-only": f"{int((~z.pubchem_only.astype(bool)).sum())}/{int(z.pubchem_only.astype(bool).sum())}",
                     "answer first": ci_text(boot_ci((z.place == 1).astype(float).values)), "MRR@25": ci_text(boot_ci(rr(z.place))),
                     "ranker: answer's percentile": ci_text(boot_ci(z.ranker_pct_short.values)), "final30: answer's percentile": ci_text(boot_ci(z.final30_pct_short.values)),
                     "GLACIER: answer's percentile": ci_text(boot_ci(zg.glacier_pct_short.values)), "outside the first 100": (z.place > 100).mean()})
    table(pd.DataFrame(rows))
    numbers["q2_casmi22_never_seen"] = rows
    out("The same population split by the answer's class (the PubChem-only answers are the less familiar ones), three bins:")
    out()
    x["bin3"] = bins(x.answer_nearest_measured, [0, 0.5, 0.7, 1.01], ["under 0.50", "0.50-0.70", "0.70 and over"])
    rows = []
    for cls, z0 in (("annotated", x[~x.pubchem_only.astype(bool)]), ("PubChem-only", x[x.pubchem_only.astype(bool)])):
        for lab in ["under 0.50", "0.50-0.70", "0.70 and over"]:
            z = z0[z0.bin3 == lab]
            zg = z[z.has_glacier]
            rows.append({"answer's class": cls, "nearest measured similarity": lab, "n": len(z), "MRR@25": ci_text(boot_ci(rr(z.place))),
                         "ranker: answer's percentile": ci_text(boot_ci(z.ranker_pct_short.values)),
                         "GLACIER: answer's percentile": ci_text(boot_ci(zg.glacier_pct_short.values))})
    table(pd.DataFrame(rows))
    numbers["q2_by_class"] = rows
    out("Per dataset, the rank correlation (Spearman) of the answer's nearest similarity to either list with each model's percentile "
        "(negative: a more familiar answer is placed better), 95 % bootstrap interval:")
    out()
    rows = []
    for ds in DATASETS + ("all",):
        x = d[d.place.notna() & d.answer_nearest_any.notna()] if ds == "all" else d[(d.dataset == ds) & d.place.notna() & d.answer_nearest_any.notna()]
        r = {"dataset": NAMES.get(ds, "the three"), "n": len(x)}
        for name, col in (("ranker", "ranker_pct_short"), ("final30 (no simulated training)", "final30_pct_short"), ("GLACIER", "glacier_pct_short"),
                          ("the answer's place", "place")):
            z = x[[col, "answer_nearest_any"]].dropna()
            r[name] = ci_text(spearman_ci(z.answer_nearest_any.values, z[col].values))
        rows.append(r)
    table(pd.DataFrame(rows))


def spearman_ci(a, b):
    from scipy.stats import spearmanr
    if len(a) < 5:
        return np.nan, np.nan, np.nan
    s = spearmanr(a, b).statistic
    idx = RNG.integers(0, len(a), (B, len(a)))
    bs = [spearmanr(a[i], b[i]).statistic for i in idx[:500]]
    return float(s), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def q3(d, iso):
    out("## 3. Training exposure")
    out()
    out("For each beaten answer and its winner (the first-placed candidate): is it a training positive of the ranker, with a measured spectrum "
        "(the rankers' training molecules) or with a simulated one (GLACIER's list, seen by sim50 and sim67 only)? By construction no structure "
        "is both: the simulated list holds only structures without a library spectrum.")
    out()
    b = d[(d.place > 1) & d.winner_key.notna()].copy()

    def kind(m, s):
        return np.where(m, "measured", np.where(s, "simulated", "neither"))
    b["answer_kind"] = kind(b.answer_in_measured, b.answer_in_simulated)
    b["winner_kind"] = kind(b.winner_in_measured, b.winner_in_simulated)
    for ds in DATASETS:
        x = b[b.dataset == ds]
        t = pd.crosstab(x.answer_kind, x.winner_kind).reindex(index=["measured", "simulated", "neither"], columns=["measured", "simulated", "neither"], fill_value=0)
        t.index = ["answer " + i for i in t.index]
        out(f"**{NAMES[ds]}**, {len(x)} beaten answers (rows: the answer; columns: the winner):")
        out()
        table(t.reset_index().rename(columns={"index": ""}))
    rows = []
    for ds in DATASETS + ("all",):
        x = b if ds == "all" else b[b.dataset == ds]
        wp = (x.winner_kind != "neither").values.astype(float)
        ap = (x.answer_kind != "neither").values.astype(float)
        rows.append({"dataset": NAMES.get(ds, "the three"), "beaten": len(x), "winner a positive": wp.mean(), "answer a positive": ap.mean(),
                     "winner positive, answer not": ((wp == 1) & (ap == 0)).mean(), "answer positive, winner not": ((wp == 0) & (ap == 1)).mean(),
                     "difference (winner - answer)": ci_text(boot_ci(wp - ap)),
                     "PubChem-only answers among 'winner positive, answer not'": x[(wp == 1) & (ap == 0)].pubchem_only.astype(float).mean()})
    table(pd.DataFrame(rows))
    numbers["q3_beaten"] = rows
    out("Which checkpoint's cosine prefers the winner over the beaten answer, by the kind of pair (the three datasets pooled). final30 never saw a "
        "simulated spectrum; if the simulated exposure of sim50 and sim67 drove their preference for a simulated-positive winner, they would "
        "prefer it more often than final30 does.")
    out()
    rows = []
    b["pair"] = np.where((b.winner_kind == "simulated") & (b.answer_kind == "neither"), "winner simulated positive, answer neither",
                         np.where((b.winner_kind == "measured") & (b.answer_kind == "neither"), "winner measured positive, answer neither",
                                  np.where(b.answer_kind != "neither", "answer a positive", "neither is a positive")))
    for pr, x in b.groupby("pair"):
        r = {"pair": pr, "n": len(x)}
        for c in ("ranker", "sim67", "sim50", "final30"):
            r[f"{c} prefers the winner"] = (x[f"winner_{c}"] > x[f"answer_{c}"]).mean()
        r["sim67 - final30"] = ci_text(boot_ci(((x.winner_sim67 > x.answer_sim67).astype(float) - (x.winner_final30 > x.answer_final30).astype(float)).values))
        rows.append(r)
    table(pd.DataFrame(rows))
    numbers["q3_prefers"] = rows

    out("**Does a checkpoint's cosine favour training positives?** Over every same-formula candidate of each molecule (not only the "
        "shortlist, whose selection by the cosine and the prior would bias the comparison; the answer left out), each candidate's percentile by "
        "a checkpoint's cosine (0 best). Per molecule, the mean percentile of the candidates that are no positive minus that of the positives "
        "(positive: the cosine favours the positives), then the mean over molecules with both kinds. final30 never saw a simulated spectrum: "
        "the difference between sim67 (or sim50) and final30 is what the simulated exposure adds; the rest is chemistry the checkpoints share "
        "(the simulated positives are all annotated structures, the non-positives mostly PubChem-only ones).")
    out()
    t = exposure_all(d)
    rows = []
    for kind_name in ("simulated", "measured"):
        x = t[t.kind == kind_name]
        r = {"positives": kind_name, "molecules": len(x)}
        for c in ("raw_cosine", "cos_sim67", "cos_sim50", "cos_final30"):
            r[c.replace("raw_cosine", "mean of three").replace("cos_", "")] = ci_text(boot_ci(x[c].values))
        r["sim67 - final30"] = ci_text(boot_ci((x.cos_sim67 - x.cos_final30).values))
        r["sim50 - final30"] = ci_text(boot_ci((x.cos_sim50 - x.cos_final30).values))
        rows.append(r)
    table(pd.DataFrame(rows))
    numbers["q3_favour_all"] = rows
    rows = []
    for ds in DATASETS:
        x = t[(t.kind == "simulated") & (t.dataset == ds)]
        rows.append({"dataset": NAMES[ds], "molecules": len(x), "sim67": ci_text(boot_ci(x.cos_sim67.values)), "final30": ci_text(boot_ci(x.cos_final30.values)),
                     "sim67 - final30": ci_text(boot_ci((x.cos_sim67 - x.cos_final30).values))})
    out("**The answers themselves.** Does sim67 (or sim50) place the answer better than final30 does when the answer is a simulated positive, "
        "more than when it is not? The answer's percentile among every same-formula candidate, final30's minus the checkpoint's (positive: the "
        "checkpoint trained with simulated spectra places the answer better), for answers on the simulated list and the others, among the "
        "molecules no ranker saw with a measured spectrum; the last column is the difference between the two groups.")
    out()
    rows = []
    x = d[d.place.notna() & ~d.answer_in_measured.astype(bool)]
    for ds in ("casmi2022_transfer", "casmi2017", "enveda_natural_products", "all"):
        y = x if ds == "all" else x[x.dataset == ds]
        for ck in ("sim67", "sim50"):
            a = (y.final30_pct_all - y[f"{ck}_pct_all"])[y.answer_in_simulated.astype(bool)].values
            o = (y.final30_pct_all - y[f"{ck}_pct_all"])[~y.answer_in_simulated.astype(bool)].values
            rows.append({"dataset": NAMES.get(ds, "the three"), "checkpoint": ck, "answers on the simulated list (n)": f"{ci_text(boot_ci(a))} ({len(a)})",
                         "answers not on it (n)": f"{ci_text(boot_ci(o))} ({len(o)})", "on - not on": ci_text(boot_diff(a, o, np.mean))})
    table(pd.DataFrame(rows))
    numbers["q3_answers_did"] = rows
    out("Simulated positives, per dataset:")
    out()
    table(pd.DataFrame(rows))


def exposure_all(d) -> pd.DataFrame:
    from fingerprints import OUT as FP
    meas = set(pd.read_parquet(FP / "measured_keys.parquet").molecule_key)
    simk = set(pd.read_parquet(FP / "simulated_keys.parquet").molecule_key)
    res = []
    for ds in DATASETS:
        t = pd.read_parquet(OUT / f"{ds}_all.parquet", columns=["molecule_id", "key", "formula_key", "raw_cosine", "cos_sim67", "cos_sim50", "cos_final30"])
        a = d[(d.dataset == ds) & d.place.notna()][["molecule_id", "answer_key"]]
        fk = t.merge(a, left_on=["molecule_id", "key"], right_on=["molecule_id", "answer_key"])[["molecule_id", "formula_key", "answer_key"]]
        t = t.merge(fk, on=["molecule_id", "formula_key"])
        t = t[t.key != t.answer_key]
        t["meas"] = t.key.isin(meas)
        t["sim"] = t.key.isin(simk)
        cs = ["raw_cosine", "cos_sim67", "cos_sim50", "cos_final30"]
        for c in cs:
            t[c] = t.groupby("molecule_id")[c].rank(ascending=False, pct=True)
        non = t[~t.meas & ~t.sim].groupby("molecule_id")[cs].mean()
        for kind_name, flag in (("simulated", t.sim), ("measured", t.meas)):
            pos = t[flag].groupby("molecule_id")[cs].mean()
            diff = (non - pos).dropna()
            res.append(diff.reset_index().assign(dataset=ds, kind=kind_name))
    return pd.concat(res, ignore_index=True)


def q4(d):
    out("## 4. Agreement")
    out()
    x = d[d.place.notna()]
    rows = []
    from scipy.stats import spearmanr
    for ds in DATASETS + ("all",):
        y = x if ds == "all" else x[x.dataset == ds]
        r = {"dataset": NAMES.get(ds, "the three"), "n": len(y)}
        for a, bb in (("sim67", "sim50"), ("sim67", "final30"), ("sim50", "final30"), ("ranker", "glacier")):
            z = y[[f"{a}_pct_short", f"{bb}_pct_short"]].dropna()
            r[f"{a} ~ {bb}"] = spearmanr(z.iloc[:, 0], z.iloc[:, 1]).statistic if len(z) > 4 else np.nan
        for a in ("sim67", "sim50", "final30", "ranker", "glacier"):
            r[f"{a}: best 10 %"] = (y[f"{a}_pct_short"] <= 0.10).mean()
        rows.append(r)
    out("Rank correlation of the answer's within-formula percentile between models (shortlisted isomers), and the share of molecules where "
        "each model puts the answer in the best 10 % of its isomers:")
    out()
    table(pd.DataFrame(rows))
    out("Do the three checkpoints fail on the same molecules? Molecules by how many of the three put the answer in the best 10 %:")
    out()
    out("(A molecule whose answer has no other isomer in the shortlist has no percentile and is left out of the counts below.)")
    out()
    x = x.dropna(subset=["sim67_pct_short", "sim50_pct_short", "final30_pct_short"]).copy()
    x["n_ckpt"] = sum((x[f"{a}_pct_short"] <= 0.10).astype(int) for a in ("sim67", "sim50", "final30"))
    t = x.groupby("dataset").n_ckpt.value_counts().unstack(fill_value=0).reindex(columns=[0, 1, 2, 3], fill_value=0)
    t.columns = ["none of the three", "one", "two", "all three"]
    exp = x.groupby("dataset").apply(lambda g: len(g) * np.prod([1 - (g[f"{a}_pct_short"] <= 0.10).mean() for a in ("sim67", "sim50", "final30")]),
                                     include_groups=False)
    t["none of the three if they failed independently"] = exp.reindex(t.index).values
    t = t.reset_index()
    t["dataset"] = t.dataset.map(NAMES)
    table(t)
    out("The ranker (mean of three) and GLACIER, best 10 % of the isomers (molecules with GLACIER's term):")
    out()
    y = x[x.has_glacier].dropna(subset=["ranker_pct_short", "glacier_pct_short"]).copy()
    y["agree"] = np.select([(y.ranker_pct_short <= .1) & (y.glacier_pct_short <= .1), (y.ranker_pct_short <= .1), (y.glacier_pct_short <= .1)],
                           ["both", "the ranker only", "GLACIER only"], "neither")
    rows = []
    for ds in DATASETS:
        g = y[y.dataset == ds]
        out(f"- {NAMES[ds]}: neither {int((g.agree == 'neither').sum())} of {len(g)}; if the two failed independently "
            f"{len(g) * (g.ranker_pct_short > .1).mean() * (g.glacier_pct_short > .1).mean():.1f}")
    out()
    for ds in DATASETS:
        for a in ("both", "the ranker only", "GLACIER only", "neither"):
            z = y[(y.dataset == ds) & (y.agree == a)]
            rows.append({"dataset": NAMES[ds], "best 10 %": a, "n": len(z), "MRR@25": rr(z.place).mean() if len(z) else np.nan,
                         "answer first": (z.place == 1).mean() if len(z) else np.nan})
    table(pd.DataFrame(rows))
    out("What characterises the molecules where neither model places the answer in the best 10 % (the three datasets pooled, molecules with "
        "GLACIER's term; medians or shares, and the difference neither minus the rest with its 95 % bootstrap interval):")
    out()
    y["neither"] = y.agree == "neither"
    feats = [("answer_mass", "monoisotopic mass (Da)"), ("n_isomers_all", "same-formula candidates"), ("answer_nearest_any", "nearest training similarity"),
             ("answer_heavy_atoms", "heavy atoms"), ("answer_rings", "rings"), ("answer_aromatic_rings", "aromatic rings"),
             ("answer_fraction_sp3", "fraction sp3"), ("answer_n_N", "N atoms"), ("answer_n_O", "O atoms"), ("answer_stereocentres", "stereocentres"),
             ("answer_glycoside_like", "glycoside-like (share)"), ("answer_n_halogen", "halogen atoms"), ("answer_np", "NP-likeness"),
             ("pubchem_only", "PubChem-only answer (share)"), ("negative", "negative-mode query (share)"), ("in_massspecgym", "in MassSpecGym (share)")]
    y["negative"] = y.family == "negative family only"
    rows = []
    for c, lab in feats:
        a = y.loc[y.neither, c].astype(float).values
        o = y.loc[~y.neither, c].astype(float).values
        share = y[c].dtype == bool or c in ("pubchem_only", "negative", "in_massspecgym", "answer_glycoside_like")
        stat = np.mean if share else np.median
        dif = boot_diff(a, o, stat)
        rows.append({"descriptor": lab, "neither (n)": f"{fmt(stat(a[np.isfinite(a)]))} ({np.isfinite(a).sum()})",
                     "the rest (n)": f"{fmt(stat(o[np.isfinite(o)]))} ({np.isfinite(o).sum()})", "difference": ci_text(dif)})
    table(pd.DataFrame(rows))
    numbers["q4_neither"] = rows


def boot_diff(a, o, stat):
    a, o = a[np.isfinite(a)], o[np.isfinite(o)]
    if not len(a) or not len(o):
        return np.nan, np.nan, np.nan
    ia = RNG.integers(0, len(a), (B, len(a)))
    io = RNG.integers(0, len(o), (B, len(o)))
    s = np.array([stat(a[i]) - stat(o[j]) for i, j in zip(ia, io)])
    return float(stat(a) - stat(o)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def q5(d):
    out("## 5. The total misses")
    out()
    x = d[d.place.notna()].copy()
    out("Answers outside the shortlist (beyond the first 100 by the shortlist's score: the prior, the formula fit and the ranker's cosine), and "
        "answers beyond the first 100 by the ranker's cosine alone among every candidate:")
    out()
    rows = []
    for ds in DATASETS:
        y = x[x.dataset == ds]
        o = y[~y.answer_shortlisted.astype(bool)]
        c = y[y.ranker_place_every_candidate > 100]
        rows.append({"dataset": NAMES[ds], "answers a candidate": len(y), "outside the shortlist": len(o), "beyond 100 by the cosine alone": len(c),
                     "both": int(((~y.answer_shortlisted.astype(bool)) & (y.ranker_place_every_candidate > 100)).sum()),
                     "cosine-alone place of those, median": c.ranker_place_every_candidate.median(),
                     "final30's place of those, median": c.final30_place_every_candidate.median(),
                     "candidates per molecule, median": y.n_candidates.median()})
    table(pd.DataFrame(rows))
    numbers["q5_counts"] = rows
    c = x[x.ranker_place_every_candidate > 100].copy()
    r = x[x.ranker_place_every_candidate <= 100].copy()
    out(f"What the {len(c)} answers beyond 100 by the ranker's cosine share, against the other {len(r)} (pooled; medians or shares; difference with "
        "its 95 % bootstrap interval):")
    out()
    c["neg"] = c.family == "negative family only"
    r["neg"] = r.family == "negative family only"
    c["notcmp"] = c.family.str.startswith("not compared")
    r["notcmp"] = r.family.str.startswith("not compared")
    c["fr1"] = c.answer_formula_rank == 1
    r["fr1"] = r.answer_formula_rank == 1
    feats = [("answer_mass", "monoisotopic mass (Da)", np.median), ("n_isomers_all", "same-formula candidates", np.median),
             ("n_candidates", "candidates of the molecule", np.median), ("ranker_pct_all", "cosine percentile among every same-formula candidate", np.median),
             ("fr1", "the answer's formula ranked first (share)", np.mean), ("answer_annotated", "annotated answer (share)", np.mean),
             ("answer_nearest_any", "nearest training similarity", np.median), ("answer_in_simulated", "answer in the simulated list (share)", np.mean),
             ("answer_np", "NP-likeness", np.median), ("answer_glycoside_like", "glycoside-like (share)", np.mean),
             ("answer_heavy_atoms", "heavy atoms", np.median), ("answer_n_halogen", "halogen atoms", np.mean),
             ("neg", "negative-mode query (share)", np.mean), ("notcmp", "[M+Na]+ or other uncompared adduct only (share)", np.mean),
             ("answer_glacier", "GLACIER's cosine of the answer", np.median), ("glacier_pct_short", "GLACIER's percentile of the answer", np.median)]
    rows = []
    for col, lab, stat in feats:
        a, o = c[col].astype(float).values, r[col].astype(float).values
        rows.append({"descriptor": lab, "beyond 100 (n)": f"{fmt(stat(a[np.isfinite(a)]) if np.isfinite(a).any() else np.nan)} ({np.isfinite(a).sum()})",
                     "the rest (n)": f"{fmt(stat(o[np.isfinite(o)]))} ({np.isfinite(o).sum()})", "difference": ci_text(boot_diff(a, o, stat))})
    table(pd.DataFrame(rows))
    numbers["q5_features"] = rows
    out("Their number of same-formula candidates, and how far down the cosine puts them among those:")
    out()
    rows = []
    for lab, z in (("beyond 100 by the cosine", c), ("the rest", r)):
        rows.append({"answers": lab, "n": len(z), "over 1,000 same-formula candidates": (z.n_isomers_all > 1000).mean(),
                     "over 3,000": (z.n_isomers_all > 3000).mean(), "cosine place within the formula, median": z.ranker_place_all.median(),
                     "cosine percentile within the formula, median": z.ranker_pct_all.median(), "within the best 10 % of the formula": (z.ranker_pct_all <= 0.1).mean()})
    table(pd.DataFrame(rows))
    numbers["q5_crowding"] = rows
    out("The answers beyond 100 by the cosine alone, by dataset and outcome:")
    out()
    t = c.groupby("dataset").outcome.value_counts().unstack(fill_value=0).reindex(columns=OUTCOMES, fill_value=0).reset_index()
    t["dataset"] = t.dataset.map(NAMES)
    table(t)


def causes(d, refs):
    out("## The causes of the beaten answers")
    out()
    b = d[d.place > 1].copy()
    hr = refs[refs.instrument_class.isin(HIGH_RES)]
    m = hr[hr.dataset.isin(DATASETS)].groupby(["dataset", "molecule_id"]).agg(ref_pct=("cos_pct", "mean"), ref_cos=("cos_answer", "mean"))
    b = b.merge(m.reset_index(), on=["dataset", "molecule_id"], how="left")
    pos_cos = b.answer_glacier_pos.where(b.answer_glacier_pos.notna(), b.ref_cos)
    b["c_poor"] = (pos_cos < POOR).fillna(False).astype(bool)
    b["c_isomer"] = (b.has_glacier & ~b.c_poor & (b.winner_glacier >= b.answer_glacier)).astype(bool)
    b["c_query"] = (~b.has_glacier | (b.family == "negative family only") | (b.ref_pct.notna() & (b.glacier_pct_short - b.ref_pct >= 0.25))).astype(bool)
    b["c_novel"] = (b.answer_nearest_any < UNLIKE).fillna(False).astype(bool)
    b["c_exposure"] = ((b.winner_in_measured | b.winner_in_simulated) & ~(b.answer_in_measured | b.answer_in_simulated)
                       & (b.winner_ranker > b.answer_ranker)).fillna(False).astype(bool)
    cs = ["c_poor", "c_isomer", "c_query", "c_novel", "c_exposure"]
    lab = {"c_poor": "the answer's simulation is poor", "c_isomer": "an isomer's simulation matches as well", "c_query": "the query is not comparable with the simulation",
           "c_novel": "the answer is unlike anything in training", "c_exposure": "the winner was a training positive and the answer was not"}
    b["c_none"] = ~b[cs].any(axis=1)
    b["glacier_for_answer"] = b.has_glacier & (b.answer_glacier > b.winner_glacier)
    rows = []
    for ds in DATASETS + ("all",):
        y = b if ds == "all" else b[b.dataset == ds]
        r = {"dataset": NAMES.get(ds, "the three"), "beaten answers": len(y)}
        for c in cs + ["c_none"]:
            r[lab.get(c, "none of these")] = f"{int(y[c].sum())} ({y[c].mean():.0%})"
        r["(marker) GLACIER prefers the answer to the winner"] = f"{int(y.glacier_for_answer.sum())} ({y.glacier_for_answer.mean():.0%})"
        rows.append(r)
    table(pd.DataFrame(rows))
    numbers["causes"] = rows
    out("The cause \"the query is not comparable\" by its three tests (a molecule may pass more than one):")
    out()
    rows = []
    for ds in DATASETS + ("all",):
        y = b if ds == "all" else b[b.dataset == ds]
        rows.append({"dataset": NAMES.get(ds, "the three"), "no GLACIER term ([M+Na]+ or another uncompared adduct only)": int((~y.has_glacier).sum()),
                     "negative-family query spectra only": int((y.family == "negative family only").sum()),
                     "the query places the answer at least 0.25 worse than a reference [M+H]+ spectrum": int((y.ref_pct.notna() & (y.glacier_pct_short - y.ref_pct >= 0.25)).sum()),
                     "beaten answers with a reference [M+H]+ spectrum": int(y.ref_pct.notna().sum())})
    table(pd.DataFrame(rows))
    numbers["causes_query"] = rows
    out("Overlaps (the three datasets pooled): the number of beaten answers under each pair of causes.")
    out()
    t = pd.DataFrame({lab[a]: [int((b[a] & b[c]).sum()) for c in cs] for a in cs}, index=[lab[c] for c in cs]).reset_index().rename(columns={"index": ""})
    table(t)
    rows = []
    for ds in DATASETS:
        y = b[b.dataset == ds]
        for st, z in y.groupby("stratum"):
            r = {"dataset": NAMES[ds], "stratum": st, "beaten": len(z)}
            for c in cs + ["c_none"]:
                r[lab.get(c, "none of these")] = int(z[c].sum())
            rows.append(r)
    out("By stratum:")
    out()
    table(pd.DataFrame(rows))
    return b[["dataset", "molecule_id"] + cs + ["c_none"]]


def main():
    d = load()
    refs = pd.read_parquet(OUT / "simulator_refs.parquet")
    pairs = pd.read_parquet(OUT / "simulator_pairs.parquet")
    iso = pd.read_parquet(OUT / "isomers_exposure.parquet")
    out("# Tables of the part `models` (generated by scripts/analyse_models.py)")
    out()
    outcomes_table(d)
    q1(d, refs, pairs)
    q2(d)
    q3(d, None)
    q4(d)
    q5(d)
    c = causes(d, refs)
    (PAGE / "models_tables.md").write_text("\n".join(lines) + "\n")
    keep = ["dataset", "molecule_id", "stratum", "outcome", "place", "query_adducts", "family", "query_energy", "answer_key", "answer_formula", "answer_mass",
            "pubchem_only", "in_massspecgym_train", "n_candidates", "n_isomers_all", "n_isomers_short", "answer_shortlisted", "answer_shortlist_place", "answer_formula_rank",
            "answer_annotated", "winner_key", "winner_same_formula", "winner_annotated",
            "answer_glacier", "winner_glacier", "answer_glacier_pos", "winner_glacier_pos", "glacier_place_short", "glacier_pct_short",
            *[f"{m}_{k}" for m in ("ranker", "sim67", "sim50", "final30") for k in ("place_short", "pct_short", "place_all", "pct_all")],
            "answer_ranker", "winner_ranker", "ranker_place_every_candidate", "final30_place_every_candidate",
            "answer_nearest_measured", "answer_nearest_simulated", "answer_nearest_any", "answer_in_measured", "answer_in_simulated",
            "winner_nearest_measured", "winner_nearest_simulated", "winner_in_measured", "winner_in_simulated"]
    pm = d[keep].merge(c, on=["dataset", "molecule_id"], how="left")
    pm.rename(columns={c: "cause_" + c[2:] for c in c.columns if c.startswith("c_")}).to_csv(PAGE / "models_per_molecule.csv", index=False, float_format="%.4f")
    (PAGE / "models_numbers.json").write_text(json.dumps(numbers, indent=1, default=str) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
