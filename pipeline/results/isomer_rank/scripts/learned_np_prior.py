"""A learned natural-product prior for the PubChem-only class: the experiment of
pipeline/results/isomer_rank/learned_np_prior.md.

  P=pipeline/results/isomer_rank/scripts/learned_np_prior.py
  .venv/bin/python -I $P sample                       # the training pairs from the index (20 s)
  .venv/bin/python -I $P featurize --processes 6      # their features (70 s)
  .venv/bin/python -I $P train --processes 6          # logistic regression and xgboost, AUC on the held-out formulas (2 min)
  .venv/bin/python -I $P within --processes 3         # held-out natural products among their formula's PubChem-only isomers
  .venv/bin/python -I $P score --processes 6          # the kept rows and a sample of each class (the guard's normaliser; 5 min)
  .venv/bin/python -I $P score-all --processes 6      # every candidate of the development and external molecules (7 min)
  .venv/bin/python -I $P develop-full                 # the real and pseudo-PubChem-only views, the grid and the choice (10 min)
  .venv/bin/python -I $P guard --variants NAME xgb 1.25 ...   # GNPS timsTOF stress, read only
  .venv/bin/python -I $P external --name NAME --col xgb --w 1.25 --check   # once
  .venv/bin/python -I $P record                       # pipeline/results/isomer_rank/learned_np_prior.json

The training pairs: positives are the index's COCONUT structures (`in_coconut`) of formulas of mass 200 to 700 that hold
at least one PubChem-only structure; each positive is paired with one PubChem-only structure (no annotation flag)
drawn at random from its own formula. Every structure whose competition key is an answer of any evaluation dataset or
of the held-out list (legacy-pipeline/benchmark/frozen/final_slice_t1.txt) is removed from both. A tenth of the
formulas (by a hash of the formula key) is held out for the classifier's own reading. Since no answer is trained on,
the classifier never saw any development or external answer, whatever the fold.

The harnesses of the prior are the other branch's (scripts/structure_prior.py of exp-structure-prior, merged here),
reading its prepared tables in that worktree's build (read only): its every-candidate real and pseudo-PubChem-only views
(`Full`, development) and its kept-100 harness (the default's kept 100 re-ranked, board-like; the guard and the external
check, after the shortlist as the other branch read its +0.055).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "build/learned_np_prior"
HELD_OUT = Path("/home/dean/mass-spec/legacy-pipeline/benchmark/frozen/final_slice_t1.txt")
TIER1 = Path("/home/dean/mass-spec/build/benchmark/tier1_answers.parquet")
N_POS = 220_000
TEST_SHARE = 0.1
SEED = 0


def excluded_keys() -> set:
    from pipeline.evaluation import catalog
    keys = set()
    for ds in catalog.index()["datasets"]:
        a = catalog.answers(ds)
        keys |= set(a.metric_key.dropna()) | set(a.plain_ik14.dropna())
    ids = {x.strip() for x in HELD_OUT.read_text().splitlines() if x.strip() and not x.startswith("#")}
    t1 = pd.read_parquet(TIER1, columns=["molecule_id", "molecule_key", "inchikey14"])
    t1 = t1[t1.molecule_id.isin(ids)]
    keys |= set(t1.molecule_key.dropna()) | set(t1.inchikey14.dropna())
    return keys


def sample(a) -> None:
    import pyarrow as pa
    from pipeline.formula.rules import MASSES, unpack_keys
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank import score as S
    t0 = time.time()
    ix = Index()
    T = ix.table
    n = T.num_rows
    coconut = T.column("in_coconut").to_numpy()
    ann = np.zeros(n, bool)
    for f in S.ANNOTATION_FLAGS:
        ann |= T.column(f).to_numpy()
    form = np.repeat(np.arange(len(ix.keys)), np.diff(ix.starts))
    mass = unpack_keys(ix.keys) @ MASSES
    print(f"flags read: {n:,} rows, {time.time() - t0:.0f} s", flush=True)
    pub = np.flatnonzero(~ann)
    pub_form = form[pub]
    n_pub = np.bincount(pub_form, minlength=len(ix.keys))
    pub_start = np.concatenate([[0], np.cumsum(n_pub)])
    pos_pool = np.flatnonzero(coconut & (mass[form] >= 200) & (mass[form] <= 700) & (n_pub[form] > 0))
    rng = np.random.default_rng(SEED)
    pos = np.sort(rng.choice(pos_pool, min(N_POS, len(pos_pool)), replace=False))
    f = form[pos]
    neg = pub[pub_start[f] + (rng.random(len(pos)) * n_pub[f]).astype(np.int64)]
    print(f"positives in the pool {len(pos_pool):,}, sampled {len(pos):,}; formulas {len(np.unique(f)):,}", flush=True)
    rows = np.concatenate([pos, neg])
    label = np.concatenate([np.ones(len(pos), np.int8), np.zeros(len(neg), np.int8)])
    pair = np.concatenate([np.arange(len(pos)), np.arange(len(pos))])
    order = np.argsort(rows, kind="stable")
    rows, label, pair = rows[order], label[order], pair[order]
    # the key and SMILES of the chosen rows, batch by batch of the memory-mapped file (a take on the whole table loads whole columns)
    keys, smiles = [], []
    starts = np.cumsum([0] + [len(b) for b in T.column("key").chunks])
    kc, sc = T.column("key").chunks, T.column("smiles").chunks
    for i in range(len(kc)):
        sel = rows[(rows >= starts[i]) & (rows < starts[i + 1])] - starts[i]
        if len(sel):
            idx = pa.array(sel)
            keys.extend(kc[i].take(idx).to_pylist())
            smiles.extend(sc[i].take(idx).to_pylist())
    d = pd.DataFrame({"row": rows, "label": label, "pair": pair, "formula": form[rows], "formula_key": ix.keys[form[rows]], "mass": mass[form[rows]],
                      "key": keys, "smiles": smiles})
    ex = excluded_keys()
    bad_pairs = set(d.pair[d.key.isin(ex)])
    d = d[~d.pair.isin(bad_pairs)].reset_index(drop=True)
    h = (d.formula_key.to_numpy(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    d["test"] = (h % np.uint64(1000)).astype(np.int64) < int(TEST_SHARE * 1000)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "pairs.parquet")
    rec = {"positives_pool": int(len(pos_pool)), "pairs_sampled": int(len(pos)), "pairs_removed_for_an_answer_key": len(bad_pairs),
           "excluded_keys": len(ex), "rows": int(len(d)), "test_rows": int(d.test.sum()), "formulas": int(d.formula.nunique()),
           "seconds": round(time.time() - t0, 1)}
    (OUT / "sample.json").write_text(json.dumps(rec, indent=1))
    print(rec, flush=True)


def featurize(a) -> None:
    from scipy import sparse
    from pipeline.isomer_rank import np_classifier as C
    d = pd.read_parquet(OUT / "pairs.parquet")
    t0 = time.time()
    X, desc, ok = C.features(d.smiles.tolist(), a.processes)
    sparse.save_npz(OUT / "pairs_X.npz", X)
    np.save(OUT / "pairs_desc.npy", desc)
    np.save(OUT / "pairs_ok.npy", ok)
    print(f"{len(d):,} SMILES, {int((~ok).sum())} unreadable, {time.time() - t0:.0f} s", flush=True)


def auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    return round(float(roc_auc_score(y[ok], s[ok])), 4)


def platt(z, y) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def train(a) -> None:
    """The logistic regression (shipped as JSON) and a gradient-boosted model (xgboost, a comparison, its own JSON
    format), trained on the pairs of nine tenths of the formulas; their AUC on the held-out formulas' pairs beside
    NP_Score's and SA_Score's; Platt's calibration of each on the held-out pairs (a log-odds at even odds of a natural
    product and a PubChem-only isomer)."""
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression
    import xgboost as xgb
    from pipeline.isomer_rank import np_classifier as C
    d = pd.read_parquet(OUT / "pairs.parquet")
    X = sparse.load_npz(OUT / "pairs_X.npz")
    desc = np.load(OUT / "pairs_desc.npy")
    ok = np.load(OUT / "pairs_ok.npy")
    y = d.label.to_numpy()
    tr = ok & ~d.test.to_numpy()
    te = ok & d.test.to_numpy()
    model = {"fold": C.FOLD, "descriptors": list(C.DESCRIPTORS), "desc_mean": np.nanmean(desc[tr], 0).tolist(),
             "desc_scale": np.maximum(np.nanstd(desc[tr], 0), 1e-6).tolist()}
    Z = C.design(X, desc, model)
    rec = {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "auc": {}}
    t0 = time.time()
    lr = LogisticRegression(C=a.C, max_iter=2000, solver="lbfgs").fit(Z[tr], y[tr])
    rec["lr_seconds"] = round(time.time() - t0, 1)
    model.update(coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]), C=a.C)
    z_lr = Z @ lr.coef_[0] + lr.intercept_[0]
    model["platt"] = list(platt(z_lr[te], y[te]))
    t0 = time.time()
    gb = xgb.XGBClassifier(n_estimators=a.trees, max_depth=7, learning_rate=0.1, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                           n_jobs=a.processes, eval_metric="logloss")
    gb.fit(Z[tr], y[tr])
    rec["xgb_seconds"] = round(time.time() - t0, 1)
    z_gb = gb.predict(xgb.DMatrix(Z), output_margin=True) if False else gb.get_booster().predict(xgb.DMatrix(Z), output_margin=True)
    gb.get_booster().save_model(str(OUT / "xgb.json"))
    pg = platt(z_gb[te], y[te])
    rec["auc"] = {"logistic regression": auc(y[te], z_lr[te]), "gradient boosting (xgboost)": auc(y[te], z_gb[te]),
                  "NP_Score": auc(y[te], desc[te, 0]), "SA_Score (lower is more natural-product-like? read as -SA)": auc(y[te], -desc[te, 2]),
                  "train AUC, logistic regression": auc(y[tr], z_lr[tr]), "train AUC, gradient boosting": auc(y[tr], z_gb[tr])}
    rec["platt"] = {"logistic regression": model["platt"], "gradient boosting": list(pg)}
    (OUT / "lr_model.json").write_text(json.dumps(model))
    (OUT / "xgb_platt.json").write_text(json.dumps({"platt": list(pg)}))
    (OUT / "train.json").write_text(json.dumps(rec, indent=1))
    top = np.argsort(-np.abs(lr.coef_[0][C.FOLD:]))
    print(json.dumps(rec, indent=1))
    print("descriptor weights (standardised), largest first:", [(C.DESCRIPTORS[i], round(float(lr.coef_[0][C.FOLD + i]), 3)) for i in top[:15]], flush=True)


class Scorers:
    """The classifiers' calibrated log-odds of feature rows: 'lr' (the JSON model), 'xgb', and 'np' (NP_Score)."""

    def __init__(self, lr_path=None):
        import xgboost as xgb
        from pipeline.isomer_rank import np_classifier as C
        self.C = C
        self.lr = C.load(lr_path or OUT / "lr_model.json")
        self.gb = xgb.Booster()
        self.gb.load_model(str(OUT / "xgb.json"))
        self.gb.set_param({"nthread": 6})  # the session's process budget
        self.gp = json.loads((OUT / "xgb_platt.json").read_text())["platt"]

    def all(self, X, desc, ok) -> dict:
        import xgboost as xgb
        Z = self.C.design(X, desc, self.lr)
        lr = self.C.log_odds_from(X, desc, ok, self.lr)
        gb = self.gp[0] * self.gb.predict(xgb.DMatrix(Z), output_margin=True) + self.gp[1]
        return {"lr": lr, "xgb": np.where(ok, gb, np.nan), "np": desc[:, 0]}


def within(a) -> None:
    """The within-formula reading: held-out natural products (positives of the held-out formulas), each placed among the
    PubChem-only structures of its formula (every one, or a random `--cap` of them), by each score."""
    import pyarrow as pa
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank import score as S
    from pipeline.isomer_rank import np_classifier as C
    d = pd.read_parquet(OUT / "pairs.parquet")
    pos = d[d.test & (d.label == 1)].drop_duplicates("formula").sample(a.n, random_state=SEED)
    ix = Index()
    ex = excluded_keys()
    rng = np.random.default_rng(SEED)
    rows = []
    for _, p in pos.iterrows():
        t = ix.entries(int(p.formula_key)).select(["key", "smiles", *S.ANNOTATION_FLAGS]).to_pandas()
        t = t[~S.annotated({f: t[f].to_numpy(bool) for f in S.ANNOTATION_FLAGS}) & ~t.key.isin(ex)]
        n_all = len(t)
        if len(t) > a.cap:
            t = t.iloc[np.sort(rng.choice(len(t), a.cap, replace=False))]
        rows.append(pd.DataFrame({"formula": p.formula, "is_np": False, "smiles": t.smiles.to_numpy(), "n_all": n_all}))
        rows.append(pd.DataFrame({"formula": [p.formula], "is_np": [True], "smiles": [p.smiles], "n_all": [n_all]}))
    r = pd.concat(rows, ignore_index=True)
    X, desc, ok = C.features(r.smiles.tolist(), a.processes)
    sc = Scorers().all(X, desc, ok)
    out = {"natural products": int(len(pos)), "cap": a.cap, "pubchem_only_isomers_median": float(r[r.is_np].n_all.median()),
           "formulas_capped": int((r[r.is_np].n_all > a.cap).sum())}
    for name, v in sc.items():
        r["v"] = np.nan_to_num(v, nan=-1e9)
        g = r.groupby("formula")
        place = {}
        frac = {}
        for f, x in g:
            s = x.v[x.is_np].iloc[0]
            others = x.v[~x.is_np].to_numpy()
            place[f] = 1 + int((others > s).sum())
            frac[f] = (others > s).mean() if len(others) else 0.0
        pl = pd.Series(place)
        out[name] = {"median_place": float(pl.median()), "share_first": round(float((pl == 1).mean()), 3),
                     "share_in_first_10": round(float((pl <= 10).mean()), 3), "median_share_of_isomers_above": round(float(pd.Series(frac).median()), 4),
                     "mean_share_of_isomers_above": round(float(pd.Series(frac).mean()), 4)}
    (OUT / "within.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


# --------------------------------------------------------------------------------- the prior, on the harness's tables

SPB = Path("/home/dean/mass-spec-exp-structure-prior/build/structure_prior")  # the other branch's prepared tables (read only)
RUNS = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
VIEW = "up_to_3_spectra"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
GUARD = "gnps_timstof_stress"
EXT = ("casmi2022_transfer", "casmi2017")
K = {"default": 200, GUARD: 100}  # candidates sampled per molecule and class beyond the kept 100, for each class's normaliser


def harness():
    """The other branch's harness module, reading its prepared tables (OUT set to its build: read only here)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("structure_prior_harness", ROOT / "pipeline/results/isomer_rank/scripts/structure_prior.py")
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    h.OUT = SPB
    return h


def sample_rows(ds: str) -> pd.DataFrame:
    """Every kept row of the molecules the harness read and, beyond them, the first K[ds] candidates of each molecule and
    class by a hash of the key (the same structures for molecules that share formulas), each standing for its share of
    the class's candidates beyond the kept rows (`weight`)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pipeline.isomer_rank import score as S
    kept = pd.read_parquet(SPB / f"{ds}.parquet", columns=["molecule_id", "key", "score"])
    kept = kept[np.isfinite(kept.score)]
    mols = list(kept.molecule_id.unique())
    path = RUNS / ds / VIEW / "formula_to_isomer" / "candidates.parquet"
    t = pq.read_table(path, columns=["molecule_id", "key", *S.ANNOTATION_FLAGS], filters=pc.field("molecule_id").isin(mols)).to_pandas()
    t = t.drop_duplicates(["molecule_id", "key"]).reset_index(drop=True)
    t["annotated"] = S.annotated({c: t[c].fillna(False).to_numpy(bool) for c in S.ANNOTATION_FLAGS})
    t = t[["molecule_id", "key", "annotated"]]
    t["kept"] = pd.MultiIndex.from_arrays([t.molecule_id, t.key]).isin(pd.MultiIndex.from_arrays([kept.molecule_id, kept.key]))
    n_rest = t[~t.kept].groupby(["molecule_id", "annotated"]).size()
    rest = t[~t.kept].assign(h=pd.util.hash_array(t.key[~t.kept].to_numpy(object)))
    rest = rest.sort_values(["molecule_id", "annotated", "h"])
    rest = rest[rest.groupby(["molecule_id", "annotated"]).cumcount() < K.get(ds, K["default"])]
    k_rest = rest.groupby(["molecule_id", "annotated"]).size()
    rest["weight"] = (n_rest / k_rest).reindex(pd.MultiIndex.from_arrays([rest.molecule_id, rest.annotated])).to_numpy()
    out = pd.concat([t[t.kept].assign(weight=1.0), rest.drop(columns="h")], ignore_index=True)
    want = pd.MultiIndex.from_arrays([out.molecule_id, out.key])
    parts = []
    for b in pq.ParquetFile(path).iter_batches(columns=["molecule_id", "key", "smiles"], batch_size=1_000_000):
        x = b.to_pandas()
        parts.append(x[pd.MultiIndex.from_arrays([x.molecule_id, x.key]).isin(want)])
    sm = pd.concat(parts).drop_duplicates(["molecule_id", "key"]).set_index(["molecule_id", "key"]).smiles
    out["smiles"] = sm.reindex(want).to_numpy()
    return out


def score_tables(a) -> None:
    """Each dataset's sampled rows (sample_rows) with the log-odds of both classifiers and NP_Score; distinct SMILES
    computed once over every dataset."""
    from pipeline.isomer_rank import np_classifier as C
    t0 = time.time()
    tabs = {ds: sample_rows(ds) for ds in a.datasets}
    for ds, t in tabs.items():
        print(f"{ds}: {t.molecule_id.nunique()} molecules, {int(t.kept.sum()):,} kept rows, {int((~t.kept).sum()):,} sampled rows", flush=True)
    uniq = pd.Index(pd.unique(pd.concat([t.smiles for t in tabs.values()])))
    print(f"{len(uniq):,} distinct SMILES ({time.time() - t0:.0f} s)", flush=True)
    X, desc, ok = C.features(uniq.tolist(), a.processes)
    sc = Scorers().all(X, desc, ok)
    print(f"featurised and scored in {time.time() - t0:.0f} s; {int((~ok).sum())} unreadable", flush=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for ds, t in tabs.items():
        i = uniq.get_indexer(t.smiles)
        for k, v in sc.items():
            t[k] = v[i]
        t.drop(columns="smiles").to_parquet(OUT / "tables" / f"{ds}.parquet")
    (OUT / "score.json").write_text(json.dumps({"distinct_smiles": int(len(uniq)), "seconds": round(time.time() - t0, 1), "processes": a.processes,
                                                "rows": {ds: int(len(t)) for ds, t in tabs.items()}}, indent=1))


def score_all(a) -> None:
    """Every candidate of the molecules read (the development datasets' never-seen molecules of folds 0 to 4, every
    molecule of the external datasets) with both classifiers' log-odds and NP-likeness, for the full views (the
    pseudo-PubChem-only view's every-candidate rerun and the external check's exact normaliser). The competition key
    names one stored SMILES in the index (one entry per formula and key, no key under two formulas), so values are
    computed once per key and reused from the sampled tables."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pipeline.isomer_rank import np_classifier as C
    t0 = time.time()
    known = {}
    for f in [*(OUT / "tables").glob("*.parquet"), *(OUT / "all").glob("*.parquet")]:
        t = pd.read_parquet(f, columns=["key", "lr", "xgb", "np"]).drop_duplicates("key").set_index("key")
        known[str(f)] = t
    known = pd.concat(known.values())
    known = known[~known.index.duplicated()]
    sc = Scorers()
    (OUT / "all").mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        if (OUT / "all" / f"{ds}.parquet").exists():
            continue
        mols = list(pd.read_parquet(SPB / f"{ds}.parquet", columns=["molecule_id"]).molecule_id.unique())
        from pipeline.isomer_rank import score as S
        t = pq.read_table(RUNS / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "smiles", *S.ANNOTATION_FLAGS],
                          filters=pc.field("molecule_id").isin(mols)).to_pandas().drop_duplicates(["molecule_id", "key"])
        t["annotated"] = S.annotated({c: t[c].fillna(False).to_numpy(bool) for c in S.ANNOTATION_FLAGS})
        t = t[["molecule_id", "key", "smiles", "annotated"]]
        u = t.drop_duplicates("key")[["key", "smiles"]]
        u = u[~u.key.isin(known.index)]
        print(f"{ds}: {t.molecule_id.nunique()} molecules, {len(t):,} candidates, {len(u):,} keys to score ({time.time() - t0:.0f} s)", flush=True)
        vals = []
        for i in range(0, len(u), a.chunk):
            part = u.iloc[i:i + a.chunk]
            X, desc, ok = C.features(part.smiles.tolist(), a.processes)
            s = sc.all(X, desc, ok)
            vals.append(pd.DataFrame(s, index=part.key.to_numpy()))
            print(f"  {min(i + a.chunk, len(u)):,} of {len(u):,} ({time.time() - t0:.0f} s)", flush=True)
        if vals:
            known = pd.concat([known, *vals])
        v = known.reindex(t.key.to_numpy())
        out = pd.DataFrame({"molecule_id": t.molecule_id.to_numpy(), "key": t.key.to_numpy(), "annotated": t.annotated.to_numpy(), "kept": False, "weight": 1.0,
                            "lr": v.lr.to_numpy(), "xgb": v.xgb.to_numpy(), "np": v.np.to_numpy()})
        out.to_parquet(OUT / "all" / f"{ds}.parquet")
        del t, u, out
    print(f"done in {time.time() - t0:.0f} s", flush=True)


class Mine:
    """A dataset's sampled rows (score_tables) as the PubChem-only class's normaliser of a value column: per (molecule,
    class) the log of the weighted mean of exp(w * value), and each kept row's value. A row without a value (an
    unreadable SMILES) takes its molecule and class's mean."""

    def __init__(self, ds: str, source: str = "tables"):
        t = pd.read_parquet(OUT / source / f"{ds}.parquet")
        for c in ("lr", "xgb", "np"):
            t[c] = t[c].fillna(t.groupby(["molecule_id", "annotated"])[c].transform("mean")).fillna(0.0)
        self.t = t
        self.codes, self.index = pd.factorize(pd.MultiIndex.from_arrays([t.molecule_id, t.annotated]))
        self.w = t.weight.to_numpy(np.float64)
        self.n = np.bincount(self.codes, self.w)
        self.at = pd.Series(np.arange(len(t)), index=pd.MultiIndex.from_arrays([t.molecule_id, t.key]))

    def values(self, r: pd.DataFrame, col: str) -> np.ndarray:
        i = self.at.reindex(pd.MultiIndex.from_arrays([r.molecule_id, r.key])).to_numpy()
        ok = np.isfinite(i)
        out = np.full(len(r), np.nan)
        out[ok] = self.t[col].to_numpy()[i[ok].astype(np.int64)]
        return out

    def log_sum_exp(self, col: str, w: float) -> pd.Series:
        """(molecule, class) -> (log of the weighted sum of exp(w * value), the weighted count)."""
        x = w * self.t[col].to_numpy()
        k = len(self.n)
        mx = np.full(k, -np.inf)
        np.maximum.at(mx, self.codes, x)
        e = np.bincount(self.codes, self.w * np.exp(x - mx[self.codes]), k)
        return pd.Series(mx + np.log(e), index=self.index)


def share_delta2(r: pd.DataFrame, theirs, mine: Mine, w_ann: float, w_pub: float, col: str) -> np.ndarray:
    """The class-share form's change of each kept row's prior: the annotated class by NP-likeness with w_ann (the other
    branch's normaliser over every candidate), the PubChem-only class by `col` with w_pub (this harness's sampled
    normaliser; col 'np_full' is NP-likeness with the other branch's normaliser)."""
    idx = pd.MultiIndex.from_arrays([r.molecule_id, r.annotated])
    ann = r.annotated.to_numpy(bool)
    lme_a = theirs.log_mean_exp(w_ann, w_ann)
    n_all = pd.Series(theirs.n, index=theirs.index)
    if col == "np_full":
        lse_p = (theirs.log_mean_exp(w_pub, w_pub) + np.log(n_all))
        x = r.np.to_numpy()
    else:
        lse_p = mine.log_sum_exp(col, w_pub)
        x = mine.values(r, col)
        x = np.where(np.isfinite(x), x, np.nanmean(x) if np.isfinite(x).any() else 0.0)  # a row without a value (never a kept row)
    lse_a = lme_a + np.log(n_all)
    mol_ann = pd.MultiIndex.from_arrays([r.molecule_id, np.ones(len(r), bool)])
    mol_pub = pd.MultiIndex.from_arrays([r.molecule_id, np.zeros(len(r), bool)])
    la = lse_a.reindex(mol_ann).to_numpy()
    na = n_all.reindex(mol_ann).to_numpy()
    lp = lse_p.reindex(mol_pub).to_numpy()
    npub = (n_all.reindex(mol_pub).to_numpy())
    d_ann = w_ann * r.np.to_numpy() - (la - np.log(na))
    d_pub = w_pub * x - (lp - np.log(npub))
    d = np.where(ann, d_ann, d_pub)
    return np.where(np.isfinite(r.score.to_numpy()), np.nan_to_num(d), 0.0)


GRID = {"np": (0.0, 0.5, 1.0, 1.5, 2.0, 2.47, 3.0), "lr": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5), "xgb": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)}


def full_views(H):
    """The other branch's every-candidate views (Full: the real one and the pseudo-PubChem-only one, the shortlist drawn
    again), with this experiment's values per candidate: the PubChem-only class's spread by the column `xp`."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    class FullMine(H.Full):
        def __init__(self, ds, mols):
            super().__init__(ds, mols)
            t = pq.read_table(H.CAPTURE / f"{ds}_all.parquet", columns=["molecule_id", "key"], filters=pc.field("molecule_id").isin(list(mols.index))).to_pandas()
            v = pd.read_parquet(OUT / "all" / f"{ds}.parquet", columns=["molecule_id", "key", "lr", "xgb", "np"]).rename(columns={"np": "np_mine"})
            t = t.merge(v, on=["molecule_id", "key"], how="left", validate="many_to_one")
            self.cols = {}
            for c in ("lr", "xgb", "np_mine"):
                x = t[c].fillna(t.groupby("molecule_id")[c].transform("mean")).fillna(0.0).to_numpy(np.float64)
                self.cols[c] = x
            self.np_check = float(np.nanmax(np.abs(self.cols["np_mine"] - self.np)))
            self.xp = self.np

        def use(self, col):
            self.xp = self.np if col == "np" else self.cols[col]

        def delta(self, ann, w_ann, w_pub):
            wa = w_ann[self.mol] if np.ndim(w_ann) else w_ann
            x = np.where(ann, wa * self.np, w_pub * self.xp)
            code = self.mol * 2 + ann
            k = 2 * self.n_mol
            mx = np.full(k, -np.inf)
            np.maximum.at(mx, code, x)
            e = np.bincount(code, np.exp(x - mx[code]), k)
            n = np.bincount(code, minlength=k)
            return x - (mx + np.log(np.maximum(e, 1e-300)) - np.log(np.maximum(n, 1)))[code]
    return FullMine


def develop_full(a) -> None:
    """The development reading on the other branch's every-candidate views (Enveda natural products and Public natural
    products' never-seen molecules of folds 0 to 4): for each column (NP-likeness, the logistic regression's and the
    gradient-boosted model's log-odds) in the PubChem-only class, the annotated class by NP-likeness at develop2's
    w_annotated of the held-out fold, forms B (after the shortlist) and C (before it), a grid of w_pubchem_only; the
    real and pseudo views' changes, the manager's objective 0.64 x real + 0.36 x pseudo; the choice per column and form
    (the smallest weight within 0.001 of the maximum), on every development fold and cross-fitted (each fold read at the
    weight chosen on the other four)."""
    H = harness()
    FullMine = full_views(H)
    st = H.strata()
    rng = np.random.default_rng(0)
    w2 = json.loads((SPB / "develop2.json").read_text())
    data = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        ms = st[(st.dataset == ds) & st.fold.isin(H.FOLDS) & ~st.trained_on]
        f = FullMine(ds, ms)
        data[ds] = f
        r0 = f.read(False, "default")
        want = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0).reindex(f.mol_ids).to_numpy()
        print(f"{ds}: {f.n_mol} molecules, {len(f.mol):,} candidates; prior error {f.max_prior_error:.1e}; default reproduced: "
              f"{int((np.abs(r0['rr'] - want) > 1e-12).sum())} differ; NP-likeness here against np_all: largest difference {f.np_check:.1e}", flush=True)
    fold = np.concatenate([f.fold for f in data.values()])
    rr0 = {v: np.concatenate([f.read(v, "default")["rr"] for f in data.values()]) for v in (False, True)}
    rec = {"grid": [], "choice": {}, "cross_fitted": {}}
    per = {}
    for col in a.cols:
        for f in data.values():
            f.use(col)
        for form in a.forms:
            for wp in GRID[col]:
                row = {"column": col, "form": form, "w_pubchem_only": wp}
                for v, lab in ((False, "real"), (True, "pseudo")):
                    got, ins = [], []
                    for f in data.values():
                        w_ann = np.array([w2["weights_by_held_out_fold"][str(k)]["w_annotated"] for k in f.fold])
                        g = f.read(v, form, w_ann, wp)
                        got.append(g["rr"])
                        ins.append(g["in_shortlist"])
                    d = np.concatenate(got) - rr0[v]
                    per[(col, form, wp, lab)] = d
                    row[lab] = {**H.mean_ci(d, rng), "in_shortlist": round(float(np.concatenate(ins).mean()), 4)}
                row["objective"] = round(0.64 * row["real"]["mean"] + 0.36 * row["pseudo"]["mean"], 5)
                rec["grid"].append(row)
                print(f"{col:4s} {form} w_pub {wp:4}: real {row['real']['mean']:+.4f} [{row['real']['lo']:+.4f}, {row['real']['hi']:+.4f}] ({row['real']['up']}/{row['real']['down']})  "
                      f"pseudo {row['pseudo']['mean']:+.4f} [{row['pseudo']['lo']:+.4f}, {row['pseudo']['hi']:+.4f}] in-shortlist {row['pseudo']['in_shortlist']:.3f}  "
                      f"objective {row['objective']:+.4f}", flush=True)

            def choose(sel):
                o = {wp: 0.64 * per[(col, form, wp, "real")][sel].mean() + 0.36 * per[(col, form, wp, "pseudo")][sel].mean() for wp in GRID[col]}
                best = max(o.values())
                return min(wp for wp in GRID[col] if o[wp] >= best - 0.001)
            ch = choose(np.ones(len(fold), bool))
            rec["choice"][f"{col}/{form}"] = ch
            dr, dp = np.zeros(len(fold)), np.zeros(len(fold))
            byf = {}
            for k in H.FOLDS:
                w = choose(fold != k)
                byf[k] = w
                dr[fold == k] = per[(col, form, w, "real")][fold == k]
                dp[fold == k] = per[(col, form, w, "pseudo")][fold == k]
            rec["cross_fitted"][f"{col}/{form}"] = {"weights": byf, "real": H.mean_ci(dr, rng), "pseudo": H.mean_ci(dp, rng),
                                                     "objective": round(float(0.64 * dr.mean() + 0.36 * dp.mean()), 5)}
            c = rec["cross_fitted"][f"{col}/{form}"]
            print(f"  {col}/{form}: chosen {ch} on every fold; cross-fitted (weights {byf}): real {c['real']['mean']:+.4f} [{c['real']['lo']:+.4f}, {c['real']['hi']:+.4f}], "
                  f"pseudo {c['pseudo']['mean']:+.4f} [{c['pseudo']['lo']:+.4f}, {c['pseudo']['hi']:+.4f}], objective {c['objective']:+.4f}", flush=True)
    (OUT / f"develop_full_{a.tag}.json").write_text(json.dumps(rec, indent=1))


def guard(a) -> None:
    """GNPS timsTOF stress, the molecules the ranker never saw, folds 0 to 4 (read, never fitted): the annotated and the
    PubChem-only answers, with the weights chosen on every development fold."""
    H = harness()
    st = H.strata()
    rng = np.random.default_rng(0)
    th = H.Norm(GUARD)
    mi = Mine(GUARD)
    g = H.with_cls(H.load(GUARD), th)
    gm = H.guard_mols(st)
    base = H.rr(H.places(g, g.score.to_numpy()), gm)
    w_ann = json.loads((SPB / "develop2.json").read_text())["weights_all_folds"]["w_annotated"]
    out = {}
    for name, col, w in a.variants:
        got = H.rr(H.places(g, g.score.to_numpy() + share_delta2(g, th, mi, w_ann, float(w), col)), gm)
        out[name] = {"column": col, "w_pubchem_only": float(w), "w_annotated": w_ann,
                     **{lab: H.mean_ci((got - base)[sel.to_numpy()], rng) for lab, sel in (("annotated answers", ~gm.pubchem_only), ("PubChem-only answers", gm.pubchem_only))}}
        print(name, json.dumps(out[name]), flush=True)
    (OUT / f"guard_{a.tag}.json").write_text(json.dumps(out, indent=1))


def external(a) -> None:
    """CASMI 2022 transfer and CASMI 2017, read once with the variant chosen on development: the class-share form after
    the shortlist (the kept 100 re-ranked), the annotated class by NP-likeness (w_annotated on every development fold),
    the PubChem-only class by the chosen column and weight. The rows of the protocol, paired by molecule against the
    default, with hit@25. `--check` also reads the other branch's (B) (NP-likeness, 2.47, its own normaliser) to check
    that this harness gives its numbers (a variant already read there; disclosed)."""
    H = harness()
    st = H.strata()
    rng = np.random.default_rng(0)
    w_ann = json.loads((SPB / "develop2.json").read_text())["weights_all_folds"]["w_annotated"]
    variants = [(a.name, a.col, a.w)] + ([("check: the other branch's (B)", "np_full", 2.4665)] if a.check else [])
    shortlist_rec = json.loads((SPB / "external_second_reading_A.json").read_text())["rows"]
    out = {"w_annotated": w_ann, "variants": {}}
    for name, col, w in variants:
        out["variants"][name] = {"column": col, "w_pubchem_only": float(w), "rows": {}}
        for ds in EXT:
            th = H.Norm(ds)
            mi = Mine(ds, "all")  # every candidate: the exact normaliser
            r = H.with_cls(H.load(ds), th)
            ms = st[st.dataset == ds]
            base_p = H.places(r, r.score.to_numpy())
            base = H.rr(base_p, ms)
            want = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0)
            bad = int((np.abs(base - want) > 1e-12).sum())
            if bad:
                raise SystemExit(f"{ds}: the harness does not reproduce the default ({bad} differ)")
            new_p = H.places(r, r.score.to_numpy() + share_delta2(r, th, mi, w_ann, float(w), col))
            got = H.rr(new_p, ms)
            hit = lambda p: ((p.reindex(ms.index) <= H.CUT) & ms.reachable).astype(float)  # noqa: E731
            bh, nh = hit(base_p), hit(new_p)
            stratum = ~ms.trained_on & ms.reachable & ms.noref
            rows = {"whole dataset": np.ones(len(ms), bool), "never seen, no reference left (stratum)": stratum.to_numpy(),
                    "key row: stratum, annotated answer": (stratum & ~ms.pubchem_only).to_numpy(), "stratum, PubChem-only answer": (stratum & ms.pubchem_only).to_numpy()}
            out["variants"][name]["rows"][ds] = {}
            for lab, sel in rows.items():
                c = H.mean_ci((got - base)[sel], rng)
                h = H.mean_ci((nh - bh)[sel], rng)
                out["variants"][name]["rows"][ds][lab] = {"default": round(float(base[sel].mean()), 4), "variant": round(float(got[sel].mean()), 4), "difference": c,
                                                          "hit@25": {"default": round(float(bh[sel].mean()), 4), "variant": round(float(nh[sel].mean()), 4), "difference": h},
                                                          "answer_in_the_shortlist": shortlist_rec[ds][lab]["answer_in_the_shortlist"]}
                print(f"{name[:30]:30s} {ds:20s} {lab:44s} n={c['n']:4d} {base[sel].mean():.4f} -> {got[sel].mean():.4f} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] "
                      f"({c['up']} up, {c['down']} down)  hit@25 {bh[sel].mean():.3f} -> {nh[sel].mean():.3f}", flush=True)
        k = out["variants"][name]["rows"]["casmi2022_transfer"]
        out["variants"][name]["manager_regression"] = round(0.44 * k["key row: stratum, annotated answer"]["difference"]["mean"]
                                                            + 0.63 * k["stratum, PubChem-only answer"]["difference"]["mean"], 4)
        print(name, "0.44 x key + 0.63 x PubChem-only:", out["variants"][name]["manager_regression"], flush=True)
    f = OUT / f"external_{a.tag}.json"
    if f.exists():
        raise SystemExit(f"{f} exists: the external check is read once")
    f.write_text(json.dumps(out, indent=1))


RECORD = ROOT / "pipeline/results/isomer_rank/learned_np_prior.json"


def record(a) -> None:
    """The committed record, assembled from the run's outputs in build/learned_np_prior (nothing recomputed)."""
    from pipeline.isomer_rank.reference import git_commit
    rd = lambda n: json.loads((OUT / n).read_text())  # noqa: E731
    dev = rd("develop_full_grid.json")
    rec = {"experiment": "a learned natural-product prior for the PubChem-only class (pipeline/results/isomer_rank/learned_np_prior.md)",
           "baseline": {"default_set": "ranker-glacier-fragments-analogues", "runs": str(RUNS), "other_branch_tables": str(SPB)},
           "training_pairs": rd("sample.json"), "training": rd("train.json"), "within_formula_held_out": rd("within.json"),
           "answers_within_their_pubchem_only_candidates": rd("answers_within.json"),
           "development": dev, "choice": {"column": "xgb", "form": "B (after the shortlist, as the external check is read)", "w_pubchem_only": 1.25,
                                          "w_annotated": rd("guard_chosen.json")["xgb B 1.25 (chosen)"]["w_annotated"],
                                          "rule": "0.64 x the real view's change + 0.36 x the pseudo view's, pooled; the smallest weight within 0.001 of the maximum; "
                                                  "among the columns the largest objective"},
           "guard": rd("guard_chosen.json"), "external": rd("external_once.json"), "contrast_with_np_likeness": rd("contrast_xgb_np.json"),
           "scoring": rd("score.json"), "git_commit": git_commit()}
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {RECORD}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record")
    g = sub.add_parser("guard")
    g.add_argument("--variants", nargs=3, action="append", metavar=("NAME", "COLUMN", "W"), required=True)
    g.add_argument("--tag", default="chosen")
    e = sub.add_parser("external")
    e.add_argument("--name", required=True)
    e.add_argument("--col", required=True)
    e.add_argument("--w", type=float, required=True)
    e.add_argument("--check", action="store_true")
    e.add_argument("--tag", default="once")
    df = sub.add_parser("develop-full")
    df.add_argument("--cols", nargs="+", default=["np", "lr", "xgb"])
    df.add_argument("--forms", nargs="+", default=["B", "C"])
    df.add_argument("--tag", default="grid")
    al = sub.add_parser("score-all")
    al.add_argument("--processes", type=int, default=6)
    al.add_argument("--chunk", type=int, default=400_000)
    al.add_argument("--datasets", nargs="+", default=["enveda_natural_products", "public_natural_products", *EXT])
    c = sub.add_parser("score")
    c.add_argument("--processes", type=int, default=6)
    c.add_argument("--datasets", nargs="+", default=[*DEV, GUARD, *EXT])
    sub.add_parser("sample")
    p = sub.add_parser("featurize")
    p.add_argument("--processes", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("--C", type=float, default=0.1)
    t.add_argument("--trees", type=int, default=300)
    t.add_argument("--processes", type=int, default=6)
    w = sub.add_parser("within")
    w.add_argument("--n", type=int, default=400)
    w.add_argument("--cap", type=int, default=600)
    w.add_argument("--processes", type=int, default=3)
    a = ap.parse_args()
    {"sample": sample, "featurize": featurize, "train": train, "within": within, "score": score_tables, "score-all": score_all, "develop-full": develop_full, "record": record, "guard": guard, "external": external}[a.cmd](a)


if __name__ == "__main__":
    main()
