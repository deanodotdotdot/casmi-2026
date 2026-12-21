"""A small adapter on the contrastive ranker's frozen embeddings, trained on CPU on the development molecules the ranker
never saw (branch exp-ranker-adapter, 18 November 2026).

  capture DATASET              the vendor set's rows (combined.py capture, base S_<vendor set>): every shortlisted row with
                               its raw scorer values, the first 30 rows outside the shortlist and the answers' rows
  embed DATASET                for each checkpoint (sim67, sim50, final30): the structure embedding of every captured row
                               (float16) and each molecule's used query spectra's embeddings with their adduct weights (from
                               the checkpoint's cosine cache), with a check that they give the captured cosine again
  dev                          the adapters (fixed below before any metric), trained on four of folds 0 to 4 and read on the
                               fifth, pooled; the rule written below
  external                     the adapter trained on all five folds, read once on CASMI 2022 transfer and CASMI 2017

Read-only on every build/ but this checkout's.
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

MAIN = Path("/home/dean/mass-spec")
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
DEFAULT = "ranker-glacier-fragments-analogues"
OUT = ROOT / "build" / "ranker_adapter"
CKPTS = ("sim67", "sim50", "final30")
ENS = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble")
COMBINED_STORE = Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV")  # read only


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def cosine_cache(ck: str, ds: str) -> Path:
    if ck == "sim67":
        return MAIN / "build/evaluation_cosines/sim67" / ds
    return ENS / "cosines_full" / ck / ds


def capture(a) -> None:
    import combined as C
    if COMBINED_STORE.is_dir() and COMBINED_STORE not in C.STORES:
        C.STORES.append(COMBINED_STORE)
    for ds in a.datasets:
        C.capture(ds, "S_" + VENDOR, a.processes, False, out_root=OUT / "captures")


def embed(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    from pipeline.isomer_rank.contrastive import Ranker, adduct_weights, used_spectra
    from pipeline.isomer_rank.fingerprint import fingerprints
    for ds in a.datasets:
        rows = pd.read_parquet(OUT / "captures" / ("S_" + VENDOR) / ds / "rows.parquet")
        o = OUT / "embeddings" / ds
        o.mkdir(parents=True, exist_ok=True)
        # every row's SMILES (the capture drops it outside the shortlist)
        import pyarrow.parquet as pq
        import combined as C
        cand = pq.read_table(C.candidates_dir(ds) / "candidates.parquet", columns=["smiles"]).column("smiles").to_numpy(zero_copy_only=False)
        smiles = cand[rows.row.to_numpy()]
        keys, inv = np.unique(rows.key.to_numpy(object).astype(str), return_inverse=True)
        first = {}
        for i, k in enumerate(inv):
            first.setdefault(k, i)
        ksmiles = [smiles[first[k]] for k in range(len(keys))]
        t0 = time.time()
        fps = fingerprints(ksmiles, processes=a.processes)
        log(f"[{ds}] {len(keys):,} distinct keys fingerprinted ({time.time() - t0:.0f} s)")
        np.save(o / "row_key.npy", inv.astype(np.int32))
        pd.DataFrame({"key": keys}).to_parquet(o / "keys.parquet", index=False)
        np.save(o / "fp_ok.npy", fps.ok)
        for ck in CKPTS:
            if (o / f"mol_{ck}.npy").exists():
                continue
            r = Ranker(MAIN / f"build/isomer_rank/ranker/{ck}.pt", threads=a.threads, log=log)
            emb = np.empty((len(keys), r.model.spectrum_encoder.d_model), np.float32)
            for s in range(0, len(keys), 2048):
                e = min(s + 2048, len(keys))
                emb[s:e] = r.embed_dense(fps.dense(s, e))
            emb[~fps.ok] = np.nan
            np.save(o / f"mol_{ck}.npy", emb.astype(np.float16))
            # the query spectra: the cache's embeddings, the used ones, their adduct weights
            c = cosine_cache(ck, ds)
            qv = np.load(c / "query_vectors.npy", mmap_mode="r")
            sp = pd.read_parquet(c / "spectra.parquet")
            mids = set(rows.molecule_id.unique())
            qrows, qmol, qw = [], [], []
            for m, idx in sp.groupby("molecule_id", sort=False).indices.items():
                if m not in mids:
                    continue
                v = np.asarray(qv[idx], np.float32)
                use = used_spectra(sp.n_peaks.to_numpy()[idx] > 0, np.isfinite(v).all(axis=1))
                w = adduct_weights(sp.adduct.to_numpy()[idx])
                for j in np.flatnonzero(use):
                    qrows.append(v[j]); qmol.append(m); qw.append(w[j])
            np.save(o / f"query_{ck}.npy", np.stack(qrows).astype(np.float32))
            pd.DataFrame({"molecule_id": qmol, "w": qw}).to_parquet(o / f"query_{ck}.parquet", index=False)
            # the check: the pooled cosine of the captured rows again
            Q = np.stack(qrows).astype(np.float32)
            qm = pd.Series(qmol)
            cos = np.full(len(rows), np.nan)
            E = emb
            for m, idx in rows.groupby("molecule_id", sort=False).indices.items():
                qi = np.flatnonzero(qm.to_numpy() == m)
                if not len(qi):
                    continue
                sims = Q[qi] @ E[inv[idx]].T
                w = np.asarray(qw, np.float32)[qi]
                cos[idx] = (w[:, None] * sims).sum(0) / w.sum()
            np.save(o / f"cos_{ck}.npy", cos)
            log(f"[{ds}] {ck}: {len(keys):,} structures, {len(qrows)} spectra ({time.time() - t0:.0f} s)")
        # the check against the captured cosine (spectral = b * mean of three, rows with every cosine)
        b = float(json.loads((OUT / "captures" / ("S_" + VENDOR) / ds / "record.json").read_text())["weights"]["cosine"])
        mean3 = np.mean(np.stack([np.load(o / f"cos_{ck}.npy") for ck in CKPTS]), axis=0)
        ok = np.isfinite(mean3)
        diff = np.abs(b * mean3[ok] - rows.spectral.to_numpy()[ok])
        rec = {"rows": len(rows), "with_cosine": int(ok.sum()), "max_abs_diff_spectral": float(diff.max()), "p99": float(np.percentile(diff, 99)), "b": b}
        (o / "check.json").write_text(json.dumps(rec, indent=1) + "\n")
        log(f"[{ds}] check: {rec}")


# ------------------------------------------------------------------------------------------- the development reading

DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
FOLDS = ("0", "1", "2", "3", "4")
CUT = 25
K_SUB = 64  # the adapters act in the first K_SUB principal directions of the candidates' structure embeddings, centred
            # within each molecule's list (the directions along which a list's candidates differ), fitted on the training folds
LAMBDAS = (0.01, 0.1, 1.0, 10.0, None)  # the ridge penalty on the adapter's matrix; None: no adapter (the identity)
GAINS = (-10.0, -5.0, 0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0)  # the added term's weight, fitted on the inner out-of-fold cosines
STEPS, LR = 300, 0.02
FORMS = {"a_spectrum": "W = I + P A P^T on the query spectrum's embedding (A: K_SUB x K_SUB, ridge toward 0)",
         "b_both": "the same on the spectrum's and the structure's embeddings (A and B)",
         "c_diag": "a per-direction reweighting of the spectrum's embedding in the subspace (A diagonal)"}
RULE = ("Written 18 November 2026, 11:15 CET, before any metric of an adapter. Forms (a), (b), (c) as FORMS, sim67's cosine only "
        "(its third of the mean of three); the loss: softmax over the molecule's captured rows (the shortlist, 30 rows outside it, "
        "the answers) of the vendor set's score with the adapted sim67 cosine in place, minus log of the answers' share, mean over "
        "molecules, plus lambda x the squared Frobenius norm of the adapter's matrices; Adam, 300 full-batch steps, rate 0.02. "
        "Lambda chosen in each outer training set by an inner 4-fold cross-validation (inner folds: the outer training folds) on the "
        "inner held-out MRR@25 with no reference, the larger lambda within 0.001, no adapter among the choices. The added-term form: "
        "the vendor score plus g x the adapted cosine, g fitted on the inner out-of-fold adapted cosines over GAINS, the smaller |g| "
        "within 0.001. Outer: train on four of folds 0 to 4, read the fifth, pool. Training molecules: Enveda natural products, "
        "TIMS Bench plant standards, Public natural products never seen (folds 0 to 4), without held-out identities and without "
        "any whose answer's first InChIKey block is an answer of CASMI 2022 transfer or CASMI 2017. Proposal rule: an adapter form "
        "is proposed only if its out-of-fold paired gain against the vendor set on Enveda natural products plus TIMS Bench plant "
        "standards, no reference left, has a 95 % bootstrap interval above zero and Public natural products never seen does not "
        "lose (its paired difference, no reference and board-like, at or above zero). Among forms that meet it, the one with the "
        "largest pooled gain (Enveda + TIMS Bench, no reference). Stop if no form gains by 12:40 CET.")


def promoted(ds: str, cond: str) -> dict:
    import pyarrow.parquet as pq
    import combined as C
    r = pq.read_table(C.TREE / ds / C.VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


def places(rows: pd.DataFrame, total: np.ndarray, prom: dict) -> pd.DataFrame:
    """Per molecule: the answer's place with the library off and under twins and noref (formula-only's promoted
    candidates first), as analogue_variants_read.places, the rows ordered by `total`."""
    mol = pd.factorize(rows.molecule_id)[0]
    o = np.lexsort((rows.row.to_numpy(), rows.formula_rank.to_numpy(), -np.asarray(total), mol))
    keys = rows.key.to_numpy(object)
    acc = rows.accepted.to_numpy()
    mids = rows.molecule_id.to_numpy(object)
    starts = np.flatnonzero(np.r_[True, mol[o][1:] != mol[o][:-1]])
    ends = np.r_[starts[1:], len(o)]
    out = []
    for a, b in zip(starts, ends):
        idx = o[a:b]
        m = mids[idx[0]]
        ks = keys[idx]
        hit = np.flatnonzero(acc[idx])
        rec = {"molecule_id": m, "nolib": hit[0] + 1 if len(hit) else np.inf}
        accepted = set(ks[hit])
        for c in ("twins", "noref"):
            p = prom[c].get(m, [])
            if not accepted:
                rec[c] = np.inf
                continue
            pi = [i for i, k in enumerate(p) if k in accepted]
            if pi:
                rec[c] = pi[0] + 1
            else:
                ps = set(p)
                rest = [k for k in ks if k not in ps]
                j = next((i for i, k in enumerate(rest) if k in accepted), None)
                rec[c] = len(p) + j + 1 if j is not None else np.inf
        out.append(rec)
    return pd.DataFrame(out).set_index("molecule_id")


def rr(p):
    p = np.asarray(p, float)
    return np.where(p <= CUT, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def boot(diff, n=2000, seed=0):
    diff = np.asarray(diff, float)
    g = np.random.default_rng(seed)
    m = diff[g.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def excluded_keys() -> set:
    """First InChIKey blocks no training molecule may have: the held-out identities and the external check's answers."""
    from pipeline.evaluation import catalog
    from pipeline.evaluation.identity import load_protected
    out = {k[:14] for k in load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"]}
    for ds in ("casmi2022_transfer", "casmi2017"):
        a = catalog.answers(ds)
        out |= {str(k)[:14] for k in a.metric_key.dropna()} | {str(k)[:14] for k in a.plain_ik14.dropna()}
    return out


class Set:
    """One dataset's captured rows of the development molecules, sim67's embeddings and the readings' lists."""

    def __init__(self, ds: str, cap_root: Path, ck: str = "sim67", mols=None):
        import analogue_variants_read as AVR
        self.ds = ds
        rows = pd.read_parquet(cap_root / ds / "rows.parquet")
        rows["i"] = np.arange(len(rows))
        e = OUT / "embeddings" / ds
        self.row_key = np.load(e / "row_key.npy")
        self.mol_emb = np.load(e / f"mol_{ck}.npy").astype(np.float32)
        self.cos0 = np.load(e / f"cos_{ck}.npy")
        info = AVR.reading()
        info = info[info.dataset == ds]
        if mols is None:
            mols = set(AVR.dev_molecules(info))
        rows = rows[rows.molecule_id.isin(set(mols))]
        self.rows = rows.sort_values(["molecule_id", "row"]).reset_index(drop=True)
        self.info = info.reindex(sorted(self.rows.molecule_id.unique()))
        q = pd.read_parquet(e / f"query_{ck}.parquet")
        self.qv = np.load(e / f"query_{ck}.npy")
        self.qmol = q.molecule_id.to_numpy(object)
        self.qw = q.w.to_numpy(np.float32)
        self.prom = {c: promoted(ds, c) for c in ("twins", "noref")}
        self.b = float(json.loads((cap_root / ds / "record.json").read_text())["weights"]["cosine"])


def tensors(sets: list, mol_ids: list, P: np.ndarray):
    """Padded arrays of the given molecules: the query embeddings and their weights (M, S, d), the rows' structure
    embeddings (M, R, d) and their projections, the rest of the score, the answers, the masks."""
    import torch
    items = []
    for s in sets:
        g = s.rows.groupby("molecule_id", sort=False).indices
        qg = pd.Series(np.arange(len(s.qmol))).groupby(s.qmol).indices
        for m in mol_ids:
            if m not in g:
                continue
            idx = g[m]
            if m not in qg:
                continue
            items.append((s, m, idx, qg[m]))
    M = len(items)
    R = max(len(i[2]) for i in items)
    S = max(len(i[3]) for i in items)
    d = items[0][0].mol_emb.shape[1]
    k = P.shape[1]
    Q = np.zeros((M, S, d), np.float32)
    W = np.zeros((M, S), np.float32)
    E = np.zeros((M, R, d), np.float32)
    base = np.zeros((M, R), np.float32)
    total = np.zeros((M, R), np.float64)
    y = np.zeros((M, R), bool)
    mask = np.zeros((M, R), bool)
    ok = np.zeros((M, R), bool)  # rows with an embedding (others keep their cosine)
    for j, (s, m, idx, qi) in enumerate(items):
        r = s.rows.iloc[idx]
        e = s.mol_emb[s.row_key[r.i.to_numpy()]]
        fin = np.isfinite(e).all(axis=1) & np.isfinite(s.cos0[r.i.to_numpy()])
        E[j, :len(idx)] = np.where(fin[:, None], e, 0.0)
        ok[j, :len(idx)] = fin
        Q[j, :len(qi)] = s.qv[qi]
        W[j, :len(qi)] = s.qw[qi] / s.qw[qi].sum()
        c0 = np.nan_to_num(s.cos0[r.i.to_numpy()])
        base[j, :len(idx)] = r.total.to_numpy() - np.where(fin, s.b / 3.0 * c0, 0.0)
        total[j, :len(idx)] = r.total.to_numpy()
        y[j, :len(idx)] = r.accepted.to_numpy()
        mask[j, :len(idx)] = True
    t = lambda a: torch.from_numpy(a)
    Pt = t(P.astype(np.float32))
    Qt, Et = t(Q), t(E)
    T = {"items": [(s.ds, m) for s, m, _, _ in items], "W": t(W), "Qp": Qt @ Pt, "Ep": Et @ Pt,
         "qe": torch.einsum("msd,mrd->msr", Qt, Et), "qn": (Qt * Qt).sum(-1), "en": (Et * Et).sum(-1),
         "base": t(base), "y": t(y), "mask": t(mask), "ok": t(ok), "b3": float(items[0][0].b / 3.0), "total": total}
    with torch.no_grad():
        T["c_ref"] = adapted_cos(T, torch.zeros(k, k), None).numpy().astype(np.float64)  # the identity's cosine in this arithmetic
    return T


def adapted_cos(T: dict, A, B):
    """(M, R) the adapted cosine: q' = q + P A P^T q, e' = e + P B P^T e (B None: the structure side unchanged), each
    renormalised, pooled over the molecule's spectra with their adduct weights."""
    import torch
    qp, ep = T["Qp"], T["Ep"]
    Aq = qp @ A.T  # (M, S, k): the change of q in the subspace
    dot = T["qe"] + torch.einsum("msk,mrk->msr", Aq, ep)
    qn = T["qn"] + 2 * (qp * Aq).sum(-1) + (Aq * Aq).sum(-1)
    en = T["en"]
    if B is not None:
        Be = ep @ B.T  # (M, R, k)
        dot = dot + torch.einsum("msk,mrk->msr", qp + Aq, Be)
        en = en + 2 * (ep * Be).sum(-1) + (Be * Be).sum(-1)
    cos = dot / (torch.sqrt(qn.clamp_min(1e-8))[:, :, None] * torch.sqrt(en.clamp_min(1e-8))[:, None, :])
    return (T["W"][:, :, None] * cos).sum(1)


def train(T: dict, form: str, lam: float, k: int):
    import torch
    torch.manual_seed(0)
    if form == "c_diag":
        a = torch.zeros(k, requires_grad=True)
        params = [a]
        get = lambda: (torch.diag(a), None)
    else:
        A = torch.zeros(k, k, requires_grad=True)
        params = [A]
        B = None
        if form == "b_both":
            B = torch.zeros(k, k, requires_grad=True)
            params.append(B)
        get = lambda: (A, B)
    opt = torch.optim.Adam(params, lr=LR)
    has = T["y"].any(1)
    for _ in range(STEPS):
        opt.zero_grad()
        Am, Bm = get()
        c = adapted_cos(T, Am, Bm)
        logit = T["base"] + torch.where(T["ok"], T["b3"] * c, torch.zeros_like(c))
        logit = logit.masked_fill(~T["mask"], -1e9)
        lse = torch.logsumexp(logit, 1)
        lpos = torch.logsumexp(logit.masked_fill(~T["y"], -1e9), 1)
        loss = (lse - lpos)[has].mean() + lam * sum((p * p).sum() for p in params)
        loss.backward()
        opt.step()
    Am, Bm = get()
    return (Am.detach().clone(), None if Bm is None else Bm.detach().clone())


def subspace(sets: list, mol_ids: set, k: int) -> np.ndarray:
    """(d, k): the first k principal directions of the training molecules' candidate structure embeddings, each centred on
    its molecule's mean."""
    C = None
    for s in sets:
        r = s.rows[s.rows.molecule_id.isin(mol_ids)]  # sorted by molecule
        e = s.mol_emb[s.row_key[r.i.to_numpy()]]
        fin = np.isfinite(e).all(axis=1)
        e, mid = e[fin], r.molecule_id.to_numpy()[fin]
        code, _ = pd.factorize(mid)
        starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        lens = np.diff(np.r_[starts, len(e)])
        mu = np.add.reduceat(e.astype(np.float64), starts, axis=0) / lens[:, None]
        X = (e - np.repeat(mu, lens, axis=0)).astype(np.float64)
        c = X.T @ X
        C = c if C is None else C + c
    w, v = np.linalg.eigh(C)  # the principal directions of the within-list deviations (their mean is zero by construction)
    return v[:, ::-1][:, :k].astype(np.float32).copy()


def read_scores(T: dict, cos_new):
    """(M, R) numpy: the vendor score with the adapted sim67 cosine in place (the captured score plus b/3 times the
    change of the cosine, so that the identity gives the captured score exactly)."""
    c = cos_new.detach().numpy().astype(np.float64)
    return T["total"] + np.where(T["ok"].numpy(), T["b3"] * (c - T["c_ref"]), 0.0)


def mol_places(sets_by_ds: dict, T: dict, score: np.ndarray) -> pd.DataFrame:
    """Per molecule of T: twins and noref places with the rows ordered by `score` (padded rows dropped)."""
    out = []
    by = {}
    for j, (ds, m) in enumerate(T["items"]):
        by.setdefault(ds, []).append((j, m))
    mask = T["mask"].numpy()
    for ds, lst in by.items():
        s = sets_by_ds[ds]
        g = s.rows.groupby("molecule_id", sort=False).indices
        idx = np.concatenate([g[m] for _, m in lst])
        tot = np.concatenate([score[j][mask[j]] for j, _ in lst])
        rows = s.rows.iloc[idx]
        p = places(rows, tot, s.prom)
        p["dataset"] = ds
        out.append(p)
    return pd.concat(out)


def inner_cv(sets_by_ds, train_mols: list, folds_of: dict, form: str, k: int) -> tuple:
    """The lambda chosen by an inner cross-validation over the training molecules' folds, and the inner out-of-fold
    adapted cosine of every training molecule at that lambda (for the added term's g)."""
    import torch
    sets = list(sets_by_ds.values())
    inner = sorted({folds_of[m] for m in train_mols})
    res = {}
    for lam in LAMBDAS:
        pl, cos_oof = [], {}
        for f in inner:
            tr = [m for m in train_mols if folds_of[m] != f]
            te = [m for m in train_mols if folds_of[m] == f]
            P = subspace(sets, set(tr), k)
            Tte = tensors(sets, te, P)
            if lam is None:
                c = adapted_cos(Tte, torch.zeros(k, k), None)
            else:
                Ttr = tensors(sets, tr, P)
                A, B = train(Ttr, form, lam, k)
                with torch.no_grad():
                    c = adapted_cos(Tte, A, B)
                del Ttr
            p = mol_places(sets_by_ds, Tte, read_scores(Tte, c))
            pl.append(p)
            cos_oof[f] = (Tte, c)
        p = pd.concat(pl)
        res[lam] = (float(rr(p.noref).mean()), cos_oof)
    best = max(v[0] for v in res.values())
    finite = [l for l in LAMBDAS if l is not None]
    choice = None if res[None][0] >= best - 0.001 else max(l for l in finite if res[l][0] >= best - 0.001)
    return choice, {str(l): round(v[0], 4) for l, v in res.items()}, res[choice][1]


def fit_gain(sets_by_ds, cos_oof: dict) -> float:
    """g of the added term on the inner out-of-fold adapted cosines: the largest inner MRR@25 with no reference, the
    smaller |g| within 0.001."""
    val = {}
    for g in GAINS:
        pl = []
        for f, (T, c) in cos_oof.items():  # the vendor score (the original sim67 cosine kept) plus g x the adapted cosine
            pl.append(mol_places(sets_by_ds, T, T_vendor(T) + g * np.where(T["ok"].numpy(), c.numpy(), T["c_ref"])))
        val[g] = float(rr(pd.concat(pl).noref).mean())
    best = max(val.values())
    return min((g for g in GAINS if val[g] >= best - 0.001), key=abs), val


def T_vendor(T: dict) -> np.ndarray:
    """(M, R) the vendor set's own score (the captured score)."""
    return T["total"]


def answer_keys(ds: str) -> dict:
    from pipeline.evaluation import catalog
    a = catalog.answers(ds)
    return a.groupby("case_id").metric_key.agg(lambda x: {str(k)[:14] for k in x}).to_dict()


def summarise(per: pd.DataFrame, configs: list, against: str) -> dict:
    """Paired differences of each configuration against `against`, by group and view."""
    groups = {"Enveda + TIMS Bench": ["enveda_natural_products", "timsbench_plant_standards"], "Enveda": ["enveda_natural_products"],
              "TIMS Bench": ["timsbench_plant_standards"], "Public NP never seen": ["public_natural_products"],
              "pooled": list(DEV)}
    out = {}
    base = per[per.config == against].set_index(["dataset", "molecule_id"])
    for cfg in configs:
        x = per[per.config == cfg].set_index(["dataset", "molecule_id"]).reindex(base.index)
        for gname, dss in groups.items():
            sel = base.index.get_level_values(0).isin(dss)
            for view in ("twins", "noref"):
                a1, a0 = rr(x[view][sel]), rr(base[view][sel])
                dl = a1 - a0
                lo, hi = boot(dl)
                out[f"{cfg} | {gname} | {view}"] = {"n": int(sel.sum()), "mrr": round(float(a1.mean()), 4), "against": round(float(a0.mean()), 4),
                                                     "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                                     "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
    return out


def dev(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    import combined as C
    cap = OUT / "captures" / ("S_" + VENDOR)
    sets = {ds: Set(ds, cap) for ds in DEV}
    per = []
    # the baselines: the vendor set's captured order and the default set's (combined.py's b00 capture)
    for ds, s in sets.items():
        p = places(s.rows, s.rows.total.to_numpy(), s.prom)
        per.append(p.assign(dataset=ds, config="vendor").reset_index())
        d0 = pd.read_parquet(Path("/home/dean/mass-spec-exp-combined/build/combined/b00") / ds / "rows.parquet")
        d0 = d0[d0.molecule_id.isin(set(s.info.index))].sort_values(["molecule_id", "row"]).reset_index(drop=True)
        p0 = places(d0, d0.total.to_numpy(), s.prom)
        per.append(p0.assign(dataset=ds, config="default").reset_index())
    base = pd.concat(per, ignore_index=True)
    for cfg in ("default", "vendor"):
        x = base[base.config == cfg]
        log(f"{cfg}: board-like {rr(x.twins).mean():.4f}, no reference {rr(x.noref).mean():.4f}, n {len(x)}; "
            + ", ".join(f"{ds[:8]} {rr(x[x.dataset == ds].twins).mean():.4f}/{rr(x[x.dataset == ds].noref).mean():.4f}" for ds in DEV))
    if a.baseline_only:
        return
    # the training molecules
    excl = excluded_keys()
    folds_of, train_ok = {}, {}
    n_excl = {}
    for ds, s in sets.items():
        ak = answer_keys(ds)
        for m, f in s.info.fold.astype(str).items():
            folds_of[m] = f
            bad = bool(ak.get(m, set()) & excl)
            train_ok[m] = not bad
            n_excl[ds] = n_excl.get(ds, 0) + int(bad)
    log(f"training molecules: {sum(train_ok.values())} of {len(train_ok)} (left out for an excluded answer: {n_excl})")
    allm = list(folds_of)
    records = {"rule": RULE, "forms": FORMS, "excluded": n_excl, "training_molecules": int(sum(train_ok.values())), "folds": {}}
    for form in a.forms:
        for f in FOLDS:
            t0 = time.time()
            tr = [m for m in allm if folds_of[m] != f and train_ok[m]]
            te = [m for m in allm if folds_of[m] == f]
            lam, inner, cos_oof = inner_cv(sets, tr, folds_of, form, K_SUB)
            g, gval = fit_gain(sets, cos_oof)
            P = subspace(list(sets.values()), set(tr), K_SUB)
            Tte = tensors(list(sets.values()), te, P)
            if lam is None:
                A, B = torch.zeros(K_SUB, K_SUB), None
            else:
                Ttr = tensors(list(sets.values()), tr, P)
                A, B = train(Ttr, form, lam, K_SUB)
                del Ttr
            with torch.no_grad():
                c = adapted_cos(Tte, A, B)
            pin = mol_places(sets, Tte, read_scores(Tte, c))
            padd = mol_places(sets, Tte, T_vendor(Tte) + g * np.where(Tte["ok"].numpy(), c.numpy(), Tte["c_ref"]))
            per.append(pin.reset_index().assign(config=f"{form} in place"))
            per.append(padd.reset_index().assign(config=f"{form} added"))
            norm = float((A * A).sum().sqrt()) + (0.0 if B is None else float((B * B).sum().sqrt()))
            records["folds"][f"{form} | {f}"] = {"lambda": lam, "inner": inner, "g": g, "g_inner": {str(k): round(v, 4) for k, v in gval.items()},
                                                 "train": len(tr), "read": len(te), "adapter_norm": round(norm, 4), "seconds": round(time.time() - t0, 1)}
            log(f"{form} fold {f}: lambda {lam} (inner {records['folds'][f'{form} | {f}']['inner']}), g {g}, |A| {norm:.3f}, "
                f"{time.time() - t0:.0f} s")
    per = pd.concat(per, ignore_index=True)
    o = OUT / a.out
    o.mkdir(parents=True, exist_ok=True)
    per.to_parquet(o / "per_molecule.parquet", index=False)
    cfgs = [c for c in per.config.unique() if c not in ("vendor", "default")]
    records["against_vendor"] = summarise(per, cfgs + ["default"], "vendor")
    records["against_default"] = summarise(per, cfgs + ["vendor"], "default")
    (o / "dev.json").write_text(json.dumps(records, indent=1, default=str) + "\n")
    for k, v in records["against_vendor"].items():
        if "| noref" in k or "| twins" in k:
            log(f"vs vendor  {k}: {v['mrr']:.4f} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] up {v['up']} down {v['down']}")


def final_adapter(sets: dict, form: str) -> dict:
    """The adapter trained on every development molecule of folds 0 to 4 (lambda by the cross-validation over the five
    folds, g on its out-of-fold cosines), with its subspace."""
    import torch
    folds_of = {m: f for s in sets.values() for m, f in s.info.fold.astype(str).items()}
    tr = sorted(folds_of)
    lam, inner, cos_oof = inner_cv(sets, tr, folds_of, form, K_SUB)
    g, gval = fit_gain(sets, cos_oof)
    P = subspace(list(sets.values()), set(tr), K_SUB)
    if lam is None:
        A, B = torch.zeros(K_SUB, K_SUB), None
    else:
        A, B = train(tensors(list(sets.values()), tr, P), form, lam, K_SUB)
    return {"form": form, "lambda": lam, "inner": inner, "g": g, "g_inner": {str(k): round(v, 4) for k, v in gval.items()},
            "P": P, "A": A.numpy(), "B": None if B is None else B.numpy(), "molecules": len(tr)}


def external(a) -> None:
    """Once: the chosen form trained on all five folds, read on CASMI 2022 transfer and CASMI 2017 (the vendor set's
    captured rows with the adapted sim67 cosine), board-like, paired against the vendor set and the default."""
    import torch
    torch.set_num_threads(a.threads)
    import combined as C
    import analogue_variants_read as AVR
    cap = OUT / "captures" / ("S_" + VENDOR)
    sets = {ds: Set(ds, cap) for ds in DEV}
    fa = final_adapter(sets, a.form)
    np.savez(OUT / f"adapter_{a.form}.npz", P=fa["P"], A=fa["A"], **({"B": fa["B"]} if fa["B"] is not None else {}))
    log(f"final adapter {a.form}: lambda {fa['lambda']} (inner {fa['inner']}), g {fa['g']}")
    res = {"form": a.form, "lambda": fa["lambda"], "inner": fa["inner"], "g": fa["g"], "g_inner": fa["g_inner"], "datasets": {}}
    info = AVR.reading()
    for ds in ("casmi2022_transfer", "casmi2017"):
        d = C.molecules(ds)
        s = Set(ds, cap, mols=set(d.index))
        A = torch.from_numpy(fa["A"])
        B = None if fa["B"] is None else torch.from_numpy(fa["B"])
        mols = list(s.info.index)
        T = tensors([s], mols, fa["P"])
        with torch.no_grad():
            c = adapted_cos(T, A, B)
        sd = {ds: s}
        pv = places(s.rows, s.rows.total.to_numpy(), s.prom).twins
        pin = mol_places(sd, T, read_scores(T, c)).twins
        padd = mol_places(sd, T, T_vendor(T) + fa["g"] * np.where(T["ok"].numpy(), c.numpy(), T["c_ref"])).twins
        pdef = info[info.dataset == ds]["place_ranker_glacier_fragments_analogues_twins"]
        reach = d.reachable.astype(bool)
        rows = []
        for lab, sel in C.rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            rch = reach.reindex(ids).to_numpy(bool)
            val = {k: np.where(rch, rr(v.reindex(ids).fillna(np.inf)), 0.0) for k, v in
                   (("default", pdef), ("vendor", pv), ("in place", pin), ("added", padd))}
            r = {"row": lab, "n": int(len(ids)), **{f"mrr {k}": round(float(v.mean()), 4) for k, v in val.items()}}
            for k in ("in place", "added"):
                for against in ("vendor", "default"):
                    dl = val[k] - val[against]
                    lo, hi = boot(dl)
                    r[f"{k} vs {against}"] = {"diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                              "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
            dl = val["vendor"] - val["default"]
            r["vendor vs default"] = round(float(dl.mean()), 4)
            rows.append(r)
            log(f"[{ds}] {lab[:60]:60s} n {len(ids)} default {r['mrr default']:.4f} vendor {r['mrr vendor']:.4f} in place {r['mrr in place']:.4f} "
                f"added {r['mrr added']:.4f}; in place vs vendor {r['in place vs vendor']}; added vs vendor {r['added vs vendor']}")
        res["datasets"][ds] = rows
    key = res["datasets"]["casmi2022_transfer"][0]
    for k in ("in place", "added"):
        dd = key[f"{k} vs default"]["diff"]
        res[f"forecast {k}"] = {"low": round(0.409 + 0.26 * dd, 3), "high": round(0.409 + 0.57 * dd, 3)}
    (OUT / f"external_{a.form}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


def control(a) -> None:
    """The control of the added term: the unadapted sim67 cosine added with weight g (a refit of sim67's share of the
    cosine weight), g fitted on the outer training folds over GAINS by the same tie rule; read on the fifth fold. Then the
    paired difference of each adapter form's added term against this control."""
    import torch
    torch.set_num_threads(a.threads)
    cap = OUT / "captures" / ("S_" + VENDOR)
    sets = {ds: Set(ds, cap) for ds in DEV}
    folds_of = {m: f for s in sets.values() for m, f in s.info.fold.astype(str).items()}
    allm = sorted(folds_of)
    per, rec = [], {}
    P0 = np.eye(1024, K_SUB, dtype=np.float32)  # any subspace: the identity's cosine does not depend on it
    for f in FOLDS:
        tr = [m for m in allm if folds_of[m] != f]
        te = [m for m in allm if folds_of[m] == f]
        Ttr = tensors(list(sets.values()), tr, P0)
        val = {}
        for g in GAINS:
            val[g] = float(rr(mol_places(sets, Ttr, Ttr["total"] + g * Ttr["c_ref"]).noref).mean())
        best = max(val.values())
        g = min((x for x in GAINS if val[x] >= best - 0.001), key=abs)
        Tte = tensors(list(sets.values()), te, P0)
        per.append(mol_places(sets, Tte, Tte["total"] + g * Tte["c_ref"]).reset_index().assign(config="control: sim67 cosine reweighted"))
        rec[f] = {"g": g, "train": {str(k): round(v, 4) for k, v in val.items()}}
        log(f"control fold {f}: g {g} {rec[f]['train']}")
    per = pd.concat(per, ignore_index=True)
    out = {"folds": rec}
    allper = [per]
    for form in FORMS:
        fp = OUT / f"dev_{form}" / "per_molecule.parquet"
        if fp.exists():
            allper.append(pd.read_parquet(fp))
    allp = pd.concat(allper, ignore_index=True)
    allp = allp.drop_duplicates(["dataset", "molecule_id", "config"])
    cfgs = [c for c in allp.config.unique() if c.endswith("added")]
    out["against_vendor"] = summarise(allp, ["control: sim67 cosine reweighted"], "vendor")
    out["added_against_control"] = summarise(allp, cfgs, "control: sim67 cosine reweighted")
    (OUT / "control.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for k, v in {**out["against_vendor"], **out["added_against_control"]}.items():
        log(f"{k}: {v['mrr']:.4f} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] up {v['up']} down {v['down']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("datasets", nargs="+")
    c.add_argument("--processes", type=int, default=4)
    e = sub.add_parser("embed")
    e.add_argument("datasets", nargs="+")
    e.add_argument("--processes", type=int, default=2)
    e.add_argument("--threads", type=int, default=2)
    d = sub.add_parser("dev")
    d.add_argument("--forms", nargs="+", default=list(FORMS))
    d.add_argument("--threads", type=int, default=4)
    d.add_argument("--out", default="dev")
    d.add_argument("--baseline-only", action="store_true")
    x = sub.add_parser("external")
    x.add_argument("--form", required=True, choices=list(FORMS))
    x.add_argument("--threads", type=int, default=4)
    k = sub.add_parser("control")
    k.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    {"capture": capture, "embed": embed, "dev": dev, "external": external, "control": control}[a.command](a)


if __name__ == "__main__":
    main()
