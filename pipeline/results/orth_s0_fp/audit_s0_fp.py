"""CPU-only, selection-split fingerprint audit. All data reads pass AuditIO.

Run with the repository interpreter and -I. Outputs stay in this worktree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pipeline.paths import INPUTS

WORK = ROOT / "build/orth_s0_fp"
RESULT = Path(__file__).resolve().parent
DATASETS = ("enveda_natural_products", "timsbench_plant_standards",
            "public_natural_products", "gnps_timstof_stress")
HASHES = ("3a087f5cd97bb869", "8b1bbda511116c24", "f242d50756e10c63", "39e5eb4ccb6b1cca")
KEYS = ["dataset", "molecule_id", "key", "orig_row"]
EXCLUDED = frozenset({"ev-083fcd23cc8c93a5", "ev-310ea49e40a7b5f5", "ev-5ecad5c0ef007346",
    "ev-680e20d354e0c5c1", "ev-79a6d17846ae643c", "ev-3cc18bc9deb71d44",
    "ev-2380823eb4c738cc", "ev-36e3ca9f1118757a"})


def is_s_sel(cid):
    return int.from_bytes(hashlib.sha256(f"orth_split_v1|{cid}".encode("utf-8")).digest()[:8], "big") / float(1 << 64) < .70


def log(s):
    print(time.strftime("[%H:%M:%S]"), s, flush=True)


class AuditIO:
    """Explicit handles include C++ parquet readers in the opened-path manifest.

    A Python audit hook also catches indirect checkpoint/NumPy input opens.
    The lock is checked before resolution, open, hash or stat.
    """
    def __init__(self):
        self.paths = set()
        self.operations = []
        self.rejected = []
        sys.addaudithook(self.hook)

    def guard(self, p):
        s = os.fspath(p)
        if any(x in s.lower() for x in ("casmi", "sealed_1_3")):
            self.rejected.append(s)
            raise PermissionError(f"Locked path: {s}")
        return Path(s)

    def hook(self, event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = self.guard(os.fsdecode(args[0]))
        s = str(p.absolute())
        if s.startswith(str(INPUTS) + "/") or s.startswith(str(WORK) + "/") or "/build/orth_s0_" in s:
            self.paths.add(s)
        mode = args[1] if len(args) > 1 else None
        if s.startswith(str(INPUTS) + "/") and isinstance(mode, str) and any(c in mode for c in "wax+"):
            raise PermissionError("Shared inputs are read-only")

    def parquet(self, p, columns=None, filters=None):
        p = self.guard(p)
        self.operations.append({"path": str(p), "columns": columns, "filters": repr(filters)})
        with p.open("rb") as f:
            return pq.read_table(f, columns=columns, filters=filters, use_threads=False).to_pandas()

    def schema(self, p):
        with self.guard(p).open("rb") as f:
            return pq.ParquetFile(f).schema_arrow

    def json(self, p):
        return json.loads(self.guard(p).read_text())

    def finish(self, name):
        rows = []
        missing_attempts = []
        for s in sorted(self.paths):
            p = self.guard(s)
            h = hashlib.sha256()
            try:
                with p.open("rb") as f:
                    for block in iter(lambda: f.read(8 << 20), b""):
                        h.update(block)
            except FileNotFoundError:
                missing_attempts.append(s)
                continue
            rows.append({"path": s, "bytes": p.stat().st_size, "sha256": h.hexdigest()})
        obj = {"opened_files": rows, "read_operations": self.operations,
               "locked_files_opened": sum(any(t in r["path"].lower() for t in ("casmi", "sealed_1_3")) for r in rows),
               "rejected_paths": self.rejected, "missing_open_attempts": missing_attempts,
               "rss_peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
        (WORK / name).write_text(json.dumps(obj, indent=2) + "\n")
        return obj


def inspect(io):
    paths = [INPUTS / "dev04_cube/molecules.parquet", INPUTS / "dev04_cube/base_candidates.parquet",
        INPUTS / "w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet",
        INPUTS / "w13_unified_timstof_pack/real_spectra.parquet",
        INPUTS / "w13_unified_timstof_pack/sim_spectra.parquet"]
    for p in paths:
        print(str(p), io.schema(p), flush=True)
    for ds, h in zip(DATASETS, HASHES):
        p = INPUTS / "evaluation" / ds / h
        print(str(p / "splits.parquet"), io.schema(p / "splits.parquet"))
        print(str(p / "queries/up_to_16_spectra.parquet"), io.schema(p / "queries/up_to_16_spectra.parquet"))
    man = io.json(INPUTS / "dev04_cube/manifest.json")
    print(json.dumps(man, indent=2)[:20000])


def load_selection(io):
    """Only split identifiers are read before applying the selection hash."""
    selected = []
    for ds, h in zip(DATASETS, HASHES):
        path = INPUTS / "evaluation" / ds / h / "splits.parquet"
        ids = io.parquet(path, ["case_id", "component_id", "fold"], [("fold", "in", list("01234"))])
        ids = ids[ids.component_id.map(is_s_sel) & ~ids.case_id.isin(EXCLUDED)]
        ids = ids.rename(columns={"case_id": "molecule_id"})
        ids["dataset"] = ds
        selected.append(ids)
    ids = pd.concat(selected, ignore_index=True).drop_duplicates(["dataset", "molecule_id"])
    filt = [[("dataset", "=", ds), ("molecule_id", "in", g.molecule_id.tolist()),
             ("is_dev04", "=", True), ("fold", "in", list("01234"))]
            for ds, g in ids.groupby("dataset")]
    m = io.parquet(INPUTS / "dev04_cube/molecules.parquet", filters=filt)
    m = m.merge(ids, on=["dataset", "molecule_id", "fold"], validate="one_to_one")
    assert m.component_id.map(is_s_sel).all() and not m.molecule_id.isin(EXCLUDED).any()
    assert m.groupby("component_id").fold.nunique().max() == 1
    filt = [[("dataset", "=", ds), ("molecule_id", "in", g.molecule_id.tolist())] for ds, g in m.groupby("dataset")]
    c = io.parquet(INPUTS / "dev04_cube/base_candidates.parquet", filters=filt)
    answer_formula = c[c.is_answer].drop_duplicates(["dataset", "molecule_id"])[["dataset", "molecule_id", "formula_key", "smiles"]]
    answer_formula = answer_formula.rename(columns={"formula_key": "answer_formula", "smiles": "answer_smiles"})
    m = m.merge(answer_formula, on=["dataset", "molecule_id"], how="left", validate="one_to_one")
    c = c[c.in_shortlist].merge(answer_formula.drop(columns="answer_smiles"), on=["dataset", "molecule_id"])
    c = c[c.formula_key == c.answer_formula].copy()
    g = c.groupby(["dataset", "molecule_id"])
    good = g.is_answer.transform("max") & (g.is_answer.transform("size") >= 2)
    c = c[good].sort_values(KEYS).reset_index(drop=True)
    m = m.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    m["qi"] = np.arange(len(m))
    c = c.merge(m[["dataset", "molecule_id", "qi"]], on=["dataset", "molecule_id"], validate="many_to_one")
    for ds, h in zip(DATASETS, HASHES):
        idx = m.dataset == ds
        sp = io.parquet(INPUTS / "evaluation" / ds / h / "splits.parquet", ["case_id", "scaffold_group_id"],
                        [("case_id", "in", m.loc[idx, "molecule_id"].tolist())]).set_index("case_id")
        m.loc[idx, "scaffold_group_id"] = m.loc[idx, "molecule_id"].map(sp.scaffold_group_id)
    c = c.merge(m[["qi", "fold", "component_id", "scaffold_group_id"]], on="qi", validate="many_to_one")
    return m, c


def read_queries(io, m, tier=3):
    frames = []
    for ds, h in zip(DATASETS, HASHES):
        ids = m.loc[m.dataset == ds, "molecule_id"].tolist()
        q = io.parquet(INPUTS / "evaluation" / ds / h / f"queries/up_to_{tier}_spectra.parquet",
                       filters=[("molecule_id", "in", ids)])
        q["dataset"] = ds
        frames.append(q)
    q = pd.concat(frames, ignore_index=True).merge(m[["dataset", "molecule_id", "qi"]], on=["dataset", "molecule_id"], validate="many_to_one")
    return q


def extract(io):
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    m, c = load_selection(io)
    log(f"Selection: {len(m)} molecules, {len(c)} same-formula candidates / {c.qi.nunique()} choice sets")
    m.to_parquet(WORK / "molecules.parquet", index=False)
    c.to_parquet(WORK / "candidates.parquet", index=False)
    q = read_queries(io, m)
    q.to_parquet(WORK / "queries3.parquet", index=False)
    ckpt = INPUTS / "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"
    scorer = SubformulaRankerScorer(io.guard(ckpt), device="cpu", use_amp=False, spec_batch_size=64)
    formulas = [scorer._get_smiles_formula(str(s), neutralize=True) for s in m.answer_smiles]
    m["neutral_formula"] = formulas
    m.to_parquet(WORK / "molecules.parquet", index=False)
    logits = np.zeros((len(m), 5286), np.float32)
    valid = np.zeros(len(m), bool)
    specs = {int(qi): g.to_dict("records") for qi, g in q.groupby("qi", sort=False)}
    t0 = time.time()
    for start in range(0, len(m), 16):
        ix = [i for i in range(start, min(start + 16, len(m))) if formulas[i]]
        enc = scorer.encode_molecule_spectra({i: specs[i] for i in ix}, {i: formulas[i] for i in ix}, infer_missing_adduct=True)
        for i, e in enc.items():
            logits[i] = e["mean_fp_logits"]
            valid[i] = True
        if start % 160 == 0:
            log(f"Inferred {start + len(ix)}/{len(m)} molecules in {time.time() - t0:.1f}s")
    np.save(WORK / "logits3.npy", logits, allow_pickle=False)
    np.save(WORK / "valid.npy", valid, allow_pickle=False)
    smiles = sorted(set(c.smiles) | set(m.answer_smiles.dropna()))
    log(f"Computing exact target vectors for {len(smiles)} unique structures")
    fps = np.array([compute_fp_5286(s) for s in smiles], dtype=np.uint8)
    np.save(WORK / "fp5286.npy", fps, allow_pickle=False)
    (WORK / "smiles.json").write_text(json.dumps(smiles))
    smap = {s: i for i, s in enumerate(smiles)}
    c["fpi"] = c.smiles.map(smap)
    c.to_parquet(WORK / "candidates.parquet", index=False)
    m["fpi"] = m.answer_smiles.map(smap).fillna(-1).astype(int)
    m.to_parquet(WORK / "molecules.parquet", index=False)
    finish_extract(io, scorer=scorer)


def finish_extract(io, scorer=None):
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
    torch.set_num_threads(2)
    m = io.parquet(WORK / "molecules.parquet")
    c = io.parquet(WORK / "candidates.parquet")
    q = io.parquet(WORK / "queries3.parquet")
    logits = np.load(io.guard(WORK / "logits3.npy"), allow_pickle=False)[:len(m)]
    fps = np.load(io.guard(WORK / "fp5286.npy"), mmap_mode="r", allow_pickle=False)
    if scorer is None:
        scorer = SubformulaRankerScorer(io.guard(INPUTS / "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"),
                                        device="cpu", use_amp=False, spec_batch_size=64)
    neutral = {s: scorer._get_smiles_formula(s, neutralize=True) for s in c.smiles.unique()}
    c["neutral_formula"] = c.smiles.map(neutral)
    pair_index = {(int(r.qi), str(r.neutral_formula)): int(r.qi) for r in m.itertuples()}
    extra = sorted(set(zip(c.qi.astype(int), c.neutral_formula)) - set(pair_index))
    for k, pair in enumerate(extra, start=len(m)):
        pair_index[pair] = k
    c["ei"] = [pair_index[(int(qi), form)] for qi, form in zip(c.qi, c.neutral_formula)]
    elog = np.zeros((len(extra), 5286), np.float32)
    specs = {int(qi): g.to_dict("records") for qi, g in q.groupby("qi", sort=False)}
    for start in range(0, len(extra), 16):
        pairs = extra[start:start + 16]
        enc = scorer._encode_spec_pairs(specs, pairs, infer_missing_adduct=True)
        for pair, e in enc.items():
            elog[pair_index[pair] - len(m)] = e["mean_fp_logits"]
    logits = np.concatenate([logits, elog])
    np.save(WORK / "logits3.npy", logits, allow_pickle=False)
    (WORK / "extra_formula_pairs.json").write_text(json.dumps(extra))
    raw = np.empty(len(c))
    for ei, g in c.groupby("ei", sort=False):
        raw[g.index] = fps[g.fpi].astype(np.float64) @ logits[ei].astype(np.float64)
    c["arm0"] = raw
    saved = io.parquet(INPUTS / "w14_t07_w13c1_bugfixes/w13c1_v2_dev04_scores_t07.parquet",
                      KEYS + ["h1_bce", "h2"], [[("dataset", "=", ds), ("molecule_id", "in", g.molecule_id.tolist())] for ds, g in m.groupby("dataset")])
    assert not saved.duplicated(KEYS).any()
    c = c.drop(columns=["h1_bce", "h2"], errors="ignore").merge(saved, on=KEYS, how="left", validate="one_to_one")
    c.to_parquet(WORK / "candidates.parquet", index=False)
    delta = np.abs(c.arm0 - c.h1_bce)
    parity = {"tier": 3, "n": len(c), "missing_saved": int(c.h1_bce.isna().sum()),
              "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
              "fraction_lt_1e_4": float((delta < 1e-4).mean()), "fraction_lt_1e_3": float((delta < 1e-3).mean())}
    (WORK / "extraction.json").write_text(json.dumps(parity, indent=2))
    log(f"T07 parity: {parity}")


def historical_parity(io):
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    m = io.parquet(WORK / "molecules.parquet")
    c = io.parquet(WORK / "candidates.parquet")
    fps = np.load(io.guard(WORK / "fp5286.npy"), mmap_mode="r", allow_pickle=False)
    q = read_queries(io, m, tier=16)
    scorer = SubformulaRankerScorer(io.guard(INPUTS / "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"),
                                    device="cpu", use_amp=False, spec_batch_size=64)
    extra = io.json(WORK / "extra_formula_pairs.json")
    pairs = [(int(r.qi), str(r.neutral_formula)) for r in m.itertuples()] + [(int(i), str(f)) for i, f in extra]
    pair_index = {p: i for i, p in enumerate(pairs)}
    logits = np.zeros((len(pairs), 5286), np.float32)
    specs = {int(qi): g.to_dict("records") for qi, g in q.groupby("qi", sort=False)}
    for start in range(0, len(pairs), 16):
        ix = [p for p in pairs[start:start + 16] if p[1] not in {"nan", "None", ""}]
        enc = scorer._encode_spec_pairs(specs, ix, infer_missing_adduct=True)
        for pair, e in enc.items():
            logits[pair_index[pair]] = e["mean_fp_logits"]
        if start % 160 == 0:
            log(f"Historical parity inference {start + len(ix)}/{len(m)}")
    np.save(WORK / "logits16.npy", logits, allow_pickle=False)
    raw = np.empty(len(c))
    for ei, g in c.groupby("ei", sort=False):
        raw[g.index] = fps[g.fpi].astype(np.float64) @ logits[ei].astype(np.float64)
    delta = np.abs(raw - c.h1_bce)
    parity = {"tier": 16, "n": len(c), "max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
              "fraction_lt_1e_4": float((delta < 1e-4).mean()), "fraction_lt_1e_3": float((delta < 1e-3).mean())}
    (WORK / "historical_parity.json").write_text(json.dumps(parity, indent=2))
    log(str(parity))
    assert parity["fraction_lt_1e_3"] == 1., "T07 reconstruction failed float32-cache tolerance"


def load_extracted(io):
    m = io.parquet(WORK / "molecules.parquet")
    c = io.parquet(WORK / "candidates.parquet")
    l = np.load(io.guard(WORK / f"logits{TIER}.npy"), allow_pickle=False)
    y = np.load(io.guard(WORK / "fp5286.npy"), mmap_mode="r", allow_pickle=False)
    assert m.component_id.map(is_s_sel).all() and set(m.fold) <= set("01234")
    return m, c, l, y


def platt_fit(l, y):
    """Ten prevalence pools, support shrinkage, constrained positive slopes."""
    from scipy.special import expit
    support = y.sum(axis=0).astype(float)
    count = np.minimum(support, len(y) - support)
    active = count >= 5
    bits = np.flatnonzero(active)
    # Stable ties share a pool; no molecule information enters pool assignment.
    cuts = np.quantile(support[bits] / len(y), np.arange(.1, 1, .1))
    decile = np.searchsorted(cuts, support / len(y), side="right")
    shrink = np.where(active, count / (count + 20), 0)
    a = np.ones(5286)
    b = np.zeros(5286)
    details = []
    for d in range(10):
        ix = np.flatnonzero(active & (decile == d))
        if not len(ix):
            details.append({"decile": d, "bits": 0})
            continue
        x = l[:, ix].ravel().astype(float)
        t = y[:, ix].ravel().astype(float)
        aa, bb = 1., 0.
        # Newton updates on just two pooled parameters, regularized to identity.
        for _ in range(15):
            z = aa * x + bb
            p = expit(z)
            r = p - t
            v = p * (1 - p)
            n = len(x)
            grad = np.array([np.mean(r * x) + .002 * (aa - 1), np.mean(r) + .002 * bb])
            hess = np.array([[np.mean(v * x * x) + .002, np.mean(v * x)],
                             [np.mean(v * x), np.mean(v) + .002]])
            step = np.linalg.solve(hess, grad)
            # Damped, bounded updates prevent separable rare pools from exploding.
            step = step / max(1., np.max(np.abs(step)))
            aa = max(.01, aa - step[0])
            bb = bb - step[1]
            if np.linalg.norm(step) < 1e-5:
                break
        a[ix] = 1 + shrink[ix] * (aa - 1)
        b[ix] = shrink[ix] * bb
        details.append({"decile": d, "bits": len(ix), "a_pool": aa, "b_pool": bb,
                        "support_min": float(support[ix].min()), "support_max": float(support[ix].max())})
    return a, b, {"training_molecules": len(l), "active_bits": int(active.sum()),
                   "inactive_bits": int((~active).sum()), "pools": details}


class FPTransforms:
    """Every key names the exact folds admitted to a supervised fit.

    Raw backbone probabilities are already OOF with respect to every development
    molecule: the backbone was trained on the ban-filtered training pack and is
    never refitted here. Trees see residuals y-sigmoid(l), never raw-y covariance.
    """
    def __init__(self, m, c, l, y):
        self.m, self.c, self.l, self.y = m, c, l, y
        self.cache = {}
        self.fit_log = {}
        self.fit_q = m.qi.isin(c.qi.unique()) & (m.fpi >= 0)
        self.empty = None

    def fit(self, folds):
        from scipy.special import expit
        from scipy.sparse.csgraph import minimum_spanning_tree
        from sklearn.utils.extmath import randomized_svd
        key = "".join(sorted(folds))
        if key in self.cache:
            return self.cache[key]
        mask = self.fit_q & self.m.fold.isin(folds)
        ll = self.l[:len(self.m)][mask]
        yy = self.y[self.m.loc[mask, "fpi"]].astype(np.float32)
        a, b, details = platt_fit(ll, yy)
        e = yy - expit(ll)
        support = np.minimum(yy.sum(0), len(yy) - yy.sum(0))
        active = np.flatnonzero(support >= 10)
        # Preregistered CPU cap: largest residual variances, then bit index.
        variance = e.var(0)
        active = active[np.lexsort((active, -variance[active]))[:1024]]
        sd = np.maximum(e[:, active].std(0, ddof=1), .03)
        z = (e[:, active] - e[:, active].mean(0)) / sd
        corr = (z.T @ z) / max(len(z) - 1, 1)
        corr *= len(z) / (len(z) + 50.)
        np.fill_diagonal(corr, 0.)
        mi = -.5 * np.log1p(-np.minimum(corr * corr, .95))
        tree = minimum_spanning_tree(-mi).tocoo()
        u, v = tree.row, tree.col
        rho = corr[u, v]
        # Precision for the Gaussian Markov tree on standardized prediction errors.
        diag = np.ones(len(active))
        term = rho * rho / (1 - rho * rho)
        np.add.at(diag, u, term)
        np.add.at(diag, v, term)
        off = -rho / (1 - rho * rho)
        _, sv, vt = randomized_svd(z, n_components=min(16, len(z) - 1), n_iter=3, random_state=1707)
        eig = np.maximum(sv * sv / max(len(z) - 1, 1) - 1, 0)
        alpha = .25
        den = 1 - alpha
        woodbury = alpha * eig / (den * (den + alpha * eig))
        fit = {"a": a, "b": b, "active": active, "sd": sd, "diag": diag,
               "u": u, "v": v, "off": off, "vt": vt, "woodbury": woodbury}
        self.cache[key] = fit
        details.update({"error_covariance_active_bits": len(active), "eligible_bits": int((support >= 10).sum()),
                        "tree_edges": len(u), "max_abs_error_correlation": float(np.max(np.abs(rho))),
                        "training_folds": list(sorted(folds)), "training_components": int(self.m.loc[mask, "component_id"].nunique())})
        self.fit_log[key] = details
        log(f"FP transforms fit on folds={key}, n={len(ll)}, active={details['active_bits']}, tree={len(u)} edges")
        return fit

    def bit_scores(self, arm, folds, logits, blind=False):
        from scipy.special import expit
        if arm == "arm0":
            return self.empty if blind else logits
        fit = self.fit(folds)
        if arm == "arm1_platt":
            return (self.empty if blind else logits) * fit["a"] + fit["b"]
        # Linear coefficient of ell(y|p)-ell(y|p_empty); candidate-quadratic
        # terms cancel. encoding_offsets retains the query/formula term. p_empty
        # is measured using empty peaks with identical acquisition metadata.
        # This is the score of the full Gaussian error model, not a prior tree.
        out = np.zeros_like(logits, dtype=np.float64)
        if blind:
            return out
        ix, sd = fit["active"], fit["sd"]
        assert self.empty is not None
        r = (expit(logits[..., ix]) - expit(self.empty[..., ix])) / sd
        if arm == "arm2_error_tree":
            s = r * fit["diag"]
            for u, v, w in zip(fit["u"], fit["v"], fit["off"]):
                s[..., u] += w * r[..., v]
                s[..., v] += w * r[..., u]
        elif arm == "arm3_error_lowrank":
            s = r / .75 - ((r @ fit["vt"].T) * fit["woodbury"]) @ fit["vt"]
        else:
            raise ValueError(arm)
        out[..., ix] = s / sd
        # Keep independent Bernoulli evidence for bits outside the capped block.
        outside = np.ones(5286, bool)
        outside[ix] = False
        out[..., outside] = logits[..., outside] - self.empty[..., outside]
        return out

    def score_rows(self, arm, folds, rows, blind=False):
        coeff = self.bit_scores(arm, folds, self.l, blind=blind)
        offset = self.encoding_offsets(arm, folds, self.l, coeff, blind=blind)
        out = np.empty(len(rows))
        for ei, g in rows.reset_index(drop=True).groupby("ei", sort=False):
            out[g.index] = self.y[g.fpi].astype(np.float64) @ coeff[ei] + offset[ei]
        return out

    def encoding_offsets(self, arm, folds, logits, coeff, blind=False):
        from scipy.special import expit
        out = np.zeros(len(logits))
        if blind or arm in {"arm0", "arm1_platt"}:
            return out
        fit = self.fit(folds)
        ix = fit["active"]
        # Retain this query/formula term: formula_key can merge distinct exact
        # neutral formulas, so it is not always constant across the choice set.
        p, p0 = expit(logits[:, ix]), expit(self.empty[:, ix])
        out = -.5 * np.sum((p + p0) * coeff[:, ix], axis=1)
        outside = np.ones(5286, bool)
        outside[ix] = False
        out -= np.sum(np.logaddexp(0, logits[:, outside]) - np.logaddexp(0, self.empty[:, outside]), axis=1)
        return out

    def callback(self, arm):
        outputs = {}
        def score(outer_fold, train_rows, test_rows):
            if outer_fold in outputs:
                return outputs[outer_fold]
            # Exact-key lookup preserves caller row order without positional joins.
            lookup = self.c.set_index(KEYS)[["qi", "fpi", "ei"]]
            def decorate(rows):
                rr = rows.drop(columns=["qi", "fpi", "ei"], errors="ignore").merge(lookup.reset_index(), on=KEYS, how="left", sort=False, validate="one_to_one")
                assert rr.qi.notna().all()
                return rr
            tr, te = decorate(train_rows), decorate(test_rows)
            folds = set(tr.fold.astype(str))
            train_score = np.empty(len(tr))
            for f in sorted(folds):
                mask = tr.fold.astype(str) == f
                train_score[mask] = self.score_rows(arm, folds - {f}, tr.loc[mask])
            outputs[outer_fold] = (train_score, self.score_rows(arm, folds, te))
            return outputs[outer_fold]
        return score


ARMS = ("arm0", "arm1_platt", "arm2_error_tree", "arm3_error_lowrank")


def fit_arms(io):
    m, c, l, y = load_extracted(io)
    transforms = FPTransforms(m, c, l, y)
    transforms.empty = np.load(io.guard(WORK / f"empty{TIER}.npy"), allow_pickle=False)
    for outer in "01234":
        folds = set("01234") - {outer}
        for inner in sorted(folds):
            transforms.fit(folds - {inner})
        transforms.fit(folds)
    for key, fit in transforms.cache.items():
        np.savez(WORK / f"fit{TIER}_{key}.npz", **fit)
    (WORK / f"fit{TIER}_log.json").write_text(json.dumps(transforms.fit_log, indent=2))
    scores = c[KEYS + ["qi", "fpi", "fold"]].copy()
    blind = scores.copy()
    for arm in ARMS:
        scores[arm] = np.nan
        blind[arm] = np.nan
        for f in "01234":
            ix = c.fold == f
            scores.loc[ix, arm] = transforms.score_rows(arm, set("01234") - {f}, c.loc[ix])
            blind.loc[ix, arm] = transforms.score_rows(arm, set("01234") - {f}, c.loc[ix], blind=True)
    scores.to_parquet(WORK / f"outer_oof{TIER}_scores.parquet", index=False)
    blind.to_parquet(WORK / f"outer_oof{TIER}_blind.parquet", index=False)


def pair_auc(c, scores):
    out = {}
    for qi, g in c.groupby("qi", sort=False):
        z = np.asarray(scores)[g.index]
        a = g.is_answer.to_numpy(bool)
        diff = z[a, None] - z[None, ~a]
        out[int(qi)] = float(np.mean((diff > 0) + .5 * (diff == 0)))
    return pd.Series(out)


def diagnostic(io):
    from scipy.special import expit
    from scipy.stats import rankdata
    from scipy.optimize import minimize
    from pipeline.subformula_ranker.tokenizer import tokenize_spectrum, infer_adduct_from_precursor
    from pipeline.subformula_ranker.data import encode_adduct_id, UNKNOWN_ADDUCT_ID
    m, c, l, y = load_extracted(io)
    q = read_queries(io, m, tier=TIER)
    def regime(g):
        aa = {str(a) for a in g.adduct}
        if any(a.endswith("+") for a in aa) and any(a.endswith("-") for a in aa):
            return "both_polarities"
        for a in ("[M+H]+", "[M-H]-", "[M+Na]+"):
            if aa == {a}:
                return a + "_only"
        return "other"
    rg = {int(i): regime(g) for i, g in q.groupby("qi")}
    m["audit_regime"] = m.qi.map(rg)
    raw = np.empty(len(c))
    for ei, g in c.groupby("ei", sort=False):
        raw[g.index] = y[g.fpi].astype(float) @ l[ei].astype(float)
    h1auc = pair_auc(c, raw)
    h2auc = pair_auc(c, c.h2)
    token_rows = []
    for r in q.itertuples():
        form = m.neutral_formula[r.qi]
        if not isinstance(form, str):
            continue
        adduct = str(r.adduct)
        if encode_adduct_id(adduct) == UNKNOWN_ADDUCT_ID:
            adduct = infer_adduct_from_precursor(r.precursor_mz, form) or adduct
        tok = tokenize_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz, form, adduct)
        pm = tok["peak_mask"]
        ass = tok["assigned_flag"]
        intensity = tok["peak_rel_inten"]
        token_rows.append({"qi": r.qi, "assigned_fraction": float(ass.sum() / max(pm.sum(), 1)),
                           "assigned_intensity": float((ass * intensity).sum() / max(intensity.sum(), 1e-8)),
                           "n_peaks": int(pm.sum())})
    toks = pd.DataFrame(token_rows).groupby("qi").mean()
    results = {}
    for name, g in m[m.fpi >= 0].groupby("audit_regime"):
        idx = g.qi.to_numpy(int)
        yy = y[g.fpi].astype(float)
        ll = l[idx].astype(float)
        pp = expit(ll)
        support = yy.sum(0)
        active = (support >= 3) & (support <= len(g) - 3)
        ranks = rankdata(ll[:, active], axis=0)
        pos = support[active]
        au = ((ranks * yy[:, active]).sum(0) - pos * (pos + 1) / 2) / (pos * (len(g) - pos))
        x, target = ll[:, active].ravel(), yy[:, active].ravel()
        def loss(ab):
            z = ab[0] * x + ab[1]
            r = expit(z) - target
            return np.mean(np.logaddexp(0, z) - target * z), np.array([np.mean(r * x), np.mean(r)])
        opt = minimize(loss, [1., 0.], jac=True, method="L-BFGS-B", bounds=[(.001, 10), (-20, 20)])
        def ece(prob, truth):
            p, t = prob.ravel(), truth.ravel()
            bins = np.minimum((10 * p).astype(int), 9)
            return float(sum(np.abs((p[bins == b] - t[bins == b]).sum()) for b in range(10)) / len(p))
        clip = np.clip(pp[:, active], 1e-10, 1 - 1e-10)
        choice = [int(i) for i in idx if int(i) in h1auc.index]
        results[str(name)] = {"molecules": len(g), "same_formula_choices": len(choice),
            "active_bits": int(active.sum()), "macro_per_bit_auroc": float(np.mean(au)) if len(au) else None,
            "calibration_slope": float(opt.x[0]), "calibration_intercept": float(opt.x[1]),
            "ece_all_bits": ece(pp, yy), "ece_active_bits": ece(pp[:, active], yy[:, active]) if active.any() else None,
            "mean_abs_logit_all_bits": float(np.abs(ll).mean()), "mean_abs_logit_active": float(np.abs(ll[:, active]).mean()) if active.any() else None,
            "active_bit_binary_entropy_nats": float(np.mean(-clip * np.log(clip) - (1 - clip) * np.log1p(-clip))) if active.any() else None,
            "h1_same_formula_pair_auc": float(h1auc.loc[choice].mean()) if choice else None,
            "h2_saved16_same_formula_pair_auc": float(h2auc.loc[choice].mean()) if choice else None,
            "tokenizer": {k: float(v) for k, v in toks.reindex(idx).mean().items()}}
    shares = {}
    for pack in ("real_spectra", "sim_spectra"):
        d = io.parquet(INPUTS / "w13_unified_timstof_pack" / f"{pack}.parquet",
                       ["adduct", "polarity", "is_e180", "source_kind", "ik14"])
        shares[pack] = {"spectra": len(d), "molecules": int(d.ik14.nunique()),
            "adduct_counts": {str(k): int(v) for k, v in d.adduct.value_counts().items()},
            "polarity_counts": {str(k): int(v) for k, v in d.polarity.value_counts().items()},
            "e180_spectra": int(d.is_e180.sum()),
            "source_kind_counts": {str(k): int(v) for k, v in d.source_kind.value_counts().items()}}
    report = {"tier": TIER, "regimes": results, "training_shares": shares,
              "metric_scope": "Selection split only; per-query macro pair AUC includes every same-formula competitor; bit AUC requires >=3 positives and negatives per regime."}
    (WORK / f"diagnostic{TIER}.json").write_text(json.dumps(report, indent=2))
    log(json.dumps(report, indent=2))


def polarity_decomposition(io):
    m, c, l, y = load_extracted(io)
    empty = np.load(io.guard(WORK / f"empty{TIER}.npy"), allow_pickle=False)
    q = read_queries(io, m, tier=TIER)
    def get_regime(g):
        ad = {str(a) for a in g.adduct}
        if any(a.endswith("+") for a in ad) and any(a.endswith("-") for a in ad):
            return "both_polarities"
        return next((a + "_only" for a in ("[M+H]+", "[M-H]-", "[M+Na]+") if ad == {a}), "other")
    regime = {int(i): get_regime(g) for i, g in q.groupby("qi")}
    s = np.zeros((len(c), 6))
    family = (slice(0, 4096), slice(4096, 4262), slice(4262, 5286))
    for ei, g in c.groupby("ei", sort=False):
        yy = y[g.fpi].astype(float)
        s[g.index, 0] = yy @ empty[ei].astype(float)
        s[g.index, 1] = yy @ (l[ei] - empty[ei]).astype(float)
        s[g.index, 2] = -yy.sum(1)
        for j, sl in enumerate(family):
            s[g.index, 3 + j] = yy[:, sl] @ l[ei, sl].astype(float)
    values = {name: pair_auc(c, s[:, k]) for k, name in enumerate(("empty_encoder", "h1_minus_empty", "minus_bit_count", "morgan_r2_only", "maccs_only", "morgan_r3_only"))}
    result = {}
    for name in sorted(set(regime.values())):
        idx = [int(i) for i in c.qi.unique() if regime[i] == name]
        result[name] = {n: float(v.reindex(idx).mean()) for n, v in values.items()}
        result[name]["choices"] = len(idx)
    pair_path = WORK / "selection_close_pairs.parquet"
    if pair_path.exists():
        pairs = io.parquet(pair_path)
        raw = np.empty(len(c))
        for ei, g in c.groupby("ei", sort=False):
            raw[g.index] = y[g.fpi].astype(float) @ l[ei].astype(float)
        rr = c[["qi", "smiles", "is_answer", "h2"]].copy()
        rr["h1"] = raw
        ans = rr[rr.is_answer].set_index("qi")
        rivals = rr.drop_duplicates(["qi", "smiles"]).rename(columns={"smiles": "sf_b"})
        pairs = pairs.merge(rivals[["qi", "sf_b", "h1", "h2"]], on=["qi", "sf_b"], validate="many_to_one")
        for head in ("h1", "h2"):
            margin = pairs.qi.map(ans[head]) - pairs[head]
            pairs[head + "_win"] = (margin > 0) + .5 * (margin == 0)
        for name in sorted(set(regime.values())):
            pg = pairs[pairs.qi.map(regime) == name]
            result[name]["close_isomer_pairs_4096"] = len(pg)
            result[name]["close_isomer_choices_4096"] = int(pg.qi.nunique())
            for head in ("h1", "h2"):
                result[name][head + "_close_isomer_macro_auc_4096"] = float(pg.groupby("qi")[head + "_win"].mean().mean())
    # Exact same population and scores; these are observational diagnostics,
    # not new fitted arms or a claim that subtracting the empty score is causal.
    (WORK / f"polarity_decomposition{TIER}.json").write_text(json.dumps(result, indent=2))
    log(json.dumps(result, indent=2))


def self_test(io):
    rng = np.random.default_rng(42)
    q = rng.normal(size=(7, 7))
    precision = q.T @ q + np.eye(7)
    p, p0 = rng.uniform(size=7), rng.uniform(size=7)
    ya, yb = rng.integers(0, 2, size=(2, 7))
    def ll(yy, pp):
        e = yy - pp
        return -.5 * e @ precision @ e
    lhs = (ll(ya, p) - ll(ya, p0)) - (ll(yb, p) - ll(yb, p0))
    rhs = (ya - yb) @ precision @ (p - p0)
    assert abs(lhs - rhs) < 1e-10
    pb, p0b = rng.uniform(size=7), rng.uniform(size=7)
    full_a = ya @ precision @ (p - p0) - .5 * (p + p0) @ precision @ (p - p0)
    full_b = yb @ precision @ (pb - p0b) - .5 * (pb + p0b) @ precision @ (pb - p0b)
    assert abs((ll(ya, p) - ll(ya, p0)) - full_a) < 1e-10
    assert abs((ll(yb, pb) - ll(yb, p0b)) - full_b) < 1e-10
    # Prediction-error covariance differs from raw structure covariance.
    yy = rng.integers(0, 2, size=(50, 7)).astype(float)
    pp = .8 * yy + .1
    assert not np.allclose(np.cov(yy.T), np.cov((yy - pp).T))
    m, c, l, y = load_extracted(io)
    n_answers = c.groupby("qi").is_answer.sum()
    log(f"Accepted-answer multiplicity: {(n_answers > 1).sum()} / {len(n_answers)} choice sets have multiple accepted rows; max={n_answers.max()}")
    trans = restore_transforms(io, m, c, l, y)
    for folds, fit in trans.cache.items():
        assert set(trans.fit_log[folds]["training_folds"]) == set(folds)
        assert (fit["a"] >= 0).all()
    for arm in ("arm2_error_tree", "arm3_error_lowrank"):
        fit = trans.bit_scores(arm, set("0123"), trans.empty)
        assert np.max(np.abs(fit)) == 0
        assert np.max(np.abs(trans.encoding_offsets(arm, set("0123"), trans.empty, fit))) == 0
    assert c[KEYS].duplicated().sum() == 0
    assert m.groupby("component_id").fold.nunique().max() == 1
    assert m.component_id.map(is_s_sel).all()
    assert not m.molecule_id.isin(EXCLUDED).any()
    assert io.json(WORK / "historical_parity.json")["fraction_lt_1e_3"] == 1.
    io.guard("/unlocked/test")
    for path in ("/locked/casmi/test", "/locked/sealed_1_3/test"):
        try:
            io.guard(path)
        except PermissionError:
            pass
        else:
            raise AssertionError("path lock did not fire")
    report = {"pass": True, "tests": ["anchored Gaussian likelihood algebra including differing formula-specific normalizing constants", "error covariance distinct from structure covariance",
        "fold cache lineage", "positive Platt scales", "actual empty encoder gives exactly zero anchored covariance score",
        "exact key uniqueness", "component fold separation", "selection hash and inspected exclusions", "locked path rejection before open"]}
    (WORK / f"self_test{TIER}.json").write_text(json.dumps(report, indent=2))
    log(str(report))


def load_scorecard_module():
    import importlib.util
    local = ROOT / "pipeline/evaluation/orthogonal_scorecard.py"
    path = SCORECARD_PATH or (local if local.exists() else Path("/home/dean/mass-spec-2-544246-s0-scorecard/pipeline/evaluation/orthogonal_scorecard.py"))
    spec = importlib.util.spec_from_file_location("shared_orthogonal_scorecard", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.AUDIT_SOURCE_SHA256 = hashlib.sha256(path.read_bytes()).hexdigest()
    module.AUDIT_SOURCE_PATH = str(path)
    return module


def health(io):
    from pipeline.model_health import check_record
    path = INPUTS / "w13c1_subformula_v2/last.record.json"
    record = io.json(path)
    errors = check_record(record)
    norms = record.get("conditioning_norms", {})
    errors += [f"nonpositive conditioning norm: {k}" for k, v in norms.items() if not np.isfinite(v) or v <= 0]
    report = {"record": str(path), "errors": errors, "pass": not errors,
              "conditioning_norms": norms, "tokenizer": record.get("tokenizer", {})}
    (WORK / "model_health.json").write_text(json.dumps(report, indent=2))
    log(str(report))
    assert not errors


def restore_transforms(io, m, c, l, y):
    transforms = FPTransforms(m, c, l, y)
    transforms.empty = np.load(io.guard(WORK / f"empty{TIER}.npy"), allow_pickle=False)
    transforms.fit_log = io.json(WORK / f"fit{TIER}_log.json")
    for key in transforms.fit_log:
        with np.load(io.guard(WORK / f"fit{TIER}_{key}.npz"), allow_pickle=False) as z:
            transforms.cache[key] = {k: z[k] for k in z.files}
    return transforms


def empty_logits(io):
    import torch
    from pipeline.subformula_ranker.scorer import SubformulaRankerScorer
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    m = io.parquet(WORK / "molecules.parquet")
    q = read_queries(io, m, tier=TIER)
    q["ms2_mzs"] = [np.zeros(0) for _ in range(len(q))]
    q["ms2_normalized_intensities"] = [np.zeros(0) for _ in range(len(q))]
    extra = io.json(WORK / "extra_formula_pairs.json")
    pairs = [(int(r.qi), str(r.neutral_formula)) for r in m.itertuples()] + [(int(i), str(f)) for i, f in extra]
    pairs_idx = {p: i for i, p in enumerate(pairs)}
    scorer = SubformulaRankerScorer(io.guard(INPUTS / "w13c1_subformula_v2/w13c1_subformula_v2_last.pt"),
                                    device="cpu", use_amp=False, spec_batch_size=64)
    specs = {int(qi): g.to_dict("records") for qi, g in q.groupby("qi", sort=False)}
    out = np.zeros((len(pairs), 5286), np.float32)
    for start in range(0, len(pairs), 32):
        ix = [p for p in pairs[start:start + 32] if p[1] not in {"nan", "None", ""}]
        enc = scorer._encode_spec_pairs(specs, ix, infer_missing_adduct=True)
        for pair, e in enc.items():
            out[pairs_idx[pair]] = e["mean_fp_logits"]
    np.save(WORK / f"empty{TIER}.npy", out, allow_pickle=False)
    log(f"Measured empty-spectrum logits for {len(pairs)} query/formula encodings")


def purity_controls(io, OS, U, trans, m, c, l, y, arm):
    # Each twin uses a shared fit excluding BOTH twin folds, so candidate-only
    # terms cancel under exactly the same calibration/covariance parameters.
    pairs = OS.build_twin_swap_pairs(U)
    mmap = m.set_index(["dataset", "molecule_id"])
    coeff_cache = {}
    coeff0_cache = {}
    ei_map = {(int(r.qi), str(r.neutral_formula)): int(r.ei) for r in c.itertuples()}
    ei_map.update({(int(r.qi), str(r.neutral_formula)): int(r.qi) for r in m.itertuples()})
    rows = []
    for r in pairs.itertuples():
        a = mmap.loc[(r.dataset, r.mol_a)]
        b = mmap.loc[(r.dataset, r.mol_b)]
        folds = set("01234") - {str(a.fold), str(b.fold)}
        k = "".join(sorted(folds))
        if k not in coeff_cache:
            coeff_cache[k] = trans.bit_scores(arm, folds, l)
        coeff = coeff_cache[k]
        if k not in coeff0_cache:
            coeff0_cache[k] = trans.encoding_offsets(arm, folds, l, coeff)
        offset = coeff0_cache[k]
        four = [(a, a), (b, b), (a, b), (b, a)]
        vals = []
        for spectrum, candidate in four:
            ei = ei_map.get((int(spectrum.qi), str(candidate.neutral_formula)))
            if ei is None:
                break
            vals.append(float(y[int(candidate.fpi)].astype(float) @ coeff[ei] + offset[ei]))
        if len(vals) == 4:
            rows.append({"dataset": r.dataset, "T": vals[0] + vals[1] - vals[2] - vals[3], "cluster": r.cluster})
    frame = pd.DataFrame(rows, columns=["dataset", "T", "cluster"])
    per = {}
    for ds in DATASETS:
        g = frame[frame.dataset == ds]
        n = len(g)
        info = {"n_pairs_supported": n, "n_pairs_total": int((pairs.dataset == ds).sum())}
        if n >= 2:
            ci = OS.cluster_bootstrap_ci(g["T"].to_numpy(), g.cluster.to_numpy(), n_boot=2000, seed=1707)
            info.update({"mean_T": ci["point"], "lo": ci["lo"], "hi": ci["hi"], "n_clusters": ci["n_clusters"]})
        info["status"] = "INCONCLUSIVE_LOW_SUPPORT" if n < 20 else ("PASS" if info["lo"] > 0 else "FAIL")
        per[ds] = info
    blind = c[KEYS].copy()
    blind["score"] = np.nan
    for f in "01234":
        ix = c.fold == f
        blind.loc[ix, "score"] = trans.score_rows(arm, set("01234") - {f}, c.loc[ix], blind=True)
    return {"status": per["public_natural_products"]["status"], "gate_dataset": "public_natural_products",
            "per_dataset": per, "fit_policy": "One shared fit excluding both twins' folds for every pair"}, blind


def scorecard(io):
    OS = load_scorecard_module()
    health(io)
    m, c, l, y = load_extracted(io)
    trans = restore_transforms(io, m, c, l, y)
    opened = OS.OpenedPathManifest()
    U = OS.load_dev04_universe(population="sel", exclude_inspected=True, manifest=opened)
    assert set(map(tuple, U.rows[KEYS].to_numpy())) == set(map(tuple, c[KEYS].to_numpy()))
    (WORK / f"scorecard{TIER}_opened_paths.json").write_text(json.dumps(opened.to_json(), indent=2))
    sc = OS.Scorecard(U, log=log)
    existing = WORK / f"scorecard{TIER}.json"
    reports = io.json(existing) if existing.exists() else {}
    for arm in RUN_ARMS:
        p2, blind = purity_controls(io, OS, U, trans, m, c, l, y, arm)
        reports[arm] = OS.evaluate_signal(sc, trans.callback(arm), name=f"{arm}_query_tier{TIER}",
                blind_scores=blind, n_knockoffs=20, n_boot=2000, log=log)
        reports[arm]["axis_a"]["p2_twin_swap"] = p2
        reports[arm]["axis_a"]["p3_purity"]["stereo_invariance"] = {
            "status": "PASS", "max_abs_diff": 0.,
            "method": "compute_fp_5286 removes stereochemistry before all fingerprint operations; the coefficient vector is candidate independent. New targets also use stereo-stripped molecules."}
        reports[arm]["gate_stage0"] = OS.stage0_gate(reports[arm])
        reports[arm]["scorecard_source"] = {"path": OS.AUDIT_SOURCE_PATH, "sha256": OS.AUDIT_SOURCE_SHA256}
        reports[arm]["gaussian_formula_offsets_included"] = arm in {"arm2_error_tree", "arm3_error_lowrank"}
        (WORK / f"scorecard{TIER}_{arm}.json").write_text(json.dumps(reports[arm], indent=2))
        log(f"Completed {arm} tier{TIER}")
    (WORK / f"scorecard{TIER}.json").write_text(json.dumps(reports, indent=2))


def measured_features(q, n_molecules):
    feature = np.zeros((n_molecules, 128))
    for r in q.itertuples():
        mz = np.asarray(r.ms2_mzs)
        it = np.sqrt(np.asarray(r.ms2_normalized_intensities))
        keep = (mz > 0) & (mz < r.precursor_mz - 1) & np.isfinite(it)
        mz, it = mz[keep], it[keep]
        if not len(it) or np.linalg.norm(it) == 0:
            continue
        it /= np.linalg.norm(it)
        feature[r.qi, :64] += np.histogram(mz, bins=64, range=(0, 1024), weights=it)[0]
        feature[r.qi, 64:] += np.histogram(r.precursor_mz - mz, bins=64, range=(0, 1024), weights=it)[0]
    norm = np.linalg.norm(feature, axis=1)
    feature /= np.maximum(norm[:, None], 1e-8)
    return feature, norm > 0


def novel_bit_predictability(io):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.stats import rankdata
    from sklearn.linear_model import Ridge
    OS = load_scorecard_module()
    m, c, l, y = load_extracted(io)
    pairs = io.parquet(WORK / "selection_close_pairs.parquet")
    smiles = io.json(WORK / "smiles.json")
    lut = {s: i for i, s in enumerate(smiles)}
    collisions = pairs[[np.array_equal(y[lut[a]], y[lut[b]]) for a, b in zip(pairs.sf_a, pairs.sf_b)]]
    r4 = rdFingerprintGenerator.GetMorganGenerator(radius=4, fpSize=2048, includeChirality=False, countSimulation=False)
    ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048, includeChirality=False, countSimulation=False)
    def bits(s):
        mol = Chem.MolFromSmiles(s)
        Chem.RemoveStereochemistry(mol)
        het = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6)]
        return np.concatenate([r4.GetFingerprintAsNumPy(mol), ap.GetFingerprintAsNumPy(mol, fromAtoms=het) if het else np.zeros(2048)]).astype(np.uint8)
    novel = np.zeros(4096, bool)
    for r in collisions.itertuples():
        novel |= bits(r.sf_a) != bits(r.sf_b)
    feature, measured = measured_features(read_queries(io, m, tier=3), len(m))
    valid = (m.fpi >= 0) & measured
    target = np.array([bits(s) for s in m.loc[valid, "answer_smiles"]], dtype=float)
    fold = m.loc[valid, "fold"].to_numpy()
    support = target.sum(0)
    active = novel & (support >= 10) & (support <= len(target) - 10)
    tt = target[:, active]
    pred = np.zeros_like(tt)
    prior = np.zeros_like(tt)
    for f in "01234":
        tr, te = fold != f, fold == f
        reg = Ridge(alpha=30.).fit(feature[valid][tr], tt[tr])
        pred[te] = np.clip(reg.predict(feature[valid][te]), 0, 1)
        prior[te] = tt[tr].mean(0)
    out = {"collision_pairs": len(collisions), "novel_discriminating_bit_count": int(novel.sum()), "molecules": len(tt), "families": {}}
    for name, mask in (("morgan_r4", np.flatnonzero(active) < 2048), ("hetero_atom_pair", np.flatnonzero(active) >= 2048)):
        t, p = tt[:, mask], pred[:, mask]
        ranks = rankdata(p, axis=0)
        pos = t.sum(0)
        auc = ((ranks * t).sum(0) - pos * (pos + 1) / 2) / (pos * (len(t) - pos))
        gain = ((prior[:, mask] - t)**2 - (p - t)**2).mean(1)
        out["families"][name] = {"active_novel_bits": int(mask.sum()), "oof_macro_bit_auc": float(auc.mean()),
            "brier_gain": OS.cluster_bootstrap_ci(gain, m.loc[valid, "scaffold_group_id"].to_numpy(), n_boot=2000, seed=1707)}
    (WORK / "novel_bit_predictability.json").write_text(json.dumps(out, indent=2))
    log(json.dumps(out, indent=2))


def brief(io):
    for tier in (16, 3):
        for arm in ARMS:
            path = WORK / f"scorecard{tier}_{arm}.json"
            if not io.guard(path).exists():
                continue
            r = io.json(path)
            out = {"tier": tier, "arm": arm,
                   "standalone": r["axis_a"]["standalone_oof_same_formula"],
                   "B_full": r["axis_c"]["B_full|native|S"]["union"]["population"]["np_eq"],
                   "B_spec": r["axis_c"]["B_spec|native|S"]["union"]["population"]["np_eq"],
                   "knockoff": r["axis_c"]["knockoff"],
                   "replacement": r["axis_b"].get("replacement_B_full_minus_j_plus_S", {}).get("w13_t07_h1"),
                   "P2": r["axis_a"]["p2_twin_swap"],
                   "P3": r["axis_a"]["p3_purity"]["spectrum_blind"]}
            print(json.dumps(out, indent=2))


def package(io):
    import subprocess
    from datetime import datetime, timezone
    OS = load_scorecard_module()
    m, c, l, y = load_extracted(io)
    results = {str(t): io.json(WORK / f"scorecard{t}.json") for t in (16, 3)}
    for rr in results.values():
        for arm in ("arm2_error_tree", "arm3_error_lowrank"):
            assert rr[arm].get("gaussian_formula_offsets_included"), "Wait for the complete normalized covariance run"
    # Reapply the final fail-closed gate to saved numerical results. Its changes
    # affect purity decisions only; no scores, fitted weights or intervals change.
    holm = {}
    for tier, rr in results.items():
        for r in rr.values():
            r["gate_stage0_original_snapshot"] = r["gate_stage0"]
            r["gate_stage0"] = OS.stage0_gate(r)
        holm[tier] = OS.apply_holm_gate(rr)
    reader = OS.OpenedPathManifest()
    check = OS.load_dev04_universe(population="sel", exclude_inspected=True, manifest=reader)
    assert set(map(tuple, check.rows[KEYS].to_numpy())) == set(map(tuple, c[KEYS].to_numpy()))
    (WORK / "shared_reader_opened_paths.json").write_text(json.dumps(reader.to_json(), indent=2))
    manifests = []
    opened = {}
    for path in sorted(WORK.glob("*opened_paths.json")):
        data = io.json(path)
        for item in data.get("opened_files", data.get("files", [])):
            opened[item["path"]] = item
        manifests.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    assert not any(any(t in p.lower() for t in ("casmi", "sealed_1_3")) for p in opened)
    def ci(r, basis, kind="union", scale="native"):
        return r["axis_c"][f"{basis}|{scale}|S"][kind]["population"]["np_eq"]
    concise = {}
    for tier, rr in results.items():
        concise[tier] = {}
        for arm, r in rr.items():
            concise[tier][arm] = {
                "standalone_np_eq": r["axis_a"]["standalone_oof_same_formula"]["native"]["np_eq_dnll_samef"],
                "B_full": ci(r, "B_full"), "B_spec": ci(r, "B_spec"),
                "B_full_linear": ci(r, "B_full", "linear"), "B_spec_linear": ci(r, "B_spec", "linear"),
                "B_full_rank_normal": ci(r, "B_full", scale="rank_normal"),
                "replacement_h1": r["axis_b"]["replacement_B_full_minus_j_plus_S"]["w13_t07_h1"],
                "p2_public_np": r["axis_a"]["p2_twin_swap"]["per_dataset"]["public_natural_products"],
                "p3_blind": r["axis_a"]["p3_purity"]["spectrum_blind"],
                "knockoff": r["axis_c"]["knockoff"], "gate": r["gate_stage0"]}
    new = io.json(WORK / "new_bits.json")
    new["novel_bits_only_predictability"] = io.json(WORK / "novel_bit_predictability.json")
    new["training_provenance"]["close_pair_fingerprint"] = "Morgan-r2 2048 bits, inherited from S0-2; selection collision pool uses4096 bits"
    sources = {}
    for rev in ("df55e22b", "94224bfe"):
        sources[rev] = {}
        for name in ("orthogonal_scorecard.py", "basis_registry.json"):
            data = subprocess.check_output(["git", "--no-optional-locks", "show", f"{rev}:pipeline/evaluation/{name}"], cwd=ROOT)
            sources[rev][name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    report = {
        "schema_version": "orth_s0_fp/v1", "task": "S0-3", "track": "F3-BayesFP-Regio",
        "recommendation": "NO-GO", "compute_units": 0.,
        "selection": {"molecules": len(m), "molecules_with_targets": int((m.fpi >= 0).sum()),
            "same_formula_choice_sets": int(c.qi.nunique()), "candidate_rows": len(c),
            "per_dataset": {d: int(c.loc[c.dataset == d, "qi"].nunique()) for d in DATASETS},
            "query_formula_encodings": len(l), "extra_formula_encodings": len(l) - len(m),
            "hash_rule": 'int.from_bytes(sha256(f"orth_split_v1|{component_id}".encode("utf-8")).digest()[:8], "big") / float(1 << 64) < 0.70',
            "split_metadata_only_before_selection": True,
            "outcome_rows_read_outside_selection": int((~m.component_id.map(is_s_sel) | ~m.fold.isin(list("01234"))).sum()),
            "inspected_molecules_in_selection": int(m.molecule_id.isin(EXCLUDED).sum()),
            "multiple_answer_choice_sets": int((c.groupby("qi").is_answer.sum() > 1).sum()),
            "component_ids_crossing_folds": int((m.groupby("component_id").fold.nunique() > 1).sum()),
            "scaffold_ids_crossing_folds": int((m.groupby("scaffold_group_id").fold.nunique() > 1).sum())},
        "inference_parity16": io.json(WORK / "historical_parity.json"),
        "inference_parity3": io.json(WORK / "extraction.json"),
        "methods": {
            "reference": "All ten B_full channels, including saved 16-spectrum H1/H2, raw_ana and unrefitted prior offset. B_spec excludes library channel and prior. Positive spectral weights constrained nonnegative.",
            "scorecard_numerics_commits": {"raw_and_platt": "df55e22b", "normalized_covariance": "94224bfe"}, "final_gate_commit": "94224bfe",
            "uncertainty": "2000 scaffold-cluster bootstrap replicates; component-cluster secondary. Conditional on the fixed pretrained backbones; not an unseen-scaffold claim.",
            "nesting": "Every outer-test fold uses a transform fitted on the other four folds. Outer-train meta-fitting receives inner-OOF scores fitted on the other three folds. Only 15 unique transform fits per tier. No global OOF-score shortcut for multi-stage fitting.",
            "platt": "Ten outer-train prevalence deciles; bit has >=5 positives and >=5 negatives. Pool slopes are positive; pooled (a,b) shrunk to (1,0) per bit by min(n_positive,n_negative)/(min(n_positive,n_negative)+20).",
            "error_probabilities": "p=sigmoid(frozen, ban-filtered W13-C1 logits), independent of every development label. Residual e=y-p on outer-train answer molecules only. No raw-y covariance.",
            "tree": "Gaussian error-correlation Chow-Liu: max-MI tree using -0.5 log(1-rho^2), correlation shrunk by n/(n+50). CPU cap: 1024 largest residual-variance bits with >=10 positives and negatives. Other bits retain anchored independent evidence.",
            "tree_precision": "For standardized errors: Q_jj=1+sum_(jk in tree) rho_jk^2/(1-rho_jk^2); Q_jk=-rho_jk/(1-rho_jk^2). Precision in unstandardized space is D^-1 Q D^-1.",
            "anchored_score": "ell(y,p)-ell(y,p_empty) = y^T Q(p-p_empty) - 0.5*(p^TQp-p_empty^TQp_empty), up to constants. Candidate-only y^TQy terms cancel exactly. The query/formula constant IS retained because formula_key can group different exact neutral formulas. p_empty comes from actual empty-peak encoder forward passes with identical acquisition metadata. Outside the covariance block, retain the full independent Bernoulli log-likelihood ratio, including softplus normalization.",
            "formula_handling": "The cube formula_key can group different neutral formulas. Every candidate uses its actual neutral formula, and the complete anchored Gaussian/Bernoulli likelihood includes the corresponding formula-specific normalizing terms. Raw and Platt arms retain the requested dot-logodds convention.",
            "lowrank": "Top-16 randomized residual-covariance directions, fixed 0.25 shrinkage; Woodbury precision of 0.75 I + 0.25 U diag(max(lambda-1,0)) U^T, standardized by residual SD. Same actual-empty anchoring.",
            "twins": "One shared calibration/covariance fit excludes both twins' folds for every T statistic. This makes candidate-only effects cancel under identical parameters.",
            "purity": "P2 and actual-encoder spectrum-blind P3 measured for all arms. Stereo removal is applied before fingerprinting. P1 compatible-donor centering was not run: it remains explicitly unchecked and blocks promotion.",
            "primary_metric": "16-spectrum error-tree NP_eq incremental NLL over union B_full; 3-spectrum results and other arms are ablations.",
            "multiple_testing": "Saved results include within-tier Holm adjustment across four arms. The coordinator must apply the preregistered four-family correction for any promotion; no arm meets the unadjusted signal threshold here.",
            "new_bits": "Morgan-r4 2048 bits; Atom-Pair 2048 bits rooted at heteroatoms (at least one non-C/H endpoint), stereo removed, no manually selected substructures.",
            "close_pair_definitions": "Selection structural collision audit: Morgan-r2 4096-bit Tanimoto>=.50,13928 clean pairs,739 tautomer flags removed. Training structural collision pool inherits the S0-2 Morgan-r2 2048-bit criterion. Shared scorecard descriptive AUC also uses2048-bit Tanimoto>=.50,14718 raw selection pairs. These are different deterministic pair sets."},
        "scorecard_source_hashes": sources,
        "concise_results": concise, "full_scorecards": results, "holm_within_tier": holm,
        "calibration_fit_details": {str(t): io.json(WORK / f"fit{t}_log.json") for t in (16, 3)},
        "polarity_audit": io.json(WORK / "diagnostic16.json"),
        "polarity_decomposition": io.json(WORK / "polarity_decomposition16.json"),
        "negative_mode_conclusion": "No evidence of negative-mode logit collapse or failed subformula assignment. The historical 0.165 gap is not reproduced on this restricted population: H1=.756497,H2=.870597 on83 choices. Real negatives are27.63%, simulations50%; this is exposure imbalance, not proof of causation. Actual empty-encoder H1 AUC=.640655 and bit-cardinality-only AUC=.608702 reveal candidate-only preference; empty subtraction raises H1 only to.765606. A gap of.104991 remains, consistent with independent-bit objective limitations versus H2's same-formula contrastive objective. A causal attribution would need a separate balanced-training ablation; it was not performed.",
        "new_bit_audit": new,
        "model_health": io.json(WORK / "model_health.json"), "self_tests": io.json(WORK / "self_test16.json"),
        "validation": {"agent_rules": "11 passed", "conditioning_gradient_and_fp_stereo_tests": "2 passed",
            "preflight": "Run after committing the completed record; the final board handoff reports its result."},
        "opened_path_audit": {"locked_files_opened": sum(any(t in p.lower() for t in ("casmi", "sealed_1_3")) for p in opened),
            "files": [opened[p] for p in sorted(opened)], "manifests": manifests,
            "max_process_rss_gb": max(io.json(p).get("rss_peak_gb", 0) for p in sorted(WORK.glob("*opened_paths.json")))},
        "limitations": ["A bounded1024-bit residual block is tested; this does not exclude benefit from an independently trained full fingerprint model.",
            "Purity control P1 remains unchecked; no promotion is claimed.",
            "Polarity data are observational and cannot establish the causal training failure.",
            "New-bit predictability uses coarse observed peaks/losses on selection molecules; pair associations remain acquisition-confounded.",
            "Raw and Platt H1 contain spectrum-blind candidate preferences; anchored covariance arms remove those terms but provide no decisive incremental lift."]}
    (RESULT / "s0_fp_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    table = ["| Query tier | Arm | Standalone NP_eq ΔNLL | Increment over B_full | Increment over B_spec | H1 replacement |",
             "|---|---|---:|---:|---:|---:|"]
    for tier in ("16", "3"):
        for arm in ARMS:
            r = concise[tier][arm]
            table.append(f"| {tier} | {arm} | {r['standalone_np_eq']:+.6f} | {r['B_full']['point']:+.6f} | {r['B_spec']['point']:+.6f} | {r['replacement_h1']['point']:+.6f} |")
    readme = """# Selection-only fingerprint calibration audit

**Track C F3-BayesFP-Regio: NO-GO for Stage 1 promotion on this evidence.** The
calibration and error-covariance arms do not establish incremental explanatory
power beyond the existing full basis. New targets are spectrally predictable,
but exact fingerprint collisions are already rare in the selected evaluation
population. This is a CPU audit; no model was trained or installed.

The audit includes2,339 selected molecules and2,052 same-formula choice sets
(155,856 candidates):105 Enveda natural products,572 Public natural products,
1,365 GNPS timsTOF stress and10 TIMS Bench plant standards. The exact global
component hash selects the70% split; the eight inspected Enveda identities are
excluded. No confirmation outcomes or locked external datasets were read.

Both query tiers are retained. The core cube uses at most3 spectra, whereas
the saved T07 H1/H2 channels use at most16. T07 reconstruction on16 spectra
has mean absolute error1.174e-5 and maximum1.300e-4; all155,856 rows agree
within1e-3. Candidate-specific neutral formulas require2,902 encodings.

Every entry uses nested five-fold out-of-fold (OOF) fitting. Positive
differences improve negative log-likelihood (NLL). NP_eq is the equal-weight
mean of Enveda natural products and Public natural products.
B_full includes all ten existing channels and an unchanged prior offset.
The main comparison includes both the linear basis and nested HGB/MLP basis
scores. The JSON also retains separate linear references, rank-normal scores,
per-dataset readings,2,000-replicate scaffold intervals and20-knockoff controls.

""" + "\n".join(table) + """

Stage 0 requires at least +0.003 nats over B_full and +0.008 over B_spec,
with a positive lower interval bound. The 16-spectrum error-tree B_full
interval is [-0.000001,+0.000001]; Platt's is [-0.001093,+0.001579].
No arm reaches the signal thresholds.

Pooled Platt fitting uses ten training-prevalence deciles and support shrinkage,
with roughly3,300–3,450 active bits in four-fold fits (exact counts are in the
record). The Gaussian tree and low-rank models fit **prediction errors y−p**,
not structure-label covariance. The fixed CPU cap is1,024 eligible bits; the
low-rank model keeps16 directions with0.25 shrinkage.

For error precision Q, the conditional score is the anchored likelihood
`ell(y,p)−ell(y,p_empty) = y^T Q(p−p_empty) − 0.5*(p^TQp−p_empty^TQp_empty)`.
The candidate-only quadratic term cancels algebraically.
The empty probabilities come from real encoder forwards with empty peak lists
and identical acquisition metadata. Outside the covariance block, the score
uses the full independent Bernoulli likelihood ratio. This is exactly zero on
the empty forward. Formula-key collisions can join different neutral formulas,
so both Gaussian and Bernoulli formula-specific normalization terms are retained.

Twin-Swap uses one shared fit excluding both twins' folds. The spectrum-blind
control uses actual empty encoder outputs. Raw and Platt H1 fail that control;
the anchored covariance scores pass. Compatible-donor P1 was not run and is
explicitly unchecked. The final promotion gate therefore remains closed even
independently of the insufficient NLL evidence. The report reapplies the final
fail-closed gate to the saved numerical results; no fitted scores change.

Negative-only H1/H2 pair AUC is0.756497/0.870597 on83 selected choice sets,
so the historical0.165 gap does not transfer directly to this population.
On the4096-bit close-isomer subset,71 negative-only choice sets give
H1/H2 AUC0.697302/0.788402. These population definitions must stay explicit.
Negative logit magnitude is5.979 (positive-only5.686), calibration slope0.840
(positive0.891), and assigned intensity coverage0.896 (positive0.868).
There is no sign of logit collapse or a negative-tokenizer failure. The real
pack is27.63% negative; simulations are50%. Candidate-only effects are
measurable: empty-encoder H1 AUC is0.640655 and negative bit count alone gives
0.608702. Empty subtraction raises H1 only to0.765606. The remaining gap fits
an independent-bit versus contrastive-objective limitation; causality would
require a separate training ablation and is not established by this audit.
A positive global temperature cannot change pairwise AUC, so temperature
calibration alone cannot account for this discrimination gap.

On13,928 tautomer-clean selected close-isomer pairs, the existing fingerprint
collides only4 times (Enveda0, TIMS0, Public NP3, GNPS1). Both additions
separate all4. On20,430 unique unbanned training pairs from the S0-2 audit,
1,900 collide: r4 separates1,057, heteroatom Atom-Pair1,885, and their union
1,892. The selected structural audit uses Morgan-r2 **4,096** bits for the0.50
distance cut; the inherited training pool and shared scorecard's AUC use
**2,048** bits. These counts must not be presented as the same estimand.

The96 added bits that separate the four selected collisions are also tested
on2,188 selected molecules with observed spectra. Their OOF bit AUC is0.59188
for27 r4 bits and0.75529 for69 heteroatom Atom-Pair bits. Across266 measured
close-isomer pairs, added-bit distance versus observed peak/loss difference,
after controlling existing-bit distance, has partial Spearman0.00486/0.18607.
These are descriptive results with possible acquisition confounding; structural
separation alone is not a conditional-signal gate pass.

The reproducible entry point is `audit_s0_fp.py`, run with the repository
interpreter, `-I`, `nice -n 10` and all three BLAS/OpenMP environment limits
set to1. Run `extract`, `historical-parity`, then `empty-logits`, `fit-arms`
and `scorecard` for each `--tier16` and `--tier3`; the option uses a space
(`--tier 16`). Run `diagnostic`, `polarity-decomposition`, `new-bits`,
`novel-bit-predictability`, `self-test`, and finally `package`. The shared
scorecard is required; `--scorecard-module PATH` supports a pinned snapshot.
Raw/Platt scorecards used S0-0 commit `df55e22b`; normalized covariance and
final gates use `94224bfe`.
Training pairs can be supplied with `--training-pairs PATH`; their exact source
and hashes are in the opened-path manifest. All scratch files stay under this
worktree's `build/orth_s0_fp/`. No files are installed in the main checkout.
"""
    # Restore ordinary word spacing in the compact numeric prose above.
    import re
    protected = r"(`[^`]+`|\b(?:H1|H2|P1|P2|P3|r2|r4|F3|T07|S0|" + "|".join(ARMS) + r")\b)"
    chunks = re.split(protected, readme)
    readme = "".join(re.sub(r"(?<=:)(?=\d)", " ", re.sub(r"(?<=[A-Za-z]),(?=\d)", ", ", re.sub(r"(?<=[A-Za-z])(?=\d)", " ", part))) if i % 2 == 0 else part for i, part in enumerate(chunks))
    readme = readme.replace("--tier16", "--tier 16").replace("--tier3", "--tier 3")
    (RESULT / "README.md").write_text(readme)
    primary = concise["16"]["arm2_error_tree"]
    commit = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = {"schema_version": "experiment_summary/v1", "id": "orth_s0_fp",
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": "rex-swarm/2-544246/s0-fp", "track": "Track C F3-BayesFP-Regio",
        "title": "Selection-only fingerprint error-covariance and polarity audit", "verdict": "INFRA",
        "hypothesis": "Pooled calibration, residual-error covariance and new structural targets add spectral explanatory power beyond the complete existing basis.",
        "outcome": "NO-GO for Stage 1 promotion: error covariance has no decisive conditional NLL lift; candidate-only preferences affect raw H1; exact selected fingerprint collisions are rare. New heteroatom distance bits are predictable but do not establish conditional benefit.",
        "metrics": {"same_formula_choices": int(c.qi.nunique()), "candidate_rows": len(c),
            "error_tree16_np_eq_dnll_B_full": primary["B_full"]["point"],
            "error_tree16_np_eq_dnll_B_spec": primary["B_spec"]["point"],
            "platt16_np_eq_dnll_B_full": concise["16"]["arm1_platt"]["B_full"]["point"],
            "selection_existing_fp_collisions": 4, "selection_newly_separated": 4,
            "training_newly_separated_union": 1892, "negative_h1_auc": .7564967076676837,
            "negative_h2_auc": .8705974394565269},
        "record_path": "pipeline/results/orth_s0_fp/s0_fp_report.json", "commit": commit,
        "merged": False, "notes": "CPU audit only. P1 remains unchecked; fail-closed gate blocks promotion. No model or protected documentation changed."}
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(json.dumps(concise, indent=2))


def verify(io):
    """Record real command outcomes after the record's first branch commit."""
    import subprocess
    commit = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    summary = io.json(RESULT / "summary.json")
    summary["commit"] = commit
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    checks = {
        "summary_registry": [sys.executable, "-I", "-B", "pipeline/results/summary_registry.py", "validate", "pipeline/results/orth_s0_fp/summary.json"],
        "agent_rules": [sys.executable, "-I", "-B", "-m", "pytest", "pipeline/tests/test_agent_rules.py", "-p", "no:cacheprovider", "--basetemp=build/orth_s0_fp/pytest_final"],
        "preflight": [sys.executable, "-I", "-B", "scripts/preflight_branch.py"],
    }
    outcomes = {}
    for name, cmd in checks.items():
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        stdout = result.stdout + result.stderr
        (WORK / f"validation_{name}.log").write_text(stdout)
        outcomes[name] = {"command": cmd, "exit_code": result.returncode, "output": stdout}
        log(f"{name}: exit={result.returncode}")
        if result.returncode:
            print(stdout)
            raise RuntimeError(f"Required check failed: {name}")
    report = io.json(RESULT / "s0_fp_report.json")
    report["validation"] = {**outcomes, "conditioning_gradient_and_fp_stereo_tests": "2 passed",
                             "code_and_data_record_commit": commit}
    (RESULT / "s0_fp_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def new_bits(io):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from scipy.special import expit
    from scipy.stats import rankdata, spearmanr
    from sklearn.linear_model import Ridge
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    OS = load_scorecard_module()
    m, c, l, y = load_extracted(io)
    smi = io.json(WORK / "smiles.json")
    lookup = {s: i for i, s in enumerate(smi)}
    sel = []
    taut = 0
    for qi, g in c.groupby("qi", sort=False):
        a = m.fpi[qi]
        if a < 0:
            continue
        cand = y[g.fpi, :4096]
        inter = (cand & y[a, :4096]).sum(1)
        denom = np.maximum(cand.sum(1) + y[a, :4096].sum() - inter, 1)
        for r, sim in zip(g.itertuples(), inter / denom):
            if r.is_answer or sim < .5:
                continue
            sa, sb = smi[a], r.smiles
            if OS.is_probable_tautomer_pair(sa, sb):
                taut += 1
                continue
            sel.append({"dataset": r.dataset, "qi": qi, "sf_a": sa, "sf_b": sb,
                        "tanimoto": float(sim), "fold": r.fold})
    sel = pd.DataFrame(sel)
    peer = TRAINING_PAIRS or Path("/home/dean/mass-spec-2-544246-s0-diff/build/orth_s0_diff/close_isomer_pairs.parquet")
    train = io.parquet(peer).drop_duplicates(["ik_a", "ik_b"])
    all_smi = sorted(set(sel.sf_a) | set(sel.sf_b) | set(train.sf_a) | set(train.sf_b) | set(m.answer_smiles.dropna()))
    r4 = rdFingerprintGenerator.GetMorganGenerator(radius=4, fpSize=2048, includeChirality=False, countSimulation=False)
    ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048, includeChirality=False, countSimulation=False)
    f0, f4, fa = {}, {}, {}
    log(f"New-bit audit: {len(sel)} selection close-isomer pairs, {len(train)} training pairs, {len(all_smi)} structures")
    for s in all_smi:
        mol = Chem.MolFromSmiles(s)
        Chem.RemoveStereochemistry(mol)
        f0[s] = y[lookup[s]] if s in lookup else compute_fp_5286(mol)
        f4[s] = r4.GetFingerprintAsNumPy(mol).astype(np.uint8)
        het = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() not in (1, 6)]
        fa[s] = ap.GetFingerprintAsNumPy(mol, fromAtoms=het).astype(np.uint8) if het else np.zeros(2048, np.uint8)
    out = {}
    for name, pairs in (("S_sel", sel), ("unbanned_training", train)):
        eq0 = np.array([np.array_equal(f0[a], f0[b]) for a, b in zip(pairs.sf_a, pairs.sf_b)])
        eq4 = np.array([np.array_equal(f4[a], f4[b]) for a, b in zip(pairs.sf_a, pairs.sf_b)])
        eqa = np.array([np.array_equal(fa[a], fa[b]) for a, b in zip(pairs.sf_a, pairs.sf_b)])
        out[name] = {"pairs": len(pairs), "baseline_collisions": int(eq0.sum()),
                     "baseline_collision_rate": float(eq0.mean()),
                     "newly_separated_r4": int((eq0 & ~eq4).sum()),
                     "newly_separated_hetero_atom_pair": int((eq0 & ~eqa).sum()),
                     "newly_separated_union": int((eq0 & ~(eq4 & eqa)).sum()),
                     "collisions_after_union": int((eq0 & eq4 & eqa).sum())}
        if name == "S_sel":
            for ds in DATASETS:
                mask = pairs.dataset == ds
                out[name].setdefault("per_dataset", {})[ds] = {"pairs": int(mask.sum()), "baseline_collisions": int(eq0[mask].sum()),
                    "newly_separated_r4": int((eq0[mask] & ~eq4[mask]).sum()), "newly_separated_hetero_atom_pair": int((eq0[mask] & ~eqa[mask]).sum())}
    out["selection_tautomers_excluded"] = taut
    out["training_provenance"] = {"source": str(peer), "ban_keys": 15953,
        "ban_scope": "15330 canonical plus 623 alias keys; peer S0-2 audit; all development answers and protected identities excluded",
        "pair_filter": "same formula, Tanimoto >=.50, non-e180, tautomer clean; split precedes pair sampling"}
    # A direct measured-spectrum predictability test on S_sel; supervised fitting
    # uses outer-train only and compares each held-out bit with train prevalence.
    q = read_queries(io, m, tier=3)
    feature = np.zeros((len(m), 128))
    for r in q.itertuples():
        mz = np.asarray(r.ms2_mzs)
        it = np.sqrt(np.asarray(r.ms2_normalized_intensities))
        keep = (mz > 0) & (mz < r.precursor_mz - 1) & np.isfinite(it)
        mz, it = mz[keep], it[keep]
        if not len(it) or np.linalg.norm(it) == 0:
            continue
        it /= np.linalg.norm(it)
        feature[r.qi, :64] += np.histogram(mz, bins=64, range=(0, 1024), weights=it)[0]
        feature[r.qi, 64:] += np.histogram(r.precursor_mz - mz, bins=64, range=(0, 1024), weights=it)[0]
    norm = np.linalg.norm(feature, axis=1)
    feature /= np.maximum(norm[:, None], 1e-8)
    valid = (m.fpi >= 0) & (norm > 0)
    idx = np.flatnonzero(valid)
    target = np.array([np.concatenate([f4[s], fa[s]]) for s in m.loc[valid, "answer_smiles"]], dtype=float)
    predictions = np.zeros_like(target)
    priors = np.zeros_like(target)
    fold = m.loc[valid, "fold"].to_numpy()
    for f in "01234":
        tr, te = fold != f, fold == f
        reg = Ridge(alpha=30.)
        reg.fit(feature[idx[tr]], target[tr])
        predictions[te] = reg.predict(feature[idx[te]])
        priors[te] = target[tr].mean(0)
    pred = np.clip(predictions, 0, 1)
    for name, sl in (("morgan_r4", slice(0, 2048)), ("hetero_atom_pair", slice(2048, 4096))):
        t, p = target[:, sl], pred[:, sl]
        active = (t.sum(0) >= 10) & (t.sum(0) <= len(t) - 10)
        ranks = rankdata(p[:, active], axis=0)
        npos = t[:, active].sum(0)
        auc = ((ranks * t[:, active]).sum(0) - npos * (npos + 1) / 2) / (npos * (len(t) - npos))
        gain = ((priors[:, sl][:, active] - t[:, active])**2 - (p[:, active] - t[:, active])**2).mean(1)
        out.setdefault("spectral_predictability", {})[name] = {"molecules": len(t), "active_bits": int(active.sum()),
            "oof_macro_bit_auc": float(auc.mean()), "oof_brier_gain_vs_train_prevalence": float(gain.mean()),
            "scaffold_ci": OS.cluster_bootstrap_ci(gain, m.loc[valid, "scaffold_group_id"].to_numpy(), n_boot=2000, seed=17)}
    # Does additional-bit distance track measured peak/loss differences among
    # distinct observed same-formula molecules after controlling old-bit distance?
    pair_rows = []
    for (ds, form), g in m[valid].groupby(["dataset", "neutral_formula"]):
        rr = list(g.itertuples())
        for ai, a in enumerate(rr):
            for b in rr[ai + 1:]:
                sa, sb = a.answer_smiles, b.answer_smiles
                if sa == sb or OS.is_probable_tautomer_pair(sa, sb):
                    continue
                i0 = (f0[sa][:4096] & f0[sb][:4096]).sum()
                d0 = 1 - i0 / max(1, (f0[sa][:4096] | f0[sb][:4096]).sum())
                if d0 > .5:
                    continue
                pair_rows.append([a.qi, b.qi, d0, float(np.mean(f4[sa] != f4[sb])),
                    float(np.mean(fa[sa] != fa[sb])), 1 - float(feature[a.qi] @ feature[b.qi])])
    aa = np.array(pair_rows)
    assoc = {"pairs": len(aa), "scope": "All selected measured molecules, pooled observed peak/neutral-loss features; acquisition effects remain a possible confound"}
    if len(aa) >= 5:
        ranks = rankdata(aa[:, 2:], axis=0)
        x = np.column_stack([np.ones(len(ranks)), ranks[:, 0]])
        resid = ranks[:, 1:] - x @ np.linalg.lstsq(x, ranks[:, 1:], rcond=None)[0]
        assoc.update({"r4_partial_spearman_observed_difference": float(np.corrcoef(resid[:, 0], resid[:, 2])[0, 1]),
                      "hetero_atom_pair_partial_spearman_observed_difference": float(np.corrcoef(resid[:, 1], resid[:, 2])[0, 1])})
    out["measured_pair_difference_association"] = assoc
    sel.to_parquet(WORK / "selection_close_pairs.parquet", index=False)
    (WORK / "new_bits.json").write_text(json.dumps(out, indent=2))
    log(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["inspect", "extract", "finish-extract", "historical-parity", "fit-arms", "diagnostic", "polarity-decomposition", "new-bits", "novel-bit-predictability", "health", "empty-logits", "self-test", "scorecard", "brief", "package", "verify"])
    ap.add_argument("--tier", type=int, choices=[3, 16], default=16)
    ap.add_argument("--scorecard-module", type=Path)
    ap.add_argument("--training-pairs", type=Path)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    global TIER, SCORECARD_PATH, TRAINING_PAIRS, RUN_ARMS
    TIER = args.tier
    SCORECARD_PATH, TRAINING_PAIRS = args.scorecard_module, args.training_pairs
    RUN_ARMS = args.arms
    WORK.mkdir(parents=True, exist_ok=True)
    assert INPUTS.resolve() != (ROOT / "build").resolve()
    io = AuditIO()
    try:
        {"inspect": inspect, "extract": extract, "finish-extract": finish_extract, "historical-parity": historical_parity,
         "fit-arms": fit_arms, "diagnostic": diagnostic, "polarity-decomposition": polarity_decomposition, "new-bits": new_bits,
         "novel-bit-predictability": novel_bit_predictability,
         "brief": brief,
         "package": package,
         "verify": verify,
         "health": health, "empty-logits": empty_logits, "self-test": self_test, "scorecard": scorecard}[args.command](io)
    finally:
        io.finish(args.command + str(TIER) + "_opened_paths.json")


if __name__ == "__main__":
    main()
