"""Stage 1 of en-adduct (results/rankers/adductfit/PREREGISTRATION.md): do adductfit's columns separate a tier-2 answer
from its same-formula rivals at all?

Tier 2, class 2 (build/merge/rerank_t2.parquet, S4's first 100 per molecule, all 3,172 molecules). Each column of
predict/scorers/adductfit.py is computed per molecule, the likelihood columns out of fold (rankers/adductfit/
likelihood.py: a table fitted on the four other folds of the stack's five, build/rankers/hygiene/test_fold{k}.txt).
Readings, each a mean over molecules with a bootstrap over molecules (2,000 resamples, seed 0, 95 % percentile
interval):
  - the discriminating share: the share of molecules whose answer and at least one same-formula rival differ in a
    column (two NaN values are equal);
  - auc_within (rankers/frag2/explore.py's: the chance the answer beats a random same-formula rival, ties and NaN
    counted as there), over the molecules with an answer and at least one same-formula rival; a rank column is read
    negated (lower is better). Overall, by test adduct (the molecules with a spectrum under it), for molecules with
    one distinct adduct against several, and by the query spectra's source (gnps against the rest);
  - the contrastive ranker's score (`ranker_score`) on the same groups, split by the primary's verdict on each
    (answer, rival) pair: favours the answer, ties, favours the rival.
The gate: the primary (adductfit_cap_min) has auc_within >= 0.53 with its interval's lower limit above 0.5, and its
discriminating share over all 3,172 molecules is >= 0.20.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/stage1.py

Writes results/rankers/adductfit/stage1.json and stage1.md; the fold tables and the structure cache go to
build/rankers/adductfit/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, RESULTS, answers, candidate_table, dump, git_commit, key_smiles, log, raw_rows, input_path  # noqa: E402

PRIMARY = "adductfit_cap_min"
GATE_AUC, GATE_SHARE = 0.53, 0.20
BOOT, SEED = 2000, 0
FOLDS = 5


class Prepared:
    """Per molecule with an answer and at least one same-formula rival: its answer rows and its rival rows (row
    positions of the frame), as rankers/frag2/explore.py's auc_within takes them (the answer rows all; the rivals of
    the first answer row's composition)."""

    def __init__(self, molecules, ans, riv, all_molecules):
        self.molecules, self.ans, self.riv, self.all_molecules = molecules, ans, riv, all_molecules


def prepare(df: pd.DataFrame) -> Prepared:
    mids, ans, riv = [], [], []
    pos = np.arange(len(df))
    comp = df["composition"].to_numpy()
    isa = df["is_answer"].to_numpy(bool)
    for mid, idx in df.groupby("molecule_id", sort=False).indices.items():
        idx = pos[idx]
        a = idx[isa[idx]]
        if not len(a):
            continue
        r = idx[(comp[idx] == comp[a[0]]) & ~isa[idx]]
        if not len(r):
            continue
        mids.append(mid)
        ans.append(a)
        riv.append(r)
    return Prepared(pd.Index(mids), ans, riv, pd.Index(df["molecule_id"].unique()))


def _answer_value(v: np.ndarray) -> float:
    return float(np.nanmax(v)) if (~np.isnan(v)).any() else np.nan


def per_molecule_auc(P: Prepared, v: np.ndarray) -> pd.Series:
    out = np.empty(len(P.molecules))
    for i, (a, r) in enumerate(zip(P.ans, P.riv)):
        va, vr = _answer_value(v[a]), v[r]
        if np.isnan(va):
            out[i] = 0.5 if np.isnan(vr).all() else 0.5 * np.isnan(vr).mean()
            continue
        vr = np.where(np.isnan(vr), -np.inf, vr)
        out[i] = np.mean((va > vr) + 0.5 * (va == vr))
    return pd.Series(out, index=P.molecules)


def discriminating(P: Prepared, v: np.ndarray) -> pd.Series:
    """True where the answer's value differs from at least one same-formula rival's (two NaN values are equal)."""
    out = np.empty(len(P.molecules), bool)
    for i, (a, r) in enumerate(zip(P.ans, P.riv)):
        va, vr = _answer_value(v[a]), v[r]
        same = (np.isnan(va) & np.isnan(vr)) | (va == vr)
        out[i] = not same.all()
    return pd.Series(out, index=P.molecules)


def direction(P: Prepared, v: np.ndarray) -> dict:
    """Shares of the read molecules whose answer is strictly above at least one rival and strictly below at least one
    (NaN below every value)."""
    above, below = [], []
    for a, r in zip(P.ans, P.riv):
        va = _answer_value(v[a])
        va = -np.inf if np.isnan(va) else va
        vr = np.where(np.isnan(v[r]), -np.inf, v[r])
        above.append(bool((va > vr).any()))
        below.append(bool((va < vr).any()))
    return {"answer_above_a_rival": float(np.mean(above)), "answer_below_a_rival": float(np.mean(below))}


def pair_split(P: Prepared, v: np.ndarray, r: np.ndarray) -> dict:
    """For each class of (answer, rival) pair by `v` (favours_answer, tie, favours_rival; NaN below every value), the
    per-molecule share of those pairs that `r` orders for the answer (ties half), over the molecules with such pairs."""
    out = {k: {} for k in ("favours_answer", "tie", "favours_rival")}
    for mid, a, rv in zip(P.molecules, P.ans, P.riv):
        va = _answer_value(v[a])
        va = -np.inf if np.isnan(va) else va
        vr = np.where(np.isnan(v[rv]), -np.inf, v[rv])
        ra = _answer_value(r[a])
        ra = -np.inf if np.isnan(ra) else ra
        rr = np.where(np.isnan(r[rv]), -np.inf, r[rv])
        win = (ra > rr) + 0.5 * (ra == rr)
        for k, m in (("favours_answer", va > vr), ("tie", va == vr), ("favours_rival", va < vr)):
            if m.any():
                out[k][mid] = float(win[m].mean())
    return {k: pd.Series(d, dtype=float) for k, d in out.items()}


def boot(x: np.ndarray, n: int = BOOT, seed: int = SEED) -> dict:
    """Mean of per-molecule values with a bootstrap over molecules (percentile 95 % interval)."""
    x = np.asarray(x, np.float64)
    if not len(x):
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def structures_table(smiles: list[str], processes: int) -> dict:
    """SMILES -> adductfit.Structure for every SMILES, cached in build/rankers/adductfit/structures.parquet (keyed by
    SMILES and the scorer's version)."""
    import predict.scorers.adductfit as A
    path = BUILD / "adductfit" / "structures.parquet"
    smarts_id = hashlib.sha256(json.dumps(A.SMARTS, sort_keys=True).encode()).hexdigest()[:16]
    have = {}
    if path.exists():
        c = pd.read_parquet(path)
        if (c["version"] == A.SCORER.version).all() and (c["smarts"] == smarts_id).all():
            for s, comp, cnt, f in zip(c["smiles"], c["composition"], c["counts"], c["fields"]):
                have[s] = None if comp is None else A.Structure(comp, np.asarray(cnt, np.float64), np.asarray(f, np.float64))
    todo = sorted(set(smiles) - set(have))
    seconds = 0.0
    if todo:
        t = time.time()
        res = A.structures(todo, processes)
        seconds = time.time() - t
        log(f"adductfit: {len(todo)} structures in {seconds:.1f} s on {processes} processes")
        for s, st in zip(todo, res):
            have[s] = st
        rows = [{"smiles": s, "version": A.SCORER.version, "smarts": smarts_id, "composition": None if st is None else st.composition,
                 "counts": None if st is None else st.counts.tolist(), "fields": None if st is None else st.fields.tolist()}
                for s, st in have.items()]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path, index=False)
        (path.parent / "structures_timing.json").write_text(json.dumps(
            {"structures": len(todo), "seconds": round(seconds, 1), "processes": processes,
             "seconds_per_structure_one_cpu": round(seconds * processes / max(1, len(todo)), 6)}, indent=1) + "\n")
    return have


def main() -> None:
    import argparse
    import predict.scorers.adductfit as A
    from rankers.adductfit.likelihood import fit
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    t0 = time.time()
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer", "ranker_score"])
    df = df[df["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    n_all = df["molecule_id"].nunique()
    smiles = key_smiles()
    df["smiles"] = df["candidate_key"].map(smiles)
    if df["smiles"].isna().any():
        raise SystemExit("candidate keys without SMILES")
    structs = structures_table(df["smiles"].unique().tolist(), a.processes)
    rows = raw_rows(2)
    adducts_of = {m: A.observed_adducts(rows.get(m)) for m in df["molecule_id"].unique()}
    flags_of = {k: A.flags(structs[s]) for k, s in zip(df["candidate_key"], df["smiles"])}
    comp_s = np.array([structs[s].composition if structs[s] is not None else None for s in df["smiles"]], dtype=object)
    comp_mismatch = int((comp_s != df["composition"].to_numpy()).sum())
    # the stack's folds: each molecule's likelihood columns come from a table fitted on the other four folds
    fold_of = {}
    for k in range(FOLDS):
        for m in input_path(f"build/rankers/hygiene/test_fold{k}.txt").read_text().split():
            fold_of[m] = k
    missing = set(df["molecule_id"]) - set(fold_of)
    if missing:
        raise SystemExit(f"{len(missing)} molecules without a fold")
    tables = {}
    for k in range(FOLDS):
        train = [m for m, f in fold_of.items() if f != k]
        tables[k] = fit(df, flags_of, adducts_of, molecules=train)
        dump({**tables[k], "fitted_on": f"tier 2 class 2 without fold {k} (build/rankers/hygiene/test_fold{k}.txt)"},
             BUILD / "adductfit" / f"llr_fold{k}.json")
    full = fit(df, flags_of, adducts_of)
    dump({**full, "fitted_on": "every tier-2 class-2 molecule (in sample; description only in stage 1)"}, BUILD / "adductfit" / "llr_full.json")
    X = np.full((len(df), len(A.COLUMNS)), np.nan)
    for mid, idx in df.groupby("molecule_id", sort=False).indices.items():
        X[idx] = A.molecule_features([structs[s] for s in df["smiles"].to_numpy()[idx]], adducts_of[mid], tables[fold_of[mid]])
    cols = list(A.COLUMNS)
    for i, c in enumerate(cols):
        df[c] = X[:, i]
    log(f"features: {time.time() - t0:.0f} s")

    P = prepare(df)
    higher = {c: (-df[c].to_numpy() if c.endswith("_rank") else df[c].to_numpy()) for c in cols}
    higher["ranker_score"] = df["ranker_score"].to_numpy(np.float64)
    doc = {"git_commit": git_commit(), "table": "build/merge/rerank_t2.parquet (class2; S4's first 100)", "molecules_all": n_all,
           "molecules_read": len(P.molecules), "bootstrap": {"resamples": BOOT, "seed": SEED, "interval": "percentile 95 %"},
           "primary": PRIMARY, "gate": {"auc_within_at_least": GATE_AUC, "interval_lower_above": 0.5, "discriminating_share_at_least": GATE_SHARE,
                                        "share_denominator": "all class-2 molecules of tier 2"},
           "composition_mismatch_rows": comp_mismatch, "folds": "build/rankers/hygiene/test_fold{0..4}.txt (the stack's GroupKFold)"}
    # 1. the discriminating share, first
    disc = {}
    for c in cols:
        d = discriminating(P, higher[c])
        disc[c] = {"share_of_all": round(float(d.sum() / n_all), 4), "share_of_read": round(float(d.mean()), 4), "molecules": int(d.sum())}
    doc["discriminating"] = disc
    doc["primary_direction"] = {k: round(v, 4) for k, v in direction(P, higher[PRIMARY]).items()}
    # 2. auc_within
    aucs = {c: per_molecule_auc(P, higher[c]) for c in list(higher)}
    doc["auc_within"] = {"all": {c: boot(aucs[c].to_numpy()) for c in aucs}}
    n_add = pd.Series({m: len(adducts_of[m]) for m in P.molecules})
    src = answers(2)["query_lib"].astype(str)
    sets = {f"adduct {ad}": [m for m in P.molecules if ad in adducts_of[m]] for ad in A.ADDUCTS}
    sets["one adduct"] = list(n_add.index[n_add == 1])
    sets["several adducts"] = list(n_add.index[n_add >= 2])
    sets["source gnps"] = [m for m in P.molecules if src.get(m, "").startswith("gnps")]
    sets["source other"] = [m for m in P.molecules if not src.get(m, "").startswith("gnps")]
    focus = [PRIMARY, "adductfit_cap_mean", "adductfit_llr", "adductfit_llr_spec", "ranker_score"]
    doc["auc_within"]["sets"] = {}
    for name, ms in sets.items():
        cs = focus + ([f"adductfit_cap_{A.SHORT[name.split(' ', 1)[1]]}"] if name.startswith("adduct ") else [])
        doc["auc_within"]["sets"][name] = {c: boot(aucs[c].reindex(ms).to_numpy()) for c in cs}
        d = discriminating(P, higher[PRIMARY]).reindex(ms)
        doc["auc_within"]["sets"][name]["primary_discriminating_share_of_read"] = round(float(d.mean()), 4) if len(d) else None
    # 3. the contrastive ranker split by the primary's verdict on each pair
    split = pair_split(P, higher[PRIMARY], higher["ranker_score"])
    n_pairs = {k: 0 for k in split}
    for a_, r_ in zip(P.ans, P.riv):
        va = _answer_value(higher[PRIMARY][a_])
        va = -np.inf if np.isnan(va) else va
        vr = np.where(np.isnan(higher[PRIMARY][r_]), -np.inf, higher[PRIMARY][r_])
        n_pairs["favours_answer"] += int((va > vr).sum())
        n_pairs["tie"] += int((va == vr).sum())
        n_pairs["favours_rival"] += int((va < vr).sum())
    doc["ranker_by_primary_verdict"] = {k: {**boot(s.to_numpy()), "pairs": n_pairs[k]} for k, s in split.items()}
    # 4. the likelihood table's rates (in sample, every tier-2 molecule: a description, not a reading)
    doc["likelihood_rates_in_sample"] = {ad: {"molecules": full["adducts"][ad]["molecules"],
                                              **{f: [full["adducts"][ad]["answer_rate"][i], full["adducts"][ad]["rival_rate"][i]] for i, f in enumerate(A.FLAGS)}}
                                         for ad in A.ADDUCTS}
    doc["likelihood_rates_in_sample"]["pooled"] = {f: [full["pooled"]["answer_rate"][i], full["pooled"]["rival_rate"][i]] for i, f in enumerate(A.FLAGS)}
    doc["likelihood_rates_in_sample"]["note"] = "per flag: [answer rate, rival rate], add-one smoothed"
    # the gate
    p = doc["auc_within"]["all"][PRIMARY]
    share = disc[PRIMARY]["share_of_all"]
    doc["gate_verdict"] = {"auc_within": p["mean"], "lo": p["lo"], "discriminating_share_of_all": share,
                           "auc_ok": bool(p["mean"] >= GATE_AUC and p["lo"] > 0.5), "share_ok": bool(share >= GATE_SHARE)}
    doc["gate_verdict"]["passes"] = doc["gate_verdict"]["auc_ok"] and doc["gate_verdict"]["share_ok"]
    doc["seconds"] = round(time.time() - t0, 1)
    out = RESULTS / "adductfit" / "stage1.json"
    if out.exists():
        raise SystemExit(f"{out} exists: completed evidence is never overwritten")
    dump(doc, out)
    (RESULTS / "adductfit" / "stage1.md").write_text(markdown(doc))
    g = doc["gate_verdict"]
    log(f"primary auc_within {g['auc_within']} [{g['lo']}, {p['hi']}], discriminating share {g['discriminating_share_of_all']}: "
        f"gate {'passes' if g['passes'] else 'fails'}")


def markdown(doc: dict) -> str:
    def cell(d):
        return "n/a" if not d or d.get("mean") is None else f"{d['mean']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"
    L = ["# en-adduct stage 1 (tier 2, class 2)", "",
         f"Commit {doc['git_commit']}; {doc['molecules_all']} molecules, {doc['molecules_read']} with an answer and a same-formula rival. "
         f"Bootstrap {doc['bootstrap']['resamples']} resamples over molecules, seed {doc['bootstrap']['seed']}.", "",
         "## Gate", "", "```", json.dumps(doc["gate_verdict"], indent=1), "```", "",
         "## Discriminating share and auc_within (all read molecules)", "",
         "| column | discriminating (of all) | discriminating (of read) | auc_within [95 %] |", "|---|---|---|---|"]
    for c, d in doc["discriminating"].items():
        L.append(f"| `{c}` | {d['share_of_all']:.4f} | {d['share_of_read']:.4f} | {cell(doc['auc_within']['all'][c])} |")
    L.append(f"| `ranker_score` | | | {cell(doc['auc_within']['all']['ranker_score'])} |")
    L += ["", f"Primary's direction: {doc['primary_direction']}", "", "## By set", "",
          "| set | n | primary | cap_mean | llr | llr_spec | the adduct's own column | ranker | primary discriminating |", "|---|---|---|---|---|---|---|---|---|"]
    for name, d in doc["auc_within"]["sets"].items():
        own = next((v for k, v in d.items() if k.startswith("adductfit_cap_") and k not in ("adductfit_cap_min", "adductfit_cap_mean")), None)
        L.append(f"| {name} | {d[PRIMARY]['n']} | {cell(d[PRIMARY])} | {cell(d['adductfit_cap_mean'])} | {cell(d['adductfit_llr'])} | "
                 f"{cell(d['adductfit_llr_spec'])} | {cell(own)} | {cell(d['ranker_score'])} | {d['primary_discriminating_share_of_read']} |")
    L += ["", "## The contrastive ranker by the primary's verdict on each (answer, rival) pair", "",
          "| verdict | pairs | molecules | ranker's share for the answer [95 %] |", "|---|---|---|---|"]
    for k, d in doc["ranker_by_primary_verdict"].items():
        L.append(f"| {k} | {d['pairs']} | {d['n']} | {cell(d)} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
