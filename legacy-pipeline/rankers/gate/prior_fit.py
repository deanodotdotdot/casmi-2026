"""The documentation prior of fix 2 (results/rankers/gate/README.md; predict/prior.py): a conditional logit over each
tier-2 class-2 list, P(candidate c is the answer | the list) = exp(prior(c)) / sum over the list of exp(prior(.)),
prior(c) = w_pop pop(c) + w_tier tier_b(c): the log-odds of the training tier's answers from their documentation and
their tier, up to a per-list constant that no order sees. Fitted once on the training rows of the spectral model (the
plain tier-2 class-2 lists of S4's first 300 over the GLACIER-clean molecules, build/rankers/regroup/dev_glacier_clean.txt;
no tier-1 row is read), then fixed: the spectral export carries it (rankers/stack.py --prior-file) and beta scales it.

A list's likelihood is the probability of its accepted rows (several accepted keys: their sum); lists without an
accepted row in the table carry nothing. Both columns are read as float32, as predict.prior.DocumentationPrior reads
them. Light: two columns of one table.

  .venv/bin/python -I rankers/gate/prior_fit.py        # results/rankers/gate/prior_fit.json (the export's meta.prior and the fit's record)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, RESULTS, dump, git_commit, read_ids  # noqa: E402

COLUMNS = ("pop", "tier_b")
TABLE = MERGE_BUILD / "rerank_t2_top300.parquet"
KEEP = BUILD / "regroup" / "dev_glacier_clean.txt"
OUT = RESULTS / "gate" / "prior_fit.json"


def lists(keep: set[str] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    df = pd.read_parquet(TABLE, columns=["condition", "molecule_id", "position", "is_answer", *COLUMNS])
    df = df[df["condition"] == "class2"]
    df["molecule_id"] = df["molecule_id"].astype(str)
    if keep is not None:
        df = df[df["molecule_id"].isin(keep)]
    has = df.groupby("molecule_id")["is_answer"].transform("any")
    n_mol = df["molecule_id"].nunique()
    df = df[has].sort_values(["molecule_id", "position"])
    X = df[list(COLUMNS)].to_numpy(np.float64).astype(np.float32).astype(np.float64)
    g = pd.factorize(df["molecule_id"])[0]
    return X, df["is_answer"].to_numpy(bool), g, n_mol


def nll(w: np.ndarray, X: np.ndarray, y: np.ndarray, g: np.ndarray) -> tuple[float, np.ndarray]:
    """The negative log-likelihood of the lists and its gradient."""
    s = X @ w
    n = g.max() + 1
    mx = np.full(n, -np.inf)
    np.maximum.at(mx, g, s)
    e = np.exp(s - mx[g])
    den = np.bincount(g, e, n)
    num = np.bincount(g, e * y, n)
    ll = float((np.log(num) - np.log(den)).sum())
    p_all = e / den[g]
    p_ans = np.where(y, e / num[g], 0.0)
    grad = (p_ans[:, None] * X).sum(0) - (p_all[:, None] * X).sum(0)
    return -ll, -grad


def fit(keep) -> dict:
    from scipy.optimize import minimize
    X, y, g, n_mol = lists(keep)
    r = minimize(nll, np.zeros(len(COLUMNS)), args=(X, y, g), jac=True, method="BFGS")
    w = r.x
    null = nll(np.zeros(len(COLUMNS)), X, y, g)[0]
    hess = np.linalg.inv(r.hess_inv) if hasattr(r, "hess_inv") else None
    se = np.sqrt(np.diag(np.linalg.inv(hess))) if hess is not None else None
    ans = y
    return {"weights": {c: round(float(v), 6) for c, v in zip(COLUMNS, w)}, "se": {c: round(float(v), 4) for c, v in zip(COLUMNS, se)} if se is not None else None,
            "lists": int(g.max() + 1), "molecules": n_mol, "rows": int(len(y)), "answers": int(ans.sum()),
            "answers_tier_b_share": round(float(X[ans, 1].mean()), 4), "decoys_tier_b_share": round(float(X[~ans, 1].mean()), 4),
            "answers_pop_median": round(float(np.median(X[ans, 0])), 4), "decoys_pop_median": round(float(np.median(X[~ans, 0])), 4),
            "log_likelihood": round(-float(r.fun), 2), "log_likelihood_uniform": round(-null, 2), "converged": bool(r.success)}


def main() -> None:
    keep = read_ids(KEEP)
    main_fit = fit(keep)
    sensitivity = fit(None)  # every tier-2 molecule: for the record only, not used
    doc = {"kind": "linear", "weights": main_fit["weights"],
           "fit": "results/rankers/gate/prior_fit.json (rankers/gate/prior_fit.py): a conditional logit over the tier-2 class-2 lists of S4's first 300, "
                  "GLACIER-clean molecules, columns pop and tier_b read as float32",
           "record": {"table": str(TABLE.relative_to(MERGE_BUILD.parent.parent)), "keep_ids": str(KEEP.relative_to(BUILD.parent.parent)), "condition": "class2",
                      "fit": main_fit, "sensitivity_all_tier2_molecules": sensitivity, "git_commit": git_commit()}}
    dump(doc, OUT)
    print(doc)


if __name__ == "__main__":
    main()
