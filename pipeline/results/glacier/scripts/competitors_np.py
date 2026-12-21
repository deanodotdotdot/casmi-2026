"""For CASMI 2022 transfer's answers outside the 25 guesses (tier 1 with sim67, library off, every candidate kept): the
natural-product-likeness of the same-formula candidates ranked above the answer, beside the answers'.

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/glacier/scripts/competitors_np.py --ranked <ranked.parquet> --evaluation <build/evaluation>
"""
import argparse, json, sys, time
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, pyarrow.parquet as pq
from np_likeness import _score, summary

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranked", required=True)
    ap.add_argument("--evaluation", required=True)
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    from pipeline.evaluation import catalog
    ans = catalog.answers("casmi2022_transfer", Path(a.evaluation))
    keys = ans.groupby("case_id")["metric_key"].apply(set)
    r = pq.read_table(a.ranked, columns=["molecule_id", "key", "smiles", "formula_key", "score"]).to_pandas()
    comp, answers, n_miss = [], [], 0
    for mid, g in r.groupby("molecule_id", sort=False):
        isans = g.key.isin(keys.get(mid, set())).to_numpy()
        if not isans.any():
            continue
        sc = g.score.to_numpy()
        i = np.flatnonzero(isans)[np.argmax(sc[isans])]
        if (sc > sc[i]).sum() + 1 <= 25:
            continue
        n_miss += 1
        same = (g.formula_key.to_numpy() == g.formula_key.iloc[i]) & ~isans & (sc > sc[i])
        idx = np.flatnonzero(same)
        idx = idx[np.argsort(-sc[idx])][:a.top]
        comp += g.smiles.to_numpy()[idx].tolist()
        answers.append(g.smiles.iloc[i])
    with get_context("spawn").Pool(16) as pool:
        out = {"answers_outside_the_25": summary(pool.map(_score, answers)),
               f"same_formula_candidates_above_them_top{a.top}": summary(pool.map(_score, comp, chunksize=100))}
    print(json.dumps({"molecules": n_miss, **out}, indent=1))
    (ROOT / "pipeline" / "results" / "glacier" / "competitors_np_likeness.json").write_text(json.dumps({"what": __doc__.split("\n")[0], "molecules": n_miss, "sets": out}, indent=1) + "\n")

if __name__ == "__main__":
    main()
