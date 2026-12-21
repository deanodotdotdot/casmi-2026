"""For CASMI 2022 transfer's answers outside the 25 guesses (tier 1 with sim67, library off, every candidate kept): the
class of the same-formula candidates ranked above the answer (annotated or PubChem-only, as the ranking stage counts
them; a library molecule; in the simulated training list), the first 20 per answer.

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/glacier/scripts/competitors_class.py --ranked F --evaluation D --index D --structures F
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.ipc as ipc, pyarrow.parquet as pq
from pipeline.isomer_rank.score import ANNOTATION_FLAGS

def main():
    ap = argparse.ArgumentParser()
    for x in ("--ranked", "--evaluation", "--index", "--structures"):
        ap.add_argument(x, required=True)
    a = ap.parse_args()
    from pipeline.evaluation import catalog
    ans = catalog.answers("casmi2022_transfer", Path(a.evaluation))
    keys = ans.groupby("case_id")["metric_key"].apply(set)
    r = pq.read_table(a.ranked, columns=["molecule_id", "key", "formula_key", "score"]).to_pandas()
    comp, answers = [], []
    for mid, g in r.groupby("molecule_id", sort=False):
        isans = g.key.isin(keys.get(mid, set())).to_numpy()
        if not isans.any():
            continue
        sc = g.score.to_numpy()
        i = np.flatnonzero(isans)[np.argmax(sc[isans])]
        if (sc > sc[i]).sum() + 1 <= 25:
            continue
        same = (g.formula_key.to_numpy() == g.formula_key.iloc[i]) & ~isans & (sc > sc[i])
        idx = np.flatnonzero(same)
        comp += g.key.to_numpy()[idx[np.argsort(-sc[idx])][:20]].tolist()
        answers.append(g.key.iloc[i])
    want = pa.array(sorted(set(comp) | set(answers)), pa.large_string())
    rd = ipc.open_file(Path(a.index) / "index.arrow")
    rows = []
    for b in range(rd.num_record_batches):
        t = rd.get_batch(b)
        m = pc.is_in(t.column("key"), value_set=want)
        if pc.any(m).as_py():
            rows.append(pa.Table.from_batches([t]).filter(m).select(["key", "in_library", *ANNOTATION_FLAGS]).to_pandas())
    f = pd.concat(rows).drop_duplicates("key").set_index("key")
    f["annotated"] = f[list(ANNOTATION_FLAGS)].any(axis=1)
    sim = set(pq.read_table(a.structures, columns=["molecule_key"]).column(0).to_pylist())
    def describe(ks):
        x = f.reindex(ks)
        return {"n": len(ks), "annotated": round(float(x.annotated.fillna(False).mean()), 3), "pubchem_only": round(float((~x.annotated.fillna(False) & ~x.in_library.fillna(False)).mean()), 3),
                "library_molecule": round(float(x.in_library.fillna(False).mean()), 3), "in_the_simulated_list": round(float(np.mean([k in sim for k in ks])), 3)}
    out = {"answers_outside_the_25": describe(answers), "same_formula_candidates_above_them_first20": describe(comp)}
    print(json.dumps(out, indent=1))
    (ROOT / "pipeline" / "results" / "glacier" / "competitors_class.json").write_text(json.dumps({"what": __doc__.split("\n")[0], **out}, indent=1) + "\n")

if __name__ == "__main__":
    main()
