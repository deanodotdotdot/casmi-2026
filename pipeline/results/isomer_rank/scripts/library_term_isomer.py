"""Is the wrong promoted candidate a close isomer of the answer? Tanimoto (Morgan radius 2, 2048 bits) between the
first wrong promoted candidate (no reference condition) and the answer, development folds."""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import library_term as L
from library_term_variants import DEV, dev_mask
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
from pipeline.evaluation import catalog
out = {}
for ds, which in DEV.items():
    tb = L.table(ds); pm = tb["molecules"]; dev = dev_mask(pm, which)
    t = tb["noref"]; t = t[dev[t.m.to_numpy()]]
    P = t[(t.lib_mean.fillna(-1) >= 0.7) & ~t.answer].sort_values(["m", "lib_mean"], ascending=[True, False]).groupby("m").head(1)
    c = pq.read_table(L.RUNS / ds / L.VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "smiles", "formula_key"]).to_pandas()
    c = c.drop_duplicates(["molecule_id", "key"])
    P = P.merge(c, on=["molecule_id", "key"], how="left")
    a = catalog.answers(ds).drop_duplicates("case_id").set_index("case_id")
    sims, same_formula = [], []
    for r in P.itertuples():
        m1, m2 = Chem.MolFromSmiles(r.smiles), Chem.MolFromSmiles(a.loc[r.molecule_id, "answer_smiles"])
        if m1 is None or m2 is None: continue
        sims.append(DataStructs.TanimotoSimilarity(gen.GetFingerprint(m1), gen.GetFingerprint(m2)))
    sims = np.array(sims)
    out[ds] = {"molecules_with_a_wrong_promotion": int(len(P)), "tanimoto_quantiles_10_25_50_75_90": [round(float(x), 3) for x in np.quantile(sims, [.1, .25, .5, .75, .9])],
               "share_tanimoto_ge_0.5": round(float((sims >= 0.5).mean()), 3), "share_tanimoto_ge_0.7": round(float((sims >= 0.7).mean()), 3),
               "same_formula_as_answer": round(float((P.formula_rank == t[t.answer].groupby("m").formula_rank.min().reindex(P.m).to_numpy()).mean()), 3)}
    print(ds, out[ds], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
