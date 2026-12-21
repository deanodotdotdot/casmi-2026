"""Where the per-spectrum cosines differ from the tables' ranker_max (pc-votes): whole lists or scattered rows."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from rankers.pc_votes import votes as V  # noqa: E402


def main() -> None:
    from ranker.embed import PoolEmbeddings, structure_digest
    model = V.load_model()
    pa_emb = PoolEmbeddings.read(V.POOL_A, structure_digest(model))
    bkeys = pq.read_table(V.OUT / "tier_b_embeddings_keys.parquet").column("molecule_key").to_pylist()
    bvec = np.load(V.OUT / "tier_b_embeddings.npy")
    bindex = {k: i for i, k in enumerate(bkeys)}
    rec = {}
    for name in ("t1_ordinary", "t2_ordinary"):
        tier = int(name[1])
        qv, _ = V.query_vectors(tier, model)
        df = V.table_rows(name, V.KEY + ["tier_b", "ranker_max", "ranker_min"])
        per_list, rows_bad = [], 0
        for (cond, mid), idx in df.groupby(["condition", "molecule_id"], sort=False, observed=True).indices.items():
            keys = df["candidate_key"].to_numpy()[idx]
            e = np.stack([np.asarray(pa_emb.vectors[pa_emb.index[k]], np.float32) if k in pa_emb.index else bvec[bindex[k]].astype(np.float32) for k in keys])
            s = qv[mid] @ e.T
            bad = np.abs(s.max(axis=0) - df["ranker_max"].to_numpy()[idx]) > 1e-5
            per_list.append((str(cond), mid, len(qv[mid]), float(bad.mean())))
            rows_bad += int(bad.sum())
        shares = np.array([p[3] for p in per_list])
        nsp = np.array([p[2] for p in per_list])
        rec[name] = {"lists": len(per_list), "lists_all_rows_bad": int((shares == 1).sum()), "lists_some_rows_bad": int(((shares > 0) & (shares < 1)).sum()),
                     "lists_clean": int((shares == 0).sum()), "rows_bad": rows_bad,
                     "bad_share_by_n_spectra": {str(n): float(shares[nsp == n].mean()) for n in sorted(set(nsp.tolist()))[:8]},
                     "molecules_all_bad": sorted({p[1] for p in per_list if p[3] == 1})[:20]}
        print(name, json.dumps(rec[name]), flush=True)
    (V.OUT / "diagnose.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
