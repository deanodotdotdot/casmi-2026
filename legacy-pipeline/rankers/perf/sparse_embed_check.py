"""The float-level option sparse_embed (rankers/perf/serve.py) against the dense tier-B embedding on pool rows: bit identity
after the float16 rounding and the largest differences (results/rankers/perf/sparse_embed_check.json).

  build/rankers/perf/venv/bin/python rankers/perf/sparse_embed_check.py
"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import json
import numpy as np, torch
torch.set_num_threads(4)
from pool.windows import read_windows
from ranker.model import PairModel
from ranker.structures import FingerprintSet
from ranker.embed import embed_structures
sys.argv = ["x"]
import rankers.perf.serve as SV
model, _ = PairModel.load(str(ROOT / "build/rankers/perf/data/ranker.pt"), "cpu")
t = read_windows(str(ROOT / "build/rankers/perf/data/pool.parquet"), np.array([350.15, 420.2, 512.3, 610.25]), 5.0, tiers="B")
keys, smiles = t.column("molecule_key").to_pylist()[:16384], t.column("smiles").to_pylist()[:16384]
fps = FingerprintSet.compute(keys, smiles, 1)
keys = fps.keys
class Fake: pass
f = Fake(); f.model = model
SV.apply_options(["sparse_embed"], print)
import predict.ranker as PR
t0 = time.time(); dense = embed_structures(model, fps, keys).astype(np.float16).astype(np.float32); td = time.time() - t0
t0 = time.time(); sp = PR.RankerScorer.embed_fingerprints(f, fps, keys); ts = time.time() - t0
same_rows = np.all(dense == sp, axis=1)
rec = {"rows": len(keys), "dense_s": round(td, 3), "sparse_s": round(ts, 3), "rows_bit_identical_after_fp16": round(float(same_rows.mean()), 4), "elements_identical": round(float((dense == sp).mean()), 5), "max_abs_diff": float(np.abs(dense - sp).max())}
print(f"rows {len(keys)}: dense {td:.2f} s, sparse {ts:.2f} s; rows bit-identical after fp16 {same_rows.mean():.4f}; elements identical {(dense == sp).mean():.5f}; max abs diff {np.abs(dense - sp).max():.2e}")
q = np.random.default_rng(0).normal(size=(3, dense.shape[1])).astype(np.float32); q /= np.linalg.norm(q, axis=1, keepdims=True)
rec["max_abs_score_diff_3_random_queries"] = float(np.abs(q @ dense.T - q @ sp.T).max())
print(json.dumps(rec, indent=1))
(ROOT / "results" / "rankers" / "perf" / "sparse_embed_check.json").write_text(json.dumps(rec, indent=1) + "\n")
