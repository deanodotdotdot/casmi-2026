"""Which SMILES the archived ranker's fingerprints were computed from, against the SMILES the isomer index stores, and
what a difference does to the contrastive cosine.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/structure_form.py [--sample 20000] [--processes 8]

The forms (legacy-pipeline/ranker/train.py, negatives.py, embed.py; predict/ranker.py, merge.py):
  training positives    the cleaned table's `normalized_smiles` (clean/chem.py: largest fragment, stereo removed, RDKit's
                        canonical SMILES), the first row's per molecule_key (train.py, smiles_of.setdefault)
  training negatives    the legacy pool's tier-A `smiles` (negatives.load_pool; half of them library molecules)
  the archive's prediction  the pool's `smiles` again: tier A from the precomputed embeddings (embed.py), tier B
                        fingerprinted on the fly (predict/merge.py)
  this pipeline         the isomer index's `smiles` (pipeline/formula_to_isomer/README.md: the pool's own SMILES; the
                        isotope labels stripped from 122,573 rows; one entry kept per competition key within a formula)
The fingerprint has chirality off, so stereo marks change nothing; a tautomer, a charge form or an isotope label does.

Reads both dev tiers' candidates, the cleaned table, the legacy pool (by key, the rows sampled), the cosine caches
(cosine_cache.py: each molecule's query embeddings) and, through pipeline/isomer_rank/recall.py, the answers (tier 1
without its held-out slice). For every candidate whose key is a library key, the index's SMILES against the training
positives' form; for a sample of the other candidates, against the pool's row of the same key. Where the fingerprints
differ, both forms are embedded and scored against the molecule's own spectra (the stage's adduct-weighted cosine), for
the answer and for the other candidates apart. Writes pipeline/results/isomer_rank/structure_form.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import CLEANED_TABLE, RESULTS, recall  # noqa: E402
from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, Ranker, adduct_weights  # noqa: E402
from pipeline.isomer_rank.cosine_cache import Cache, cache_dir  # noqa: E402
from pipeline.isomer_rank.fingerprint import fingerprints  # noqa: E402

POOL = ROOT / "build" / "pool" / "pool.parquet"


def same_fp(a, b, i, j) -> bool:
    return bool(a.ok[i] and b.ok[j] and np.array_equal(a.idx[a.offsets[i]:a.offsets[i + 1]], b.idx[b.offsets[j]:b.offsets[j + 1]])
                and np.array_equal(a.cnt[a.offsets[i]:a.offsets[i + 1]], b.cnt[b.offsets[j]:b.offsets[j + 1]]))


def stats(x) -> dict:
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "mean_abs": round(float(np.abs(x).mean()), 4), "median": round(float(np.median(x)), 4),
            "p05": round(float(np.quantile(x, 0.05)), 4), "p95": round(float(np.quantile(x, 0.95)), 4), "max_abs": round(float(np.abs(x).max()), 4),
            "share_positive": round(float((x > 0).mean()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=int, default=20000, help="non-library candidates' keys compared with the pool")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    lib = pq.read_table(CLEANED_TABLE, columns=["molecule_key", "normalized_smiles"])
    first, forms = {}, {}
    for k, s in zip(lib.column("molecule_key").to_pylist(), lib.column("normalized_smiles").to_pylist()):
        first.setdefault(k, s)
        forms.setdefault(k, set()).add(s)
    out = {"what": "the archived ranker's structure forms against the isomer index's SMILES (structure_form.py)",
           "library": {"keys": len(first), "keys_with_several_normalized_smiles": sum(len(v) > 1 for v in forms.values())}}
    ranker = Ranker(threads=a.threads, log=lambda *x: None)
    rows_out = []
    rng = np.random.default_rng(0)
    for tier in (1, 2):
        cand = pq.read_table(recall.candidates_dir(tier) / "candidates.parquet", columns=["molecule_id", "key", "smiles", "in_library"])
        names = sorted(pq.read_table(recall.candidates_dir(tier) / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        mol = pc.index_in(cand.column("molecule_id"), value_set=pa.array(names, pa.string())).to_numpy().astype(np.int64)
        keys = np.asarray(cand.column("key").to_pylist(), object)
        smiles = np.asarray(cand.column("smiles").to_pylist(), object)
        in_lib = np.array([k in first for k in keys])
        ans = recall.answer_rows(tier)
        is_answer = np.zeros(len(keys), bool)
        is_answer[ans.answer_row[ans.answer_row >= 0].to_numpy()] = True
        cache = Cache(cache_dir(tier))
        qv = np.load(cache.path / "query_vectors.npy")
        spec_w = adduct_weights(cache.spectra.adduct.tolist(), ADDUCT_WEIGHTS)
        cosine = np.asarray(cache.cosine)
        # library keys: the index's SMILES against the training positives' form
        lr = np.flatnonzero(in_lib)
        uniq_rows = lr[np.unique(keys[lr], return_index=True)[1]]
        fa = fingerprints([smiles[r] for r in uniq_rows], a.processes)
        fb = fingerprints([first[keys[r]] for r in uniq_rows], a.processes)
        same_str = np.array([smiles[r] == first[keys[r]] for r in uniq_rows])
        same = np.array([same_fp(fa, fb, i, i) for i in range(len(uniq_rows))])
        diff_keys = set(keys[uniq_rows[~same]])
        t = {"candidate_rows_with_a_library_key": int(len(lr)), "distinct_library_keys": int(len(uniq_rows)),
             "same_smiles_as_the_training_positive": int(same_str.sum()), "same_fingerprint": int(same.sum()),
             "different_fingerprint": int((~same).sum()), "examples": [(keys[r], smiles[r], first[keys[r]]) for r in uniq_rows[~same][:8]]}
        # the cosine of both forms, on every candidate row of a key whose fingerprints differ
        dr = lr[np.isin(keys[lr], list(diff_keys))]
        if len(dr):
            ea = ranker.embed_dense(fingerprints([smiles[r] for r in dr], a.processes).dense())
            eb = ranker.embed_dense(fingerprints([first[keys[r]] for r in dr], a.processes).dense())
            ca, cb, rank_a, rank_b = [], [], [], []
            row_start = np.searchsorted(mol, np.arange(len(names) + 1))
            for i, r in enumerate(dr):
                m = mol[r]
                s = slice(cache.spectrum_start[m], cache.spectrum_start[m + 1])
                w = spec_w[s]
                ca.append(float((w @ (qv[s] @ ea[i])) / w.sum()))
                cb.append(float((w @ (qv[s] @ eb[i])) / w.sum()))
                others = cosine[row_start[m]:row_start[m + 1]]
                rank_a.append(int((others > ca[-1]).sum()) + 1)
                rank_b.append(int((others > cb[-1]).sum()) + 1)
            ca, cb, rank_a, rank_b = map(np.asarray, (ca, cb, rank_a, rank_b))
            check = np.abs(ca - cosine[dr]).max()
            for label, m_ in (("answers", is_answer[dr]), ("other_candidates", ~is_answer[dr])):
                t[f"cosine_training_form_minus_index_form_{label}"] = stats((cb - ca)[m_])
                t[f"rank_by_cosine_index_form_{label}"] = stats(rank_a[m_])
                t[f"rank_by_cosine_training_form_{label}"] = stats(rank_b[m_])
            t["index_form_cosine_equals_the_cache_within"] = float(check)
        # other candidates: the index's SMILES against the pool's row of the same key
        other = np.flatnonzero(~in_lib)
        pick = rng.choice(other, min(a.sample, len(other)), replace=False)
        pkeys = sorted(set(keys[pick]))
        pool = pq.read_table(POOL, columns=["molecule_key", "smiles", "tier"], filters=[("molecule_key", "in", pkeys)])
        pool_smiles = dict(zip(pool.column("molecule_key").to_pylist(), pool.column("smiles").to_pylist()))
        have = [r for r in pick if keys[r] in pool_smiles]
        fp_i = fingerprints([smiles[r] for r in have], a.processes)
        fp_p = fingerprints([pool_smiles[keys[r]] for r in have], a.processes)
        same_o = np.array([same_fp(fp_i, fp_p, i, i) for i in range(len(have))])
        t["other_candidates_sampled"] = int(len(pick))
        t["of_those_with_a_pool_row_of_the_same_key"] = int(len(have))
        t["same_smiles_as_the_pool"] = int(sum(smiles[r] == pool_smiles[keys[r]] for r in have))
        t["same_fingerprint_as_the_pool"] = int(same_o.sum())
        t["different_fingerprint_examples"] = [(keys[r], smiles[r], pool_smiles[keys[r]]) for r, s_ in zip(have, same_o) if not s_][:8]
        out[f"tier{tier}"] = t
        print(f"tier {tier}: {json.dumps({k: v for k, v in t.items() if 'examples' not in k})} ({time.time() - t0:.0f} s)", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "structure_form.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
