"""Count the GLACIER simulations each treatment of the PubChem-only share would need that no store or cache holds,
before any treatment is run (pipeline/docs/pubchem-only-share.md, "How they are run"; 17 November 2026).

For each dataset: the candidates the branch's reading handed to the ranking stage, the ranker's cosines from the cosine
cache, the shortlist's score at the treatment's share (the `ranker` set's a, lambda, b; score.terms, as the stage), the
first 100 per molecule (shortlist.rows; for "annotated first" every annotated candidate before every PubChem-only one,
then the score), the shortlisted rows of molecules with a comparable spectrum (as scorers.glacier_cosine), and their
SMILES looked up in the cache and the stores. No answer is read.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/pubchem_only_share_count.py TREE CACHE DATASET [DATASET ...] > out.json

TREE is the branch's tree of pipeline_readings.py (its candidates; the spectra of the tree it reused, main's
build/evaluation_runs), CACHE this checkout's GLACIER cache. The base's counts equal the structures its runs read.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import combiner, score, scorers, shortlist, simulated  # noqa: E402
from pipeline.isomer_rank import stage as ST  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.spectra import resolve  # noqa: E402

SET = "ranker-glacier-fragments-analogues"
TREATMENTS = {"base": (1 / 3, False), "share_0p15": (0.15, False), "share_0p05": (0.05, False), "annotated_first": (1 / 3, True)}
COSINES = INPUTS / "evaluation_cosines" / "sim67"  # the ranker's cosines of the candidates (cosine_cache.py)


def first_rows(mol, s, formula_rank, first, n=100):
    perm = np.lexsort((np.arange(len(mol)), np.asarray(formula_rank, np.int64), -s, ~first, mol))
    pm = mol[perm]
    starts = np.searchsorted(pm, pm)
    rank = np.arange(len(perm)) - starts
    return np.sort(perm[rank < n])


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    tree, cache = Path(sys.argv[1]), Path(sys.argv[2])
    out = {}
    union_missing = set()
    for ds in sys.argv[3:]:
        t0 = time.time()
        d = tree / ds / "up_to_3_spectra"
        cand = d / "formula_to_isomer"
        spectra = resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra")  # the spectra of the tree the reading reused (--reuse)
        molecules = sorted(pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        t = pq.read_table(cand / "candidates.parquet", columns=ST.CANDIDATE_COLUMNS)
        mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
        keys = t.column("key").combine_chunks().cast(pa.string())
        ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol * (int(ki.max()) + 1) + ki, return_index=True)
        rows = np.sort(first)
        mol = mol[rows]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in ST.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        del t
        cfg = combiner.configure(SET, molecules, score.Q, log=lambda *a: None)
        cos, without, _ = scorers.ranker_cosine(cfg.ranker, cand, spectra, molecules, mol, rows, ki[rows], None, COSINES / ds, None, None, lambda *a: None)
        assert not without.any()
        ann = score.annotated(col)
        sw = cfg.shortlist_weights
        qspec, _ = simulated.query_spectra(spectra, molecules)
        has = np.zeros(len(molecules), bool)
        has[list(qspec)] = True
        res = {"molecules": len(molecules), "candidates": int(len(mol)), "molecules_with_a_comparable_spectrum": int(has.sum())}
        shorts = {}
        for name, (q, af) in TREATMENTS.items():
            s1 = score.terms(ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"], sw["a"], sw["lambda"], q, len(molecules), cosine=cos, b=sw["b"],
                             n_taxa=col["n_taxa"])["score"]
            short = first_rows(mol, s1, col["formula_rank"], ann if af else np.zeros(len(mol), bool), cfg.shortlist)
            if not af:
                assert np.array_equal(short, shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist))
            shorts[name] = short
        need_all = {}
        for name, short in shorts.items():
            sel = short[has[mol[short]]]
            sm = ST.smiles_of(cand / "candidates.parquet", rows[sel])
            need_all[name] = set(sm)
        everything = set().union(*need_all.values())
        stores = simulated.default_stores()
        held = simulated.store_lookup([cache] + stores, everything, glacier_sha256=cfg.glacier["glacier_sha256"])
        base_short = set(shorts["base"].tolist())
        for name, short in shorts.items():
            need = need_all[name]
            missing = need - set(held)
            union_missing |= {(x) for x in missing}
            res[name] = {"shortlisted": int(len(short)), "changed_from_base": int(len(set(short.tolist()) - base_short)),
                         "annotated_shortlisted": int(ann[short].sum()), "structures": len(need), "missing": len(missing)}
        res["missing_any_treatment"] = len(everything - set(held))
        res["seconds"] = round(time.time() - t0, 1)
        out[ds] = res
        print(json.dumps({ds: res}), file=sys.stderr, flush=True)
    out["missing_union_all_datasets"] = len(union_missing)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
