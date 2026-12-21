"""Rebuild the Cond-A T07/T08/T27 noref ranking with dev-only input predicates.

This is the in-database baseline used by w14_full's cube evaluation. It omits
Reach insertions; no full-stack improvement is inferred from this diagnostic.
"""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN, library_match as LM
from pipeline.isomer_rank import score as rank_score
from pipeline.results.w14_t33_fast_bundle import t33_cube_hook as T33
from pipeline.results.w15_ma0b_hygiene.common import (
    INPUTS, WORK, FOLDS, dev_molecules, dev_base, dev_spectra, evaluation_entry, write_json, sha256,
)


def rank_baseline():
    m = dev_molecules()
    m = m[m.dataset.isin(["enveda_natural_products", "public_natural_products"])].copy()
    ids = m.molecule_id.astype(str).tolist()
    base = dev_base(m)
    cdir = INPUTS / "dev04_cube"
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    chans = {n: pq.read_table(cdir/"channels"/f"{n}.parquet",
                             filters=[("molecule_id", "in", ids)], use_threads=False).to_pandas()
             for n in J.needed_channels_for_spec(spec)}
    raw = pq.read_table(T33.T07_SCORES_PQ, filters=[("molecule_id", "in", ids)],
                        columns=["dataset","molecule_id","key","orig_row","h2","h1_bce"], use_threads=False).to_pandas()
    raw_cache = {str(ds): {(str(r.molecule_id),str(r.key),int(r.orig_row)):(float(r.h2),float(r.h1_bce))
                           for r in grp.itertuples()} for ds,grp in raw.groupby("dataset",sort=False)}
    flags = pq.read_table(T33.FLAGS_PQ, filters=[("key","in",base.key.astype(str).unique().tolist())],
                          use_threads=False).to_pandas()
    ann = np.zeros(len(flags), bool)
    for c in rank_score.ANNOTATION_FLAGS:
        if c in flags:
            ann |= flags[c].fillna(False).to_numpy(bool)
    ann_keys = set(flags.loc[ann,"key"].astype(str))
    spectra = {}
    batch_maps = {}
    for ds in sorted(m.dataset.unique()):
        ds_ids = m.loc[m.dataset==ds,"molecule_id"].astype(str).tolist()
        spectra[ds] = BDN.A.molecule_spectra(dev_spectra(ds, ds_ids))
        pop = pq.read_table(evaluation_entry(ds)["population"], columns=["case_id","source_studies"],
                             filters=[("fold","in",FOLDS),("case_id","in",ds_ids)], use_threads=False).to_pandas()
        batch_maps[ds] = dict(zip(pop.case_id.astype(str),pop.source_studies.fillna("unknown").astype(str)))

    def safe_hide(path, molecules, ref):
        h = pq.read_table(path,columns=["molecule_id","observation_key"],
                           filters=[("molecule_id","in",list(molecules))], use_threads=False).to_pandas()
        pos = {s:i for i,s in enumerate(molecules)}
        rows = ref.spectra_of_observation_keys(h.observation_key.tolist())
        codes = np.unique(h.molecule_id.map(pos).to_numpy(np.int64)[rows>=0]*ref.n+rows[rows>=0])
        return codes, {"rows":len(h),"pairs_hidden":len(codes)}

    # Seed caches locally to avoid historical helpers' unfiltered dev reads.
    with ExitStack() as stack:
        for obj,name,val in [(T33,"_RAW_CACHE",raw_cache),(T33,"_RAW_CACHE_PATH",T33.T07_SCORES_PQ),
                             (T33,"_ANN_KEYS_CACHE",ann_keys),(BDN,"_SPECTRA_CACHE",spectra),
                             (BDN,"_BATCH_MAP_CACHE",batch_maps),(LM,"read_hide",safe_hide)]:
            stack.enter_context(patch.object(obj,name,val))
        pm,tables = J.rank_arrangement_on_cube(m,base,chans,spec,tier="dev04",modes=("noref",),
                                              hook=T33.apply_t33_t07_t08_t27,cube_dir=cdir,keep=500)
    out = []
    for (ds,mode),(ranked,_) in tables.items():
        ranked = ranked.copy()
        ranked["dataset"] = ds
        out.append(ranked)
    result = pd.concat(out,ignore_index=True)
    WORK.mkdir(parents=True,exist_ok=True)
    path = WORK/"cond_a_baseline_ranked.parquet"
    pq.write_table(pa.Table.from_pandas(result,preserve_index=False),path)
    write_json(WORK/"baseline_provenance.json", {"baseline":"Cond-A T07/T08/T27, no Reach", "rows":len(result),
        "molecules":len(pm), "sha256":sha256(path), "T07_sha256":sha256(T33.T07_SCORES_PQ),
        "truth_source":"cube is_answer after fold allowlist; no external outcomes"})
    print("baseline rankings",len(result),flush=True)
    return result

if __name__ == "__main__":
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("baseline"):
        rank_baseline()
