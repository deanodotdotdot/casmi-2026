"""Build a reversible sampler mask; never alter or certify the leaking source packs.

Identity components join all three key representations. Any banned component is
excluded in full. One representative per remaining component prevents tautomer
aliases from being simultaneous positives/negatives. Existing query rows take
priority over negative-only rows; retained SMILES and stereo are unchanged.
"""
from __future__ import annotations

from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.evaluation.identity import UnionFind
from pipeline.results.w15_ma0b_hygiene.common import INPUTS,RES,WORK,sha256,write_json

KEYS=("ik14","rdkit_standardized","competition_tautomer")


def make_allowlist(frame,query_ids,banned):
    frame=frame.copy()
    uf=UnionFind()
    for row in frame[list(KEYS)].itertuples(index=False,name=None):
        first=row[0]
        for k in row[1:]:
            if isinstance(k,str) and k and k!=first:
                uf.union(first,k)
    groups=[uf.find(k) for k in frame.ik14]
    banned_groups={uf.find(k) for k in banned if k in uf.parent}
    failure_groups={g for g,f in zip(groups,frame.failed) if f}
    frame["identity_group"]=groups
    frame["direct_banned_key_hit"]=np.logical_or.reduce([frame[k].isin(banned).to_numpy() for k in KEYS])
    frame["query_priority"]=~frame.mol_idx.isin(query_ids)
    frame["exclusion_reason"]="keep"
    frame.loc[frame.identity_group.isin(banned_groups),"exclusion_reason"]="banned_identity_group"
    frame.loc[frame.identity_group.isin(failure_groups),"exclusion_reason"]="identity_failure_group"
    candidates=frame.loc[frame.exclusion_reason=="keep"].sort_values(["query_priority","mol_idx"])
    representatives=set(candidates.drop_duplicates("identity_group").mol_idx)
    frame.loc[(frame.exclusion_reason=="keep") & ~frame.mol_idx.isin(representatives),"exclusion_reason"]="duplicate_identity_group"
    frame["allowed"]=frame.exclusion_reason=="keep"
    assert frame.loc[frame.allowed,"identity_group"].is_unique
    assert not any(frame.loc[frame.allowed,k].isin(banned).any() for k in KEYS)
    return frame


def run():
    raw=json.loads((RES/"leakage_3key_manifest.json").read_text())
    artifact=raw["identity_artifacts"][0]
    assert sha256(artifact["path"])==artifact["sha256"]
    frame=pq.read_table(artifact["path"],use_threads=False).to_pandas()
    mols=pq.read_table(INPUTS/"w13_unified_timstof_pack/molecules.parquet",columns=["mol_idx","is_hard_neg_only"],use_threads=False).to_pandas()
    banned=set((WORK/"banned_keys.txt").read_text().splitlines())
    assert sha256(WORK/"banned_keys.txt")==raw["banned_keys_sha256"]
    allowed=make_allowlist(frame,set(mols.loc[~mols.is_hard_neg_only,"mol_idx"]),banned)
    path=WORK/"sampler_allowlist.parquet"
    pq.write_table(pa.Table.from_pandas(allowed,preserve_index=False),path)
    bad=allowed[allowed.exclusion_reason=="banned_identity_group"]
    report={"schema_version":"ma0b_sampler_allowlist/v1","RAW_PACK_LEAKAGE_GATE":raw["LEAKAGE_GATE"],
        "CLEAN_ALLOWLIST_GATE":"PASS","raw_molecules":len(allowed),"allowed_molecules":int(allowed.allowed.sum()),
        "exclusion_counts":{str(k):int(v) for k,v in allowed.exclusion_reason.value_counts().items() if k!="keep"},
        "direct_banned_key_hit_molecules":int(allowed.direct_banned_key_hit.sum()),
        "banned_group_molecules":[{"mol_idx":int(r.mol_idx),"ik14":r.ik14,"standardized":r.rdkit_standardized,
            "competition_tautomer":r.competition_tautomer,"identity_group":r.identity_group,
            "direct_hit":bool(r.direct_banned_key_hit)} for r in bad.itertuples()],
        "retained_overlap_counts":{k:0 for k in KEYS},"source_files_modified":False,
        "identity_artifact_sha256":artifact["sha256"],"banned_keys_sha256":raw["banned_keys_sha256"],
        "allowlist_artifact":{"path":str(path),"bytes":path.stat().st_size,"sha256":sha256(path)},
        "representative_policy":"one per connected three-key identity component; query rows before negative-only rows, then mol_idx ascending"}
    write_json(RES/"sampler_allowlist_manifest.json",report)
    print(report["allowed_molecules"],report["exclusion_counts"],flush=True)

if __name__=="__main__":
    from pipeline.results.w15_ma0b_hygiene.read_guard import ReadGuard
    with ReadGuard("build_sampler_allowlist"):
        run()
