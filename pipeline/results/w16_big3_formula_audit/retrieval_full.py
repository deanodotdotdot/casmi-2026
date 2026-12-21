"""Expand the shared, protected-clean spectral retriever to all 3,370 dev queries.

The exact retriever source is pinned in Git and extracted into this experiment's
ignored artifacts directory. The shared parent pool is read-only. All outputs
and Python caches stay in this experiment's directory.
"""
from __future__ import annotations

import json
from pathlib import Path
import resource
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from pipeline.results.w16_big3_formula_audit import audit as A
import pipeline
import pandas as pd

SOURCE_COMMIT="b240cc36"
POOL=Path("/home/dean/mass-spec-4-045659-w16-big1-neural-editor/build/w16_big1_neural_editor/parent_pool")


def main():
    code=A.ART/"retriever_code/pipeline/neural_editor"
    code.mkdir(parents=True,exist_ok=True)
    sources=[]
    for name in ("common","pool","spectra","parent_retrieval"):
        rel=f"pipeline/neural_editor/{name}.py"
        content=subprocess.check_output(["git","--no-optional-locks","show",f"{SOURCE_COMMIT}:{rel}"],cwd=ROOT)
        p=code/(name+".py")
        p.write_bytes(content)
        sources.append(dict(path=rel,sha256=A.digest(p)))
    pipeline.__path__.append(str(code.parent))
    from pipeline.neural_editor import common as C
    from pipeline.neural_editor import parent_retrieval as PR
    from pipeline.neural_editor.pool import ParentPool
    from pipeline.evaluation import boardsim_ac_data as BAD
    meta,spectra=A.load_metadata()
    cl={(r["dataset"],r["molecule_id"]):r for r in json.loads((A.HERE/"cluster_assignments.json").read_text())}
    manifest=A.read(A.INPUTS/"eval_boardsim_ac/timstof_np_expanded.parquet",filters=[("is_dev04","==",True),("fold","in",A.FOLDS)])
    dev=BAD.filter_manifest_by_split(manifest,split="dev_2_3")
    dev=dev[dev.in_primary_pool]
    board=set(zip(dev.dataset,dev.molecule_id))
    q=meta.copy()
    assert q.molecule_id.is_unique
    q["truth_ik14"]=q.truth_keys.map(lambda x:sorted({k[:14] for k in x}))
    q["truth_smiles"]=q.primary_smiles
    q["cluster_id"]=[cl[(r.dataset,r.molecule_id)]["cluster_id"] for r in q.itertuples()]
    q["in_dev_2_3"]=[(r.dataset,r.molecule_id) in board for r in q.itertuples()]
    q["in_enveda_tims_0_4"]=q.dataset.isin(A.DATASETS[:2])
    def load_spectra(ds,ids):
        assert ds in A.DATASETS
        return pd.DataFrame([{**s,"dataset":ds} for mid in ids for s in spectra[(ds,str(mid))]])
    def load_shortlist(queries):
        ids=queries.molecule_id.astype(str).tolist()
        b=A.read(A.INPUTS/"dev04_cube/base_candidates.parquet",
            columns=["dataset","molecule_id","key"],filters=[("molecule_id","in",ids),("in_shortlist","==",True)])
        return {str(mid):set(g["key"].astype(str).str[:14]) for mid,g in b.groupby("molecule_id",sort=False)}
    C.load_query_set=lambda:q
    C.load_query_spectra=load_spectra
    C.load_shortlist_keys=load_shortlist
    PR.ParentPool=lambda:ParentPool(pool_dir=POOL)
    PR._ROOT=ROOT
    PR.RES_DIR=A.ART/"retrieval_full"
    PR.REGIMES=("tier3b",)
    PR.RANKINGS=("hybrid",)
    PR.TOP_OUT=25
    PR.summarize=lambda met:{"queries":len(met),"method":"same hybrid prefilter+modcos; only strict tier3b top25 retained"}
    PR.run(out_dir=PR.RES_DIR,write_results=False,log=A.log)
    out=PR.RES_DIR/"parent_topk.parquet"
    (A.HERE/"retrieval_full.record.json").write_text(json.dumps(dict(source_commit=SOURCE_COMMIT,sources=sources,
        parent_pool=str(POOL),query_n=len(q),reads=A.READS,output=str(out),sha256=A.digest(out),
        maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,threads=1,processes=1,gpu_cu=0.),indent=2)+"\n")


if __name__=="__main__":
    main()
