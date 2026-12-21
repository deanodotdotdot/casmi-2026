"""Measured, predicate-checked reads for MA-0B, including pandas file handles.

Protected query tables must use positive fold or precomputed dev-ID predicates.
The allowlists themselves are read with fold predicates. This is a read receipt,
not an assertion inferred from the absence of an exception in a summary.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.results.w15_ma0b_hygiene import common
from pipeline.results.w15_ma0b_hygiene.common import INPUTS,RES,FOLDS,DATASETS,write_json


def source_name(source):
    value=source if isinstance(source,(str,bytes,Path)) else getattr(source,"name",None)
    if not isinstance(value,(str,bytes,Path)):
        raise PermissionError("Parquet source has no auditable file name")
    return Path(os.path.abspath(os.fsdecode(value)))


def clauses(filters):
    if not isinstance(filters,(list,tuple)) or not filters:
        return []
    return [list(filters)] if isinstance(filters[0],tuple) else list(filters)


def positive_values(clause,column):
    found=[]
    for key,op,value in clause:
        if key==column and op in ("in","==","="):
            vals=list(value) if op=="in" else [value]
            if vals:
                found.extend(vals)
    return found


class ReadGuard:
    def __init__(self,name,*,bootstrap=True):
        self.name=name
        self.bootstrap=bootstrap
        self.original=pq.read_table
        self.records=[]
        self.denied=[]
        self.ids=set()
        self.ds_ids={}
        self.pop_ids={}
        self.candidate_keys=set()
        self.active=False
        self.external_rows=0
        self.sealed_rows=0
        self.stack=ExitStack()

    def reject(self,path,reason):
        self.denied.append({"path":str(path),"reason":reason})
        raise PermissionError(f"MA-0B read guard: {reason}: {path}")

    def path(self,source):
        p=source_name(source)
        text=str(p).lower()
        # Name the denial list explicitly so static preflight recognizes its purpose.
        casmi_locked_prefixes=(str(INPUTS/"evaluation/casmi").lower(),str(INPUTS/"casmi_reach_v2_cache").lower())
        if "sealed_1_3" in text or text.startswith(casmi_locked_prefixes):
            self.reject(p,"locked path")
        return p

    def protected(self,p):
        try:
            rel=p.relative_to(INPUTS).parts
        except ValueError:
            return False
        return bool(rel and rel[0] in ("dev04_cube","evaluation","evaluation_runs","eval_boardsim_ac","w14_t07_w13c1_bugfixes"))

    def validate(self,source,filters):
        p=self.path(source)
        if not self.protected(p):
            return p
        cs=clauses(filters)
        if not cs:
            self.reject(p,"missing positive predicate")
        for c in cs:
            folds=positive_values(c,"fold")
            dev=positive_values(c,"is_dev04")
            mids=positive_values(c,"molecule_id")
            cases=positive_values(c,"case_id")
            keys=positive_values(c,"key")
            split=positive_values(c,"board_split")
            if p==INPUTS/"dev04_cube/molecules.parquet":
                ok=bool(folds and set(map(str,folds))<=set(FOLDS) and dev and set(dev)=={True})
            elif p.name=="population.parquet":
                ok=bool(folds and set(map(str,folds))<=set(FOLDS))
            elif p.name=="candidate_index_flags.parquet":
                ok=bool(keys and set(map(str,keys))<=self.candidate_keys)
            elif "eval_boardsim_ac" in p.parts:
                ok=bool(split and set(split)=={"dev_2_3"})
            elif p.name=="answers.parquet":
                ds=next((x for x in DATASETS if x in p.parts),None)
                ok=bool(cases and set(map(str,cases))<=self.pop_ids.get(ds,set()))
            else:
                allowed=self.ids
                ds=next((x for x in DATASETS if x in p.parts),None)
                if ds:
                    allowed=self.ds_ids.get(ds,set())|self.pop_ids.get(ds,set())
                ok=bool(mids and set(map(str,mids))<=allowed)
            if not ok:
                self.reject(p,"predicate is outside the permitted dev allowlist")
        return p

    def record(self,p,filters,table,*,file_handle=False,bootstrap=False):
        if "fold" in table.column_names:
            vals=set(map(str,table["fold"].to_pylist()))
            if not vals<=set(FOLDS):
                self.external_rows+=sum(str(v) not in FOLDS for v in table["fold"].to_pylist())
                self.reject(p,"non-dev fold materialized")
        if "is_dev04" in table.column_names and not all(table["is_dev04"].to_pylist()):
            self.external_rows+=sum(not v for v in table["is_dev04"].to_pylist())
            self.reject(p,"is_dev04 false materialized")
        if "board_split" in table.column_names and not set(table["board_split"].to_pylist())<={"dev_2_3"}:
            self.sealed_rows+=sum(v!="dev_2_3" for v in table["board_split"].to_pylist())
            self.reject(p,"non-dev board split materialized")
        self.records.append({"path":str(p),"filters":filters,"rows":table.num_rows,
                             "file_handle_name_checked":file_handle,"allowlist_bootstrap":bootstrap,
                             "observed_folds":sorted(set(map(str,table["fold"].to_pylist()))) if "fold" in table.column_names else None})

    def read_table(self,source,*args,**kwargs):
        filters=kwargs.get("filters")
        p=self.validate(source,filters)
        table=self.original(source,*args,**kwargs)
        if self.protected(p):
            self.record(p,filters,table,file_handle=not isinstance(source,(str,bytes,Path)))
        return table

    def load_allowlists(self):
        p=INPUTS/"dev04_cube/molecules.parquet"
        filt=[("is_dev04","==",True),("fold","in",FOLDS)]
        t=self.original(p,columns=["dataset","molecule_id","fold","is_dev04"],filters=filt,use_threads=False)
        self.record(p,filt,t,bootstrap=True)
        for row in t.to_pylist():
            self.ds_ids.setdefault(str(row["dataset"]),set()).add(str(row["molecule_id"]))
        self.ids=set().union(*self.ds_ids.values())
        index=json.loads((INPUTS/"evaluation/index.json").read_text())
        for ds in DATASETS:
            p=Path(index["datasets"][ds]["population"])
            filt=[("fold","in",FOLDS)]
            self.path(p)
            t=self.original(p,columns=["case_id","fold"],filters=filt,use_threads=False)
            self.record(p,filt,t,bootstrap=True)
            self.pop_ids[ds]=set(map(str,t["case_id"].to_pylist()))
        p=INPUTS/"dev04_cube/base_candidates.parquet"
        filt=[[("dataset","==",ds),("molecule_id","in",sorted(ids))] for ds,ids in self.ds_ids.items()]
        t=self.original(p,columns=["key"],filters=filt,use_threads=False)
        self.record(p,filt,t,bootstrap=True)
        self.candidate_keys=set(map(str,t["key"].to_pylist()))

    def __enter__(self):
        old_cpu,old_io=pa.cpu_count(),pa.io_thread_count()
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        self.stack.callback(pa.set_cpu_count,old_cpu)
        self.stack.callback(pa.set_io_thread_count,old_io)
        if self.bootstrap:
            self.load_allowlists()
        original_pd=pd.read_parquet
        original_schema=pq.read_schema
        guard=self
        def pandas_read(source,*args,**kwargs):
            p=self.validate(source,kwargs.get("filters"))
            if self.protected(p) and kwargs.get("engine") not in (None,"auto","pyarrow"):
                self.reject(p,"protected pandas reads require the measured PyArrow engine")
            return original_pd(source,*args,**kwargs)
        def schema_read(source,*args,**kwargs):
            self.path(source)  # metadata only, still refuses locked paths
            return original_schema(source,*args,**kwargs)
        self.stack.enter_context(patch.object(common,"LOCK_PROVIDER",self.measured_flags))
        self.stack.enter_context(patch.object(pq,"read_table",self.read_table))
        self.stack.enter_context(patch.object(pd,"read_parquet",pandas_read))
        self.stack.enter_context(patch.object(pq,"read_schema",schema_read))
        self.active=True
        def audit_hook(event,args):
            if guard.active and event=="open" and isinstance(args[0],(str,bytes,Path)):
                guard.path(args[0])  # stops pandas opening a locked filename first
        sys.addaudithook(audit_hook)
        return self

    def measured_flags(self):
        return {"casmi_files_read":sum(str(INPUTS/"evaluation/casmi").lower() in r["path"].lower() for r in self.records),
                "sealed_1_3_read":self.sealed_rows>0 or any("sealed_1_3" in r["path"].lower() for r in self.records),
                "external_check_read":self.external_rows>0}

    def __exit__(self,exc_type,exc_value,tb):
        self.active=False
        self.stack.close()
        # Every recorded payload was validated before reading; bad folds raise.
        measured=self.measured_flags()
        write_json(RES/(self.name+".read_receipt.json"),{"schema_version":"ma0b_reads/v1",
            "completed":exc_type is None,"reads":self.records,"denied_attempts":self.denied,
            "measured_lock_flags":measured,"proof":"positive fold and dev-ID predicates validated before payload read; returned fold columns checked; file-handle .name supported"},lock_flags=measured)
