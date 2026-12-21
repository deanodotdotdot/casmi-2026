"""Union of in-scope (150-1200 Da) keys missing from index.arrow across every audited source, with the number of
distinct generic Murcko scaffolds, to test #11's "< 1,500 new skeletons" verdict. Writes missing_union.json and
build/w16_big2_db_coverage/missing_union_inscope_all.parquet.

Usage: .venv/bin/python -I pipeline/results/w16_big2_db_coverage/missing_union.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

RDLogger.DisableLog("rdApp.*")
NP = ["coconut_2026_10", "lotus_wikidata_2026_10_19", "isdb_lotus", "npatlas", "mibig_4_0"]
EXCLUDE_ALIAS = {"wikidata_no_pubchem_link"}  # subset of wikidata_all


def scaffold(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m)))
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    frames = []
    for p in sorted(C.WORK.glob("missing_*.parquet")):
        s = p.stem[8:]
        if s.startswith("union") or s in EXCLUDE_ALIAS:
            continue
        d = pd.read_parquet(p, columns=["key", "smiles", "band"])
        d = d[d["band"] == "missing_in_scope"]
        d["source"] = s
        frames.append(d)
    a = pd.concat(frames, ignore_index=True)
    per_src = a.groupby("source")["key"].nunique().to_dict()
    u = a.groupby("key").agg(smiles=("smiles", "first"), sources=("source", lambda x: ",".join(sorted(set(x))))).reset_index()
    u["np_source"] = u["sources"].map(lambda s: any(x in NP for x in s.split(",")))
    u["only_multiplex"] = u["sources"].eq("gnps_multiplex")
    u.to_parquet(C.WORK / "missing_union_inscope_all.parquet", index=False)
    np_u = u[u["np_source"]]
    np_sc = {scaffold(s) for s in np_u["smiles"]} - {None}
    out = {"in_scope_missing_keys_by_source": per_src, "union_all_sources": int(len(u)),
           "union_excluding_multiplex": int((~u["only_multiplex"]).sum()),
           "union_np_databases": int(len(np_u)), "np_databases": NP,
           "np_union_generic_murcko_scaffolds": len(np_sc),
           "note": "COCONUT's 242 in-scope misses are canonical-tautomer artefacts of large cyclic peptides "
                   "(imidic-acid tautomers and cationic resonance forms; none has its plain IK14 in the index either); see ondisk_audit.json"}
    C.write_json(C.RES_DIR / "missing_union.json", out)
    C.log(str(out))


if __name__ == "__main__":
    main()
