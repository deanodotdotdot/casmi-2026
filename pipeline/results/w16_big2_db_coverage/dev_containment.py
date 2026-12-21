"""Deliverable 2a: can real permitted structure databases rescue Class 3 answers?

Every boardsim_ac Class 3A / 3B target is a dev answer that IS an index key (it is removed only inside the simulator),
so "structures missing from index.arrow" can rescue none of them by construction (checked below: the intersection of
each source's missing keys with the dev answers). The useful question is the real one: hidden Class 3 molecules are
"not in PubChem"; how often does a dev answer that is NOT in PubChem appear in some other permitted database?

For every dev04 answer this script records: index membership, PubChem CID presence (index cid > 0), COCONUT and
reference-library flags, and membership in every audited source key set (keys_<source>.parquet from audit_ondisk.py
and audit_external.py). Answers are matched by their accepted competition keys and their plain IK14.

Usage: .venv/bin/python -I pipeline/results/w16_big2_db_coverage/dev_containment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import pandas as pd  # noqa: E402

LIB_SOURCES = {"combined_parquet", "extlib_gapfill_0iso", "massbank_2026_03", "mona_natural_products",
               "gnps_small_libraries"}  # spectral libraries: the dev answers' own spectra come from these


def main() -> None:
    tg = C.load_dev_targets()
    ks = C.KeySet()
    keys = [list(set(a) | {m, p}) for a, m, p in zip(tg["accepted_keys"], tg["metric_key"], tg["plain_ik14"])]
    def any_flag(name: str | None) -> list[bool]:
        out = []
        for kk in keys:
            v = ks.contains(kk) if name is None else ks.flag(kk, name)
            out.append(bool(v.any()))
        return out
    tg["in_index"] = any_flag(None)
    tg["in_pubchem"] = any_flag("pubchem")
    tg["in_coconut_idx"] = any_flag("coconut")
    tg["in_library_idx"] = any_flag("library")
    tg["in_tierA"] = any_flag("biological")
    srcs = sorted(p.stem[5:] for p in C.WORK.glob("keys_*.parquet"))
    for s in srcs:
        kd = pd.read_parquet(C.WORK / f"keys_{s}.parquet")
        kset = set(kd["key"])
        miss = set(kd.loc[~kd["in_index"], "key"])
        tg[f"src_{s}"] = [bool(set(kk) & kset) for kk in keys]
        tg[f"srcmissing_{s}"] = [bool(set(kk) & miss) for kk in keys]
    rows = {}
    for coh in C.COHORTS:
        sub = tg[tg[coh]]
        nonpub = sub[~sub["in_pubchem"]]
        r = {"n": int(len(sub)), "in_index": int(sub["in_index"].sum()), "in_pubchem": int(sub["in_pubchem"].sum()),
             "not_in_pubchem": int(len(nonpub)),
             "not_in_pubchem_in_coconut": int(nonpub["in_coconut_idx"].sum()),
             "not_in_pubchem_library_only": int((nonpub["in_library_idx"] & ~nonpub["in_coconut_idx"]).sum()),
             "answers_in_some_source_missing_from_index": int(sum(tg.loc[sub.index, f"srcmissing_{s}"].sum() for s in srcs)),
             "not_in_pubchem_by_source": {}, "not_in_pubchem_in_any_non_library_non_coconut_source": 0}
        nonlib = [s for s in srcs if s not in LIB_SOURCES and not s.startswith("coconut")]
        for s in srcs:
            r["not_in_pubchem_by_source"][s] = int(nonpub[f"src_{s}"].sum())
        if len(nonpub) and nonlib:
            anyx = nonpub[[f"src_{s}" for s in nonlib]].any(axis=1)
            r["not_in_pubchem_in_any_non_library_non_coconut_source"] = int(anyx.sum())
            r["not_in_pubchem_not_coconut_in_any_non_library_source"] = int((anyx & ~nonpub["in_coconut_idx"]).sum())
        rows[coh] = r
    # which non-PubChem answers are not in COCONUT and what sources hold them (detail for the README)
    det = tg[(tg["np_0_4"] | tg["boardsim_dev_2_3"]) & ~tg["in_pubchem"]]
    det_cols = ["molecule_id", "dataset", "stratum_source", "metric_key", "in_coconut_idx", "in_library_idx"] + \
        [f"src_{s}" for s in srcs]
    det[det_cols].to_csv(C.RES_DIR / "dev_answers_not_in_pubchem.csv", index=False)
    C.write_json(C.RES_DIR / "dev_containment.json", {"sources": srcs, "library_sources": sorted(LIB_SOURCES),
                                                       "cohorts": rows})
    for k, v in rows.items():
        C.log(f"{k}: {v}")


if __name__ == "__main__":
    main()
