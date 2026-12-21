"""Experiment 2's two reference novelty panels, frozen (results/evaluation/class3-radius/exp2/panels/), and the multiplex
structures they exclude.

  R1, naturally absent   library molecules (metric keys of combined.parquet) whose tier-A pool row has no PubChem CID
                         (cid -1) and is not in COCONUT; exact mass in the test's range (157 to 1,159 Da); at least one
                         spectrum with one of the test's ten adducts (clean.adducts.TEST_ADDUCTS); NP-like (RDKit
                         NP-likeness > 0, predict.scorers.poolprior.structure_features); neither a multiplex-program
                         product (its key among the structures of data/gnps_multiplex, by metric key or InChIKey first
                         block) nor an enveda-180 compound (any library row with ingest_lib enveda-180)
  R2, recently published library molecules whose PubChem CID is above CUTOFF (165,000,000: the brief's approximation of
                         the CID at 1 January 2024; not dated here), not in COCONUT, NP-like, in the test's range, neither
                         multiplex nor enveda-180 (the same exclusions as R1, so that the two differ only by how the
                         novelty arose)

Both leave out the benchmark tiers' molecules (tier 1, its final slice included, and tier 2), so that the references are
independent of experiment 1's observations. Each molecule is assigned to `dev` or `confirmation` by the first byte
of sha256("c3-radius-exp2:" + key) (even: dev); only `dev` is read in this session. Exposure is recorded per molecule:
in tier 1 or 2, in benchmark/frozen/exclude_keys.txt or exclude_alias_keys.txt (excluded from representation training),
and otherwise "probably a training positive" of the contrastive ranker (any library molecule outside the exclusions).
Nothing here reads a method's output: the panels feed only the structural diagnostics (novelty.py).

  .venv/bin/python -I benchmark/class3_radius/panels.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD, RESULTS, ROOT, inp  # noqa: E402

MASS_LO, MASS_HI = 157.0, 1159.0
CUTOFF = 165_000_000
SPLIT_SALT = "c3-radius-exp2:"
PANELS = RESULTS / "exp2" / "panels"
MULTIPLEX_FILES = [f"data/gnps_multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-FILTERED-PARTITION-{i}.mgf" for i in (1, 2, 3, 4)]


def split_of(key: str) -> str:
    return "dev" if hashlib.sha256((SPLIT_SALT + key).encode()).digest()[0] % 2 == 0 else "confirmation"


def _structure_rows(smiles: list[str]) -> list[tuple]:
    from benchmark.class3_radius.core import fingerprint, generic_scaffold
    from benchmark.scorer import key_and_composition
    from predict.class3.generate import inchikey14
    out = []
    for s in smiles:
        key, comp = key_and_composition(s)
        f = fingerprint(s)
        out.append((s, key, inchikey14(s), f.tobytes() if f is not None else None, generic_scaffold(s)))
    return out


def multiplex_structures(processes: int, log=print) -> pd.DataFrame:
    """The distinct structures of the multiplex MGFs (clean.readers, data only): smiles, metric key, InChIKey first block,
    fp (bytes), scaffold; cached in build/radius/multiplex.parquet."""
    path = BUILD / "multiplex.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from clean.readers import iter_mgf, mgf_fields, read_text
    t0 = time.time()
    smiles, n = set(), 0
    for f in MULTIPLEX_FILES:
        for meta, _ in iter_mgf(read_text(inp(f))):
            n += 1
            r = mgf_fields(meta)
            s = r.get("smiles")
            if not s and r.get("inchi"):
                from rdkit import Chem
                m = Chem.MolFromInchi(r["inchi"])
                s = Chem.MolToSmiles(m) if m is not None else None
            if s:
                smiles.add(s)
    smiles = sorted(smiles)
    log(f"multiplex: {n:,} spectra, {len(smiles):,} distinct structure strings ({time.time() - t0:.0f} s)")
    chunks = [smiles[i:i + 500] for i in range(0, len(smiles), 500)]
    with get_context("spawn").Pool(processes) as pool:
        rows = [r for part in pool.map(_structure_rows, chunks) for r in part]
    d = pd.DataFrame(rows, columns=["smiles", "metric_key", "ik14", "fp", "scaffold"])
    d.to_parquet(path, index=False)
    log(f"multiplex structures keyed ({time.time() - t0:.0f} s)")
    return d


def _np_scores(smiles: list[str]) -> list[float]:
    from predict.scorers.poolprior import structure_features
    return [float(structure_features(s)[0]) for s in smiles]


def library_flags(processes: int, multiplex: pd.DataFrame, log=print) -> pd.DataFrame:
    """Per library molecule: mass, cid, in_coconut, test adduct, enveda-180, multiplex, exposure, NP-likeness (for the
    candidates of either panel only)."""
    import pyarrow.parquet as pq
    from clean.adducts import TEST_ADDUCTS
    from rankers.realistic import final_slice_ids
    lib = pd.read_parquet(BUILD / "library.parquet", columns=["molecule_key", "smiles", "scaffold"])
    pa_ = pd.read_parquet(BUILD / "poolA.parquet", columns=["molecule_key", "exact_mass", "cid", "in_coconut"]).set_index("molecule_key")
    lib = lib.join(pa_, on="molecule_key")
    lib["no_pool_row"] = lib["cid"].isna()  # a library key without a tier-A row: no CID, not in COCONUT
    lib["cid"] = lib["cid"].fillna(-1).astype(np.int64)
    lib["in_coconut"] = lib["in_coconut"].fillna(False).astype(bool)
    c = pq.read_table(inp("build/clean/combined.parquet"), columns=["molecule_key", "ingest_lib", "adduct"]).to_pandas()
    lib["test_adduct"] = lib["molecule_key"].isin(set(c.loc[c["adduct"].isin(TEST_ADDUCTS), "molecule_key"]))
    lib["enveda180"] = lib["molecule_key"].isin(set(c.loc[c["ingest_lib"] == "enveda-180", "molecule_key"]))
    mk = set(multiplex["metric_key"].dropna()) | set(multiplex["ik14"].dropna())
    lib["multiplex"] = lib["molecule_key"].isin(mk)
    from benchmark.conditions import molecule_keys
    t1, t2 = molecule_keys(1), molecule_keys(2)
    a1 = pd.read_parquet(inp("build/benchmark/tier1_answers.parquet"), columns=["molecule_id", "molecule_key"])
    fs = set(a1.loc[a1["molecule_id"].astype(str).isin(final_slice_ids()), "molecule_key"])
    ex = set((ROOT / "benchmark" / "frozen" / "exclude_keys.txt").read_text().split())
    exa = set((ROOT / "benchmark" / "frozen" / "exclude_alias_keys.txt").read_text().split())
    lib["tier"] = np.where(lib["molecule_key"].isin(t1), "1", np.where(lib["molecule_key"].isin(t2), "2", ""))
    lib["final_slice"] = lib["molecule_key"].isin(fs)
    lib["exclude_keys"] = lib["molecule_key"].isin(ex)
    lib["exclude_alias_keys"] = lib["molecule_key"].isin(exa)
    in_range = lib["exact_mass"].between(MASS_LO, MASS_HI)
    r1 = (lib["cid"] == -1) & ~lib["in_coconut"] & in_range & lib["test_adduct"]
    r2 = (lib["cid"] > CUTOFF) & ~lib["in_coconut"] & in_range
    cand = (r1 | r2) & ~lib["multiplex"] & ~lib["enveda180"] & ~lib["final_slice"]
    smi = list(lib.loc[cand, "smiles"])
    chunks = [smi[i:i + 500] for i in range(0, len(smi), 500)]
    with get_context("spawn").Pool(processes) as pool:
        nps = [x for part in pool.map(_np_scores, chunks) for x in part]
    lib["np"] = np.nan
    lib.loc[cand, "np"] = nps
    lib["r1_base"] = r1
    lib["r2_base"] = r2
    log(f"library flags: R1 base {int(r1.sum()):,}, R2 base {int(r2.sum()):,}, scored for NP-likeness {len(smi):,}")
    return lib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    from rankers.common import git_commit, log
    PANELS.mkdir(parents=True, exist_ok=True)
    mx = multiplex_structures(args.processes, log)
    lib = library_flags(args.processes, mx, log)
    keep = ~lib["multiplex"] & ~lib["enveda180"] & ~lib["final_slice"] & (lib["tier"] == "") & (lib["np"] > 0)
    cols = ["molecule_key", "smiles", "exact_mass", "cid", "in_coconut", "np", "tier", "exclude_keys", "exclude_alias_keys"]
    rec = {"git_commit": git_commit(), "cutoff_cid": CUTOFF, "mass_range": [MASS_LO, MASS_HI], "split": f"sha256('{SPLIT_SALT}' + key)[0] even: dev",
           "multiplex": {"structures": int(len(mx)), "keyed": int(mx["metric_key"].notna().sum())},
           "funnel": {}}
    for name, base in (("R1", lib["r1_base"]), ("R2", lib["r2_base"])):
        sel = lib[base & keep].sort_values("molecule_key")[cols].copy()
        sel["exposure"] = np.where(sel["tier"] != "", "benchmark tier " + sel["tier"],
                                   np.where(sel["exclude_keys"] | sel["exclude_alias_keys"], "excluded from representation training",
                                            "probably a ranker training positive"))
        sel["split"] = [split_of(k) for k in sel["molecule_key"]]
        path = PANELS / f"{name}.csv"
        sel.to_csv(path, index=False, float_format="%.6g")
        rec["funnel"][name] = {"base": int(base.sum()), "not_multiplex": int((base & ~lib["multiplex"]).sum()),
                               "not_enveda180": int((base & ~lib["multiplex"] & ~lib["enveda180"]).sum()),
                               "not_final_slice": int((base & ~lib["multiplex"] & ~lib["enveda180"] & ~lib["final_slice"]).sum()),
                               "not_benchmark_tier": int((base & ~lib["multiplex"] & ~lib["enveda180"] & ~lib["final_slice"] & (lib["tier"] == "")).sum()),
                               "np_like": int(len(sel)), "dev": int((sel["split"] == "dev").sum()), "confirmation": int((sel["split"] == "confirmation").sum()),
                               "exposure": sel["exposure"].value_counts().to_dict(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "file": str(path.relative_to(ROOT))}
    (PANELS / "panels.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
