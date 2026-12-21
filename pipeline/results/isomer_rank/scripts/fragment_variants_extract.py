"""The tables of fragment_variants.py (17 November 2026): per dataset, the default set's (ranker-glacier-fragments-analogues,
library off) shortlisted rows and first-100 rows with every raw scorer value and the SMILES. The stage is run again on
the inputs of the reading in the branch pubchem-only-share (its candidates, spectra and cosine cache; GLACIER's
simulations read from the stores and caches, none appended to) with its combiner and order wrapped, so that every
scorer's raw value, the shortlist and the full rank are kept; the run's first 100 are checked against the reading's.
Read-only on every build/ but this checkout's.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants_extract.py DATASET [--subset IDS.txt] [--capture FILE]

--subset IDS.txt  only these molecules (a file of molecule ids): the stage runs on a copy of the candidates holding
                  them, and the cosine cache, aligned with every candidate, is read whole and cut to their rows. Used
                  for GNPS timsTOF stress (the never-seen molecules of folds 0 to 4; the whole set does not fit in 14 GB).
--capture FILE    a table of the same run written by the loss decomposition of 17 November 2026 (every candidate of
                  the dataset, or of a set of its molecules, with the same columns but the SMILES): read in place of a
                  run. The tables of Enveda natural products, Public natural products (the molecules the ranker never
                  saw) and CASMI 2022 transfer were made this way; the others by a run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MAIN = Path("/home/dean/mass-spec")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import combiner, score as S  # noqa: E402
from pipeline.isomer_rank import stage  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402

OUT = ROOT / "build" / "isomer_rank" / "fragment_variants"
BR = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
SET = "ranker-glacier-fragments-analogues"
STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV",
          MAIN / "build/glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), MAIN / "build/glacier/cache/MH_35eV"]

CAP: dict = {}
_combine, _order = combiner.combine, combiner.order


def combine(cfg, prior, scores, mol, without=None):
    cols, total = _combine(cfg, prior, scores, mol, without)
    CAP.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
    return cols, total


def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
    perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
    CAP.update(short=short, perm=perm, formula_rank=formula_rank)
    return perm, promoted


combiner.combine, combiner.order = combine, order


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def subset_dir(src: Path, ids: set, dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "record.json", dst / "record.json")
    for name in ("molecules.parquet", "formulas.parquet", "candidates.parquet"):
        f = pq.ParquetFile(src / name)
        if "molecule_id" not in f.schema_arrow.names:
            shutil.copy(src / name, dst / name)
            continue
        w = None
        for i in range(f.num_row_groups):
            t = f.read_row_group(i)
            t = t.filter(pc.is_in(t.column("molecule_id"), value_set=pa.array(sorted(ids), t.schema.field("molecule_id").type)))
            if w is None:
                w = pq.ParquetWriter(dst / name, t.schema, compression="zstd")
            if t.num_rows:
                w.write_table(t)
        w.close()
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--subset")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--capture")
    a = ap.parse_args()
    ds = a.dataset
    run = BR / ds / "up_to_3_spectra"
    old = run / f"isomer_rank_{SET.replace('-', '_')}_nolib"
    rec_old = json.loads((old / "record.json").read_text())
    cand_dir = run / "formula_to_isomer"
    t0 = time.time()
    captured = Path(a.capture) if a.capture else None
    if a.subset is None and captured is not None:
        t = pd.read_parquet(captured)
        c = pq.read_table(cand_dir / "candidates.parquet", columns=["molecule_id", "key", "smiles"])
        if c.num_rows != len(t):  # the capture kept a subset of molecules, rows in order
            c = c.filter(pc.is_in(c.column("molecule_id"), value_set=pa.array(sorted(t.molecule_id.unique()), c.schema.field("molecule_id").type)))
        assert c.num_rows == len(t) and (c.column("key").to_numpy(zero_copy_only=False) == t.key.to_numpy()).all()
        t["smiles"] = c.column("smiles").to_numpy(zero_copy_only=False)
    else:
        if a.subset:
            ids = set(Path(a.subset).read_text().split())
            cand_dir = subset_dir(cand_dir, ids, OUT / "subsets" / ds / "formula_to_isomer")
            print(f"[{ds}] subset of {len(ids)} molecules written ({time.time() - t0:.0f} s)", flush=True)
            # the cosine cache is aligned with the full candidate list: read it whole, keep the subset's rows
            from pipeline.isomer_rank import cosine_cache as CC
            full = pq.read_table(run / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id"]).column("molecule_id")
            sub_rows = np.flatnonzero(pc.is_in(full, value_set=pa.array(sorted(ids), full.type)).to_numpy(zero_copy_only=False))
            del full
            _comb = CC.Cache.combine
            CC.Cache.check = lambda self, *x, **k: None
            CC.Cache.combine = lambda self, *x, **k: _comb(self, *x, **k)[sub_rows]
        out = OUT / "runs" / ds
        stage.run(cand_dir, rec_old["input"]["spectra"], out, reference=None, hide=None, weights=SET, cosines=rec_old["input"]["cosines"],
                  threads=1, processes=a.processes, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                  simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, log=lambda s: print(f"[{ds}] {s}", flush=True))
        cols = ["molecule_id", "key", "smiles", "formula_key", "formula_rank", *S.ANNOTATION_FLAGS]
        c = pq.read_table(cand_dir / "candidates.parquet", columns=cols).to_pandas()
        mol = CAP["mol"]
        assert len(c) == len(mol)
        cl, sc = CAP["cols"], CAP["scores"]
        short = np.zeros(len(mol), bool)
        short[CAP["short"]] = True
        t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "smiles": c.smiles.values, "formula_key": c.formula_key.values,
                          "formula_rank": c.formula_rank.values, "annotated": c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).values})
        t["prior"] = CAP["prior"]
        for k in ("formula", "spectral", "simulated", "fragment", "analogue"):
            t[k] = cl[k]
        for k in ("cosine", "glacier", "frag", "loss", "ana"):
            t["raw_" + k] = sc[k]
        t["score"] = CAP["total"]
        t["shortlisted"] = short
        t["rank"] = ranks(mol, CAP["perm"])
        s1 = CAP["prior"] + cl["formula"] + cl["spectral"]
        t["ranker_rank"] = ranks(mol, S.order(mol, s1, CAP["formula_rank"], None)[0])
        # the check against the reading's run
        b = pq.read_table(old / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
        if a.subset:
            b = b[b.molecule_id.isin(ids)]
        mine = t[t["rank"] <= 100].sort_values(["molecule_id", "rank"])
        print(f"[{ds}] check: rows {len(mine)} vs {len(b)}, same keys {len(mine) == len(b) and (mine.key.values == b.key.values).all()}, "
              f"max |score diff| {np.abs(mine.score.values - b.score.values).max() if len(mine) == len(b) else 'n/a'}", flush=True)
        shutil.rmtree(out, ignore_errors=True)
    keep = t.shortlisted | (t["rank"] <= 100)
    t = t[keep].reset_index(drop=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "tables" / f"{ds}.parquet", index=False)
    shutil.rmtree(OUT / "subsets" / ds, ignore_errors=True)
    print(f"[{ds}] wrote {len(t):,} rows of {t.molecule_id.nunique()} molecules ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
