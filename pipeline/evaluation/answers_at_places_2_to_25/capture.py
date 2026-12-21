"""The capture: the ranking stage run again on one evaluation dataset with the default set of weights and the library
off, keeping what the stage computes for each candidate and does not write: every scorer's raw value, the three
checkpoints' cosines, the prior, the shortlist and the place among all the molecule's candidates.

  OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/evaluation/answers_at_places_2_to_25/capture.py DATASET [--processes N]
      [--inputs FILE] [--out DIR]

The inputs file (inputs/remote_box.json) names, per dataset, a saved run of the default set with the library off. The
capture reads that run's own inputs from its record (the candidates, the cleaned spectra, the cosine caches, GLACIER's
stores, the analogue files, the vendor table), runs the stage on them, and checks that its order is the saved run's:
the same key at the same place for every row the saved run kept, and the same score. A dataset without a saved run
names those inputs one by one; the capture is then its first run, it simulates with GLACIER what no store holds (into
this checkout's cache), and there is nothing to check it against.

The stage's own functions compute every value. The capture wraps four of them (combiner.combine, combiner.order,
structure_prior.share_spread and cosine_cache.Cache.combine) to keep their arguments and results, and changes none.

Writes under build/answers_at_places_2_to_25/capture/<dataset>/ (this checkout's):

  stage/               the stage's own output of this run (ranked.parquet, molecules.parquet, record.json)
  candidates.parquet   the kept candidates: each molecule's shortlist (its first 100 by the ranker's score), every
                       candidate at places 1 to 25, and every accepted answer. One row each: the ids, the SMILES, the
                       formula, the annotation columns, the prior, each scorer's raw value and weighted term, the
                       score, `shortlisted`, `rank` (the place among all the molecule's candidates) and `is_answer`
  molecules.parquet    one row per molecule with candidates: counts over all its candidates, and the answer's standing
  capture.json         written last: the inputs, the check, the weights, the counts, the seconds
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import DATASETS, catalog  # noqa: E402
from pipeline.evaluation.answers_at_places_2_to_25 import CAPTURES, DEFAULT_INPUTS, LAST, SET  # noqa: E402
from pipeline.paths import INPUTS, lock  # noqa: E402

RAW = ("cosine", "glacier", "frag", "loss", "ana")  # the scorers whose raw values are kept (the stage's names)
TERMS = ("formula", "spectral", "simulated", "fragment", "analogue")  # the stage's weighted term columns


@contextlib.contextmanager
def watching(cap: dict):
    """Wrap the four stage functions so that `cap` keeps what they were given and what they returned."""
    from pipeline.isomer_rank import combiner, cosine_cache, structure_prior
    saved = (combiner.combine, combiner.order, structure_prior.share_spread, cosine_cache.Cache.combine)
    cap["checkpoint_cosines"] = []

    def combine(cfg, prior, scores, mol, without=None):
        cols, total = saved[0](cfg, prior, scores, mol, without)
        cap.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
        return cols, total

    def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
        perm, promoted = saved[1](cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
        cap.update(short=short, perm=perm)
        return perm, promoted

    def share_spread(mol, annotated, values, wa, wp):
        s = saved[2](mol, annotated, values, wa, wp)
        cap.update(annotated=np.asarray(annotated, bool).copy(), np_value=np.asarray(values, float).copy())
        return s

    def cache_combine(self, *a, **k):
        out = saved[3](self, *a, **k)
        cap["checkpoint_cosines"].append((Path(self.path).parent.name, np.asarray(out).copy()))
        return out

    combiner.combine, combiner.order, structure_prior.share_spread, cosine_cache.Cache.combine = combine, order, share_spread, cache_combine
    try:
        yield
    finally:
        combiner.combine, combiner.order, structure_prior.share_spread, cosine_cache.Cache.combine = saved


def places(mol: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Each row's place within its molecule (from 1), given the stage's order `perm` (the rows of each molecule together,
    the molecules in the order of their codes)."""
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def molecule_codes(column: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's molecule as a code, and the molecule id of each code (the ids are not held once per row)."""
    enc = pc.dictionary_encode(column).unify_dictionaries()
    code = np.concatenate([ch.indices.to_numpy(zero_copy_only=False) for ch in enc.chunks]).astype(np.int64)
    return code, np.asarray(enc.chunk(0).dictionary.to_pylist(), object)


def answer_rows(code: np.ndarray, names: np.ndarray, keys: pa.ChunkedArray, accepted: dict) -> np.ndarray:
    """(n,) bool: the row's key is an accepted answer of the row's molecule. `code` the molecule's code per row, `names`
    the molecule id of each code, `accepted` each molecule's set of accepted keys."""
    every = pa.array(sorted({k for s in accepted.values() for k in s}), keys.type)
    hit = np.flatnonzero(pc.is_in(keys, value_set=every).to_numpy())
    k = keys.take(pa.array(hit)).to_pylist()
    out = np.zeros(len(code), bool)
    out[hit] = [kk in accepted.get(m, ()) for m, kk in zip(names[code[hit]], k)]
    return out


def per_molecule(code: np.ndarray, n: int, t: dict) -> pd.DataFrame:
    """One row per molecule code: counts over all its candidates and the answer's standing among them. `t` holds the
    per-row arrays rank, is_answer, shortlisted, annotated, formula_key and raw_cosine."""
    count = lambda w=None: np.bincount(code, weights=w, minlength=n)  # noqa: E731
    pairs = pd.DataFrame({"m": code, "f": t["formula_key"]}).drop_duplicates()
    out = pd.DataFrame({"n_candidates": count().astype(np.int64), "n_formulas": np.bincount(pairs.m.values, minlength=n),
                        "n_annotated": count(t["annotated"]).astype(np.int64), "n_shortlisted": count(t["shortlisted"]).astype(np.int64)})
    # the answer's row: the accepted key that stands first
    a = np.flatnonzero(t["is_answer"])
    a = a[np.argsort(t["rank"][a], kind="stable")]
    first = a[np.unique(code[a], return_index=True)[1]]
    row = np.full(n, -1, np.int64)
    row[code[first]] = first
    found = row >= 0
    r = np.maximum(row, 0)
    out["found"] = found
    out["place"] = np.where(found, t["rank"][r], -1)
    out["answer_shortlisted"] = found & t["shortlisted"][r]
    # among all the candidates, and among those of the answer's formula: how many the ranker's cosine puts first
    same = found[code] & (t["formula_key"] == t["formula_key"][r][code])
    better = found[code] & (t["raw_cosine"] > t["raw_cosine"][r][code])
    out["n_same_formula"] = np.where(found, count(same), -1).astype(np.int64)
    out["n_same_formula_annotated"] = np.where(found, count(same & t["annotated"]), -1).astype(np.int64)
    out["cosine_place"] = np.where(found, count(better) + 1, -1).astype(np.int64)
    out["cosine_place_same_formula"] = np.where(found, count(better & same) + 1, -1).astype(np.int64)
    return out


def resolve(p) -> Path:
    """A path of a saved run's record: the main checkout's when it is relative (a run made there)."""
    p = Path(p)
    return p if p.is_absolute() else INPUTS.parent / p


def stage_inputs(source: dict) -> dict:
    """The stage's arguments for one dataset: read from the saved run's record, or the ones the inputs file names."""
    if source.get("saved_run"):
        rec = json.loads((Path(source["saved_run"]) / "record.json").read_text())
        if rec["config"]["weights_set"] != SET or rec["input"]["reference"] is not None:
            raise SystemExit(f"{source['saved_run']} is not a run of {SET} with the library off")
        inp, ana = rec["input"], rec["config"]["analogue"]
        cos = inp["cosines"]
        stores = [resolve(d) for d in [*inp["simulations"]["stores"], inp["simulations"]["cache"]] if d]
        return {"candidates": resolve(inp["candidates"]), "spectra": resolve(inp["spectra"]),
                "cosines": [resolve(d) for d in ([cos] if isinstance(cos, str) else cos)],
                "analogue_reference": resolve(ana["reference"]), "analogue_hide": resolve(ana["hide"]["path"]),
                "structures": resolve(ana["structures"]) if ana.get("structures") else None,
                "obtainable": resolve(rec["config"]["natural_product_flags"]["table"]),
                "simulations": [d for d in stores if d.is_dir()], "simulation_cache": False}
    need = ("candidates", "spectra", "cosines", "analogue_reference", "analogue_hide", "obtainable", "simulations")
    missing = [k for k in need if not source.get(k)]
    if missing:
        raise SystemExit(f"the inputs file names no saved run and no {missing}")
    return {"candidates": Path(source["candidates"]), "spectra": Path(source["spectra"]), "cosines": [Path(d) for d in source["cosines"]],
            "analogue_reference": Path(source["analogue_reference"]), "analogue_hide": Path(source["analogue_hide"]),
            "structures": Path(source["structures"]) if source.get("structures") else None, "obtainable": Path(source["obtainable"]),
            "simulations": [Path(d) for d in source["simulations"] if Path(d).is_dir()], "simulation_cache": None}  # None: this checkout's cache


def check(out: Path, saved: Path) -> dict:
    """This run's kept rows against the saved run's: the same key at the same place, and the same score."""
    cols = ["molecule_id", "rank", "key", "score"]
    a, b = (pq.read_table(d / "ranked.parquet", columns=cols).to_pandas() for d in (out, saved))
    same = len(a) == len(b) and bool((a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all()
                                     and (a["rank"].values == b["rank"].values).all())
    return {"saved_run": str(saved), "rows": int(len(a)), "rows_of_the_saved_run": int(len(b)), "same_keys_at_the_same_places": same,
            "max_score_difference": float(np.abs(a.score.values - b.score.values).max()) if same else None}


def run(dataset: str, source: dict, out: Path, processes: int, log=print) -> dict:
    from pipeline.isomer_rank import score as S
    from pipeline.isomer_rank import stage
    t0 = time.time()
    args = stage_inputs(source)
    cap: dict = {}
    with watching(cap):
        stage.run(args["candidates"], args["spectra"], out / "stage", reference=None, hide=None, weights=SET, cosines=args["cosines"],
                  threads=processes, processes=processes, analogue_reference=args["analogue_reference"], analogue_hide=args["analogue_hide"],
                  structures=args["structures"], simulations=args["simulations"], simulation_cache=args["simulation_cache"],
                  obtainable=args["obtainable"], log=log)
    log(f"the stage ran in {time.time() - t0:.0f} s")
    checked = check(out / "stage", Path(source["saved_run"])) if source.get("saved_run") else None
    if checked is not None:
        log(f"against the saved run: {checked}")
        if not checked["same_keys_at_the_same_places"]:
            raise SystemExit("the capture's order is not the saved run's: nothing written")

    cand = args["candidates"] / "candidates.parquet"
    flags = list(S.ANNOTATION_FLAGS)
    c = pq.read_table(cand, columns=["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", *flags])
    mol = np.asarray(cap["mol"])
    if c.num_rows != len(mol):
        raise SystemExit(f"the stage dropped duplicate keys ({c.num_rows:,} rows read, {len(mol):,} scored): the capture assumes none")
    code, names = molecule_codes(c.column("molecule_id"))
    t = {"rank": places(mol, np.asarray(cap["perm"])), "annotated": cap["annotated"],
         "formula_key": c.column("formula_key").to_numpy(), "raw_cosine": np.asarray(cap["scores"]["cosine"], float)}
    t["shortlisted"] = np.zeros(len(mol), bool)
    t["shortlisted"][np.asarray(cap["short"])] = True
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()
    t["is_answer"] = answer_rows(code, names, c.column("key"), accepted)
    m = per_molecule(code, len(names), t)
    m.insert(0, "molecule_id", names)

    keep = np.flatnonzero(t["shortlisted"] | t["is_answer"] | (t["rank"] <= LAST))
    k = c.take(pa.array(keep)).to_pandas()
    k.insert(2, "smiles", stage.smiles_of(cand, keep))
    k["annotated"], k["np_value"], k["prior"] = cap["annotated"][keep], cap["np_value"][keep], np.asarray(cap["prior"])[keep]
    for name in TERMS:
        k[name] = np.asarray(cap["cols"][name], float)[keep]
    for name in RAW:
        k["raw_" + name] = np.asarray(cap["scores"][name], float)[keep]
    checkpoints = [n for n, _ in cap["checkpoint_cosines"]]
    for n, v in cap["checkpoint_cosines"]:
        k["cosine_" + n] = v[keep]
    mean = np.mean([v for _, v in cap["checkpoint_cosines"]], axis=0)
    mean_difference = float(np.nanmax(np.abs(mean - t["raw_cosine"])))
    k["score"], k["shortlisted"], k["rank"], k["is_answer"] = np.asarray(cap["total"])[keep], t["shortlisted"][keep], t["rank"][keep], t["is_answer"][keep]
    k.to_parquet(out / "candidates.parquet", index=False)
    m.to_parquet(out / "molecules.parquet", index=False)

    cfg = cap["cfg"]
    rec = {"dataset": dataset, "weights_set": SET, "library": "off", "inputs": {a: ([str(x) for x in v] if isinstance(v, list) else None if v is None else str(v))
                                                                                  for a, v in args.items()},
           "check_against_the_saved_run": checked, "checkpoints": checkpoints, "mean_of_the_checkpoints_minus_the_scorers_cosine": mean_difference,
           "weights": {a: (float(v) if np.ndim(v) == 0 else "per molecule") for a, v in cfg.weights.items()},
           "lambda": float(cfg.lam) if np.ndim(cfg.lam) == 0 else "per molecule",
           "counts": {"candidates": int(len(mol)), "kept": int(len(keep)), "molecules_with_candidates": int(len(m)), "answer_among_the_candidates": int(m.found.sum()),
                      "answer_shortlisted": int(m.answer_shortlisted.sum()), "answer_at_place_1": int((m.place == 1).sum()),
                      "answer_at_places_2_to_25": int(((m.place >= 2) & (m.place <= LAST)).sum())},
           "seconds": round(time.time() - t0, 1)}
    (out / "capture.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {len(keep):,} kept rows of {len(mol):,} and {len(m):,} molecules; {rec['counts']}; {time.time() - t0:.0f} s")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=DATASETS)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--inputs", default=str(DEFAULT_INPUTS), help="the file that names each dataset's saved run or inputs")
    ap.add_argument("--out", default=None, help="default: build/answers_at_places_2_to_25/capture/<dataset> in this checkout")
    a = ap.parse_args()
    source = json.loads(Path(a.inputs).read_text())["datasets"][a.dataset]
    out = Path(a.out) if a.out else CAPTURES / a.dataset
    with lock(out):
        out.mkdir(parents=True, exist_ok=True)
        run(a.dataset, source, out, a.processes, log=lambda s: print(f"[{a.dataset}] {s}", flush=True))


if __name__ == "__main__":
    main()
