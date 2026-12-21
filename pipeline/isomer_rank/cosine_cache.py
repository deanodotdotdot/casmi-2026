"""The contrastive cosines of every dev candidate, computed once per tier (pipeline/isomer_rank/README.md, "Tier 1"), so
that the fit and the dev readings can change the adduct weights, the class share and the weights without embedding
anything again.

  .venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 1 [--threads N] [--processes N]
  .venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --tier 2
  .venv/bin/python -I pipeline/isomer_rank/cosine_cache.py --candidates DIR --spectra FILE --out DIR [--ranker FILE]

The third form caches any candidate list (an evaluation dataset's: the isomer stage's directory and the spectra file
its chain read), with no tier and no held-out check of its own (the evaluation build excludes every protected
identity); the fit on the evaluation datasets reads such caches (fit.py --population evaluation).

Reads the isomer stage's candidates of the tier (build/formula_to_isomer/tier<T>/formula_to_isomer, made with
--exclude on tier 1, so no held-out molecule is among them), the tier's query file (build/benchmark/tier<T>_queries.
parquet: rows of the cleaned table, read as they are, as the chain's spectra step passes them through; only the
candidates' molecules are read) and the checkpoint (build/isomer_rank/ranker/final30.pt). The arithmetic is the stage's
own (contrastive.cosines). Writes build/isomer_rank/dev/tier<T>/cosines/:

  pair_cosine.npy    float32, one per (candidate row of candidates.parquet, query spectrum of its molecule): row by
                     row in the candidates' order, each row's spectra in its molecule's spectrum order (spectra.parquet).
                     Every row of the file, a key repeated within a molecule included (the stage keeps the first)
  cosine.npy         float64 per candidate row: the stage's cosine with the archive's adduct weights (contrastive.py)
  blind.npy          float32 per candidate row: the cosine to the tier's mean query embedding (the mean over every
                     query spectrum read, normalised), the archive's spectrum-blind control (legacy-pipeline/ranker/
                     score.py, `spectrum_blind`)
  query_vectors.npy  float32 (spectra, 1,024): the query spectra's embeddings, in spectra.parquet's order
  spectra.parquet    per query spectrum read: molecule_id, mol (the molecule's code: its position among the sorted
                     molecule ids of molecules.parquet), adduct (canonical), n_peaks, precursor_mz, collision_energy_ev,
                     the spectrum's position in its molecule
  record.json        written last: the candidates (path, SHA-256 of candidates.parquet, rows, molecules), the spectra
                     file (path, SHA-256), the checkpoint (SHA-256, structure digest), the counts, the check that
                     combining the pairs with the archive's weights gives cosine.npy exactly, the seconds

`Cache(directory)` reads it (memory-mapped); `combine(table)` gives every row's cosine for an adduct-weight table, by
the stage's arithmetic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import DEV  # noqa: E402

FILES = ("pair_cosine.npy", "cosine.npy", "blind.npy", "query_vectors.npy", "row_mol.npy", "mean_query.npy", "spectra.parquet", "record.json")


def cache_dir(tier: int, name: str | None = None) -> Path:
    """The tier's cosine cache: `cosines` (final30's, every cache before 12 November 2026), or `cosines_<name>` for
    another checkpoint's (`--name`)."""
    return DEV / f"tier{tier}" / ("cosines" if not name else f"cosines_{name}")


def adduct_table(table: str | dict | None) -> dict:
    from pipeline.isomer_rank.contrastive import resolve_adduct_weights
    return resolve_adduct_weights(table)


class Cache:
    """A tier's cosine cache, memory-mapped."""

    def __init__(self, directory):
        self.path = Path(directory)
        if not (self.path / "record.json").exists():
            raise FileNotFoundError(f"{self.path} holds no complete cosine cache (no record.json); run pipeline/isomer_rank/cosine_cache.py")
        self.record = json.loads((self.path / "record.json").read_text())
        self.pair_cosine = np.load(self.path / "pair_cosine.npy", mmap_mode="r")
        self.cosine = np.load(self.path / "cosine.npy", mmap_mode="r")
        self.blind = np.load(self.path / "blind.npy", mmap_mode="r")
        self.spectra = pd.read_parquet(self.path / "spectra.parquet")
        self.n_rows = int(self.record["candidates"]["rows"])
        self.n_molecules = int(self.record["candidates"]["molecules"])
        sm = self.spectra.mol.to_numpy(np.int64)
        if (np.diff(sm) < 0).any():
            raise ValueError(f"{self.path}/spectra.parquet is not in molecule order")
        self.spectra_per_molecule = np.bincount(sm, minlength=self.n_molecules)
        self.spectrum_start = np.r_[0, np.cumsum(self.spectra_per_molecule)]
        self.row_mol = np.load(self.path / "row_mol.npy", mmap_mode="r")
        # each spectrum's embedding finite (contrastive.cosines leaves the others out of the mean, and so does combine)
        self.finite = np.isfinite(np.load(self.path / "query_vectors.npy", mmap_mode="r")).all(axis=1)
        if len(self.finite) != len(self.spectra):
            raise ValueError(f"{self.path}: query_vectors.npy and spectra.parquet disagree")

    def describe(self) -> dict:
        r = self.record
        return {"path": str(self.path), "candidates_sha256": r["candidates"]["sha256"], "spectra_sha256": r["spectra"]["sha256"],
                "ranker_sha256": r["ranker"]["sha256"], "rows": r["candidates"]["rows"], "pairs": r["counts"]["pairs"]}

    def check(self, candidates, spectra, ranker_sha256: str | None = None) -> None:
        """Refuse a cache that is not of these candidates, these spectra (and this checkpoint, when given)."""
        c = sha256(Path(candidates) / "candidates.parquet")
        if c != self.record["candidates"]["sha256"]:
            raise ValueError(f"{self.path} is the cosine cache of other candidates ({self.record['candidates']['path']}); rebuild it")
        s = sha256(spectra)
        if s != self.record["spectra"]["sha256"]:
            raise ValueError(f"{self.path} is the cosine cache of another spectra file ({self.record['spectra']['path']})")
        if ranker_sha256 is not None and ranker_sha256 != self.record["ranker"]["sha256"]:
            raise ValueError(f"{self.path} was computed with checkpoint {self.record['ranker']['sha256'][:12]}..., the weights with {ranker_sha256[:12]}...")

    def row_molecules(self) -> np.ndarray:
        return np.asarray(self.row_mol, np.int64)

    def combine(self, table: str | dict | None = None, default: float | None = None, mean: bool = False, pooling: str = "weighted-mean") -> np.ndarray:
        """(rows,) float64: each candidate row's cosine with the adduct weights `table` (default the archive's;
        `mean` gives every spectrum weight 1), by the stage's arithmetic (contrastive.weighted_mean over the molecule's
        used spectra: of those with a finite embedding, the ones with peaks, all when none has one; NaN when none is
        used), pooled by `pooling` (scorers.POOLINGS: the weighted mean, or capped). The cache holds every (row,
        spectrum) cosine, so any pooling is computed from it without embedding again."""
        from pipeline.isomer_rank.contrastive import DEFAULT_ADDUCT_WEIGHT, adduct_weights, used_spectra, weighted_mean
        from pipeline.isomer_rank.scorers import CAPPED, check_pooling
        capped = check_pooling(pooling) == CAPPED
        table = adduct_table(table)
        default = DEFAULT_ADDUCT_WEIGHT if default is None else default
        adducts = self.spectra.adduct.tolist()
        w_all = np.ones(len(adducts), np.float32) if mean else adduct_weights(adducts, table, default)
        has_peaks = self.spectra.n_peaks.to_numpy() > 0
        mol = self.row_molecules()
        out = np.full(self.n_rows, np.nan)
        row_start = np.searchsorted(mol, np.arange(self.n_molecules + 1))
        pair_start = 0
        for m in range(self.n_molecules):
            r0, r1 = row_start[m], row_start[m + 1]
            ns = int(self.spectra_per_molecule[m])
            n = (r1 - r0) * ns
            if r1 > r0 and ns:
                s = slice(self.spectrum_start[m], self.spectrum_start[m + 1])
                u = used_spectra(has_peaks[s], self.finite[s])
                if u.any():
                    p = np.asarray(self.pair_cosine[pair_start:pair_start + n]).reshape(r1 - r0, ns)
                    out[r0:r1] = weighted_mean(p[:, u].T, w_all[s][u], capped)
            pair_start += n
        return out

    def adduct_sums(self, adducts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """For a refit of the adduct weights: (rows, len(adducts) + 1) float32 sums of each row's cosines over its
        molecule's used spectra of each adduct (the last column: every other adduct), and (molecules, len(adducts) + 1)
        the counts of those spectra."""
        from pipeline.isomer_rank.contrastive import used_spectra
        col = {a: i for i, a in enumerate(adducts)}
        k = len(adducts) + 1
        spec_col = np.array([col.get(a, k - 1) for a in self.spectra.adduct], np.int64)
        has_peaks = self.spectra.n_peaks.to_numpy() > 0
        mol = self.row_molecules()
        sums = np.zeros((self.n_rows, k), np.float32)
        counts = np.zeros((self.n_molecules, k))
        row_start = np.searchsorted(mol, np.arange(self.n_molecules + 1))
        pair_start = 0
        for m in range(self.n_molecules):
            r0, r1 = row_start[m], row_start[m + 1]
            ns = int(self.spectra_per_molecule[m])
            n = (r1 - r0) * ns
            s = slice(self.spectrum_start[m], self.spectrum_start[m + 1])
            u = used_spectra(has_peaks[s], self.finite[s])
            counts[m] = np.bincount(spec_col[s][u], minlength=k)
            if r1 > r0 and ns:
                p = np.asarray(self.pair_cosine[pair_start:pair_start + n], np.float64).reshape(r1 - r0, ns)[:, u]
                onehot = np.zeros((int(u.sum()), k))
                onehot[np.arange(int(u.sum())), spec_col[s][u]] = 1.0
                sums[r0:r1] = p @ onehot
            pair_start += n
        return sums, counts


def build(tier: int | None, candidates=None, spectra=None, out=None, ranker=None, threads: int | None = None, processes: int | None = None,
          keys_per_chunk: int | None = None, log=print) -> dict:
    """The cache of a tier, or (tier None) of the candidates and spectra given, written to `out` (module docstring)."""
    from pipeline.formula_to_isomer.recall import held_out
    from pipeline.isomer_rank import contrastive, recall, stage
    t0 = time.time()
    if tier is None and (candidates is None or spectra is None or out is None):
        raise ValueError("without a tier, name the candidates, the spectra and the output")
    label = f"tier {tier}" if tier is not None else Path(candidates).parent.parent.name
    candidates = Path(candidates or recall.candidates_dir(tier))
    spectra = Path(spectra or recall.queries_path(tier))
    out = Path(out or cache_dir(tier))
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").unlink(missing_ok=True)
    molecules = sorted(pq.read_table(candidates / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
    if tier == 1 and set(held_out()) & set(molecules):
        raise RuntimeError(f"{candidates} holds held-out molecules; run the chain with --exclude")
    t = pq.read_table(candidates / "candidates.parquet", columns=["molecule_id", "key", "smiles"])
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    if (np.diff(mol) < 0).any():
        raise ValueError(f"{candidates}/candidates.parquet is not in molecule_id order")
    ki = pc.dictionary_encode(t.column("key").combine_chunks().cast(pa.string())).indices.to_numpy().astype(np.int64)
    first = np.zeros(int(ki.max()) + 1, np.int64)
    first[ki[::-1]] = np.arange(len(ki))[::-1]
    smiles = t.column("smiles").take(pa.array(first)).combine_chunks()  # each key's first SMILES; kept a large string (the whole column can pass 2 GiB)
    del t
    log(f"{label}: {len(mol):,} candidate rows of {len(molecules):,} molecules, {len(first):,} distinct keys ({time.time() - t0:.0f} s)")
    spec = stage.read_spectra(spectra, molecules, ranker_columns=True)
    r = contrastive.Ranker(ranker or contrastive.CHECKPOINT, threads=threads, log=log)
    t1 = time.time()
    qv = r.embed_spectra(*contrastive.query_inputs(spec))
    t_spectra = time.time() - t1
    ok = np.isfinite(qv).all(axis=1)
    mean = qv[ok].mean(0) if ok.any() else np.zeros(qv.shape[1], np.float32)
    mean = (mean / max(float(np.linalg.norm(mean)), 1e-12)).astype(np.float32)
    log(f"{label}: {len(qv):,} query spectra embedded in {t_spectra:.0f} s")
    kw = {} if keys_per_chunk is None else {"keys_per_chunk": keys_per_chunk}
    res = contrastive.cosines(r, mol, ki, lambda codes: smiles.take(pa.array(codes)).to_pylist(), spec, len(molecules), None,
                              processes=processes, pairs=True, blind=mean, query_vectors=qv, log=log, **kw)
    # the spectra, in molecule order (the order the pairs follow)
    order = np.argsort(spec["mol"], kind="stable")
    off = spec["off"]
    sp = pd.DataFrame({"molecule_id": np.array(molecules, object)[spec["mol"][order]], "mol": spec["mol"][order],
                       "adduct": np.array(spec["adduct"], object)[order], "n_peaks": np.diff(off)[order],
                       "precursor_mz": np.array(spec["precursor"], np.float64)[order],
                       "collision_energy_ev": [spec["energies"][i] for i in order]})
    sp["position"] = sp.groupby("mol").cumcount()
    sp.to_parquet(out / "spectra.parquet", index=False)
    np.save(out / "query_vectors.npy", qv[order])
    np.save(out / "pair_cosine.npy", res["pair_cosine"])
    np.save(out / "cosine.npy", res["cosine"])
    np.save(out / "blind.npy", res["blind"])
    np.save(out / "row_mol.npy", mol)
    np.save(out / "mean_query.npy", mean)
    record = {"what": "the contrastive cosines of every candidate row of the tier or candidate list (pipeline/isomer_rank/cosine_cache.py)", "tier": tier,
              "candidates": {"path": str(candidates), "sha256": sha256(candidates / "candidates.parquet"), "rows": int(len(mol)), "molecules": len(molecules),
                             "distinct_keys": int(len(first)), "git_commit": json.loads((candidates / "record.json").read_text()).get("git_commit")},
              "spectra": {"path": str(spectra), "sha256": sha256(spectra), "read": int(len(spec["mol"])), "columns": spec["ranker_columns"], "counts": spec["counts"]},
              "held_out_excluded": tier == 1 if tier is not None else "by the evaluation build (every protected identity excluded)", "ranker": r.info(), "combine": contrastive.COMBINE_RULE, "adduct_weights": contrastive.ADDUCT_WEIGHTS,
              "blind": "each row's cosine to the normalised mean of every query spectrum's embedding read for the tier",
              "counts": {**res["counts"], "pairs": int(len(res["pair_cosine"]))},
              "timing_s": {"embed_spectra": round(t_spectra, 1), **res["timing_s"], "total": round(time.time() - t0, 1)},
              "git_commit": git_commit()}
    (out / "record.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    cache = Cache(out)
    again = cache.combine(None)
    same = bool(np.array_equal(again, res["cosine"], equal_nan=True))
    record["check"] = {"combine_of_the_pairs_equals_cosine_npy": same, "max_abs_difference": float(np.nanmax(np.abs(again - res["cosine"]))) if len(again) else 0.0}
    (out / "record.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    log(f"{label}: wrote {out} in {time.time() - t0:.0f} s; combine check {record['check']}")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), default=None)
    ap.add_argument("--candidates", default=None, help="without --tier: the isomer stage's directory of the candidates to cache")
    ap.add_argument("--spectra", default=None, help="without --tier: the cleaned spectra file the candidates' chain read")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ranker", default=None, help="the checkpoint (default: the shipped weights' checkpoint, contrastive.CHECKPOINT)")
    ap.add_argument("--name", default=None, help="write cache_dir(tier, NAME), cosines_<NAME>, unless --out is given (another checkpoint's cache)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()
    if a.tier is None:
        if not (a.candidates and a.spectra and a.out):
            ap.error("without --tier, give --candidates, --spectra and --out")
        build(None, candidates=a.candidates, spectra=a.spectra, out=a.out, ranker=a.ranker, threads=a.threads, processes=a.processes)
        return
    build(a.tier, out=a.out or (cache_dir(a.tier, a.name) if a.name else None), ranker=a.ranker, threads=a.threads, processes=a.processes)


if __name__ == "__main__":
    main()
