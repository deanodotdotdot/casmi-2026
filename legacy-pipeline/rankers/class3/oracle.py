"""The generator's reach with perfect retrieval (results/rankers/class3/README.md, "The generator's reach"): for each
benchmark molecule under the class-3 condition, the library molecules the condition leaves visible (every library
molecule but the tier's molecules and their aliases, benchmark.conditions) whose exact mass differs from the answer's by
an edit or a pair of the table and whose structure is similar to the answer's (Morgan Tanimoto >= MIN_TANIMOTO, the
oracle's stand-in for the analogue search), the best MAX_RELATIVES of them by Tanimoto; then the generator on them, and
whether the answer's metric key is among the candidates. Structures only, no spectra and no library: a light job.

It reads the answer's structure, so it is a ceiling and never a reading of a method: the analogue search must find those
relatives by their spectra, and the scoring must order the answer among the candidates.

  .venv/bin/python -I rankers/class3/oracle.py --tier 2 [--sample 300] [--out build/rankers/class3/oracle_t2.parquet]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.conditions import hidden_candidate_keys  # noqa: E402
from predict.class3.generate import TOL_PPM, Generator, Relative, inchikey14  # noqa: E402
from predict.merge import metric_key  # noqa: E402
from predict.scorers.analogue import fingerprint, tanimoto  # noqa: E402

BUILD = ROOT / "build" / "rankers" / "class3"
LIBRARY = BUILD / "library_structures.parquet"  # the pool's in_library rows (molecule_key, smiles, exact_mass, tier, in_coconut)
MIN_TANIMOTO = 0.3
MAX_RELATIVES = 30


def library_structures() -> pd.DataFrame:
    """The library's molecules with their SMILES and exact masses (the pool's in_library rows), written once."""
    if not LIBRARY.exists():
        import pyarrow as pa
        import pyarrow.parquet as pq
        f = pq.ParquetFile(ROOT / "build" / "pool" / "pool.parquet")
        parts = []
        for i in range(f.num_row_groups):
            g = f.read_row_group(i, columns=["molecule_key", "smiles", "exact_mass", "tier", "in_library", "in_coconut"])
            parts.append(g.filter(g.column("in_library")))
        BUILD.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.concat_tables(parts).drop(["in_library"]), LIBRARY)
    return pd.read_parquet(LIBRARY)


_ANSWER: dict = {}


def is_answer(smiles: str, answer: str) -> bool:
    """The training label of a candidate (rankers/class3/table.py): its InChIKey first block is the answer's metric key or
    the answer's own first block. The metric key itself (a tautomer canonicalisation, 20 to 40 ms a structure) is computed
    only for the answer; the generator draws no enols (its desaturation skips carbons bearing a heteroatom), so a candidate
    drawn as another tautomer of the answer is rare."""
    if answer not in _ANSWER:
        _ANSWER[answer] = {k for k in (metric_key(answer), inchikey14(answer)) if k}
    return inchikey14(smiles) in _ANSWER[answer]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--sample", type=int, default=0, help="a seeded sample of the tier's molecules (0: all)")
    ap.add_argument("--ids", default=None, help="a file of molecule ids to read (default: the tier's)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-pairs", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{args.tier}_answers.parquet")
    if args.ids:
        keep = set(Path(args.ids).read_text().split())
        ans = ans[ans["molecule_id"].isin(keep)]
    if args.sample:
        ans = ans.sample(n=min(args.sample, len(ans)), random_state=0)
    lib = library_structures()
    hidden = hidden_candidate_keys(args.tier, "class3")
    lib = lib[~lib["molecule_key"].isin(hidden)].reset_index(drop=True)
    lib = lib[~lib["smiles"].str.contains(".", regex=False)].sort_values("exact_mass", kind="stable").reset_index(drop=True)
    from rankers.common import log
    log(f"tier {args.tier}: {len(ans):,} molecules; {len(lib):,} visible library molecules under class 3")
    st = pd.read_parquet(ROOT / "build" / "rankers" / "analogue" / "kaggle_dataset" / "analogue_structures.parquet")
    fp_row = {k: i for i, k in enumerate(st["molecule_key"])}
    fps = np.frombuffer(b"".join(st["fp"]), np.uint8).reshape(len(st), -1)
    lib_fp_row = lib["molecule_key"].map(fp_row).fillna(-1).astype(int).to_numpy()
    lib_mass = lib["exact_mass"].to_numpy()
    gen = Generator()
    combos, cmass = gen.table.combos, gen.table.combo_mass
    rows = []
    for i, a in enumerate(ans.itertuples(index=False)):
        t1 = time.time()
        M = float(a.exact_mass)
        tol = TOL_PPM * 1e-6 * M
        cand_rows = set()
        for dm in np.unique(np.round(cmass, 6)):
            lo, hi = np.searchsorted(lib_mass, [M - dm - tol, M - dm + tol])
            cand_rows.update(range(lo, hi))
        cand_rows = np.array(sorted(cand_rows), np.int64)
        qfp = fingerprint(a.smiles)
        rels = []
        if len(cand_rows) and qfp is not None:
            fr = lib_fp_row[cand_rows]
            ok = fr >= 0
            cand_rows, fr = cand_rows[ok], fr[ok]
            if len(cand_rows):
                T = tanimoto(qfp[None, :], fps[fr])[0]
                sel = np.flatnonzero(T >= MIN_TANIMOTO)
                sel = sel[np.lexsort((cand_rows[sel], -T[sel]))][:MAX_RELATIVES]
                rels = [Relative(lib.at[int(r), "molecule_key"], lib.at[int(r), "smiles"], j + 1, float(T[s])) for j, (r, s) in enumerate(zip(cand_rows[sel], sel))]
        cands = gen.candidates(M, rels, pairs=not args.no_pairs)
        hit = next((c for c in cands if is_answer(c.smiles, a.smiles)), None)
        rows.append({"molecule_id": a.molecule_id, "n_relatives": len(rels), "best_tanimoto": rels[0].sim if rels else np.nan, "n_candidates": len(cands),
                     "reached": hit is not None, "edits": json.dumps(sorted({" + ".join(p[2]) for p in hit.provenance})) if hit else None,
                     "single_edit": bool(hit and any(len(p[2]) == 1 for p in hit.provenance)),
                     "relative_rank": min(p[0] for p in hit.provenance) if hit else np.nan, "seconds": time.time() - t1})
        if (i + 1) % 25 == 0:
            d = pd.DataFrame(rows)
            log(f"{i + 1:,} molecules: reached {d.reached.mean():.3f}, candidates median {d.n_candidates.median():.0f}, "
                f"{d.seconds.mean():.2f} s each; apply {gen.timing['apply_s']:.0f} s, keys {gen.timing['keys_s']:.0f} s")
    d = pd.DataFrame(rows)
    out = Path(args.out) if args.out else BUILD / f"oracle_t{args.tier}{'_nopairs' if args.no_pairs else ''}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, index=False)
    log(f"wrote {out}: reached {d.reached.mean():.3f} ({int(d.reached.sum())} of {len(d)}), single edit {d.single_edit.mean():.3f}; "
        f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
