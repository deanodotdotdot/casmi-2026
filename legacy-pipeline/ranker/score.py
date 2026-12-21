"""Score a ranker checkpoint on the benchmark's class-2 condition (docs/rankers/class2_ranker_plan.md, "Embedding and scoring").

  .venv/bin/python -I ranker/score.py --tier 1 --condition class2 --checkpoint build/ranker/checkpoints/E0/best.pt
      [--combine max mean] [--pool-tiers A] [--pool-embeddings build/ranker/pool_A_embeddings] [--device auto] [--label NAME]
      [--drop-visible-library] [--split-polarity [--polarity-draws 10]]

For every query molecule of the tier: its query spectra (build/benchmark/tier{N}_queries.parquet, already cleaned;
the same preprocessing as training, no re-cleaning) are embedded on the checkpoint's precision path, the pool window
within 5 ppm of the consensus neutral mass (the same arithmetic as predict.methods.Pool.window) is embedded
(fingerprints cached under build/ranker/fingerprints/, or the precomputed embeddings of embed.py), candidates are
scored by cosine and combined over the molecule's spectra by max or by mean, both from the one embedding pass, and
the top 25 go out through predict.submission.write_submission (the fallback guess when the window is empty).

Rows per run (each a submission scored with benchmark.run.score_file under `ranker_<run>_<row>@pool<tiers>`), all
on the same windows and candidate embeddings:
  <combine>                 the model with the query's adduct, energy and instrument tokens as given
  <combine>_tokens_unknown  the same checkpoint with the energy (and instrument, when enabled) tokens forced to
                            `unknown`: how much of the score the condition tokens carry (in the library a known energy
                            on a timsTOF spectrum means enveda-180, so the tokens can encode the source library)
  library_first             an anchor that reads no spectrum: the window's library molecules first, random order
                            within each group (seed 0). Every benchmark answer is a library molecule while about a
                            quarter of a window is, so this is the score library membership alone buys
  spectrum_blind            a control that reads no query: every window ranked by cosine to the mean query embedding
                            of the run, so a model that learned "what a library structure looks like" scores here too
  <combine>_drop_visible    with --drop-visible-library: the model on windows stripped of every candidate that has
                            library spectra visible under the condition (benchmark.conditions.library_mask; for class 2
                            every library molecule except the tier's hidden answers), the pessimistic view where
                            membership cannot help
  spectrum_blind_drop_visible  with --drop-visible-library: the blind control on the same stripped windows, so the
                            drop rows have a control on their own windows
  <combine>_positive_only, <combine>_negative_only  with --split-polarity: for the molecules whose queries carry both
                            polarities (a spectrum's polarity is the sign of its adduct's charge, clean.adducts), the
                            model over the molecule's positive-mode spectra alone and over its negative-mode spectra
                            alone, on the same windows and candidate embeddings. These rows hold only those molecules,
                            so they are not scored as tier submissions (a missing molecule would count as 0) but as
                            per-molecule rank tables over that subset (`polarity_split`): MRR@25, hit@1 and hit@25 for
                            positive alone, negative alone and all spectra (the <combine> row restricted to them), the
                            paired differences positive minus negative and all minus each, and the per-molecule
                            reciprocal ranks, written to results/benchmark/ranker_<run>_polarity@pool<tiers>_t<tier>_<condition>.json
                            and to the record under t<tier>_<condition>_polarity_split
  spectrum_alone            with --split-polarity --polarity-draws N: every query spectrum of every both-mode molecule
                            ranked alone on the same window (one spectrum, so max and mean give the same order), keyed
                            `<molecule_id>#<index among the molecule's spectra>` and scored as one rank table over those
                            spectra (single_spectrum_table). From it the count-controlled split (one_spectrum_scores):
                            N seeded draws of one positive-mode and one negative-mode spectrum per molecule
                            (draw_spectra), each molecule's reciprocal rank averaged over the draws, the rows
                            `positive_one` and `negative_one` (the max_<polarity>_one and mean_<polarity>_one rows at
                            once) with their paired difference, every draw's own scores and gap, the limit of infinitely
                            many draws (every spectrum alone, averaged per molecule), the breakdowns by adduct and by
                            peak count, and each combine's all-spectra gap against the one-spectrum gap; written to the
                            polarity JSON under `one_spectrum` and to the record under t<tier>_<condition>_polarity_one_spectrum
Every model row (<combine>, <combine>_tokens_unknown, <combine>_drop_visible) is read against the blind control on its
own windows: `gain_over_blind` is the paired bootstrap difference in MRR@25 over the same molecules
(benchmark.scorer.paired_difference: difference, ci95, share_positive, n), overall and on the biology-linked subset.
That difference is what a run's class-2 claim rests on; the absolute MRR includes whatever the structure encoder
knows about library molecules without reading a spectrum.
Every row also reports the enveda-180 share of its top-5 wrong guesses per benchmark slice (a molecule is enveda-180
when all its library spectra have ingest_lib == "enveda-180"; data.library_key_sets): on the hidden test, which has
no enveda-180 answers, guesses from that library are wasted. And every row is scored again on the biology-linked
subset of the answers (`linked_subset`: answers whose pool row has any flag other than in_coconut and in_library,
the molecules tier A would hold through PubChem's links alone, cached as build/ranker/linked_answers_t<tier>.txt).
The scores (overall, the ion_modes, mass_bin and slice breakdowns) are appended to results/ranker/<run>.json, with
the run's counts (`answer_in_window`: the answers found in their own window, the coverage every row is bounded by).
Class 3 is not meaningful for a ranker over the pool and class 1 is not its job: only class2 is accepted.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from predict.search import neutral_mass  # noqa: E402
from predict.submission import FALLBACK_GUESS, MAX_GUESSES, write_submission  # noqa: E402
from ranker import BENCHMARK_BUILD, BUILD, FINGERPRINTS, LIBRARY, POOL, RESULTS  # noqa: E402
from ranker.data import adduct_polarity, library_key_sets, query_batch  # noqa: E402
from ranker.embed import PoolEmbeddings, embed_batches, embed_structures, structure_digest  # noqa: E402
from ranker.model import PairModel, amp_enabled  # noqa: E402
from ranker.negatives import PPM, PoolArrays, load_pool  # noqa: E402
from ranker.structures import ensure_fingerprints  # noqa: E402
from ranker.train import resolve_device  # noqa: E402

COMBINES = ("max", "mean")
QUERY_COLUMNS = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "instrument_type", "collision_energy_ev"]
TOP_WRONG = 5
MEMBERSHIP_FLAGS = ("in_coconut", "in_library")  # the pool flags that are not biology links
CONTROL_ROWS = ("library_first", "spectrum_blind", "spectrum_blind_drop_visible")  # the rows that read no query spectrum
POLARITIES = ("positive", "negative")
POLARITY_SUFFIXES = {f"_{p}_only": p for p in POLARITIES}  # the rows that hold only the both-mode molecules, scored as a subset
SINGLE_ROW = "spectrum_alone"  # with polarity draws: every spectrum of a both-mode molecule ranked alone, keyed <molecule_id>#<index>
PEAK_BINS = ((1, 9), (10, 19), (20, 49), (50, 99), (100, None))  # peak counts of a query spectrum (the model reads the 100 most intense)


def polarity_row(row: str) -> tuple[str, str] | None:
    """(combine, polarity) of a `<combine>_<polarity>_only` row; None for every other row."""
    for suffix, pol in POLARITY_SUFFIXES.items():
        if row.endswith(suffix):
            return row[:-len(suffix)], pol
    return None


def subset_row(row: str) -> bool:
    """True for the rows that hold a subset of the molecules (the polarity rows) or single spectra (spectrum_alone): they
    are scored as rank tables over that subset, never as tier submissions."""
    return polarity_row(row) is not None or row == SINGLE_ROW


def single_id(mid: str, index: int) -> str:
    """The key of one query spectrum in the spectrum_alone row: the molecule id and the spectrum's index among its spectra."""
    return f"{mid}#{index}"


def load_queries(path) -> dict[str, list[dict]]:
    """molecule_id -> its query spectra (in file order) with the fields the model inputs need."""
    t = pq.read_table(path, columns=QUERY_COLUMNS)
    mz_col, it_col = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
    off = mz_col.offsets.to_numpy()
    fm, fi = mz_col.flatten().to_numpy(zero_copy_only=False), it_col.flatten().to_numpy(zero_copy_only=False)
    cols = {c: t.column(c).to_pylist() for c in ("molecule_id", "adduct", "precursor_mz", "instrument_type", "collision_energy_ev")}
    out: dict[str, list[dict]] = {}
    for i in range(t.num_rows):
        out.setdefault(cols["molecule_id"][i], []).append({"mz": fm[off[i]:off[i + 1]], "it": fi[off[i]:off[i + 1]], "precursor": cols["precursor_mz"][i],
                                                            "adduct": cols["adduct"][i], "instrument": cols["instrument_type"][i], "energies": cols["collision_energy_ev"][i]})
    return out


def combine_scores(sims: np.ndarray, combine: str) -> np.ndarray:
    """(n_spectra, n_candidates) cosines -> one score per candidate."""
    if combine == "max":
        return sims.max(axis=0)
    if combine == "mean":
        return sims.mean(axis=0)
    raise ValueError(combine)


def rank_candidates(sims: np.ndarray, keys: np.ndarray, combine: str, limit: int = MAX_GUESSES) -> list[str]:
    """The candidate keys best first (ties by stable order), at most `limit`."""
    if len(keys) == 0:
        return []
    s = combine_scores(sims, combine)
    order = np.argsort(-s, kind="stable")[:limit]
    return [str(k) for k in keys[order]]


def embed_queries(model: PairModel, specs: list[dict], device, tokens_unknown: bool = False, batch_size: int = 128) -> np.ndarray:
    """Query spectrum embeddings (n, d); with `tokens_unknown` the energy and instrument tokens are forced to unknown."""
    def batches():
        for i in range(0, len(specs), batch_size):
            c = specs[i:i + batch_size]
            b = query_batch([s["mz"] for s in c], [s["it"] for s in c], [s["precursor"] for s in c], [s["adduct"] for s in c], [s["instrument"] for s in c], [s["energies"] for s in c])
            yield b.tokens_unknown() if tokens_unknown else b
    return embed_batches(model, batches(), device)


def library_first_order(keys: list[str], library_keys: set, rng: np.random.Generator, limit: int = MAX_GUESSES) -> list[str]:
    """The anchor: library members first, random within each group."""
    if not keys:
        return []
    score = np.fromiter((k in library_keys for k in keys), float, len(keys)) + 0.5 * rng.random(len(keys))
    return [keys[j] for j in np.argsort(-score, kind="stable")[:limit]]


def rank_queries(model: PairModel, queries: dict, pool: PoolArrays, combines=COMBINES, forbidden: set | None = None, ppm: float = PPM,
                 pool_embeddings: PoolEmbeddings | None = None, fingerprints_path=None, device="cpu", processes: int = 8, log=print,
                 tokens_unknown: bool = True, library_keys: set | None = None, drop_keys: set | None = None, answer_key: dict | None = None,
                 polarity_split: bool = False, single_spectra: bool = False) -> tuple[dict, dict]:
    """{row: {molecule_id: ranked keys}} for every query molecule (the rows of the module docstring), and the counts of
    the run. Every row ranks the same windows from the same candidate embeddings. `library_keys` adds the library-first
    anchor and the spectrum-blind control; `drop_keys` adds the rows on windows without those candidates (the blind
    control among them); `answer_key` (molecule_id -> key) counts the answers found in their window (`answer_in_window`,
    and `answer_in_window_after_drop`), the coverage every row is bounded by; `polarity_split` adds the
    `<combine>_positive_only` and `<combine>_negative_only` rows, which hold only the molecules whose spectra carry both
    polarities (each over that polarity's spectra alone); `single_spectra` (with `polarity_split`) adds the
    `spectrum_alone` row: every spectrum of those molecules ranking the window alone, keyed single_id(molecule, index)."""
    if single_spectra and not polarity_split:
        raise ValueError("single_spectra ranks the spectra of the both-mode molecules, which polarity_split finds")
    forbidden = forbidden or set()
    anchors = library_keys is not None
    t0 = time.time()
    ids = list(queries)
    specs = [s for mid in ids for s in queries[mid]]
    spec_emb = {"given": embed_queries(model, specs, device)}
    if tokens_unknown:
        spec_emb["unknown"] = embed_queries(model, specs, device, tokens_unknown=True)
    counts = {"molecules": len(ids), "spectra": len(specs), "embed_spectra_s": round(time.time() - t0, 1)}
    log(f"embedded {len(specs):,} query spectra of {len(ids):,} molecules, {len(spec_emb)} token settings ({counts['embed_spectra_s']} s)")
    # the windows and the candidate embeddings
    t0 = time.time()
    masses = np.array([float(np.median([neutral_mass(s["precursor"], s["adduct"]) for s in queries[mid]])) for mid in ids])
    lo, hi = pool.window_bounds(masses, ppm)
    cand_rows = np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])) if len(ids) else np.zeros(0, np.int64)
    cand_keys = [pool.keys[r] for r in cand_rows]
    if pool_embeddings is not None:
        vec, ok = pool_embeddings.get(cand_keys)
        emb_of = dict(zip([k for k, o in zip(cand_keys, ok) if o], vec))
        counts["candidates_without_embedding"] = int((~ok).sum())
    else:
        fps = ensure_fingerprints(fingerprints_path or FINGERPRINTS / "pool_scoring.parquet", cand_keys, [pool.smiles[r] for r in cand_rows], processes, log)
        present = [k for k in cand_keys if k in fps]
        emb_of = dict(zip(present, embed_structures(model, fps, present, device=device)))
        counts["candidates_without_embedding"] = len(cand_keys) - len(present)
    counts.update({"candidates": len(cand_keys), "embed_structures_s": round(time.time() - t0, 1)})
    log(f"embedded {len(emb_of):,} window candidates ({counts['candidates_without_embedding']} without a fingerprint; {counts['embed_structures_s']} s)")
    # ranking
    rows = [c for c in combines] + ([f"{c}_tokens_unknown" for c in combines] if tokens_unknown else [])
    rows += ["library_first", "spectrum_blind"] if anchors else []
    rows += [f"{c}_drop_visible" for c in combines] if drop_keys is not None else []
    rows += ["spectrum_blind_drop_visible"] if anchors and drop_keys is not None else []
    rows += [f"{c}_{p}_only" for c in combines for p in POLARITIES] if polarity_split else []
    rows += [SINGLE_ROW] if single_spectra else []
    out = {r: {} for r in rows}
    mean_query = spec_emb["given"].mean(0) if len(specs) else None
    if mean_query is not None:
        mean_query = mean_query / max(float(np.linalg.norm(mean_query)), 1e-12)
    rng = np.random.default_rng(0)
    start, empty, dropped, emptied, in_window, in_window_after_drop = 0, 0, 0, 0, 0, 0
    both_mode, both_spectra = 0, {p: 0 for p in POLARITIES}
    for i, mid in enumerate(ids):
        n = len(queries[mid])
        s_given = spec_emb["given"][start:start + n]
        s_unknown = spec_emb["unknown"][start:start + n] if tokens_unknown else None
        start += n
        keys = [k for k in pool.keys[lo[i]:hi[i]] if k in emb_of and k not in forbidden]
        if answer_key is not None:
            found = answer_key.get(mid) in set(keys)
            in_window += found
            in_window_after_drop += found and (drop_keys is None or answer_key.get(mid) not in drop_keys)
        # the both-mode molecules: a spectrum per polarity at least; their single-polarity rows hold no other molecule
        sides = None
        if polarity_split:
            pol = np.array([adduct_polarity(s["adduct"]) for s in queries[mid]], dtype=object)
            sides = {p: pol == p for p in POLARITIES}
            if all(m.any() for m in sides.values()):
                both_mode += 1
                for p in POLARITIES:
                    both_spectra[p] += int(sides[p].sum())
            else:
                sides = None
        if not keys:
            empty += 1
            for r in rows:
                if r == SINGLE_ROW:
                    out[r].update({single_id(mid, j): [] for j in range(n)} if sides is not None else {})
                elif polarity_row(r) is None or sides is not None:
                    out[r][mid] = []
            continue
        cand = np.stack([emb_of[k] for k in keys])
        key_arr = np.array(keys, dtype=object)
        sims = s_given @ cand.T
        for c in combines:
            out[c][mid] = rank_candidates(sims, key_arr, c)
        if sides is not None:
            for c in combines:
                for p in POLARITIES:
                    out[f"{c}_{p}_only"][mid] = rank_candidates(sims[sides[p]], key_arr, c)
            if single_spectra:
                for j in range(n):  # one spectrum: max and mean give the same order
                    out[SINGLE_ROW][single_id(mid, j)] = rank_candidates(sims[j:j + 1], key_arr, "max")
        if tokens_unknown:
            sims_u = s_unknown @ cand.T
            for c in combines:
                out[f"{c}_tokens_unknown"][mid] = rank_candidates(sims_u, key_arr, c)
        if anchors:
            out["library_first"][mid] = library_first_order(keys, library_keys, rng)
            out["spectrum_blind"][mid] = rank_candidates((cand @ mean_query)[None, :], key_arr, "max")
        if drop_keys is not None:
            keep = np.fromiter((k not in drop_keys for k in keys), bool, len(keys))
            dropped += int((~keep).sum())
            emptied += int(not keep.any())
            for c in combines:
                out[f"{c}_drop_visible"][mid] = rank_candidates(sims[:, keep], key_arr[keep], c)
            if anchors:
                out["spectrum_blind_drop_visible"][mid] = rank_candidates((cand[keep] @ mean_query)[None, :], key_arr[keep], "max")
    counts["empty_windows"] = empty
    if polarity_split:
        counts.update({"polarity_both_molecules": both_mode, "polarity_both_spectra": both_spectra})
    if answer_key is not None:
        counts["answer_in_window"] = in_window
    if drop_keys is not None:
        counts.update({"dropped_visible_candidates": dropped, "windows_emptied_by_drop": emptied})
        if answer_key is not None:
            counts["answer_in_window_after_drop"] = in_window_after_drop
    return out, counts


def submissions_from_ranks(ranked: dict, smiles_of: dict) -> dict:
    return {mid: ([smiles_of[k] for k in keys[:MAX_GUESSES] if k in smiles_of] or [FALLBACK_GUESS]) for mid, keys in ranked.items()}


def wrong_guess_share(ranked: dict, answer_key: dict, slice_of: dict, members: set, top: int = TOP_WRONG) -> dict:
    """The share of a ranking's first `top` wrong guesses (the answer's key removed) that belong to `members`, averaged
    over the molecules with at least one wrong guess, overall and per benchmark slice."""
    per_slice: dict[str, list[float]] = {}
    for mid, keys in ranked.items():
        wrong = [k for k in keys if k != answer_key.get(mid)][:top]
        if not wrong or mid not in slice_of:
            continue
        per_slice.setdefault(slice_of[mid], []).append(float(np.mean([k in members for k in wrong])))
    every = [v for vals in per_slice.values() for v in vals]
    return {"overall": {"share": float(np.mean(every)) if every else None, "n": len(every)},
            "slices": {s: {"share": float(np.mean(v)), "n": len(v)} for s, v in sorted(per_slice.items())}}


def subset_scores(per: pd.DataFrame, ids: set) -> dict:
    """The scorer's per-molecule table restricted to `ids`: n, MRR@25 with its bootstrap interval, hit@1, hit@25."""
    from benchmark.scorer import bootstrap_ci
    sub = per[per["molecule_id"].astype(str).isin(ids)]
    r = sub["rank"].to_numpy()
    if len(sub) == 0:
        return {"n": 0}
    return {"n": int(len(sub)), "mrr": float(sub["rr"].mean()), "mrr_ci95": list(bootstrap_ci(sub["rr"].to_numpy())),
            "hit@1": float((r == 1).mean()), "hit@25": float(((r >= 1) & (r <= 25)).mean())}


def rank_table(ranked: dict, answers: pd.DataFrame, smiles_of: dict, processes: int = 8) -> pd.DataFrame:
    """The scorer's per-molecule rank table (benchmark.scorer.rank_submission) of a ranking over the molecules of
    `answers` only, without a submission file: the way a subset is scored when a tier submission would count the
    molecules outside it as misses."""
    from benchmark.scorer import rank_submission
    subs = submissions_from_ranks(ranked, smiles_of)
    df = pd.DataFrame({"molecule_id": list(subs), "smiles": [";".join(g) for g in subs.values()]})
    return rank_submission(df, answers, processes)


def polarity_split_scores(ranked: dict[str, dict], per_tables: dict[str, pd.DataFrame], answers: pd.DataFrame, smiles_of: dict, combines=COMBINES,
                          processes: int = 8) -> dict:
    """The polarity split per combine, over the molecules whose queries carry both polarities (the molecules of the
    `<combine>_positive_only` row): the scores of the positive-mode spectra alone, the negative-mode spectra alone and
    all spectra (the `<combine>` table restricted to them), each as n, MRR@25 with its bootstrap interval, hit@1 and
    hit@25 (subset_scores); the paired differences (benchmark.scorer.paired_difference) positive minus negative, all
    minus positive and all minus negative; and the per-molecule reciprocal ranks, so that two runs can be paired."""
    from benchmark.scorer import paired_difference
    answers = answers.copy()
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    out = {}
    for c in combines:
        if f"{c}_positive_only" not in ranked:
            continue
        ids = sorted(ranked[f"{c}_positive_only"])
        ans = answers[answers["molecule_id"].isin(ids)]
        tables = {p: rank_table(ranked[f"{c}_{p}_only"], ans, smiles_of, processes) for p in POLARITIES}
        tables["all"] = per_tables[c][per_tables[c]["molecule_id"].astype(str).isin(ids)]
        tables = {k: t.assign(molecule_id=t["molecule_id"].astype(str)).sort_values("molecule_id").reset_index(drop=True) for k, t in tables.items()}
        rr = {k: dict(zip(t["molecule_id"], t["rr"])) for k, t in tables.items()}
        mols = [m for m in ids if all(m in rr[k] for k in tables)]
        out[c] = {"n": len(mols), **{k: subset_scores(t, set(mols)) for k, t in tables.items()},
                  "paired": {"positive_minus_negative": paired_difference(tables["positive"], tables["negative"]),
                             "all_minus_positive": paired_difference(tables["all"], tables["positive"]),
                             "all_minus_negative": paired_difference(tables["all"], tables["negative"])},
                  "per_molecule": {"molecule_id": mols, **{k: [float(rr[k][m]) for m in mols] for k in tables}}}
    return out


def single_spectrum_table(ranked_single: dict, queries: dict, answers: pd.DataFrame, smiles_of: dict, processes: int = 8) -> pd.DataFrame:
    """One row per spectrum of the spectrum_alone row: molecule_id, the spectrum's index among the molecule's query
    spectra, its polarity, adduct and number of peaks (as in the query file), and the rank (0 = miss) and reciprocal
    rank of the molecule's answer when the window is ranked by that spectrum alone, by the scorer's rule
    (benchmark.scorer.rank_submission over the molecule's answer repeated once per spectrum)."""
    ids = list(ranked_single)
    mids, idx = [i.rsplit("#", 1)[0] for i in ids], [int(i.rsplit("#", 1)[1]) for i in ids]
    smiles = dict(zip(answers["molecule_id"].astype(str), answers["smiles"]))
    per = rank_table(ranked_single, pd.DataFrame({"molecule_id": ids, "smiles": [smiles[m] for m in mids]}), smiles_of, processes)
    per = per.assign(molecule_id=per["molecule_id"].astype(str)).set_index("molecule_id").loc[ids]
    specs = [queries[m][j] for m, j in zip(mids, idx)]
    out = pd.DataFrame({"molecule_id": mids, "index": idx, "polarity": [adduct_polarity(s["adduct"]) for s in specs], "adduct": [s["adduct"] for s in specs],
                        "n_peaks": [len(s["mz"]) for s in specs], "rank": per["rank"].to_numpy(), "rr": per["rr"].to_numpy()})
    return out.sort_values(["molecule_id", "index"], kind="stable").reset_index(drop=True)


def draw_spectra(mid: str, sides: dict[str, list[int]], draw: int) -> dict[str, int]:
    """Draw `draw` for molecule `mid`: one spectrum index per polarity, uniform among that polarity's spectra (`sides`:
    polarity -> the indices), from a generator seeded by (draw, crc32 of the molecule id). The same molecule gets the same
    spectra in every run and whatever the other molecules are; the draws are independent of each other."""
    rng = np.random.default_rng([draw, zlib.crc32(str(mid).encode())])
    return {p: int(sides[p][rng.integers(len(sides[p]))]) for p in POLARITIES}


def peak_bin_label(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi}" if hi is not None else f">={lo}"


def one_spectrum_scores(spec: pd.DataFrame, polarity: dict, draws: int) -> dict:
    """The count-controlled polarity split over the both-mode molecules of `spec` (single_spectrum_table): one spectrum
    per polarity per molecule, so the two sides have the same count and max and mean coincide.

    - `positive_one`, `negative_one`: for each of `draws` draws (draw_spectra, draws 0..draws-1) the drawn spectrum's
      reciprocal rank; each molecule's reciprocal ranks (and hits) averaged over the draws, then n, MRR@25 with its
      bootstrap interval, hit@1 and hit@25 over the molecules; `paired.positive_minus_negative` is
      benchmark.scorer.paired_difference of the averaged values.
    - `per_draw`: each draw's own MRR@25 and hit@1 per side and its paired gap; `per_draw_gap_spread` their mean, sd,
      minimum and maximum (the mean of the per-draw gaps equals the averaged gap).
    - `every_spectrum`: the limit of infinitely many draws, each molecule's reciprocal rank averaged over all its spectra
      of that polarity, scored and paired the same way.
    - `by_adduct`: per adduct, over the molecules with a spectrum of it, the reciprocal rank averaged over those spectra
      (a draw restricted to that adduct, without the draw noise) against the same molecules' other polarity averaged over
      all its spectra (`every_spectrum`), paired as positive minus negative.
    - `by_peaks`: per polarity and peak-count bin (PEAK_BINS), the mean reciprocal rank over the spectra in the bin, with a
      bootstrap interval over spectra (not clustered by molecule); and each polarity's median peak count.
    - `count_control`: per combine of `polarity` (polarity_split_scores), on the molecules of both: the all-spectra gap
      (positive alone minus negative alone, `<combine>_<polarity>_only`), the one-spectrum gap, the paired difference of
      the per-molecule gaps (all minus one), the share of the all-spectra gap that one spectrum per side removes
      (1 - one gap / all gap), and each side's one-spectrum reading against its all-spectra reading.
    - `per_molecule` (the averaged and the every-spectrum reciprocal ranks) and `per_spectrum` (the table without rr),
      so that runs can be paired and everything recomputed."""
    from benchmark.scorer import bootstrap_ci, paired_difference
    if draws < 1:
        raise ValueError("draws must be at least 1")
    spec = spec.assign(molecule_id=spec["molecule_id"].astype(str))
    groups = {m: g for m, g in spec.groupby("molecule_id", sort=True)}
    mols = list(groups)
    sides = {m: {p: g.loc[g["polarity"] == p, "index"].tolist() for p in POLARITIES} for m, g in groups.items()}
    if any(not sides[m][p] for m in mols for p in POLARITIES):
        raise ValueError("every molecule of the one-spectrum split needs a spectrum of each polarity")
    rank_of = {(m, int(i)): (int(rk), float(rr)) for m, i, rk, rr in zip(spec["molecule_id"], spec["index"], spec["rank"], spec["rr"])}

    def table(ids, values) -> pd.DataFrame:
        return pd.DataFrame({"molecule_id": list(ids), "rr": [float(v) for v in values]})

    def scores(rr, hit1, hit25) -> dict:
        rr = np.asarray(rr, float)
        return {"n": int(len(rr)), "mrr": float(rr.mean()), "mrr_ci95": list(bootstrap_ci(rr)), "hit@1": float(np.mean(hit1)), "hit@25": float(np.mean(hit25))}

    picks = [[draw_spectra(m, sides[m], d) for m in mols] for d in range(draws)]
    rank = {p: np.array([[rank_of[(m, pk[p])][0] for m, pk in zip(mols, picks[d])] for d in range(draws)], int).reshape(draws, len(mols)) for p in POLARITIES}
    rr = {p: np.array([[rank_of[(m, pk[p])][1] for m, pk in zip(mols, picks[d])] for d in range(draws)], float).reshape(draws, len(mols)) for p in POLARITIES}
    per_draw = [{"draw": d, **{f"{p}_one": {"mrr": float(rr[p][d].mean()), "hit@1": float((rank[p][d] == 1).mean())} for p in POLARITIES},
                 "positive_minus_negative": paired_difference(table(mols, rr["positive"][d]), table(mols, rr["negative"][d]))} for d in range(draws)]
    avg = {p: rr[p].mean(axis=0) for p in POLARITIES}
    gaps = np.array([x["positive_minus_negative"]["difference"] for x in per_draw])
    out = {"draws": draws, "draw_seeds": "numpy default_rng([draw, zlib.crc32(molecule_id)]) for draw 0..draws-1 (score.draw_spectra)",
           "note": "one spectrum per polarity: max and mean coincide, so these are the max_<polarity>_one and mean_<polarity>_one rows at once",
           "n": len(mols), "spectra": {p: int((spec["polarity"] == p).sum()) for p in POLARITIES},
           **{f"{p}_one": scores(avg[p], (rank[p] == 1).mean(axis=0), ((rank[p] >= 1) & (rank[p] <= 25)).mean(axis=0)) for p in POLARITIES},
           "paired": {"positive_minus_negative": paired_difference(table(mols, avg["positive"]), table(mols, avg["negative"]))},
           "per_draw": per_draw,
           "per_draw_gap_spread": {"mean": float(gaps.mean()), "sd": float(gaps.std(ddof=1)) if draws > 1 else 0.0, "min": float(gaps.min()), "max": float(gaps.max())}}
    # the limit of infinitely many draws: every spectrum of the side alone, averaged per molecule
    every_rank = {p: [[rank_of[(m, i)][0] for i in sides[m][p]] for m in mols] for p in POLARITIES}
    every = {p: np.array([np.mean([rank_of[(m, i)][1] for i in sides[m][p]]) for m in mols]) for p in POLARITIES}
    out["every_spectrum"] = {**{p: scores(every[p], [np.mean([r == 1 for r in rs]) for rs in every_rank[p]], [np.mean([1 <= r <= 25 for r in rs]) for rs in every_rank[p]])
                                for p in POLARITIES},
                             "paired": {"positive_minus_negative": paired_difference(table(mols, every["positive"]), table(mols, every["negative"]))}}
    every_of = {p: dict(zip(mols, every[p])) for p in POLARITIES}
    by_adduct = {}
    for adduct, g in spec.groupby("adduct", sort=True):
        pol = adduct_polarity(adduct)
        other = "negative" if pol == "positive" else "positive"
        per = g.assign(hit1=g["rank"] == 1, hit25=(g["rank"] >= 1) & (g["rank"] <= 25)).groupby("molecule_id", sort=True)[["rr", "hit1", "hit25"]].mean()
        ms, rr_a = per.index.tolist(), per["rr"].to_numpy()
        t_a, t_o = table(ms, rr_a), table(ms, [every_of[other][m] for m in ms])
        by_adduct[adduct] = {"polarity": pol, "spectra": int(len(g)), "molecules": len(ms),
                             **{k: v for k, v in scores(rr_a, per["hit1"].to_numpy(), per["hit25"].to_numpy()).items() if k != "n"},
                             f"{other}_every_mrr": float(t_o["rr"].mean()),
                             "positive_minus_negative": paired_difference(t_a, t_o) if pol == "positive" else paired_difference(t_o, t_a)}
    out["by_adduct"] = by_adduct
    by_peaks = {}
    for p in POLARITIES:
        s = spec[spec["polarity"] == p]
        by_peaks[p] = {"median_peaks": float(s["n_peaks"].median()), "bins": {}}
        for lo, hi in PEAK_BINS:
            b = s[(s["n_peaks"] >= lo) & ((s["n_peaks"] <= hi) if hi is not None else True)]
            by_peaks[p]["bins"][peak_bin_label(lo, hi)] = ({"spectra": int(len(b)), "molecules": int(b["molecule_id"].nunique()), "mrr": float(b["rr"].mean()),
                                                           "mrr_ci95": list(bootstrap_ci(b["rr"].to_numpy())), "hit@1": float((b["rank"] == 1).mean())}
                                                          if len(b) else {"spectra": 0, "molecules": 0})
    out["by_peaks"] = by_peaks
    avg_of = {p: dict(zip(mols, avg[p])) for p in POLARITIES}
    count_control = {}
    for c, r in polarity.items():
        pm = r["per_molecule"]
        all_of = {p: dict(zip(pm["molecule_id"], pm[p])) for p in POLARITIES}
        common = [m for m in mols if m in all_of["positive"]]
        gap_all = paired_difference(table(common, [all_of["positive"][m] for m in common]), table(common, [all_of["negative"][m] for m in common]))
        gap_one = paired_difference(table(common, [avg_of["positive"][m] for m in common]), table(common, [avg_of["negative"][m] for m in common]))
        count_control[c] = {"n": len(common), "all_gap": gap_all, "one_gap": gap_one,
                            "all_gap_minus_one_gap": paired_difference(table(common, [all_of["positive"][m] - all_of["negative"][m] for m in common]),
                                                                       table(common, [avg_of["positive"][m] - avg_of["negative"][m] for m in common])),
                            "share_of_gap_removed": (1 - gap_one["difference"] / gap_all["difference"]) if gap_all["difference"] else None,
                            **{f"{p}_one_minus_{p}_all": paired_difference(table(common, [avg_of[p][m] for m in common]), table(common, [all_of[p][m] for m in common]))
                               for p in POLARITIES}}
    out["count_control"] = count_control
    out["per_molecule"] = {"molecule_id": mols, **{f"{p}_one": avg[p].tolist() for p in POLARITIES}, **{f"{p}_every": every[p].tolist() for p in POLARITIES}}
    out["per_spectrum"] = {k: spec[k].tolist() for k in ("molecule_id", "index", "polarity", "adduct", "n_peaks", "rank")}
    return out


def blind_control_of(row: str) -> str | None:
    """The spectrum-blind row a model row is read against (the control on the same windows): None for the rows that
    read no spectrum themselves and for the polarity and single-spectrum rows, which hold a subset."""
    if row in CONTROL_ROWS or subset_row(row):
        return None
    return "spectrum_blind_drop_visible" if row.endswith("_drop_visible") else "spectrum_blind"


def blind_gains(per_tables: dict[str, pd.DataFrame], linked: set) -> dict[str, dict]:
    """{model row: gain over the blind control}: the paired bootstrap difference in MRR@25 between the row and its
    control over the molecules both scored (benchmark.scorer.paired_difference: n, difference, ci95, share_positive),
    overall and on the biology-linked subset. Rows whose control is not among the tables are left out."""
    from benchmark.scorer import paired_difference
    out = {}
    for row, per in per_tables.items():
        control = blind_control_of(row)
        if control is None or control not in per_tables:
            continue
        ctrl = per_tables[control]
        sub_row, sub_ctrl = (t[t["molecule_id"].astype(str).isin(linked)] for t in (per, ctrl))
        out[row] = {"control": control, "overall": paired_difference(per, ctrl), "linked_subset": paired_difference(sub_row, sub_ctrl)}
    return out


def linked_answer_ids(answers: pd.DataFrame, pool_path, cache_path, log=print) -> set[str]:
    """The molecule_ids of the answers whose pool row has any flag other than in_coconut and in_library (the molecules
    tier A would hold through PubChem's biology links alone), from `cache_path` when it exists, else derived from the
    pool's tier-A rows and cached, one id per line."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return {line.strip() for line in cache_path.read_text().split("\n") if line.strip()}
    t0 = time.time()
    f = pq.ParquetFile(pool_path)
    flags = [n for n, ty in zip(f.schema_arrow.names, f.schema_arrow.types) if pa.types.is_boolean(ty) and n not in MEMBERSHIP_FLAGS]
    filters = [("tier", "=", "A")] if "tier" in f.schema_arrow.names else None
    t = pq.read_table(pool_path, columns=["molecule_key"] + flags, filters=filters)
    linked = np.zeros(t.num_rows, bool)
    for c in flags:
        linked |= t.column(c).to_numpy(zero_copy_only=False)
    keys = t.column("molecule_key").to_pylist()
    linked_keys = {k for k, l in zip(keys, linked) if l}
    ids = {str(mid) for mid, key in zip(answers["molecule_id"], answers["molecule_key"]) if key in linked_keys}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text("\n".join(sorted(ids)) + ("\n" if ids else ""))
    log(f"biology-linked answers: {len(ids):,} of {len(answers):,} (flags {', '.join(flags)}; {time.time() - t0:.1f} s; cached to {cache_path})")
    return ids


def visible_library_keys(tier: int, condition: str, library_path, cache_dir, log=print) -> set[str]:
    """The molecule keys with at least one library row visible under the condition (benchmark.conditions.library_mask
    over the cleaned table), from `cache_dir`/visible_library_t<tier>_<condition>.txt when it exists, else derived and
    cached. For class 2 that is every library molecule except the tier's hidden answers."""
    import hashlib
    from benchmark.conditions import library_mask, twin_observation_keys
    twins = sorted(twin_observation_keys(tier))  # the twin rule (benchmark/peak_hash.py) changes the set: a cache of its own
    tag = f"_twins{hashlib.md5(' '.join(twins).encode()).hexdigest()[:8]}" if twins else ""
    cache = Path(cache_dir) / f"visible_library_t{tier}_{condition}{tag}.txt"
    if cache.exists():
        return {line.strip() for line in cache.read_text().split("\n") if line.strip()}
    t0 = time.time()
    t = pq.read_table(library_path, columns=["molecule_key", "observation_key"])
    keys = t.column("molecule_key").to_pylist()
    visible = library_mask(keys, t.column("observation_key").to_pylist(), tier, condition)
    out = {k for k, v in zip(keys, visible) if v}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(sorted(out)) + ("\n" if out else ""))
    log(f"visible library under t{tier} {condition}: {len(out):,} molecules with a visible row ({time.time() - t0:.1f} s; cached to {cache})")
    return out


def score(tier: int, condition: str, checkpoint, combines=COMBINES, pool_tiers: str = "A", pool_path=POOL, pool_embeddings=None, label: str | None = None,
          device: str = "auto", processes: int = 8, ppm: float = PPM, log=print, drop_visible: bool = False, split_polarity: bool = False,
          polarity_draws: int = 0) -> dict:
    """The benchmark run: submissions, scores, and the record appended to results/ranker/<run>.json. `polarity_draws`
    (with `split_polarity`) adds the count-controlled split over that many draws (one_spectrum_scores)."""
    from benchmark import run as bench_run
    from benchmark.conditions import hidden_candidate_keys
    from benchmark.run import answers, one_line, score_file
    if condition != "class2":
        raise ValueError("the ranker is scored on class2 only (class 1 is the library search's job; class 3 is not meaningful for a pool ranker)")
    if polarity_draws and not split_polarity:
        raise ValueError("polarity_draws needs split_polarity")
    t0 = time.time()
    dev = resolve_device(device)
    model, record = PairModel.load(checkpoint, dev)
    run = label or record.get("config", {}).get("run_name") or Path(checkpoint).parent.name
    log(f"checkpoint {checkpoint}: run {run}, epoch {record.get('extra', {}).get('epoch')}, device {dev}, bf16 autocast {amp_enabled(model.mixed_precision, dev)}")
    pool_table = load_pool(pool_path, pool_tiers, BUILD, log)
    pool = PoolArrays(pool_table)
    smiles_of = dict(zip(pool.keys, pool.smiles))
    queries = load_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
    emb = PoolEmbeddings.read(pool_embeddings, structure_digest(model)) if pool_embeddings else None
    library_keys, e180 = library_key_sets(LIBRARY, BUILD, log)
    drop = visible_library_keys(tier, condition, LIBRARY, BUILD, log) if drop_visible else None
    ans = answers(tier)
    answer_key = dict(zip(ans["molecule_id"].astype(str), ans["molecule_key"]))
    slice_of = dict(zip(ans["molecule_id"].astype(str), ans["slice"]))
    ranked, counts = rank_queries(model, queries, pool, combines, hidden_candidate_keys(tier, condition), ppm, emb,
                                  FINGERPRINTS / f"pool_{pool_tiers}.parquet", dev, processes, log, library_keys=library_keys, drop_keys=drop, answer_key=answer_key,
                                  polarity_split=split_polarity, single_spectra=polarity_draws > 0)
    log(f"the answer is in its window for {counts['answer_in_window']:,} of {counts['molecules']:,} molecules ({counts['empty_windows']} windows empty)"
        + (f", {counts['answer_in_window_after_drop']:,} after the drop" if drop_visible else ""))
    linked = linked_answer_ids(ans, pool_path, BUILD / f"linked_answers_t{tier}.txt", log)
    counts["linked_answers"] = len(linked)
    results, per_tables = {}, {}
    for row in ranked:
        if subset_row(row):  # a subset of the molecules or single spectra: scored below as rank tables, never as a tier submission
            continue
        lab = f"ranker_{run}_{row}@pool{pool_tiers}"
        path = BUILD / "submissions" / f"{lab}_t{tier}_{condition}.csv"
        write_submission(submissions_from_ranks(ranked[row], smiles_of), path)
        s, per = score_file(tier, condition, path, lab, processes)
        per_tables[row] = per
        e180_share = wrong_guess_share(ranked[row], answer_key, slice_of, e180)
        sub = subset_scores(per, linked)
        log(one_line(s) + f"  linked subset MRR {sub.get('mrr', float('nan')):.3f} (n {sub['n']})  e180 in top-5 wrong "
            + " ".join(f"{k} {v['share']:.3f}" for k, v in e180_share["slices"].items()))
        results[row] = {"mrr": s["mrr"], "mrr_ci95": s["mrr_ci95"], "hit@1": s["hit@1"], "hit@25": s["hit@25"], "formula_top1": s["formula_top1"], "n": s["n"],
                        "slices": {k: v for k, v in s["slices"].items() if k in ("ion_modes", "mass_bin", "slice")}, "submission": str(path), "row": row,
                        "combine": row.split("_")[0] if row.split("_")[0] in combines else None, "e180_top5_wrong_share": e180_share, "linked_subset": sub}
    for row, gain in blind_gains(per_tables, linked).items():
        results[row]["gain_over_blind"] = gain
        o, l = gain["overall"], gain["linked_subset"]
        log(f"{row:28s} gain over {gain['control']}: {o['difference']:+.4f} [{o['ci95'][0]:+.4f}, {o['ci95'][1]:+.4f}] (n {o['n']:,}, share positive {o['share_positive']:.2f}); "
            f"linked subset {l['difference']:+.4f} [{l['ci95'][0]:+.4f}, {l['ci95'][1]:+.4f}] (n {l['n']:,})")
    polarity = None
    if split_polarity:
        polarity = polarity_split_scores(ranked, per_tables, ans, smiles_of, combines, processes)
        for c, v in polarity.items():
            d = v["paired"]["positive_minus_negative"]
            log(f"{c}: both-mode molecules (n {v['n']:,}): positive alone MRR {v['positive']['mrr']:.3f}, negative alone {v['negative']['mrr']:.3f}, all spectra {v['all']['mrr']:.3f}; "
                f"positive minus negative {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] (share positive {d['share_positive']:.2f})")
        one = None
        if polarity_draws:
            one = one_spectrum_scores(single_spectrum_table(ranked[SINGLE_ROW], queries, ans, smiles_of, processes), polarity, polarity_draws)
            d, s = one["paired"]["positive_minus_negative"], one["per_draw_gap_spread"]
            log(f"one spectrum per polarity (n {one['n']:,}, {polarity_draws} draws averaged): positive {one['positive_one']['mrr']:.3f}, negative {one['negative_one']['mrr']:.3f}; "
                f"positive minus negative {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] (share positive {d['share_positive']:.2f}); "
                f"per-draw gaps {s['min']:+.4f} to {s['max']:+.4f} (sd {s['sd']:.4f})")
            for c, v in one["count_control"].items():
                log(f"{c}: all-spectra gap {v['all_gap']['difference']:+.4f}, one-spectrum gap {v['one_gap']['difference']:+.4f}, "
                    f"all minus one {v['all_gap_minus_one_gap']['difference']:+.4f} [{v['all_gap_minus_one_gap']['ci95'][0]:+.4f}, {v['all_gap_minus_one_gap']['ci95'][1]:+.4f}]")
        bench_run.RESULTS.mkdir(parents=True, exist_ok=True)
        polarity_path = bench_run.RESULTS / f"ranker_{run}_polarity@pool{pool_tiers}_t{tier}_{condition}.json"
        doc = {"tier": tier, "condition": condition, "run": run, "checkpoint": str(checkpoint), "pool_tiers": pool_tiers,
               "counts": {k: counts[k] for k in ("polarity_both_molecules", "polarity_both_spectra")}, "rows": polarity}
        if one is not None:
            doc["one_spectrum"] = one
        polarity_path.write_text(json.dumps(doc, indent=1) + "\n")
        log(f"polarity split written to {polarity_path}")
    counts["total_s"] = round(time.time() - t0, 1)
    record_path = RESULTS / f"{run}.json"
    rec = json.loads(record_path.read_text()) if record_path.exists() else {"run": run}
    rec.setdefault("benchmark", {}).update({f"t{tier}_{condition}_{row}": {**results[row], "counts": counts, "checkpoint": str(checkpoint)} for row in results})
    if polarity is not None:  # the record carries the scores and the paired differences; the per-molecule ranks are in the results/benchmark JSON
        rec["benchmark"][f"t{tier}_{condition}_polarity_split"] = {"rows": {c: {k: v for k, v in r.items() if k != "per_molecule"} for c, r in polarity.items()},
                                                                   "counts": {k: counts[k] for k in ("polarity_both_molecules", "polarity_both_spectra")},
                                                                   "checkpoint": str(checkpoint), "file": str(polarity_path)}
        if one is not None:  # the per-molecule and per-spectrum values are in the results/benchmark JSON
            rec["benchmark"][f"t{tier}_{condition}_polarity_one_spectrum"] = {**{k: v for k, v in one.items() if k not in ("per_molecule", "per_spectrum")},
                                                                             "checkpoint": str(checkpoint), "file": str(polarity_path)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"recorded under {record_path} ({counts['total_s']} s)")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", type=int, choices=(1, 2), required=True)
    ap.add_argument("--condition", default="class2")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--combine", nargs="+", default=list(COMBINES), choices=COMBINES)
    ap.add_argument("--pool", default=str(POOL))
    ap.add_argument("--pool-tiers", default="A")
    ap.add_argument("--pool-embeddings", default=None, help="stem of embed.py's output (…/pool_A_embeddings)")
    ap.add_argument("--label", default=None, help="the run name in the labels (default: the checkpoint's run)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--drop-visible-library", action="store_true", help="also score on windows without the candidates whose library spectra are visible under the condition")
    ap.add_argument("--split-polarity", action="store_true", help="also score the both-mode molecules on their positive-mode and negative-mode spectra alone")
    ap.add_argument("--polarity-draws", type=int, default=0, help="with --split-polarity: also score one spectrum per polarity, averaged over this many seeded draws")
    args = ap.parse_args()
    if args.polarity_draws and not args.split_polarity:
        ap.error("--polarity-draws needs --split-polarity")
    score(args.tier, args.condition, args.checkpoint, tuple(args.combine), args.pool_tiers, args.pool, args.pool_embeddings, args.label, args.device, args.processes,
          drop_visible=args.drop_visible_library, split_polarity=args.split_polarity, polarity_draws=args.polarity_draws)


if __name__ == "__main__":
    main()
