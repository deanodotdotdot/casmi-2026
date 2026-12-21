"""Known isomers of a molecule's top-20 formulas: how often the answer is among them, and how many there are.

One of the two sources the isomer stage can draw on (pipeline/docs/formula-to-isomers.md) is the known structures that
carry each shortlisted formula. This reading measures that source on the dev tiers (tier 1 without the final slice,
tier 2). The list of known structures is the table the legacy pipeline assembled (build/pool/pool.parquet, 93 M
structures; pool_formulas.py gives each its formula), used here only as that list:

  all    every structure of the table: COCONUT, the spectral libraries' molecules, and PubChem's organic
         single-component compounds of 150-1,200 Da
  bio    the 1.1 M of them with a biological annotation (COCONUT, a library molecule, or a PubChem compound with an
         organism or pathway link or an identifier in a metabolite database): the table's `tier` A

Per molecule, from its shortlist (shortlist.py):

  reach      is the answer's formula among the 20, and is the answer's structure known under that formula (a usable
             entry whose key is the answer's metric key, its InChIKey block or one of the benchmark's frozen aliases);
  the field  the known isomers of the 20 formulas, at every cut k <= 20; those of the answer's own formula; those of
             the formulas ranked above it; how many of the 20 formulas have a known isomer at all. The answer's own
             entries are left out of every count: the counts are of rivals.
  the legacy mass window, for comparison: the entries within 5 ppm of the molecule's consensus mass, with the `bio`
             ones out to 10 ppm (the legacy champion's candidate set), whether it holds the answer, and the share of
             its entries that carry the answer's formula or one of the 20; the same share among the `bio` entries
             within 5 ppm alone (the set the legacy ranker drew its hard negatives from).

A "usable" entry is a neutral single-component molecule over the ten elements that passes the formula stage's rules
(status 0 of pool_formulas.py). PubChem entries are keyed by PubChem's InChIKey block, so two entries can be one
structure under the competition's key (tautomers); the counts are of entries.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/known_isomers.py

Writes pipeline/results/formula_to_isomer/known_isomers_t{1,2}.csv (one row per molecule) and known_isomers.json (the readings by
set and mass band).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import mass_of, pack_keys, parse_formula, unpack_keys  # noqa: E402

RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"
BUILD = ROOT / "build" / "isomers"
KNOWN = ROOT / "build" / "pool" / "pool.parquet"
FINAL = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
BANDS = [157, 300, 500, 700, 900, 1200]
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]
KS = (1, 3, 5, 10, 20)
MASS_SLACK = 1.2e-3  # Da: a usable entry's exact mass is within 1 mDa of its formula's (pool_formulas.py)


def load_known():
    f = pq.ParquetFile(KNOWN)
    mass = f.read(columns=["exact_mass"]).column("exact_mass").to_numpy()
    if not (np.diff(mass) >= 0).all():
        raise RuntimeError("the table of known structures is not sorted by exact mass")
    bio = pc.equal(f.read(columns=["tier"]).column("tier"), "A").to_numpy(zero_copy_only=False)
    pf = pq.read_table(BUILD / "pool_formulas.parquet")
    key = pf.column("formula_key").to_numpy()
    status = pf.column("status").to_numpy()
    usable = status == 0
    if len(key) != len(mass):
        raise RuntimeError("pool_formulas.parquet is not aligned with the table of known structures")
    return f, mass, bio, key, usable, status


def answer_entries(f: pq.ParquetFile, wanted: set) -> pd.DataFrame:
    """The entries whose key is one of `wanted`, with their position and sources."""
    cols = ["molecule_key", "cid", "in_coconut", "in_library"]
    value_set = pa.array(sorted(wanted), pa.large_string())
    out, offset = [], 0
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=cols)
        hit = np.flatnonzero(pc.is_in(t.column("molecule_key"), value_set=value_set).to_numpy(zero_copy_only=False))
        if len(hit):
            d = t.take(pa.array(hit)).to_pandas()
            d["row"] = offset + hit
            out.append(d)
        offset += t.num_rows
    return pd.concat(out, ignore_index=True)


def isomers_of(mass: np.ndarray, key: np.ndarray, usable: np.ndarray, k: int) -> np.ndarray:
    """Positions of the usable entries carrying formula key k (the table is mass-sorted)."""
    m = float(mass_of(unpack_keys(np.array([k], np.uint64)))[0])
    lo, hi = np.searchsorted(mass, [m - MASS_SLACK, m + MASS_SLACK])
    return lo + np.flatnonzero((key[lo:hi] == np.uint64(k)) & usable[lo:hi])


def window(mass: np.ndarray, m: float, ppm: float) -> tuple[int, int]:
    return tuple(np.searchsorted(mass, [m * (1 - ppm * 1e-6), m * (1 + ppm * 1e-6)]))


def tier_frame(tier: int, known) -> pd.DataFrame:
    f, mass, bio, key, usable, status = known
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet")
    stage = pd.read_parquet(ROOT / "build" / "formula" / f"tier{tier}" / "molecules.parquet", columns=["molecule_id", "consensus_mass", "n_formulas"])
    ans = ans.merge(stage, on="molecule_id", how="inner")  # the stage's molecules: tier 1 without the final slice
    if tier == 1:
        if set(ans.molecule_id) & set(FINAL.read_text().split()):
            raise RuntimeError("final-slice molecules in the stage table")
        # the legacy benchmark's label of where a molecule is known once its own library entry is set aside:
        # A in the `bio` sources, B in PubChem only, 3 in neither PubChem nor COCONUT
        wb = pd.read_parquet(ROOT / "build" / "merge" / "features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates("molecule_id")
        ans = ans.merge(wb, on="molecule_id", how="left")
    else:
        ans["would_be"] = "A"  # tier 2 is drawn from COCONUT
    aliases = json.loads((ROOT / "legacy-pipeline" / "benchmark" / "frozen" / f"alias_keys_t{tier}.json").read_text())
    short = pd.read_parquet(BUILD / f"shortlist_t{tier}.parquet")
    by_mol = {m: g.sort_values("rank") for m, g in short.groupby("molecule_id", sort=False)}
    keys_of = {r.molecule_id: {r.molecule_key, r.inchikey14, *aliases.get(r.molecule_id, [])} for r in ans.itertuples()}
    entries = answer_entries(f, set().union(*keys_of.values()))
    entries_of_key = {k: g for k, g in entries.groupby("molecule_key", sort=False)}
    out = []
    for r in ans.itertuples():
        counts = parse_formula(r.molecular_formula)
        akey = int(pack_keys(counts)[0]) if counts is not None else None
        row = {"molecule_id": r.molecule_id, "tier": tier, "slice": r.slice, "would_be": r.would_be, "refs": r.refs,
               "exact_mass": r.exact_mass, "band": BAND_LABELS[min(int(np.searchsorted(BANDS, r.exact_mass, "right")) - 1, len(BAND_LABELS) - 1)],
               "consensus_mass": r.consensus_mass, "n_formulas": int(r.n_formulas)}
        mine = [entries_of_key[k] for k in keys_of[r.molecule_id] if k in entries_of_key]
        mine = pd.concat(mine) if mine else entries.iloc[:0]
        pos = mine.row.to_numpy(np.int64)
        good = pos[usable[pos] & (key[pos] == np.uint64(akey))] if akey is not None and len(pos) else pos[:0]
        why = ""  # a listed answer the formula lookup does not find: what its entries are filed as (pool_formulas.py's status)
        if len(pos) and not len(good):
            st = set(status[pos].tolist())
            why = "isotope_labelled" if 5 in st else "charged_or_other_element" if 2 in st else "other"
        row.update({"answer_entries": int(len(pos)), "answer_known_under_its_formula": bool(len(good)), "answer_not_under_its_formula_because": why,
                    "answer_in_pubchem": bool((mine.cid >= 0).any()), "answer_in_coconut": bool(mine.in_coconut.any())})
        g = by_mol.get(r.molecule_id)
        if g is None:  # the answer's formula is not enumerated: the molecule was not scored
            row.update({"method": "not_scored", "answer_formula_rank": np.nan, "answer_formula_in_top20": False})
            top, ranks = np.zeros(0, np.uint64), np.zeros(0)
        else:
            a = g[g.is_answer]
            row.update({"method": g.method.iloc[0], "answer_formula_rank": float(a["rank"].iloc[0]) if len(a) else np.nan,
                        "answer_formula_in_top20": bool(a.in_top20.any())})
            t = g[g.in_top20]
            top, ranks = t.formula_key.to_numpy(np.uint64), t["rank"].to_numpy()
        row["reach"] = bool(row["answer_formula_in_top20"] and len(good) > 0)
        row["n_top20_listed"] = int(len(top))
        per = []  # per shortlisted formula: rank, key, bio rivals, other rivals
        for k, rk in zip(top, ranks):
            p = isomers_of(mass, key, usable, int(k))
            p = p[~np.isin(p, pos)] if len(pos) else p
            nb = int(bio[p].sum())
            per.append((rk, int(k), nb, int(len(p) - nb)))
        per.sort()
        for kk in KS:
            sel = per[:kk]
            row[f"known_bio_top{kk}"] = sum(x[2] for x in sel)
            row[f"known_all_top{kk}"] = sum(x[2] + x[3] for x in sel)
        row["formulas_with_known_bio"] = sum(1 for x in per if x[2] > 0)
        row["formulas_with_known_all"] = sum(1 for x in per if x[2] + x[3] > 0)
        if row["answer_formula_in_top20"]:
            own = [x for x in per if x[1] == akey][0]
            ahead = [x for x in per if x[0] < own[0]]
            row.update({"same_formula_bio": own[2], "same_formula_all": own[2] + own[3],
                        "known_ahead_bio": sum(x[2] for x in ahead), "known_ahead_all": sum(x[2] + x[3] for x in ahead),
                        "answer_formula_first_with_known_all": not any(x[2] + x[3] > 0 for x in ahead),
                        "answer_formula_first_with_known_bio": not any(x[2] > 0 for x in ahead)})
        elif akey is not None:  # the field under the answer's own formula, whether or not it is in the 20
            p = isomers_of(mass, key, usable, akey)
            p = p[~np.isin(p, pos)] if len(pos) else p
            row.update({"same_formula_bio": int(bio[p].sum()), "same_formula_all": int(len(p))})
        if np.isfinite(r.consensus_mass):  # the legacy mass window around the consensus mass
            lo5, hi5 = window(mass, r.consensus_mass, 5)
            lo10, hi10 = window(mass, r.consensus_mass, 10)
            w = np.union1d(lo10 + np.flatnonzero(bio[lo10:hi10]), np.arange(lo5, hi5))
            held = bool(len(pos) and np.isin(pos, w).any())
            w = w[~np.isin(w, pos)] if len(pos) else w
            us = usable[w]
            b5 = lo5 + np.flatnonzero(bio[lo5:hi5])  # the biological entries within 5 ppm, the answer's own left out
            b5 = b5[~np.isin(b5, pos)] if len(pos) else b5
            row.update({"window_entries": int(len(w)), "window_bio_5ppm": int(len(b5)),
                        "window_bio_5ppm_same_formula": int((usable[b5] & (key[b5] == np.uint64(akey))).sum()) if akey is not None else 0,
                        "window_same_formula": int((us & (key[w] == np.uint64(akey))).sum()) if akey is not None else 0,
                        "window_in_top20": int((us & np.isin(key[w], top)).sum()), "answer_in_window": held})
        out.append(row)
    return pd.DataFrame(out)


def q(x, p, digits=0):
    x = pd.Series(x).dropna().to_numpy(np.float64)
    return round(float(np.quantile(x, p)), digits) if len(x) else None


def share(x):
    x = pd.Series(x).dropna()
    return round(float(x.astype(float).mean()), 4) if len(x) else None


def summary(d: pd.DataFrame) -> dict:
    hit = d[d.answer_formula_in_top20]
    wn = d.window_entries.where(d.window_entries > 0)
    return {
        "molecules": int(len(d)),
        "reach": {"answer_formula_enumerated": share(d.method != "not_scored"),
                  "answer_formula_in_top20": share(d.answer_formula_in_top20), "answer_formula_in_top20_count": int(d.answer_formula_in_top20.sum()),
                  "answer_known_under_its_formula": share(d.answer_known_under_its_formula),
                  "answer_listed_but_not_under_its_formula": {k: int(v) for k, v in d.answer_not_under_its_formula_because[d.answer_not_under_its_formula_because.fillna("") != ""].value_counts().items()},
                  "both": share(d.reach), "both_count": int(d.reach.sum()),
                  "answer_in_pubchem": share(d.answer_in_pubchem), "answer_in_coconut": share(d.answer_in_coconut),
                  "answer_in_neither": share(~d.answer_in_pubchem & ~d.answer_in_coconut),
                  "answer_in_legacy_mass_window": share(d.answer_in_window.fillna(False).astype(bool))},
        "known_isomers_of_the_20": {"all": {"median": q(d.known_all_top20, .5), "p90": q(d.known_all_top20, .9)},
                                    "bio": {"median": q(d.known_bio_top20, .5), "p90": q(d.known_bio_top20, .9)},
                                    "formulas_with_a_known_isomer_median": {"all": q(d.formulas_with_known_all, .5, 1), "bio": q(d.formulas_with_known_bio, .5, 1)},
                                    "molecules_with_none": {"all": share(d.known_all_top20 == 0), "bio": share(d.known_bio_top20 == 0)}},
        "known_isomers_of_the_answer_formula": {"all": {"median": q(d.same_formula_all, .5), "p90": q(d.same_formula_all, .9)},
                                                "bio": {"median": q(d.same_formula_bio, .5), "p90": q(d.same_formula_bio, .9)},
                                                "share_of_the_20s_isomers_median": q(hit.same_formula_all / hit.known_all_top20.where(hit.known_all_top20 > 0), .5, 3)},
        "when_answer_formula_in_top20": {"molecules": int(len(hit)),
                                         "it_is_the_first_formula_with_a_known_isomer": {"all": share(hit.answer_formula_first_with_known_all), "bio": share(hit.answer_formula_first_with_known_bio)},
                                         "known_isomers_of_formulas_ranked_above": {"all": {"median": q(hit.known_ahead_all, .5), "p90": q(hit.known_ahead_all, .9)},
                                                                                    "bio": {"median": q(hit.known_ahead_bio, .5), "p90": q(hit.known_ahead_bio, .9)}}},
        "legacy_mass_window": {"entries": {"median": q(d.window_entries, .5), "p90": q(d.window_entries, .9)},
                               "bio_within_5ppm": {"median": q(d.window_bio_5ppm, .5), "p90": q(d.window_bio_5ppm, .9)},
                               "share_carrying_the_answer_formula_median": q(d.window_same_formula / wn, .5, 3),
                               "bio_within_5ppm_share_carrying_the_answer_formula_median": q(d.window_bio_5ppm_same_formula / d.window_bio_5ppm.where(d.window_bio_5ppm > 0), .5, 3),
                               "share_carrying_one_of_the_20_median": q(d.window_in_top20 / wn, .5, 3),
                               "known_isomers_of_the_20_over_window_entries_median": q(d.known_all_top20 / wn, .5, 3)},
        "by_k": {str(k): {"answer_formula_in_top_k": share(d.answer_formula_rank <= k),
                          "reach": share((d.answer_formula_rank <= k) & d.answer_known_under_its_formula),
                          "known_all": {"median": q(d[f"known_all_top{k}"], .5), "p90": q(d[f"known_all_top{k}"], .9)},
                          "known_bio": {"median": q(d[f"known_bio_top{k}"], .5), "p90": q(d[f"known_bio_top{k}"], .9)}} for k in KS},
        "methods": {k: int(v) for k, v in d.method.value_counts().items()},
    }


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def against_recall_page(tier: int, d: pd.DataFrame) -> dict:
    """The committed recall page (pipeline/results/README.md) reads a sampled molecule's rank scaled from its sample; this
    reading scores those tables in full where it can. Where the two disagree about "the answer's formula is in the 20"."""
    page = pd.read_csv(ROOT / "pipeline" / "results" / "formula_rank" / f"scorer_rank_peaks_t{tier}.csv", usecols=["molecule_id", "llr_rank_pess"])
    m = d.merge(page, on="molecule_id", how="left")
    m["page"] = m.llr_rank_pess <= 20
    out = {}
    for name, s in sets_of(tier, m).items():
        diff = s[s.page != s.answer_formula_in_top20]
        out[name] = {"molecules": int(len(s)), "in_the_20_on_the_page": int(s.page.sum()), "in_the_20_here": int(s.answer_formula_in_top20.sum()),
                     "disagreements": [{"molecule_id": r.molecule_id, "slice": r.slice, "exact_mass": round(r.exact_mass, 3), "n_formulas": int(r.n_formulas), "method": r.method,
                                        "rank_on_the_page": round(float(r.llr_rank_pess), 1), "rank_here": None if pd.isna(r.answer_formula_rank) else round(float(r.answer_formula_rank), 1)}
                                       for r in diff.itertuples()] if len(diff) <= 25 else f"{len(diff)} molecules (see the per-molecule tables)"}
    return out


def sets_of(tier: int, d: pd.DataFrame) -> dict:
    if tier == 2:
        return {"tier2_all": d}
    test_like = d.slice.isin(["np", "tb"])
    return {"tier1_test_like": d[test_like], "tier1_gnps_in_bio_sources": d[~test_like & (d.would_be == "A")],
            "tier1_gnps_in_pubchem_only": d[d.would_be == "B"], "tier1_gnps_in_no_database": d[d.would_be == "3"], "tier1_all": d}


def main() -> None:
    t0 = time.time()
    known = load_known()
    print(f"known structures loaded [{time.time() - t0:.0f}s]", flush=True)
    record = {"git_commit": git_commit(), "known_structures": str(KNOWN.relative_to(ROOT)), "entries": int(len(known[1])),
              "entries_usable": int(known[4].sum()), "entries_usable_bio": int((known[4] & known[2]).sum()), "sets": {}, "against_recall_page": {}}
    for tier in (1, 2):
        d = tier_frame(tier, known)
        d.to_csv(RESULTS / f"known_isomers_t{tier}.csv", index=False)
        print(f"tier {tier}: {len(d):,} molecules [{time.time() - t0:.0f}s]", flush=True)
        for name, s in sets_of(tier, d).items():
            rec = summary(s)
            rec["by_band"] = {b: summary(s[s.band == b]) for b in BAND_LABELS if (s.band == b).any()}
            record["sets"][name] = rec
        record["against_recall_page"].update(against_recall_page(tier, d))
    record["seconds_wall"] = round(time.time() - t0, 1)
    (RESULTS / "known_isomers.json").write_text(json.dumps(record, indent=1) + "\n")
    for name, rec in record["sets"].items():
        print(name, rec["molecules"], json.dumps(rec["reach"]))


if __name__ == "__main__":
    main()
