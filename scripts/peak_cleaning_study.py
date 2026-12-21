"""The measurements behind the peak-cleaning parameters (clean/peaks.py PARAMS), on seeded samples of train.parquet:
retention per (floor, cap) and library; replicate-vs-impostor cosine separation under each setting; how often a cap
binds at the chosen floor; what the close-spaced points of timsTOF spectra are and what a merge within a tolerance
does; what the high-cosine impostors at the same precursor are. Prints the tables quoted in results/clean/README.md.

Run: .venv/bin/python -I scripts/peak_cleaning_study.py   (about four minutes)
"""

import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pathlib import Path

TRAIN = Path(__file__).resolve().parent.parent / "data" / "competition" / "train.parquet"
FLOORS = [0.0, 0.001, 0.005, 0.01]
CAPS = [0, 50, 100, 200, 500]  # 0 = no cap
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)

pf = pq.ParquetFile(TRAIN)
offsets = np.concatenate([[0], np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])])
meta = pf.read(columns=["ingest_lib", "inchikey14", "adduct", "precursor_mz", "instrument_type"]).to_pandas()


def read_rows(idx):
    idx = np.sort(np.unique(np.asarray(idx, dtype=np.int64)))
    out = {}
    for rg in np.unique(np.searchsorted(offsets, idx, side="right") - 1):
        local = idx[(idx >= offsets[rg]) & (idx < offsets[rg + 1])] - offsets[rg]
        part = pf.read_row_group(int(rg), columns=["ms2_mzs", "ms2_normalized_intensities"]).take(pa.array(local)).to_pandas()
        for li, m, it in zip(local, part["ms2_mzs"], part["ms2_normalized_intensities"]):
            if m is not None and len(m):
                out[int(li + offsets[rg])] = (np.asarray(m, float), np.asarray(it, float))
    return out


def clean(mz, it, floor, cap, prec=None):
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    tot = it.sum()
    keep = np.ones(len(mz), bool)
    if prec is not None:
        keep &= mz <= prec + 2.0
    keep &= it >= floor * it.max()
    if cap and keep.sum() > cap:
        idx = np.flatnonzero(keep)
        top = idx[np.argsort(-it[idx])[:cap]]
        keep = np.zeros(len(mz), bool)
        keep[top] = True
    return mz[keep], it[keep], (1 - it[keep].sum() / tot if tot > 0 else 0.0)


def cosine(a, b, tol=0.01):
    am, ai = a
    bm, bi = b
    if len(am) == 0 or len(bm) == 0:
        return 0.0
    ai, bi = np.sqrt(ai), np.sqrt(bi)
    d = np.abs(am[:, None] - bm[None, :])
    i, j = np.nonzero(d <= tol)
    order = np.argsort(-(ai[i] * bi[j]))
    ua, ub, s = set(), set(), 0.0
    for k in order:
        if i[k] in ua or j[k] in ub:
            continue
        ua.add(i[k]); ub.add(j[k]); s += ai[i[k]] * bi[j[k]]
    return s / (np.linalg.norm(ai) * np.linalg.norm(bi))


# ---- A. retention, profile and precursor-cut statistics per library ----
rows = []
for lib, n in [("enveda-np-examples", 1184), ("enveda-180", 1500), ("gnps", 1500), ("mona", 1500), ("pluskal_ms2", 1500), ("riken", 1500), ("massbank", 1500), ("spectraverse", 1500)]:
    idx = np.flatnonzero(meta["ingest_lib"].to_numpy() == lib)
    idx = rng.choice(idx, size=min(n, len(idx)), replace=False)
    pk = read_rows(idx)
    prec = meta["precursor_mz"].to_numpy()
    stats = defaultdict(list)
    for i, (mz, it) in pk.items():
        stats["n_raw"].append(len(mz))
        o = np.argsort(mz); mzs = mz[o]; its = it[o]
        gaps = np.diff(mzs)
        stats["profile_like"].append(len(mz) > 50 and (gaps < 0.01).mean() > 0.3)
        stats["gaps_lt_0.01_share"].append((gaps < 0.01).mean() if len(gaps) else 0.0)
        above = mzs > prec[i] + 2.0
        stats["any_above_prec+2"].append(above.any())
        stats["int_above_prec+2"].append(its[above].sum() / its.sum())
        for f in FLOORS:
            for c in CAPS:
                m2, i2, disc = clean(mz, it, f, c, prec[i])
                stats[f"n|{f}|{c}"].append(len(m2))
                stats[f"disc|{f}|{c}"].append(disc)
    r = {"lib": lib, "n": len(pk), "raw p50": int(np.median(stats["n_raw"])), "raw p90": int(np.percentile(stats["n_raw"], 90)),
         "profile-like": f"{np.mean(stats['profile_like']):.1%}", "gaps<0.01 p90": f"{np.percentile(stats['gaps_lt_0.01_share'], 90):.2f}",
         "any>prec+2": f"{np.mean(stats['any_above_prec+2']):.1%}", "int>prec+2 p50": f"{np.median(stats['int_above_prec+2']):.4f}"}
    for f in FLOORS:
        for c in CAPS:
            r[f"n f={f} c={c}"] = int(np.median(stats[f"n|{f}|{c}"]))
            r[f"disc f={f} c={c}"] = round(float(np.median(stats[f"disc|{f}|{c}"])), 4)
    rows.append(r)
A = pd.DataFrame(rows).set_index("lib")
print("== A1. raw shape, profile-likeness, peaks above precursor+2 ==")
print(A[["n", "raw p50", "raw p90", "profile-like", "gaps<0.01 p90", "any>prec+2", "int>prec+2 p50"]].to_string())
print("\n== A2. median peaks kept per (floor, cap) ==")
print(A[[c for c in A.columns if c.startswith("n f=")]].to_string())
print("\n== A3. median share of total intensity discarded per (floor, cap) ==")
print(A[[c for c in A.columns if c.startswith("disc f=")]].to_string())

# ---- B. replicate vs impostor cosine separation ----
# positives: pairs of spectra of the same molecule and adduct within a library; impostors: a different molecule, same
# adduct, precursor within 0.005 Da, drawn from enveda-180, enveda-np-examples or spectraverse (the last is QTOF/Orbitrap, not timsTOF).
lib = meta["ingest_lib"].to_numpy()
key = (meta["inchikey14"].astype(str) + "|" + meta["adduct"].astype(str)).to_numpy()
prec = meta["precursor_mz"].to_numpy()
tims = np.flatnonzero(np.isin(lib, ["enveda-180", "enveda-np-examples", "spectraverse"]))
tims_sorted = tims[np.argsort(prec[tims])]
tims_prec = prec[tims_sorted]


def impostor(i):
    lo, hi = np.searchsorted(tims_prec, [prec[i] - 0.005, prec[i] + 0.005])
    cand = tims_sorted[lo:hi]
    cand = cand[(key[cand] != key[i]) & (meta["adduct"].to_numpy()[cand] == meta["adduct"].to_numpy()[i])]
    cand = cand[np.array([key[c].split("|")[0] != key[i].split("|")[0] for c in cand], bool)] if len(cand) else cand
    return int(rng.choice(cand)) if len(cand) else None


results = []
for grp_name, libs, n_groups in [("timsTOF (enveda-180 + np-examples)", ["enveda-180", "enveda-np-examples"], 400), ("noisy imports (gnps + mona)", ["gnps", "mona"], 300)]:
    sel = np.flatnonzero(np.isin(lib, libs))
    s = pd.Series(key[sel], index=sel)
    counts = s.value_counts()
    groups = counts[(counts >= 2) & (counts <= 8)].index.to_numpy()
    groups = rng.choice(groups, size=min(n_groups, len(groups)), replace=False)
    pos_pairs, neg_pairs, need = [], [], set()
    for g in groups:
        members = s.index[s == g].to_numpy()
        a, b = rng.choice(members, size=2, replace=False)
        pos_pairs.append((int(a), int(b))); need.update((int(a), int(b)))
        imp = impostor(int(a))
        if imp is not None:
            neg_pairs.append((int(a), imp)); need.add(imp)
    pk = read_rows(list(need))
    for f in FLOORS:
        for c in CAPS:
            def cl(i):
                mz, it = pk[i]
                m2, i2, _ = clean(mz, it, f, c, prec[i])
                return m2, i2
            pos = np.array([cosine(cl(a), cl(b)) for a, b in pos_pairs if a in pk and b in pk])
            neg = np.array([cosine(cl(a), cl(b)) for a, b in neg_pairs if a in pk and b in pk])
            thr = np.percentile(neg, 95) if len(neg) else np.nan
            results.append({"group": grp_name, "floor": f, "cap": c, "pos pairs": len(pos), "neg pairs": len(neg),
                            "pos median": round(float(np.median(pos)), 3), "pos p10": round(float(np.percentile(pos, 10)), 3),
                            "neg median": round(float(np.median(neg)), 3), "neg p95": round(float(thr), 3),
                            "pos above neg p95": round(float((pos > thr).mean()), 3)})
B = pd.DataFrame(results)
print("\n== B. cosine (0.01 Da match, sqrt intensities): same molecule+adduct pairs vs impostors at the same precursor ==")
print(B.to_string(index=False))


# ---- follow-up: cap binding, close-spaced points, impostors ----

import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq




def merge(mz, it, tol_da=None, tol_ppm=None):
    """Merge runs of consecutive points closer than the tolerance into their local maxima (intensity-weighted m/z, summed intensity)."""
    o = np.argsort(mz); mz, it = mz[o], it[o]
    if len(mz) < 2:
        return mz, it, 0.0
    tol = np.full(len(mz) - 1, tol_da) if tol_da else mz[:-1] * tol_ppm * 1e-6
    close = np.diff(mz) <= tol
    # runs of close points
    out_mz, out_it, moved = [], [], 0.0
    i = 0
    while i < len(mz):
        j = i
        while j < len(mz) - 1 and close[j]:
            j += 1
        seg_mz, seg_it = mz[i:j + 1], it[i:j + 1]
        if j == i:
            out_mz.append(seg_mz[0]); out_it.append(seg_it[0])
        else:
            # split the run at local minima so that two resolved peaks inside one run stay separate
            k0 = 0
            for k in range(1, len(seg_it) - 1):
                if seg_it[k] < seg_it[k - 1] and seg_it[k] <= seg_it[k + 1] and seg_it[k] < 0.5 * max(seg_it[k0:k + 1]):
                    sm, si = seg_mz[k0:k], seg_it[k0:k]
                    out_mz.append((sm * si).sum() / si.sum()); out_it.append(si.sum()); moved += si.sum() - si.max()
                    k0 = k
            sm, si = seg_mz[k0:], seg_it[k0:]
            out_mz.append((sm * si).sum() / si.sum()); out_it.append(si.sum()); moved += si.sum() - si.max()
        i = j + 1
    return np.array(out_mz), np.array(out_it), moved / it.sum()


print("== 1. peaks kept at floor 0.1% and precursor+2 cut: how often would a cap bind? ==")
rows = []
for L, n in [("enveda-np-examples", 1184), ("enveda-180", 1500), ("gnps", 1500), ("mona", 1500), ("spectraverse", 1500)]:
    idx = rng.choice(np.flatnonzero(lib == L), size=n, replace=False)
    pk = read_rows(idx)
    kept = np.array([len(clean(m, i, 0.001, 0, prec[k])[0]) for k, (m, i) in pk.items()])
    rows.append({"lib": L, "p50": int(np.median(kept)), "p90": int(np.percentile(kept, 90)), "p99": int(np.percentile(kept, 99)), "max": int(kept.max()),
                 ">100": f"{(kept > 100).mean():.1%}", ">200": f"{(kept > 200).mean():.1%}", ">300": f"{(kept > 300).mean():.1%}", ">500": f"{(kept > 500).mean():.1%}"})
    if L == "enveda-np-examples":
        np_pk = pk
    if L == "enveda-180":
        e180_pk = pk
print(pd.DataFrame(rows).set_index("lib").to_string())

print("\n== 2. close-spaced points in timsTOF spectra ==")
for name, pk in [("enveda-np-examples", np_pk), ("enveda-180", e180_pk)]:
    ratios, n_close, n_all = [], 0, 0
    for m, i in pk.values():
        o = np.argsort(m); m, i = m[o], i[o]
        g = np.diff(m)
        c = g <= 0.01
        n_close += c.sum(); n_all += len(g)
        a, b = i[:-1][c], i[1:][c]
        ratios += list(np.minimum(a, b) / np.maximum(a, b))
    ratios = np.array(ratios)
    print(f"{name}: {n_close/n_all:.1%} of consecutive gaps are <= 0.01 Da; intensity ratio small/large: median {np.median(ratios):.3f}, p90 {np.percentile(ratios, 90):.3f}; share with ratio < 0.1: {(ratios < 0.1).mean():.1%}")
    res = []
    for lab, kw in [("0.005 Da", dict(tol_da=0.005)), ("0.01 Da", dict(tol_da=0.01)), ("0.02 Da", dict(tol_da=0.02)), ("10 ppm", dict(tol_ppm=10)), ("20 ppm", dict(tol_ppm=20)), ("30 ppm", dict(tol_ppm=30))]:
        n_before, n_after, moved = [], [], []
        for m, i in pk.values():
            m2, i2, mv = merge(m, i, **kw)
            n_before.append(len(m)); n_after.append(len(m2)); moved.append(mv)
        res.append({"tol": lab, "points p50 before": int(np.median(n_before)), "after": int(np.median(n_after)), "intensity moved p50": round(float(np.median(moved)), 4), "p90": round(float(np.percentile(moved, 90)), 4)})
    print(pd.DataFrame(res).to_string(index=False))
# one example: the densest np-examples spectrum, around its base peak
k, (m, i) = max(np_pk.items(), key=lambda kv: len(kv[1][0]))
o = np.argsort(m); m, i = m[o], i[o]
b = m[np.argmax(i)]
w = (m > b - 0.06) & (m < b + 0.06)
print(f"example: np-examples row {k}, {len(m)} points, base peak {b:.4f}; points within ±0.06 Da of it:")
print("  " + "  ".join(f"{x:.4f}:{y:.3f}" for x, y in zip(m[w], i[w])))
w2 = (m > b + 0.5) & (m < b + 1.5)
print(f"  points between +0.5 and +1.5 Da of the base peak ({w2.sum()}):", "  ".join(f"{x:.4f}:{y:.4f}" for x, y in zip(m[w2], i[w2])[:20]) if False else "  ".join(f"{x:.4f}:{y:.4f}" for x, y in list(zip(m[w2], i[w2]))[:20]))

print("\n== 3. what are the high-cosine impostors? ==")
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")
te = rdMolStandardize.TautomerEnumerator()
smiles = pq.read_table(TRAIN, columns=["normalized_smiles"]).column(0).to_numpy(zero_copy_only=False)
key = (meta["inchikey14"].astype(str) + "|" + meta["adduct"].astype(str)).to_numpy()
adduct = meta["adduct"].to_numpy()
tims = np.flatnonzero(np.isin(lib, ["enveda-180", "enveda-np-examples", "spectraverse"]))
tims_sorted = tims[np.argsort(prec[tims])]
tims_prec = prec[tims_sorted]
anchors = rng.choice(np.flatnonzero(lib == "enveda-180"), size=600, replace=False)
pairs = []
for a in anchors:
    lo, hi = np.searchsorted(tims_prec, [prec[a] - 0.005, prec[a] + 0.005])
    cand = tims_sorted[lo:hi]
    cand = cand[(adduct[cand] == adduct[a]) & (meta["inchikey14"].to_numpy()[cand] != meta["inchikey14"].to_numpy()[a])]
    if len(cand):
        pairs.append((int(a), int(rng.choice(cand))))
pk = read_rows([x for p in pairs for x in p])
cs = []
for a, b in pairs:
    if a in pk and b in pk:
        cs.append((cosine(clean(*pk[a], 0.001, 0, prec[a])[:2], clean(*pk[b], 0.001, 0, prec[b])[:2]), a, b))
cs.sort(reverse=True)
arr = np.array([c for c, _, _ in cs])
print(f"{len(cs)} impostor pairs: median {np.median(arr):.3f}, p90 {np.percentile(arr, 90):.3f}, p95 {np.percentile(arr, 95):.3f}, share > 0.9: {(arr > 0.9).mean():.1%}")
same_taut = same_formula = 0
hi = [(c, a, b) for c, a, b in cs if c > 0.9]
for c, a, b in hi:
    ma, mb = Chem.MolFromSmiles(smiles[a]), Chem.MolFromSmiles(smiles[b])
    ka, kb = Chem.MolToInchiKey(te.Canonicalize(ma))[:14], Chem.MolToInchiKey(te.Canonicalize(mb))[:14]
    same_taut += ka == kb
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    same_formula += CalcMolFormula(ma) == CalcMolFormula(mb)
print(f"of the {len(hi)} pairs with cosine > 0.9: same tautomer-canonical key {same_taut}, same formula {same_formula}")
for c, a, b in hi[:8]:
    print(f"  {c:.3f}  {lib[a]}/{lib[b]}  {smiles[a]}  ||  {smiles[b]}")
