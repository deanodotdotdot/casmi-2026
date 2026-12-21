"""Why the window misses occur: distance, library, precursor precision, other adducts, isotope peaks, and whether the
precursor ion found inside the MS2 peak list would correct the labelled precursor m/z. Tier 1 without the final
slice, tier 2 whole. Counts only."""
import sys; sys.path.insert(0, "/home/dean/mass-spec")
import numpy as np, pandas as pd, pyarrow.parquet as pq
from clean.adducts import ADDUCTS, PROTON, ELECTRON
from pipeline.formula.rules import MASSES, parse_formula
from pipeline.formula.stage import neutral_mass
ROOT = "/home/dean/mass-spec"
FINAL = set(open(f"{ROOT}/legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read().split())
pd.set_option("display.width", 220)
C13 = 1.0033548

def decimals(x):
    for k in range(0, 7):
        if abs(x * 10**k - round(x * 10**k)) < 1e-6:
            return k
    return 7

for tier in (1, 2):
    rec = pd.read_csv(f"{ROOT}/pipeline/results/formula/recall_t{tier}.csv")
    a = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula", "exact_mass", "slice", "query_lib", "smiles"]).to_pandas().set_index("molecule_id")
    q = pq.read_table(f"{ROOT}/build/benchmark/tier{tier}_queries.parquet", columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    if tier == 1:
        q = q[~q.molecule_id.isin(FINAL)]
    q = q[q.molecule_id.isin(rec.molecule_id)]
    fm = {mid: float(parse_formula(f) @ MASSES) if parse_formula(f) is not None else np.nan for mid, f in a.molecular_formula.items()}
    q["answer_mass"] = q.molecule_id.map(fm)
    q["neutral"] = [neutral_mass(mz, ad) for mz, ad in zip(q.precursor_mz, q.adduct)]
    q["ppm"] = (q.neutral - q.answer_mass) / q.answer_mass * 1e6
    q["decimals"] = q.precursor_mz.map(decimals)
    # the precursor ion inside the MS2 peak list: the most intense peak within 0.05 Da of the labelled precursor
    ref_mz, ref_it = [], []
    for mz, it, p in zip(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz):
        mz = np.asarray(mz, float); it = np.asarray(it, float)
        near = np.flatnonzero(np.abs(mz - p) <= 0.05) if len(mz) else np.zeros(0, int)
        if len(near):
            j = near[np.argmax(it[near])]; ref_mz.append(mz[j]); ref_it.append(it[j])
        else:
            ref_mz.append(np.nan); ref_it.append(np.nan)
    q["ref_mz"] = ref_mz; q["ref_it"] = ref_it
    q["ref_neutral"] = [neutral_mass(mz, ad) if np.isfinite(mz) else np.nan for mz, ad in zip(q.ref_mz, q.adduct)]
    q["ref_ppm"] = (q.ref_neutral - q.answer_mass) / q.answer_mass * 1e6
    # another adduct (any of the vocabulary) that would put the spectrum within 10 ppm of the answer
    def alt(row):
        return [ad for ad in ADDUCTS if ad != row.adduct and abs((neutral_mass(row.precursor_mz, ad) - row.answer_mass) / row.answer_mass * 1e6) <= 10]
    miss_ids = set(rec[rec.cause == "window"].molecule_id)
    qm = q[q.molecule_id.isin(miss_ids)].copy()
    qm["alt_adducts"] = qm.apply(alt, axis=1)
    qm["delta_da"] = qm.neutral - qm.answer_mass
    qm["isotope"] = (np.abs(np.abs(qm.delta_da) - C13) < 0.01) | (np.abs(np.abs(qm.delta_da) - 2 * C13) < 0.01)
    qm["cation_as_mplus"] = np.abs(qm.delta_da + PROTON - ELECTRON) < 0.003  # the spectrum is really [M]+ of a cation labelled [M+H]+... (M+H label over-subtracts a proton)
    per = qm.groupby("molecule_id").agg(best_ppm=("ppm", lambda s: s.loc[s.abs().idxmin()]), n_spectra=("ppm", "size"),
                                          min_decimals=("decimals", "min"), any_alt=("alt_adducts", lambda s: any(len(x) for x in s)),
                                          any_isotope=("isotope", "any"), any_cation=("cation_as_mplus", "any"),
                                          best_ref_ppm=("ref_ppm", lambda s: s.loc[s.abs().idxmin()] if s.notna().any() else np.nan),
                                          any_ref=("ref_mz", lambda s: s.notna().any()))
    per = per.join(a[["slice", "query_lib", "molecular_formula", "exact_mass"]])
    print(f"\n==================== tier {tier}: {len(per)} window misses")
    bins = [10, 15, 20, 30, 50, 100, 1000, 1e9]
    print("|best spectrum's ppm| distribution:", pd.cut(per.best_ppm.abs(), bins, right=False).value_counts().sort_index().to_dict())
    print("sign of the best spectrum's error: high (neutral > answer)", int((per.best_ppm > 0).sum()), "low", int((per.best_ppm < 0).sum()))
    print("by query library:", per.query_lib.value_counts().to_dict())
    allq = q.groupby("molecule_id").agg(q_lib=("molecule_id", "size")).join(a[["query_lib"]])
    print("misses as a share of each library's molecules:", {k: f"{v}/{int((allq.query_lib == k).sum())}" for k, v in per.query_lib.value_counts().items()})
    print("precursor m/z decimals (min over the molecule's spectra) among misses:", per.min_decimals.value_counts().sort_index().to_dict(),
          " | among all molecules:", q.groupby("molecule_id").decimals.min().value_counts().sort_index().to_dict())
    print("explained by another adduct label (any of the vocabulary) within 10 ppm:", int(per.any_alt.sum()), "; by an M+1/M+2 isotope peak as precursor:", int(per.any_isotope.sum()),
          "; by a cation measured as [M]+:", int(per.any_cation.sum()))
    print(f"precursor ion present in the MS2 peak list (within 0.05 Da of the label): misses {int(per.any_ref.sum())} of {len(per)}; all molecules "
          f"{int(q.groupby('molecule_id').ref_mz.apply(lambda s: s.notna().any()).sum())} of {q.molecule_id.nunique()}")
    rec_ref = per[per.any_ref]
    print("  of the misses with that peak: refined error within 10 ppm for", int((rec_ref.best_ref_ppm.abs() <= 10).sum()), "; within 5 ppm for", int((rec_ref.best_ref_ppm.abs() <= 5).sum()),
          "; |refined ppm| median", round(float(rec_ref.best_ref_ppm.abs().median()), 2) if len(rec_ref) else None)
    # the risk side: on molecules found today, would the refined precursor move the answer outside 10 ppm of every spectrum?
    hits = q[~q.molecule_id.isin(miss_ids) & q.ref_mz.notna()]
    hp = hits.groupby("molecule_id").agg(lab=("ppm", lambda s: s.abs().min()), ref=("ref_ppm", lambda s: s.abs().min()))
    print(f"on found molecules with a precursor peak ({len(hp)}): labelled |ppm| median {hp.lab.median():.2f}, refined {hp.ref.median():.2f}; refined beyond 10 ppm on every spectrum: {int((hp.ref > 10).sum())}")
    # wider windows: what each width recovers, over all molecules of the tier
    best_all = q.groupby("molecule_id").ppm.apply(lambda s: s.abs().min())
    rows = []
    for w in (5, 10, 15, 20, 30, 50):
        rows.append((w, int((best_all <= w).sum()), f"{(best_all <= w).mean()*100:.2f} %"))
    print("molecules whose answer is within W ppm of some spectrum (W / count / share):", rows, "of", len(best_all))
    if tier == 1:
        for s_ in ("np", "tb", "gnps"):
            ids = a.index[a.slice == s_]; b = best_all[best_all.index.isin(ids)]
            print(f"   slice {s_}: " + ", ".join(f"{w}: {int((b <= w).sum())}/{len(b)}" for w in (5, 10, 15, 20, 30, 50)))
    print("\nthe ten farthest misses:")
    print(per.sort_values("best_ppm", key=abs, ascending=False).head(10)[["slice", "query_lib", "molecular_formula", "exact_mass", "best_ppm", "n_spectra", "min_decimals", "any_alt", "any_isotope", "best_ref_ppm"]].round(2).to_string())
    if tier == 2:
        print("\ncharged and element-set misses (tier 2):")
        oth = rec[rec.cause.isin(["charged", "element set"])].set_index("molecule_id").join(a[["molecular_formula", "smiles", "query_lib"]])
        print(oth[["cause", "molecular_formula", "query_lib", "smiles"]].to_string())
        # heavy-atom composition of the charged answers against the enumerated formulas (the competition matches heavy atoms)
        from pipeline.formula.stage import enumerate_molecule
        from pipeline.formula.rules import ELEMENTS, INDEX
        import re
        for mid in oth[oth.cause == "charged"].index:
            f = oth.loc[mid, "molecular_formula"].rstrip("+-")
            c = parse_formula(f)
            pairs = [(ad, mz) for ad, mz in zip(q[q.molecule_id == mid].adduct, q[q.molecule_id == mid].precursor_mz)]
            r = enumerate_molecule(pairs, 10.0)
            heavy = [i for i in range(len(ELEMENTS)) if ELEMENTS[i] != "H"]
            same_heavy = (r.counts[:, heavy] == c[heavy]).all(axis=1)
            hs = sorted(set(r.counts[same_heavy, INDEX["H"]].tolist()))
            print(f"  {mid} {oth.loc[mid, 'molecular_formula']}: enumerated formulas with the same heavy atoms: {int(same_heavy.sum())} (H = {hs}; the cation has H = {c[INDEX['H']]})")
