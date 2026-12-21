"""Phase 0 of Deep Research Idea #24 (within-batch formula networking before the shortlist): how much room is there?

Two steps, each a subcommand:

  chain   runs the formula chain (enumerator, formula scorer, formula -> isomer cut) with the formula options of the
          current best profile (wave_d_s4_t1a_v2_t1c_reach_v2: ppm 15, timsTOF precursor offset 1.45 ppm,
          formula_rank_mode window5_prior_ppm, the cut by share with min_share 1.4e-5 and at most 100 formulas,
          250 formulas at 500 Da or more) on the molecules of folds 0 to 4 of the four development datasets (the
          dev04 cube's molecules; fold `external_check` left out). Writes this checkout's
          build/track1c_batch_formula_net/chain/<dataset>/{formula,formula_rank,formula_to_isomer}.
  audit   reads those outputs and writes phase0_headroom.json beside this script:
            (a) molecules whose true formula is NOT among the formulas the formula -> isomer stage hands on;
            (b) where their true formula stands in the stage's walk (llr descending among formulas with a known
                structure);
            (c) the oracle ceiling: of (a), those with a qualifying batch neighbour (modified cosine >= 0.45, >= 4
                matched peaks) that is an anchor by a label-free rule and whose PREDICTED formula differs from the
                molecule's TRUE formula by an exact 1- or 2-step biosynthetic formula difference;
            (d) the population at risk: molecules whose true formula is handed on and that have a qualifying anchor
                link which votes only for other formulas.
          Labels (the answer's formula) are read here to count, never to choose an anchor or a vote.

Batches (the Track 1C rule, pipeline/isomer_rank/batch_delta_net.py `_dev_batch_ids`): Enveda natural products one
batch, TIMS Bench plant standards one batch, Public natural products one batch per `source_studies` value, GNPS
timsTOF stress random batches of at most 400 molecules (seed 0). Here the batches hold folds 0 to 4 only.

  .venv/bin/python -I pipeline/results/track1c_batch_formula_net/phase0_headroom.py chain --processes 4
  .venv/bin/python -I pipeline/results/track1c_batch_formula_net/phase0_headroom.py audit

No CASMI file is read (the dataset list is fixed and checked).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = DEV_DATASETS[:3]
VIEW = "up_to_3_spectra"
CHAIN_ROOT = OUT / "track1c_batch_formula_net" / "chain"
HERE = Path(__file__).resolve().parent
INDEX_DIR = INPUTS / "formula_to_isomer" / "index"

# the formula options of the current best profile (pipeline/profiles/wave_d_s4_t1a_v2_t1c_reach_v2.json)
PROFILE = "wave_d_s4_t1a_v2_t1c_reach_v2"
FORMULA_OPTIONS = {"ppm": 15.0, "timstof_ppm_offset": 1.45, "formula_rank_mode": "window5_prior_ppm",
                   "cut": "share", "min_share": 1.4e-5, "top": 100, "top_high_mw": 250, "high_mw_threshold": 500.0}

# the qualifying link of the idea
MIN_MODCOS = 0.45
MIN_MATCHED = 4
WINDOW_DA = 350.0  # the largest 2-step delta is 324.1 Da (two hexoses)
ANCHOR_POSTERIORS = (0.90, 0.95, 0.99)  # label-free anchor rule: the stage's own posterior of the first formula
LIB_CUTOFF, LIB_LIGHT_CUTOFF, LIB_LIGHT_MZ, LIB_E180_CUTOFF = 0.75, 0.80, 350.0, 0.90


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"CASMI lock: refused {bad}")


def dev_molecules() -> pd.DataFrame:
    """The dev04 cube's molecules of folds 0 to 4 (the judge's denominators)."""
    m = pd.read_parquet(INPUTS / "dev04_cube" / "molecules.parquet")
    no_casmi(m["dataset"].unique())
    m = m[m["fold"].astype(str) != "external_check"].copy()
    m["molecule_id"] = m["molecule_id"].astype(str)
    return m.sort_values(["dataset", "molecule_id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------- chain

def chain(processes: int) -> None:
    from pipeline.formula import stage as f_stage
    from pipeline.formula_rank import stage as fr_stage
    from pipeline.formula_to_isomer import stage as f2i_stage
    mols = dev_molecules()
    for ds in DEV_DATASETS:
        ids = sorted(mols.loc[mols["dataset"] == ds, "molecule_id"])
        d = CHAIN_ROOT / ds
        d.mkdir(parents=True, exist_ok=True)
        (d / "molecules.txt").write_text("\n".join(ids) + "\n")
        spec = INPUTS / "evaluation_runs" / ds / VIEW / "spectra"
        t0 = time.time()
        f_stage.run(spec, d / "formula", ppm=FORMULA_OPTIONS["ppm"], timstof_ppm_offset=FORMULA_OPTIONS["timstof_ppm_offset"],
                    molecules=d / "molecules.txt", processes=processes, log=log)
        fr_stage.run(d / "formula", spec, d / "formula_rank", restrict_to=INDEX_DIR / "formula_keys.npy",
                     formula_rank_mode=FORMULA_OPTIONS["formula_rank_mode"], processes=processes, log=log)
        f2i_stage.run(d / "formula_rank", d / "formula_to_isomer", index=INDEX_DIR, top=FORMULA_OPTIONS["top"], rule=FORMULA_OPTIONS["cut"],
                      min_share=FORMULA_OPTIONS["min_share"], index_np_score=False, top_high_mw=FORMULA_OPTIONS["top_high_mw"],
                      high_mw_threshold=FORMULA_OPTIONS["high_mw_threshold"], log=log)
        log(f"{ds}: {len(ids):,} molecules, chain in {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------------------- audit

def walk_table(ds: str, idx) -> dict:
    """The formula -> isomer stage's walk for one dataset, as the stage computes it (stage.read + stage.cut with the
    per-molecule top): per scored row its molecule, key, llr, entries, posterior, rank among the formulas with an
    entry and whether it is handed on. Checked against the stage's own formulas.parquet."""
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import stage as S
    d = CHAIN_ROOT / ds
    t = S.read(d / "formula_rank", idx)
    code, fk, llr, n = t["code"], t["fk"], t["llr"], t["n"]
    first = np.flatnonzero(np.r_[True, code[1:] != code[:-1]]) if len(code) else np.zeros(0, np.int64)
    mass = np.zeros(len(t["names"]))
    mass[code[first]] = rules.mass_of(rules.unpack_keys(fk[first]))
    top = np.where(mass >= FORMULA_OPTIONS["high_mw_threshold"], FORMULA_OPTIONS["top_high_mw"], FORMULA_OPTIONS["top"]).astype(np.int64)
    made = S.cut(code, n, llr, top[code], FORMULA_OPTIONS["cut"], FORMULA_OPTIONS["min_share"])
    got = pq.read_table(d / "formula_to_isomer" / "formulas.parquet", columns=["molecule_id", "formula_key"]).to_pandas()
    mine = set(zip(t["mid"][made["taken"]].tolist(), fk[made["taken"]].tolist()))
    if mine != set(zip(got["molecule_id"].tolist(), got["formula_key"].astype(np.uint64).tolist())):
        raise RuntimeError(f"{ds}: the recomputed cut differs from formulas.parquet")
    return {"names": t["names"], "code": code, "fk": fk, "llr": llr, "n": n, "posterior": made["posterior"], "rank": made["rank"],
            "taken": made["taken"]}


def true_formula_keys(ds: str, ids: list[str]) -> dict[str, int]:
    from pipeline.evaluation import catalog
    from pipeline.formula_to_isomer.structures import neutral_form
    ans = catalog.answers(ds)
    ans = ans[ans["case_id"].astype(str).isin(set(ids))]
    out = {}
    for c, smi in zip(ans["case_id"].astype(str), ans["answer_smiles"]):
        f = neutral_form(smi)
        if f.drop is None:
            out[c] = int(f.formula_key)
    return out


def batch_ids(ds: str, ids: list[str]) -> list[str]:
    """The Track 1C batch rule over the given molecules (folds 0 to 4 only)."""
    no_casmi([ds])
    if ds == "public_natural_products":
        from pipeline.evaluation import catalog
        pop = catalog.population(ds)[["case_id", "source_studies"]].drop_duplicates("case_id")
        bmap = dict(zip(pop["case_id"].astype(str), pop["source_studies"].fillna("unknown").astype(str)))
        return [f"pubnp::{bmap.get(m, 'unknown')}" for m in ids]
    if ds == "gnps_timstof_stress":
        s = sorted(ids)
        order = np.random.default_rng(0).permutation(len(s))
        bmap = {s[i]: f"gnps::b{k // 400}" for k, i in enumerate(order)}
        return [bmap[m] for m in ids]
    return [f"{ds}::all" for _ in ids]


def library_anchor_formulas(ds: str, mode: str) -> dict[str, int]:
    """{molecule: formula key of its library-promoted first candidate} from the dev04 cube's Track 1A library column in
    `mode` ('noref' or 'twins': the answer's own reference spectra, or the query's twins, hidden). The rule is Track 1A's
    (cutoff 0.75; 0.80 at a precursor <= 350 Da as Track 1A v2; 0.90 for a candidate with synthetic-only spectra) without
    v2's linear-cosine floor, so these hits are a superset of v2's: a generous anchor set for a ceiling."""
    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet",
                         columns=["dataset", "molecule_id", "key", "formula_key", "e180_mask"]).to_pandas()
    lib = pq.read_table(INPUTS / "dev04_cube" / "channels" / "lib_t1a.parquet", columns=[f"lib_{mode}_t1a"]).to_pandas()
    base["lib"] = lib[f"lib_{mode}_t1a"].to_numpy(np.float64)
    sub = base[base["dataset"] == ds]
    out = {}
    spec = pd.read_parquet(INPUTS / "evaluation_runs" / ds / VIEW / "spectra" / "spectra.parquet", columns=["molecule_id", "precursor_mz"])
    min_prec = spec.groupby("molecule_id")["precursor_mz"].min().to_dict()
    for mid, g in sub.groupby("molecule_id", sort=False):
        light = float(min_prec.get(mid, 1e9)) <= LIB_LIGHT_MZ
        cut = np.where(g["e180_mask"].to_numpy(bool), LIB_E180_CUTOFF, LIB_LIGHT_CUTOFF if light else LIB_CUTOFF)
        v = np.nan_to_num(g["lib"].to_numpy(np.float64), nan=-1.0)
        ok = v >= cut
        if ok.any():
            j = int(np.argmax(np.where(ok, v, -np.inf)))
            out[str(mid)] = int(g["formula_key"].iloc[j])
    return out


def audit() -> None:
    from pipeline.formula import rules
    from pipeline.formula_to_isomer import deep_reach_gen as DRG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNP
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import batch_delta_net as BDN

    t_start = time.time()
    d1 = set(VNP.UNIQUE_DELTAS)
    d2 = set(DRG.TWO_STEP_DELTAS) - d1
    zero = tuple([0] * len(rules.ELEMENTS))
    delta_vecs = {"1step": np.array(sorted(d1), np.int64), "2step": np.array(sorted(d2), np.int64)}
    mols = dev_molecules()
    idx = Index(INDEX_DIR)
    per_mol = []
    for ds in DEV_DATASETS:
        ids = sorted(mols.loc[mols["dataset"] == ds, "molecule_id"])
        w = walk_table(ds, idx)
        names = [str(x) for x in w["names"]]
        pos = {m: i for i, m in enumerate(names)}
        tf = true_formula_keys(ds, ids)
        fmol = pq.read_table(CHAIN_ROOT / ds / "formula" / "molecules.parquet").to_pandas().set_index("molecule_id")
        # per molecule: its walk (formulas with an entry, in order)
        code, fk, n, rank, taken, post = w["code"], w["fk"], w["n"], w["rank"], w["taken"], w["posterior"]
        known = n > 0
        starts = np.searchsorted(code, np.arange(len(names)))
        ends = np.r_[starts[1:], len(code)]
        walks = {}
        for i, m in enumerate(names):
            a, b = int(starts[i]), int(ends[i])
            sel = np.flatnonzero(known[a:b]) + a
            walks[m] = {"fk": fk[sel].astype(np.uint64), "rank": rank[sel], "taken": taken[sel], "post": post[sel]}
        # spectra and batches
        sp = pd.read_parquet(INPUTS / "evaluation_runs" / ds / VIEW / "spectra" / "spectra.parquet",
                             columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz"])
        sp = sp[sp["molecule_id"].astype(str).isin(set(ids))]
        spectra = A.molecule_spectra(sp)
        bids = batch_ids(ds, ids)
        by_batch = defaultdict(list)
        for m, b in zip(ids, bids):
            by_batch[b].append(m)
        lib = {mode: library_anchor_formulas(ds, mode) for mode in ("noref", "twins")}
        # per molecule: the label-free predicted formula and its anchor status
        pred = {}
        for m in ids:
            wk = walks.get(m)
            if wk is not None and len(wk["fk"]):
                pred[m] = (int(wk["fk"][0]), float(wk["post"][0]))
        log(f"{ds}: {len(ids):,} molecules, {len(by_batch)} batches")
        for bname, bm in sorted(by_batch.items()):
            t0 = time.time()
            sim, shift = BDN.compute_batch_pairs([spectra.get(m, []) for m in bm], sim_mode="modcos", min_matched=MIN_MATCHED, window_da=WINDOW_DA)
            for ia, ma in enumerate(bm):
                row = {"dataset": ds, "molecule_id": ma, "batch": bname, "batch_size": len(bm)}
                fm = fmol.loc[ma] if ma in fmol.index else None
                row["consensus_mass"] = float(fm["consensus_mass"]) if fm is not None else float("nan")
                tk = tf.get(ma)
                row["true_fk"] = tk
                wk = walks.get(ma)
                # where the true formula stands
                cat, rk, tkn = "no_answer_formula", None, False
                if tk is not None:
                    hit = np.flatnonzero(wk["fk"] == np.uint64(tk)) if wk is not None else np.zeros(0, np.int64)
                    if len(hit):
                        rk, tkn = int(wk["rank"][hit[0]]), bool(wk["taken"][hit[0]])
                        cat = "handed_on" if tkn else "walked_not_handed_on"
                    else:
                        tm = float(rules.mass_of(rules.unpack_keys(np.array([tk], np.uint64)))[0])
                        inside = fm is not None and any(lo <= tm < hi for lo, hi in zip(fm["window_lo"], fm["window_hi"]))
                        cat = "absent_in_window_not_scored" if inside else "absent_outside_window"
                row.update({"true_category": cat, "true_rank": rk, "true_taken": tkn,
                            "n_taken": int(wk["taken"].sum()) if wk is not None else 0,
                            "n_known": int(len(wk["fk"])) if wk is not None else 0})
                walk_set = set(int(x) for x in wk["fk"]) if wk is not None else set()
                # qualifying neighbours and their votes
                neigh = [(ib, mb) for ib, mb in enumerate(bm) if ib != ia and sim[ia, ib] >= MIN_MODCOS]
                row["n_qualifying_neighbours"] = len(neigh)
                for rule_name, anchor_pred in _anchor_rules(neigh, pred, lib):
                    exact = {"1step": False, "2step": False, "zero": False}
                    votes_true, votes_other = False, False
                    for mb, pk in anchor_pred:
                        pv = rules.unpack_keys(np.array([pk], np.uint64))[0].astype(np.int64)
                        if tk is not None:
                            tv = rules.unpack_keys(np.array([tk], np.uint64))[0].astype(np.int64)
                            dv = tv - pv
                            if not dv.any():
                                exact["zero"] = True
                            for nm, dvecs in delta_vecs.items():
                                if (dvecs == dv).all(axis=1).any():
                                    exact[nm] = True
                        # the vote: pred + delta for delta in 0, 1-step, 2-step, inside the molecule's walk
                        cand = np.vstack([pv[None, :], pv[None, :] + delta_vecs["1step"], pv[None, :] + delta_vecs["2step"]])
                        ok = cand[(cand >= 0).all(axis=1) & (cand <= rules.KEY_MAX[None, :]).all(axis=1)]
                        vk = set(int(x) for x in rules.pack_keys(ok)) & walk_set if len(ok) else set()
                        if tk is not None and tk in vk:
                            votes_true = True
                        if vk - ({tk} if tk is not None else set()):
                            votes_other = True
                    row[f"{rule_name}__n_anchor_neigh"] = len(anchor_pred)
                    row[f"{rule_name}__exact_12"] = exact["1step"] or exact["2step"]
                    row[f"{rule_name}__exact_012"] = exact["1step"] or exact["2step"] or exact["zero"]
                    row[f"{rule_name}__votes_true"] = votes_true
                    row[f"{rule_name}__votes_other_only"] = votes_other and not votes_true
                per_mol.append(row)
            log(f"  {bname}: {len(bm)} molecules, pairs in {time.time() - t0:.1f} s")
    df = pd.DataFrame(per_mol)
    meta = mols.set_index("molecule_id")
    df["pubchem_only"] = df["molecule_id"].map(meta["pubchem_only"]).astype(bool)
    out_dir = OUT / "track1c_batch_formula_net"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "phase0_per_molecule.parquet", index=False)
    record = summarize(df, delta_counts={"1step": len(d1), "2step_not_in_1step": len(d2)}, zero=zero)
    record["seconds"] = round(time.time() - t_start, 1)
    (HERE / "phase0_headroom.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"wrote {HERE / 'phase0_headroom.json'}")


def _anchor_rules(neigh, pred, lib):
    """(rule name, [(neighbour, its predicted formula key)]) for every anchor rule: the formula stage's own posterior of
    the first formula at three thresholds, and that rule at 0.90 or a library hit in noref / twins."""
    out = []
    for p in ANCHOR_POSTERIORS:
        out.append((f"post{int(round(p * 100))}", [(mb, pred[mb][0]) for _, mb in neigh if mb in pred and pred[mb][1] >= p]))
    for mode in ("noref", "twins"):
        lst = []
        for _, mb in neigh:
            if mb in lib[mode]:
                lst.append((mb, lib[mode][mb]))
            elif mb in pred and pred[mb][1] >= ANCHOR_POSTERIORS[0]:
                lst.append((mb, pred[mb][0]))
        out.append((f"post90_or_lib_{mode}", lst))
    return out


def summarize(df: pd.DataFrame, delta_counts: dict, zero) -> dict:
    slices = {
        "np_0_4": df["dataset"].isin(NP_DATASETS),
        "enveda_0_4": df["dataset"] == "enveda_natural_products",
        "timsbench": df["dataset"] == "timsbench_plant_standards",
        "public_np_0_4": df["dataset"] == "public_natural_products",
        "gnps_0_4": df["dataset"] == "gnps_timstof_stress",
        "dev_0_4": pd.Series(True, index=df.index),
    }
    mass = df["consensus_mass"].to_numpy(np.float64)
    bands = {"le400": mass <= 400.0, "gt400": mass > 400.0}
    rules_ = [c.split("__")[0] for c in df.columns if c.endswith("__exact_12")]

    def rank_bucket(r):
        if r is None or (isinstance(r, float) and np.isnan(r)):
            return "absent"
        r = int(r)
        return "1" if r == 1 else "2" if r == 2 else "3_8" if r <= 8 else "9_20" if r <= 20 else "gt20"

    df = df.copy()
    df["rank_bucket"] = [rank_bucket(r) for r in df["true_rank"]]
    missed = df["true_category"] != "handed_on"
    in_walk = df["true_category"].isin(["handed_on", "walked_not_handed_on"])
    out = {"what": "Phase 0 of Idea #24: headroom of within-batch formula networking before the shortlist (folds 0-4 of the four "
                   "development datasets; external_check excluded; no CASMI file read)",
           "profile": PROFILE, "formula_options": FORMULA_OPTIONS,
           "link": {"modified_cosine_min": MIN_MODCOS, "matched_peaks_min": MIN_MATCHED, "neutral_mass_window_da": WINDOW_DA,
                    "same_polarity": True, "spectra_view": VIEW},
           "deltas": {**delta_counts, "source": "virtual_np_grounded.UNIQUE_DELTAS (1-step) and deep_reach_gen.TWO_STEP_DELTAS (2-step)"},
           "anchor_rules": {
               "post90/post95/post99": "the formula -> isomer stage's own posterior of the molecule's first formula (A = 4.8, known-structure counts) >= 0.90/0.95/0.99; the anchor's predicted formula is that first formula",
               "post90_or_lib_<mode>": "post90, or a Track 1A library hit in the dev04 cube with the answer's references hidden (noref) or the query's twins hidden (twins); a library anchor's predicted formula is the formula of its library-promoted candidate"},
           "batches": "Track 1C rule over folds 0-4 only: Enveda one batch, TIMS Bench one batch, Public NP one per source_studies, GNPS random <=400 (seed 0)",
           "batch_sizes": {ds: sorted(Counter(df.loc[df["dataset"] == ds, "batch"]).values(), reverse=True) for ds in DEV_DATASETS},
           "slices": {}}
    for sname, smask in slices.items():
        s = smask.to_numpy(bool)
        rec = {"n": int(s.sum())}
        rec["true_category"] = {k: int(v) for k, v in Counter(df.loc[s, "true_category"]).items()}
        rec["true_rank_bucket_all"] = {k: int(v) for k, v in Counter(df.loc[s, "rank_bucket"]).items()}
        m = s & missed.to_numpy(bool)
        rec["a_not_handed_on"] = int(m.sum())
        rec["a_not_handed_on_by_mass"] = {b: int((m & bm).sum()) for b, bm in bands.items()}
        rec["b_rank_bucket_of_not_handed_on"] = {k: int(v) for k, v in Counter(df.loc[m, "rank_bucket"]).items()}
        rec["a_not_handed_on_by_category"] = {k: int(v) for k, v in Counter(df.loc[m, "true_category"]).items()}
        rec["c_oracle_ceiling"] = {}
        rec["c_oracle_ceiling_actionable"] = {}
        rec["rank1_ceiling_context"] = {}
        rec["top2_ceiling_context"] = {}
        rec["d_at_risk"] = {}
        rec["d_at_risk_true_at_rank1"] = {}
        rec["anchor_links"] = {}
        for r in rules_:
            e12 = df[f"{r}__exact_12"].to_numpy(bool)
            e012 = df[f"{r}__exact_012"].to_numpy(bool)
            walked = (df["true_category"] == "walked_not_handed_on").to_numpy(bool)
            rec["c_oracle_ceiling"][r] = {"exact_1_or_2_step": int((m & e12).sum()), "exact_0_1_or_2_step": int((m & e012).sum()),
                                          "by_mass_exact_1_or_2_step": {b: int((m & e12 & bm).sum()) for b, bm in bands.items()}}
            rec["c_oracle_ceiling_actionable"][r] = {"exact_1_or_2_step": int((s & walked & e12).sum()),
                                                     "exact_0_1_or_2_step": int((s & walked & e012).sum())}
            not1 = s & in_walk.to_numpy(bool) & (df["rank_bucket"] != "1").to_numpy(bool)
            not12 = s & in_walk.to_numpy(bool) & ~df["rank_bucket"].isin(["1", "2"]).to_numpy(bool)
            rec["rank1_ceiling_context"][r] = {"true_in_walk_not_rank1": int(not1.sum()), "exact_1_or_2_step": int((not1 & e12).sum()),
                                               "exact_0_1_or_2_step": int((not1 & e012).sum()),
                                               "anchor_votes_include_true": int((not1 & df[f"{r}__votes_true"].to_numpy(bool)).sum())}
            rec["top2_ceiling_context"][r] = {"true_in_walk_beyond_rank2": int(not12.sum()), "exact_1_or_2_step": int((not12 & e12).sum()),
                                              "exact_0_1_or_2_step": int((not12 & e012).sum())}
            handed = s & ~missed.to_numpy(bool)
            risk = handed & df[f"{r}__votes_other_only"].to_numpy(bool)
            rec["d_at_risk"][r] = int(risk.sum())
            rec["d_at_risk_true_at_rank1"][r] = int((risk & (df["rank_bucket"] == "1").to_numpy(bool)).sum())
            rec["anchor_links"][r] = {"molecules_with_an_anchor_link": int((s & (df[f"{r}__n_anchor_neigh"].to_numpy() > 0)).sum()),
                                      "links": int(df.loc[s, f"{r}__n_anchor_neigh"].sum()),
                                      "molecules_whose_votes_include_true": int((s & df[f"{r}__votes_true"].to_numpy(bool)).sum()),
                                      "molecules_whose_votes_are_other_only": int((s & df[f"{r}__votes_other_only"].to_numpy(bool)).sum())}
        rec["molecules_with_a_qualifying_neighbour"] = int((s & (df["n_qualifying_neighbours"].to_numpy() > 0)).sum())
        out["slices"][sname] = rec
    c = out["slices"]["np_0_4"]["c_oracle_ceiling"]
    best = max(v["exact_1_or_2_step"] for v in c.values())
    out["early_stop_rule"] = {"rule": "stop if the oracle ceiling (c) on np_0_4 is under 15 molecules",
                              "ceiling_np_0_4_most_generous_anchor_rule": best, "stop": bool(best < 15)}
    return out


def context() -> None:
    """Where the final ranking puts the answer for the molecules the audit names: the dev04 cube's frozen
    wave_d_s4_t1a baseline (place of the answer, noref and twins). Adds `context_final_place` to phase0_headroom.json.
    A molecule whose answer is already at place 1 cannot gain from a better formula rank."""
    df = pd.read_parquet(OUT / "track1c_batch_formula_net" / "phase0_per_molecule.parquet")
    base = pd.read_parquet(INPUTS / "dev04_cube" / "baselines" / "wave_d_s4_t1a_per_mol.parquet").set_index("molecule_id")
    rec = json.loads((HERE / "phase0_headroom.json").read_text())

    def bucket(p):
        return "absent_or_gt25" if not np.isfinite(p) or p > 25 else "1" if p == 1 else "2_25"

    def places(mask) -> dict:
        out = {}
        for mode in ("noref", "twins"):
            p = df.loc[mask, "molecule_id"].map(base[f"place_{mode}"]).to_numpy(np.float64)
            out[mode] = {k: int(v) for k, v in Counter(bucket(x) for x in p).items()}
        return out

    is_np = df["dataset"].isin(NP_DATASETS).to_numpy(bool)
    in_walk = df["true_category"].isin(["handed_on", "walked_not_handed_on"]).to_numpy(bool)
    rank = df["true_rank"].to_numpy(np.float64)
    not1 = in_walk & (np.nan_to_num(rank, nan=0.0) > 1)
    missed = (df["true_category"] != "handed_on").to_numpy(bool)
    ctx = {"baseline": "dev04 cube, frozen wave_d_s4_t1a (its candidate lists come from the evaluation runs' formula stage at ppm 10, "
                       "with the S4 formula llr written over them; the chain above uses the profile's ppm 15)",
           "np_0_4": {"a_not_handed_on": places(is_np & missed), "true_in_walk_not_rank1": places(is_np & not1)}}
    for r in ("post90", "post95", "post99", "post90_or_lib_noref", "post90_or_lib_twins"):
        e = df[f"{r}__exact_12"].to_numpy(bool)
        ctx["np_0_4"][f"rank1_ceiling_{r}"] = places(is_np & not1 & e)
        ctx[f"enveda_0_4_rank1_ceiling_{r}"] = places((df["dataset"] == "enveda_natural_products").to_numpy(bool) & not1 & e)
    cols = ["dataset", "molecule_id", "batch", "consensus_mass", "true_category", "true_rank", "n_taken", "n_known", "n_qualifying_neighbours",
            *[f"{r}__exact_12" for r in ("post90", "post90_or_lib_noref", "post90_or_lib_twins")]]
    lst = df.loc[is_np & missed, cols].copy()
    lst["place_noref_wave_d_s4_t1a"] = lst["molecule_id"].map(base["place_noref"])
    ctx["np_0_4_not_handed_on_molecules"] = json.loads(lst.to_json(orient="records"))
    rec["context_final_place"] = ctx
    (HERE / "phase0_headroom.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(json.dumps(ctx, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chain")
    c.add_argument("--processes", type=int, default=4)
    sub.add_parser("audit")
    sub.add_parser("context")
    a = ap.parse_args()
    if a.cmd == "chain":
        chain(a.processes)
    elif a.cmd == "audit":
        audit()
    else:
        context()


if __name__ == "__main__":
    main()
