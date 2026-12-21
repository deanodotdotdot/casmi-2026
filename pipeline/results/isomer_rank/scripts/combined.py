"""The three changes that gained on 17 November 2026, combined into one set of weights, and read (the branch exp-combined).

The changes: the ranker's cosine as the mean of three checkpoints (ranker_ensemble.md), the class-share natural-product
prior drawn before the shortlist (structure_prior.md, its second follow-up) and the substructure form of the analogue
term (analogue_variants.md). Each was read alone against the default set; this harness reads them together and each
combination of them, on the same molecules, with the same arithmetic.

  capture DATASET --base B   runs the ranking stage, library off, on the reading's inputs (the pubchem-only-share
                             tree's isomer-stage directories; the never-seen subsets of Public natural products and
                             GNPS timsTOF stress written by the ensemble experiment) with one base:
                               b00  the default set (sim67's cosine, the plain prior)
                               b10  the mean of three checkpoints' cosines, the plain prior
                               b01  sim67's cosine, the class-share NP prior before the shortlist
                               b11  both: the combined base
                             The ranker's cosine is read from the ensemble experiment's pooled cosines (the stage's own
                             arithmetic, checked there against the stage). It keeps every shortlisted row with its raw
                             scorer values, the first 30 rows outside the shortlist and the answers' rows; with --lists
                             it keeps each molecule's analogue lists as analogue_variants.py does. GLACIER's
                             simulations: the stores below are read, what is missing is simulated into this checkout's
                             cache.
  dev                        the development reading of the combinations (both views), the refit of f, l and an.
  ...

Read-only on every build/ but this checkout's.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
VIEW = "up_to_3_spectra"
ENS = Path("/home/dean/mass-spec-exp-ranker-ensemble/build/ranker_ensemble")  # the pooled cosines of each checkpoint, the subsets (read only)
SP = Path("/home/dean/mass-spec-exp-structure-prior/build/structure_prior")  # every candidate's NP-likeness (read only)
AV = Path("/home/dean/mass-spec-exp-analogue-variants/build/analogue_variants")  # the default's capture and the analogue lists (read only)
OUT = ROOT / "build" / "combined"
STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV",
          MAIN / "build/glacier/isomers/simulations/MH_35eV", MAIN / "build/glacier/cache/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"),
          Path("/home/dean/mass-spec-exp-ranker-ensemble/build/glacier/cache/MH_35eV"),
          Path("/home/dean/mass-spec-exp-structure-prior/build/glacier/cache/MH_35eV"),
          Path("/home/dean/mass-spec-exp-shortlist-depth/build/glacier/cache/MH_35eV"),
          Path("/home/dean/mass-spec-exp-joint-fit/build/glacier/cache/MH_35eV")]  # read only
CACHE = ROOT / "build" / "glacier" / "cache" / "MH_35eV"  # this checkout's: appended
KEEP_OUTSIDE = 30
DEFAULT = "ranker-glacier-fragments-analogues"
ENSEMBLE = "ranker-mean-of-three-glacier-fragments-analogues"
NPSHARE = "ranker-glacier-fragments-analogues-npshare-before"
SUBSTRUCTURE = "ranker-glacier-fragments-analogues-substructure"
NEW_SET = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before"
PROVISIONAL = "combined-provisional"  # the combined base in memory: f, l and an the substructure set's until they are refitted
BASES = {"b00": (DEFAULT, "sim67"), "b10": (ENSEMBLE, "mean3"), "b01": (NPSHARE, "sim67"), "b11": (PROVISIONAL, "mean3"),
         "final": (NEW_SET, "mean3")}  # final: the written set itself (the guard)
# round 2 (the manager's request of 17:10): every base again with the embedding-analogue term computed (its raw values
# captured; the weights refitted by `dev2`), and the combined base at two lower PubChem-only NP weights
EMBEDDING = "ranker-glacier-fragments-analogues-embedding"
EMB_LIB = Path("/home/dean/mass-spec-exp-embedding-analogues/build/isomer_rank/embedding_library")  # read only (546 MiB)
SIM67_CACHE = MAIN / "build/evaluation_cosines/sim67"
ROUND2 = {"e00": ("b00", None), "e10": ("b10", None), "e01": ("b01", None), "e11": ("b11", None), "e11w10": ("b11", 1.0), "e11w15": ("b11", 1.5)}
ANNOTATED_SET = "ranker-mean-of-three-glacier-fragments-substructure-npflag"  # the annotated-side family's set (no NP share)
ANNOTATED_SET_EMB = ANNOTATED_SET + "-embedding"
BOTH_SET_EMB = NEW_SET + "-embedding"
BASES.update({"finalA": (ANNOTATED_SET_EMB, "mean3"), "finalB": (BOTH_SET_EMB, "mean3")})  # round 2's written sets themselves (their guards)
# round 3 (the manager's request of 18:10): the batch term, a second pass whose first pass is each family form's own order
BATCH = "ranker-glacier-fragments-analogues-batch"
ROUND3 = {"bA_eb": "annotated side, embedding and batch", "bA_b": "annotated side, batch only",
          "bB_eb": "both sides, embedding and batch", "bB_b": "both sides, batch only"}
RULE3 = ("Round 3 (written 18:20, before any reading of round 3): each family is read in four forms (with the embedding and the batch "
         "term, with the batch term only, with the embedding term only, with neither), f, l, an, e and ba refitted around each form's base "
         "and cross-fitted by fold. The chosen form of a family is the one with the largest value of its own criterion (the annotated side: "
         "the real view's board-like change; both sides: 0.64 x real + 0.36 x pseudo); within 0.001 of the largest, the form with fewer "
         "components; between the embedding and the batch term at equal count, the batch term. A form already read on the external check "
         "(round 1 or 2) is not read again; a new one is read once.")


def round3_block(base: str) -> dict:
    """The set a round-3 capture runs: the family form's own weights (round 2's written set, or round 2's development fit
    of the form without the embedding term), and the batch term's ba and constants (its own set's)."""
    from pipeline.isomer_rank import weights as W
    fam, form = base[1], base.split("_")[1]
    if form == "eb":
        block = {k: v for k, v in W.COMBINER[ANNOTATED_SET_EMB if fam == "A" else BOTH_SET_EMB].items() if k != "provenance"}
    elif fam == "B":
        block = {k: v for k, v in W.COMBINER[NEW_SET].items() if k != "provenance"}
    else:  # ensemble + substructure + npflag, round 2's fit on every development fold
        d2 = json.loads((ROOT / "pipeline/results/isomer_rank/combined_dev2.json").read_text())
        fit = d2["fits"]["ensemble+substructure+npflag, refit"]["all_folds"]
        block = {k: v for k, v in W.COMBINER[ENSEMBLE].items() if k != "provenance"}
        block.update({"analogue_form": W.COMBINER[SUBSTRUCTURE]["analogue_form"], "npflag": W.COMBINER[NPFLAG]["npflag"],
                      "npflag_before_shortlist": W.COMBINER[NPFLAG]["npflag_before_shortlist"], "f": fit["f"], "l": fit["l"], "an": fit["an"]})
    block.update({k: W.COMBINER[BATCH][k] for k in ("ba", "batch_eps", "batch_rule") if k in W.COMBINER[BATCH]})
    return block


def batch_labels(ds: str) -> dict | None:
    """{molecule_id: batch}: Public natural products' source library (its own experiment's batches); None: the run is one batch."""
    if ds != "public_natural_products":
        return None
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d = d.set_index("case_id") if "case_id" in d.columns else d
    return {m: s.split(";")[0].split(":")[0] + ":" + s for m, s in d.source_studies.fillna("").items()}
SUBSETS = ("public_natural_products", "gnps_timstof_stress")  # read on the ensemble experiment's never-seen subsets


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def provisional_block() -> dict:
    """The combined base: the ensemble set's block (mean of three, b 30.3994, c and GLACIER's setting held), the
    substructure set's analogue form and its f, l, an (provisional: refitted by `dev`), the NP set's class-share
    weights before the shortlist. Every number copied from the three sets' files."""
    from pipeline.isomer_rank import weights as W
    ens = json.loads(W.set_file(ENSEMBLE).read_text())
    sub = json.loads(W.set_file(SUBSTRUCTURE).read_text())
    nps = json.loads(W.set_file(NPSHARE).read_text())
    block = {k: v for k, v in ens.items() if k != "provenance"}
    for k in ("c", "glacier_sha256", "adduct", "energy_ev", "instrument", "eps", "analogue_eps", "power", "centring", "shortlist"):
        if block[k] != nps[k] or block[k] != sub[k]:
            raise SystemExit(f"the three sets disagree on {k}: {block[k]}, {nps[k]}, {sub[k]}")
    block.update({k: sub[k] for k in ("f", "l", "an", "analogue_form")})
    block.update({k: nps[k] for k in ("np_annotated", "np_pubchem_only", "np_before_shortlist")})
    return block


def install(name: str, block: dict) -> None:
    from pipeline.isomer_rank import weights as W
    W.COMBINER[name] = {**block, "provenance": {"in memory": "combined.py"}}


def candidates_dir(ds: str) -> Path:
    return ENS / "subsets" / ds / "formula_to_isomer" if ds in SUBSETS else TREE / ds / VIEW / "formula_to_isomer"


def spectra_file(ds: str) -> Path:
    rec = json.loads((TREE / ds / VIEW / f"isomer_rank_{DEFAULT.replace('-', '_')}_nolib" / "record.json").read_text())
    return Path(rec["input"]["spectra"])


def pooled(ds: str, which: str) -> np.ndarray:
    """Every candidate row's cosine (rows of candidates_dir(ds)): sim67's, or the mean of the three checkpoints'
    (each pooled by the stage's arithmetic; a row without one checkpoint's cosine has none, as scorers.checkpoint_mean)."""
    if which == "sim67":
        return np.load(ENS / "pooled" / "sim67" / f"{ds}.npy")
    return np.mean(np.stack([np.load(ENS / "pooled" / ck / f"{ds}.npy") for ck in ("sim67", "sim50", "final30")]), axis=0)


def ranks(mol, perm):
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    r = np.empty(len(mol), np.int64)
    r[perm] = np.arange(len(perm)) - starts[pm] + 1
    return r


def capture(ds: str, base: str, processes: int, lists: bool, out_root: Path = OUT, check_stage: bool = False) -> None:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import REFERENCE_DIR, analogue as A, combiner, scorers, score as S, stage, structure_prior
    import analogue_variants as AVC
    from pipeline.isomer_rank import weights as W
    if base in ROUND2:  # the round-1 base with the embedding term (and another PubChem-only NP weight)
        b1, wp = ROUND2[base]
        name1, cos_kind = BASES[b1]
        if name1 == PROVISIONAL:
            install(PROVISIONAL, provisional_block())
        block = {**{k: v for k, v in W.COMBINER[name1].items() if k != "provenance"},
                 **{k: W.COMBINER[EMBEDDING][k] for k in ("e", "embedding_k", "embedding_tau", "embedding_eps")}}
        if wp is not None:
            block["np_pubchem_only"] = wp
        name = f"round2-{base}"
        install(name, block)
    elif base.startswith("S_"):  # a written set itself, by name (round 3's guards)
        name, cos_kind = base[2:], "mean3"
    elif base in ROUND3:
        install(PROVISIONAL, provisional_block())
        name, cos_kind = f"round3-{base}", "mean3"
        install(name, round3_block(base))
    else:
        name, cos_kind = BASES[base]
    if name == PROVISIONAL:
        install(PROVISIONAL, provisional_block())
    o = out_root / base / ds
    if (o / "record.json").exists():
        log(f"[{ds} {base}] {o} exists")
        return
    try:
        o.mkdir(parents=True)  # the claim on the directory: a second capture of it stops here
    except FileExistsError:
        log(f"[{ds} {base}] {o} is being written by another capture (or one that stopped): not run")
        return
    cos_all = pooled(ds, cos_kind)
    cap: dict = {}
    orig = (combiner.combine, combiner.order, scorers.ranker_cosine, A.AnalogueIndex.find, structure_prior.share_spread)

    def ranker_cosine(setting, candidates, spectra_path, molecules, mol, rows, ki, ranker, cosines, threads, processes, log_, queries=None):
        t0 = time.time()
        cos, without, fill = scorers.fill_missing_cosines(cos_all[rows], mol, len(molecules))
        cap["rows"], cap["molecules"] = rows, molecules
        if queries is not None:  # sim67's query embeddings (the embeddings file's tower), by molecule id from its cosine cache
            from pipeline.isomer_rank.cosine_cache import Cache
            c = Cache(SIM67_CACHE / ds)
            qv = np.load(c.path / "query_vectors.npy", mmap_mode="r")
            sp = c.spectra
            code = {m: i for i, m in enumerate(molecules)}
            peaks = sp.n_peaks.to_numpy() > 0
            for m, idx in sp.groupby("molecule_id", sort=False).indices.items():
                if m in code:
                    v = np.asarray(qv[idx], np.float32)
                    queries[code[m]] = v[scorers._used(v, peaks[idx])]
        return cos, without, {"source": f"combined.py: {cos_kind} (the ensemble experiment's pooled cosines)", "model": cos_kind,
                              "ranker_sha256": setting.get("ranker_sha256"), "seconds": round(time.time() - t0, 1), **fill}

    def combine(cfg, prior, scores, mol, without=None):
        cols, total = orig[0](cfg, prior, scores, mol, without)
        cap.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
        return cols, total

    def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
        perm, promoted = orig[1](cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
        cap.update(short=short, perm=perm, formula_rank=formula_rank)
        return perm, promoted

    def share_spread(mol, ann, values, wa, wp):
        cap["np"] = np.asarray(values, np.float64).copy()
        return orig[4](mol, ann, values, wa, wp)

    combiner.combine, combiner.order, scorers.ranker_cosine, structure_prior.share_spread = combine, order, ranker_cosine, share_spread
    from pipeline.isomer_rank import batch_term
    orig_relatives = batch_term.relatives
    labels = batch_labels(ds) if base in ROUND3 else None
    if labels is not None:  # the relatives among the molecules of one batch only (the run's molecules split by label)
        def relatives(spectra, n_relatives=batch_term.N_RELATIVES, processes=1):
            lab = np.array([labels.get(m, "") for m in cap["molecules"]], object)
            codes = [np.zeros(0, np.int64) for _ in spectra]
            sims = [np.zeros(0) for _ in spectra]
            counts = {"pairs_measured": 0, "pairs_with_matched_peaks": 0, "molecules_with_a_relative_at_0.5": 0}
            for g in np.unique(lab):
                idx = np.flatnonzero(lab == g)
                if len(idx) < 2:
                    continue
                c_, s_, k_ = orig_relatives([spectra[i] for i in idx], n_relatives, processes)
                for j, i in enumerate(idx):
                    codes[i], sims[i] = idx[np.asarray(c_[j], np.int64)], np.asarray(s_[j])
                for k, v in k_.items():
                    if isinstance(v, (int, float)):
                        counts[k] = counts.get(k, 0) + v
            counts["batches"] = int(len(np.unique(lab)))
            return codes, sims, counts
        batch_term.relatives = relatives
    if lists:
        AVC.EXTRA.clear()
        A.AnalogueIndex.find = AVC.find
    t0 = time.time()
    try:
        stage.run(candidates_dir(ds), spectra_file(ds), o / "stage", reference=None, hide=None, weights=name,
                  cosines=str(MAIN / "build/evaluation_cosines/sim67" / ds), threads=1, processes=processes,
                  analogue_reference=REFERENCE_DIR, analogue_hide=TREE / ds / VIEW / "hide_noref.parquet", structures=None,
                  simulations=[d for d in STORES if d.is_dir()], simulation_cache=CACHE, log=lambda s: log(f"[{ds} {base}] {s}"),
                  **({"embedding_library": EMB_LIB} if base in ROUND2 or base in ROUND3 or "embedding" in name else {}))
    finally:
        combiner.combine, combiner.order, scorers.ranker_cosine, A.AnalogueIndex.find, structure_prior.share_spread = orig
        batch_term.relatives = orig_relatives
    log(f"[{ds} {base}] stage {time.time() - t0:.0f} s")
    rows = cap["rows"]
    cols = list(dict.fromkeys(["molecule_id", "key", "smiles", "formula_key", "formula_rank", "pmid_count", "patent_count", "in_coconut", "n_taxa",
                               *S.ANNOTATION_FLAGS]))
    c = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=cols).to_pandas().iloc[rows].reset_index(drop=True)
    mol = cap["mol"]
    cl, sc = cap["cols"], cap["scores"]
    short = np.zeros(len(mol), bool)
    short[cap["short"]] = True
    perm = cap["perm"]
    rank = ranks(mol, perm)
    outside = ~short[perm]
    pm = mol[perm]
    cum = np.cumsum(outside)
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    before = np.r_[0, cum][starts]
    out_rank = np.zeros(len(mol), np.int64)
    out_rank[perm] = np.where(outside, cum - before[pm], 0)
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    is_acc = np.array([k in accepted.get(m, ()) for m, k in zip(c.molecule_id.values, c.key.values)])
    keep = short | ((out_rank >= 1) & (out_rank <= KEEP_OUTSIDE)) | is_acc
    nan = np.full(len(mol), np.nan)
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "row": rows.astype(np.int64), "key": c.key.values, "smiles": c.smiles.values,
                      "formula_key": c.formula_key.values, "formula_rank": c.formula_rank.values,
                      "annotated": c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).values,
                      "prior": cap["prior"], "formula": cl["formula"], "spectral": cl["spectral"], "simulated": np.nan_to_num(cl["simulated"], nan=0.0),
                      "raw_glacier": sc.get("glacier", nan), "raw_frag": sc["frag"], "raw_loss": sc["loss"], "raw_ana": sc["ana"],
                      "raw_emb": sc.get("emb", nan), "raw_batch": sc.get("batch", nan),
                      "analogue": cl["analogue"], "total": cap["total"], "np": cap.get("np", nan),
                      "shortlisted": short, "rank": rank, "outside_rank": out_rank, "accepted": is_acc})
    t = t[keep].reset_index(drop=True)
    t.loc[~t.shortlisted, "smiles"] = None
    t.to_parquet(o / "rows.parquet", index=False)
    if lists:
        index = AVC.EXTRA.pop("__index__")
        frames, q = [], []
        for mid, (f, specs) in AVC.EXTRA.items():
            if f is not None and len(f):
                frames.append(f.assign(molecule_id=mid))
            for i, (prec, mass, sign, n) in enumerate(specs):
                q.append((mid, i, prec, mass, sign, n))
        an = pd.concat(frames, ignore_index=True)
        an["key"] = index.mol_keys[an.key_index.to_numpy()]
        pol_of = index.sign_of[an.spectrum.to_numpy()]
        mass = np.empty(len(an))
        for s_, p in index.pol.items():
            sel = pol_of == s_
            mass[sel] = p.mass[index.where[an.spectrum.to_numpy()[sel]]]
        an["ref_mass"] = mass
        an.to_parquet(o / "analogues.parquet", index=False)
    rec = json.loads((o / "stage" / "record.json").read_text())
    record = {"dataset": ds, "base": base, "set": name, "cosine": cos_kind, "candidates": str(candidates_dir(ds)), "spectra": str(spectra_file(ds)),
              "weights": {k: (float(v) if np.ndim(v) == 0 else "per molecule") for k, v in cap["cfg"].weights.items()},
              "rows_kept": int(len(t)), "rows": int(len(mol)), "molecules": int(t.molecule_id.nunique()), "keep_outside": KEEP_OUTSIDE,
              "analogue_lists": bool(lists), "stage_timing_s": rec.get("timing"), "simulated": rec.get("simulated"), "seconds": round(time.time() - t0, 1)}
    (o / "record.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    if check_stage:
        shutil.move(str(o / "stage"), str(o / "stage_kept"))
    else:
        shutil.rmtree(o / "stage")
    log(f"[{ds} {base}] wrote {o}: {len(t):,} rows ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------- the development reading

DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
FOLDS = ("0", "1", "2", "3", "4")
CUT = 25
SHIPPED = {DEFAULT: None, ENSEMBLE: None, NPSHARE: None, SUBSTRUCTURE: None}  # read from the set files
FORMS = ("default", "sub5_top3")  # analogue_variants_read's names: the shipped form and the substructure form
WEIGHT_REAL, WEIGHT_PSEUDO = 0.64, 0.36  # the manager's objective (structure_prior.md, second follow-up)
COMPONENTS = ("ensemble", "npshare", "substructure", "npflag")  # the mean of three's cosine, the class-share NP prior before the shortlist,
# the substructure form of the analogue term, the annotated class divided by in_coconut or in_taxonomy (after the shortlist)
RULE = ("Written before any external reading of the combination (17 November 2026, 15:45; the fourth change, npflag, added at the "
        "manager's request at 15:50, before any reading). The combination is every change together, f, l and an refitted around its "
        "base and cross-fitted by fold. For each change, the combination without it (the other changes, f, l and an refitted the "
        "same way) is read on the same development molecules. The objective is 0.64 x the real view's board-like MRR@25 change + "
        "0.36 x the pseudo-PubChem-only view's, pooled over the development molecules (Enveda natural products, TIMS Bench plant "
        "standards, Public natural products never seen; folds 0 to 4), each against the default set. A change is dropped when "
        "the combination without it reads a higher objective than the combination with it by more than 0.0005; when more than "
        "one would be, the one whose removal raises the objective most is dropped and the rule is applied again to what remains.")
NPFLAG = "ranker-glacier-fragments-analogues-npflag"


def shipped_weights(name: str) -> tuple:
    from pipeline.isomer_rank import weights as W
    w = W.COMBINER[name]
    return (float(w["f"]), float(w["l"]), float(w["an"]))


class Data:
    """One dataset's captured rows under one base (the shortlisted rows with their raw scorer values, 30 more, the
    answers), its analogue lists and the reading's columns."""

    def __init__(self, ds: str, base: str, mols, lists_from: Path | None = None):
        import analogue_variants_read as AVR
        self.ds, self.base = ds, base
        p = OUT / base / ds / "rows.parquet"
        self.source = str(p)
        r = pd.read_parquet(p)
        keep = set(mols)
        self.rows = r[r.molecule_id.isin(keep)].sort_values(["molecule_id", "row"]).reset_index(drop=True)
        la = lists_from if lists_from is not None else AV / ds / "analogues.parquet"
        an = pd.read_parquet(la)
        self.an = an[an.molecule_id.isin(keep)]
        info = AVR.reading()
        info = info[info.dataset == ds]
        gs = AVR.glacier_seen(ds)
        self.info = info.assign(glacier_seen=gs.reindex(info.index).fillna(False).astype(bool).to_numpy()).loc[list(mols)]
        self.short = self.rows[self.rows.shortlisted].reset_index(drop=True)
        self.prom = {c: AVR.promoted(ds, c) for c in ("twins", "noref")}


def dev_molecules(ds: str) -> list:
    import analogue_variants_read as AVR
    info = AVR.reading()
    info = info[info.dataset == ds]
    return sorted(AVR.dev_molecules(info))


class Full:
    """Every candidate of a dataset's development molecules (the ensemble experiment's capture of the default set:
    the rows of candidates_dir), with what a view's prior and shortlist need: the class flags and literature counts,
    the formula fit, sim67's and the mean of three's cosines, NP-likeness (the structure-prior experiment's every
    candidate), the answers, formula-only's library hits with the twins hidden, and the molecule's reachability."""

    def __init__(self, ds: str, mols):
        from pipeline.evaluation import catalog
        from pipeline.isomer_rank import score as S, weights as W
        import pyarrow.compute as pc
        t = pq.read_table(ENS / "runs" / "default" / f"{ds}.parquet", columns=["molecule_id", "row", "key", "formula_rank", "formula"],
                          filters=pc.field("molecule_id").isin(list(mols))).to_pandas()
        t["molecule_id"] = t.molecule_id.astype(str)
        t = t.sort_values("row").reset_index(drop=True)
        c = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=["pmid_count", "patent_count", *S.ANNOTATION_FLAGS]).to_pandas()
        c = c.iloc[t.row.to_numpy()].reset_index(drop=True)
        npa = pd.read_parquet(SP / "np_all" / f"{ds}.parquet", columns=["molecule_id", "key", "np"])
        t = t.merge(npa, on=["molecule_id", "key"], how="left", validate="many_to_one")
        self.mol_ids, self.mol = np.unique(t.molecule_id.to_numpy(), return_inverse=True)
        self.n_mol = len(self.mol_ids)
        self.row = t.row.to_numpy()
        self.key = t.key.to_numpy(object)
        self.obt_w = None  # round 5: npobt's weight, when set (annotation_kind.obtainable on the copied table)
        self.ann = c[list(S.ANNOTATION_FLAGS)].fillna(False).astype(bool).any(axis=1).to_numpy()
        self.pmid, self.patent = c.pmid_count.to_numpy(), c.patent_count.to_numpy()
        fl = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=["in_coconut", "in_taxonomy"]).to_pandas().iloc[t.row.to_numpy()]
        self.flag = (fl.in_coconut.fillna(False).astype(bool) | fl.in_taxonomy.fillna(False).astype(bool)).to_numpy()
        self.formula = t.formula.to_numpy(np.float64)
        self.formula_rank = t.formula_rank.to_numpy()
        self.np = t.np.to_numpy(np.float64)  # NaN: share_spread gives it its molecule's mean
        self.np_missing = int(np.isnan(self.np).sum())
        from pipeline.isomer_rank import scorers
        self.cos = {k: np.nan_to_num(scorers.fill_missing_cosines(pooled(ds, k)[self.row], self.mol, self.n_mol)[0], nan=0.0)
                    for k in ("sim67", "mean3")}  # as the stage fills a row without a cosine
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        self.answer = np.array([k in acc.get(m, ()) for m, k in zip(t.molecule_id, t.key)])
        tw = pq.read_table(TREE / ds / VIEW / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        tw = tw[tw.promoted].sort_values(["molecule_id", "rank"])
        tw["order"] = tw.groupby("molecule_id").cumcount()
        po = t[["molecule_id", "key"]].merge(tw[["molecule_id", "key", "order"]], on=["molecule_id", "key"], how="left").order.to_numpy()
        self.promoted_order = np.where(np.isfinite(po), po, 1e9)
        self.lam = float(W.COMBINER["ranker"]["lambda"])
        self.q = S.Q
        import analogue_variants_read as AVR
        info = AVR.reading()
        self.reach = info[info.dataset == ds].reachable.astype(bool).reindex(self.mol_ids).fillna(False).to_numpy(bool)
        self.fold = info[info.dataset == ds].fold.astype(str).reindex(self.mol_ids).to_numpy()

    def priors(self, pseudo: bool, nps: tuple | None, flag_w: float | None) -> tuple[np.ndarray, np.ndarray]:
        """The prior that draws the shortlist (the class-share NP spread when `nps` = (w_annotated, w_pubchem_only)) and
        the prior of the final score (that spread times the npflag spread, exp(flag_w) for an annotated candidate
        in_coconut or in_taxonomy, after the shortlist), in the real or the pseudo view."""
        from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
        ann = self.ann & ~self.answer if pseudo else self.ann
        pmid = np.where(self.answer, 0, self.pmid) if pseudo else self.pmid
        patent = np.where(self.answer, 0, self.patent) if pseudo else self.patent
        spread = None if nps is None else structure_prior.share_spread(self.mol, ann, self.np, nps[0], nps[1])
        p1 = S.prior(ann, self.mol, pmid, patent, self.lam, self.q, self.n_mol, spread=spread)
        if flag_w is None:
            return p1, p1
        fs = annotation_kind.spread(ann, self.flag, flag_w)
        if self.obt_w is not None:
            if not hasattr(self, "obt"):
                from pipeline import paths as Pth
                self.obt = annotation_kind.obtainable(list(self.key), Pth.OUT / annotation_kind.TABLE)
            fs = fs * np.where(ann & self.obt, np.exp(self.obt_w), 1.0)
        p2 = S.prior(ann, self.mol, pmid, patent, self.lam, self.q, self.n_mol, spread=fs if spread is None else spread * fs)
        return p1, p2

    def read(self, pseudo: bool, cos: str, b: float, nps: tuple | None, T_by_row: dict, real_short_rows: np.ndarray, flag_w: float | None = None) -> dict:
        """Each molecule's board-like reciprocal rank under a view: the prior (the answers re-classed PubChem-only, their
        literature counts 0, in the pseudo view), the shortlist drawn by prior + formula + b * cosine, and the base's real
        shortlist's terms T (GLACIER's, the fragment and analogue terms with the configuration's weights) on the rows both
        shortlists hold; the npflag division in the final score only."""
        p1, p2 = self.priors(pseudo, nps, flag_w)
        s1 = p1 + self.formula + b * self.cos[cos]
        perm = np.lexsort((self.row, self.formula_rank, -s1, self.mol))
        pm = self.mol[perm]
        pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
        short = np.zeros(len(s1), bool)
        short[perm[pos < 100]] = True
        in_real = np.isin(self.row, real_short_rows)
        T = np.zeros(len(s1))
        idx = np.flatnonzero(short & in_real)
        T[idx] = [T_by_row[r] for r in self.row[idx]]
        score = s1 + (p2 - p1) + T
        perm = np.lexsort((self.row, self.formula_rank, -score, self.promoted_order, self.mol))
        pm = self.mol[perm]
        place_of = np.empty(len(perm), np.int64)
        place_of[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
        place = np.full(self.n_mol, np.inf)
        np.minimum.at(place, self.mol[self.answer], place_of[self.answer])
        ok = (place <= CUT) & self.reach
        ins = np.zeros(self.n_mol, bool)
        np.logical_or.at(ins, self.mol[self.answer], short[self.answer])
        return {"rr": pd.Series(np.where(ok, 1.0 / place, 0.0), index=self.mol_ids), "hit": pd.Series(ok.astype(float), index=self.mol_ids),
                "in_shortlist": pd.Series(ins.astype(float), index=self.mol_ids), "short": short, "entrants_without_terms": int((short & ~in_real).sum())}


COS_OF = {"b00": "sim67", "b01": "sim67", "b10": "mean3", "b11": "mean3"}
NP_OF = {"b00": False, "b10": False, "b01": True, "b11": True}


def cell(parts) -> str:
    return "+".join(c for c in COMPONENTS if c in parts) or "none"


def configs() -> dict:
    """name: (base, analogue form, weights: "refit" or a shipped set's name, npflag on). Every cell of the four changes
    with f, l and an refitted (cross-fitted by fold), and each shipped single set as shipped."""
    out = {"default": ("b00", "default", DEFAULT, False), "ensemble alone, as shipped": ("b10", "default", ENSEMBLE, False),
           "npshare alone, as shipped": ("b01", "default", NPSHARE, False), "substructure alone, as shipped": ("b00", "sub5_top3", SUBSTRUCTURE, False),
           "npflag alone, as shipped": ("b00", "default", NPFLAG, True)}
    import itertools
    for k in range(len(COMPONENTS) + 1):
        for parts in itertools.combinations(COMPONENTS, k):
            base = f"b{int('ensemble' in parts)}{int('npshare' in parts)}"
            out[f"{cell(parts)}, refit"] = (base, "sub5_top3" if "substructure" in parts else "default", "refit", "npflag" in parts)
    return out


def view_data(d: "Data", f: "Full", nps, flag_w) -> "Data":
    """The base's captured rows with the npflag division added to the prior of the real view (after the shortlist: the
    shortlist and its terms do not move)."""
    import copy
    p1, p2 = f.priors(False, nps, flag_w)
    delta = pd.Series(p2 - p1, index=f.row)
    e = copy.copy(d)
    e.rows = d.rows.copy()
    dl = delta.reindex(e.rows.row.to_numpy()).to_numpy()
    if np.isnan(dl).any():
        raise ValueError(f"{d.ds}: rows without a prior change")
    e.rows["prior"] = e.rows.prior + dl
    e.rows["total"] = e.rows.total + dl
    e.short = e.rows[e.rows.shortlisted].reset_index(drop=True)
    return e


def dev(a) -> None:
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT  # its library flags' cache: this checkout's (a copy of the analogue experiment's)
    if not (OUT / "library_flags.parquet").exists():
        shutil.copy(AV / "library_flags.parquet", OUT / "library_flags.parquet")
    install(PROVISIONAL, provisional_block())
    nps = (float(W.COMBINER[NPSHARE]["np_annotated"]), float(W.COMBINER[NPSHARE]["np_pubchem_only"]))
    flag_w = float(W.COMBINER[NPFLAG]["npflag"])
    b_of = {"sim67": float(W.COMBINER["ranker"]["b"]), "mean3": float(W.COMBINER["ranker-mean-of-three"]["b"])}
    datasets = a.datasets
    mols = {ds: dev_molecules(ds) for ds in datasets}
    log("molecules: " + ", ".join(f"{ds} {len(m)}" for ds, m in mols.items()))
    CONFIGS = configs()
    bases = sorted({c[0] for c in CONFIGS.values()})
    data, K = {}, {}
    variants = {f: AVR.VARIANTS[f] for f in FORMS}
    for b in bases:
        data[b] = [Data(ds, b, mols[ds]) for ds in datasets]
        Ks = AVR.compute_K(data[b], variants, a.processes)
        for d in data[b]:
            K[(b, d.ds)] = Ks[d.ds]
        log(f"base {b}: K computed")
    checks = {}
    for b in bases:  # the harness's ana of the base's own form against the stage's captured raw_ana
        form = 1 if b == "b11" else 0
        for d in data[b]:
            valid, k = K[(b, d.ds)]
            checks[f"{b}:{d.ds}"] = float(np.abs(AVR.ana_of(d.short, valid, k[:, form], AVR.EPS) - d.short.raw_ana.to_numpy()).max())
    log(f"ana of the base's own form against the stage's, max |diff|: {checks}")
    fulls = {ds: Full(ds, mols[ds]) for ds in datasets}
    log("full tables: " + ", ".join(f"{ds} {len(f.row):,} rows, NP missing {f.np_missing}" for ds, f in fulls.items()))
    out = {"rule": RULE, "molecules": {ds: len(m) for ds, m in mols.items()}, "ana_check": checks, "configs": {}, "fits": {},
           "captures": {b: [d.source for d in data[b]] for b in bases}}
    per = []
    for name, (b, form, wsrc, flag) in CONFIGS.items():
        fi = FORMS.index(form)
        datas = [view_data(d, fulls[d.ds], nps if NP_OF[b] else None, flag_w) if flag else d for d in data[b]]
        shorts = []
        for d in datas:
            valid, k = K[(b, d.ds)]
            shorts.append(d.short.assign(dataset=d.ds, ana_v=AVR.ana_of(d.short, valid, k[:, fi], AVR.EPS),
                                         fold=d.info.fold.reindex(d.short.molecule_id).astype(str).to_numpy(),
                                         fitted=(~d.info.trained_on.astype(bool) & ~d.info.glacier_seen).reindex(d.short.molecule_id).to_numpy(bool)))
        if wsrc == "refit":
            sh = pd.concat(shorts, ignore_index=True)
            first = pd.concat([d.rows[d.rows.accepted].groupby("molecule_id").row.min().rename("first_row").reset_index().assign(dataset=d.ds) for d in datas])
            sh = sh.merge(first, on=["dataset", "molecule_id"], how="left")
            sh["first_accepted"] = sh.row == sh.first_row
            s = AVR.comparison_sets(sh[sh.fitted & sh.fold.isin(FOLDS)])
            full = AVR.fit(s, "ana_v")
            by_fold = {k: AVR.fit(s[s.fold != k], "ana_v") for k in FOLDS}
            out["fits"][name] = {"all_folds": full, "by_fold": by_fold}
            wfold = {k: (v["f"], v["l"], v["an"]) for k, v in by_fold.items()}
        else:
            w = shipped_weights(wsrc)
            wfold = {k: w for k in FOLDS}
            out["fits"][name] = {"shipped": dict(zip(("f", "l", "an"), w)), "set": wsrc}
        for d, x in zip(datas, shorts):
            wm = {m: wfold[str(f)] for m, f in zip(d.info.index, d.info.fold.astype(str))}
            p = AVR.places(d, x.ana_v.to_numpy(), wm).reindex(d.info.index)
            fm = np.array([wfold[f][0] for f in x.fold]), np.array([wfold[f][1] for f in x.fold]), np.array([wfold[f][2] for f in x.fold])
            T = x.simulated.to_numpy() + fm[0] * x.raw_frag.to_numpy() + fm[1] * x.raw_loss.to_numpy() + fm[2] * x.ana_v.to_numpy()
            T_by_row = dict(zip(x.row.to_numpy(), T))
            f = fulls[d.ds]
            pr = {view: f.read(view == "pseudo", COS_OF[b], b_of[COS_OF[b]], nps if NP_OF[b] else None, T_by_row, x.row.to_numpy(),
                               flag_w if flag else None) for view in ("real", "pseudo")}
            same = int((pr["real"]["rr"].reindex(p.index).fillna(0.0).to_numpy() == AVR.rr(p.twins.to_numpy())).sum())
            out.setdefault("full_table_check", {})[f"{name}:{d.ds}"] = {"molecules": int(len(p)), "real_view_rr_equal_to_the_capture": same,
                                                                        "pseudo_entrants_without_terms": pr["pseudo"]["entrants_without_terms"]}
            per.append(pd.DataFrame({"molecule_id": p.index, "dataset": d.ds, "config": name, "fold": d.info.fold.astype(str).to_numpy(),
                                     "rr_twins": AVR.rr(p.twins.to_numpy()), "rr_noref": AVR.rr(p.noref.to_numpy()),
                                     "hit_twins": (p.twins.to_numpy() <= CUT).astype(float),
                                     # a molecule without a candidate is in no full table: its answer is unreachable (0)
                                     "rr_pseudo": pr["pseudo"]["rr"].reindex(p.index).fillna(0.0).to_numpy(),
                                     "in_short_pseudo": pr["pseudo"]["in_shortlist"].reindex(p.index).fillna(0.0).to_numpy(),
                                     "rr_real_full": pr["real"]["rr"].reindex(p.index).fillna(0.0).to_numpy()}))
        log(f"{name}: read")
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / "dev_per_molecule.parquet", index=False)
    base = per[per.config == "default"].set_index(["dataset", "molecule_id"])
    rows = {}
    for name in CONFIGS:
        x = per[per.config == name].set_index(["dataset", "molecule_id"]).reindex(base.index)
        r = {}
        for col, lab in (("rr_twins", "real board-like"), ("rr_noref", "real no reference"), ("rr_pseudo", "pseudo board-like")):
            for scope in ("pooled",) + tuple(datasets):
                xs = x[col] if scope == "pooled" else x.loc[scope, col]
                bs = base[col] if scope == "pooled" else base.loc[scope, col]
                dlt = (xs - bs).to_numpy()
                lo, hi = AVR.boot(dlt)
                r[f"{lab} | {scope}"] = {"mrr": round(float(xs.mean()), 4), "diff": round(float(dlt.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                         "up": int((dlt > 0).sum()), "down": int((dlt < 0).sum()), "n": int(len(dlt))}
        r["pseudo in the shortlist"] = round(float(x.in_short_pseudo.mean()), 4)
        r["objective"] = round(WEIGHT_REAL * r["real board-like | pooled"]["diff"] + WEIGHT_PSEUDO * r["pseudo board-like | pooled"]["diff"], 5)
        rows[name] = r
        log(f"{name:55s} real {r['real board-like | pooled']['diff']:+.4f} noref {r['real no reference | pooled']['diff']:+.4f} "
            f"pseudo {r['pseudo board-like | pooled']['diff']:+.4f} objective {r['objective']:+.5f}")
    out["configs"] = rows
    # the rule, applied from every change together
    keep = set(COMPONENTS)
    steps = []
    while keep:
        obj = rows[f"{cell(keep)}, refit"]["objective"]
        without = {c: rows[f"{cell(keep - {c})}, refit"]["objective"] for c in sorted(keep)}
        worse = {c: v - obj for c, v in without.items() if v - obj > 0.0005}
        steps.append({"changes": cell(keep), "objective": obj, "objective_without": without, "dropped": max(worse, key=worse.get) if worse else None})
        log(f"the rule: {steps[-1]}")
        if not worse:
            break
        keep -= {max(worse, key=worse.get)}
    out["rule_applied"] = {"steps": steps, "chosen": cell(keep)}
    (OUT / "dev.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


# ------------------------------------------------------------------------------------------------ the set, written

RECORD = ROOT / "pipeline/results/isomer_rank/combined.json"


def write_set(a) -> Path:
    """weight_sets/<NEW_SET>.json: the provisional block (every number copied from the three sets' files) with f, l and
    an fitted on every development fold (dev.json, the configuration "combined (all three), refit"). No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    d = json.loads((OUT / "dev.json").read_text())
    chosen = d["rule_applied"]["chosen"]
    if chosen not in ("ensemble+npshare+substructure", "ensemble+npshare+substructure+npflag"):
        raise SystemExit(f"the rule chose {chosen}: this command writes the three or four changes together")
    fit = d["fits"][f"{chosen}, refit"]
    block = provisional_block()
    if "npflag" in chosen:
        from pipeline.isomer_rank import weights as W2
        block.update({k: W2.COMBINER[NPFLAG][k] for k in ("npflag", "npflag_before_shortlist")})
    block.update({k: fit["all_folds"][k] for k in ("f", "l", "an")})
    spread = {k: {"min": min(v[k] for v in fit["by_fold"].values()), "max": max(v[k] for v in fit["by_fold"].values())} for k in ("f", "l", "an")}
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/combined.py write-set (from build/combined/dev.json: no number typed)",
        "record": str(RECORD.relative_to(ROOT)), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "page": "pipeline/results/isomer_rank/combined.md",
        "held": {"a, lambda, b, the three checkpoints, the adduct weights, the pooling": f"{ENSEMBLE} (ranker-mean-of-three: b 30.3994, fitted relative to sim67's)",
                 "c and GLACIER's setting, the constants of the fragment and analogue terms, the centring, the shortlist": "the default set's, as in all three sets",
                 "np_annotated, np_pubchem_only, np_before_shortlist": NPSHARE, "analogue_form": SUBSTRUCTURE},
        "refitted": {"f, l, an": "fitted together around the combined base (the mean of three's cosine, the class-share NP prior before the shortlist, "
                                 "GLACIER's term held), as fit.py --fit fragments --glacier-runs fits them: the comparison sets are the shortlisted "
                                 "candidates of the answer's formula and class, the offset the prior + formula + spectral + GLACIER's term; the "
                                 "molecules of folds 0 to 4 of the three natural-product development datasets that neither the ranker nor GLACIER "
                                 "saw; L-BFGS-B, L2 1e-4 (analogue_variants_read.fit)",
                     "comparison_sets": fit["all_folds"]["sets"], "mean_log_probability": fit["all_folds"]["mean_log_probability"],
                     "spread_between_folds": spread},
        "chosen_by": "the rule of combined.py (RULE), on the development folds: " + chosen,
        "decision": "a candidate set, not the default: the combination of the changes of 17 November 2026 (combined.md)"}
    if "npflag" in chosen:
        block["provenance"]["held"]["npflag, npflag_before_shortlist"] = NPFLAG
    path = W.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")
    return path


# --------------------------------------------------------------------------------------------- the external reading

EXTERNAL = ("casmi2022_transfer", "casmi2017")


def molecules(ds: str) -> pd.DataFrame:
    """The reading's molecules with the strata's flags (the consensus-term and ensemble harnesses' definitions)."""
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def board_places(ds: str, ranked: Path, mols) -> pd.Series:
    """Each molecule's board-like place (twins hidden): formula-only's library hits under that condition first, then the
    library-off run's order (its first 100), as pipeline_readings.py assembles it; inf beyond."""
    from pipeline.evaluation import catalog
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    r = pq.read_table(ranked, columns=["molecule_id", "rank", "key"]).to_pandas().sort_values(["molecule_id", "rank"])
    by = {m: g.key.tolist() for m, g in r.groupby("molecule_id")}
    import analogue_variants_read as AVR
    prom = AVR.promoted(ds, "twins")
    out = {}
    for m in mols:
        a = acc.get(m, set())
        p = prom.get(m, [])
        pi = [i for i, k in enumerate(p) if k in a]
        if pi:
            out[m] = pi[0] + 1
            continue
        ps = set(p)
        rest = [k for k in by.get(m, []) if k not in ps]
        j = next((i for i, k in enumerate(rest) if k in a), None)
        out[m] = len(p) + j + 1 if j is not None else np.inf
    return pd.Series(out)


def rows_of(ds: str, d: pd.DataFrame) -> list:
    never = ~d.trained_on & d.reachable & d.no_reference_left
    if ds == "casmi2022_transfer":
        return [("key row: never seen, no reference spectrum left, annotated answer", never & d.klass.eq("annotated")),
                ("PubChem-only answers of the same stratum", never & d.klass.eq("pubchem_only")),
                ("the whole stratum (never seen, no reference spectrum left)", never), ("whole dataset", d.index == d.index)]
    return [("whole dataset", d.index == d.index), ("never seen, no reference spectrum left", never),
            ("the same, annotated answer", never & d.klass.eq("annotated")), ("the same, PubChem-only answer", never & d.klass.eq("pubchem_only"))]


def rr_of(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(p <= CUT, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def treatment_label(name: str) -> str:
    return name.replace("-", "_") + "__set"  # pipeline_readings.py's reading of a --treatment-set


def external(a) -> None:
    """The chosen set's external reading, once: its run through the ranking stage end to end by pipeline_readings.py
    --treatment-set (library off, the reading's inputs, the three checkpoints' cosine caches, GLACIER simulating what no
    store holds into this checkout's cache), assembled board-like (twins hidden) as the reading assembles every set, and
    paired by molecule against the default set's places of the same tree."""
    import analogue_variants_read as AVR
    from pipeline import paths as P
    runs = P.runs_dir()
    t = treatment_label(a.set)
    res = {"set": a.set, "runs": str(runs), "reading": t, "datasets": {}}
    for ds in a.datasets:
        pm = pd.read_parquet(runs / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        d = molecules(ds)
        place = pm[f"place_{t}_twins"].reindex(d.index).fillna(np.inf)
        base = pm[f"place_{DEFAULT.replace('-', '_')}_twins"].reindex(d.index).fillna(np.inf)
        info = AVR.reading()
        ref = info[info.dataset == ds]["place_ranker_glacier_fragments_analogues_twins"].reindex(d.index).fillna(np.inf)
        same = int((rr_of(base) == rr_of(ref)).sum())
        log(f"[{ds}] the default's places against the pubchem-only-share reading: {same} of {len(d)} equal")
        rec = json.loads((runs / ds / VIEW / f"isomer_rank_{t}_nolib" / "record.json").read_text())
        rows = []
        for lab, sel in rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x, y = np.where(reach, rr_of(place.reindex(ids)), 0.0), np.where(reach, rr_of(base.reindex(ids)), 0.0)
            lo, hi = AVR.boot(x - y)
            rows.append({"row": lab, "n": int(len(ids)), "default": round(float(y.mean()), 4), "set": round(float(x.mean()), 4),
                         "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                         "up": int((x > y).sum()), "down": int((x < y).sum()),
                         "hit25_default": round(float(((base.reindex(ids) <= CUT).to_numpy() & reach).mean()), 3),
                         "hit25_set": round(float(((place.reindex(ids) <= CUT).to_numpy() & reach).mean()), 3)})
            log(f"[{ds}] {lab:70s} n {len(ids):4d} {y.mean():.4f} -> {x.mean():.4f} {x.mean() - y.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
                f"hit@25 {rows[-1]['hit25_default']:.3f} -> {rows[-1]['hit25_set']:.3f}")
        res["datasets"][ds] = {"rows": rows, "default_reproduces_the_reading": {"equal": same, "molecules": int(len(d))},
                               "timing_s": rec.get("timing"), "stage_record": str(runs / ds / VIEW / f"isomer_rank_{t}_nolib" / "record.json")}
    rows22 = res["datasets"].get("casmi2022_transfer", {}).get("rows", [])
    key = next((r for r in rows22 if r["row"].startswith("key row")), None)
    pub = next((r for r in rows22 if r["row"].startswith("PubChem-only")), None)
    if key and pub:
        res["forecast"] = {"repository_rule": {"low": round(0.409 + 0.26 * key["diff"], 3), "high": round(0.409 + 0.57 * key["diff"], 3),
                                               "rule": "the board has moved by 0.26 to 0.57 of the key row's gain (AGENTS.md; board 0.409)"},
                           "manager_regression": {"change": round(0.44 * key["diff"] + 0.63 * pub["diff"], 4),
                                                  "board": round(0.409 + 0.44 * key["diff"] + 0.63 * pub["diff"], 3),
                                                  "rule": "the manager's regression over the ten pipelines the board scored (0.44 x key row + 0.63 x PubChem-only row), "
                                                          "not the repository's rule"},
                           "sum_of_the_singles": {"key_row": 0.037, "pubchem_only_row": 0.049,
                                                  "note": "the three changes' own external readings, summed (ledger); npflag alone: key +0.013, PubChem-only -0.004"}}
        log(f"forecast: {res['forecast']}")
    (OUT / f"external_{a.set}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")


def guard(a) -> None:
    """The protocol's guard (read, never fitted on): GNPS timsTOF stress's never-seen molecules of folds 0 to 4 (the
    ensemble experiment's sample of 150 PubChem-only and 150 annotated answers), the chosen set (its base captured, its
    shortlisted rows scored with the set's f, l and an from the captured raw terms) against the default set's reading."""
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    ds = "gnps_timstof_stress"
    base = {NEW_SET: "final", ANNOTATED_SET_EMB: "finalA", BOTH_SET_EMB: "finalB"}.get(a.set, "S_" + a.set)
    r = pd.read_parquet(OUT / base / ds / "rows.parquet")  # the set itself through the stage (capture --base final, finalA, finalB)
    r = r.sort_values(["molecule_id", "row"]).reset_index(drop=True)
    total = r.total.to_numpy()
    d = molecules(ds).loc[sorted(r.molecule_id.unique())]
    prom = {c: AVR.promoted(ds, c) for c in ("twins", "noref")}
    places = {}
    for m, g in r.assign(total=total).groupby("molecule_id"):
        g = g.sort_values(["total", "formula_rank", "row"], ascending=[False, True, True])
        ks = g.key.tolist()
        acc = set(g.key[g.accepted])
        rec = {}
        for c in ("twins", "noref"):
            p = prom[c].get(m, [])
            pi = [i for i, k in enumerate(p) if k in acc]
            if not acc:
                rec[c] = np.inf
            elif pi:
                rec[c] = pi[0] + 1
            else:
                ps = set(p)
                rest = [k for k in ks if k not in ps]
                j = next((i for i, k in enumerate(rest) if k in acc), None)
                rec[c] = len(p) + j + 1 if j is not None else np.inf
        places[m] = rec
    pl = pd.DataFrame(places).T.reindex(d.index)
    info = AVR.reading()
    info = info[info.dataset == ds].reindex(d.index)
    out = {"set": a.set, "molecules": int(len(d)), "rows": []}
    for c, lab in (("twins", "board-like"), ("noref", "no reference")):
        base = info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf)
        for k in ("pubchem_only", "annotated"):
            ids = d.index[d.klass.eq(k)]
            x, y = rr_of(pl.loc[ids, c]), rr_of(base.loc[ids])
            lo, hi = AVR.boot(x - y)
            out["rows"].append({"answers": k, "condition": lab, "n": int(len(ids)), "default": round(float(y.mean()), 4), "set": round(float(x.mean()), 4),
                                "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())})
            log(f"guard {k:13s} {lab:13s} n {len(ids)} {y.mean():.4f} -> {x.mean():.4f} {(x - y).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    (OUT / f"guard_{a.set}.json").write_text(json.dumps(out, indent=1) + "\n")


CHECK_SETS = {DEFAULT: Path("/home/dean/mass-spec"), ENSEMBLE: Path("/home/dean/mass-spec-exp-ranker-ensemble"),
              NPSHARE: Path("/home/dean/mass-spec-exp-structure-prior"), SUBSTRUCTURE: Path("/home/dean/mass-spec-exp-analogue-variants"),
              NPFLAG: Path("/home/dean/mass-spec-exp-annotated-subclass"),
              "ranker-glacier-fragments-analogues-embedding": Path("/home/dean/mass-spec-exp-embedding-analogues"),
              "ranker-glacier-fragments-analogues-batch": Path("/home/dean/mass-spec-exp-batch-analogues"),
              "ranker-glacier-fragments-analogues-npflag-obtainable": Path("/home/dean/mass-spec-exp-annotated-subclass")}  # each set, and the checkout whose code wrote it
RUN_ONE = """
import sys, json
root, out, ds, name, cos, stores, emb = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5]), json.loads(sys.argv[6]), sys.argv[7]
sys.path.insert(0, root)
from pipeline.isomer_rank import REFERENCE_DIR, stage
tree = "%s/" + ds + "/%s"
spectra = json.load(open(tree + "/isomer_rank_ranker_glacier_fragments_analogues_nolib/record.json"))["input"]["spectra"]
stage.run(tree + "/formula_to_isomer", spectra, out, reference=None, hide=None, weights=name, cosines=cos, threads=1, processes=4,
          analogue_reference=REFERENCE_DIR, analogue_hide=tree + "/hide_noref.parquet", structures=None, simulations=stores, simulation_cache=False,
          log=lambda s: None, **({"embedding_library": emb} if "embedding" in name else {}))
"""


def check_sets(a) -> None:
    """Each merged set's output through this branch's stage against the same set through the code of the branch that
    wrote it, on one small dataset, library off, the same inputs (the ranked lists and scores of every molecule)."""
    import subprocess
    res = {}
    for name, root in CHECK_SETS.items():
        if a.sets and name not in a.sets:
            continue
        cos = ([str(MAIN / "build/evaluation_cosines/sim67" / a.dataset), str(ENS / "cosines/sim50" / a.dataset), str(ENS / "cosines/final30" / a.dataset)]
               if "mean-of-three" in name else str(MAIN / "build/evaluation_cosines/sim67" / a.dataset))
        stores = [str(d) for d in STORES + [CACHE] if d.is_dir()]
        outs = {}
        for who, code in (("theirs", root), ("ours", ROOT)):
            o = OUT / "check_sets" / a.dataset / f"{name}_{who}"
            if not (o / "ranked.parquet").exists():
                shutil.rmtree(o, ignore_errors=True)
                subprocess.run([sys.executable, "-I", "-c", RUN_ONE % (TREE, VIEW), str(code), str(o), a.dataset, name, json.dumps(cos), json.dumps(stores),
                                str(EMB_LIB)], check=True)
            outs[who] = pq.read_table(o / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
        x, y = outs["theirs"], outs["ours"]
        same = len(x) == len(y) and (x.molecule_id.values == y.molecule_id.values).all() and (x.key.values == y.key.values).all()
        res[name] = {"code_of": str(root), "rows": int(len(x)), "same_order": bool(same),
                     "max_abs_score_difference": float(np.abs(x.score.values - y.score.values).max()) if same else None}
        log(f"{name}: {res[name]}")
    f = OUT / f"check_sets_{a.dataset}.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **res}, indent=1) + "\n")


READING_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "casmi2022_transfer", "casmi2017")  # the treatment's: every checkpoint's cache


def reading_tree(a) -> None:
    """The branch's reading tree (build/evaluation_runs/branches/exp-combined/<dataset>/up_to_3_spectra) seeded with the
    default pipeline's standard runs of the pubchem-only-share reading, copied (never linked): their code and inputs
    are this branch's for those four sets (the merges leave the default set's output unchanged), so pipeline_readings.py
    reads them as this run's and runs the treatment only. Public natural products and GNPS timsTOF stress get their
    records and per-molecule table only: their treatment is not run (the two further checkpoints' caches cover the
    never-seen subsets the experiments read, not the whole datasets)."""
    from pipeline import paths as P
    out = P.runs_dir()
    copied = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "casmi2017", "casmi2022_transfer", "public_natural_products", "gnps_timstof_stress"):
        src, dst = TREE / ds / VIEW, out / ds / VIEW
        if dst.exists():
            log(f"{dst} exists")
            continue
        dst.mkdir(parents=True)
        standard = [p for p in src.iterdir() if p.is_dir() and p.name.startswith("isomer_rank_") and "__" not in p.name]
        if ds in READING_DATASETS:
            for p in [src / "formula_to_isomer", *standard]:
                shutil.copytree(p, dst / p.name)
            for f in ("hide.json", "hide_noref.parquet", "hide_twins.parquet"):
                shutil.copyfile(src / f, dst / f)
        else:
            for p in [src / "formula_to_isomer", *standard]:
                (dst / p.name).mkdir()
                shutil.copyfile(p / "record.json", dst / p.name / "record.json")
            for f in ("reading.json", "hide.json"):
                shutil.copyfile(src / f, dst / f)
            pm = pd.read_parquet(src / "per_molecule.parquet")  # without the other branch's treatments (its runs are not copied)
            pm[[c for c in pm.columns if "__" not in c]].to_parquet(dst / "per_molecule.parquet")
        copied[ds] = {"from": str(src), "what": "the standard runs" if ds in READING_DATASETS else "records and the per-molecule table only"}
        log(f"{ds}: {copied[ds]}")
    (out / "seeded_from.json").write_text(json.dumps(copied, indent=1) + "\n")


def stage_check(a) -> None:
    """The set through the stage (pipeline_readings.py's treatment run) against the harness's reading of the same
    weights (the set's f, l and an on every fold, the npflag division added after the shortlist), molecule by molecule,
    under both library conditions, on the development datasets the reading ran."""
    import analogue_variants_read as AVR
    from pipeline import paths as P
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT
    install(PROVISIONAL, provisional_block())
    w = W.COMBINER[NEW_SET]
    nps, flag_w = (float(w["np_annotated"]), float(w["np_pubchem_only"])), (float(w["npflag"]) if "npflag" in w else None)
    t = treatment_label(NEW_SET)
    res = {}
    for ds in a.datasets:
        mols = dev_molecules(ds)
        d = Data(ds, "b11", mols)
        valid, k = AVR.compute_K([d], {f: AVR.VARIANTS[f] for f in FORMS}, 4)[ds]
        if flag_w is not None:
            d = view_data(d, Full(ds, mols), nps, flag_w)
        ana = AVR.ana_of(d.short, valid, k[:, 1], AVR.EPS)
        p = AVR.places(d, ana, {m: (float(w["f"]), float(w["l"]), float(w["an"])) for m in d.info.index}).reindex(d.info.index)
        pm = pd.read_parquet(P.runs_dir() / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        out = {}
        for c in ("twins", "noref"):
            st = pm[f"place_{t}_{c}"].reindex(d.info.index).fillna(np.inf).to_numpy()
            hs = p[c].to_numpy()
            out[c] = {"molecules": int(len(hs)), "same_place": int((rr_of(st) == rr_of(hs)).sum()),
                      "mrr_stage": round(float(rr_of(st).mean()), 4), "mrr_harness": round(float(rr_of(hs).mean()), 4)}
        res[ds] = out
        log(f"{ds}: {out}")
    (OUT / "stage_check.json").write_text(json.dumps(res, indent=1) + "\n")

# ------------------------------------------------------------------------------- round 2: the embedding term, two families

COMPONENTS2 = ("ensemble", "npshare", "substructure", "npflag", "embedding")
FAMILIES = {"annotated-side": ("ensemble", "substructure", "npflag", "embedding"),  # no NP share; the rule on the real view
            "both-sides": ("ensemble", "npshare", "substructure", "npflag", "embedding")}  # the rule on 0.64 x real + 0.36 x pseudo
RULE2 = ("Round 2 (written 17:15, before any reading of round 2): the same rule as round 1 (a change is dropped when the combination "
         "without it reads a higher objective than the combination with it by more than 0.0005; when more than one would be, the one "
         "whose removal raises it most, and again on what remains), applied from every change of a family together: the "
         "annotated-side family (ensemble, substructure, npflag, embedding; no NP share) on the real view's board-like change "
         "alone, the both-sides family (the four of round 1 and the embedding term) on 0.64 x real + 0.36 x pseudo. f, l, an and "
         "e (when the embedding term is in) are refitted around each base and cross-fitted by fold as in round 1.")


def cell2(parts) -> str:
    return "+".join(c for c in COMPONENTS2 if c in parts) or "none"


def fit_cols(s: pd.DataFrame, cols: list) -> dict:
    """analogue_variants_read.fit with the columns given (raw_frag, raw_loss, the analogue term, and raw_emb when the
    embedding term is in): the answer's conditional log-likelihood in its comparison set, the offset the prior + formula
    + spectral + GLACIER's term, L2 1e-4."""
    import analogue_variants_read as AVR
    code = pd.factorize(s.dataset + "|" + s.molecule_id)[0]
    seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    ans = np.flatnonzero(s.is_answer.to_numpy())
    lens = np.diff(np.r_[seg, len(code)])
    X = s[cols].to_numpy(np.float64)
    off = (s.prior + s.formula + s.spectral + s.simulated).to_numpy(np.float64)
    r = AVR.maximise(X, off, ans, seg, lens, np.full(len(seg), 1.0 / len(seg)))
    names = ["f", "l", "an", "e", "ba"][:len(cols)]  # positional: a caller with other columns renames them (dev3)
    return {**{n: round(float(v), 4) for n, v in zip(names, r.x)}, "sets": int(len(seg)), "mean_log_probability": round(-float(r.fun), 4)}


def configs2() -> dict:
    """name: (base, form, weights ("refit" or a set's name), npflag, embedding)."""
    import itertools
    out = {"default": ("e00", "default", DEFAULT, False, False), "embedding alone, as shipped": ("e00", "default", EMBEDDING, False, True),
           "recorded both-sides set (4 changes), as written": ("e11", "sub5_top3", NEW_SET, True, False)}
    for k in range(len(COMPONENTS2) + 1):
        for parts in itertools.combinations(COMPONENTS2, k):
            base = f"e{int('ensemble' in parts)}{int('npshare' in parts)}"
            out[f"{cell2(parts)}, refit"] = (base, "sub5_top3" if "substructure" in parts else "default", "refit", "npflag" in parts, "embedding" in parts)
    for w, b in (("1.0", "e11w10"), ("1.5", "e11w15")):
        for emb in (False, True):
            parts = ("ensemble", "npshare", "substructure", "npflag") + (("embedding",) if emb else ())
            out[f"{cell2(parts)} at w_pubchem_only {w}, refit"] = (b, "sub5_top3", "refit", True, emb)
    return out


def dev2(a) -> None:
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT
    install(PROVISIONAL, provisional_block())
    w_ann = float(W.COMBINER[NPSHARE]["np_annotated"])
    nps_of = {"e00": None, "e10": None, "e01": (w_ann, float(W.COMBINER[NPSHARE]["np_pubchem_only"])),
              "e11": (w_ann, float(W.COMBINER[NPSHARE]["np_pubchem_only"])), "e11w10": (w_ann, 1.0), "e11w15": (w_ann, 1.5)}
    cos_of = {"e00": "sim67", "e01": "sim67", "e10": "mean3", "e11": "mean3", "e11w10": "mean3", "e11w15": "mean3"}
    flag_w = float(W.COMBINER[NPFLAG]["npflag"])
    b_of = {"sim67": float(W.COMBINER["ranker"]["b"]), "mean3": float(W.COMBINER["ranker-mean-of-three"]["b"])}
    datasets = a.datasets
    mols = {ds: dev_molecules(ds) for ds in datasets}
    CONF = configs2()
    bases = sorted({c[0] for c in CONF.values()})
    data, K = {}, {}
    variants = {f: AVR.VARIANTS[f] for f in FORMS}
    for b in bases:
        data[b] = [Data(ds, b, mols[ds]) for ds in datasets]
        Ks = AVR.compute_K(data[b], variants, a.processes)
        for d in data[b]:
            K[(b, d.ds)] = Ks[d.ds]
        log(f"base {b}: K computed")
    fulls = {ds: Full(ds, mols[ds]) for ds in datasets}
    out = {"rule": RULE2, "molecules": {ds: len(m) for ds, m in mols.items()}, "configs": {}, "fits": {}, "full_table_check": {}}
    per = []
    for name, (b, form, wsrc, flag, emb) in CONF.items():
        fi = FORMS.index(form)
        nps = nps_of[b]
        datas = [view_data(d, fulls[d.ds], nps, flag_w) if flag else d for d in data[b]]
        shorts = []
        for d in datas:
            valid, k = K[(b, d.ds)]
            shorts.append(d.short.assign(dataset=d.ds, ana_v=AVR.ana_of(d.short, valid, k[:, fi], AVR.EPS),
                                         emb_v=d.short.raw_emb.to_numpy() if emb else 0.0,
                                         fold=d.info.fold.reindex(d.short.molecule_id).astype(str).to_numpy(),
                                         fitted=(~d.info.trained_on.astype(bool) & ~d.info.glacier_seen).reindex(d.short.molecule_id).to_numpy(bool)))
        cols = ["raw_frag", "raw_loss", "ana_v"] + (["emb_v"] if emb else [])
        if wsrc == "refit":
            sh = pd.concat(shorts, ignore_index=True)
            first = pd.concat([d.rows[d.rows.accepted].groupby("molecule_id").row.min().rename("first_row").reset_index().assign(dataset=d.ds) for d in datas])
            sh = sh.merge(first, on=["dataset", "molecule_id"], how="left")
            sh["first_accepted"] = sh.row == sh.first_row
            s_ = AVR.comparison_sets(sh[sh.fitted & sh.fold.isin(FOLDS)])
            full = fit_cols(s_, cols)
            by_fold = {k: fit_cols(s_[s_.fold != k], cols) for k in FOLDS}
            out["fits"][name] = {"all_folds": full, "by_fold": by_fold}
            wfold = {k: (v["f"], v["l"], v["an"], v.get("e", 0.0)) for k, v in by_fold.items()}
        else:
            ws = W.COMBINER[wsrc]
            w = (float(ws["f"]), float(ws["l"]), float(ws["an"]), float(ws.get("e", 0.0)))
            wfold = {k: w for k in FOLDS}
            out["fits"][name] = {"shipped": dict(zip(("f", "l", "an", "e"), w)), "set": wsrc}
        for d, x in zip(datas, shorts):
            ef = np.array([wfold[f][3] for f in x.fold])
            d2 = d
            if emb:  # e * emb joins GLACIER's term in the harness's fixed part (zero outside the shortlist)
                import copy
                d2 = copy.copy(d)
                d2.short = d.short.assign(simulated=d.short.simulated.to_numpy() + ef * x.emb_v.to_numpy())
            wm = {m: wfold[str(f)][:3] for m, f in zip(d.info.index, d.info.fold.astype(str))}
            p = AVR.places(d2, x.ana_v.to_numpy(), wm).reindex(d.info.index)
            fm = [np.array([wfold[f][i] for f in x.fold]) for i in range(3)]
            T = x.simulated.to_numpy() + fm[0] * x.raw_frag.to_numpy() + fm[1] * x.raw_loss.to_numpy() + fm[2] * x.ana_v.to_numpy() + ef * np.asarray(x.emb_v, float)
            T_by_row = dict(zip(x.row.to_numpy(), T))
            f = fulls[d.ds]
            pr = {view: f.read(view == "pseudo", cos_of[b], b_of[cos_of[b]], nps, T_by_row, x.row.to_numpy(), flag_w if flag else None)
                  for view in ("real", "pseudo")}
            same = int((pr["real"]["rr"].reindex(p.index).fillna(0.0).to_numpy() == AVR.rr(p.twins.to_numpy())).sum())
            out["full_table_check"][f"{name}:{d.ds}"] = {"molecules": int(len(p)), "real_view_rr_equal_to_the_capture": same}
            per.append(pd.DataFrame({"molecule_id": p.index, "dataset": d.ds, "config": name, "fold": d.info.fold.astype(str).to_numpy(),
                                     "rr_twins": AVR.rr(p.twins.to_numpy()), "rr_noref": AVR.rr(p.noref.to_numpy()),
                                     "rr_pseudo": pr["pseudo"]["rr"].reindex(p.index).fillna(0.0).to_numpy(),
                                     "in_short_pseudo": pr["pseudo"]["in_shortlist"].reindex(p.index).fillna(0.0).to_numpy()}))
        log(f"{name}: read")
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / "dev2_per_molecule.parquet", index=False)
    base = per[per.config == "default"].set_index(["dataset", "molecule_id"])
    rows = {}
    for name in CONF:
        x = per[per.config == name].set_index(["dataset", "molecule_id"]).reindex(base.index)
        r = {}
        for col, lab in (("rr_twins", "real board-like"), ("rr_noref", "real no reference"), ("rr_pseudo", "pseudo board-like")):
            for scope in ("pooled",) + tuple(datasets):
                xs = x[col] if scope == "pooled" else x.loc[scope, col]
                bs = base[col] if scope == "pooled" else base.loc[scope, col]
                dlt = (xs - bs).to_numpy()
                lo, hi = AVR.boot(dlt)
                r[f"{lab} | {scope}"] = {"mrr": round(float(xs.mean()), 4), "diff": round(float(dlt.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                         "up": int((dlt > 0).sum()), "down": int((dlt < 0).sum()), "n": int(len(dlt))}
        r["pseudo in the shortlist"] = round(float(x.in_short_pseudo.mean()), 4)
        r["objective"] = round(WEIGHT_REAL * r["real board-like | pooled"]["diff"] + WEIGHT_PSEUDO * r["pseudo board-like | pooled"]["diff"], 5)
        r["objective_real"] = r["real board-like | pooled"]["diff"]
        rows[name] = r
        log(f"{name:70s} real {r['real board-like | pooled']['diff']:+.4f} noref {r['real no reference | pooled']['diff']:+.4f} "
            f"pseudo {r['pseudo board-like | pooled']['diff']:+.4f} objective {r['objective']:+.5f}")
    out["configs"] = rows
    out["rule_applied"] = {}
    for fam, comps in FAMILIES.items():
        key = "objective_real" if fam == "annotated-side" else "objective"
        keep, steps = set(comps), []
        while keep:
            obj = rows[f"{cell2(keep)}, refit"][key]
            without = {c: rows[f"{cell2(keep - {c})}, refit"][key] for c in sorted(keep)}
            worse = {c: v - obj for c, v in without.items() if v - obj > 0.0005}
            steps.append({"changes": cell2(keep), "objective": obj, "objective_without": without, "dropped": max(worse, key=worse.get) if worse else None})
            if not worse:
                break
            keep -= {max(worse, key=worse.get)}
        out["rule_applied"][fam] = {"objective": key, "steps": steps, "chosen": cell2(keep)}
        log(f"the rule, {fam}: {out['rule_applied'][fam]}")
    (OUT / "dev2.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


def set_name(parts) -> str:
    """A set's name on the repository's pattern, from its changes."""
    n = "ranker-" + ("mean-of-three-" if "ensemble" in parts else "") + "glacier-fragments-" + ("substructure" if "substructure" in parts else "analogues")
    n += "-npshare-before" if "npshare" in parts else ""
    n += "-npflag" if ("npflag" in parts and "npshare" not in parts) else ""  # the recorded both-sides set's name holds npflag without saying so
    return n + ("-embedding" if "embedding" in parts else "")


def write_set2(a) -> Path:
    """The set the round-2 rule chose for a family, written from build/combined/dev2.json: every number copied from the
    sets it combines, f, l, an (and e) fitted on every development fold. No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    d = json.loads((OUT / "dev2.json").read_text())
    chosen = d["rule_applied"][a.family]["chosen"]
    parts = set(chosen.split("+"))
    name = set_name(parts)
    if name == NEW_SET:
        log(f"{a.family}: the rule keeps the recorded set {NEW_SET}; nothing written")
        return W.set_file(NEW_SET)
    fit = d["fits"][f"{chosen}, refit"]
    src = ENSEMBLE if "ensemble" in parts else DEFAULT
    block = {k: v for k, v in json.loads(W.set_file(src).read_text()).items() if k != "provenance"}
    held = {"a, lambda, b, the checkpoints, c and GLACIER's setting, the constants, the centring, the shortlist": src}
    if "substructure" in parts:
        block["analogue_form"] = W.COMBINER[SUBSTRUCTURE]["analogue_form"]
        held["analogue_form"] = SUBSTRUCTURE
    if "npshare" in parts:
        block.update({k: W.COMBINER[NPSHARE][k] for k in ("np_annotated", "np_pubchem_only", "np_before_shortlist")})
        held["np_annotated, np_pubchem_only, np_before_shortlist"] = NPSHARE
    if "npflag" in parts:
        block.update({k: W.COMBINER[NPFLAG][k] for k in ("npflag", "npflag_before_shortlist")})
        held["npflag, npflag_before_shortlist"] = NPFLAG
    if "embedding" in parts:
        block.update({k: W.COMBINER[EMBEDDING][k] for k in ("embedding_k", "embedding_tau", "embedding_eps")})
        held["embedding_k, embedding_tau, embedding_eps"] = EMBEDDING
    block.update({k: fit["all_folds"][k] for k in ("f", "l", "an", "e") if k in fit["all_folds"]})
    spread = {k: {"min": min(v[k] for v in fit["by_fold"].values()), "max": max(v[k] for v in fit["by_fold"].values())}
              for k in ("f", "l", "an", "e") if k in fit["all_folds"]}
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/combined.py write-set2 (from build/combined/dev2.json: no number typed)",
        "record": "pipeline/results/isomer_rank/combined_dev2.json", "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "page": "pipeline/results/isomer_rank/combined.md", "family": a.family, "chosen_by": f"the round-2 rule of combined.py (RULE2): {chosen}",
        "held": held,
        "refitted": {"weights": sorted(k for k in ("f", "l", "an", "e") if k in fit["all_folds"]),
                     "how": "fitted together around the set's base as fit.py --fit fragments --glacier-runs fits f, l and an (e beside them); the molecules of "
                            "folds 0 to 4 of the three natural-product development datasets that neither the ranker nor GLACIER saw; L2 1e-4",
                     "comparison_sets": fit["all_folds"]["sets"], "mean_log_probability": fit["all_folds"]["mean_log_probability"], "spread_between_folds": spread},
        "decision": "a candidate set, not the default (combined.md, round 2)"}
    path = W.set_file(name)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")
    return path


def tables2(a) -> None:
    """Round 2's development tables, printed in Markdown from build/combined/dev2.json."""
    d = json.loads((OUT / "dev2.json").read_text())
    print("| configuration | f, l, an, e (every fold) | real view, board-like | real view, no reference | pseudo view, board-like | 0.64 real + 0.36 pseudo |")
    print("|---|---|---|---|---|---:|")
    for name, r in d["configs"].items():
        fit = d["fits"][name]
        w = fit.get("all_folds") or fit.get("shipped")
        ws = ", ".join(f"{w[k]:.2f}" for k in ("f", "l", "an", "e") if k in w and (k != "e" or w[k]))
        print(f"| {name} | {ws} | {fmt(r['real board-like | pooled'])} | {fmt(r['real no reference | pooled'])} | {fmt(r['pseudo board-like | pooled'])} | {r['objective']:+.4f} |")
    for fam, v in d["rule_applied"].items():
        print(f"\nrule, {fam} ({v['objective']}): chosen {v['chosen']}")
        for st in v["steps"]:
            print("  step:", json.dumps(st))
    bad = {k: v for k, v in d["full_table_check"].items() if v["real_view_rr_equal_to_the_capture"] != v["molecules"]}
    print("\nfull-table mismatches:", bad)


def stage_check2(a) -> None:
    """Round 2's sets through the stage (pipeline_readings.py's treatment runs) against the harness's reading of the same
    weights, molecule by molecule, under both library conditions."""
    import copy
    import analogue_variants_read as AVR
    from pipeline import paths as P
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT
    install(PROVISIONAL, provisional_block())
    w = W.COMBINER[a.set]
    base = "e11" if "np_pubchem_only" in w else "e10"
    nps = (float(w["np_annotated"]), float(w["np_pubchem_only"])) if "np_pubchem_only" in w else None
    flag_w = float(w["npflag"]) if "npflag" in w else None
    e = float(w.get("e", 0.0))
    t = treatment_label(a.set)
    res = {}
    for ds in a.datasets:
        mols = dev_molecules(ds)
        d = Data(ds, base, mols)
        valid, k = AVR.compute_K([d], {f: AVR.VARIANTS[f] for f in FORMS}, 4)[ds]
        if flag_w is not None:
            d = view_data(d, Full(ds, mols), nps, flag_w)
        ana = AVR.ana_of(d.short, valid, k[:, 1 if "analogue_form" in w else 0], AVR.EPS)
        d2 = copy.copy(d)
        d2.short = d.short.assign(simulated=d.short.simulated.to_numpy() + e * d.short.raw_emb.to_numpy())
        p = AVR.places(d2, ana, {m: (float(w["f"]), float(w["l"]), float(w["an"])) for m in d.info.index}).reindex(d.info.index)
        pm = pd.read_parquet(P.runs_dir() / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        out = {}
        for c in ("twins", "noref"):
            st = pm[f"place_{t}_{c}"].reindex(d.info.index).fillna(np.inf).to_numpy()
            hs = p[c].to_numpy()
            out[c] = {"molecules": int(len(hs)), "same_place": int((rr_of(st) == rr_of(hs)).sum()),
                      "mrr_stage": round(float(rr_of(st).mean()), 4), "mrr_harness": round(float(rr_of(hs).mean()), 4)}
        res[ds] = out
        log(f"{a.set} {ds}: {out}")
    f = OUT / "stage_check2.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, a.set: res}, indent=1) + "\n")


def versus(a) -> None:
    """Two sets' external readings against each other, paired by molecule (the treatments of the same reading tree):
    the rows of the protocol, the first set minus the second."""
    import analogue_variants_read as AVR
    from pipeline import paths as P
    res = {"first": a.first, "second": a.second, "datasets": {}}
    for ds in EXTERNAL:
        pm = pd.read_parquet(P.runs_dir() / ds / VIEW / "per_molecule.parquet")
        pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
        d = molecules(ds)
        one = pm[f"place_{treatment_label(a.first)}_twins"].reindex(d.index).fillna(np.inf)
        two = pm[f"place_{treatment_label(a.second)}_twins"].reindex(d.index).fillna(np.inf) if a.second != DEFAULT else \
            pm[f"place_{DEFAULT.replace('-', '_')}_twins"].reindex(d.index).fillna(np.inf)
        rows = []
        for lab, sel in rows_of(ds, d):
            ids = d.index[np.asarray(sel)]
            reach = d.reachable.reindex(ids).to_numpy(bool)
            x, y = np.where(reach, rr_of(one.reindex(ids)), 0.0), np.where(reach, rr_of(two.reindex(ids)), 0.0)
            lo, hi = AVR.boot(x - y)
            rows.append({"row": lab, "n": int(len(ids)), "second": round(float(y.mean()), 4), "first": round(float(x.mean()), 4),
                         "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())})
            log(f"[{ds}] {lab:70s} {y.mean():.4f} -> {x.mean():.4f} {x.mean() - y.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] {rows[-1]['up']} up {rows[-1]['down']} down")
        res["datasets"][ds] = rows
    (OUT / f"versus_{a.first}__{a.second}.json").write_text(json.dumps(res, indent=1) + "\n")


def dev3(a) -> None:
    """Round 3: each family in four forms (the embedding and batch terms both, batch only, embedding only, neither), f,
    l, an, e and ba refitted around each form's base and cross-fitted by fold; the rule RULE3."""
    import copy
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT
    install(PROVISIONAL, provisional_block())
    w_ann = float(W.COMBINER[NPSHARE]["np_annotated"])
    nps_b = (w_ann, float(W.COMBINER[NPSHARE]["np_pubchem_only"]))
    flag_w = float(W.COMBINER[NPFLAG]["npflag"])
    b3 = float(W.COMBINER["ranker-mean-of-three"]["b"])
    ba_cap = float(W.COMBINER[BATCH]["ba"])  # the captures' ba (the raw batch values do not depend on it)
    CONF = {"default": ("e00", "default", DEFAULT, False, False, False, None)}
    for fam, (b0, bb, beb, nps) in {"annotated side": ("e10", "bA_b", "bA_eb", None), "both sides": ("e11", "bB_b", "bB_eb", nps_b)}.items():
        CONF[f"{fam}: neither"] = (b0, "sub5_top3", "refit", True, False, False, nps)
        CONF[f"{fam}: embedding only"] = (b0, "sub5_top3", "refit", True, True, False, nps)
        CONF[f"{fam}: batch only"] = (bb, "sub5_top3", "refit", True, False, True, nps)
        CONF[f"{fam}: embedding and batch"] = (beb, "sub5_top3", "refit", True, True, True, nps)
    datasets = a.datasets
    mols = {ds: dev_molecules(ds) for ds in datasets}
    bases = sorted({c[0] for c in CONF.values()})
    data, K = {}, {}
    variants = {f: AVR.VARIANTS[f] for f in FORMS}
    for b in bases:
        data[b] = [Data(ds, b, mols[ds]) for ds in datasets]
        Ks = AVR.compute_K(data[b], variants, a.processes)
        for d in data[b]:
            K[(b, d.ds)] = Ks[d.ds]
        log(f"base {b}: K computed")
    fulls = {ds: Full(ds, mols[ds]) for ds in datasets}
    out = {"rule": RULE3, "molecules": {ds: len(m) for ds, m in mols.items()}, "configs": {}, "fits": {}, "full_table_check": {},
           "batches": "Enveda natural products and TIMS Bench plant standards one batch each; Public natural products' never-seen molecules of folds 0 to 4 "
                      "split by source library (the relatives among those molecules only: the other molecules of a library are not in the run)",
           "first_pass": "each form's own weights fitted on every development fold in round 2 (the round-2 sets, or round 2's fit of the form without e); "
                         "the raw batch values held while f, l, an, e and ba are refitted"}
    per = []
    for name, (b, form, wsrc, flag, emb, bat, nps) in CONF.items():
        fi = FORMS.index(form)
        datas = [view_data(d, fulls[d.ds], nps, flag_w) if flag else d for d in data[b]]
        shorts = []
        for d in datas:
            valid, k = K[(b, d.ds)]
            shorts.append(d.short.assign(dataset=d.ds, ana_v=AVR.ana_of(d.short, valid, k[:, fi], AVR.EPS),
                                         emb_v=d.short.raw_emb.to_numpy() if emb else 0.0, batch_v=d.short.raw_batch.to_numpy() if bat else 0.0,
                                         fold=d.info.fold.reindex(d.short.molecule_id).astype(str).to_numpy(),
                                         fitted=(~d.info.trained_on.astype(bool) & ~d.info.glacier_seen).reindex(d.short.molecule_id).to_numpy(bool)))
        cols = ["raw_frag", "raw_loss", "ana_v"] + (["emb_v"] if emb else []) + (["batch_v"] if bat else [])
        names = ["f", "l", "an"] + (["e"] if emb else []) + (["ba"] if bat else [])
        if wsrc == "refit":
            sh = pd.concat(shorts, ignore_index=True)
            first = pd.concat([d.rows[d.rows.accepted].groupby("molecule_id").row.min().rename("first_row").reset_index().assign(dataset=d.ds) for d in datas])
            sh = sh.merge(first, on=["dataset", "molecule_id"], how="left")
            sh["first_accepted"] = sh.row == sh.first_row
            s_ = AVR.comparison_sets(sh[sh.fitted & sh.fold.isin(FOLDS)])

            def fit_n(t):
                r = fit_cols(t, cols)
                vals = [r[k] for k in ("f", "l", "an", "e", "ba")[:len(cols)]]
                return {**dict(zip(names, vals)), "sets": r["sets"], "mean_log_probability": r["mean_log_probability"]}
            full = fit_n(s_)
            by_fold = {k: fit_n(s_[s_.fold != k]) for k in FOLDS}
            out["fits"][name] = {"all_folds": full, "by_fold": by_fold}
            wfold = {k: (v["f"], v["l"], v["an"], v.get("e", 0.0), v.get("ba", 0.0)) for k, v in by_fold.items()}
        else:
            ws = W.COMBINER[wsrc]
            w = (float(ws["f"]), float(ws["l"]), float(ws["an"]), 0.0, 0.0)
            wfold = {k: w for k in FOLDS}
            out["fits"][name] = {"shipped": dict(zip(("f", "l", "an", "e", "ba"), w)), "set": wsrc}
        for d, x in zip(datas, shorts):
            ef = np.array([wfold[f][3] for f in x.fold])
            bf = np.array([wfold[f][4] for f in x.fold])
            d2 = copy.copy(d)
            if emb or bat:  # e * emb and ba * batch join the fixed part of the shortlisted rows; outside it ba * batch replaces the capture's
                d2.short = d.short.assign(simulated=d.short.simulated.to_numpy() + ef * np.asarray(x.emb_v, float) + bf * np.asarray(x.batch_v, float))
                if bat:
                    fold_of = d.info.fold.astype(str).to_dict()
                    ba_row = np.array([wfold[fold_of[m]][4] for m in d.rows.molecule_id])
                    rb = np.nan_to_num(d.rows.raw_batch.to_numpy())
                    d2.rows = d.rows.assign(total=d.rows.total.to_numpy() + (ba_row - ba_cap) * rb)
            elif "raw_batch" in d.rows and np.isfinite(d.rows.raw_batch.to_numpy()).any():
                raise ValueError("a form without the batch term read on a capture with it")
            wm = {m: wfold[str(f)][:3] for m, f in zip(d.info.index, d.info.fold.astype(str))}
            p = AVR.places(d2, x.ana_v.to_numpy(), wm).reindex(d.info.index)
            fm = [np.array([wfold[f][i] for f in x.fold]) for i in range(3)]
            T = (x.simulated.to_numpy() + fm[0] * x.raw_frag.to_numpy() + fm[1] * x.raw_loss.to_numpy() + fm[2] * x.ana_v.to_numpy()
                 + ef * np.asarray(x.emb_v, float) + bf * np.asarray(x.batch_v, float))
            T_by_row = dict(zip(x.row.to_numpy(), T))
            f = fulls[d.ds]
            cos = "sim67" if b == "e00" else "mean3"
            bcos = float(W.COMBINER["ranker"]["b"]) if b == "e00" else b3
            pr = {view: f.read(view == "pseudo", cos, bcos, nps, T_by_row, x.row.to_numpy(), flag_w if flag else None) for view in ("real", "pseudo")}
            same = int((pr["real"]["rr"].reindex(p.index).fillna(0.0).to_numpy() == AVR.rr(p.twins.to_numpy())).sum())
            out["full_table_check"][f"{name}:{d.ds}"] = {"molecules": int(len(p)), "real_view_rr_equal_to_the_capture": same}
            per.append(pd.DataFrame({"molecule_id": p.index, "dataset": d.ds, "config": name, "rr_twins": AVR.rr(p.twins.to_numpy()),
                                     "rr_noref": AVR.rr(p.noref.to_numpy()), "rr_pseudo": pr["pseudo"]["rr"].reindex(p.index).fillna(0.0).to_numpy()}))
        log(f"{name}: read")
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / "dev3_per_molecule.parquet", index=False)
    base = per[per.config == "default"].set_index(["dataset", "molecule_id"])
    rows = {}
    for name in CONF:
        x = per[per.config == name].set_index(["dataset", "molecule_id"]).reindex(base.index)
        r = {}
        for col, lab in (("rr_twins", "real board-like"), ("rr_noref", "real no reference"), ("rr_pseudo", "pseudo board-like")):
            for scope in ("pooled",) + tuple(datasets):
                xs = x[col] if scope == "pooled" else x.loc[scope, col]
                bs = base[col] if scope == "pooled" else base.loc[scope, col]
                dlt = (xs - bs).to_numpy()
                lo, hi = AVR.boot(dlt)
                r[f"{lab} | {scope}"] = {"mrr": round(float(xs.mean()), 4), "diff": round(float(dlt.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                         "up": int((dlt > 0).sum()), "down": int((dlt < 0).sum()), "n": int(len(dlt))}
        r["objective"] = round(WEIGHT_REAL * r["real board-like | pooled"]["diff"] + WEIGHT_PSEUDO * r["pseudo board-like | pooled"]["diff"], 5)
        r["objective_real"] = r["real board-like | pooled"]["diff"]
        rows[name] = r
        log(f"{name:45s} real {r['real board-like | pooled']['diff']:+.4f} noref {r['real no reference | pooled']['diff']:+.4f} "
            f"pseudo {r['pseudo board-like | pooled']['diff']:+.4f} objective {r['objective']:+.5f}")
    out["configs"] = rows
    out["rule_applied"] = {}
    n_of = {"neither": 0, "embedding only": 1, "batch only": 1, "embedding and batch": 2}
    pref = {"neither": 0, "batch only": 1, "embedding only": 2, "embedding and batch": 3}  # fewer components first; batch before embedding
    for fam, key in (("annotated side", "objective_real"), ("both sides", "objective")):
        vals = {form: rows[f"{fam}: {form}"][key] for form in n_of}
        best = max(vals.values())
        near = [form for form, v in vals.items() if v >= best - 0.001]
        chosen = min(near, key=lambda f_: pref[f_])
        out["rule_applied"][fam] = {"criterion": key, "values": vals, "within_0.001_of_the_largest": near, "chosen": chosen}
        log(f"the rule, {fam}: {out['rule_applied'][fam]}")
    (OUT / "dev3.json").write_text(json.dumps(out, indent=1, default=str) + "\n")


READ_FORMS = {("both sides", "neither"): NEW_SET, ("both sides", "embedding only"): BOTH_SET_EMB,
              ("annotated side", "embedding only"): ANNOTATED_SET_EMB}  # the forms read on the external check in rounds 1 and 2


def write_set3(a) -> None:
    """The form round 3's rule chose for a family, written from build/combined/dev3.json when it was not read before:
    the family's block (every number copied from the sets it combines), f, l, an, e and ba fitted on every development
    fold. No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    d = json.loads((OUT / "dev3.json").read_text())
    form = a.form or d["rule_applied"][a.family]["chosen"]
    if (a.family, form) in READ_FORMS:
        log(f"{a.family}: the rule chose {form}, the set {READ_FORMS[(a.family, form)]}, read before; nothing written")
        return
    fit = d["fits"][f"{a.family}: {form}"]["all_folds"]
    by_fold = d["fits"][f"{a.family}: {form}"]["by_fold"]
    parts = {"ensemble", "substructure", "npflag"} | ({"npshare"} if a.family == "both sides" else set()) | ({"embedding"} if "embedding" in form and form != "batch only" else set())
    if form == "batch only":
        parts.discard("embedding")
    src = NEW_SET if a.family == "both sides" else ENSEMBLE
    block = {k: v for k, v in json.loads(W.set_file(src).read_text()).items() if k != "provenance"}
    held = {"a, lambda, b, the checkpoints, c and GLACIER's setting, the constants, the centring, the shortlist": src}
    if a.family == "annotated side":
        block.update({"analogue_form": W.COMBINER[SUBSTRUCTURE]["analogue_form"], "npflag": W.COMBINER[NPFLAG]["npflag"],
                      "npflag_before_shortlist": W.COMBINER[NPFLAG]["npflag_before_shortlist"]})
        held.update({"analogue_form": SUBSTRUCTURE, "npflag, npflag_before_shortlist": NPFLAG})
    if "embedding" in parts:
        block.update({k: W.COMBINER[EMBEDDING][k] for k in ("embedding_k", "embedding_tau", "embedding_eps")})
        held["embedding_k, embedding_tau, embedding_eps"] = EMBEDDING
    if "batch" in form:
        block.update({k: W.COMBINER[BATCH][k] for k in ("batch_eps", "batch_rule") if k in W.COMBINER[BATCH]})
        held["batch_eps, batch_rule"] = BATCH
    for k in ("f", "l", "an", "e", "ba"):
        block.pop(k, None) if k in ("e", "ba") else None
        if k in fit:
            block[k] = fit[k]
    name = set_name(parts) + ("-batch" if "batch" in form else "")
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/combined.py write-set3 (from build/combined/dev3.json: no number typed)",
        "record": "pipeline/results/isomer_rank/combined_dev3.json", "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "page": "pipeline/results/isomer_rank/combined.md", "family": a.family, "form": form,
        "chosen_by": a.decision or "the round-3 rule of combined.py (RULE3)",
        "held": held,
        "refitted": {"weights": sorted(k for k in ("f", "l", "an", "e", "ba") if k in fit), "comparison_sets": fit["sets"],
                     "mean_log_probability": fit["mean_log_probability"],
                     "spread_between_folds": {k: {"min": min(v[k] for v in by_fold.values()), "max": max(v[k] for v in by_fold.values())}
                                              for k in ("f", "l", "an", "e", "ba") if k in fit},
                     "first_pass": d.get("first_pass")},
        "decision": "a candidate set, not the default (combined.md, round 3)"}
    path = W.set_file(name)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


OBTAINABLE = "ranker-glacier-fragments-analogues-npflag-obtainable"
PAIR = (NEW_SET, "ranker-mean-of-three-glacier-fragments-substructure-npflag")


def write_obtainable(a) -> None:
    """The pair put forward with npobt added (round 5, the manager's request of 20:30): each set's own block as recorded,
    entry for entry, and npobt from the set that read it (log 3). f, l and an are NOT refitted: no time, and the column is a
    prior inside the annotated class, after the shortlist. No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    for base in PAIR:
        block = {k: v for k, v in json.loads(W.set_file(base).read_text()).items() if k != "provenance"}
        block["npobt"] = W.COMBINER[OBTAINABLE]["npobt"]
        name = base + "-obtainable"
        block["provenance"] = {
            "written_by": "pipeline/results/isomer_rank/scripts/combined.py write-obtainable (no number typed)", "date": time.strftime("%Y-%m-%d"),
            "git_commit": git_commit(), "page": "pipeline/results/isomer_rank/combined.md",
            "of": f"{base}, entry for entry as recorded (its own provenance holds how its weights were fitted)",
            "npobt": f"{OBTAINABLE}'s (log 3; pipeline/results/isomer_rank/annotated_subclass.md): a candidate whose key COCONUT holds in two or "
                     "more collections and a vendor sells gets 3 times the share inside the annotated class, on top of npflag; the table of keys "
                     "isomer_rank/coconut_obtainable.parquet (annotation_kind.default_table)",
            "not_refitted": "f, l and an are the base set's, not refitted around the column: no time (the manager's request of 20:30), and the "
                            "column is a prior inside the annotated class after the shortlist",
            "caveat": "the column was chosen partly from CASMI 2022 transfer's own key-row composition (annotated_subclass.md), so its reading "
                      "on that dataset is not independent",
            "decision": "a candidate set, not the default (combined.md, round 5)"}
        path = W.set_file(name)
        path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
        log(f"wrote {path}")


def dev_obtainable(a) -> None:
    """Round 5, development only: the pair put forward with and without npobt, every other weight as written (not refitted),
    real and pseudo views, on the round-2 captures."""
    import copy
    import analogue_variants_read as AVR
    from pipeline.isomer_rank import weights as W
    AVR.CAPTURED = OUT
    install(PROVISIONAL, provisional_block())
    datasets = a.datasets
    mols = {ds: dev_molecules(ds) for ds in datasets}
    fulls = {ds: Full(ds, mols[ds]) for ds in datasets}
    b3 = float(W.COMBINER["ranker-mean-of-three"]["b"])
    obt_w = float(W.COMBINER[OBTAINABLE]["npobt"])
    out, per = {}, []
    for setname, base in ((PAIR[0], "e11"), (PAIR[1], "e10")):
        w = W.COMBINER[setname]
        nps = (float(w["np_annotated"]), float(w["np_pubchem_only"])) if "np_pubchem_only" in w else None
        data = [Data(ds, base, mols[ds]) for ds in datasets]
        Ks = AVR.compute_K(data, {f: AVR.VARIANTS[f] for f in FORMS}, a.processes)
        for obt in (False, True):
            name = setname + ("-obtainable" if obt else "")
            for d in data:
                f = fulls[d.ds]
                f.obt_w = obt_w if obt else None
                dd = view_data(d, f, nps, float(w["npflag"]))
                valid, k = Ks[d.ds]
                ana = AVR.ana_of(dd.short, valid, k[:, 1], AVR.EPS)
                p = AVR.places(dd, ana, {m: (float(w["f"]), float(w["l"]), float(w["an"])) for m in d.info.index}).reindex(d.info.index)
                T = dd.short.simulated.to_numpy() + float(w["f"]) * dd.short.raw_frag.to_numpy() + float(w["l"]) * dd.short.raw_loss.to_numpy() + float(w["an"]) * ana
                pr = f.read(True, "mean3", b3, nps, dict(zip(dd.short.row.to_numpy(), T)), dd.short.row.to_numpy(), float(w["npflag"]))
                per.append(pd.DataFrame({"molecule_id": p.index, "dataset": d.ds, "config": name, "rr_twins": AVR.rr(p.twins.to_numpy()),
                                         "rr_noref": AVR.rr(p.noref.to_numpy()), "rr_pseudo": pr["rr"].reindex(p.index).fillna(0.0).to_numpy()}))
                f.obt_w = None
            log(f"{name}: read")
    per = pd.concat(per, ignore_index=True)
    for setname in PAIR:
        x0 = per[per.config == setname].set_index(["dataset", "molecule_id"])
        x1 = per[per.config == setname + "-obtainable"].set_index(["dataset", "molecule_id"]).reindex(x0.index)
        r = {}
        for col in ("rr_twins", "rr_noref", "rr_pseudo"):
            for scope in ("pooled",) + tuple(datasets):
                a1 = x1[col] if scope == "pooled" else x1.loc[scope, col]
                a0 = x0[col] if scope == "pooled" else x0.loc[scope, col]
                dl = (a1 - a0).to_numpy()
                lo, hi = AVR.boot(dl)
                r[f"{col} | {scope}"] = {"diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dl > 0).sum()), "down": int((dl < 0).sum())}
        out[setname + "-obtainable minus " + setname] = r
        log(f"{setname}: with npobt minus without: real {r['rr_twins | pooled']} noref {r['rr_noref | pooled']} pseudo {r['rr_pseudo | pooled']}")
    (OUT / "dev_obtainable.json").write_text(json.dumps(out, indent=1) + "\n")


def fmt(r: dict) -> str:
    return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def tables(a) -> None:
    """The page's tables, printed in Markdown from the records (build/combined/dev.json, external_<set>.json,
    guard_<set>.json): no number is typed into the page by hand."""
    d = json.loads((OUT / "dev.json").read_text())
    names = {"enveda_natural_products": "Enveda", "timsbench_plant_standards": "TIMS Bench", "public_natural_products": "Public NP never seen"}
    print("| configuration | f, l, an (every fold) | real view, board-like (pooled) | real view, no reference (pooled) | pseudo view, board-like (pooled) | objective |")
    print("|---|---|---|---|---|---:|")
    for name, r in d["configs"].items():
        fit = d["fits"][name]
        w = fit.get("all_folds") or fit.get("shipped")
        print(f"| {name} | {w['f']:.2f}, {w['l']:.2f}, {w['an']:.2f} | {fmt(r['real board-like | pooled'])} | {fmt(r['real no reference | pooled'])} | "
              f"{fmt(r['pseudo board-like | pooled'])} | {r['objective']:+.4f} |")
    print()
    print("| configuration | " + " | ".join(f"{n}, board-like" for n in names.values()) + " | Enveda, no reference | " + " | ".join(f"{n}, pseudo" for n in names.values()) + " |")
    print("|---|" + "---|" * 7)
    for name, r in d["configs"].items():
        print(f"| {name} | " + " | ".join(fmt(r[f"real board-like | {ds}"]) for ds in names) + f" | {fmt(r['real no reference | enveda_natural_products'])} | "
              + " | ".join(fmt(r[f"pseudo board-like | {ds}"]) for ds in names) + " |")
    print()
    print("levels (MRR@25): " + ", ".join(f"{k} {d['configs']['default'][k]['mrr']:.4f}" for k in ("real board-like | pooled", "real no reference | pooled", "pseudo board-like | pooled")))
    for st in d["rule_applied"]["steps"]:
        print("rule step:", json.dumps(st))
    print("fits:", json.dumps({k: v.get("all_folds") for k, v in d["fits"].items() if "all_folds" in v and k.startswith(("ensemble+npshare+substructure", "none"))}))
    for f in sorted(OUT.glob("external_*.json")):
        e = json.loads(f.read_text())
        print(f"\nexternal {e['set']}")
        print("| dataset | row | n | default | set | difference | up / down | hit@25 |")
        print("|---|---|---:|---:|---:|---|---|---|")
        for ds, v in e["datasets"].items():
            for r in v["rows"]:
                print(f"| {ds} | {r['row']} | {r['n']} | {r['default']:.4f} | {r['set']:.4f} | {fmt(r)} | {r['up']} / {r['down']} | {r['hit25_default']:.3f} → {r['hit25_set']:.3f} |")
        print("forecast:", json.dumps(e.get("forecast")))
    for f in sorted(OUT.glob("guard_*.json")):
        g = json.loads(f.read_text())
        print(f"\nguard {g['set']} ({g['molecules']} molecules)")
        print("| answers | condition | n | default | set | difference | up / down |")
        print("|---|---|---:|---:|---:|---|---|")
        for r in g["rows"]:
            print(f"| {r['answers']} | {r['condition']} | {r['n']} | {r['default']:.4f} | {r['set']:.4f} | {fmt(r)} | {r['up']} / {r['down']} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("dataset")
    c.add_argument("--base", required=True)  # one of BASES, ROUND2, ROUND3, or S_<a written set>
    c.add_argument("--processes", type=int, default=5)
    c.add_argument("--lists", action="store_true")
    c.add_argument("--keep-stage", action="store_true")
    d = sub.add_parser("dev")
    d.add_argument("--datasets", nargs="+", default=list(DEV))
    d.add_argument("--processes", type=int, default=5)
    sub.add_parser("write-set")
    e = sub.add_parser("external")
    e.add_argument("--set", default=NEW_SET)
    e.add_argument("--datasets", nargs="+", default=list(EXTERNAL))
    g = sub.add_parser("guard")
    g.add_argument("--set", default=NEW_SET)
    sub.add_parser("reading-tree")
    sub.add_parser("tables")
    sub.add_parser("tables2")
    sub.add_parser("write-obtainable")
    do = sub.add_parser("dev-obtainable")
    do.add_argument("--datasets", nargs="+", default=list(DEV))
    do.add_argument("--processes", type=int, default=5)
    w3 = sub.add_parser("write-set3")
    w3.add_argument("--family", required=True, choices=["annotated side", "both sides"])
    w3.add_argument("--form", default=None, choices=["neither", "embedding only", "batch only", "embedding and batch"])
    w3.add_argument("--decision", default=None, help="who chose the form when not the rule (the provenance's chosen_by)")
    d3 = sub.add_parser("dev3")
    d3.add_argument("--datasets", nargs="+", default=list(DEV))
    d3.add_argument("--processes", type=int, default=4)
    s2 = sub.add_parser("stage-check2")
    s2.add_argument("--set", required=True)
    s2.add_argument("--datasets", nargs="+", default=["enveda_natural_products", "timsbench_plant_standards"])
    vs = sub.add_parser("versus")
    vs.add_argument("first")
    vs.add_argument("second")
    w2 = sub.add_parser("write-set2")
    w2.add_argument("--family", required=True, choices=sorted(FAMILIES))
    d2 = sub.add_parser("dev2")
    d2.add_argument("--datasets", nargs="+", default=list(DEV))
    d2.add_argument("--processes", type=int, default=4)
    sc = sub.add_parser("stage-check")
    sc.add_argument("--datasets", nargs="+", default=["enveda_natural_products", "timsbench_plant_standards"])
    k = sub.add_parser("check-sets")
    k.add_argument("--dataset", default="timsbench_plant_standards")
    k.add_argument("--sets", nargs="*", default=None)
    a = ap.parse_args()
    if a.command == "capture":
        capture(a.dataset, a.base, a.processes, a.lists, check_stage=a.keep_stage)
    elif a.command == "dev":
        dev(a)
    elif a.command == "write-set":
        write_set(a)
    elif a.command == "external":
        external(a)
    elif a.command == "guard":
        guard(a)
    elif a.command == "reading-tree":
        reading_tree(a)
    elif a.command == "check-sets":
        check_sets(a)
    elif a.command == "tables":
        tables(a)
    elif a.command == "dev2":
        dev2(a)
    elif a.command == "write-set2":
        write_set2(a)
    elif a.command == "tables2":
        tables2(a)
    elif a.command == "write-obtainable":
        write_obtainable(a)
    elif a.command == "dev-obtainable":
        dev_obtainable(a)
    elif a.command == "dev3":
        dev3(a)
    elif a.command == "write-set3":
        write_set3(a)
    elif a.command == "stage-check2":
        stage_check2(a)
    elif a.command == "versus":
        versus(a)
    elif a.command == "stage-check":
        stage_check(a)


if __name__ == "__main__":
    main()
