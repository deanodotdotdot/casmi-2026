"""Phase 0 of Deep Research Idea #25 (a within-batch taxonomic and biosynthetic-pathway coherence prior): is there a
signal at all?

The idea: infer a test batch's chemistry from the predicted first candidates of its confident molecules ("anchors",
chosen without labels), as a distribution over NPClassifier pathways, superclasses and classes and an IDF-weighted
genus vector, and raise candidates that fit it. Phase 0 measures, before any method is built, whether the truth of
the development batches carries such a signal and how many molecules a perfect use of it could change.

Two subcommands:

  table   reads COCONUT 2.0's CSV (the main checkout's data/coconut/coconut_csv-10-2026.csv, parsed with pandas;
          nothing in data/ is executed) and writes per competition key (the first InChIKey block) its NPClassifier
          pathway, superclass and class labels, the genera of its organisms (the first word of each organism name that
          starts with a capital letter) and the number of its organisms, to this checkout's
          build/track1c_batch_coherence/coconut_labels.parquet.
  audit   captures the judge's own per-(dataset, mode) scores of the wave_d_s4_t1a preset on the dev04 cube (a hook
          that changes nothing), checks the answer's place against the cube's frozen wave_d_s4_t1a baseline, and
          writes phase0_signal.json beside this script.

Definitions (written before any number was read):

- Molecules: the dev04 cube's molecules of folds 0 to 4 (fold `external_check` left out everywhere, also as anchors).
- Batches: the merged Track 1C rule (`batch_delta_net._dev_batch_ids`) over those molecules: Enveda natural products
  one batch, TIMS Bench plant standards one batch, Public natural products one batch per `source_studies`, GNPS
  timsTOF stress random batches of at most 400 (seed 0).
- Anchor rules (no label read):
    conf         library-off confidence: p1 >= 0.70 and margin >= 1.0 (softmax and gap of the library-off scores of the
                 molecule's first 100 candidates, as batch_delta_net); the anchor's predicted structure is its
                 library-off first candidate; weight p1.
    conf_or_lib  in noref and twins, a library-promoted first candidate of that mode (the mode hides the answer's own
                 references, or the query's twins); weight 1. Otherwise conf. In nolib it equals conf.
- Label types: NPClassifier pathway, superclass, class (COCONUT's own columns) and genus (from COCONUT's organisms).
  Keys outside COCONUT, or without the label, are unlabelled.
- Leave-one-out profile of molecule i in batch b: over the anchors of b other than i whose predicted structure is
  labelled, the p1-weighted share of each label (a key with several labels splits its weight); for genus, the sum of
  the anchors' unit-length IDF-weighted genus vectors (idf = log(N keys with a genus / keys with that genus)). No
  profile when fewer than MIN_ANCHORS labelled anchors remain.
- Match of a candidate: the profile's share of its label (the mean over its labels); for genus, the cosine of its
  IDF-weighted genus vector with the profile. An unlabelled candidate has no match: it can neither gain nor lose, so a
  candidate is never favoured for being annotated.
- (c) Oracle ceiling (per mode, noref and twins): molecules whose answer is at places 2 to 25 and whose answer's match
  is strictly above the place-1 candidate's. Population at risk: molecules whose answer is at place 1 and some
  candidate at places 2 to 25 has a strictly higher match than the answer. Net = ceiling - at risk. Context variants:
  the ceiling against every candidate above the answer, and both counts within places 2 to 5.
- (d) Shuffled control: the profile of batch b built from as many anchors as b has, drawn from the anchors of other
  batches: of the same dataset for Public natural products and GNPS timsTOF stress; for Enveda natural products and
  TIMS Bench plant standards (one batch each), from the other natural-product datasets' batches. Five seeds.
- (b) Coherence of the truth, per batch with at least 10 labelled answers: the answers' top-label share and entropy
  (pathway, superclass, class) and the mean pairwise cosine of their IDF genus vectors, against 1,000 random draws of
  as many labelled answers: from the same dataset (Public natural products, GNPS timsTOF stress), from the
  natural-product answers outside the batch (`np_pool`), and from the batch's own non-answer candidates at places
  1 to 25 (`decoy`: one random labelled non-answer per molecule).
- Early-stop rule (the brief's): stop if, for every label type and anchor rule, on np_0_4 in noref the net is under 15
  molecules, or the net does not exceed the shuffled control's mean net by at least 10; or if Enveda natural products
  shows no coherence above random batches, read as: for no label type do Enveda's answers beat the `np_pool` null at a
  one-sided p < 0.05.

  .venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py table
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py audit
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_batch_coherence/phase0_signal.py context   # outside the rule

No CASMI file is read (the cube's dataset list is checked) and no label chooses an anchor or builds a profile.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.paths import INPUTS, OUT, main_checkout  # noqa: E402

HERE = Path(__file__).resolve().parent
BUILD = OUT / "track1c_batch_coherence"
LABELS = BUILD / "coconut_labels.parquet"
COCONUT = (main_checkout() or ROOT) / "data" / "coconut" / "coconut_csv-10-2026.csv"
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = DEV_DATASETS[:3]
MODES = ("noref", "twins", "nolib")
LABEL_TYPES = ("pathway", "superclass", "class", "genus")
ANCHOR_RULES = ("conf", "conf_or_lib")
PRESET = "wave_d_s4_t1a"
ANCHOR_MIN_P1, ANCHOR_MIN_MARGIN, SCOPE = 0.70, 1.0, 100
MIN_ANCHORS = 5
CUT = 25
N_SHUFFLE = 5
N_NULL = 1000
MIN_LABELLED_FOR_B = 10
EPS = 1e-9
SLICES = {"np_0_4": NP_DATASETS, "enveda_0_4": ("enveda_natural_products",), "timsbench": ("timsbench_plant_standards",),
          "public_np_0_4": ("public_natural_products",), "gnps_0_4": ("gnps_timstof_stress",)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"CASMI lock: refused {bad}")


def split_bar(s: str) -> list[str]:
    return [x.strip() for x in str(s).split("|") if x.strip() and x.strip().lower() not in ("nan", "none")]


def genus_of(name: str) -> str | None:
    tok = name.strip().split()
    if not tok:
        return None
    g = tok[0].strip("[]()'\",.")
    if len(g) < 2 or not g[0].isupper() or not g.replace("-", "").isalpha():
        return None
    return g


# ----------------------------------------------------------------------------------------------------------- table

def table() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cols = ["standard_inchi_key", "np_classifier_pathway", "np_classifier_superclass", "np_classifier_class", "organisms"]
    d = pd.read_csv(COCONUT, usecols=cols, dtype=str, keep_default_na=False)
    log(f"{len(d):,} COCONUT rows read in {time.time() - t0:.0f} s")
    d["key"] = d["standard_inchi_key"].str.slice(0, 14)
    d = d[d["key"].str.len() == 14]
    rows = defaultdict(lambda: {"pathway": set(), "superclass": set(), "class": set(), "genus": set(), "organisms": set()})
    for key, pw, sc, cl, org in zip(d["key"], d["np_classifier_pathway"], d["np_classifier_superclass"], d["np_classifier_class"],
                                    d["organisms"]):
        r = rows[key]
        r["pathway"].update(split_bar(pw))
        r["superclass"].update(split_bar(sc))
        r["class"].update(split_bar(cl))
        orgs = split_bar(org)
        r["organisms"].update(orgs)
        r["genus"].update(g for g in (genus_of(o) for o in orgs) if g)
    out = pd.DataFrame({"key": list(rows.keys()),
                        "pathway": ["|".join(sorted(r["pathway"])) for r in rows.values()],
                        "superclass": ["|".join(sorted(r["superclass"])) for r in rows.values()],
                        "class": ["|".join(sorted(r["class"])) for r in rows.values()],
                        "genus": ["|".join(sorted(r["genus"])) for r in rows.values()],
                        "n_organisms": [len(r["organisms"]) for r in rows.values()]})
    out.to_parquet(LABELS, index=False)
    stats = {t: int((out[t] != "").sum()) for t in LABEL_TYPES}
    log(f"wrote {LABELS}: {len(out):,} keys; labelled {stats}; {time.time() - t0:.0f} s")


class Labels:
    """Per key: label index lists per label type, the unit-length IDF genus vector, and the organism count."""

    def __init__(self, path: Path = LABELS):
        t = pd.read_parquet(path)
        self.n_keys = len(t)
        self.vocab: dict[str, dict[str, int]] = {}
        self.by_key: dict[str, dict[str, tuple]] = {}
        lists = {lt: [split_bar(x) if x else [] for x in t[lt].tolist()] for lt in LABEL_TYPES}
        for lt in LABEL_TYPES:
            self.vocab[lt] = {v: i for i, v in enumerate(sorted({x for xs in lists[lt] for x in xs}))}
        df = Counter(g for gs in lists["genus"] for g in gs)
        n_with = sum(1 for gs in lists["genus"] if gs)
        self.n_with_genus = n_with
        self.idf = np.zeros(len(self.vocab["genus"]), np.float64)
        for g, i in self.vocab["genus"].items():
            self.idf[i] = math.log(n_with / df[g])
        self.n_org = dict(zip(t["key"].tolist(), t["n_organisms"].astype(int).tolist()))
        for j, k in enumerate(t["key"].tolist()):
            rec = {}
            for lt in ("pathway", "superclass", "class"):
                if lists[lt][j]:
                    rec[lt] = np.array([self.vocab[lt][x] for x in lists[lt][j]], np.int64)
            if lists["genus"][j]:
                idx = np.array([self.vocab["genus"][x] for x in lists["genus"][j]], np.int64)
                w = self.idf[idx]
                nrm = float(np.sqrt(w @ w))
                if nrm > 0:
                    rec["genus"] = (idx, w / nrm)
            self.by_key[k] = rec

    def get(self, key: str, lt: str):
        r = self.by_key.get(key)
        return None if r is None else r.get(lt)

    def size(self, lt: str) -> int:
        return len(self.vocab[lt])


def add_vec(prof: np.ndarray, lab, lt: str, w: float) -> None:
    if lt == "genus":
        idx, val = lab
        prof[idx] += w * val
    else:
        prof[lab] += w / len(lab)


def match(prof: np.ndarray, lab, lt: str, total_w: float) -> float:
    """The match of one labelled key to a (non-normalised) profile."""
    if lt == "genus":
        idx, val = lab
        nrm = float(np.sqrt(prof @ prof))
        return float(prof[idx] @ val) / nrm if nrm > 0 else 0.0
    return float(prof[lab].mean()) / total_w if total_w > 0 else 0.0


# ----------------------------------------------------------------------------------------------------------- audit

def capture():
    """The judge's own (tot, lib_sim, lib_cut) per (dataset, mode) of the wave_d_s4_t1a preset, through a hook that
    returns its inputs unchanged."""
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import judge as J
    cdir = DC.resolve_cube_dir(None)
    spec = J.preset_arrangement(PRESET, cube_dir=cdir)
    manifest, molecules, base, chans = DC.load_cube(cdir, channels=sorted(J.needed_channels_for_spec(spec)))
    no_casmi(manifest.get("datasets", ()))
    no_casmi(molecules["dataset"].unique())
    cap = {}

    def hook(ds, ctx):
        sub = ctx["candidates"]
        cap[(ds, ctx["mode"])] = {"mols": [str(m) for m in ctx["mols"]], "mol_arr": ctx["mol_arr"].copy(), "tot": ctx["tot"].copy(),
                                  "lib_sim": None if ctx["lib_sim"] is None else ctx["lib_sim"].copy(),
                                  "lib_cut": ctx["lib_cut"].copy() if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
                                  "frank": sub["formula_rank"].to_numpy(np.int64), "keys": sub["key"].astype(str).to_numpy(),
                                  "is_ans": sub["is_answer"].to_numpy(bool)}
        return ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]

    pm = J.score_arrangement_on_cube(molecules, base, chans, spec, tier="dev04", modes=MODES, hook=hook, cube_dir=cdir)
    frozen = pd.read_parquet(cdir / "baselines" / f"{PRESET}_per_mol.parquet").set_index("molecule_id")
    mine = pm.set_index("molecule_id")
    for mode in MODES:
        a = mine[f"place_{mode}"].reindex(frozen.index).to_numpy(np.float64)
        b = frozen[f"place_{mode}"].to_numpy(np.float64)
        if not np.array_equal(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1)):
            raise RuntimeError(f"capture parity failed in {mode}: {int((np.nan_to_num(a, nan=-1) != np.nan_to_num(b, nan=-1)).sum())} molecules")
    log("capture parity with the frozen wave_d_s4_t1a baseline: exact in noref, twins, nolib")
    return molecules, cap


def per_molecule_view(molecules: pd.DataFrame, cap: dict) -> dict:
    """Per (dataset, mode, molecule): the keys at places 1 to 25, the answer's place, and the anchor facts."""
    from pipeline.isomer_rank import score as S
    view = {}
    fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    for (ds, mode), c in cap.items():
        mol_arr, tot, frank, keys, is_ans = c["mol_arr"], np.nan_to_num(c["tot"], nan=-1e9), c["frank"], c["keys"], c["is_ans"]
        n_mol = len(c["mols"])
        perm, prom = S.order(mol_arr, tot, frank, c["lib_sim"], c["lib_cut"])
        perm_nl, _ = S.order(mol_arr, tot, frank, None, 0.75)
        st = np.searchsorted(mol_arr[perm], np.arange(n_mol))
        en = np.r_[st[1:], len(perm)]
        st0 = np.searchsorted(mol_arr[perm_nl], np.arange(n_mol))
        en0 = np.r_[st0[1:], len(perm_nl)]
        for mi, mid in enumerate(c["mols"]):
            if fold.get(mid) == "external_check":
                continue
            rows = perm[int(st[mi]):int(en[mi])]
            top = rows[:CUT]
            hit = np.flatnonzero(is_ans[top])
            nl = perm_nl[int(st0[mi]):min(int(en0[mi]), int(st0[mi]) + SCOPE)]
            sc = tot[nl]
            margin = float(sc[0] - sc[1]) if len(sc) > 1 else 10.0
            ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0)) if len(sc) else np.zeros(0)
            p1 = float(ex[0] / ex.sum()) if len(sc) else 0.0
            view[(ds, mode, mid)] = {"top_keys": [str(k) for k in keys[top]], "place": int(hit[0]) + 1 if len(hit) else None,
                                     "p1": p1, "margin": margin, "nolib_first": str(keys[nl[0]]) if len(nl) else None,
                                     "lib_first": str(keys[rows[0]]) if len(rows) and prom[rows[0]] else None}
    return view


def anchors_of(view: dict, ds: str, mode: str, mids: list[str], rule: str) -> dict[str, tuple[str, float]]:
    """{molecule: (predicted key, weight)} of the anchors among `mids` under `rule`; no label is read."""
    out = {}
    for m in mids:
        v = view.get((ds, mode, m))
        if v is None:
            continue
        if rule == "conf_or_lib" and mode in ("noref", "twins") and v["lib_first"] is not None:
            out[m] = (v["lib_first"], 1.0)
        elif v["p1"] >= ANCHOR_MIN_P1 and v["margin"] >= ANCHOR_MIN_MARGIN and v["nolib_first"] is not None:
            out[m] = (v["nolib_first"], v["p1"])
    return out


def build_profile(L: Labels, anchors: list[tuple[str, float]], lt: str) -> tuple[np.ndarray, float, int]:
    prof = np.zeros(L.size(lt), np.float64)
    tw, n = 0.0, 0
    for key, w in anchors:
        lab = L.get(key, lt)
        if lab is None:
            continue
        add_vec(prof, lab, lt, w)
        tw += w
        n += 1
    return prof, tw, n


def count_ceiling(L: Labels, v: dict, prof: np.ndarray, tw: float, lt: str) -> dict:
    """The (c) counts of one molecule under one profile."""
    out = {"ceil_first": False, "ceil_all_above": False, "ceil_first_2_5": False, "risk": False, "risk_2_5": False,
           "pair_labelled": False}
    pl = v["place"]
    if pl is None:
        return out
    labs = [L.get(k, lt) for k in v["top_keys"]]
    ms = [None if lab is None else match(prof, lab, lt, tw) for lab in labs]
    ma = ms[pl - 1]
    if ma is None:
        return out
    out["n_org_answer"] = L.n_org.get(v["top_keys"][pl - 1], 0)
    out["n_org_first"] = L.n_org.get(v["top_keys"][0], 0)
    if pl >= 2:
        m1 = ms[0]
        if m1 is not None:
            out["pair_labelled"] = True
            out["ceil_first"] = ma > m1 + EPS
            out["ceil_first_2_5"] = out["ceil_first"] and pl <= 5
            above = [x for x in ms[:pl - 1] if x is not None]
            out["ceil_all_above"] = out["ceil_first"] and all(ma > x + EPS for x in above)
    else:
        lower = [x for x in ms[1:] if x is not None]
        out["pair_labelled"] = bool(lower)
        out["risk"] = any(x > ma + EPS for x in lower)
        out["risk_2_5"] = any(x > ma + EPS for x in ms[1:5] if x is not None)
    return out


def audit() -> None:
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import batch_delta_net as BDN
    t_start = time.time()
    L = Labels()
    log(f"labels: {L.n_keys:,} keys; vocab {{{', '.join(f'{lt}: {L.size(lt)}' for lt in LABEL_TYPES)}}}")
    molecules, cap = capture()
    no_casmi(molecules["dataset"].unique())
    mol = molecules[molecules["fold"].astype(str) != "external_check"].copy()
    mol["molecule_id"] = mol["molecule_id"].astype(str)
    view = per_molecule_view(molecules, cap)
    meta = mol.set_index("molecule_id")
    # batches (folds 0 to 4 only) and answers' keys
    batch_of, mids_of_batch, ds_of_batch, ans_key = {}, defaultdict(list), {}, {}
    for ds in DEV_DATASETS:
        mids = sorted(mol.loc[mol["dataset"] == ds, "molecule_id"])
        for m, b in zip(mids, BDN._dev_batch_ids(ds, mids)):
            batch_of[m] = b
            mids_of_batch[b].append(m)
            ds_of_batch[b] = ds
        a = catalog.answers(ds)
        ans_key.update(dict(zip(a["case_id"].astype(str), a["metric_key"].astype(str))))
    record = {"what": "Phase 0 of Deep Research Idea #25: within-batch pathway/taxon coherence (folds 0-4; external_check excluded; "
                      "no CASMI file read; labels read only to count)",
              "baseline": f"dev04 cube, preset {PRESET} (capture parity with the frozen baseline checked in noref, twins, nolib)",
              "labels_source": {"file": str(COCONUT.relative_to(main_checkout() or ROOT)), "keys": L.n_keys, "keys_with_genus": L.n_with_genus,
                                "vocab": {lt: L.size(lt) for lt in LABEL_TYPES}},
              "params": {"anchor_min_p1": ANCHOR_MIN_P1, "anchor_min_margin": ANCHOR_MIN_MARGIN, "scope": SCOPE, "min_anchors": MIN_ANCHORS,
                         "cut": CUT, "n_shuffle": N_SHUFFLE, "n_null": N_NULL, "min_labelled_for_b": MIN_LABELLED_FOR_B},
              "batches": {ds: sorted((len(v) for b, v in mids_of_batch.items() if ds_of_batch[b] == ds), reverse=True) for ds in DEV_DATASETS}}
    # duplicates of an answer inside one batch (a same-compound anchor would vote for the query's own class)
    dup = 0
    for b, ms in mids_of_batch.items():
        c = Counter(ans_key.get(m) for m in ms if ans_key.get(m))
        dup += sum(v for v in c.values() if v > 1)
    record["molecules_sharing_an_answer_key_within_a_batch"] = dup

    record["a_coverage"] = coverage(L, mol, cap, view, ans_key)
    log("coverage done")
    record["anchors"] = anchor_stats(L, view, mids_of_batch, ds_of_batch)
    record["b_coherence"] = coherence(L, mol, view, ans_key, mids_of_batch, ds_of_batch)
    log("coherence done")
    record["c_ceiling"], record["d_shuffled"], per_mol = ceilings(L, mol, view, mids_of_batch, ds_of_batch)
    log("ceilings done")
    record["fame_check"] = fame_check(L, per_mol)
    record["early_stop"] = early_stop(record)
    record["seconds"] = round(time.time() - t_start, 1)
    (HERE / "phase0_signal.json").write_text(json.dumps(record, indent=1) + "\n")
    pd.DataFrame(per_mol).to_parquet(BUILD / "phase0_per_molecule.parquet", index=False)
    log(f"wrote {HERE / 'phase0_signal.json'}; early stop: {json.dumps(record['early_stop']['stop'])}")


def coverage(L: Labels, mol: pd.DataFrame, cap: dict, view: dict, ans_key: dict) -> dict:
    out = {}
    for ds in DEV_DATASETS:
        c = cap[(ds, "noref")]
        dev = set(mol.loc[mol["dataset"] == ds, "molecule_id"])
        keep = np.array([c["mols"][i] in dev for i in c["mol_arr"]], bool)
        keys, is_ans = c["keys"][keep], c["is_ans"][keep]
        rec = {"molecules": len(dev), "cube_candidates": int(keep.sum())}
        for lt in LABEL_TYPES:
            has = np.array([L.get(k, lt) is not None for k in keys], bool)
            rec[f"{lt}_share_answers_in_cube"] = round(float(has[is_ans].mean()), 4) if is_ans.any() else None
            rec[f"{lt}_share_non_answers"] = round(float(has[~is_ans].mean()), 4)
        rec["in_coconut_share_answers_in_cube"] = round(float(np.mean([k in L.by_key for k in keys[is_ans]])), 4)
        rec["in_coconut_share_non_answers"] = round(float(np.mean([k in L.by_key for k in keys[~is_ans]])), 4)
        # top 25 of the baseline (noref)
        top = [k for m in dev for k in (view.get((ds, "noref", m)) or {"top_keys": []})["top_keys"]]
        for lt in LABEL_TYPES:
            rec[f"{lt}_share_top25_noref"] = round(float(np.mean([L.get(k, lt) is not None for k in top])), 4) if top else None
        # answers by the molecule's PubChem-only flag (all dev04 molecules, from the catalog's answer keys)
        sub = mol[mol["dataset"] == ds]
        for flag, name in ((True, "pubchem_only_answers"), (False, "annotated_answers")):
            ms = sub.loc[sub["pubchem_only"].astype(bool) == flag, "molecule_id"]
            ks = [ans_key.get(m) for m in ms]
            rec[f"n_{name}"] = len(ks)
            for lt in LABEL_TYPES:
                rec[f"{lt}_share_{name}"] = round(float(np.mean([k is not None and L.get(k, lt) is not None for k in ks])), 4) if ks else None
        out[ds] = rec
    return out


def anchor_stats(L: Labels, view: dict, mids_of_batch: dict, ds_of_batch: dict) -> dict:
    out = {}
    for ds in DEV_DATASETS:
        rec = {}
        for mode in MODES:
            for rule in ANCHOR_RULES:
                n_a, n_m, lab = 0, 0, Counter()
                per_batch = []
                for b, ms in mids_of_batch.items():
                    if ds_of_batch[b] != ds:
                        continue
                    an = anchors_of(view, ds, mode, ms, rule)
                    n_a += len(an)
                    n_m += len(ms)
                    per_batch.append(len(an))
                    for k, _ in an.values():
                        for lt in LABEL_TYPES:
                            lab[lt] += L.get(k, lt) is not None
                rec[f"{mode}_{rule}"] = {"anchors": n_a, "molecules": n_m, "share": round(n_a / max(n_m, 1), 4),
                                         "labelled_share": {lt: round(lab[lt] / max(n_a, 1), 4) for lt in LABEL_TYPES},
                                         "anchors_per_batch": sorted(per_batch, reverse=True)}
        out[ds] = rec
    return out


# ------------------------------------------------------------------------------------------------- (b) coherence

def concentration(L: Labels, keys: list[str], lt: str) -> dict | None:
    labs = [L.get(k, lt) for k in keys]
    labs = [x for x in labs if x is not None]
    n = len(labs)
    if n < 2:
        return None
    if lt == "genus":
        s = np.zeros(L.size(lt))
        cnt = Counter()
        for idx, val in labs:
            s[idx] += val
            cnt.update(idx.tolist())
        mean_cos = (float(s @ s) - n) / (n * (n - 1))
        return {"n": n, "mean_pairwise_cosine": mean_cos, "top_genus_share": max(cnt.values()) / n}
    p = np.zeros(L.size(lt))
    for lab in labs:
        p[lab] += 1.0 / len(lab)
    p = p / p.sum()
    nz = p[p > 0]
    return {"n": n, "top_share": float(p.max()), "entropy": float(-(nz * np.log(nz)).sum())}


def null_test(L: Labels, obs: dict, pool: list[str], lt: str, rng: np.random.Generator, n_draw: int | None = None) -> dict | None:
    """Random draws of as many labelled keys as the observation holds, from a pool of keys (labelled ones only)."""
    lab_pool = [k for k in pool if L.get(k, lt) is not None]
    n = obs["n"] if n_draw is None else n_draw
    if len(lab_pool) < n or n < 2:
        return None
    stat = "mean_pairwise_cosine" if lt == "genus" else "entropy"
    vals = []
    for _ in range(N_NULL):
        pick = [lab_pool[i] for i in rng.choice(len(lab_pool), n, replace=False)]
        vals.append(concentration(L, pick, lt)[stat])
    vals = np.array(vals)
    o = obs[stat]
    p = float(np.mean(vals >= o)) if lt == "genus" else float(np.mean(vals <= o))  # share of null at least as concentrated
    sd = float(vals.std())
    return {"stat": stat, "observed": round(o, 4), "null_mean": round(float(vals.mean()), 4), "null_sd": round(sd, 4),
            "z": round((o - float(vals.mean())) / sd, 2) if sd > 0 else None, "p_one_sided": round(p, 4)}


def decoy_test(L: Labels, obs: dict, ds: str, mids: list[str], view: dict, ans_key: dict, lt: str, rng: np.random.Generator) -> dict | None:
    """One random labelled non-answer candidate at places 1 to 25 (noref) per molecule, against the answers."""
    opts = []
    for m in mids:
        v = view.get((ds, "noref", m))
        if v is None:
            continue
        a = ans_key.get(m)
        ks = [k for k in v["top_keys"] if k != a and L.get(k, lt) is not None]
        if ks:
            opts.append(ks)
    if len(opts) < 2:
        return None
    stat = "mean_pairwise_cosine" if lt == "genus" else "entropy"
    vals = []
    for _ in range(N_NULL):
        pick = [ks[rng.integers(len(ks))] for ks in opts]
        c = concentration(L, pick, lt)
        vals.append(c[stat])
    vals = np.array(vals)
    o = obs[stat]
    p = float(np.mean(vals >= o)) if lt == "genus" else float(np.mean(vals <= o))
    sd = float(vals.std())
    return {"stat": stat, "observed": round(o, 4), "null_mean": round(float(vals.mean()), 4), "null_sd": round(sd, 4), "n_decoy_molecules": len(opts),
            "z": round((o - float(vals.mean())) / sd, 2) if sd > 0 else None, "p_one_sided": round(p, 4)}


def coherence(L: Labels, mol: pd.DataFrame, view: dict, ans_key: dict, mids_of_batch: dict, ds_of_batch: dict) -> dict:
    rng = np.random.default_rng(20261202)
    ds_mids = {ds: sorted(mol.loc[mol["dataset"] == ds, "molecule_id"]) for ds in DEV_DATASETS}
    np_mids = [m for ds in NP_DATASETS for m in ds_mids[ds]]
    out = {}
    for b in sorted(mids_of_batch):
        ds = ds_of_batch[b]
        ms = mids_of_batch[b]
        keys = [ans_key[m] for m in ms if m in ans_key]
        rec = {"dataset": ds, "molecules": len(ms)}
        for lt in LABEL_TYPES:
            obs = concentration(L, keys, lt)
            if obs is None or obs["n"] < MIN_LABELLED_FOR_B:
                rec[lt] = {"n": 0 if obs is None else obs["n"], "skipped": f"fewer than {MIN_LABELLED_FOR_B} labelled answers"}
                continue
            r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in obs.items()}
            inb = set(ms)
            if ds in ("public_natural_products", "gnps_timstof_stress"):
                r["null_same_dataset"] = null_test(L, obs, [ans_key[m] for m in ds_mids[ds] if m in ans_key], lt, rng)
            if ds in NP_DATASETS:
                r["null_np_pool"] = null_test(L, obs, [ans_key[m] for m in np_mids if m in ans_key and m not in inb], lt, rng)
            r["null_decoy"] = decoy_test(L, obs, ds, ms, view, ans_key, lt, rng)
            rec[lt] = r
        out[b] = rec
    # summary for Public NP and GNPS batches: how many batches beat each null at p < 0.05
    summ = {}
    for ds in DEV_DATASETS:
        s = {}
        for lt in LABEL_TYPES:
            for nl in ("null_same_dataset", "null_np_pool", "null_decoy"):
                ps = [out[b][lt][nl]["p_one_sided"] for b in out if out[b]["dataset"] == ds and isinstance(out[b][lt], dict)
                      and out[b][lt].get(nl)]
                if ps:
                    s[f"{lt}__{nl}"] = {"batches_tested": len(ps), "batches_p_lt_0.05": int(sum(p < 0.05 for p in ps))}
        summ[ds] = s
    return {"per_batch": out, "summary": summ}


# ------------------------------------------------------------------------------------------- (c) and (d) ceilings

def ceilings(L: Labels, mol: pd.DataFrame, view: dict, mids_of_batch: dict, ds_of_batch: dict):
    per_mol = []
    real_counts = defaultdict(Counter)   # (mode, rule, lt, slice) -> Counter
    shuf_counts = defaultdict(Counter)   # (mode, rule, lt, slice, seed) -> Counter
    ds_slices = {ds: [s for s, dss in SLICES.items() if ds in dss] for ds in DEV_DATASETS}
    for mode in ("noref", "twins", "nolib"):
        for rule in ANCHOR_RULES:
            if mode == "nolib" and rule == "conf_or_lib":
                continue
            an_by_batch = {b: anchors_of(view, ds_of_batch[b], mode, ms, rule) for b, ms in mids_of_batch.items()}
            for lt in LABEL_TYPES:
                # real, leave-one-out
                for b, ms in mids_of_batch.items():
                    ds = ds_of_batch[b]
                    an = an_by_batch[b]
                    prof, tw, n_lab = build_profile(L, list(an.values()), lt)
                    for m in ms:
                        v = view.get((ds, mode, m))
                        if v is None:
                            continue
                        p, w, n = prof, tw, n_lab
                        if m in an:
                            lab = L.get(an[m][0], lt)
                            if lab is not None:
                                p = prof.copy()
                                add_vec(p, lab, lt, -an[m][1])
                                w, n = tw - an[m][1], n_lab - 1
                        row = {"dataset": ds, "molecule_id": m, "batch": b, "mode": mode, "rule": rule, "label": lt, "place": v["place"],
                               "is_anchor": m in an, "n_labelled_anchors_loo": n}
                        if n >= MIN_ANCHORS:
                            row.update(count_ceiling(L, v, p, w, lt))
                            row["has_profile"] = True
                        else:
                            row["has_profile"] = False
                        per_mol.append(row)
                        for s in ds_slices[ds]:
                            cn = real_counts[(mode, rule, lt, s)]
                            cn["molecules"] += 1
                            cn["answer_at_1"] += v["place"] == 1
                            cn["answer_at_2_25"] += v["place"] is not None and v["place"] >= 2
                            cn["has_profile"] += row["has_profile"]
                            for k in ("ceil_first", "ceil_all_above", "ceil_first_2_5", "risk", "risk_2_5", "pair_labelled"):
                                cn[k] += bool(row.get(k, False))
                # shuffled: anchors drawn from other batches
                for seed in range(N_SHUFFLE):
                    rng = np.random.default_rng(1000 * seed + 17)
                    for b, ms in sorted(mids_of_batch.items()):
                        ds = ds_of_batch[b]
                        if ds in ("enveda_natural_products", "timsbench_plant_standards"):
                            pool_b = [bb for bb in mids_of_batch if ds_of_batch[bb] in NP_DATASETS and ds_of_batch[bb] != ds]
                        else:
                            pool_b = [bb for bb in mids_of_batch if ds_of_batch[bb] == ds and bb != b]
                        pool = [a for bb in sorted(pool_b) for _, a in sorted(an_by_batch[bb].items())]
                        k = len(an_by_batch[b])
                        if not pool or k == 0:
                            continue
                        pick = [pool[i] for i in rng.choice(len(pool), k, replace=k > len(pool))]
                        prof, tw, n_lab = build_profile(L, pick, lt)
                        for m in ms:
                            v = view.get((ds, mode, m))
                            if v is None:
                                continue
                            res = count_ceiling(L, v, prof, tw, lt) if n_lab >= MIN_ANCHORS else {}
                            for s in ds_slices[ds]:
                                cn = shuf_counts[(mode, rule, lt, s, seed)]
                                cn["has_profile"] += n_lab >= MIN_ANCHORS
                                for kk in ("ceil_first", "ceil_all_above", "ceil_first_2_5", "risk", "risk_2_5"):
                                    cn[kk] += bool(res.get(kk, False))
            log(f"  {mode} {rule} done")
    c_out, d_out = {}, {}
    for (mode, rule, lt, s), cn in sorted(real_counts.items()):
        rec = dict(cn)
        rec["net"] = cn["ceil_first"] - cn["risk"]
        rec["net_2_5"] = cn["ceil_first_2_5"] - cn["risk_2_5"]
        c_out.setdefault(s, {}).setdefault(mode, {}).setdefault(rule, {})[lt] = rec
        sh = [shuf_counts[(mode, rule, lt, s, sd)] for sd in range(N_SHUFFLE)]
        nets = [x["ceil_first"] - x["risk"] for x in sh]
        d_out.setdefault(s, {}).setdefault(mode, {}).setdefault(rule, {})[lt] = {
            "ceil_first": [x["ceil_first"] for x in sh], "risk": [x["risk"] for x in sh], "net": nets,
            "net_2_5": [x["ceil_first_2_5"] - x["risk_2_5"] for x in sh], "has_profile": [x["has_profile"] for x in sh],
            "net_mean": round(float(np.mean(nets)), 2), "real_net_minus_shuffled_mean": round(rec["net"] - float(np.mean(nets)), 2)}
    return c_out, d_out, per_mol


def fame_check(L: Labels, per_mol: list[dict]) -> dict:
    """np_0_4 in noref: among the molecules whose answer (places 2 to 25) and place-1 candidate are both labelled, the
    share whose answer has more COCONUT organisms than the place-1 candidate (the base rate), against that share among
    the ceiling molecules. A ceiling made of better-documented answers points to fame, not to the batch."""
    out = {}
    for rule in ANCHOR_RULES:
        for lt in LABEL_TYPES:
            rows = [r for r in per_mol if r["mode"] == "noref" and r["rule"] == rule and r["label"] == lt and r["dataset"] in NP_DATASETS
                    and r.get("pair_labelled") and r["place"] is not None and r["place"] >= 2]
            ceil = [r for r in rows if r.get("ceil_first")]
            out[f"{rule}/{lt}"] = {
                "pairs": len(rows), "answer_more_organisms_share_all_pairs": round(float(np.mean([r["n_org_answer"] > r["n_org_first"] for r in rows])), 4) if rows else None,
                "ceiling": len(ceil), "answer_more_organisms_share_ceiling": round(float(np.mean([r["n_org_answer"] > r["n_org_first"] for r in ceil])), 4) if ceil else None}
    out["note"] = ("organism counts of COCONUT per key; the dev answers are well-documented standards (source_prior.md), so a term that "
                   "follows organism counts would gain on the dev folds and not on the board")
    return out


def early_stop(record: dict) -> dict:
    c = record["c_ceiling"]["np_0_4"]["noref"]
    d = record["d_shuffled"]["np_0_4"]["noref"]
    combos = {}
    for rule in ANCHOR_RULES:
        for lt in LABEL_TYPES:
            net = c[rule][lt]["net"]
            sh = d[rule][lt]["net_mean"]
            combos[f"{rule}/{lt}"] = {"net": net, "shuffled_net_mean": sh, "net_ge_15": net >= 15, "beats_shuffled_by_10": net - sh >= 10}
    any_pass = any(v["net_ge_15"] and v["beats_shuffled_by_10"] for v in combos.values())
    env = record["b_coherence"]["per_batch"].get("enveda_natural_products::all", {})
    env_tests = {lt: (env.get(lt) or {}).get("null_np_pool") for lt in LABEL_TYPES}
    env_coherent = any(t is not None and t["p_one_sided"] < 0.05 for t in env_tests.values())
    return {"rule": "stop if no (anchor rule, label type) on np_0_4 noref has net >= 15 and net - shuffled mean net >= 10; or if "
                    "Enveda's answers beat the np_pool null at p < 0.05 for no label type",
            "np_0_4_noref": combos, "any_combo_passes": any_pass,
            "enveda_np_pool_p": {lt: (None if t is None else t["p_one_sided"]) for lt, t in env_tests.items()},
            "enveda_coherent_above_random": env_coherent, "stop": (not any_pass) or (not env_coherent)}


def context() -> None:
    """Outside the early-stop rule (written after it was read): why the ceiling is small, and what labels for the
    candidates outside COCONUT (PubChem-only structures) could add at most. Adds `context` to phase0_signal.json.
    In noref, for molecules whose answer is at places 2 to 25: the place-1 candidate has the same label as the answer
    (a tie: no class prior can separate them), another label, or no label while the answer has one (the upper bound of
    the ceiling that NPClassifier labels for every candidate could add). For molecules whose answer is at place 1: some
    candidate at places 2 to 25 has no label (where such labels could add to the population at risk)."""
    L = Labels()
    molecules, cap = capture()
    view = per_molecule_view(molecules, cap)
    rec = json.loads((HERE / "phase0_signal.json").read_text())
    out = {"note": "written after the early-stop rule was read; not part of the rule"}
    for s, dss in SLICES.items():
        r = {}
        for lt in ("pathway", "superclass", "class"):
            cn = Counter()
            for (ds, mode, m), v in view.items():
                if mode != "noref" or ds not in dss or v["place"] is None:
                    continue
                labs = [L.get(k, lt) for k in v["top_keys"]]
                la = labs[v["place"] - 1]
                if v["place"] >= 2:
                    cn["answer_at_2_25"] += 1
                    l1 = labs[0]
                    if la is None:
                        cn["answer_unlabelled"] += 1
                    elif l1 is None:
                        cn["answer_labelled_first_unlabelled"] += 1
                    elif set(la.tolist()) == set(l1.tolist()):
                        cn["same_label_as_first"] += 1
                    else:
                        cn["different_label_from_first"] += 1
                else:
                    cn["answer_at_1"] += 1
                    if la is not None and any(x is None for x in labs[1:]):
                        cn["answer_labelled_some_lower_unlabelled"] += 1
                    if la is not None and any(x is not None and set(x.tolist()) != set(la.tolist()) for x in labs[1:]):
                        cn["answer_labelled_some_lower_other_label"] += 1
            r[lt] = dict(cn)
        out[s] = r
    rec["context"] = out
    (HERE / "phase0_signal.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    sub.add_parser("audit")
    sub.add_parser("context")
    a = ap.parse_args()
    if a.cmd == "table":
        table()
    elif a.cmd == "audit":
        audit()
    else:
        context()


if __name__ == "__main__":
    main()
