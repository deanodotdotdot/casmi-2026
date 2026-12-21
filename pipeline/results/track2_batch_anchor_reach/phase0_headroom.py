"""Phase 0 of Deep Research Idea #23 (test-batch-anchored reach): how much room is there?

The idea: after the ranking stage has run on one isolated test batch, take the batch's own confident molecules
("anchors": their PREDICTED first candidate, with their own query spectrum as the parent spectrum) as extra parents
for the two shipped one-step generators, `vnp1` (`virtual_np_grounded`, the curated biosynthetic SMIRKS) and
`mmp_edit` Mode B (`mmp_edit_gen`, the mined COCONUT exact-formula-difference edits), and generate congeners for the
other molecules of the same batch whose parent has no public reference spectrum.

This script measures, on folds 0 to 4 of the four development datasets, with the answer deleted from the index for
the query (Condition B of the leave-answer-out protocol), in the modes `noref` and `twins`:

  (a) anchors: per batch, how many members are anchors under `p90` (library-off posterior of the first candidate
      >= 0.90) and under `lib_or_p90` (the first candidate is library-promoted in the mode, or `p90`), and the
      place-1 precision of the anchors (labels read only to count);
  (b) the oracle upper bound with TRUE structures: queries whose true answer is a one-step `vnp1` or `mmp_edit`
      Mode B product of the TRUE structure of another member of the same batch (no spectral link), split by whether
      that member's structure is already a parent in the static reference library for this query (a reference
      spectrum the mode leaves visible), with the same split under a spectral link of modified cosine >= 0.55;
  (c) the realistic ceiling with PREDICTED anchors: queries for which the generators, run on label-free anchors with
      a spectral link of modified cosine >= 0.55 to the query (0.45 as a sensitivity only), produce the answer;
  (d) disjoint from Reach v2: of (c), the queries whose answer the shipped Reach v2 Stage-1 pool (Condition B rows)
      does not hold (provisional pools of another worktree, read only; GNPS timsTOF stress has none);
  (e) the load: candidates added per molecule in Condition A (answer present), before any pre-filter.

STOP RULE (fixed before the run): stop the experiment if (d) on `np_0_4` in `noref`, with the idea's anchor rule
`lib_or_p90` and the spectral link modified cosine >= 0.55, is under 12 molecules.

Rules kept here:
  - A batch is isolated: anchors come only from the same batch, and a query is never its own anchor.
  - Anchors are label-free: the anchor's structure is its predicted first candidate in the mode (frozen
    `wave_d_s4_t1a` ranked tables), its spectrum is its own query spectrum. Labels are read only to count.
  - Condition B: an anchor (or, in the oracle, a member) whose structure has one of the query's answer keys
    (metric key, plain InChIKey first block, of the key column or recomputed from the SMILES) is excluded for that
    query, so no parent is the answer, also not through stereo or tautomer/alias keys.
  - Batches: `batch_delta_net._dev_batch_ids` over all molecules of the dataset in the dev04 cube (the merged Track 1C
    term's batches); members of fold `external_check` are then dropped from every batch (neither query nor anchor),
    so nothing of them is read beyond their id.
  - No CASMI file is read (the dataset list is fixed and checked).

  NUMBA_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track2_batch_anchor_reach/phase0_headroom.py \
      --processes 4

Per-dataset intermediate results are cached in this checkout's build/track2_batch_anchor_reach/phase0/ (resumable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula import rules  # noqa: E402
from pipeline.paths import FROZEN_BASELINES, INPUTS, OUT  # noqa: E402

HERE = Path(__file__).resolve().parent
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
NP_DATASETS = DEV_DATASETS[:3]
MODES = ("noref", "twins")
PROFILE = "wave_d_s4_t1a"
RULES = ("p90", "lib_or_p90")
LINKS = (0.55, 0.45)  # 0.55 is the rule; 0.45 a sensitivity only
P1_MIN = 0.90
MMP_TOP_N_DELTAS = 120  # as find_mmp_grounded_parents
MMP_MAX_PRODUCTS = 16  # generate_mmp_parent_edits' default per parent
MIN_MATCHED_PEAKS = 2  # find_grounded_parents' default
STOP_MIN_DISJOINT = 12
STOP_KEY = ("np_0_4", "noref", "lib_or_p90", 0.55)
POOL_DIR = Path("/home/dean/mass-spec-exp-w5-reach-v3-placement/build/track2_reach_v2/score_cache/pools")
MMP_LIB_PATH = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"
CACHE_DIR = OUT / "track2_batch_anchor_reach" / "phase0"
SLICES = {
    "np_0_4": NP_DATASETS,
    "enveda_0_4": ("enveda_natural_products",),
    "timsbench": ("timsbench_plant_standards",),
    "public_np_0_4": ("public_natural_products",),
    "gnps_0_4": ("gnps_timstof_stress",),
    "dev_0_4": DEV_DATASETS,
}


def _no_casmi(names) -> None:
    for n in names:
        if "casmi" in str(n).lower():
            raise PermissionError(f"CASMI dataset refused: {n!r}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Structure helpers (identical in the main process and the workers)
# ---------------------------------------------------------------------------

def _counts_of_smiles(smiles: str) -> np.ndarray | None:
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    m = VNG._prepare_parent_mol(smiles)
    if m is None:
        return None
    return VNG._mol_neutral_counts(m)


def _eg_hash(mol) -> str:
    """Element graph (all bonds single, no H, no charge) of the stereo-stripped molecule: equal for tautomers."""
    from rdkit import Chem
    from rdkit.Chem import rdMolHash
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    return rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)


def _eg_of_smiles(smiles: str) -> str | None:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return None if m is None else _eg_hash(m)


def _plain_ik14(smiles: str) -> str | None:
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    try:
        return Chem.MolToInchiKey(m)[:14] or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Workers: run the shipped generators on one (parent structure, target formula)
# ---------------------------------------------------------------------------

_W_MMP = None


def _init_worker(mmp_path: str) -> None:
    from pipeline.threading_guard import mp_worker_initializer
    mp_worker_initializer(1, 0)
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _W_MMP
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    _W_MMP = MEG.MMPLibrary.from_json(Path(mmp_path))


def _products(parent_smiles: str, target_fkey: int, delta: tuple[int, ...], do_vnp: bool, do_mmp: bool):
    """(vnp products, mmp products) as lists of (smiles, rdkit mol or None)."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    vnp: list[str] = []
    mmp: list[str] = []
    t_counts = rules.unpack_keys([int(target_fkey)])[0]
    if do_vnp:
        pmol = VNG._prepare_parent_mol(parent_smiles)
        if pmol is not None:
            seen: set[str] = set()
            for rxn in VNG.REACTIONS_BY_DELTA.get(tuple(delta), ()):
                for smi in VNG.apply_reaction_to_mol(pmol, rxn, t_counts):
                    if smi not in seen:
                        seen.add(smi)
                        vnp.append(smi)
    if do_mmp:
        for p in MEG.apply_mmp_transforms_to_mol(parent_smiles, int(target_fkey), tuple(delta), _W_MMP,
                                                 max_products=MMP_MAX_PRODUCTS):
            mmp.append(p["smiles"])
    _ = Chem  # rdkit imported for the workers
    return vnp, mmp


def task_realistic(t):
    """t = (parent_smiles, target_fkey, delta, do_vnp, do_mmp) -> (t[:3], {'vnp': [(smi, key)], 'mmp': [...]})"""
    from pipeline.formula_to_isomer import structures
    psmi, tfk, delta, do_vnp, do_mmp = t
    vnp, mmp = _products(psmi, tfk, delta, do_vnp, do_mmp)
    out = {"vnp": [(s, structures.competition_key(s)) for s in vnp],
           "mmp": [(s, structures.competition_key(s)) for s in mmp]}
    return (psmi, int(tfk), tuple(delta)), out


def task_oracle(t):
    """t = (parent_smiles, target_fkey, delta, do_vnp, do_mmp, targets [(eg, keys tuple, tag)])
    -> (t[:3], [(tag, method)]) for every target whose answer key the products hold."""
    from rdkit import Chem
    from pipeline.formula_to_isomer import structures
    psmi, tfk, delta, do_vnp, do_mmp, targets = t
    vnp, mmp = _products(psmi, tfk, delta, do_vnp, do_mmp)
    by_eg: dict[str, list[tuple[frozenset, Any]]] = defaultdict(list)
    for eg, keys, tag in targets:
        by_eg[eg].append((frozenset(keys), tag))
    hits: list[tuple[Any, str]] = []
    for method, prods in (("vnp", vnp), ("mmp", mmp)):
        for smi in prods:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            eg = _eg_hash(m)
            if eg not in by_eg:
                continue
            k = structures.competition_key(smi)
            pk = _plain_ik14(smi)
            for keys, tag in by_eg[eg]:
                if (k and k in keys) or (pk and pk in keys):
                    hits.append((tag, method))
    return (psmi, int(tfk), tuple(delta)), sorted(set(hits), key=str)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def load_cube_frames():
    from pipeline.evaluation import dev04_cube as DC
    cdir = DC.resolve_cube_dir()
    molecules = pq.read_table(cdir / "molecules.parquet").to_pandas()
    base = pq.read_table(cdir / "base_candidates.parquet",
                         columns=["dataset", "molecule_id", "key", "formula_key", "formula_rank", "is_answer"]).to_pandas()
    return cdir, molecules, base


def top2_formulas(sub: pd.DataFrame) -> dict[str, list[int]]:
    """Top-2 formula keys per molecule by formula_rank (virtual_np_stage.compute_wave_d_s4_known_for_dataset)."""
    sub = sub.reset_index(drop=True)
    mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
    frank = sub["formula_rank"].to_numpy(np.int64)
    fkeys = sub["formula_key"].to_numpy(np.uint64)
    order_m = np.argsort(mol_arr, kind="mergesort")
    sorted_m = mol_arr[order_m]
    starts = np.searchsorted(sorted_m, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order_m)]
    out: dict[str, list[int]] = {}
    for mi, mid in enumerate(mols):
        rows_m = order_m[starts[mi]:ends[mi]]
        o_fr = np.argsort(frank[rows_m], kind="mergesort")
        seen: list[int] = []
        for r in rows_m[o_fr]:
            fk = int(fkeys[r])
            if fk not in seen:
                seen.append(fk)
                if len(seen) >= 2:
                    break
        out[mid] = seen
    return out


def anchors_from_frozen(ds: str, mode: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Per molecule: the pipeline's first candidate in the mode (rank 1), its library-off posterior p1 (softmax of
    `score` over the molecule's rows, at that row) and whether it is library-promoted. No label is read."""
    d = FROZEN_BASELINES / PROFILE / ds / mode
    rk = pq.read_table(d / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score",
                                                     "promoted"]).to_pandas()
    out: dict[str, dict[str, Any]] = {}
    n_rank1_not_top_score_unpromoted = 0
    for mid, g in rk.groupby("molecule_id", sort=False):
        g = g.sort_values("rank", kind="mergesort")
        sc = np.nan_to_num(g["score"].to_numpy(np.float64), nan=-1e9)
        r1 = g.iloc[0]
        ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0))
        p1 = float(ex[0] / ex.sum())
        prom = bool(r1["promoted"])
        if not prom and sc[0] < sc.max() - 1e-9:
            n_rank1_not_top_score_unpromoted += 1
        out[str(mid)] = {"key": str(r1["key"]), "smiles": str(r1["smiles"]), "formula_key": int(r1["formula_key"]),
                         "p1": p1, "promoted": prom}
    meta = {"dir": str(d), "ranked_sha256": sha256(d / "ranked.parquet"),
            "rank1_not_top_score_unpromoted": n_rank1_not_top_score_unpromoted}
    return out, meta


def is_anchor(a: dict[str, Any], rule: str) -> bool:
    if rule == "p90":
        return a["p1"] >= P1_MIN
    if rule == "lib_or_p90":
        return a["promoted"] or a["p1"] >= P1_MIN
    raise ValueError(rule)


def load_pools(ds: str) -> dict[str, dict[str, dict[str, set[str]]]] | None:
    """{mode: {'A'|'B': {molecule_id: set(key)}}} from the provisional Reach v2 `live` pools, or None."""
    out: dict[str, dict[str, dict[str, set[str]]]] = {}
    for mode in MODES:
        p = POOL_DIR / f"{ds}_{mode}_live.parquet"
        if not p.is_file():
            return None
        df = pq.read_table(p, columns=["molecule_id", "condition", "key"]).to_pandas()
        out[mode] = {"A": defaultdict(set), "B": defaultdict(set)}
        for mid, cond, k in zip(df["molecule_id"].astype(str), df["condition"].astype(str), df["key"].astype(str)):
            out[mode][cond][mid].add(k)
    return out


class StaticParents:
    """Is a structure key a parent of the shipped generators for query q in a mode: a RefParentIndex key (index row
    `in_library` with a reference spectrum) with at least one reference spectrum the mode's hide list leaves visible."""

    def __init__(self, ref, pidx):
        self.ref = ref
        self.keyset = set(pidx.keys)
        sk = np.asarray(ref.spectrum_key, np.int64)
        self.order = np.argsort(sk, kind="stable")
        self.sorted_sk = sk[self.order]
        self._cache: dict[str, np.ndarray] = {}

    def spectra(self, key: str) -> np.ndarray:
        if key not in self._cache:
            kidx = int(self.ref.key_index([key])[0])
            if kidx < 0:
                self._cache[key] = np.zeros(0, np.int64)
            else:
                a = np.searchsorted(self.sorted_sk, kidx, "left")
                b = np.searchsorted(self.sorted_sk, kidx, "right")
                self._cache[key] = self.order[a:b].astype(np.int64)
        return self._cache[key]

    def visible(self, key: str, q_idx: int, hidden_sorted: np.ndarray) -> bool:
        if key not in self.keyset:
            return False
        sp = self.spectra(key)
        if len(sp) == 0:
            return False
        codes = q_idx * self.ref.n + sp
        pos = np.searchsorted(hidden_sorted, codes)
        pos = np.minimum(pos, max(len(hidden_sorted) - 1, 0))
        hid = (hidden_sorted[pos] == codes) if len(hidden_sorted) else np.zeros(len(codes), bool)
        return bool((~hid).any())


# ---------------------------------------------------------------------------
# Spectral link between two batch members (query spectra on both sides)
# ---------------------------------------------------------------------------

def _canon_adduct(a: str) -> str:
    from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS
    return COMPATIBLE_ADDUCTS.get(a, a)


def member_modcos(flat: dict[str, Any], triples: list[tuple[int, int, float]]) -> np.ndarray:
    """Max modified cosine (shift = the formula difference's mass) over adduct-compatible spectrum pairs of the
    molecules (q, a), for each triple (q_idx, a_idx, delta_mass); 0 without a compatible pair."""
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    smol = np.asarray(flat["mol"], np.int64)
    canon = np.array([_canon_adduct(a) for a in flat["adduct"]], dtype=object)
    by_mol: dict[int, list[int]] = defaultdict(list)
    for s, m in enumerate(smol):
        by_mol[int(m)].append(s)
    qs, rs, dm, tid = [], [], [], []
    for t, (qi, ai, dmass) in enumerate(triples):
        for sq in by_mol.get(qi, ()):
            for sa in by_mol.get(ai, ()):
                if canon[sq] == canon[sa]:
                    qs.append(sq)
                    rs.append(sa)
                    dm.append(dmass)
                    tid.append(t)
    best = np.zeros(len(triples), np.float64)
    if not qs:
        return best
    sc, _ = VNG.pair_modified_cosines(
        np.asarray(qs), np.asarray(rs), np.asarray(dm, np.float64),
        flat["mz"], flat["it"], flat["off"], flat["precursor_mz"],
        flat["mz"], flat["it"], flat["off"], flat["precursor_mz"],
        min_matched_peaks=MIN_MATCHED_PEAKS,
    )
    np.maximum.at(best, np.asarray(tid, np.int64), np.nan_to_num(sc, nan=0.0))
    return best


# ---------------------------------------------------------------------------
# One dataset
# ---------------------------------------------------------------------------

def run_dataset(ds: str, molecules: pd.DataFrame, base: pd.DataFrame, shared: dict[str, Any], processes: int,
                log=print) -> dict[str, Any]:
    from pipeline.evaluation import catalog
    from pipeline.evaluation import judge as J
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.isomer_rank import batch_delta_net as BDN
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.isomer_rank.library_match import read_hide

    _no_casmi([ds])
    t0 = time.time()
    mdf = molecules[molecules["dataset"].astype(str) == ds]
    all_mols = sorted(mdf["molecule_id"].astype(str).tolist())
    fold = dict(zip(mdf["molecule_id"].astype(str), mdf["fold"].astype(str)))
    batch_all = BDN._dev_batch_ids(ds, all_mols)
    batch_of = {m: b for m, b in zip(all_mols, batch_all) if fold[m] != "external_check"}
    dev = sorted(batch_of)
    members: dict[str, list[str]] = defaultdict(list)
    for m in dev:
        members[batch_of[m]].append(m)
    n_ext_dropped = {b: 0 for b in members}
    for m, b in zip(all_mols, batch_all):
        if fold[m] == "external_check":
            n_ext_dropped[b] = n_ext_dropped.get(b, 0) + 1
    pos = {m: i for i, m in enumerate(all_mols)}

    top2 = top2_formulas(base[base["dataset"].astype(str) == ds])
    flat = VNS.load_flat_spectra(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet",
                                 all_mols)

    # Labels (read to count; the oracle also reads the true structures). Folds 0-4 only.
    truth_metric = J._load_truth_keys([ds], base=base[base["dataset"].astype(str) == ds])
    ans = catalog.answers(ds)
    truth_all: dict[str, set[str]] = {}
    ans_smiles: dict[str, list[str]] = defaultdict(list)
    for m in dev:
        truth_all[m] = set(truth_metric.get(m, set()))
    for cid, smi, mk, pk in zip(ans["case_id"].astype(str), ans["answer_smiles"].astype(str),
                                ans["metric_key"].astype(str), ans["plain_ik14"].astype(str)):
        if cid in truth_all:
            truth_all[cid].update(k for k in (mk, pk) if k and k != "None" and k != "nan")
            if smi and smi not in ans_smiles[cid]:
                ans_smiles[cid].append(smi)
    truth_scored = {m: set(truth_metric.get(m, set())) for m in dev}  # the judge's keys (metric) for a rescue

    anchors: dict[str, dict[str, dict[str, Any]]] = {}
    anchor_meta: dict[str, Any] = {}
    for mode in MODES:
        anchors[mode], anchor_meta[mode] = anchors_from_frozen(ds, mode)

    # Structure keys of each anchor's predicted first candidate (for the Condition B exclusion)
    pred_keys_cache: dict[str, set[str]] = {}

    def pred_keys(a: dict[str, Any]) -> set[str]:
        smi = a["smiles"]
        if smi not in pred_keys_cache:
            from pipeline.formula_to_isomer import structures
            ks = {a["key"]}
            ck = structures.competition_key(smi)
            pk = _plain_ik14(smi)
            ks.update(k for k in (ck, pk) if k)
            pred_keys_cache[smi] = ks
        return pred_keys_cache[smi] | {a["key"]}

    vnp_deltas = set(VNG.REACTIONS_BY_DELTA)
    mmp_deltas = shared["mmp_deltas"]
    all_deltas = vnp_deltas | mmp_deltas
    delta_mass_round = {int(round(float(np.asarray(d, np.float64) @ rules.MASSES) * 1e5)) for d in all_deltas}

    def match_deltas(t_counts: np.ndarray, p_counts: np.ndarray) -> list[tuple[int, int, tuple[int, ...]]]:
        """t_counts (nt, 10), p_counts (np, 10) -> [(ti, pi, delta)] with delta = t - p in the generators' sets."""
        if len(t_counts) == 0 or len(p_counts) == 0:
            return []
        tm = t_counts.astype(np.float64) @ rules.MASSES
        pm = p_counts.astype(np.float64) @ rules.MASSES
        dmr = np.rint((tm[:, None] - pm[None, :]) * 1e5).astype(np.int64)
        cand = np.argwhere(np.isin(dmr, np.fromiter(delta_mass_round, np.int64)))
        out = []
        for ti, pi in cand:
            d = tuple(int(x) for x in (t_counts[ti] - p_counts[pi]))
            if d in all_deltas:
                out.append((int(ti), int(pi), d))
        return out

    # ---------------- realistic pairs: (q, anchor a, target formula, delta), per mode -----------------
    real_pairs: dict[str, list[tuple[str, str, int, tuple[int, ...]]]] = {}
    for mode in MODES:
        pairs = []
        for b, mem in members.items():
            anc = [a for a in mem if a in anchors[mode] and is_anchor(anchors[mode][a], "lib_or_p90")]
            if not anc:
                continue
            p_counts = np.array([rules.unpack_keys([anchors[mode][a]["formula_key"]])[0] for a in anc], np.int64)
            for q in mem:
                tf = top2.get(q, [])
                if not tf:
                    continue
                t_counts = np.array([rules.unpack_keys([fk])[0] for fk in tf], np.int64)
                for ti, pi, d in match_deltas(t_counts, p_counts):
                    a = anc[pi]
                    if a == q:
                        continue
                    pairs.append((q, a, int(tf[ti]), d))
        real_pairs[mode] = pairs

    # ---------------- oracle pairs: (q, member b, b's true smiles, q's true formula, delta) ----------
    counts_cache: dict[str, np.ndarray | None] = {}

    def counts_of(smi: str) -> np.ndarray | None:
        if smi not in counts_cache:
            counts_cache[smi] = _counts_of_smiles(smi)
        return counts_cache[smi]

    oracle_pairs: list[tuple[str, str, str, int, tuple[int, ...], str]] = []
    for b, mem in members.items():
        par = [(m, s) for m in mem for s in ans_smiles.get(m, []) if counts_of(s) is not None]
        if not par:
            continue
        p_counts = np.array([counts_of(s) for _, s in par], np.int64)
        for q in mem:
            tq = [(s, counts_of(s)) for s in ans_smiles.get(q, []) if counts_of(s) is not None]
            if not tq:
                continue
            t_counts = np.array([c for _, c in tq], np.int64)
            for ti, pi, d in match_deltas(t_counts, p_counts):
                bm, bsmi = par[pi]
                if bm == q:
                    continue
                # Condition B: a member that shares an answer key with q is no parent for q
                b_keys = truth_all.get(bm, set()) | {k for k in (_plain_ik14(bsmi),) if k}
                if b_keys & truth_all[q]:
                    continue
                tfk = int(rules.pack_keys(t_counts[ti].reshape(1, -1))[0])
                oracle_pairs.append((q, bm, bsmi, tfk, d, tq[ti][0]))

    log(f"[{ds}] dev={len(dev)} batches={len(members)} real_pairs="
        f"{ {m: len(v) for m, v in real_pairs.items()} } oracle_pairs={len(oracle_pairs)} ({time.time() - t0:.1f}s)")

    # ---------------- spectral links (query spectra on both sides) -------------------------------------
    trip_index: dict[tuple[str, str, tuple[int, ...]], int] = {}
    triples: list[tuple[int, int, float]] = []

    def add_triple(q: str, a: str, d: tuple[int, ...]) -> None:
        k = (q, a, d)
        if k not in trip_index:
            trip_index[k] = len(triples)
            triples.append((pos[q], pos[a], float(np.asarray(d, np.float64) @ rules.MASSES)))

    for mode in MODES:
        for q, a, _tfk, d in real_pairs[mode]:
            add_triple(q, a, d)
    for q, bm, _bsmi, _tfk, d, _qs in oracle_pairs:
        add_triple(q, bm, d)
    t1 = time.time()
    mc = member_modcos(flat, triples)
    link = {k: float(mc[i]) for k, i in trip_index.items()}
    log(f"[{ds}] {len(triples):,} member links scored in {time.time() - t1:.1f}s; "
        f">=0.55: {int((mc >= 0.55).sum()):,}, >=0.45: {int((mc >= 0.45).sum()):,}")

    # ---------------- generator runs ------------------------------------------------------------------
    real_tasks: dict[tuple[str, int, tuple[int, ...]], tuple] = {}
    for mode in MODES:
        for q, a, tfk, d in real_pairs[mode]:
            if link[(q, a, d)] < min(LINKS):
                continue
            psmi = anchors[mode][a]["smiles"]
            k = (psmi, tfk, d)
            if k not in real_tasks:
                real_tasks[k] = (psmi, tfk, d, d in vnp_deltas, d in mmp_deltas)
    oracle_tasks: dict[tuple[str, int, tuple[int, ...]], list] = {}
    target_info: dict[str, tuple[str | None, tuple[str, ...]]] = {}
    for q, bm, bsmi, tfk, d, qsmi in oracle_pairs:
        k = (bsmi, tfk, d)
        if k not in oracle_tasks:
            oracle_tasks[k] = [bsmi, tfk, d, d in vnp_deltas, d in mmp_deltas, {}]
        if q not in target_info:
            egs = {_eg_of_smiles(s) for s in ans_smiles[q]}
            target_info[q] = (egs, tuple(sorted(truth_all[q])))
        for eg in target_info[q][0]:
            if eg:
                oracle_tasks[k][5][(eg, q)] = (eg, target_info[q][1], q)

    cache_p = CACHE_DIR / f"{ds}_products.pkl"
    prod_cache: dict[str, dict] = {"real": {}, "oracle": {}}
    if cache_p.is_file():
        prod_cache = pickle.loads(cache_p.read_bytes())
    todo_real = [t for k, t in real_tasks.items() if k not in prod_cache["real"]]
    todo_oracle = [(*v[:5], list(v[5].values())) for k, v in oracle_tasks.items() if k not in prod_cache["oracle"]]
    log(f"[{ds}] generator tasks: realistic {len(real_tasks):,} ({len(todo_real):,} to run), "
        f"oracle {len(oracle_tasks):,} ({len(todo_oracle):,} to run)")
    t2 = time.time()
    if todo_real or todo_oracle:
        with ProcessPoolExecutor(max_workers=processes, mp_context=get_context("spawn"), initializer=_init_worker,
                                 initargs=(str(MMP_LIB_PATH),)) as ex:
            for i, (k, res) in enumerate(ex.map(task_realistic, todo_real, chunksize=8)):
                prod_cache["real"][k] = res
                if (i + 1) % 2000 == 0:
                    log(f"[{ds}]   realistic {i + 1:,}/{len(todo_real):,} ({time.time() - t2:.0f}s)")
            for i, (k, res) in enumerate(ex.map(task_oracle, todo_oracle, chunksize=8)):
                prod_cache["oracle"][k] = res
                if (i + 1) % 2000 == 0:
                    log(f"[{ds}]   oracle {i + 1:,}/{len(todo_oracle):,} ({time.time() - t2:.0f}s)")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = cache_p.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(prod_cache))
        os.replace(tmp, cache_p)
    gen_seconds = round(time.time() - t2, 1)

    # ---------------- static-parent visibility ---------------------------------------------------------
    sp: StaticParents = shared["static"]
    hidden: dict[str, np.ndarray] = {}
    for mode in MODES:
        codes, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet",
                             all_mols, shared["ref"])
        hidden[mode] = np.sort(codes)

    # known index keys per formula (for Condition A de-duplication)
    idx = shared["idx"]
    known_cache: dict[int, set[str]] = shared.setdefault("known_cache", {})

    def known_keys(tfk: int) -> set[str]:
        if tfk not in known_cache:
            a, b = idx.span(tfk)
            known_cache[tfk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()
        return known_cache[tfk]

    pools = load_pools(ds)

    # ---------------- per-query records ------------------------------------------------------------------
    rows: list[dict[str, Any]] = []
    rescue_rows: list[dict[str, Any]] = []
    for mode in MODES:
        pool_b = pools[mode]["B"] if pools else None
        pool_a = pools[mode]["A"] if pools else None
        by_q_real: dict[str, list[tuple[str, int, tuple[int, ...]]]] = defaultdict(list)
        for q, a, tfk, d in real_pairs[mode]:
            by_q_real[q].append((a, tfk, d))
        by_q_oracle: dict[str, list[tuple[str, str, int, tuple[int, ...]]]] = defaultdict(list)
        for q, bm, bsmi, tfk, d, _qs in oracle_pairs:
            by_q_oracle[q].append((bm, bsmi, tfk, d))
        for q in dev:
            qi = pos[q]
            rec: dict[str, Any] = {"dataset": ds, "mode": mode, "molecule_id": q, "batch": batch_of[q]}
            pool_has = None if pool_b is None else bool(truth_scored[q] & pool_b.get(q, set()))
            rec["pool_B_has_answer"] = pool_has
            # (b) oracle
            o = {"any": False, "vnp": False, "mmp": False, "static": False, "nonstatic": False,
                 "link55": False, "link55_nonstatic": False}
            for bm, bsmi, tfk, d in by_q_oracle.get(q, ()):
                hits = prod_cache["oracle"].get((bsmi, tfk, d), [])
                meth = {m for tag, m in hits if tag == q}
                if not meth:
                    continue
                o["any"] = True
                o["vnp"] |= "vnp" in meth
                o["mmp"] |= "mmp" in meth
                b_static = any(sp.visible(k, qi, hidden[mode]) for k in truth_all.get(bm, set()))
                o["static"] |= b_static
                o["nonstatic"] |= not b_static
                if link[(q, bm, d)] >= 0.55:
                    o["link55"] = True
                    o["link55_nonstatic"] |= not b_static
            for k, v in o.items():
                rec[f"oracle_{k}"] = v
            rec["oracle_disjoint"] = bool(o["any"] and pool_has is False)
            rec["oracle_nonstatic_disjoint"] = bool(o["nonstatic"] and pool_has is False)
            rec["oracle_link55_disjoint"] = bool(o["link55"] and pool_has is False)
            # (c), (d), (e)
            for rule in RULES:
                for thr in LINKS:
                    tag = f"{rule}_mc{int(round(thr * 100))}"
                    res = {"rescue": False, "vnp": False, "mmp": False, "nonstatic": False}
                    loadA: set[str] = set()
                    loadA_new: set[str] = set()
                    loadB: set[str] = set()
                    n_anchor_links = 0
                    for a, tfk, d in by_q_real.get(q, ()):
                        an = anchors[mode][a]
                        if not is_anchor(an, rule) or link[(q, a, d)] < thr:
                            continue
                        n_anchor_links += 1
                        prods = prod_cache["real"].get((an["smiles"], tfk, d))
                        if prods is None:
                            continue
                        keysA = {k for _s, k in prods["vnp"] + prods["mmp"] if k}
                        known = known_keys(tfk)
                        newA = keysA - known
                        loadA |= newA
                        if pool_a is not None:
                            loadA_new |= newA - pool_a.get(q, set())
                        # Condition B: exclude the anchor if its predicted structure has an answer key of q
                        if pred_keys(an) & truth_all[q]:
                            continue
                        known_b = known - truth_scored[q]
                        loadB |= keysA - known_b
                        for meth in ("vnp", "mmp"):
                            mk = {k for _s, k in prods[meth] if k}
                            if mk & truth_scored[q]:
                                res["rescue"] = True
                                res[meth] = True
                                a_static = sp.visible(an["key"], qi, hidden[mode])
                                if not a_static:
                                    res["nonstatic"] = True
                                rescue_rows.append({
                                    "dataset": ds, "mode": mode, "rule": rule, "link_min": thr, "molecule_id": q,
                                    "batch": batch_of[q], "anchor": a, "anchor_key": an["key"],
                                    "anchor_promoted": an["promoted"], "anchor_p1": round(an["p1"], 4),
                                    "anchor_correct": (bool(an["key"] in truth_all.get(a, set()))
                                                       if a in truth_all else None),
                                    "anchor_static_parent": a_static, "method": meth,
                                    "modcos": round(link[(q, a, d)], 4), "delta": list(d), "target_fkey": tfk,
                                    "pool_B_has_answer": pool_has,
                                })
                    rec[f"{tag}_rescue"] = res["rescue"]
                    rec[f"{tag}_vnp"] = res["vnp"]
                    rec[f"{tag}_mmp"] = res["mmp"]
                    rec[f"{tag}_nonstatic"] = res["nonstatic"]
                    rec[f"{tag}_disjoint"] = bool(res["rescue"] and pool_has is False)
                    rec[f"{tag}_loadA"] = len(loadA)
                    rec[f"{tag}_loadA_new_vs_pool"] = len(loadA_new) if pool_a is not None else None
                    rec[f"{tag}_loadB"] = len(loadB)
                    rec[f"{tag}_anchor_links"] = n_anchor_links
            rows.append(rec)

    # ---------------- (a) anchors per batch ---------------------------------------------------------------
    batches: dict[str, Any] = {}
    for b, mem in sorted(members.items()):
        brec: dict[str, Any] = {"members_folds_0_4": len(mem), "external_check_dropped": n_ext_dropped.get(b, 0)}
        for mode in MODES:
            for rule in RULES:
                anc = [m for m in mem if m in anchors[mode] and is_anchor(anchors[mode][m], rule)]
                correct = sum(1 for m in anc if anchors[mode][m]["key"] in truth_all.get(m, set()))
                brec[f"{mode}_{rule}_anchors"] = len(anc)
                brec[f"{mode}_{rule}_correct"] = correct
        batches[b] = brec

    out = {
        "dataset": ds,
        "molecules_folds_0_4": len(dev),
        "batches": batches,
        "anchor_inputs": anchor_meta,
        "pools_available": pools is not None,
        "n_real_pairs": {m: len(v) for m, v in real_pairs.items()},
        "n_oracle_pairs": len(oracle_pairs),
        "n_member_links": len(triples),
        "n_realistic_generator_tasks": len(real_tasks),
        "n_oracle_generator_tasks": len(oracle_tasks),
        "generator_seconds_this_run": gen_seconds,
        "seconds": round(time.time() - t0, 1),
    }
    return {"summary": out, "rows": rows, "rescues": rescue_rows}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _dist(v: list[int]) -> dict[str, float]:
    a = np.asarray(v, np.float64)
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": int(a.max()), "share_nonzero": round(float((a > 0).mean()), 4),
            "total": int(a.sum())}


def aggregate(rows: pd.DataFrame, per_ds: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sname, dss in SLICES.items():
        sub_s = rows[rows["dataset"].isin(dss)]
        out[sname] = {}
        for mode in MODES:
            sub = sub_s[sub_s["mode"] == mode]
            if sub.empty:
                continue
            pools_ok = all(per_ds[d]["summary"]["pools_available"] for d in dss if d in per_ds)
            r: dict[str, Any] = {"molecules": int(len(sub)), "pools_available_for_all": pools_ok}
            if pools_ok:
                r["pool_B_lacks_answer"] = int((sub["pool_B_has_answer"] == False).sum())  # noqa: E712
            for k in ("any", "vnp", "mmp", "static", "nonstatic", "link55", "link55_nonstatic", "disjoint",
                      "nonstatic_disjoint", "link55_disjoint"):
                r[f"b_oracle_{k}"] = int(sub[f"oracle_{k}"].astype(bool).sum())
            for rule in RULES:
                for thr in LINKS:
                    tag = f"{rule}_mc{int(round(thr * 100))}"
                    c = {
                        "c_rescue": int(sub[f"{tag}_rescue"].sum()),
                        "c_rescue_vnp": int(sub[f"{tag}_vnp"].sum()),
                        "c_rescue_mmp": int(sub[f"{tag}_mmp"].sum()),
                        "c_rescue_from_nonstatic_anchor": int(sub[f"{tag}_nonstatic"].sum()),
                        "c_rescue_also_in_oracle_b": int((sub[f"{tag}_rescue"] & sub["oracle_any"]).sum()),
                        "d_disjoint_from_reach_v2": int(sub[f"{tag}_disjoint"].sum()) if pools_ok else None,
                        "e_loadA_per_molecule": _dist(sub[f"{tag}_loadA"].astype(int).tolist()),
                        "e_loadB_per_molecule": _dist(sub[f"{tag}_loadB"].astype(int).tolist()),
                        "anchor_links_per_molecule": _dist(sub[f"{tag}_anchor_links"].astype(int).tolist()),
                    }
                    if pools_ok:
                        c["e_loadA_new_vs_pool_per_molecule"] = _dist(
                            sub[f"{tag}_loadA_new_vs_pool"].astype(int).tolist())
                    r[tag] = c
            out[sname][mode] = r
    return out


def anchors_table(per_ds: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds, res in per_ds.items():
        b = res["summary"]["batches"]
        t: dict[str, Any] = {"batches": len(b), "members_folds_0_4": sum(v["members_folds_0_4"] for v in b.values())}
        for mode in MODES:
            for rule in RULES:
                n = sum(v[f"{mode}_{rule}_anchors"] for v in b.values())
                c = sum(v[f"{mode}_{rule}_correct"] for v in b.values())
                per_batch = sorted(v[f"{mode}_{rule}_anchors"] for v in b.values())
                t[f"{mode}_{rule}"] = {"anchors": n, "place1_correct": c,
                                       "precision": round(c / n, 4) if n else None,
                                       "anchors_per_batch_min_median_max": [per_batch[0], float(np.median(per_batch)),
                                                                            per_batch[-1]] if per_batch else None}
        out[ds] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--datasets", nargs="*", default=list(DEV_DATASETS))
    ap.add_argument("--out-json", type=Path, default=HERE / "phase0_headroom.json")
    ap.add_argument("--rescues-csv", type=Path, default=HERE / "phase0_rescues.csv")
    args = ap.parse_args(argv)
    _no_casmi(args.datasets)
    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    from pipeline.formula_to_isomer import mmp_edit_gen as MEG
    from pipeline.formula_to_isomer import virtual_np_grounded as VNG
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank.reference import Reference

    cdir, molecules, base = load_cube_frames()
    mmp_lib = MEG.MMPLibrary.from_json(MMP_LIB_PATH)
    shared: dict[str, Any] = {"mmp_deltas": set(tuple(d) for d in mmp_lib.nonzero_deltas[:MMP_TOP_N_DELTAS])}
    ref = Reference()
    idx = Index()
    t0 = time.time()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Reference {ref.n:,} spectra; RefParentIndex {pidx.n_parents:,} parents ({time.time() - t0:.1f}s)", flush=True)
    shared.update({"ref": ref, "idx": idx, "static": StaticParents(ref, pidx)})

    per_ds: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    all_rescues: list[dict[str, Any]] = []
    for ds in args.datasets:
        res_p = CACHE_DIR / f"{ds}_result.pkl"
        if res_p.is_file():
            res = pickle.loads(res_p.read_bytes())
            print(f"[{ds}] loaded cached result", flush=True)
        else:
            res = run_dataset(ds, molecules, base, shared, args.processes, log=lambda s: print(s, flush=True))
            tmp = res_p.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(res))
            os.replace(tmp, res_p)
        per_ds[ds] = res
        all_rows.extend(res["rows"])
        all_rescues.extend(res["rescues"])

    rows = pd.DataFrame(all_rows)
    slices = aggregate(rows, per_ds)
    stop_slice, stop_mode, stop_rule, stop_thr = STOP_KEY
    tag = f"{stop_rule}_mc{int(round(stop_thr * 100))}"
    d_val = slices.get(stop_slice, {}).get(stop_mode, {}).get(tag, {}).get("d_disjoint_from_reach_v2")
    complete = set(args.datasets) >= set(NP_DATASETS)
    stop = None if (d_val is None or not complete) else bool(d_val < STOP_MIN_DISJOINT)

    pool_files = {}
    if POOL_DIR.is_dir():
        for p in sorted(POOL_DIR.glob("*_live.parquet")):
            pool_files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    manifest_p = POOL_DIR / "pools_manifest.json"
    record = {
        "experiment": "track2_batch_anchor_reach",
        "phase": 0,
        "idea": "Deep Research Idea #23: test-batch-anchored vnp1 + mmp_edit Mode B generation",
        "script": "pipeline/results/track2_batch_anchor_reach/phase0_headroom.py",
        "stop_rule": {
            "statement": "stop if (d) on np_0_4 in noref, anchor rule lib_or_p90, modified cosine >= 0.55, "
                         f"is under {STOP_MIN_DISJOINT} molecules",
            "slice": stop_slice, "mode": stop_mode, "anchor_rule": stop_rule, "link_min": stop_thr,
            "threshold": STOP_MIN_DISJOINT, "value": d_val, "stop": stop,
        },
        "definitions": {
            "anchor_rules": {"p90": f"library-off posterior of the first candidate >= {P1_MIN}",
                             "lib_or_p90": "first candidate library-promoted in the mode, or p90"},
            "anchor_structure": f"rank-1 row of the frozen {PROFILE} ranked table of the mode (label-free)",
            "spectral_link": "max modified cosine over adduct-compatible pairs of the two molecules' query spectra, "
                             "shifted by the formula difference's mass, min matched peaks 2 (shrinkage as shipped)",
            "generators": {"vnp1": "virtual_np_grounded.REACTIONS_BY_DELTA / apply_reaction_to_mol",
                           "mmp_edit_mode_b": f"mmp_edit_gen.apply_mmp_transforms_to_mol, top {MMP_TOP_N_DELTAS} "
                                              f"nonzero mined deltas, max {MMP_MAX_PRODUCTS} products per parent"},
            "query_target_formulas": "top-2 formulas by formula_rank in the dev04 cube (as the shipped stage)",
            "condition_B": "query's answer keys (metric + plain IK14) exempt from the index de-duplication; anchors "
                           "whose predicted structure has one of them excluded for that query",
            "static_parent": "the structure is a RefParentIndex parent with a reference spectrum the mode leaves "
                             "visible to the query (any adduct)",
            "batches": "batch_delta_net._dev_batch_ids over all cube molecules of the dataset; fold "
                       "external_check members then dropped",
            "rescue_key": "the judge's answer keys (catalog metric_key, J._load_truth_keys)",
        },
        "inputs": {
            "dev04_cube": str(cdir),
            "frozen_baseline_profile": PROFILE,
            "frozen_baseline_manifest_sha256": sha256(FROZEN_BASELINES / PROFILE / "manifest.json"),
            "mmp_library": str(MMP_LIB_PATH), "mmp_library_sha256": sha256(MMP_LIB_PATH),
            "reach_v2_pools": {
                "status": "PROVISIONAL: rebuilt Reach v2 Stage-1 pools of worktree exp-w5-reach-v3-placement, "
                          "composition 'live' (base wide + glyco_live + mmp_live), not yet installed on main; "
                          "read only. Re-check (d) against the installed copy.",
                "dir": str(POOL_DIR),
                "manifest_sha256": sha256(manifest_p) if manifest_p.is_file() else None,
                "files": pool_files,
            },
            "casmi_files_read": 0,
        },
        "anchors": anchors_table(per_ds),
        "per_dataset": {ds: res["summary"] for ds, res in per_ds.items()},
        "slices": slices,
        "seconds": round(time.time() - t_all, 1),
    }
    args.out_json.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    if all_rescues:
        pd.DataFrame(all_rescues).to_csv(args.rescues_csv, index=False)
    print(json.dumps(record["stop_rule"], indent=2))
    for sname in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4"):
        for mode in MODES:
            r = slices.get(sname, {}).get(mode)
            if not r:
                continue
            c = r["lib_or_p90_mc55"]
            print(f"{sname:14s} {mode:6s} n={r['molecules']:5d} oracle={r['b_oracle_any']:4d} "
                  f"(nonstatic {r['b_oracle_nonstatic']}, disjoint {r['b_oracle_disjoint']}) "
                  f"c={c['c_rescue']:3d} d={c['d_disjoint_from_reach_v2']} loadA={c['e_loadA_per_molecule']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
