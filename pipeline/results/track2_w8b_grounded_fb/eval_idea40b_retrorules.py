"""Idea #40b Stage-1 Kill-Test: Grounded Diameter-6 RetroRules (rr02-rp2-hs, CC-BY-4.0, zero NIST)
applied strictly to `modcos >= 0.50` `RefParentIndex` parents (1-step matching exact `ΔF_query`).

0-CU CPU-only Stage-1 kill-test (<= 5 cores, nice -n 10, OMP_NUM_THREADS=1 inside MP workers,
zero CASMI reads, strict hide_noref/hide_twins + Condition B del_map).

Provenance pinned in `PROVENANCE_RETRORULES.json` (brsynth/RRParser 2.7.4 @ 617cdf90...,
Zenodo 5828017, CC-BY-4.0, SHA-256 4e4ed15c6980e4a24f7c908d8b0284df47b4d060a1445b93bbf225ddabe732ec).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

# Reuse stratified parent finder from eval_idea40a
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_idea40a_stratified_quota import find_grounded_parents_stratified

RES_DIR = Path(__file__).resolve().parent
RR_CSV = OUT / "track2_w8b_grounded_fb" / "retrorules" / "retrorules_rr02_rp2_hs" / "retrorules_rr02_rp2_flat_all.csv"
CACHE_LIVE = INPUTS / "track2_reach_v2" / "score_cache"
ORACLE_DIAG = ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "oracle_18_diagnosis.json"

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
MODES: tuple[str, ...] = ("noref", "twins")
MAX_WORKERS = 2
MIN_MODCOS = 0.50
MAX_DELTAS = 300
MAX_RULES_PER_DELTA = 60
MAX_MOL_SEC = 2.0
MAX_VIRT_PER_MOL = 96

Z_TO_IDX = {6: 0, 1: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}
ATOM_RE = re.compile(r"\[#(\d+)[^\]]*\]")
MAP_RE = re.compile(r":(\d+)\]")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _count_smarts_atoms(smarts: str) -> tuple[int, ...] | None:
    v = [0] * 10
    for z_s in ATOM_RE.findall(smarts):
        idx = Z_TO_IDX.get(int(z_s))
        if idx is None:
            return None
        v[idx] += 1
    return tuple(v)


def load_diameter6_retrorules(
    csv_path: Path,
    *,
    max_abs_dm: float = 200.0,
    max_deltas: int = MAX_DELTAS,
    max_rules_per_delta: int = MAX_RULES_PER_DELTA,
) -> tuple[dict[tuple[int, ...], list[tuple[str, str, float]]], dict[str, Any]]:
    """Parse diameter-6 single-reactant RetroRules indexed by exact ΔFormula."""
    t0 = time.time()
    by_delta_raw: dict[tuple[int, ...], list[tuple[float, str, str]]] = defaultdict(list)
    seen_smarts: set[tuple[tuple[int, ...], str]] = set()
    n_total_d6 = 0
    n_parsed = 0

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("Diameter") != "6":
                continue
            n_total_d6 += 1
            rule_s = r.get("Rule", "")
            if ">>" not in rule_s:
                continue
            lhs, rhs = rule_s.split(">>", 1)
            if "." in lhs:
                continue
            lhs_s = lhs[1:-1] if (lhs.startswith("(") and lhs.endswith(")")) else lhs
            rhs_s = rhs[1:-1] if (rhs.startswith("(") and rhs.endswith(")")) else rhs
            comps = rhs_s.split(".")
            best_c = max(comps, key=lambda c: len(MAP_RE.findall(c)))
            if not MAP_RE.findall(best_c):
                continue
            c_in = _count_smarts_atoms(lhs_s)
            c_out = _count_smarts_atoms(best_c)
            if c_in is None or c_out is None:
                continue
            delta = tuple(c_out[i] - c_in[i] for i in range(10))
            dm = float(np.asarray(delta, dtype=np.float64) @ frules.MASSES)
            if abs(dm) > max_abs_dm:
                continue
            # Rewrite 1-to-1 main product reaction SMARTS so RDKit outputs main product directly
            rxn_smarts = f"({lhs_s})>>({best_c})"
            sig = (delta, rxn_smarts)
            if sig in seen_smarts:
                continue
            seen_smarts.add(sig)
            sc = float(r.get("Score normalized") or 0.0)
            by_delta_raw[delta].append((sc, str(r["Rule ID"]), rxn_smarts))
            n_parsed += 1

    # Keep top `max_deltas` deltas by rule count (plus all VNG UNIQUE_DELTAS if present)
    vng_dset = set(VNG.UNIQUE_DELTAS)
    delta_order = sorted(by_delta_raw.keys(), key=lambda d: (-(d in vng_dset), -len(by_delta_raw[d]), d))
    kept_deltas = delta_order[:max_deltas]
    rules_by_delta: dict[tuple[int, ...], list[tuple[str, str, float]]] = {}
    n_kept_rules = 0
    for d in kept_deltas:
        rows = sorted(by_delta_raw[d], key=lambda x: (-x[0], x[1]))[:max_rules_per_delta]
        rules_by_delta[d] = [(rid, sm, sc) for sc, rid, sm in rows]
        n_kept_rules += len(rows)

    stats = {
        "n_total_d6_rows": n_total_d6,
        "n_parsed_unique_1to1": n_parsed,
        "n_unique_deltas_all": len(by_delta_raw),
        "n_kept_deltas": len(rules_by_delta),
        "n_kept_rules": n_kept_rules,
        "seconds": round(time.time() - t0, 2),
    }
    return rules_by_delta, stats


_W_RULES: dict[tuple[int, ...], list[tuple[str, str, float]]] | None = None
_W_COMPILED: dict[str, Any] = {}


def _init_rr_worker(rules_by_delta: dict[tuple[int, ...], list[tuple[str, str, float]]]) -> None:
    mp_worker_initializer(1)
    RDLogger.DisableLog("rdApp.*")
    global _W_RULES, _W_COMPILED
    _W_RULES = rules_by_delta
    _W_COMPILED = {}


def _get_compiled_rr(rid: str, smarts: str):
    c = _W_COMPILED.get(rid)
    if c is None:
        try:
            rxn = AllChem.ReactionFromSmarts(smarts)
            rxn.Initialize()
            c = rxn
        except Exception:
            c = False
        _W_COMPILED[rid] = c
    return None if c is False else c


def _rr_mol_worker(task: tuple) -> tuple[str, list[dict[str, Any]], bool]:
    assert _W_RULES is not None
    mid, parents, known_keys_by_fkey, deleted_keys, max_virt = task
    if not parents:
        return mid, [], False
    t0 = time.time()
    timed_out = False
    agg: dict[str, dict[str, Any]] = {}
    pmol_h_cache: dict[str, Any] = {}
    counts_cache: dict[int, np.ndarray] = {}

    for p in parents:
        if time.time() - t0 > MAX_MOL_SEC:
            timed_out = True
            break
        tfk = int(p["target_fkey"])
        delta = tuple(p["delta"])
        rlist = _W_RULES.get(delta, ())
        if not rlist:
            continue
        psmi = p["parent_smiles"]
        if psmi not in pmol_h_cache:
            pm = VNG._prepare_parent_mol(psmi)
            pmol_h_cache[psmi] = Chem.AddHs(pm) if pm is not None else None
        pmol_h = pmol_h_cache[psmi]
        if pmol_h is None:
            continue
        if tfk not in counts_cache:
            counts_cache[tfk] = frules.unpack_keys([tfk])[0]
        t_counts = counts_cache[tfk]
        known_set = known_keys_by_fkey.get(tfk, set())

        for rid, smarts, rscore in rlist:
            if time.time() - t0 > MAX_MOL_SEC:
                timed_out = True
                break
            rxn = _get_compiled_rr(rid, smarts)
            if rxn is None:
                continue
            try:
                raw_prods = rxn.RunReactants((pmol_h,), maxProducts=12)
            except Exception:
                continue
            if not raw_prods:
                continue
            for tup in raw_prods:
                if not tup or tup[0] is None:
                    continue
                try:
                    prod = Chem.RemoveHs(tup[0])
                    Chem.SanitizeMol(prod)
                except Exception:
                    continue
                if len(Chem.GetMolFrags(prod)) != 1:
                    continue
                counts = VNG._mol_neutral_counts(prod)
                if counts is None or not np.array_equal(counts, t_counts):
                    continue
                if not VNG._is_simulable_mol(prod):
                    continue
                Chem.RemoveStereochemistry(prod)
                try:
                    smi = Chem.MolToSmiles(prod, canonical=True)
                except Exception:
                    continue
                if not smi or "." in smi or ";" in smi:
                    continue
                key = structures.competition_key(smi)
                if not key:
                    continue
                if key in known_set and key not in deleted_keys:
                    continue
                prev = agg.get(key)
                if prev is None:
                    agg[key] = {
                        "key": key,
                        "smiles": smi,
                        "formula_key": tfk,
                        "max_parent_modcos": float(p["modcos"]),
                        "best_rule": rid,
                        "best_rule_score": float(rscore),
                        "n_routes": 1,
                        "source": "retrorules_d6",
                    }
                else:
                    prev["n_routes"] += 1
                    if float(p["modcos"]) > prev["max_parent_modcos"]:
                        prev["max_parent_modcos"] = float(p["modcos"])
                        prev["best_rule"] = rid
                        prev["best_rule_score"] = float(rscore)

    out = sorted(agg.values(), key=lambda r: (-r["max_parent_modcos"], -r["n_routes"], -r["best_rule_score"], r["key"]))[:max_virt]
    return mid, out, timed_out


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rules_by_delta, rstats = load_diameter6_retrorules(RR_CSV)
    _log(f"Loaded RetroRules d=6: {rstats}")
    rr_deltas = tuple(rules_by_delta.keys())

    oracle_diag = json.loads(ORACLE_DIAG.read_text(encoding="utf-8"))
    not_gen_by_ds = {
        ds: {m["molecule_id"] for m in info["molecules"]}
        for ds, info in oracle_diag["datasets"].items()
    }

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(NP_DATASETS, base=base)
    mol_fold = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    _log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,})")

    report: dict[str, Any] = {
        "idea": "#40b Grounded Diameter-6 RetroRules (rr02-rp2-hs, CC-BY-4.0) on modcos>=0.50 RefParentIndex parents",
        "provenance_file": "pipeline/results/track2_w8b_grounded_fb/PROVENANCE_RETRORULES.json",
        "rule_stats": rstats,
        "params": {
            "min_modcos": MIN_MODCOS,
            "max_parents_per_delta": 3,
            "max_parents_total": 32,
            "max_deltas": MAX_DELTAS,
            "max_rules_per_delta": MAX_RULES_PER_DELTA,
            "max_mol_sec": MAX_MOL_SEC,
            "max_virt_per_mol": MAX_VIRT_PER_MOL,
        },
        "datasets": {},
    }

    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=ctx_mp, initializer=_init_rr_worker, initargs=(rules_by_delta,)) as pool:
        for ds in NP_DATASETS:
            CBS.enforce_casmi_lock(dataset=ds)
            known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
            mols = [m for m in known["mols"] if mol_fold.get(m, "") in {"0", "1", "2", "3", "4"}]
            spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            flat_spec = VNS.load_flat_spectra(spectra_path, mols)
            del_map = {m: truth.get(m, set()) for m in mols}

            live_sc_df = pq.read_table(CACHE_LIVE / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas()
            cached_pairs = set(zip(live_sc_df["molecule_id"].astype(str), live_sc_df["key"].astype(str)))

            # Preload known keys per formula_key for all top_formulas in ds
            all_fks = {int(fk) for m in mols for fk in known["top_formulas"].get(m, ())}
            known_keys_by_fkey: dict[int, set[str]] = {}
            for fk in all_fks:
                sp = idx.span(fk)
                if sp[1] > sp[0]:
                    tbl = idx.rows(sp)
                    known_keys_by_fkey[fk] = {str(k) for k in tbl["key"].to_pylist()} if tbl is not None else set()
                else:
                    known_keys_by_fkey[fk] = set()

            ds_res: dict[str, Any] = {"n_dev04": len(mols), "modes": {}}
            for mode in MODES:
                hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
                hidden, _ = read_hide(hide_p, mols, ref)

                wide = json.loads((CACHE_LIVE / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
                glyco = json.loads((CACHE_LIVE / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
                mmp = json.loads((CACHE_LIVE / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
                live_mB = DRS.merge_reach_v2_sources(mols, wide["mB"], glyco_by_mol=glyco["mB"], mmp_by_mol=mmp["mB"])
                live_keys_B = {m: {str(r["key"]) for r in live_mB.get(m, [])} for m in mols}
                live_hits_B = {m for m in mols if bool(live_keys_B[m] & del_map[m])}

                parents_B, pstats = find_grounded_parents_stratified(
                    mols, known["top_formulas"], flat_spec, ref, pidx,
                    hidden=hidden, excluded_parent_keys_by_mol=del_map,
                    deltas=rr_deltas, max_parents_per_delta=3, max_parents_total=32,
                    min_modcos=MIN_MODCOS,
                )

                tasks = []
                for m in mols:
                    plist = parents_B.get(m, [])
                    fks_m = {int(p["target_fkey"]) for p in plist}
                    kk_m = {fk: known_keys_by_fkey.get(fk, set()) for fk in fks_m}
                    tasks.append((m, plist, kk_m, del_map[m], MAX_VIRT_PER_MOL))

                t_gen = time.time()
                rr_B: dict[str, list[dict[str, Any]]] = {}
                n_timeouts = 0
                for mid, cands, to in pool.map(_rr_mol_worker, tasks, chunksize=8):
                    rr_B[mid] = cands
                    if to:
                        n_timeouts += 1

                disjoint_hits = []
                not_gen_rescued = []
                total_net_new = 0
                uncached_pairs = set()
                for m in mols:
                    lk = live_keys_B[m]
                    tkeys = del_map[m]
                    nn = [c for c in rr_B.get(m, []) if str(c["key"]) not in lk]
                    total_net_new += len(nn)
                    for c in nn:
                        if (m, str(c["key"])) not in cached_pairs:
                            uncached_pairs.add((m, str(c["key"])))
                    if m not in live_hits_B:
                        hc = [c for c in nn if str(c["key"]) in tkeys]
                        if hc:
                            disjoint_hits.append({
                                "molecule_id": m,
                                "key": hc[0]["key"],
                                "best_rule": hc[0]["best_rule"],
                                "max_parent_modcos": hc[0]["max_parent_modcos"],
                                "n_net_new_for_mol": len(nn),
                                "in_not_generated_list": m in not_gen_by_ds.get(ds, set()),
                            })
                            if m in not_gen_by_ds.get(ds, set()):
                                not_gen_rescued.append(m)

                ds_res["modes"][mode] = {
                    "live_hits_B": len(live_hits_B),
                    "disjoint_raw_hits": len(disjoint_hits),
                    "not_gen_rescued_count": len(not_gen_rescued),
                    "not_gen_rescued_ids": sorted(not_gen_rescued),
                    "total_net_new_cands": int(total_net_new),
                    "mean_net_new_per_mol": round(total_net_new / max(len(mols), 1), 2),
                    "uncached_stage2_pairs_raw": int(len(uncached_pairs)),
                    "n_mol_timeouts": int(n_timeouts),
                    "gen_seconds": round(time.time() - t_gen, 2),
                    "net25_ceiling_rank4": round(0.25 * 0.25 * len(disjoint_hits) / len(mols), 6),
                    "disjoint_hit_details": disjoint_hits[:25],
                    "parent_stats": pstats,
                }
                _log(
                    f"  [RR-d6 | {ds} {mode}] live_hits={len(live_hits_B)} | "
                    f"+disjoint_raw={len(disjoint_hits)} (not_gen={len(not_gen_rescued)}: {sorted(not_gen_rescued)}) | "
                    f"net_new={total_net_new:,} ({total_net_new/len(mols):.1f}/mol, uncached={len(uncached_pairs):,}) | "
                    f"timeouts={n_timeouts} ({time.time() - t_gen:.1f}s)"
                )
            report["datasets"][ds] = ds_res

    out_p = RES_DIR / "idea40b_retrorules_killtest.json"
    DC._atomic_write_json(out_p, report)
    _log(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
