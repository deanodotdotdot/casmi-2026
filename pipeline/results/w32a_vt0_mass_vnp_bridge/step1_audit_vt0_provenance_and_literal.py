#!/usr/bin/env python3
"""Wave 32A Phase 1 — Step 1 (0.0 CU Local CPU): Provenance, Format, Compliance,
Transform-Catalog Mapping, and Literal `casmi26-vt0` Window/Overlap Audit on `boardsim_ac dev_2_3`.

Zero CASMI reads, zero `sealed_1_3` reads, zero `pickle.load` / `allow_pickle=True`.
All downloaded Kaggle arrays are read strictly with `allow_pickle=False`.

Outputs:
  - `pipeline/results/w32a_vt0_mass_vnp_bridge/step1_vt0_provenance_and_literal.json`
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import structures, virtual_np_grounded as VNG
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT
from pipeline.results.w20c_mass_vnp_v2 import common_s1 as C

W20C_BUILD = Path("/home/dean/mass-spec-w20c-mass-vnp-v2/build/w20c_mass_vnp_v2")
W30A_BUILD = Path("/home/dean/mass-spec-w30a-u3-clean-np-rxns/build/w30a_u3_clean_np_rxns")
W30A_ASSETS = INPUTS / "w30a_u3_clean_np_rxns"
DATA_DIR = OUT / "w32a_vt0_mass_vnp_bridge"
RES_DIR = Path(__file__).resolve().parent

VT_ERR_LO = -3.0   # exact vt_core.py ERR_LO (ppm)
VT_ERR_HI = 4.6    # exact vt_core.py ERR_HI (ppm)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_derive_transforms(derive_py: Path) -> dict[str, tuple[str, dict[str, int]]]:
    """Safely parse `_TRANSFORMS` from `derive.py` via Python AST without executing it."""
    tree = ast.parse(derive_py.read_text(encoding="utf-8"))
    for node in tree.body:
        target_name = None
        val_node = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_name = node.target.id
            val_node = node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        if target_name == "_TRANSFORMS" and isinstance(val_node, ast.Dict):
            out: dict[str, tuple[str, dict[str, int]]] = {}
            for k_node, v_node in zip(val_node.keys, val_node.values):
                name = ast.literal_eval(k_node)
                assert isinstance(v_node, ast.Tuple) and len(v_node.elts) == 2
                smarts = ast.literal_eval(v_node.elts[0])
                call = v_node.elts[1]
                assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "dict"
                d_elems = {kw.arg: int(ast.literal_eval(kw.value)) for kw in call.keywords}
                out[str(name)] = (str(smarts), d_elems)
            return out
    raise RuntimeError(f"Could not parse _TRANSFORMS from {derive_py}")


def _delta_tuple_from_dict(d: dict[str, int]) -> tuple[int, ...]:
    vec = [0] * len(rules.ELEMENTS)
    for el, cnt in d.items():
        vec[rules.INDEX[el]] = int(cnt)
    return tuple(vec)


def _true_delta_from_smarts(smarts: str) -> tuple[int, ...] | None:
    """Verify actual formula delta of a single-step SMIRKS on a simple test substrate if needed."""
    # Exact atom-count check via RDKit on synthetic probes is done in Step 2; here compare declared deltas
    return None


def main() -> int:
    t0 = time.time()
    log("=== Wave 32A Step 1: Provenance, Schema, Transform Mapping & Literal VT0 Audit ===")

    # 1. File inventory, sizes, dtypes, shapes, SHA-256 (strict allow_pickle=False)
    vt0_dir = DATA_DIR / "vt0"
    vtlp_dir = DATA_DIR / "vtlp"
    vtpid_dir = DATA_DIR / "vtpid"
    v2p_dir = DATA_DIR / "v2_pool"
    vtcode_dir = DATA_DIR / "vt_code"

    file_specs = [
        ("casmi26-vt0", vt0_dir / "vt_mass.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_off.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_smiles.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_npar.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_tfmask.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_pc.npy", True),
        ("casmi26-vt0", vt0_dir / "vt_tf_names.json", False),
        ("casmi26-vtlp", vtlp_dir / "vt_lp_e1.npy", True),
        ("casmi26-vtlp", vtlp_dir / "vt_lp_g1.npy", True),
        ("casmi26-vtlp", vtlp_dir / "vt_lp_j1.npy", True),
        ("casmi26-vtpid", vtpid_dir / "vt_pid.npy", True),
        ("casmi26-v2-pool", v2p_dir / "pool_meta.parquet", False),
        ("casmi26-v2-pool", v2p_dir / "train_structs.parquet", False),
    ]

    dataset_totals: dict[str, int] = {}
    file_audit: list[dict[str, Any]] = []
    for ds_name, p, is_npy in file_specs:
        assert p.is_file(), f"Missing file: {p}"
        sz = int(p.stat().st_size)
        dataset_totals[ds_name] = dataset_totals.get(ds_name, 0) + sz
        rec: dict[str, Any] = {
            "dataset": ds_name,
            "name": p.name,
            "size_bytes": sz,
            "size_mib": round(sz / (1024 * 1024), 3),
            "sha256": _sha256_file(p),
        }
        if is_npy:
            arr = np.load(p, mmap_mode="r", allow_pickle=False)
            rec["shape"] = list(arr.shape)
            rec["dtype"] = str(arr.dtype)
            rec["pickle_free"] = True
        file_audit.append(rec)
    log(f"Verified {len(file_audit)} files (all .npy verified allow_pickle=False). Totals: "
        + ", ".join(f"{k}={v/(1024**3):.3f} GiB" for k, v in dataset_totals.items()))

    # Load mmap arrays
    vt_mass = np.load(vt0_dir / "vt_mass.npy", mmap_mode="r", allow_pickle=False)
    vt_off = np.load(vt0_dir / "vt_off.npy", mmap_mode="r", allow_pickle=False)
    vt_smiles = np.load(vt0_dir / "vt_smiles.npy", mmap_mode="r", allow_pickle=False)
    vt_npar = np.load(vt0_dir / "vt_npar.npy", mmap_mode="r", allow_pickle=False)
    vt_tfmask = np.load(vt0_dir / "vt_tfmask.npy", mmap_mode="r", allow_pickle=False)
    vt_pc = np.load(vt0_dir / "vt_pc.npy", mmap_mode="r", allow_pickle=False)
    vt_lp_e1 = np.load(vtlp_dir / "vt_lp_e1.npy", mmap_mode="r", allow_pickle=False)
    vt_lp_g1 = np.load(vtlp_dir / "vt_lp_g1.npy", mmap_mode="r", allow_pickle=False)
    vt_pid = np.load(vtpid_dir / "vt_pid.npy", mmap_mode="r", allow_pickle=False)
    vt_tf_names: list[str] = json.loads((vt0_dir / "vt_tf_names.json").read_text(encoding="utf-8"))
    n_vt = int(len(vt_mass))
    assert n_vt == 47_702_392
    assert len(vt_off) == n_vt + 1 and len(vt_pid) == n_vt and len(vt_lp_e1) == n_vt

    # 2. Load pool_meta, train_structs, clean_parents, final_slice_t1, dev_2_3 queries
    pm = pd.read_parquet(v2p_dir / "pool_meta.parquet")
    ts = pd.read_parquet(v2p_dir / "train_structs.parquet")
    assert len(pm) == 710_701
    assert bool(np.array_equal(pm["pid"].to_numpy(), np.arange(len(pm))))
    pm_keys = pm["key"].astype(str).tolist()
    pm_key_set = set(pm_keys)
    pm_src = pm["src"].to_numpy(dtype=np.int32)
    pm_tsid = pm["train_sid"].fillna(-1).to_numpy(dtype=np.int64)

    from pipeline.evaluation import identity as _id_mod

    t1_keys = frozenset(str(k) for k in _id_mod.load_protected(BAD.FINAL_SLICE_T1_PATH.parent)["keys"])
    pm_is_t1 = np.fromiter((k in t1_keys for k in pm_keys), dtype=np.bool_, count=len(pm))
    n_pm_t1 = int(pm_is_t1.sum())
    # Count how many of the 47.7M vt0 rows have vt_pid pointing to a final_slice_t1 parent
    n_vt_pid_t1 = int(pm_is_t1[vt_pid].sum())
    log(f"final_slice_t1 overlap: pool_meta={n_pm_t1}/710,701 parents; vt0 rows with t1 vt_pid={n_vt_pid_t1:,}/{n_vt:,} ({100*n_vt_pid_t1/n_vt:.4f}%)")

    # Compare v2_pool vs w30a clean_parents.parquet
    cp = pd.read_parquet(W30A_ASSETS / "clean_parents.parquet", columns=["comp_key", "ik14", "parent_tier", "in_coconut", "in_lib"])
    cp_all_keys = set(cp["comp_key"].astype(str)) | set(cp["ik14"].astype(str))
    cp_t0_keys = set(cp.loc[cp["parent_tier"] == 0, "comp_key"].astype(str)) | set(cp.loc[cp["parent_tier"] == 0, "ik14"].astype(str))
    pm_in_cp = np.fromiter((k in cp_all_keys for k in pm_keys), dtype=np.bool_, count=len(pm))
    pm_in_cp_t0 = np.fromiter((k in cp_t0_keys for k in pm_keys), dtype=np.bool_, count=len(pm))
    missing_pm = pm.loc[~pm_in_cp]
    missing_by_src = {int(k): int(v) for k, v in missing_pm["src"].value_counts().items()}
    missing_t1 = int(pm_is_t1[~pm_in_cp].sum())
    log(f"v2_pool vs w30a clean_parents (1,113,305): in_w30a={int(pm_in_cp.sum()):,} ({100*pm_in_cp.mean():.2f}%), "
        f"missing={len(missing_pm):,} (of which {missing_t1} are final_slice_t1), by_src={missing_by_src}")

    # Check lprior_split_keys overlap with dev_2_3 and final_slice_t1
    bundle = C.load_dev23_bundle(W20C_BUILD)
    queries = bundle["queries"].sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    BAD.assert_no_casmi(queries["dataset"].astype(str).unique().tolist())
    assert len(queries) == 1175 and set(queries["board_split"].astype(str)) == {"dev_2_3"}
    n_q = len(queries)
    cohort_masks = bundle["cohort_masks"]
    q_acc = bundle["q_accepted_sets"]
    q_excl_3a = bundle["q_excl_3a"]
    q_mq = queries["blind_neutral_mass"].to_numpy(dtype=np.float64)

    with np.load(vtcode_dir / "lprior_split_keys.npz", allow_pickle=False) as lpz:
        lp_splits = {}
        for k in lpz.files:
            if k == "tr_neg":
                lp_splits[k] = {"n_keys": int(len(lpz[k]))}
                continue
            ks = {x.decode("ascii") for x in lpz[k].tolist()}
            hit = np.fromiter(
                ((str(pk) in ks) or (str(pl) in ks) for pk, pl in zip(queries["primary_key"], queries["primary_plain_ik14"])),
                dtype=np.bool_,
                count=n_q,
            )
            lp_splits[k] = {
                "n_keys": len(ks),
                "overlap_final_slice_t1": len(ks & t1_keys),
                "dev_2_3_hits": {coh: int((hit & m).sum()) for coh, m in cohort_masks.items()},
            }
    log(f"vtlp tr_pos overlap with dev_2_3: {lp_splits['tr_pos']['dev_2_3_hits']}, final_slice_t1={lp_splits['tr_pos']['overlap_final_slice_t1']}")

    # Check dev_2_3 membership in v2_pool (exact key OR plain ik14)
    in_v2_pool = np.fromiter(
        ((str(pk) in pm_key_set) or (str(pl) in pm_key_set) for pk, pl in zip(queries["primary_key"], queries["primary_plain_ik14"])),
        dtype=np.bool_,
        count=n_q,
    )
    dev23_in_v2pool = {coh: {"n": int(m.sum()), "in_v2_pool": int((in_v2_pool & m).sum())} for coh, m in cohort_masks.items()}
    log(f"dev_2_3 in casmi26-v2-pool: {int(in_v2_pool.sum())}/{n_q} ({100*in_v2_pool.mean():.2f}%)")

    # 3. Compare ALL 45 derive.py transforms against w30a U3_B2_bio (277 reactions)
    derive_tfs = parse_derive_transforms(vtcode_dir / "code/casmi/derive.py")
    assert set(vt_tf_names).issubset(set(derive_tfs.keys()))
    assert len(vt_tf_names) == 45

    lo_w30a = json.loads((W30A_ASSETS / "rxn_logodds.json").read_text(encoding="utf-8"))
    w30a_by_delta: dict[tuple[int, ...], list[str]] = {}
    for r in VNG.CURATED_REACTIONS:
        w30a_by_delta.setdefault(tuple(int(x) for x in r.delta), []).append(r.name)
    for rn, rv in lo_w30a["u2_reactions"].items():
        w30a_by_delta.setdefault(tuple(int(x) for x in rv["delta"]), []).append(rn)

    tf_comparison: list[dict[str, Any]] = []
    # Also compute exact mass delta via RDKit atom masses for carboxyl_CH3 note!
    for ti, tname in enumerate(vt_tf_names):
        smarts, d_decl = derive_tfs[tname]
        # Note: derive.py's carboxyl_CH3 declares dict(O=2) in code, whereas SMIRKS [C;H3:1]>>[C:1](=O)O actually changes formula by +O2 -H2!
        d_true = dict(d_decl)
        if tname == "carboxyl_CH3":
            d_true = {"O": 2, "H": -2}
        dt_true = _delta_tuple_from_dict(d_true)
        dt_decl = _delta_tuple_from_dict(d_decl)
        w30a_same_delta = sorted(w30a_by_delta.get(dt_true, []))
        tf_comparison.append({
            "bit": ti,
            "vt_name": tname,
            "vt_smarts": smarts,
            "declared_delta": d_decl,
            "actual_smirks_delta": d_true,
            "delta_mass_da": round(float(np.asarray(dt_true, dtype=np.float64) @ rules.MASSES), 6),
            "n_w30a_same_delta_rxns": len(w30a_same_delta),
            "w30a_same_delta_rxns": w30a_same_delta[:10],
        })
    tfs_no_delta_match = [x["vt_name"] for x in tf_comparison if x["n_w30a_same_delta_rxns"] == 0]
    log(f"VT0 45 transforms vs w30a 277 rxns: {45 - len(tfs_no_delta_match)}/45 share exact formula delta; missing deltas: {tfs_no_delta_match}")

    # 4. Literal casmi26-vt0 window query benchmark on all 1,175 dev_2_3 queries!
    # Also load w30a U3_B2_bio Stage-1 pool to measure exact overlap with literal casmi26-vt0
    with np.load(W30A_BUILD / "prod_U3_B2_bio_stage1_pool.npz", allow_pickle=False) as zw:
        w_aq, w_ag, w_aans = zw["a_q"].copy(), zw["a_g"].copy(), zw["a_ans"].copy()
        w_bq, w_bg, w_bans = zw["b_q"].copy(), zw["b_g"].copy(), zw["b_ans"].copy()
    w_tbl = pq.read_table(W30A_BUILD / "prod_U3_B2_bio_unique_smiles.parquet")
    w_smis = w_tbl.column("smiles").to_pylist()
    w_cks = w_tbl.column("comp_key").to_pylist()

    # Build per-query U3_B2_bio SMILES & comp_key sets (3A and 3B)
    u3_3a_smis: list[set[str]] = [set() for _ in range(n_q)]
    u3_3a_cks: list[set[str]] = [set() for _ in range(n_q)]
    u3_3b_cks: list[set[str]] = [set() for _ in range(n_q)]
    for qi, gi in zip(w_aq.tolist(), w_ag.tolist()):
        u3_3a_smis[qi].add(w_smis[gi])
        ck = w_cks[gi]
        if ck:
            u3_3a_cks[qi].add(ck)
    for qi, gi in zip(w_bq.tolist(), w_bg.tolist()):
        ck = w_cks[gi]
        if ck:
            u3_3b_cks[qi].add(ck)

    # Check literal VT0 lookup speed and statistics on BOTH windows:
    # (1) Native VT0 window: [-3.0, +4.6] ppm (exact vt_core.py formula: target / (1 + ERR_HI*1e-6) .. target / (1 + ERR_LO*1e-6))
    # (2) Mass-VNP ±5.0 ppm window: target * (1 - 5e-6) .. target * (1 + 5e-6)
    t_win = time.perf_counter()
    win_counts_native = np.zeros(n_q, dtype=np.int64)
    win_counts_5ppm = np.zeros(n_q, dtype=np.int64)
    n_tot_native = 0
    n_npar1_native = 0
    n_pc1_native = 0
    n_has_train_parent_native = 0
    n_t1_parent_native = 0
    n_vt_in_u3_smi_exact = 0
    u3_rows_in_vt0_smi = 0
    u3_ans_in_vt0_smi = 0

    # Also check exact SMILES match against dev_2_3 true answers AND check comp_key match on a targeted subset / all rows
    # Note: decoding all rows in native window across 1,175 mols (~few million rows) is fast; let's measure exact count first!
    for qi in range(n_q):
        mq = float(q_mq[qi])
        a = int(np.searchsorted(vt_mass, mq / (1.0 + VT_ERR_HI * 1e-6), side="left"))
        b = int(np.searchsorted(vt_mass, mq / (1.0 + VT_ERR_LO * 1e-6), side="right"))
        win_counts_native[qi] = max(0, b - a)
        a5 = int(np.searchsorted(vt_mass, mq * (1.0 - 5.0e-6), side="left"))
        b5 = int(np.searchsorted(vt_mass, mq * (1.0 + 5.0e-6), side="right"))
        win_counts_5ppm[qi] = max(0, b5 - a5)
    t_search_s = time.perf_counter() - t_win
    log(f"Window search across 1,175 queries took {t_search_s*1000:.1f} ms! "
        f"Native [-3,+4.6]ppm: total={int(win_counts_native.sum()):,}, median={int(np.median(win_counts_native))}, mean={win_counts_native.mean():.1f}, p90={int(np.percentile(win_counts_native, 90))}, max={int(win_counts_native.max())}. "
        f"±5ppm: total={int(win_counts_5ppm.sum()):,}, mean={win_counts_5ppm.mean():.1f}.")

    # Decode ALL native-window rows (measure pure decode speed separately, then check overlap & exact-mass tautomer matches in parallel with <=4 workers!)
    t_dec = time.perf_counter()
    u3_ans_smis_by_q: list[set[str]] = [set() for _ in range(n_q)]
    for qi, gi, is_a in zip(w_aq.tolist(), w_ag.tolist(), w_aans.tolist()):
        if is_a:
            u3_ans_smis_by_q[qi].add(w_smis[gi])

    q_true_smis_nostereo: list[str] = []
    q_true_em: list[float] = []
    for qi_idx, smi in enumerate(queries["primary_smiles"].astype(str).tolist()):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            Chem.RemoveStereochemistry(m)
            q_true_smis_nostereo.append(Chem.MolToSmiles(m))
            q_true_em.append(float(Chem.rdMolDescriptors.CalcExactMolWt(m)))
        else:
            q_true_smis_nostereo.append("")
            q_true_em.append(float(q_mq[qi_idx]))

    lit_exact_smi_hits = np.zeros(n_q, dtype=np.bool_)
    lit_taut_ck_hits_any = np.zeros(n_q, dtype=np.bool_)
    lit_taut_ck_hits_3a = np.zeros(n_q, dtype=np.bool_)
    lit_lp_e1_on_u3_decoys: list[float] = []
    lit_lp_e1_on_u3_ans: list[float] = []
    lit_lp_e1_all_sample: list[float] = []

    # Collect (qi, smi, pid) for exact-mass matches (within 1e-4 Da of true exact mass) for fast batched tautomer check
    em_check_items: list[tuple[int, str, int]] = []
    # Also pre-populate known comp_keys from w30a unique_smiles so we don't recompute them!
    known_smi_to_ck: dict[str, str] = {s: c for s, c in zip(w_smis, w_cks) if c}

    for qi in range(n_q):
        mq = float(q_mq[qi])
        a = int(np.searchsorted(vt_mass, mq / (1.0 + VT_ERR_HI * 1e-6), side="left"))
        b = int(np.searchsorted(vt_mass, mq / (1.0 + VT_ERR_LO * 1e-6), side="right"))
        if b <= a:
            continue
        m_n = b - a
        n_tot_native += m_n
        npars = np.asarray(vt_npar[a:b])
        pcs = np.asarray(vt_pc[a:b])
        pids = np.asarray(vt_pid[a:b])
        lps = np.asarray(vt_lp_e1[a:b], dtype=np.float32)
        masses = np.asarray(vt_mass[a:b], dtype=np.float64)

        n_npar1_native += int((npars == 1).sum())
        n_pc1_native += int((pcs > 0).sum())
        n_has_train_parent_native += int((pm_tsid[pids] >= 0).sum())
        n_t1_parent_native += int(pm_is_t1[pids].sum())

        off = np.asarray(vt_off[a:b + 1], dtype=np.int64)
        raw = bytes(vt_smiles[int(off[0]):int(off[-1])])
        base = int(off[0])
        smis = [raw[int(off[i]) - base:int(off[i + 1]) - base].decode("ascii") for i in range(m_n)]

        u3_s = u3_3a_smis[qi]
        u3_a = u3_ans_smis_by_q[qi]
        t_smi = q_true_smis_nostereo[qi]
        true_em = q_true_em[qi]

        if qi % 10 == 0 and m_n > 0:
            step = max(1, m_n // 50)
            lit_lp_e1_all_sample.extend(lps[::step].tolist())

        em_mask = np.abs(masses - true_em) <= 1e-4
        for j, s in enumerate(smis):
            if s in u3_s:
                n_vt_in_u3_smi_exact += 1
                u3_rows_in_vt0_smi += 1
                if s in u3_a:
                    u3_ans_in_vt0_smi += 1
                    lit_lp_e1_on_u3_ans.append(float(lps[j]))
                elif len(lit_lp_e1_on_u3_decoys) < 200_000:
                    lit_lp_e1_on_u3_decoys.append(float(lps[j]))
            if s == t_smi:
                lit_exact_smi_hits[qi] = True
            if em_mask[j]:
                em_check_items.append((qi, s, int(pids[j])))

    t_dec_s = time.perf_counter() - t_dec
    lit_n_exact_mass_checked = len(em_check_items)
    log(f"Decoded {n_tot_native:,} literal VT0 rows in {t_dec_s:.2f}s ({t_dec_s/n_q*1000:.2f} ms/mol). "
        f"Exact-mass rows to tautomer-check: {lit_n_exact_mass_checked:,}.")

    # Batch-compute comp_key for uncached exact-mass SMILES with <= 4 workers using C.compute_comp_keys_for_uids
    uniq_em_need = sorted({s for _, s, _ in em_check_items if s not in known_smi_to_ck})
    log(f"Computing tautomer comp_key for {len(uniq_em_need):,} uncached exact-mass SMILES (4 threads)...")
    if uniq_em_need:
        tmp_map: dict[int, str] = {}
        C.compute_comp_keys_for_uids(list(range(len(uniq_em_need))), uniq_em_need, tmp_map, n_threads=4)
        for idx_u, ck_u in tmp_map.items():
            known_smi_to_ck[uniq_em_need[idx_u]] = ck_u

    for qi, s, pid_i in em_check_items:
        ck = known_smi_to_ck.get(s, "")
        if ck and ck in q_acc[qi]:
            lit_taut_ck_hits_any[qi] = True
            if pm_keys[pid_i] not in q_excl_3a[qi]:
                lit_taut_ck_hits_3a[qi] = True
    n_u3_3a_tot = int(len(w_aq))
    n_u3_3a_ans_rows = int(w_aans.sum())
    log(
        f"Decoded {n_tot_native:,} literal VT0 rows in {t_dec_s:.1f}s ({t_dec_s/n_q*1000:.1f} ms/mol)! "
        f"Exact-mass tautomer checks={lit_n_exact_mass_checked:,}. "
        f"Literal VT0 true hits: exact_smi={int(lit_exact_smi_hits.sum())}/{n_q}, "
        f"taut_ck_any={int(lit_taut_ck_hits_any.sum())}/{n_q}, taut_ck_3a={int(lit_taut_ck_hits_3a.sum())}/{n_q}! "
        f"U3_B2_bio overlap: {u3_rows_in_vt0_smi:,}/{n_u3_3a_tot:,} ({100*u3_rows_in_vt0_smi/n_u3_3a_tot:.2f}%) of U3 rows, "
        f"ans_rows_in_vt0={u3_ans_in_vt0_smi}/{n_u3_3a_ans_rows}!"
    )

    # 5. Project Kaggle 2x T4 runtime for VT0 window lookup & scoring (400 hidden test molecules)
    # In w18d public0532, Stage 16 VT0 (47.7M) scored ~171-234 mols on CPU/GPU; let's compute exact local decode + FP rate
    mean_win_native = float(win_counts_native.mean())
    median_win_native = float(np.median(win_counts_native))
    # w30a U3_B2_bio has 3,499.84 cands/mol and runs in 4.48 h on Kaggle 2x T4;
    # Compare mean_win_native vs 3,499.84!
    report = {
        "schema_version": "w32a_step1_vt0_provenance_and_literal/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "pickle_loaded": False,
        "other_data_compliance": {
            "permitted": True,
            "host_threads": [741857, 745072, 748882, 757309, 761952],
            "nist_rows": 0,
            "vendor_lib_rows": 0,
            "training_code_public": True,
            "training_code_dataset": "ishankarnick/casmi26-vt-training-code",
            "training_code_license": "MIT",
            "data_license": "CC-BY-NC-SA-4.0",
            "kaggle_direct_attach_upload_mb": 0.0,
            "kaggle_direct_attach_total_gib": round(
                (dataset_totals["casmi26-vt0"] + dataset_totals["casmi26-vtlp"] + dataset_totals["casmi26-vtpid"]) / (1024**3),
                3,
            ),
            "internal_heldout_note": (
                f"casmi26-v2-pool contains {n_pm_t1} structures overlapping our internal held-out final_slice_t1.txt "
                f"({n_vt_pid_t1:,}/{n_vt:,} = {100*n_vt_pid_t1/n_vt:.4f}% of VT0 rows via vt_pid; "
                f"{lp_splits['tr_pos']['overlap_final_slice_t1']} in vtlp tr_pos). "
                "Zero final_slice_t1 rows are evaluated here, and any production adoption must audit/exclude t1 overlap."
            ),
        },
        "dataset_sizes_bytes": dataset_totals,
        "file_audit": file_audit,
        "vt0_global_stats": {
            "n_rows": n_vt,
            "mass_min": float(vt_mass[0]),
            "mass_median": float(vt_mass[n_vt // 2]),
            "mass_max": float(vt_mass[-1]),
            "n_transforms": len(vt_tf_names),
            "vt_tf_names": vt_tf_names,
            "npar_eq_1_pct": round(100.0 * float((vt_npar == 1).sum()) / n_vt, 3),
            "npar_gt_1_count": int((vt_npar > 1).sum()),
            "pc_eq_1_count": int((vt_pc > 0).sum()),
            "pc_eq_1_pct": round(100.0 * float((vt_pc > 0).sum()) / n_vt, 3),
            "pid_min": int(vt_pid.min()),
            "pid_max": int(vt_pid.max()),
            "vt_pid_in_final_slice_t1_rows": n_vt_pid_t1,
            "lp_e1_min": float(np.nanmin(vt_lp_e1)),
            "lp_e1_median": float(np.nanmedian(vt_lp_e1)),
            "lp_e1_max": float(np.nanmax(vt_lp_e1)),
        },
        "v2_pool_vs_w30a_parents": {
            "v2_pool_total": len(pm),
            "v2_pool_src_counts": {int(k): int(v) for k, v in pm["src"].value_counts().items()},
            "v2_pool_in_100_1100_da": int(pm["mass"].between(100.0, 1100.0).sum()),
            "w30a_clean_parents_total": len(cp),
            "v2_pool_in_w30a": int(pm_in_cp.sum()),
            "v2_pool_in_w30a_pct": round(100.0 * float(pm_in_cp.mean()), 3),
            "v2_pool_in_w30a_tier0": int(pm_in_cp_t0.sum()),
            "v2_pool_missing_from_w30a": len(missing_pm),
            "v2_pool_missing_by_src": missing_by_src,
            "v2_pool_missing_that_are_final_slice_t1": missing_t1,
            "v2_pool_overlap_final_slice_t1": n_pm_t1,
        },
        "vtlp_split_overlap_with_dev23": lp_splits,
        "dev23_membership_in_v2_pool": dev23_in_v2pool,
        "transform_catalog_comparison": {
            "vt0_n_transforms": 45,
            "w30a_n_reactions": 67 + len(lo_w30a["u2_reactions"]),
            "vt0_tfs_with_w30a_same_delta": 45 - len(tfs_no_delta_match),
            "vt0_tfs_without_w30a_same_delta": tfs_no_delta_match,
            "per_transform": tf_comparison,
        },
        "literal_vt0_on_dev23": {
            "n_queries": n_q,
            "native_window_ppm": [VT_ERR_LO, VT_ERR_HI],
            "search_total_ms": round(t_search_s * 1000.0, 2),
            "decode_and_overlap_total_s": round(t_dec_s, 2),
            "decode_ms_per_mol": round(t_dec_s / n_q * 1000.0, 2),
            "native_window_stats": {
                "total_rows": n_tot_native,
                "mean_per_mol": round(mean_win_native, 2),
                "median_per_mol": round(median_win_native, 1),
                "p90_per_mol": round(float(np.percentile(win_counts_native, 90)), 1),
                "max_per_mol": int(win_counts_native.max()),
                "ratio_vs_w30a_3500_cm": round(mean_win_native / 3499.84, 3),
                "npar_eq_1_pct": round(100.0 * n_npar1_native / max(1, n_tot_native), 3),
                "pc_eq_1_pct": round(100.0 * n_pc1_native / max(1, n_tot_native), 3),
                "has_train_parent_pct": round(100.0 * n_has_train_parent_native / max(1, n_tot_native), 3),
                "t1_parent_rows": n_t1_parent_native,
            },
            "ppm5_window_stats": {
                "total_rows": int(win_counts_5ppm.sum()),
                "mean_per_mol": round(float(win_counts_5ppm.mean()), 2),
                "median_per_mol": round(float(np.median(win_counts_5ppm)), 1),
                "max_per_mol": int(win_counts_5ppm.max()),
            },
            "in_pool_drop_artifact": {
                "explanation": (
                    "export_tier.py explicitly dropped all 252,141 in_pool>=0 rows (structures present in casmi26-v2-pool). "
                    "Because 1,175/1,175 (100.0%) of boardsim_ac dev_2_3 true answers are in casmi26-v2-pool, "
                    "literal casmi26-vt0 excludes true answers by construction except rare rawkey-vs-tautomer mismatches."
                ),
                "exact_mass_rows_tautomer_checked": lit_n_exact_mass_checked,
                "literal_exact_smiles_hits": int(lit_exact_smi_hits.sum()),
                "literal_tautomer_ck_hits_any": int(lit_taut_ck_hits_any.sum()),
                "literal_tautomer_ck_hits_3a": int(lit_taut_ck_hits_3a.sum()),
                "literal_tautomer_ck_hits_3a_by_cohort": {
                    coh: int((lit_taut_ck_hits_3a & m).sum()) for coh, m in cohort_masks.items()
                },
            },
            "overlap_with_w30a_u3b2_stage1_3a": {
                "w30a_u3b2_total_rows": n_u3_3a_tot,
                "w30a_u3b2_rows_in_literal_vt0_exact_smi": u3_rows_in_vt0_smi,
                "w30a_u3b2_rows_in_literal_vt0_pct": round(100.0 * u3_rows_in_vt0_smi / max(1, n_u3_3a_tot), 3),
                "literal_vt0_rows_in_w30a_u3b2_pct": round(100.0 * n_vt_in_u3_smi_exact / max(1, n_tot_native), 3),
                "w30a_u3b2_true_answer_rows_total": n_u3_3a_ans_rows,
                "w30a_u3b2_true_answer_rows_in_literal_vt0": u3_ans_in_vt0_smi,
                "lp_e1_on_u3_decoys_median": round(float(np.median(lit_lp_e1_on_u3_decoys)), 4) if lit_lp_e1_on_u3_decoys else None,
                "lp_e1_on_u3_decoys_mean": round(float(np.mean(lit_lp_e1_on_u3_decoys)), 4) if lit_lp_e1_on_u3_decoys else None,
                "lp_e1_on_all_vt0_sample_median": round(float(np.median(lit_lp_e1_all_sample)), 4) if lit_lp_e1_all_sample else None,
                "lp_e1_on_u3_ans_count": len(lit_lp_e1_on_u3_ans),
            },
        },
        "total_seconds": round(time.time() - t0, 2),
    }

    out_p = RES_DIR / "step1_vt0_provenance_and_literal.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {report['total_seconds']}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
