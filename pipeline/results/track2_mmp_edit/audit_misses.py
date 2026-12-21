"""Step 1: Failure-Anatomy Audit of the 307 np_0_4 (26 Enveda) molecules missed by deep_reach + glyco_recomb.

Strictly dev04 (np_0_4) only — ZERO reads of CASMI 2022 transfer or CASMI 2017.
Strictly read-only access to deep_reach and glyco_recomb worktrees (run with python -I -B).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMMPA, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import catalog as CAT
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula import rules
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS, read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

NP_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)

DEEP_REACH_REPO = Path("/home/dean/mass-spec-exp-w1-t3-deep-reach")


def _load_module_ro(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _murcko_exact(mol: Chem.Mol) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def _murcko_generic(mol: Chem.Mol) -> str:
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return ""
        gen = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(gen, isomericSmiles=False)
    except Exception:
        return ""


def _fp(mol: Chem.Mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def _formula_counts(mol: Chem.Mol) -> np.ndarray:
    c = np.zeros(len(rules.ELEMENTS), dtype=np.int64)
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym in rules.INDEX:
            c[rules.INDEX[sym]] += 1
        h = atom.GetTotalNumHs()
        if h > 0:
            c[rules.INDEX["H"]] += h
    return c


def _format_delta(diff: np.ndarray) -> str:
    parts = []
    for el, d in zip(rules.ELEMENTS, diff):
        di = int(d)
        if di != 0:
            sign = "+" if di > 0 else "-"
            ad = abs(di)
            parts.append(f"{sign}{el}{ad if ad > 1 else ''}")
    return "".join(parts) if parts else "0"


def _elem_class(counts: np.ndarray) -> str:
    has_n = counts[rules.INDEX["N"]] > 0
    has_o = counts[rules.INDEX["O"]] > 0
    has_sp = counts[rules.INDEX["S"]] > 0 or counts[rules.INDEX["P"]] > 0
    has_hal = any(counts[rules.INDEX[x]] > 0 for x in ("F", "Cl", "Br", "I"))
    if has_hal:
        return "Halogen"
    if has_sp:
        return "S/P"
    if has_n:
        return "CHNO" if has_o else "CHN"
    return "CHO" if has_o else "CH"


def _mmp_frags(mol: Chem.Mol, max_cuts: int = 2) -> dict[int, dict[str, set[str]]]:
    """Return {n_cuts: {canonical_core_smiles: set_of_rgroup_smiles}} using rdMMPA."""
    out: dict[int, dict[str, set[str]]] = {1: defaultdict(set), 2: defaultdict(set)}
    if mol is None or mol.GetNumHeavyAtoms() > 90:
        return out
    try:
        # Clean stereo for canonical MMP comparison
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        frags = rdMMPA.FragmentMol(m, maxCuts=max_cuts, resultsAsMols=False, maxCutBonds=25)
    except Exception:
        return out
    for core, chains in frags:
        if not core or not chains:
            continue
        # Count dummy attachment points in chains to know 1-cut vs 2-cut
        n_cuts = chains.count("[*:")
        if n_cuts not in (1, 2):
            continue
        # Normalize core & chains: in rdMMPA, core is the single component (or multi for 2-cut)
        # Note: rdMMPA returns (core, chains) where core can be empty for 1-cut if single bond?
        # Wait: for 1-cut rdMMPA returns ('', 'A.[*:1]B')! Handle both!
        out[n_cuts][core].add(chains)
    return out


def _mmp_1cut_index(mol: Chem.Mol) -> dict[str, set[str]]:
    """For 1-cut MMP: map canonical_context -> set of canonical_rgroup (with [*:1]).
    In rdMMPA 1-cut, results are ('', 'partA.partB') where each part has [*:1].
    Either part can be the shared context (size >= 50% heavy atoms or >= 4 heavy atoms),
    and the other is the changing substituent!
    """
    ctx_to_r: dict[str, set[str]] = defaultdict(set)
    if mol is None or mol.GetNumHeavyAtoms() > 90:
        return ctx_to_r
    try:
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        frags = rdMMPA.FragmentMol(m, maxCuts=1, resultsAsMols=False, maxCutBonds=25)
    except Exception:
        return ctx_to_r
    n_heavy = m.GetNumHeavyAtoms()
    # Also include H-substitution (the whole molecule with any non-ring-bridged H replaced? Too big, skip;
    # rdMMPA handles R1 <-> R2 where both are heavy; for H <-> R, we also check direct substructure/ring-H!)
    for _core, chains in frags:
        if not chains or "." not in chains:
            continue
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        p0, p1 = parts[0], parts[1]
        m0 = Chem.MolFromSmiles(p0)
        m1 = Chem.MolFromSmiles(p1)
        if m0 is None or m1 is None:
            continue
        h0 = m0.GetNumHeavyAtoms() - 1  # exclude dummy *
        h1 = m1.GetNumHeavyAtoms() - 1
        # Require context to be at least 40% of molecule and >= 4 heavy atoms
        if h0 >= max(4, int(0.4 * n_heavy)):
            ctx_to_r[p0].add(p1)
        if h1 >= max(4, int(0.4 * n_heavy)):
            ctx_to_r[p1].add(p0)
    # Also add whole-molecule H-attachment contexts: replace any H-bearing atom with a dummy attachment?
    # Better: check H <-> R by replacing [*:1] in a 1-cut fragment with [H] and comparing canonical SMILES!
    return ctx_to_r


def _h_stripped_contexts(mol: Chem.Mol) -> dict[str, set[str]]:
    """Map canonical SMILES of (mol with one 1-cut substituent replaced by H) -> set of removed R-groups.
    This catches ALL 1-cut H <-> R transforms (like +CH2, +O, +acyl, +prenyl, +sugar, etc.)!
    """
    out: dict[str, set[str]] = defaultdict(set)
    if mol is None or mol.GetNumHeavyAtoms() > 90:
        return out
    try:
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        frags = rdMMPA.FragmentMol(m, maxCuts=1, resultsAsMols=False, maxCutBonds=25)
    except Exception:
        return out
    n_heavy = m.GetNumHeavyAtoms()
    rxn_cap = Chem.MolFromSmarts("[*:1]")
    for _core, chains in frags:
        if not chains or "." not in chains:
            continue
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        for ctx_s, r_s in ((parts[0], parts[1]), (parts[1], parts[0])):
            mc = Chem.MolFromSmiles(ctx_s)
            if mc is None:
                continue
            hc = mc.GetNumHeavyAtoms() - 1
            if hc < max(4, int(0.4 * n_heavy)):
                continue
            # Cap dummy atom with H
            rw = Chem.RWMol(mc)
            dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
            if len(dummies) != 1:
                continue
            rw.RemoveAtom(dummies[0])
            try:
                Chem.SanitizeMol(rw)
                smi_h = Chem.MolToSmiles(rw, isomericSmiles=False)
                out[smi_h].add(r_s)
            except Exception:
                continue
    return out


def _mmp_2cut_cores(mol: Chem.Mol) -> dict[str, set[str]]:
    """For 2-cut MMP: map canonical_core_or_env -> set of changing fragments."""
    out: dict[str, set[str]] = defaultdict(set)
    if mol is None or mol.GetNumHeavyAtoms() > 80:
        return out
    try:
        m = Chem.Mol(mol)
        Chem.RemoveStereochemistry(m)
        frags = rdMMPA.FragmentMol(m, maxCuts=2, resultsAsMols=False, maxCutBonds=20)
    except Exception:
        return out
    n_heavy = m.GetNumHeavyAtoms()
    for core, chains in frags:
        if not core or not chains:
            continue
        mc = Chem.MolFromSmiles(core)
        mch = Chem.MolFromSmiles(chains)
        if mc is None or mch is None:
            continue
        # Case A: core is the shared scaffold (changing chains)
        if mc.GetNumHeavyAtoms() - 2 >= max(4, int(0.4 * n_heavy)):
            out["CORE:" + core].add(chains)
        # Case B: chains are the shared outer context (changing central linker/core)
        if mch.GetNumHeavyAtoms() - 2 >= max(4, int(0.4 * n_heavy)):
            out["ENV:" + chains].add(core)
    return out


def _check_mmp_relation(
    mol_a: Chem.Mol,
    smi_a: str,
    idx1_a: dict[str, set[str]],
    hctx_a: dict[str, set[str]],
    idx2_a: dict[str, set[str]],
    mol_b: Chem.Mol,
) -> tuple[str, str]:
    """Check if mol_b (seed/parent) -> mol_a (truth) is a 1-cut or 2-cut MMP.
    Returns (relation_type, transform_str) where relation_type in ('1cut_r_swap', '1cut_add_r', '1cut_del_r', '2cut_mmp', 'none').
    """
    m_b = Chem.Mol(mol_b)
    Chem.RemoveStereochemistry(m_b)
    smi_b = Chem.MolToSmiles(m_b, isomericSmiles=False)

    # 1a. H -> R (mol_a has extra R attached to mol_b)
    if smi_b in hctx_a:
        r_added = sorted(hctx_a[smi_b])[0]
        return "1cut_add_r", f"[H] >> {r_added}"

    # 1b. R -> H (mol_b has extra R attached to mol_a)
    hctx_b = _h_stripped_contexts(m_b)
    if smi_a in hctx_b:
        r_removed = sorted(hctx_b[smi_a])[0]
        return "1cut_del_r", f"{r_removed} >> [H]"

    # 1c. R1 -> R2 (shared 1-cut context)
    idx1_b = _mmp_1cut_index(m_b)
    shared1 = set(idx1_a.keys()) & set(idx1_b.keys())
    if shared1:
        # Pick largest shared context
        best_ctx = max(shared1, key=len)
        r_b = sorted(idx1_b[best_ctx])[0]
        r_a = sorted(idx1_a[best_ctx])[0]
        return "1cut_r_swap", f"{r_b} >> {r_a}"

    # 2. 2-cut MMP
    idx2_b = _mmp_2cut_cores(m_b)
    shared2 = set(idx2_a.keys()) & set(idx2_b.keys())
    if shared2:
        best_k = max(shared2, key=len)
        r_b = sorted(idx2_b[best_k])[0]
        r_a = sorted(idx2_a[best_k])[0]
        return "2cut_mmp", f"{r_b} >> {r_a}"

    return "none", ""


def _max_modcos_to_parent_key(
    mol_idx: int,
    parent_ref_key_idx: int,
    flat_spec: dict,
    ref: Reference,
    hidden: np.ndarray,
    delta_mass: float,
) -> float:
    """Compute exact max modified cosine between query molecule's spectra and all non-hidden spectra of parent_ref_key_idx."""
    smol = np.asarray(flat_spec["mol"], np.int64)
    q_idxs = np.flatnonzero(smol == mol_idx)
    if len(q_idxs) == 0:
        return 0.0

    q_list = []
    r_list = []
    d_list = []
    base_h = mol_idx * ref.n
    for qi in q_idxs:
        q_add = flat_spec["adduct"][int(qi)]
        acodes = []
        c1 = ref.adduct_code.get(q_add, -1)
        if c1 >= 0:
            acodes.append(c1)
        c2 = ref.adduct_code.get(COMPATIBLE_ADDUCTS.get(q_add, ""), -1)
        if c2 >= 0 and c2 != c1:
            acodes.append(c2)
        for ac in acodes:
            st, sp = ref.groups(np.array([parent_ref_key_idx], np.int64), np.array([ac], np.int64))
            for ri in range(int(st[0]), int(sp[0])):
                if len(hidden) > 0:
                    code = base_h + ri
                    pos = int(np.searchsorted(hidden, code))
                    if pos < len(hidden) and int(hidden[pos]) == code:
                        continue
                q_list.append(int(qi))
                r_list.append(ri)
                d_list.append(delta_mass)
    if not q_list:
        return 0.0
    scores, _ = VNG.pair_modified_cosines(
        np.asarray(q_list, np.int64),
        np.asarray(r_list, np.int64),
        np.asarray(d_list, np.float64),
        flat_spec["mz"],
        flat_spec["it"],
        flat_spec["off"],
        flat_spec["precursor_mz"],
        ref.peak_mz,
        ref.peak_intensity,
        ref.spectrum_peak_starts,
        ref.spectrum_precursor_mz,
    )
    return float(np.max(scores)) if len(scores) else 0.0


def main() -> int:
    t0 = time.time()
    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(NP_DATASETS, base=base)

    # Load ground-truth SMILES from catalog solution.csv
    truth_smiles: dict[str, str] = {}
    for ds in NP_DATASETS:
        sol_df = pd.read_csv(CAT.solution_path(ds))
        for mid, smi in zip(sol_df["molecule_id"].astype(str), sol_df["smiles"].astype(str)):
            truth_smiles[mid] = smi

    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    print(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,} in {pidx.seconds_to_build}s)", flush=True)

    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    # Step 1A: Identify exact 307 missed molecules (deep_reach + glyco_recomb Stage-1 Condition B)
    missed_records: list[dict] = []
    reach_summary: dict[str, dict] = {}

    for ds in NP_DATASETS:
        ds_mols = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        ds_mols = [m for m in ds_mols if truth.get(m)]
        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}

        top_formulas: dict[str, list[int]] = {}
        seeds_B: dict[str, list[dict]] = {}
        del_map: dict[str, set[str]] = {}
        for mid in ds_mols:
            tkeys = set(truth.get(mid, set()))
            del_map[mid] = tkeys
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                top_formulas[mid] = []
                seeds_B[mid] = []
                continue
            df_b = df_m[~df_m["key"].astype(str).isin(tkeys)]
            seen_f: list[int] = []
            for fk in df_b.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
                fki = int(fk)
                if fki not in seen_f:
                    seen_f.append(fki)
                    if len(seen_f) >= 2:
                        break
            top_formulas[mid] = seen_f
            seeds_B[mid] = [
                {
                    "smiles": str(row["smiles"]),
                    "formula_key": int(row["formula_key"]),
                    "rank": r_i,
                    "score": float(row["score"]),
                    "key": str(row["key"]),
                }
                for r_i, (_, row) in enumerate(df_b.head(5).iterrows(), start=1)
            ]

        # Read deep_reach Stage-2 cache if available (read-only): any Stage-2 hit is guaranteed a Stage-1 hit!
        dr_s2_path = DEEP_REACH_REPO / "build/track3_deep_reach/score_cache" / f"{ds}_noref_gen_v1.json"
        if not dr_s2_path.exists():
            dr_s2_path = INPUTS / "track3_deep_reach/score_cache" / f"{ds}_noref_gen_v1.json"
        dr_s2_keys: dict[str, set[str]] = {}
        if dr_s2_path.exists():
            dr_s2_raw = json.loads(dr_s2_path.read_text(encoding="utf-8"))
            dr_s2_mB = dr_s2_raw.get("mB", dr_s2_raw)
            dr_s2_keys = {mid: {r["key"] for r in rows} for mid, rows in dr_s2_mB.items()}

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"

        # Cascade at exact stage1_reach min_modcos=0.45 (gives exact 748/1,055 hit -> 307 missed, 26 Enveda!)
        hit_dr_set: set[str] = set()
        hit_any_set: set[str] = set()

        # 1. vnp1 (processes=4) on remaining
        rem = [m for m in ds_mols if m not in hit_any_set]
        if rem:
            fs = VNS.load_flat_spectra(spectra_path, rem)
            hd, _ = read_hide(hide_p, rem, ref)
            p1, _ = VNG.find_grounded_parents(
                rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
                hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
                max_parents_per_mol=12, min_modcos=0.45,
            )
            v1, _ = VNG.generate_grounded_virtual_candidates(
                p1, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=4,
            )
            for m in rem:
                if {r["key"] for r in v1.get(m, ())} & del_map[m]:
                    hit_dr_set.add(m)
                    hit_any_set.add(m)

        # 2. regio_swap (processes=4) on remaining
        rem = [m for m in ds_mols if m not in hit_any_set]
        if rem:
            vr, _ = DRG.generate_regio_swap_candidates(
                {m: seeds_B[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
                max_candidates_per_mol=120, paired_cap_per_seed=32, include_paired=True, processes=4,
            )
            for m in rem:
                if {r["key"] for r in vr.get(m, ())} & del_map[m]:
                    hit_dr_set.add(m)
                    hit_any_set.add(m)

        # 3. vnp2 (processes=4) on remaining
        rem = [m for m in ds_mols if m not in hit_any_set]
        if rem:
            fs = VNS.load_flat_spectra(spectra_path, rem)
            hd, _ = read_hide(hide_p, rem, ref)
            p2, _ = DRG.find_grounded_2step_parents(
                rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
                hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
                max_parents_per_mol=8, min_modcos=0.45,
            )
            v2, _ = DRG.generate_grounded_2step_candidates(
                p2, idx, deleted_keys_by_mol={m: del_map[m] for m in rem}, max_virtual_per_mol=24, processes=4,
            )
            for m in rem:
                if {r["key"] for r in v2.get(m, ())} & del_map[m]:
                    hit_dr_set.add(m)
                    hit_any_set.add(m)

        # 4. glyco_recomb (processes=4) on remaining
        rem = [m for m in ds_mols if m not in hit_any_set]
        if rem:
            fs = VNS.load_flat_spectra(spectra_path, rem)
            hd, _ = read_hide(hide_p, rem, ref)
            ms2_ev = GR.detect_ms2_conjugate_evidence(rem, fs)
            pg, _ = GR.find_grounded_conjugate_parents(
                rem, {m: top_formulas[m] for m in rem}, fs, ref, pidx,
                hidden=hd, excluded_parent_keys_by_mol={m: del_map[m] for m in rem},
                max_parents_per_mol=10, min_modcos=0.45,
            )
            vg1, _ = GR.generate_conjugate_recomb_candidates(
                pg, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol={m: del_map[m] for m in rem},
                max_virtual_per_mol=24, processes=4,
            )
            vg2, _ = GR.generate_core_recomb_candidates(
                {m: seeds_B[m] for m in rem}, idx, deleted_keys_by_mol={m: del_map[m] for m in rem},
                max_candidates_per_mol=32, processes=4,
            )
            for m in rem:
                if ({r["key"] for r in vg1.get(m, ())} | {r["key"] for r in vg2.get(m, ())}) & del_map[m]:
                    hit_any_set.add(m)

        n_dr = len(hit_dr_set)
        n_dr_glyco = len(hit_any_set)
        n_miss = 0
        mol_to_idx = {m: i for i, m in enumerate(ds_mols)}

        for mid in ds_mols:
            if mid not in hit_any_set:
                n_miss += 1
                missed_records.append({
                    "dataset": ds,
                    "molecule_id": mid,
                    "mol_idx": mol_to_idx[mid],
                    "truth_smiles": truth_smiles.get(mid, ""),
                    "truth_keys": sorted(del_map[mid]),
                    "top_formulas": top_formulas[mid],
                    "seeds_B": seeds_B[mid],
                    "hit_dr_s2": bool(dr_s2_keys.get(mid, set()) & del_map[mid]),
                })

        reach_summary[ds] = {
            "n": len(ds_mols),
            "dr_stage1": n_dr,
            "dr_plus_glyco_stage1": n_dr_glyco,
            "missed": n_miss,
        }
        print(
            f"[{ds}] n={len(ds_mols)} | dr_s1={n_dr} | dr+glyco_s1={n_dr_glyco} | missed={n_miss}",
            flush=True,
        )

    print(f"Total missed across np_0_4: {len(missed_records)} (elapsed {time.time()-t0:.1f}s)", flush=True)
    cache_dir = OUT / "track2_mmp_edit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "misses_np04.json").write_text(json.dumps(missed_records, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {cache_dir / 'misses_np04.json'}", flush=True)

    # Step 1B: Build FP + Murcko index of all NP-relevant (and all) RefParentIndex parents
    # Wait: pidx.n_parents is ~130k-260k; let's precompute FPs only for pidx parents in mass range [100, 1300]
    t1 = time.time()
    print(f"Building RefParentIndex structural index for {pidx.n_parents:,} parents...", flush=True)
    p_fps = []
    p_meta = []  # (pidx_i, key, smi, ref_key_idx, exact_mass, counts, is_np)
    for pi in range(pidx.n_parents):
        smi = pidx.smiles[pi]
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mass = Descriptors.ExactMolWt(m)
        if mass < 80.0 or mass > 1400.0:
            continue
        p_fps.append(_fp(m))
        p_meta.append((pi, pidx.keys[pi], smi, int(pidx.ref_key_idx[pi]), float(mass), bool(pidx.is_np[pi])))
    print(f"Built {len(p_fps):,} RefParentIndex FPs in {time.time()-t1:.1f}s", flush=True)

    # Preload spectra & hidden per dataset for exact modified cosine scoring
    ds_spec_cache = {}
    for ds in NP_DATASETS:
        ds_mols = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        ds_mols = [m for m in ds_mols if truth.get(m)]
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, ds_mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, ds_mols, ref)
        ds_spec_cache[ds] = (flat_spec, hidden)

    # Step 1C: Deep Failure-Anatomy Audit on every single one of the 307 missed molecules!
    t2 = time.time()
    bucket_counts_all = Counter()
    bucket_counts_env = Counter()
    mmp_1cut_transforms_seed = Counter()
    mmp_1cut_transforms_ref = Counter()
    delta_f_ref_1cut = Counter()
    delta_f_ref_all_near = Counter()

    detailed_rows = []
    for rec in missed_records:
        ds = rec["dataset"]
        mid = rec["molecule_id"]
        smi_t = rec["truth_smiles"]
        tkeys = set(rec["truth_keys"])
        mol_t = Chem.MolFromSmiles(smi_t)
        if mol_t is None:
            continue
        m_t_nostereo = Chem.Mol(mol_t)
        Chem.RemoveStereochemistry(m_t_nostereo)
        smi_t_canon = Chem.MolToSmiles(m_t_nostereo, isomericSmiles=False)

        counts_t = _formula_counts(mol_t)
        f_key_t = int(rules.pack_keys(counts_t.reshape(1, -1))[0]) if rules.valid(counts_t.reshape(1, -1))[0] else -1
        mass_t = float(Descriptors.ExactMolWt(mol_t))
        n_heavy_t = int(mol_t.GetNumHeavyAtoms())
        n_rings_t = int(rdMolDescriptors.CalcNumRings(mol_t))
        murcko_t = _murcko_exact(mol_t)
        gen_murcko_t = _murcko_generic(mol_t)
        eclass_t = _elem_class(counts_t)
        fp_t = _fp(mol_t)
        formula_in_top2 = f_key_t in rec["top_formulas"]

        # Precompute MMP indices for truth
        idx1_t = _mmp_1cut_index(mol_t)
        hctx_t = _h_stripped_contexts(mol_t)
        idx2_t = _mmp_2cut_cores(mol_t)

        # 1. Analyze Top-5 Condition B known seeds
        best_seed_tan = 0.0
        seed_murcko_match = False
        seed_gen_murcko_match = False
        seed_mmp_rel = "none"
        seed_mmp_tx = ""
        seed_best_same_f_tan = 0.0
        for s in rec["seeds_B"]:
            ms = Chem.MolFromSmiles(s["smiles"])
            if ms is None:
                continue
            tan = float(DataStructs.TanimotoSimilarity(fp_t, _fp(ms)))
            if tan > best_seed_tan:
                best_seed_tan = tan
            if int(s["formula_key"]) == f_key_t and tan > seed_best_same_f_tan:
                seed_best_same_f_tan = tan
            if murcko_t and _murcko_exact(ms) == murcko_t:
                seed_murcko_match = True
            if gen_murcko_t and _murcko_generic(ms) == gen_murcko_t:
                seed_gen_murcko_match = True
            # Check exact MMP relation (prioritize 1-cut over 2-cut)
            if seed_mmp_rel not in ("1cut_r_swap", "1cut_add_r", "1cut_del_r"):
                rel, tx = _check_mmp_relation(mol_t, smi_t_canon, idx1_t, hctx_t, idx2_t, ms)
                if rel != "none":
                    if seed_mmp_rel == "none" or rel.startswith("1cut"):
                        seed_mmp_rel = rel
                        seed_mmp_tx = tx

        # 2. Analyze structurally nearest Reference parents (excluding truth keys!)
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp_t, p_fps), dtype=np.float32)
        top_p_idx = np.argpartition(-sims, min(40, len(sims) - 1))[:40]
        top_p_idx = top_p_idx[np.argsort(-sims[top_p_idx])]

        flat_spec, hidden = ds_spec_cache[ds]
        mol_idx = rec["mol_idx"]

        best_ref_tan = 0.0
        best_ref_modcos = 0.0
        ref_murcko_match_any = False
        ref_murcko_match_modcos45 = False
        ref_gen_murcko_match_modcos45 = False
        ref_mmp_rel_any = "none"
        ref_mmp_tx_any = ""
        ref_mmp_df_any = ""
        ref_mmp_modcos_any = 0.0
        ref_mmp_rel_mc45 = "none"
        ref_mmp_tx_mc45 = ""
        ref_mmp_df_mc45 = ""
        best_ref_df = ""
        best_ref_smi = ""

        for j in top_p_idx:
            _, pkey, psmi, pref_kidx, pmass, _pis_np = p_meta[int(j)]
            if pkey in tkeys:
                continue
            tan = float(sims[int(j)])
            dm = mass_t - pmass
            if abs(dm) > 350.0:
                continue
            mc = _max_modcos_to_parent_key(mol_idx, pref_kidx, flat_spec, ref, hidden, dm)
            mp = Chem.MolFromSmiles(psmi)
            if mp is None:
                continue
            df_str = _format_delta(counts_t - _formula_counts(mp))

            if tan > best_ref_tan:
                best_ref_tan = tan
                best_ref_df = df_str
                best_ref_smi = psmi
            if mc > best_ref_modcos:
                best_ref_modcos = mc

            m_match = bool(murcko_t and _murcko_exact(mp) == murcko_t)
            gm_match = bool(gen_murcko_t and _murcko_generic(mp) == gen_murcko_t)
            if m_match:
                ref_murcko_match_any = True
                if mc >= 0.45:
                    ref_murcko_match_modcos45 = True
            if gm_match and mc >= 0.45:
                ref_gen_murcko_match_modcos45 = True

            if tan >= 0.35 or mc >= 0.45:
                rel, tx = _check_mmp_relation(mol_t, smi_t_canon, idx1_t, hctx_t, idx2_t, mp)
                if rel != "none":
                    if ref_mmp_rel_any == "none" or (rel.startswith("1cut") and not ref_mmp_rel_any.startswith("1cut")):
                        ref_mmp_rel_any = rel
                        ref_mmp_tx_any = tx
                        ref_mmp_df_any = df_str
                        ref_mmp_modcos_any = mc
                    if mc >= 0.45:
                        if ref_mmp_rel_mc45 == "none" or (rel.startswith("1cut") and not ref_mmp_rel_mc45.startswith("1cut")):
                            ref_mmp_rel_mc45 = rel
                            ref_mmp_tx_mc45 = tx
                            ref_mmp_df_mc45 = df_str

        # Assign mutually exclusive primary failure bucket
        if not formula_in_top2:
            bucket = "1_wrong_top2_formula"
        elif seed_mmp_rel.startswith("1cut"):
            bucket = "2_seed_mmp_1cut"
        elif ref_mmp_rel_mc45.startswith("1cut"):
            bucket = "3_ref_mmp_1cut_mc45"
        elif seed_mmp_rel == "2cut_mmp":
            bucket = "4_seed_mmp_2cut"
        elif ref_mmp_rel_mc45 == "2cut_mmp":
            bucket = "5_ref_mmp_2cut_mc45"
        elif seed_murcko_match or ref_murcko_match_modcos45:
            bucket = "6_same_murcko_gt2cut"
        elif seed_gen_murcko_match or ref_gen_murcko_match_modcos45:
            bucket = "7_same_generic_scaffold"
        elif best_seed_tan >= 0.50 or best_ref_modcos >= 0.50 or best_ref_tan >= 0.55:
            bucket = "8_scaffold_hop_near_neighbor"
        else:
            bucket = "9_de_novo_distant_scaffold"

        bucket_counts_all[bucket] += 1
        if ds == "enveda_natural_products":
            bucket_counts_env[bucket] += 1

        if seed_mmp_rel.startswith("1cut") and seed_mmp_tx:
            mmp_1cut_transforms_seed[seed_mmp_tx] += 1
        if ref_mmp_rel_mc45.startswith("1cut") and ref_mmp_tx_mc45:
            mmp_1cut_transforms_ref[f"{ref_mmp_df_mc45} | {ref_mmp_tx_mc45}"] += 1
            delta_f_ref_1cut[ref_mmp_df_mc45] += 1
        if best_ref_tan >= 0.50 and best_ref_df:
            delta_f_ref_all_near[best_ref_df] += 1

        detailed_rows.append({
            "dataset": ds,
            "molecule_id": mid,
            "truth_smiles": smi_t,
            "exact_mass": round(mass_t, 2),
            "n_heavy": n_heavy_t,
            "n_rings": n_rings_t,
            "elem_class": eclass_t,
            "formula_in_top2": formula_in_top2,
            "murcko": murcko_t,
            "bucket": bucket,
            "best_seed_tan": round(best_seed_tan, 3),
            "seed_murcko_match": seed_murcko_match,
            "seed_gen_murcko_match": seed_gen_murcko_match,
            "seed_mmp_rel": seed_mmp_rel,
            "seed_mmp_tx": seed_mmp_tx,
            "best_ref_tan": round(best_ref_tan, 3),
            "best_ref_modcos": round(best_ref_modcos, 3),
            "best_ref_df": best_ref_df,
            "ref_murcko_match_any": ref_murcko_match_any,
            "ref_murcko_match_mc45": ref_murcko_match_modcos45,
            "ref_gen_murcko_match_mc45": ref_gen_murcko_match_modcos45,
            "ref_mmp_rel_any": ref_mmp_rel_any,
            "ref_mmp_df_any": ref_mmp_df_any,
            "ref_mmp_modcos_any": round(ref_mmp_modcos_any, 3),
            "ref_mmp_rel_mc45": ref_mmp_rel_mc45,
            "ref_mmp_tx_mc45": ref_mmp_tx_mc45,
            "ref_mmp_df_mc45": ref_mmp_df_mc45,
        })

    # Compute summary stats
    def _agg(rows: list[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "formula_in_top2": sum(r["formula_in_top2"] for r in rows),
            "seed_murcko_match": sum(r["seed_murcko_match"] for r in rows),
            "seed_gen_murcko_match": sum(r["seed_gen_murcko_match"] for r in rows),
            "ref_murcko_match_mc45": sum(r["ref_murcko_match_mc45"] for r in rows),
            "ref_murcko_match_any": sum(r["ref_murcko_match_any"] for r in rows),
            "either_exact_murcko_mc45": sum(r["seed_murcko_match"] or r["ref_murcko_match_mc45"] for r in rows),
            "either_gen_murcko_mc45": sum(r["seed_gen_murcko_match"] or r["ref_gen_murcko_match_mc45"] for r in rows),
            "seed_mmp_1cut": sum(r["seed_mmp_rel"].startswith("1cut") for r in rows),
            "seed_mmp_2cut": sum(r["seed_mmp_rel"] == "2cut_mmp" for r in rows),
            "ref_mmp_1cut_mc45": sum(r["ref_mmp_rel_mc45"].startswith("1cut") for r in rows),
            "ref_mmp_2cut_mc45": sum(r["ref_mmp_rel_mc45"] == "2cut_mmp" for r in rows),
            "ref_mmp_1cut_any_mc": sum(r["ref_mmp_rel_any"].startswith("1cut") for r in rows),
            "either_mmp_1cut_mc45": sum(
                r["seed_mmp_rel"].startswith("1cut") or r["ref_mmp_rel_mc45"].startswith("1cut") for r in rows
            ),
            "either_mmp_1or2cut_mc45": sum(
                (r["seed_mmp_rel"] != "none") or (r["ref_mmp_rel_mc45"] != "none") for r in rows
            ),
            "elem_class": dict(Counter(r["elem_class"] for r in rows)),
            "median_mass": round(float(np.median([r["exact_mass"] for r in rows])), 1),
            "median_best_seed_tan": round(float(np.median([r["best_seed_tan"] for r in rows])), 3),
            "median_best_ref_tan": round(float(np.median([r["best_ref_tan"] for r in rows])), 3),
            "median_best_ref_modcos": round(float(np.median([r["best_ref_modcos"] for r in rows])), 3),
            "buckets": dict(sorted(Counter(r["bucket"] for r in rows).items())),
        }

    env_rows = [r for r in detailed_rows if r["dataset"] == "enveda_natural_products"]
    tb_rows = [r for r in detailed_rows if r["dataset"] == "timsbench_plant_standards"]
    pub_rows = [r for r in detailed_rows if r["dataset"] == "public_natural_products"]

    report = {
        "reach_summary": reach_summary,
        "all_np04_misses": _agg(detailed_rows),
        "enveda_misses": _agg(env_rows),
        "timsbench_misses": _agg(tb_rows),
        "public_np_misses": _agg(pub_rows),
        "top_seed_1cut_transforms": mmp_1cut_transforms_seed.most_common(25),
        "top_ref_1cut_transforms_mc45": mmp_1cut_transforms_ref.most_common(25),
        "top_ref_1cut_delta_f_mc45": delta_f_ref_1cut.most_common(25),
        "top_ref_near_delta_f": delta_f_ref_all_near.most_common(25),
        "enveda_26_details": env_rows,
        "elapsed_sec": round(time.time() - t0, 1),
    }

    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "failure_anatomy_np04.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Save full missed records cache into worktree build/ for fast Step 2 benchmarking
    cache_dir = OUT / "track2_mmp_edit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "misses_np04.json").write_text(json.dumps(missed_records, indent=2) + "\n", encoding="utf-8")
    (cache_dir / "detailed_misses_np04.json").write_text(json.dumps(detailed_rows, indent=2) + "\n", encoding="utf-8")

    print("\n=== FAILURE ANATOMY SUMMARY ===", flush=True)
    print("NP04 (all 307 misses):", json.dumps(report["all_np04_misses"], indent=2), flush=True)
    print("\nEnveda (26 misses):", json.dumps(report["enveda_misses"], indent=2), flush=True)
    print("\nTop Ref 1-cut ΔF (modcos>=0.45):", report["top_ref_1cut_delta_f_mc45"][:15], flush=True)
    print(f"Wrote {out_json} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
