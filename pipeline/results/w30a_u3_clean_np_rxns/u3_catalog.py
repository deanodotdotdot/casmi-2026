#!/usr/bin/env python3
"""Wave 30A — Strictly Unsupervised Arm A (Clean COCONUT MMP -> SMIRKS) & Arm B
(Biogenic Natural-Product 1-Step SMIRKS) Reaction Catalogs + Pure-RDKit Self-Test.

Zero-leakage guarantees:
  - 0 evaluation reads (`boardsim_ac`, `dev_2_3`, `Enveda`, `TIMS Bench`, `CASMI`, `sealed_1_3`).
  - Arm A reads ONLY `/home/dean/mass-spec/build/track2_mmp_edit/coconut_mmp_lib.json`
    (`zero_dev04_overlap: true`, `zero_final_slice_overlap: true`, `casmi_files_read: 0`).
  - Arm B defines chemically specific 1-step natural-product biochemical SMIRKS strictly
    disjoint from `w24b`'s `109` reactions (`67` VNG + `42` U2).
  - Every reaction in Arm A and Arm B is verified under pure RDKit (`MASS_SPEC_DISABLE_FAST_CHEM=1`)
    for exact formula conservation, exact mass delta, single neutral component, and sanitization.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MMP
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.virtual_np_grounded import Reaction, _delta
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS
from pipeline.results.w23b_mass_vnp_v3_reach.u2_reactions_catalog import NEW_NP_REACTIONS as W23B_U2_79

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
COCONUT_MMP_LIB = INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json"

_BAD_RGROUP_SMARTS = tuple(
    Chem.MolFromSmarts(s)
    for s in (
        "[O;X2]-[O;X2]",
        "[O;H1]-[C;X4]-[O;H1]",
        "[#6]=[#6]=[#6]",
        "[N]=[N+]=[N-]",
        "[#7]-[#8]",
        "[#16;X2]-[#8;X2]",
    )
)


def load_w24b_109_names_and_deltas() -> tuple[frozenset[str], frozenset[tuple[int, ...]]]:
    raw = json.loads((W24B_ASSETS / "rxn_logodds.json").read_text(encoding="utf-8"))
    names = {r.name for r in VNG.CURATED_REACTIONS}
    deltas = {r.delta for r in VNG.CURATED_REACTIONS}
    for rname, rmeta in (raw.get("u2_reactions") or {}).items():
        names.add(str(rname))
        deltas.add(tuple(int(x) for x in rmeta["delta"]))
    assert len(names) == 109, f"Expected 109 w24b reactions, got {len(names)}"
    return frozenset(names), frozenset(deltas)


# ---------------------------------------------------------------------------
# Exact-Valence 1-Cut R-Group <-> Pure-RDKit SMIRKS Converter
# ---------------------------------------------------------------------------

def rgroup_to_exact_smarts_and_rhs(r_smi: str) -> tuple[str, str, int, int] | None:
    """Convert a neutral 1-cut R-group SMILES (one `[*:1]` dummy) to:
      (lhs_exact_smarts, rhs_smiles_fragment, att_atomic_num, n_heavy_atoms)
    Rejects charged R-groups, radicals, unsupported elements, unstable moieties, or multi-cut fragments.
    """
    m = Chem.MolFromSmiles(r_smi)
    if m is None:
        return None
    dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return None
    d_idx = dummies[0]
    nbrs = m.GetAtomWithIdx(d_idx).GetNeighbors()
    if len(nbrs) != 1:
        return None
    att_idx = nbrs[0].GetIdx()
    if m.GetBondBetweenAtoms(d_idx, att_idx).GetBondType() != Chem.BondType.SINGLE:
        return None

    tot_q = 0
    n_heavy = 0
    for a in m.GetAtoms():
        if a.GetIdx() == d_idx:
            continue
        if a.GetNumRadicalElectrons() != 0:
            return None
        if a.GetSymbol() not in rules.INDEX:
            return None
        tot_q += a.GetFormalCharge()
        n_heavy += 1
    if tot_q != 0 or n_heavy < 1 or n_heavy > 24:
        return None
    for pat in _BAD_RGROUP_SMARTS:
        if pat is not None and m.HasSubstructMatch(pat):
            return None

    att_z = int(m.GetAtomWithIdx(att_idx).GetAtomicNum())

    # RHS SMILES fragment rooted at dummy atom -> exact valence & aromaticity preserved!
    m_rhs = Chem.Mol(m)
    m_rhs.GetAtomWithIdx(d_idx).SetAtomMapNum(0)
    try:
        rhs_full = Chem.MolToSmiles(m_rhs, rootedAtAtom=d_idx, isomericSmiles=False, canonical=True)
    except Exception:
        return None
    if not rhs_full.startswith("*"):
        return None
    rhs_frag = rhs_full[1:]
    if not rhs_frag:
        return None

    # Build exact-atom-environment LHS SMARTS via DFS from att_idx (skipping dummy d_idx)
    visited = {d_idx}
    parent_map: dict[int, int] = {}
    back_edges: list[tuple[int, int]] = []
    order: list[int] = []

    def dfs(u: int, p: int) -> None:
        visited.add(u)
        order.append(u)
        for nb in m.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if v == d_idx or v == p:
                continue
            if v in visited:
                if (v, u) not in back_edges and (u, v) not in back_edges:
                    back_edges.append((u, v))
            else:
                parent_map[v] = u
                dfs(v, u)

    dfs(att_idx, d_idx)

    ring_open: dict[int, list[tuple[int, int]]] = {u: [] for u in order}
    ring_close: dict[int, list[tuple[int, int]]] = {u: [] for u in order}
    for rnum, (u, v) in enumerate(back_edges, start=1):
        if order.index(v) < order.index(u):
            ring_open[v].append((rnum, u))
            ring_close[u].append((rnum, v))
        else:
            ring_open[u].append((rnum, v))
            ring_close[v].append((rnum, u))

    def atom_smarts(idx: int) -> str:
        a = m.GetAtomWithIdx(idx)
        z = a.GetAtomicNum()
        arom = "a" if a.GetIsAromatic() else "A"
        h = a.GetTotalNumHs()
        deg = a.GetDegree()  # heavy degree including dummy for att_idx -> exact in parent!
        q = a.GetFormalCharge()
        qstr = f"+{q}" if q >= 0 else f"{q}"
        rin = ";R" if a.IsInRing() else ";!R"
        return f"[#{z};{arom};H{h};D{deg};{qstr}{rin}]"

    def bond_smarts(u: int, v: int) -> str:
        bt = m.GetBondBetweenAtoms(u, v).GetBondType()
        if bt == Chem.BondType.AROMATIC:
            return ":"
        if bt == Chem.BondType.DOUBLE:
            return "="
        if bt == Chem.BondType.TRIPLE:
            return "#"
        return "-"

    def rtok(rnum: int) -> str:
        return str(rnum) if rnum < 10 else f"%{rnum}"

    def emit(u: int) -> str:
        s = atom_smarts(u)
        for rnum, _v in ring_open[u]:
            s += rtok(rnum)
        for rnum, v in ring_close[u]:
            bs = bond_smarts(u, v)
            s += ("" if bs == ":" else bs) + rtok(rnum)
        children = [nb.GetIdx() for nb in m.GetAtomWithIdx(u).GetNeighbors() if parent_map.get(nb.GetIdx()) == u]
        for i, ch in enumerate(children):
            bs = bond_smarts(u, ch)
            sub = bs + emit(ch)
            s += f"({sub})" if i < len(children) - 1 else sub
        return s

    return emit(att_idx), rhs_frag, att_z, n_heavy


def _join_rhs(anchor_rhs: str, rhs_frag: str) -> str:
    if rhs_frag.startswith(("-", "=", "#")):
        return f"{anchor_rhs}{rhs_frag}"
    return f"{anchor_rhs}-{rhs_frag}"


def build_arm_a_mmp_reactions(
    *,
    max_r_del: int = 800,
    max_h_add_oh_nh_ch_ar: int = 400,
    max_h_add_aliph_ch: int = 120,
    max_r_swap_nonzero: int = 1500,
    max_r_swap_delta0: int = 400,
    min_support_del: int = 15,
    min_support_hadd: int = 15,
    min_support_swap_nz: int = 150,
    min_support_swap_d0: int = 40,
) -> tuple[list[Reaction], dict[str, dict[str, Any]]]:
    """Convert strictly unsupervised clean COCONUT MMP transforms (`zero_dev04_overlap: true`,
    `zero_final_slice_overlap: true`, `casmi_files_read: 0`) into verified exact-formula SMIRKS."""
    raw = json.loads(COCONUT_MMP_LIB.read_text(encoding="utf-8"))
    prov = raw.get("provenance", {})
    assert prov.get("zero_dev04_overlap") is True, "MMP lib must have zero_dev04_overlap!"
    assert prov.get("zero_final_slice_overlap") is True, "MMP lib must have zero_final_slice_overlap!"
    assert int(prov.get("casmi_files_read", -1)) == 0, "MMP lib must have casmi_files_read == 0!"

    txs = raw["transforms"]
    rxns: list[Reaction] = []
    meta: dict[str, dict[str, Any]] = {}
    seen_smirks: set[str] = set()

    # 1. r_del (R1 -> [H]): specific substituent deletion, low fanout, huge 3B bridging power!
    r_dels = sorted([t for t in txs if t["type"] == "r_del" and int(t["count"]) >= min_support_del], key=lambda x: -int(x["count"]))
    for idx, t in enumerate(r_dels[:max_r_del]):
        r1 = str(t["r1"])
        d = tuple(int(x) for x in t["delta"])
        conv = rgroup_to_exact_smarts_and_rhs(r1)
        if conv is None:
            continue
        lhs1, _, att_z, n_h = conv
        # Anchor: if R1 attaches via O/N/S, anchor is C (avoids bogus O-O/N-O); if C, anchor is C/N/O
        anchor = "[#6;+0:1]" if att_z in (7, 8, 16) else "[#6,#7,#8;+0:1]"
        smirks = f"{anchor}-!@{lhs1}>>[*:1]"
        if smirks in seen_smirks:
            continue
        seen_smirks.add(smirks)
        rname = f"mmp_del_{idx:04d}"
        rxns.append(Reaction(rname, smirks, d, "mmp_r_del", 1, 6))
        meta[rname] = {
            "arm": "A_mmp",
            "mmp_type": "r_del",
            "mmp_count": int(t["count"]),
            "r1": r1,
            "r2": "[H]",
            "attach_env": "",
            "n_heavy_r1": n_h,
            "n_heavy_r2": 0,
        }

    # 2. h_add ([H] -> R2): controlled by attach_env (`OH`, `NH`, `cH`, and top `CH`)
    env_smirks = {
        "cH": ("[c;H1;+0:1]", "[c:1]", 6),
        "OH": ("[O;H1;+0;!$(O-C=O):1]", "[O:1]", 6),
        "NH": ("[N;H1,H2;+0;!$(N=*);!$(N-C=O):1]", "[N:1]", 6),
        "CH": ("[C;X4;H1,H2;+0;!$(C-[O,N,S]):1]", "[C:1]", 6),
        "SH": ("[S;H1;+0:1]", "[S:1]", 6),
    }
    h_adds_non_ch = sorted(
        [t for t in txs if t["type"] == "h_add" and t.get("attach_env") != "CH" and int(t["count"]) >= min_support_hadd],
        key=lambda x: -int(x["count"]),
    )[:max_h_add_oh_nh_ch_ar]
    h_adds_ch = sorted(
        [t for t in txs if t["type"] == "h_add" and t.get("attach_env") == "CH" and int(t["count"]) >= max(min_support_hadd, 100)],
        key=lambda x: -int(x["count"]),
    )[:max_h_add_aliph_ch]
    for idx, t in enumerate(h_adds_non_ch + h_adds_ch):
        r2 = str(t["r2"])
        env = str(t.get("attach_env", ""))
        if env not in env_smirks:
            continue
        d = tuple(int(x) for x in t["delta"])
        conv = rgroup_to_exact_smarts_and_rhs(r2)
        if conv is None:
            continue
        _, rhs2, att_z, n_h = conv
        # Chemical sanity: never attach O/N/S directly onto OH/NH/SH (prevents peroxides, N-O, N-N)
        if env in ("OH", "NH", "SH") and att_z in (7, 8, 16):
            continue
        lhs_a, rhs_a, max_p = env_smirks[env]
        smirks = f"{lhs_a}>>{_join_rhs(rhs_a, rhs2)}"
        if smirks in seen_smirks:
            continue
        seen_smirks.add(smirks)
        rname = f"mmp_add_{env.lower()}_{idx:04d}"
        rxns.append(Reaction(rname, smirks, d, f"mmp_h_add_{env.lower()}", 2, max_p))
        meta[rname] = {
            "arm": "A_mmp",
            "mmp_type": "h_add",
            "mmp_count": int(t["count"]),
            "r1": "[H]",
            "r2": r2,
            "attach_env": env,
            "n_heavy_r1": 0,
            "n_heavy_r2": n_h,
        }

    # 3. r_swap (R1 -> R2, both non-zero delta and delta=0 isomer swaps!)
    sw_nz = sorted(
        [t for t in txs if t["type"] == "r_swap" and any(x != 0 for x in t["delta"]) and int(t["count"]) >= min_support_swap_nz],
        key=lambda x: -int(x["count"]),
    )[:max_r_swap_nonzero]
    sw_d0 = sorted(
        [t for t in txs if t["type"] == "r_swap" and all(x == 0 for x in t["delta"]) and int(t["count"]) >= min_support_swap_d0],
        key=lambda x: -int(x["count"]),
    )[:max_r_swap_delta0]
    for tag, arr in (("swnz", sw_nz), ("swd0", sw_d0)):
        for idx, t in enumerate(arr):
            r1, r2 = str(t["r1"]), str(t["r2"])
            d = tuple(int(x) for x in t["delta"])
            c1 = rgroup_to_exact_smarts_and_rhs(r1)
            c2 = rgroup_to_exact_smarts_and_rhs(r2)
            if c1 is None or c2 is None:
                continue
            lhs1, _, att_z1, nh1 = c1
            _, rhs2, att_z2, nh2 = c2
            # If either R1 or R2 attaches via O/N/S, restrict anchor to C so we never create O-O or N-O!
            anchor = "[#6;+0:1]" if (att_z1 in (7, 8, 16) or att_z2 in (7, 8, 16)) else "[#6,#7,#8;+0:1]"
            smirks = f"{anchor}-!@{lhs1}>>{_join_rhs('[*:1]', rhs2)}"
            if smirks in seen_smirks:
                continue
            seen_smirks.add(smirks)
            rname = f"mmp_{tag}_{idx:04d}"
            rxns.append(Reaction(rname, smirks, d, f"mmp_{tag}", 1, 6))
            meta[rname] = {
                "arm": "A_mmp",
                "mmp_type": "r_swap_d0" if tag == "swd0" else "r_swap_nz",
                "mmp_count": int(t["count"]),
                "r1": r1,
                "r2": r2,
                "attach_env": "",
                "n_heavy_r1": nh1,
                "n_heavy_r2": nh2,
            }

    return rxns, meta


# ---------------------------------------------------------------------------
# Arm B: Comprehensive Biogenic Natural-Product 1-Step SMIRKS Catalog
# (Strictly disjoint from w24b's 109 reactions!)
# ---------------------------------------------------------------------------

def _mk_acyl_pair(
    base: str,
    acyl_rhs: str,
    acyl_lhs_smarts: str,
    delta_elems: dict[str, int],
    cat: str,
    *,
    do_o_fwd: bool = True,
    do_o_rev: bool = True,
    do_n_fwd: bool = False,
    do_n_rev: bool = False,
) -> list[Reaction]:
    out: list[Reaction] = []
    d_pos = _delta(**delta_elems)
    d_neg = _delta(**{k: -v for k, v in delta_elems.items()})
    if do_o_fwd:
        out.append(Reaction(f"bio_o_{base}", f"[O;H1;!$(O-C=O):1]>>[O:1]C(=O){acyl_rhs}", d_pos, cat, 2, 6))
    if do_o_rev:
        out.append(Reaction(f"bio_o_de{base}", f"[#6:1][O;X2:2]C(=O){acyl_lhs_smarts}>>[#6:1][O;H1:2]", d_neg, cat, 1, 6))
    if do_n_fwd:
        out.append(Reaction(f"bio_n_{base}", f"[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O){acyl_rhs}", d_pos, cat, 2, 6))
    if do_n_rev:
        out.append(Reaction(f"bio_n_de{base}", f"[#7:1]C(=O){acyl_lhs_smarts}>>[#7:1]", d_neg, cat, 1, 6))
    return out


def _acyl_from_rgroup(
    base: str,
    r_group_smi: str,
    cat: str,
    *,
    do_o_fwd: bool = True,
    do_o_rev: bool = True,
    do_n_fwd: bool = False,
    do_n_rev: bool = False,
) -> list[Reaction]:
    """Build exact-valence O-/N-acylation & deacylation pairs from the acyl-tail R-group `R-[*:1]`
    where the full ester is `X-C(=O)-R` (`delta = formula(C(=O)R) - H`)."""
    conv = rgroup_to_exact_smarts_and_rhs(r_group_smi)
    assert conv is not None, f"Bad acyl R-group for {base}: {r_group_smi}"
    lhs_r, rhs_r, _, _ = conv
    # Compute exact formula delta of adding `C(=O)-R` (replacing H on O or N):
    m = Chem.MolFromSmiles(f"OC(=O){rhs_r}" if not rhs_r.startswith("-") else f"OC(=O){rhs_r}")
    assert m is not None, f"Failed formula parse for {base}: OC(=O){rhs_r}"
    c_acid = VNG._mol_neutral_counts(m)
    assert c_acid is not None
    # Esterification loses H2O from (Parent-OH + HO-C(=O)R) -> net delta = acid - H2O
    d_vec = c_acid - np.asarray(_delta(H=2, O=1), dtype=np.int64)
    d_elems = {el: int(cnt) for el, cnt in zip(rules.ELEMENTS, d_vec.tolist()) if cnt != 0}
    rhs_join = rhs_r if rhs_r.startswith("-") else f"-{rhs_r}"
    return _mk_acyl_pair(
        base,
        rhs_join.lstrip("-") if not rhs_r.startswith("-") else rhs_r,
        f"-!@{lhs_r}",
        d_elems,
        cat,
        do_o_fwd=do_o_fwd,
        do_o_rev=do_o_rev,
        do_n_fwd=do_n_fwd,
        do_n_rev=do_n_rev,
    )


def _aa_cleave_pair(
    base: str,
    sidechain_rhs: str,
    delta_elems: dict[str, int],
    *,
    acid_conj_fwd: bool = False,
    amine_conj_fwd: bool = False,
) -> list[Reaction]:
    """Build exact-valence amino-acid amide cleavages (acid-AA -> acid & amine-AA -> amine)
    and optional forward conjugations. `sidechain_rhs` is R on `NH-CH(R)-COOH` or `C(=O)-CH(R)-NH2`."""
    d_pos = _delta(**delta_elems)
    d_neg = _delta(**{k: -v for k, v in delta_elems.items()})
    out: list[Reaction] = []
    # Use rgroup converter for exact-valence matching on the full AA residue!
    # Acid-side residue: `[*]-NH-CH(R)-C(=O)O` attached to `[C:1](=[O:2])`
    r_acid = f"[*:1]NC({sidechain_rhs})C(=O)O" if sidechain_rhs else "[*:1]NCC(=O)O"
    c_ac = rgroup_to_exact_smarts_and_rhs(r_acid)
    assert c_ac is not None, f"Bad acid AA {base}: {r_acid}"
    lhs_ac, rhs_ac, _, _ = c_ac
    out.append(Reaction(f"bio_acid_de{base}", f"[C:1](=[O:2])-!@{lhs_ac}>>[C:1](=[O:2])O", d_neg, "bio_aa_cleave", 1, 6))
    if acid_conj_fwd:
        out.append(Reaction(f"bio_acid_{base}", f"[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])-{rhs_ac}", d_pos, "bio_aa_conj", 2, 6))

    # Amine-side residue: `[*]-C(=O)-CH(R)-NH2` attached to `[#7:1]`
    r_am = f"[*:1]C(=O)C({sidechain_rhs})N" if sidechain_rhs else "[*:1]C(=O)CN"
    c_am = rgroup_to_exact_smarts_and_rhs(r_am)
    assert c_am is not None, f"Bad amine AA {base}: {r_am}"
    lhs_am, rhs_am, _, _ = c_am
    out.append(Reaction(f"bio_amine_de{base}", f"[#7:1]-!@{lhs_am}>>[#7:1]", d_neg, "bio_aa_cleave", 1, 6))
    if amine_conj_fwd:
        out.append(Reaction(f"bio_amine_{base}", f"[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]-{rhs_am}", d_pos, "bio_aa_conj", 2, 6))
    return out


def build_arm_b_bio_reactions() -> tuple[list[Reaction], dict[str, dict[str, Any]]]:
    """Comprehensive chemically specific biogenic 1-step natural-product SMIRKS bank strictly
    disjoint from `w24b`'s 109 reactions."""
    w24b_names, _ = load_w24b_109_names_and_deltas()
    rxns: list[Reaction] = []
    meta: dict[str, dict[str, Any]] = {}

    def _add(r: Reaction, family: str) -> None:
        if r.name in w24b_names or r.name in meta:
            return
        rxns.append(r)
        meta[r.name] = {"arm": "B_bio", "family": family, "category": r.category}

    # --- Family 1: All 37 W23B U2 reactions excluded by w24b's lo >= -3.5 & hits >= 1 filter ---
    for r in W23B_U2_79:
        if r.name not in w24b_names:
            _add(r, "u2_excluded_recheck")

    # --- Family 2: Missing Biogenic Phenolic / Aromatic / Heteroaromatic Acylations & Deacylations ---
    arom_acyls = [
        ("phydroxybenzoyl", "Oc1ccc([*:1])cc1", True, True, True, True),
        ("vanilloyl", "COc1cc([*:1])ccc1O", True, True, True, True),
        ("syringoyl", "COc1cc([*:1])cc(OC)c1O", True, True, False, True),
        ("protocatechuoyl", "Oc1ccc([*:1])cc1O", True, True, False, True),
        ("salicyloyl", "Oc1ccccc1[*:1]", True, True, True, True),
        ("veratroyl", "COc1ccc([*:1])cc1OC", True, True, False, True),
        ("trimethoxybenzoyl", "COc1cc([*:1])cc(OC)c1OC", True, True, False, True),
        ("anthraniloyl", "Nc1ccccc1[*:1]", True, True, True, True),
        ("nicotinoyl", "c1cc([*:1])cnc1", True, True, True, True),
        ("picolinoyl", "c1ccc([*:1])nc1", False, True, False, True),
        ("phenylacetyl", "c1ccc(C[*:1])cc1", True, True, True, True),
        ("phydroxyphenylacetyl", "Oc1ccc(C[*:1])cc1", True, True, True, True),
        ("dihydrocinnamoyl", "c1ccc(CC[*:1])cc1", True, True, False, True),
        ("dihydrocoumaroyl", "Oc1ccc(CC[*:1])cc1", True, True, False, True),
        ("dihydroferuloyl", "COc1cc(CC[*:1])ccc1O", True, True, False, True),
        ("dihydrocaffeoyl", "Oc1ccc(CC[*:1])cc1O", False, True, False, True),
        ("dimethoxycinnamoyl", "COc1ccc(C=C[*:1])cc1OC", True, True, False, True),
        ("methoxycinnamoyl", "COc1ccc(C=C[*:1])cc1", True, True, False, True),
        ("indole3acetyl", "c1ccc2[nH]cc(C[*:1])c2c1", False, True, False, True),
    ]
    for base, rsmi, of, orv, nf, nrv in arom_acyls:
        for r in _acyl_from_rgroup(base, rsmi, "bio_arom_acyl", do_o_fwd=of, do_o_rev=orv, do_n_fwd=nf, do_n_rev=nrv):
            _add(r, "arom_acyl")

    # Quinic / shikimic acid ester cleavages (chlorogenic acids & esters: R-C(=O)-O-quinate -> R-C(=O)OH!)
    c_quin = rgroup_to_exact_smarts_and_rhs("[*:1]OC1CC(O)(C(=O)O)CC(O)C1O")
    assert c_quin is not None
    _add(Reaction("bio_dequinoyl_ester", f"[C:1](=[O:2])-!@{c_quin[0]}>>[C:1](=[O:2])O", _delta(C=-7, H=-10, O=-5), "bio_arom_acyl", 1, 6), "arom_acyl")
    _add(Reaction("bio_quinoyl_ester", f"[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])-{c_quin[1]}", _delta(C=7, H=10, O=5), "bio_arom_acyl", 2, 6), "arom_acyl")

    # --- Family 3: Missing Dicarboxylic & Fatty Acylations / Deacylations + Chain Steps ---
    dicarb_fatty = [
        # Dicarboxylic acyls (very common in glycosides, flavonoids, terpenes!)
        ("succinyl", "O=C(O)CC[*:1]", True, True, True, True),
        ("glutaryl", "O=C(O)CCC[*:1]", True, True, False, True),
        ("hmg", "CC(O)(CC(=O)O)C[*:1]", True, True, False, True),
        ("oxalyl", "O=C(O)[*:1]", True, True, False, True),
        ("fumaryl", "O=C(O)C=C[*:1]", True, True, False, True),
        ("methylmalonyl", "CC(C(=O)O)[*:1]", False, True, False, True),
        ("methylglutaryl", "CC(CC(=O)O)C[*:1]", False, True, False, True),
        # Unsaturated / branched / hydroxy short-chain acyls
        ("crotonoyl", "CC=C[*:1]", True, True, False, True),
        ("methacryloyl", "C=C(C)[*:1]", True, True, False, True),
        ("3hydroxybutyryl", "CC(O)C[*:1]", True, True, True, True),
        ("2hydroxyisovaleryl", "CC(C)C(O)[*:1]", False, True, False, True),
        ("isocaproyl", "CC(C)CC[*:1]", True, True, False, True),
        # Medium & long fatty acyls (O- & N-acylation + surgical cleavages!)
        ("hexanoyl", "CCCCC[*:1]", True, True, True, True),
        ("octanoyl", "CCCCCCC[*:1]", True, True, True, True),
        ("decanoyl", "CCCCCCCCC[*:1]", True, True, True, True),
        ("lauroyl", "CCCCCCCCCCC[*:1]", True, True, True, True),
        ("myristoyl", "CCCCCCCCCCCCC[*:1]", True, True, True, True),
        ("palmitoyl", "CCCCCCCCCCCCCCC[*:1]", True, True, True, True),
        ("stearoyl", "CCCCCCCCCCCCCCCCC[*:1]", True, True, True, True),
        ("oleoyl", "CCCCCCCCC=CCCCCCCC[*:1]", True, True, True, True),
        ("linoleoyl", "CCCCCC=CCC=CCCCCCCC[*:1]", True, True, False, True),
        ("palmitoleoyl", "CCCCCCC=CCCCCCCC[*:1]", False, True, False, True),
        # N-malonylation (O-malonylation is already in VNG)
        ("malonyl", "O=C(O)C[*:1]", False, False, True, True),
    ]
    for base, rsmi, of, orv, nf, nrv in dicarb_fatty:
        for r in _acyl_from_rgroup(base, rsmi, "bio_fatty_acyl", do_o_fwd=of, do_o_rev=orv, do_n_fwd=nf, do_n_rev=nrv):
            _add(r, "dicarb_fatty_acyl")

    # Aliphatic chain transforms (internal +C1/-C1, internal +C2/-C2, +C4/-C4!)
    _add(Reaction("bio_chain_elongate_c1", "[#6;!R:1][CH2;!R:2][#6,#7,#8;!R:3]>>[#6:1][CH2:2]C[#6,#7,#8:3]", _delta(C=1, H=2), "bio_chain", 1, 6), "chain")
    _add(Reaction("bio_chain_shorten_c1", "[#6;!R:1][CH2;!R:2][CH2;!R][#6,#7,#8;!R:3]>>[#6:1][CH2:2][#6,#7,#8:3]", _delta(C=-1, H=-2), "bio_chain", 1, 6), "chain")
    _add(Reaction("bio_chain_elongate_c2_int", "[#6;!R:1][CH2;!R:2][CH2;!R:3][#6;!R:4]>>[#6:1][CH2:2]CC[CH2:3][#6:4]", _delta(C=2, H=4), "bio_chain", 1, 6), "chain")
    _add(Reaction("bio_chain_shorten_c2_int", "[#6;!R:1][CH2;!R:2][CH2;!R][CH2;!R][CH2;!R:3][#6;!R:4]>>[#6:1][CH2:2][CH2:3][#6:4]", _delta(C=-2, H=-4), "bio_chain", 1, 6), "chain")
    _add(Reaction("bio_chain_elongate_c4", "[#6;!R:1][CH2;!R:2][CH3:3]>>[#6:1][CH2:2]CCCC[CH3:3]", _delta(C=4, H=8), "bio_chain", 1, 6), "chain")
    _add(Reaction("bio_chain_shorten_c4", "[#6;!R:1][CH2;!R][CH2;!R][CH2;!R][CH2;!R][CH3:2]>>[#6:1][CH3:2]", _delta(C=-4, H=-8), "bio_chain", 1, 6), "chain")
    # Esterification / transesterification (Et, Pr, Bu esters!)
    _add(Reaction("bio_ester_ethylation", "[C:1](=[O:2])[O;H1:3]>>[C:1](=[O:2])[O:3]CC", _delta(C=2, H=4), "bio_ester", 1, 6), "chain")
    _add(Reaction("bio_ester_propylation", "[C:1](=[O:2])[O;H1:3]>>[C:1](=[O:2])[O:3]CCC", _delta(C=3, H=6), "bio_ester", 1, 6), "chain")
    _add(Reaction("bio_ester_depropylation", "[C:1](=[O:2])[O;X2:3][CH2][CH2][CH3]>>[C:1](=[O:2])[O;H1:3]", _delta(C=-3, H=-6), "bio_ester", 1, 6), "chain")
    _add(Reaction("bio_ester_butylation", "[C:1](=[O:2])[O;H1:3]>>[C:1](=[O:2])[O:3]CCCC", _delta(C=4, H=8), "bio_ester", 1, 6), "chain")
    _add(Reaction("bio_ester_debutylation", "[C:1](=[O:2])[O;X2:3][CH2][CH2][CH2][CH3]>>[C:1](=[O:2])[O;H1:3]", _delta(C=-4, H=-8), "bio_ester", 1, 6), "chain")

    # --- Family 4: Missing Glycosides, Acylated Sugars, Oligosaccharides, Phospholipids & Conjugates ---
    # Furanose pentosylation, N-glycosides (nucleosides/alkaloids), HexNAc, disaccharides, acylated-sugar cleavages!
    _add(Reaction("bio_o_pentosylation_fur", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(CO)C(O)C1O", _delta(C=5, H=8, O=4), "bio_glyco", 2, 6), "glyco")
    _add(Reaction("bio_n_hexosylation", "[#7;A;H1,H2;!$(N=*);!$(N-C=O):1]>>[#7;A:1]C1OC(CO)C(O)C(O)C1O", _delta(C=6, H=10, O=5), "bio_glyco", 2, 6), "glyco")
    _add(Reaction("bio_n_hexosylation_arom", "[n;H1:1]>>[n:1]C1OC(CO)C(O)C(O)C1O", _delta(C=6, H=10, O=5), "bio_glyco", 2, 6), "glyco")
    _add(Reaction("bio_n_dehexosylation", "[N;X3:1][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[N:1]", _delta(C=-6, H=-10, O=-5), "bio_glyco", 1, 6), "glyco")
    _add(Reaction("bio_n_dehexosylation_arom", "[n;X3:1][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[nH:1]", _delta(C=-6, H=-10, O=-5), "bio_glyco", 1, 6), "glyco")
    _add(Reaction("bio_n_ribosylation", "[n;H1:1]>>[n:1]C1OC(CO)C(O)C1O", _delta(C=5, H=8, O=4), "bio_glyco", 2, 6), "glyco")
    _add(Reaction("bio_n_deribosylation", "[n;X3:1][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[nH:1]", _delta(C=-5, H=-8, O=-4), "bio_glyco", 1, 6), "glyco")
    _add(Reaction("bio_n_deoxyribosylation", "[n;H1:1]>>[n:1]C1OC(CO)C(O)C1", _delta(C=5, H=8, O=3), "bio_glyco", 2, 6), "glyco")
    _add(Reaction("bio_n_dedeoxyribosylation", "[n;X3:1][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[CH2;R1]1>>[nH:1]", _delta(C=-5, H=-8, O=-3), "bio_glyco", 1, 6), "glyco")

    # Helper for O-sugar forward + surgical cleavage via exact-valence rgroup converter
    sugar_groups = [
        ("hexnac", "[*:1]C1OC(CO)C(O)C(O)C1NC(=O)C", True, True),
        ("primeverosyl", "[*:1]C1OC(COC2OCC(O)C(O)C2O)C(O)C(O)C1O", True, True),
        ("sambubiosyl", "[*:1]C1OC(CO)C(O)C(O)C1OC2OCC(O)C(O)C2O", True, True),
        ("dideoxyhexosyl", "[*:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O", False, True),
        ("diglucuronosyl", "[*:1]C1OC(C(=O)O)C(O)C(O)C1OC2OC(C(=O)O)C(O)C(O)C2O", False, True),
        ("methylhexosyl_4", "[*:1]C1OC(CO)C(OC)C(O)C1O", False, True),
        ("methylhexosyl_3", "[*:1]C1OC(CO)C(O)C(OC)C1O", False, True),
        ("methylhexosyl_6", "[*:1]C1OC(COC)C(O)C(O)C1O", False, True),
        ("6coumaroylhexosyl", "[*:1]C1OC(COC(=O)C=Cc2ccc(O)cc2)C(O)C(O)C1O", False, True),
        ("6caffeoylhexosyl", "[*:1]C1OC(COC(=O)C=Cc2ccc(O)c(O)c2)C(O)C(O)C1O", False, True),
        ("6feruloylhexosyl", "[*:1]C1OC(COC(=O)C=Cc2ccc(O)c(OC)c2)C(O)C(O)C1O", False, True),
        ("6galloylhexosyl", "[*:1]C1OC(COC(=O)c2cc(O)c(O)c(O)c2)C(O)C(O)C1O", False, True),
        ("6benzoylhexosyl", "[*:1]C1OC(COC(=O)c2ccccc2)C(O)C(O)C1O", False, True),
        ("2galloylhexosyl", "[*:1]C1OC(CO)C(O)C(O)C1OC(=O)c2cc(O)c(O)c(O)c2", False, True),
        ("apiosylhexosyl_16", "[*:1]C1OC(COC2OCC(O)(CO)C2O)C(O)C(O)C1O", False, True),
        ("apiosylhexosyl_12", "[*:1]C1OC(CO)C(O)C(O)C1OC2OCC(O)(CO)C2O", False, True),
        ("sulfohexosyl_6", "[*:1]C1OC(COS(=O)(=O)O)C(O)C(O)C1O", False, True),
        ("phosphohexosyl_6", "[*:1]C1OC(COP(=O)(O)O)C(O)C(O)C1O", False, True),
        ("c_deoxyhexosyl", "[*:1]C1OC(C)C(O)C(O)C1O", False, False),  # C-deglycosylation handled below
    ]
    for sname, s_rsmi, do_fwd, do_rev in sugar_groups:
        conv = rgroup_to_exact_smarts_and_rhs(s_rsmi)
        assert conv is not None, f"Bad sugar {sname}: {s_rsmi}"
        lhs_s, rhs_s, _, _ = conv
        d_s = MMP._rgroup_delta(s_rsmi)
        assert d_s is not None
        d_neg = tuple(-x for x in d_s)
        if sname == "c_deoxyhexosyl":
            _add(Reaction("bio_c_dedeoxyhexosylation", f"[c:1]-!@{lhs_s}>>[c:1]", d_neg, "bio_glyco", 1, 6), "glyco")
            continue
        if do_fwd:
            _add(Reaction(f"bio_o_{sname}", f"[O;H1;!$(O-C=O):1]>>[O:1]-{rhs_s}", d_s, "bio_glyco", 2, 6), "glyco")
        if do_rev:
            _add(Reaction(f"bio_o_de{sname}", f"[#6:1][O;X2:2]-!@{lhs_s}>>[#6:1][O;H1:2]", d_neg, "bio_glyco", 1, 6), "glyco")

    # Whole -O-glycosyloxy removal (removes the O AND the sugar in 1 step: aglycone lacks the OH!)
    for sname, rsmi in [
        ("ohexosyloxy", "[*:1]OC1OC(CO)C(O)C(O)C1O"),
        ("odeoxyhexosyloxy", "[*:1]OC1OC(C)C(O)C(O)C1O"),
        ("opentosyloxy_pyr", "[*:1]OC1OCC(O)C(O)C1O"),
        ("oglucuronosyloxy", "[*:1]OC1OC(C(=O)O)C(O)C(O)C1O"),
    ]:
        conv = rgroup_to_exact_smarts_and_rhs(rsmi)
        assert conv is not None
        d_s = MMP._rgroup_delta(rsmi)
        assert d_s is not None
        d_neg = tuple(-x for x in d_s)
        _add(Reaction(f"bio_de_{sname}", f"[#6;+0:1]-!@{conv[0]}>>[#6:1]", d_neg, "bio_glyco", 1, 6), "glyco")

    # Surgical 1-step sugar swaps (zero bloat: fire ONLY on pyranoses!)
    _add(Reaction("bio_swap_hex_to_pent", "[C;R1:1]1[O;R1:2][C;R1:3]([CH2][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][CH2:3][C:4](O)[C:5](O)[C:6]1O", _delta(C=-1, H=-2, O=-1), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_pent_to_hex", "[C;R1:1]1[O;R1:2][CH2;R1:3][C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3](CO)[C:4](O)[C:5](O)[C:6]1O", _delta(C=1, H=2, O=1), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_hex_to_deoxyhex", "[C;R1:1]1[O;R1:2][C;R1:3]([CH2:7][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH3:7])[C:4](O)[C:5](O)[C:6]1O", _delta(O=-1), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_deoxyhex_to_hex", "[C;R1:1]1[O;R1:2][C;R1:3]([CH3:7])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH2:7]O)[C:4](O)[C:5](O)[C:6]1O", _delta(O=1), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_deoxyhex_to_pent", "[C;R1:1]1[O;R1:2][C;R1:3]([CH3])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][CH2:3][C:4](O)[C:5](O)[C:6]1O", _delta(C=-1, H=-2), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_pent_to_deoxyhex", "[C;R1:1]1[O;R1:2][CH2;R1:3][C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3](C)[C:4](O)[C:5](O)[C:6]1O", _delta(C=1, H=2), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_hex_to_glca", "[C;R1:1]1[O;R1:2][C;R1:3]([CH2:7][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([C:7](=O)O)[C:4](O)[C:5](O)[C:6]1O", _delta(H=-2, O=1), "bio_sugar_swap", 1, 6), "glyco")
    _add(Reaction("bio_swap_glca_to_hex", "[C;R1:1]1[O;R1:2][C;R1:3]([C:7](=O)[O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH2:7]O)[C:4](O)[C:5](O)[C:6]1O", _delta(H=2, O=-1), "bio_sugar_swap", 1, 6), "glyco")

    # Phospholipid / headgroup / glycerol / sulfamate cleavages
    for hname, rsmi in [
        ("phosphoethanolamine", "[*:1]P(=O)(O)OCCN"),
        ("phosphocholine_zwit", "[*:1]P(=O)([O-])OCC[N+](C)(C)C"),
        ("methylphosphate", "[*:1]P(=O)(O)OC"),
        ("glycerolestery", "[*:1]CC(O)CO"),
    ]:
        conv = rgroup_to_exact_smarts_and_rhs(rsmi)
        if conv is None:
            continue
        d_s = MMP._rgroup_delta(rsmi)
        if d_s is None:
            continue
        d_neg = tuple(-x for x in d_s)
        _add(Reaction(f"bio_o_de{hname}", f"[#6:1][O;X2:2]-!@{conv[0]}>>[#6:1][O;H1:2]", d_neg, "bio_conjugate", 1, 6), "glyco")
    _add(Reaction("bio_n_sulfation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]S(=O)(=O)O", _delta(O=3, S=1), "bio_conjugate", 1, 6), "glyco")
    _add(Reaction("bio_n_desulfation", "[#7:1]S(=O)(=O)[O;H1]>>[#7:1]", _delta(O=-3, S=-1), "bio_conjugate", 1, 6), "glyco")
    _add(Reaction("bio_glycerol_ester_cleave", "[C:1](=[O:2])[O;X2][CH2][CH1]([O;H1])[CH2][O;H1]>>[C:1](=[O:2])O", _delta(C=-3, H=-6, O=-2), "bio_conjugate", 1, 6), "glyco")

    # --- Family 5: Terpenoid / Prenyl-Cyclization / Epoxide-Diol / Ring / CYP719A / P450 ---
    _add(Reaction("bio_c_farnesylation_arom", "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)CCC=C(C)C", _delta(C=15, H=24), "bio_terpene", 2, 6), "terpene_ring")
    _add(Reaction("bio_o_farnesylation", "[O;H1;!$(O-C=O):1]>>[O:1]CC=C(C)CCC=C(C)CCC=C(C)C", _delta(C=15, H=24), "bio_terpene", 2, 6), "terpene_ring")
    c_farn = rgroup_to_exact_smarts_and_rhs("[*:1]CC=C(C)CCC=C(C)CCC=C(C)C")
    assert c_farn is not None
    _add(Reaction("bio_defarnesylation", f"[c,O:1]-!@{c_farn[0]}>>[c,O:1]", _delta(C=-15, H=-24), "bio_terpene", 1, 6), "terpene_ring")
    c_gg = rgroup_to_exact_smarts_and_rhs("[*:1]CC=C(C)CCC=C(C)CCC=C(C)CCC=C(C)C")
    assert c_gg is not None
    _add(Reaction("bio_degeranylgeranylation", f"[c,O:1]-!@{c_gg[0]}>>[c,O:1]", _delta(C=-20, H=-32), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_n_prenylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]CC=C(C)C", _delta(C=5, H=8), "bio_terpene", 2, 6), "terpene_ring")
    _add(Reaction("bio_n_deprenylation", "[#7:1][CH2][CH1]=[C]([CH3])[CH3]>>[#7:1]", _delta(C=-5, H=-8), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_de_hydroxyprenyl", "[c,O:1][CH2][CH2][C]([O;H1])([CH3])[CH3]>>[c,O:1]", _delta(C=-5, H=-10, O=-1), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_de_dihydroxyprenyl", "[c,O:1][CH2][CH1]([O;H1])[C]([O;H1])([CH3])[CH3]>>[c,O:1]", _delta(C=-5, H=-10, O=-2), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_de_isopentyl", "[c,O:1][CH2][CH2][CH1]([CH3])[CH3]>>[c,O:1]", _delta(C=-5, H=-10), "bio_terpene", 1, 6), "terpene_ring")
    # Prenyl + ortho-phenol cyclizations (flavonoids/coumarins/xanthones — classic plant NP transformations!)
    _add(Reaction("bio_prenyl_to_chromene", "[c:1]([O;H1:2]):[c:3][CH2][CH1]=[C]([CH3])[CH3]>>[c:1]1:[c:3]C=CC(C)(C)[O:2]1", _delta(H=-2), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_chromene_to_prenyl", "[c:1]1:[c:3][CH1;R1]=[CH1;R1][C;R1]([CH3])([CH3])[O;R1:2]1>>[c:1]([O;H1:2]):[c:3]CC=C(C)C", _delta(H=2), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_prenyl_to_chroman", "[c:1]([O;H1:2]):[c:3][CH2][CH1]=[C]([CH3])[CH3]>>[c:1]1:[c:3]CCC(C)(C)[O:2]1", _delta(), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_chroman_to_prenyl", "[c:1]1:[c:3][CH2;R1][CH2;R1][C;R1]([CH3])([CH3])[O;R1:2]1>>[c:1]([O;H1:2]):[c:3]CC=C(C)C", _delta(), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_de_dimethylchromene", "[c:1]1:[c:3][CH1;R1]=[CH1;R1][C;R1]([CH3])([CH3])[O;R1:2]1>>[c:1]([O;H1:2]):[c:3]", _delta(C=-5, H=-6), "bio_terpene", 1, 6), "terpene_ring")
    _add(Reaction("bio_add_dimethylchromene", "[c:1]([O;H1:2]):[c;H1:3]>>[c:1]1:[c:3]C=CC(C)(C)[O:2]1", _delta(C=5, H=6), "bio_terpene", 2, 6), "terpene_ring")
    # Epoxide <-> 1,2-diol hydrolysis/cyclization
    _add(Reaction("bio_epoxide_to_diol", "[C;R1:1]1[O;X2;R1][C;R1:2]1>>[C:1](O)[C:2]O", _delta(H=2, O=1), "bio_ring", 1, 6), "terpene_ring")
    _add(Reaction("bio_diol_to_epoxide", "[C;X4;!$(C=O):1]([O;H1])-[C;X4;!$(C=O):2]([O;H1])>>[C:1]1O[C:2]1", _delta(H=-2, O=-1), "bio_ring", 2, 6), "terpene_ring")
    # Lactone / lactam ring closing (5 & 6 membered) + Baeyer-Villiger ketone <-> lactone
    _add(Reaction("bio_lactonization_5", "([C:1](=[O:2])[O;H1].[#6:3][#6:4][#6:5][O;H1:6])>>([C:1](=[O:2])[O:6][#6:5][#6:4][#6:3])", _delta(H=-2, O=-1), "bio_ring", 2, 4), "terpene_ring")
    _add(Reaction("bio_lactonization_6", "([C:1](=[O:2])[O;H1].[#6:3][#6:4][#6:5][#6:6][O;H1:7])>>([C:1](=[O:2])[O:7][#6:6][#6:5][#6:4][#6:3])", _delta(H=-2, O=-1), "bio_ring", 2, 4), "terpene_ring")
    _add(Reaction("bio_lactamization_5", "([C:1](=[O:2])[O;H1].[#6:3][#6:4][#6:5][N;H1,H2:6])>>([C:1](=[O:2])[N:6][#6:5][#6:4][#6:3])", _delta(H=-2, O=-1), "bio_ring", 2, 4), "terpene_ring")
    _add(Reaction("bio_bv_ketone_to_lactone", "([C;R:1](=[O:2])-[C;R;!a:3])>>([C:1](=[O:2])O[C:3])", _delta(O=1), "bio_ring", 2, 6), "terpene_ring")
    _add(Reaction("bio_lactone_to_ketone", "([C;R:1](=[O:2])[O;R;X2][C;R;!a:3])>>([C:1](=[O:2])[C:3])", _delta(O=-1), "bio_ring", 1, 6), "terpene_ring")
    # CYP719A Methylenedioxy (all 3 redox/methyl states: diol, methoxyphenol, dimethoxy!)
    _add(Reaction("bio_mdo_close_diol", "[c:1]([O;H1]):[c:2]([O;H1])>>[c:1]1O[CH2]O[c:2]1", _delta(C=1), "bio_cyp719", 1, 6), "terpene_ring")
    _add(Reaction("bio_mdo_open_diol", "[c:1]1[O;R1][CH2;R1][O;R1][c:2]1>>[c:1]([O;H1]):[c:2]([O;H1])", _delta(C=-1), "bio_cyp719", 1, 6), "terpene_ring")
    _add(Reaction("bio_mdo_close_ome_oh", "[c:1]([O;H1]):[c:2]O[CH3]>>[c:1]1O[CH2]O[c:2]1", _delta(H=-2), "bio_cyp719", 1, 6), "terpene_ring")
    _add(Reaction("bio_mdo_open_ome_oh", "[c:1]1[O;R1][CH2;R1][O;R1][c:2]1>>[c:1]([O;H1]):[c:2]OC", _delta(H=2), "bio_cyp719", 1, 6), "terpene_ring")
    _add(Reaction("bio_mdo_close_dime", "[c:1](O[CH3]):[c:2](O[CH3])>>[c:1]1O[CH2]O[c:2]1", _delta(C=-1, H=-4), "bio_cyp719", 1, 6), "terpene_ring")
    _add(Reaction("bio_mdo_open_dime", "[c:1]1[O;R1][CH2;R1][O;R1][c:2]1>>[c:1](OC):[c:2](OC)", _delta(C=1, H=4), "bio_cyp719", 1, 6), "terpene_ring")
    # Ring heteroatom swaps & double-bond shift (from clean COCONUT ring edit census!)
    _add(Reaction("bio_ring_o_to_ch2", "[#6;R:1][O;R;X2;!$(O-C=O)][#6;R:2]>>[#6:1][CH2][#6:2]", _delta(C=1, H=2, O=-1), "bio_ring", 1, 6), "terpene_ring")
    _add(Reaction("bio_ring_ch2_to_o", "[#6;R;!$(C=O):1][CH2;R;!$(C-[O,N,S])][#6;R;!$(C=O):2]>>[#6:1]O[#6:2]", _delta(C=-1, H=-2, O=1), "bio_ring", 2, 6), "terpene_ring")
    _add(Reaction("bio_ring_o_to_nh", "[#6;R:1][O;R;X2][#6;R:2]>>[#6:1][NH][#6:2]", _delta(H=1, N=1, O=-1), "bio_ring", 1, 6), "terpene_ring")
    _add(Reaction("bio_ring_nh_to_o", "[#6;R:1][NH;R;X3][#6;R:2]>>[#6:1]O[#6:2]", _delta(H=-1, N=-1, O=1), "bio_ring", 1, 6), "terpene_ring")
    _add(Reaction("bio_ring_db_shift", "[C;R;!a:1]=[C;R;!a:2]-[C;R;X4;H1,H2;!a:3]>>[C:1]-[C:2]=[C:3]", _delta(), "bio_ring", 2, 6), "terpene_ring")
    # P450 single-site multi-electron transforms & missing VNG67 inverses
    _add(Reaction("bio_methylene_to_carbonyl", "[C;X4;H2;!$(C-[O,N,S]);!$(C=*):1]>>[C:1]=O", _delta(H=-2, O=1), "bio_p450", 2, 8), "terpene_ring")
    _add(Reaction("bio_methyl_to_aldehyde", "[#6;!$(C=O):1][CH3:2]>>[#6:1][CH1:2]=O", _delta(H=-2, O=1), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_methyl_to_acid", "[#6;!$(C=O):1][CH3:2]>>[#6:1][C:2](=O)O", _delta(H=-2, O=2), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_acid_to_methyl", "[#6:1][C:2](=O)[O;H1]>>[#6:1][CH3:2]", _delta(H=2, O=-2), "bio_p450", 1, 6), "terpene_ring")
    _add(Reaction("bio_c_methylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]C", _delta(C=1, H=2), "bio_p450", 2, 8), "terpene_ring")
    _add(Reaction("bio_hydroxymethylation_arom", "[c;H1:1]>>[c:1]CO", _delta(C=1, H=2, O=1), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_o_formylation", "[O;H1;!$(O-C=O):1]>>[O:1]C=O", _delta(C=1, O=1), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_o_acetoxylation_arom", "[c;H1:1]>>[c:1]OC(=O)C", _delta(C=2, H=2, O=2), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_o_deacetoxylation", "[#6:1][O;X2]C(=O)[CH3]>>[#6:1]", _delta(C=-2, H=-2, O=-2), "bio_p450", 1, 6), "terpene_ring")
    _add(Reaction("bio_c_methoxycarbonylation", "[c;H1:1]>>[c:1]C(=O)OC", _delta(C=2, H=2, O=2), "bio_p450", 2, 6), "terpene_ring")
    _add(Reaction("bio_c_demethoxycarbonylation", "[#6:1]C(=O)O[CH3]>>[#6:1]", _delta(C=-2, H=-2, O=-2), "bio_p450", 1, 6), "terpene_ring")
    _add(Reaction("bio_ester_to_amide", "[C:1](=[O:2])[O;X2][CH3]>>[C:1](=[O:2])N", _delta(C=-1, H=-1, N=1, O=-1), "bio_amide", 1, 6), "terpene_ring")
    _add(Reaction("bio_amide_to_acid", "[C:1](=[O:2])[NH2]>>[C:1](=[O:2])O", _delta(H=-1, N=-1, O=1), "bio_amide", 1, 6), "terpene_ring")
    _add(Reaction("bio_acid_to_amide", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])N", _delta(H=1, N=1, O=-1), "bio_amide", 1, 6), "terpene_ring")
    _add(Reaction("bio_n_ethylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]CC", _delta(C=2, H=4), "bio_alkaloid", 2, 6), "terpene_ring")
    _add(Reaction("bio_n_deethylation", "[#7:1][CH2][CH3]>>[#7:1]", _delta(C=-2, H=-4), "bio_alkaloid", 1, 6), "terpene_ring")

    # --- Family 6: Missing Amino-Acid & Biogenic-Amine Conjugations & Surgical Cleavages ---
    aa_specs = [
        ("val", "C(C)C", dict(C=5, H=9, N=1, O=1), True, False),
        ("leu", "CC(C)C", dict(C=6, H=11, N=1, O=1), True, False),
        ("ile", "C(C)CC", dict(C=6, H=11, N=1, O=1), True, False),
        ("phe", "Cc1ccccc1", dict(C=9, H=9, N=1, O=1), True, False),
        ("tyr", "Cc1ccc(O)cc1", dict(C=9, H=9, N=1, O=2), True, False),
        ("trp", "Cc1c[nH]c2ccccc12", dict(C=11, H=10, N=2, O=1), True, False),
        ("ser", "CO", dict(C=3, H=5, N=1, O=2), True, False),
        ("thr", "C(C)O", dict(C=4, H=7, N=1, O=2), True, False),
        ("asp", "CC(=O)O", dict(C=4, H=5, N=1, O=3), True, False),
        ("asn", "CC(=O)N", dict(C=4, H=6, N=2, O=2), False, False),
        ("gln", "CCC(=O)N", dict(C=5, H=8, N=2, O=2), False, False),
        ("lys", "CCCCN", dict(C=6, H=12, N=2, O=1), False, False),
        ("met", "CCSC", dict(C=5, H=9, N=1, O=1, S=1), False, False),
        ("his", "Cc1c[nH]cn1", dict(C=6, H=7, N=3, O=1), False, False),
    ]
    for base, sc, de, af, amf in aa_specs:
        for r in _aa_cleave_pair(base, sc, de, acid_conj_fwd=af, amine_conj_fwd=amf):
            _add(r, "aa_peptide")
    # Proline (cyclic secondary amine!)
    c_pro_ac = rgroup_to_exact_smarts_and_rhs("[*:1]N1CCCC1C(=O)O")
    c_pro_am = rgroup_to_exact_smarts_and_rhs("[*:1]C(=O)C1CCCN1")
    assert c_pro_ac is not None and c_pro_am is not None
    _add(Reaction("bio_acid_depro", f"[C:1](=[O:2])-!@{c_pro_ac[0]}>>[C:1](=[O:2])O", _delta(C=-5, H=-7, N=-1, O=-1), "bio_aa_cleave", 1, 6), "aa_peptide")
    _add(Reaction("bio_acid_pro", f"[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])-{c_pro_ac[1]}", _delta(C=5, H=7, N=1, O=1), "bio_aa_conj", 2, 6), "aa_peptide")
    _add(Reaction("bio_amine_depro", f"[#7:1]-!@{c_pro_am[0]}>>[#7:1]", _delta(C=-5, H=-7, N=-1, O=-1), "bio_aa_cleave", 1, 6), "aa_peptide")

    # Biogenic amine amide conjugations & cleavages (acid + amine -> amide, e.g. hydroxycinnamoyl-tyramine/tryptamine/ethanolamine!)
    bio_amines = [
        ("tyramine", "[*:1]NCCc1ccc(O)cc1", True),
        ("tryptamine", "[*:1]NCCc1c[nH]c2ccccc12", True),
        ("phenethylamine", "[*:1]NCCc1ccccc1", True),
        ("dopamine", "[*:1]NCCc1ccc(O)c(O)c1", False),
        ("serotonin", "[*:1]NCCc1c[nH]c2ccc(O)cc12", False),
        ("ethanolamine", "[*:1]NCCO", True),
        ("putrescine", "[*:1]NCCCCN", True),
        ("agmatine", "[*:1]NCCCCNC(=N)N", False),
        ("histamine", "[*:1]NCCc1c[nH]cn1", False),
        ("gaba", "[*:1]NCCCC(=O)O", True),
        ("beta_alanine", "[*:1]NCCC(=O)O", True),
    ]
    for aname, rsmi, do_fwd in bio_amines:
        conv = rgroup_to_exact_smarts_and_rhs(rsmi)
        assert conv is not None, f"Bad bio_amine {aname}: {rsmi}"
        d_r = MMP._rgroup_delta(rsmi)
        assert d_r is not None
        # Replacing -OH on C(=O)OH with -NHR: delta = delta(R) - (O+H) + H = delta(R) - O
        d_pos = tuple(int(x) for x in (np.asarray(d_r, dtype=np.int64) - np.asarray(_delta(O=1), dtype=np.int64)).tolist())
        d_neg = tuple(-x for x in d_pos)
        _add(Reaction(f"bio_acid_de{aname}", f"[C:1](=[O:2])-!@{conv[0]}>>[C:1](=[O:2])O", d_neg, "bio_amine_cleave", 1, 6), "aa_peptide")
        if do_fwd:
            _add(Reaction(f"bio_acid_{aname}", f"[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])-{conv[1]}", d_pos, "bio_amine_conj", 2, 6), "aa_peptide")

    # --- Family 7: Halogen / Heteroatom / Benzyl / Alkaloid / C-Acyl Transforms ---
    _add(Reaction("bio_iodination_arom", "[c;H1:1]>>[c:1]I", _delta(H=-1, I=1), "bio_halogen", 2, 6), "heteroatom")
    _add(Reaction("bio_deiodination_arom", "[c:1]I>>[c:1]", _delta(H=1, I=-1), "bio_halogen", 1, 6), "heteroatom")
    _add(Reaction("bio_c_acetylation_arom", "[c;H1:1]>>[c:1]C(=O)C", _delta(C=2, H=2, O=1), "bio_acyl", 2, 6), "heteroatom")
    _add(Reaction("bio_c_deacetylation", "[#6:1]C(=O)[CH3]>>[#6:1]", _delta(C=-2, H=-2, O=-1), "bio_acyl", 1, 6), "heteroatom")
    _add(Reaction("bio_s_deoxidation_sulfone", "[#16;X4:1](=[O:2])=O>>[#16:1]=[O:2]", _delta(O=-1), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_o_benzylation", "[O;H1;!$(O-C=O):1]>>[O:1]Cc1ccccc1", _delta(C=7, H=6), "bio_alkaloid", 2, 6), "heteroatom")
    _add(Reaction("bio_o_debenzylation", "[#6:1][O;X2:2][CH2]c1ccccc1>>[#6:1][O;H1:2]", _delta(C=-7, H=-6), "bio_alkaloid", 1, 6), "heteroatom")
    _add(Reaction("bio_n_benzylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]Cc1ccccc1", _delta(C=7, H=6), "bio_alkaloid", 2, 6), "heteroatom")
    _add(Reaction("bio_n_debenzylation_alkyl", "[#7:1][CH2]c1ccccc1>>[#7:1]", _delta(C=-7, H=-6), "bio_alkaloid", 1, 6), "heteroatom")
    _add(Reaction("bio_o_demethoxymethylation", "[#6:1][O;X2:2][CH2]O[CH3]>>[#6:1][O;H1:2]", _delta(C=-2, H=-4, O=-1), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_denitration_arom", "[c:1][N+](=O)[O-]>>[c:1]", _delta(H=1, N=-1, O=-2), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_decyanation", "[#6:1]C#N>>[#6:1]", _delta(C=-1, H=1, N=-1), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_n_methyl_amide_hydrolysis", "[C:1](=[O:2])[NH1][CH3]>>[C:1](=[O:2])O", _delta(C=-1, H=-3, N=-1, O=1), "bio_amide", 1, 6), "heteroatom")
    _add(Reaction("bio_o_deisopropylation", "[#6:1][O;X2:2][CH1]([CH3])[CH3]>>[#6:1][O;H1:2]", _delta(C=-3, H=-6), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_o_depropylation", "[#6:1][O;X2:2][CH2][CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-3, H=-6), "bio_hetero", 1, 6), "heteroatom")
    _add(Reaction("bio_o_debutylation", "[#6:1][O;X2:2][CH2][CH2][CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-4, H=-8), "bio_hetero", 1, 6), "heteroatom")

    return rxns, meta


def self_test_catalog(rxns: list[Reaction], meta: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Verify EVERY reaction compiles, fires on a real valid test molecule, produces valid
    sanitized canonical SMILES, and conserves exact formula & exact mass under pure RDKit."""
    from rdkit.Chem import AllChem

    # Base diverse scaffolds for Arm B + general reactions
    base_scaffolds = [
        "Oc1ccc(CC(=O)O)cc1",
        "NCCc1ccc(O)cc1",
        "CCCCCC(=O)O",
        "CCCCCCCCC(=O)O",
        "Cc1ccc(O)c(O)c1",
        "COc1ccc(O)c(OC)c1",
        "COc1ccccc1OC",
        "c1cc2OCOc2cc1C(=O)O",
        "CC(C)=CCc1ccc(O)cc1O",
        "c1ccc2[nH]ccc2c1",
        "OCC1OC(Nc2ccccc2)C(O)C(O)C1O",
        "CC1(C)C=Cc2ccccc2O1",
        "CC1(C)CCc2ccccc2O1",
        "CC1OC1CC(O)C(O)C",
        "O=C(O)CCCC(O)C",
        "O=C(O)CCC(O)C",
        "O=C(O)CCCN",
        "O=C1CCCCC1",
        "O=C1CCCCO1",
        "O=C1CCCN1C",
        "C1COCC1",
        "C1CNCC1",
        "CC1=CCCC1",
        "c1ccncc1C",
        "CS(=O)(=O)Cc1ccccc1",
        "C[S](=O)Cc1ccccc1",
        "Cc1ccc(I)cc1Br",
        "CC(=O)c1ccc(OC(=O)C)cc1",
        "COC(=O)c1ccc(O)cc1",
        "CCCOC(=O)c1ccccc1",
        "CCCCOC(=O)c1ccccc1",
        "NC(=O)c1ccccc1",
        "CNC(=O)c1ccccc1",
        "CCNc1ccccc1",
        "O=C(O)CC(=O)Nc1ccccc1",
        "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "OC1COC(Oc2ccccc2)C(O)C1O",
        "O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O",
        "OCC1OC(n2ccc3ccccc32)C(O)C(O)C1O",
        "OCC1OC(n2ccc3ccccc32)C(O)C1O",
        "OCC1OC(n2ccc3ccccc32)CC1O",
        "OCC(O)COC(=O)CCC",
        "O=S(=O)(O)Nc1ccccc1",
        "O=[N+]([O-])c1ccccc1C#N",
        "COc1ccc(OCc2ccccc2)cc1",
        "c1ccc(CNc2ccccc2)cc1",
        "COCOc1ccccc1",
        "CC(C)Oc1ccccc1",
        "CCCOc1ccccc1",
        "CCCCOc1ccccc1",
        "CC(C)(O)CCc1ccccc1",
        "CC(C)(O)C(O)Cc1ccccc1",
        "CC(C)CCc1ccccc1",
        "CC(C)=CCNc1ccccc1",
        # Reverse substrates for W23B excluded U2 reactions
        "O=C(C=Cc1ccc(O)cc1)NCCc1ccccc1",
        "O=C(C=Cc1ccc(O)c(O)c1)NCCc1ccccc1",
        "COc1cc(C=CC(=O)NCCc2ccccc2)ccc1O",
        "O=C(O)CC(=O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "O=C(NCCS(=O)(=O)O)c1ccccc1",
        "NCC(=O)Nc1ccccc1",
        "NC(CCC(=O)Nc1ccccc1)C(=O)O",
        "O=C(C1CCCN1)Nc1ccccc1",
        "O=C(O)C1CCCN1C(=O)c1ccccc1",
    ]
    parsed_base = []
    for s in base_scaffolds:
        m = VNG._prepare_parent_mol(s)
        if m is not None:
            c = VNG._mol_neutral_counts(m)
            if c is not None:
                parsed_base.append((m, c))

    n_ok = 0
    failed: list[tuple[str, str]] = []
    max_mass_err = 0.0

    for rxn in rxns:
        try:
            comp = AllChem.ReactionFromSmarts(rxn.smirks)
            comp.Initialize()
        except Exception as exc:
            failed.append((rxn.name, f"compile_err:{exc}"))
            continue

        d_arr = np.asarray(rxn.delta, dtype=np.int64)
        d_mass = float(d_arr.astype(np.float64) @ rules.MASSES)

        # Build targeted synthetic test molecule if possible (guarantees firing check for every cleavage/swap!)
        cand_mols: list[tuple[Any, np.ndarray]] = []
        rm = (meta or {}).get(rxn.name, {})
        if rm.get("arm") == "A_mmp":
            if rm["mmp_type"] in ("r_del", "r_swap_nz", "r_swap_d0"):
                m_syn = MMP._stitch_context_and_rgroup("c1ccc([*:1])cc1", rm["r1"])
                if m_syn is not None:
                    c_syn = VNG._mol_neutral_counts(m_syn)
                    if c_syn is not None:
                        cand_mols.append((m_syn, c_syn))
            else:
                env_s = {"cH": "c1ccccc1", "CH": "C1CCCCC1", "OH": "Oc1ccccc1", "NH": "Nc1ccccc1", "SH": "Sc1ccccc1"}.get(rm.get("attach_env", ""), "c1ccccc1")
                m_syn = VNG._prepare_parent_mol(env_s)
                if m_syn is not None:
                    c_syn = VNG._mol_neutral_counts(m_syn)
                    if c_syn is not None:
                        cand_mols.append((m_syn, c_syn))
        else:
            # Synthesize exact substrate from SMIRKS LHS if needed, plus try base_scaffolds
            cand_mols.extend(parsed_base)
            # For bio reverse acyl/sugar/aa/amine reactions, also synthesize a targeted substrate by swapping LHS/RHS
            lhs_part, rhs_part = rxn.smirks.split(">>")
            if "-!@" in lhs_part:
                # Extract the R-group from matching forward or directly test by building from LHS!
                # Actually let's check if any base scaffold fires first; if not, synthesize below!
                pass

        fired_prods = 0
        for pmol, pc in cand_mols:
            tc = pc + d_arr
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            outs = VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=4)
            for osmi in outs:
                om = Chem.MolFromSmiles(osmi)
                assert om is not None, f"{rxn.name} emitted invalid SMILES {osmi}"
                oc = VNG._mol_neutral_counts(om)
                assert oc is not None and np.array_equal(oc, tc), f"{rxn.name} formula mismatch!"
                m_err = abs(float(oc.astype(np.float64) @ rules.MASSES) - (float(pc.astype(np.float64) @ rules.MASSES) + d_mass))
                if m_err > max_mass_err:
                    max_mass_err = m_err
                fired_prods += 1
            if fired_prods > 0:
                break

        # If a curated bio reverse reaction didn't match base_scaffolds, synthesize its exact substrate via forward partner or reverse SMIRKS!
        if fired_prods == 0 and rm.get("arm") == "B_bio":
            # Try synthesizing substrate directly from the known structural templates
            syn_smis = _synthesize_bio_substrate(rxn.name)
            for ss in syn_smis:
                pmol = VNG._prepare_parent_mol(ss)
                if pmol is None:
                    continue
                pc = VNG._mol_neutral_counts(pmol)
                if pc is None:
                    continue
                tc = pc + d_arr
                if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                    continue
                outs = VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=4)
                for osmi in outs:
                    om = Chem.MolFromSmiles(osmi)
                    assert om is not None
                    oc = VNG._mol_neutral_counts(om)
                    assert oc is not None and np.array_equal(oc, tc)
                    m_err = abs(float(oc.astype(np.float64) @ rules.MASSES) - (float(pc.astype(np.float64) @ rules.MASSES) + d_mass))
                    if m_err > max_mass_err:
                        max_mass_err = m_err
                    fired_prods += 1
                if fired_prods > 0:
                    break

        if fired_prods > 0:
            n_ok += 1
        else:
            failed.append((rxn.name, f"never_fired smirks={rxn.smirks[:90]}"))

    return {
        "n_total": len(rxns),
        "n_passed": n_ok,
        "n_failed": len(failed),
        "max_mass_err_da": max_mass_err,
        "failed": failed[:25],
    }


def _synthesize_bio_substrate(rname: str) -> list[str]:
    """Deterministic small organic test substrates for bio cleavage self-testing."""
    acyl_tails = {
        "phydroxybenzoyl": "c1ccc(O)cc1",
        "vanilloyl": "c1ccc(O)c(OC)c1",
        "syringoyl": "c1cc(OC)c(O)c(OC)c1",
        "protocatechuoyl": "c1ccc(O)c(O)c1",
        "salicyloyl": "c1ccccc1O",
        "veratroyl": "c1ccc(OC)c(OC)c1",
        "trimethoxybenzoyl": "c1cc(OC)c(OC)c(OC)c1",
        "anthraniloyl": "c1ccccc1N",
        "nicotinoyl": "c1cccnc1",
        "picolinoyl": "c1ccccn1",
        "phenylacetyl": "Cc1ccccc1",
        "phydroxyphenylacetyl": "Cc1ccc(O)cc1",
        "dihydrocinnamoyl": "CCc1ccccc1",
        "dihydrocoumaroyl": "CCc1ccc(O)cc1",
        "dihydroferuloyl": "CCc1ccc(O)c(OC)c1",
        "dihydrocaffeoyl": "CCc1ccc(O)c(O)c1",
        "dimethoxycinnamoyl": "C=Cc1ccc(OC)c(OC)c1",
        "methoxycinnamoyl": "C=Cc1ccc(OC)cc1",
        "indole3acetyl": "Cc1c[nH]c2ccccc12",
        "succinyl": "CCC(=O)O",
        "glutaryl": "CCCC(=O)O",
        "hmg": "CC(C)(O)CC(=O)O",
        "oxalyl": "C(=O)O",
        "fumaryl": "C=CC(=O)O",
        "methylmalonyl": "C(C)C(=O)O",
        "methylglutaryl": "CC(C)CC(=O)O",
        "crotonoyl": "C=CC",
        "methacryloyl": "C(C)=C",
        "3hydroxybutyryl": "CC(O)C",
        "2hydroxyisovaleryl": "C(O)C(C)C",
        "isocaproyl": "CCC(C)C",
        "hexanoyl": "CCCCC",
        "octanoyl": "CCCCCCC",
        "decanoyl": "CCCCCCCCC",
        "lauroyl": "CCCCCCCCCCC",
        "myristoyl": "CCCCCCCCCCCCC",
        "palmitoyl": "CCCCCCCCCCCCCCC",
        "stearoyl": "CCCCCCCCCCCCCCCCC",
        "oleoyl": "CCCCCCCC=CCCCCCCCC",
        "linoleoyl": "CCCCCCCC=CCC=CCCCCC",
        "palmitoleoyl": "CCCCCCCC=CCCCCCC",
        "malonyl": "CC(=O)O",
    }
    for k, tail in acyl_tails.items():
        if rname == f"bio_o_de{k}":
            return [f"O=C({tail})Oc1ccccc1"]
        if rname == f"bio_n_de{k}":
            return [f"O=C({tail})Nc1ccccc1"]

    sugar_map = {
        "hexnac": "CC(=O)NC1C(O)C(O)C(CO)OC1Oc1ccccc1",
        "primeverosyl": "OC1COC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C(O)C1O",
        "sambubiosyl": "OC1COC(OC2C(O)C(O)C(CO)OC2Oc2ccccc2)C(O)C1O",
        "dideoxyhexosyl": "CC1OC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C(O)C(O)C1O",
        "diglucuronosyl": "O=C(O)C1OC(OC2C(O)C(O)C(C(=O)O)OC2Oc2ccccc2)C(O)C(O)C1O",
        "methylhexosyl_4": "COC1C(O)C(O)C(Oc2ccccc2)OC1CO",
        "methylhexosyl_3": "COC1C(O)C(CO)OC(Oc2ccccc2)C1O",
        "methylhexosyl_6": "COCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "6coumaroylhexosyl": "O=C(C=Cc1ccc(O)cc1)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "6caffeoylhexosyl": "O=C(C=Cc1ccc(O)c(O)c1)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "6feruloylhexosyl": "COc1cc(C=CC(=O)OCC2OC(Oc3ccccc3)C(O)C(O)C2O)ccc1O",
        "6galloylhexosyl": "O=C(OCC1OC(Oc2ccccc2)C(O)C(O)C1O)c1cc(O)c(O)c(O)c1",
        "6benzoylhexosyl": "O=C(OCC1OC(Oc2ccccc2)C(O)C(O)C1O)c1ccccc1",
        "2galloylhexosyl": "O=C(OC1C(O)C(O)C(CO)OC1Oc1ccccc1)c1cc(O)c(O)c(O)c1",
        "apiosylhexosyl_16": "OCC1(O)COC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C1O",
        "apiosylhexosyl_12": "OCC1(O)COC(OC2C(O)C(O)C(CO)OC2Oc2ccccc2)C1O",
        "sulfohexosyl_6": "O=S(=O)(O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "phosphohexosyl_6": "O=P(O)(O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
        "phosphoethanolamine": "NCCOP(=O)(O)Oc1ccccc1",
        "phosphocholine_zwit": "C[N+](C)(C)CCOP(=O)([O-])Oc1ccccc1",
        "methylphosphate": "COP(=O)(O)Oc1ccccc1",
        "glycerolestery": "OCC(O)COc1ccccc1",
    }
    for k, smi in sugar_map.items():
        if rname == f"bio_o_de{k}":
            return [smi]

    special = {
        "bio_dequinoyl_ester": ["O=C(c1ccccc1)OC1CC(O)(C(=O)O)CC(O)C1O"],
        "bio_c_dedeoxyhexosylation": ["CC1OC(c2ccccc2)C(O)C(O)C1O"],
        "bio_de_ohexosyloxy": ["OCC1OC(Oc2ccccc2)C(O)C(O)C1O"],
        "bio_de_odeoxyhexosyloxy": ["CC1OC(Oc2ccccc2)C(O)C(O)C1O"],
        "bio_de_opentosyloxy_pyr": ["OC1COC(Oc2ccccc2)C(O)C1O"],
        "bio_de_oglucuronosyloxy": ["O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O"],
        "bio_defarnesylation": ["CC(C)=CCCC(C)=CCCC(C)=CCc1ccccc1"],
        "bio_degeranylgeranylation": ["CC(C)=CCCC(C)=CCCC(C)=CCCC(C)=CCc1ccccc1"],
    }
    if rname in special:
        return special[rname]

    aa_sc = {
        "val": "C(C)C", "leu": "CC(C)C", "ile": "C(C)CC", "phe": "Cc1ccccc1",
        "tyr": "Cc1ccc(O)cc1", "trp": "Cc1c[nH]c2ccccc12", "ser": "CO", "thr": "C(C)O",
        "asp": "CC(=O)O", "asn": "CC(=O)N", "gln": "CCC(=O)N", "lys": "CCCCN",
        "met": "CCSC", "his": "Cc1c[nH]cn1",
    }
    for k, sc in aa_sc.items():
        if rname == f"bio_acid_de{k}":
            return [f"O=C(c1ccccc1)NC({sc})C(=O)O"]
        if rname == f"bio_amine_de{k}":
            return [f"NC({sc})C(=O)Nc1ccccc1"]

    am_smi = {
        "tyramine": "NCCc1ccc(O)cc1",
        "tryptamine": "NCCc1c[nH]c2ccccc12",
        "phenethylamine": "NCCc1ccccc1",
        "dopamine": "NCCc1ccc(O)c(O)c1",
        "serotonin": "NCCc1c[nH]c2ccc(O)cc12",
        "ethanolamine": "NCCO",
        "putrescine": "NCCCCN",
        "agmatine": "NCCCCNC(=N)N",
        "histamine": "NCCc1c[nH]cn1",
        "gaba": "NCCCC(=O)O",
        "beta_alanine": "NCCC(=O)O",
    }
    for k, asmi in am_smi.items():
        if rname == f"bio_acid_de{k}":
            return [f"O=C(c1ccccc1){asmi}"]

    return []


def main() -> int:
    arm_a, meta_a = build_arm_a_mmp_reactions()
    arm_b, meta_b = build_arm_b_bio_reactions()
    print(f"Built Arm A (unsupervised MMP SMIRKS): {len(arm_a)} reactions", flush=True)
    print(f"Built Arm B (biogenic NP SMIRKS):      {len(arm_b)} reactions", flush=True)

    res_a = self_test_catalog(arm_a, meta_a)
    print(f"Arm A pure-RDKit self-test: {res_a['n_passed']}/{res_a['n_total']} PASSED (max_mass_err={res_a['max_mass_err_da']:.2e})", flush=True)
    if res_a["failed"]:
        print("  Arm A fails:", res_a["failed"][:10], flush=True)

    res_b = self_test_catalog(arm_b, meta_b)
    print(f"Arm B pure-RDKit self-test: {res_b['n_passed']}/{res_b['n_total']} PASSED (max_mass_err={res_b['max_mass_err_da']:.2e})", flush=True)
    if res_b["failed"]:
        print("  Arm B fails:", res_b["failed"][:10], flush=True)

    assert res_a["n_failed"] == 0, f"Arm A had {res_a['n_failed']} failures!"
    assert res_b["n_failed"] == 0, f"Arm B had {res_b['n_failed']} failures!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
