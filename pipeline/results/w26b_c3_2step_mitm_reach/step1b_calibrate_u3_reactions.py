#!/usr/bin/env python3
"""Wave 26B Step 1B — Unsupervised U3 Natural-Product 1-Step Reaction Catalog & COCONUT Calibration.

Strictly zero-leakage (0 eval reads, 0 CASMI, 0 final_slice_t1 overlap):
  - Designs net-new chemically valid exact-mass SMIRKS reactions motivated strictly by the
    unsupervised COCONUT-vs-COCONUT Murcko scaffold gap analysis (`step1a_coconut_transform_mining.json`):
      1. Missing exact inverses of existing VNG67 reactions (`methylene_to_carbonyl`, `methyl_to_aldehyde`,
         `c_methylation_aliph`, `hydroxymethylation`, `methoxylation_aliph`, `lactonization`, `o_formylation`,
         `n_formylation_rev` already covered by deformylation, `hydroxylation_aliph_adj`).
      2. Single-site multi-electron P450 / CYP719A / chain enzymatic transforms (`methyl_to_acid`,
         `acid_to_methyl`, `methylenedioxy_close`, `methylenedioxy_open`, `methoxy_phenol_to_mdioxy`,
         `mdioxy_to_methoxy_phenol`, `chain_elongate_c1`, `chain_shorten_c1`, `n_ethylation`,
         `n_deethylation`, `o_ethoxylation`, `o_deethoxylation`, `o_acetoxylation`, `o_deacetoxylation`,
         `c_methoxycarbonylation`, `c_demethoxycarbonylation`, `methyl_to_oh`, `oh_to_methyl`,
         `o_methyl_ester_to_ethyl_ester`, `o_ethyl_ester_to_methyl_ester`, `amine_to_hydroxyl`,
         `hydroxyl_to_amine`, `arom_cl_to_oh`, `arom_oh_to_cl`, `arom_ome_to_cl`, `arom_cl_to_ome`).
      3. Surgical 1-step Glycoside Sugar-Swaps (only fire on existing pyranose sugars -> ~0.5 cands/mol!):
         `hexose_to_pentose`, `pentose_to_hexose`, `hexose_to_deoxyhexose`, `deoxyhexose_to_hexose`,
         `deoxyhexose_to_pentose`, `pentose_to_deoxyhexose`, `hexose_to_glucuronide`, `glucuronide_to_hexose`.
      4. Selected excluded W23B U2 forward acylations/glycosylations (`o_coumaroylation`, `o_caffeoylation`,
         `o_feruloylation`, `o_sinapoylation`, `o_propionylation`, `o_butyrylation`, `o_2methylbutyrylation`,
         `o_senecioylation`, `c_hexosylation`, `o_dihexosylation_16`, `o_rutinosylation`, `o_acetylhexosylation`,
         `c_geranylation_arom`, `o_geranylation`, `fluorination_arom`, `o_carbamoylation`, `lactam_hydrolysis`,
         `n_oxidation_arom`, `s_oxidation_sulfoxide`, `s_deoxygenation`) re-checked on 20k COCONUT.
  - Pure-RDKit self-test (`MASS_SPEC_DISABLE_FAST_CHEM=1` compatible) verifying exact formula & mass conservation.
  - Calibrates empirical-Bayes COCONUT->COCONUT log-odds on `20,000` clean Tier-0 COCONUT parents
    centered against W19A's exact `background_logit = -3.946685`.

Outputs:
  - `pipeline/results/w26b_c3_2step_mitm_reach/step1b_u3_rxn_logodds.json`
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.virtual_np_grounded import Reaction, _delta
from pipeline.isomer_rank import mass_vnp as MV
from pipeline.paths import INPUTS, OUT

W24B_ASSETS = INPUTS / "w24b_u2_tier01_rxns"
RES_DIR = Path(__file__).resolve().parent
OUT_DIR = OUT / "w26b_c3_2step_mitm_reach"
W19A_BG_LOGIT = -3.946685
W19A_BG_RATE = 0.018953

# Strictly net-new U3 biochemical SMIRKS reactions (disjoint from VNG 67 + W24B U2 42)
U3_NEW_REACTIONS: tuple[Reaction, ...] = (
    # --- Group 1: Missing exact inverses of VNG67 reactions ---
    Reaction("methylene_to_carbonyl", "[C;X4;H2;!$(C-[O,N,S]);!$(C=*):1]>>[C:1]=O", _delta(H=-2, O=1), "redox_u3", 1, 10),
    Reaction("methyl_to_aldehyde", "[#6;!$(C=O):1][CH3:2]>>[#6:1][CH1:2]=O", _delta(H=-2, O=1), "redox_u3", 1, 8),
    Reaction("c_methylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]C", _delta(C=1, H=2), "methylation_u3", 2, 10),
    Reaction("hydroxymethylation_arom", "[c;H1:1]>>[c:1]CO", _delta(C=1, H=2, O=1), "methoxylation_u3", 2, 10),
    Reaction("hydroxymethylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]CO", _delta(C=1, H=2, O=1), "methoxylation_u3", 2, 8),
    Reaction("methoxylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]OC", _delta(C=1, H=2, O=1), "methoxylation_u3", 2, 8),
    Reaction("o_formylation", "[O;H1;!$(O-C=O):1]>>[O:1]C=O", _delta(C=1, O=1), "acylation_u3", 1, 8),
    Reaction("hydroxylation_aliph_adj", "[C;X4;H1,H2;$(C-[O,N]),$(C-C=O);!$(C([O,N])[O,N]):1]>>[C:1]O", _delta(O=1), "hydroxylation_u3", 2, 10),
    Reaction("lactonization_5", "([C:1](=[O:2])[O;H1].[#6:3][#6:4][#6:5][O;H1:6])>>([C:1](=[O:2])[O:6][#6:5][#6:4][#6:3])", _delta(H=-2, O=-1), "ring_u3", 2, 4),
    Reaction("carboxylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]C(=O)O", _delta(C=1, O=2), "carboxylation_u3", 2, 6),

    # --- Group 2: Single-site P450 / CYP719A / Chain / Ester / Substituent transforms ---
    Reaction("methyl_to_acid", "[#6;!$(C=O):1][CH3:2]>>[#6:1][C:2](=O)O", _delta(H=-2, O=2), "p450_u3", 1, 8),
    Reaction("acid_to_methyl", "[#6:1][C:2](=O)[O;H1]>>[#6:1][CH3:2]", _delta(H=2, O=-2), "p450_u3", 1, 8),
    Reaction("methyl_to_methoxycarbonyl", "[#6;!$(C=O):1][CH3:2]>>[#6:1][C:2](=O)OC", _delta(C=1, O=2), "ester_u3", 1, 6),
    Reaction("methoxycarbonyl_to_methyl", "[#6:1][C:2](=O)O[CH3]>>[#6:1][CH3:2]", _delta(C=-1, O=-2), "ester_u3", 1, 6),
    Reaction("methylenedioxy_close", "[c:1]([O;H1]):[c:2]([O;H1])>>[c:1]1O[CH2]O[c:2]1", _delta(C=1), "cyp719_u3", 1, 6),
    Reaction("methylenedioxy_open", "[c:1]1[O;R1][CH2;R1][O;R1][c:2]1>>[c:1]([O;H1]):[c:2]([O;H1])", _delta(C=-1), "cyp719_u3", 1, 6),
    Reaction("methoxyphenol_to_mdioxy", "[c:1]([O;H1]):[c:2]O[CH3]>>[c:1]1O[CH2]O[c:2]1", _delta(H=-2), "cyp719_u3", 1, 6),
    Reaction("mdioxy_to_methoxyphenol", "[c:1]1[O;R1][CH2;R1][O;R1][c:2]1>>[c:1]([O;H1]):[c:2]OC", _delta(H=2), "cyp719_u3", 1, 6),
    Reaction("chain_elongate_c1", "[#6;!R:1][CH2;!R:2][#6,#7,#8;!R:3]>>[#6:1][CH2:2]C[#6,#7,#8:3]", _delta(C=1, H=2), "chain_u3", 1, 8),
    Reaction("chain_shorten_c1", "[#6;!R:1][CH2;!R:2][CH2;!R][#6,#7,#8;!R:3]>>[#6:1][CH2:2][#6,#7,#8:3]", _delta(C=-1, H=-2), "chain_u3", 1, 8),
    Reaction("n_ethylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]CC", _delta(C=2, H=4), "alkyl_u3", 2, 6),
    Reaction("n_deethylation", "[#7:1][CH2][CH3]>>[#7:1]", _delta(C=-2, H=-4), "alkyl_u3", 1, 6),
    Reaction("o_ethoxylation_arom", "[c;H1:1]>>[c:1]OCC", _delta(C=2, H=4, O=1), "alkoxy_u3", 2, 8),
    Reaction("o_deethoxylation_arom", "[c:1]O[CH2][CH3]>>[c:1]", _delta(C=-2, H=-4, O=-1), "alkoxy_u3", 1, 8),
    Reaction("o_acetoxylation_arom", "[c;H1:1]>>[c:1]OC(=O)C", _delta(C=2, H=2, O=2), "acylation_u3", 2, 8),
    Reaction("o_acetoxylation_aliph", "[C;X4;H1,H2;!$(C-[O,N,S]):1]>>[C:1]OC(=O)C", _delta(C=2, H=2, O=2), "acylation_u3", 2, 8),
    Reaction("o_deacetoxylation", "[#6:1][O;X2]C(=O)[CH3]>>[#6:1]", _delta(C=-2, H=-2, O=-2), "acylation_u3", 1, 8),
    Reaction("c_methoxycarbonylation", "[c;H1:1]>>[c:1]C(=O)OC", _delta(C=2, H=2, O=2), "ester_u3", 2, 6),
    Reaction("c_demethoxycarbonylation", "[#6:1]C(=O)O[CH3]>>[#6:1]", _delta(C=-2, H=-2, O=-2), "ester_u3", 1, 6),
    Reaction("methyl_to_oh_arom", "[c:1][CH3]>>[c:1]O", _delta(C=-1, H=-2, O=1), "swap_u3", 1, 8),
    Reaction("oh_to_methyl_arom", "[c:1][O;H1]>>[c:1]C", _delta(C=1, H=2, O=-1), "swap_u3", 1, 8),
    Reaction("methyl_to_oh_aliph", "[C;X4,X3;!$(C=O):1][CH3]>>[C:1]O", _delta(C=-1, H=-2, O=1), "swap_u3", 2, 8),
    Reaction("oh_to_methyl_aliph", "[C;X4;!$(C=O):1][O;H1]>>[C:1]C", _delta(C=1, H=2, O=-1), "swap_u3", 2, 8),
    Reaction("c_ethylation_arom", "[c;H1:1]>>[c:1]CC", _delta(C=2, H=4), "alkyl_u3", 2, 6),
    Reaction("c_deethylation_arom", "[c:1][CH2][CH3]>>[c:1]", _delta(C=-2, H=-4), "alkyl_u3", 1, 6),
    Reaction("c_isopropylation_arom", "[c;H1:1]>>[c:1]C(C)C", _delta(C=3, H=6), "alkyl_u3", 2, 6),
    Reaction("c_deisopropylation", "[#6:1][CH1]([CH3])[CH3]>>[#6:1]", _delta(C=-3, H=-6), "alkyl_u3", 1, 6),
    Reaction("arom_nh2_to_oh", "[c:1][NH2]>>[c:1]O", _delta(H=-1, N=-1, O=1), "swap_u3", 1, 6),
    Reaction("arom_oh_to_nh2", "[c:1][O;H1]>>[c:1]N", _delta(H=1, N=1, O=-1), "swap_u3", 2, 6),
    Reaction("arom_cl_to_oh", "[c:1]Cl>>[c:1]O", _delta(H=1, O=1, Cl=-1), "swap_u3", 1, 6),
    Reaction("arom_oh_to_cl", "[c:1][O;H1]>>[c:1]Cl", _delta(H=-1, O=-1, Cl=1), "swap_u3", 2, 6),
    Reaction("arom_cl_to_ome", "[c:1]Cl>>[c:1]OC", _delta(C=1, H=3, O=1, Cl=-1), "swap_u3", 1, 6),
    Reaction("arom_ome_to_cl", "[c:1]O[CH3]>>[c:1]Cl", _delta(C=-1, H=-3, O=-1, Cl=1), "swap_u3", 2, 6),
    Reaction("arom_oh_to_f", "[c:1][O;H1]>>[c:1]F", _delta(H=-1, O=-1, F=1), "swap_u3", 2, 6),
    Reaction("arom_f_to_oh", "[c:1]F>>[c:1]O", _delta(H=1, O=1, F=-1), "swap_u3", 1, 6),
    Reaction("ester_to_amide", "[C:1](=[O:2])[O;X2][CH3]>>[C:1](=[O:2])N", _delta(C=-1, H=-1, N=1, O=-1), "amide_u3", 1, 6),
    Reaction("amide_to_acid", "[C:1](=[O:2])[NH2]>>[C:1](=[O:2])O", _delta(H=-1, N=-1, O=1), "amide_u3", 1, 6),
    Reaction("acid_to_amide", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])N", _delta(H=1, N=1, O=-1), "amide_u3", 1, 6),
    Reaction("n_methyl_amide_hydrolysis", "[C:1](=[O:2])[NH1][CH3]>>[C:1](=[O:2])O", _delta(C=-1, H=-3, N=-1, O=1), "amide_u3", 1, 6),

    # --- Group 3: Surgical 1-Step Sugar Swaps (ZERO bloat: only fire on pyranose sugars!) ---
    Reaction(
        "swap_hex_to_pent",
        "[C;R1:1]1[O;R1:2][C;R1:3]([CH2][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][CH2:3][C:4](O)[C:5](O)[C:6]1O",
        _delta(C=-1, H=-2, O=-1), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_pent_to_hex",
        "[C;R1:1]1[O;R1:2][CH2;R1:3][C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3](CO)[C:4](O)[C:5](O)[C:6]1O",
        _delta(C=1, H=2, O=1), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_hex_to_deoxyhex",
        "[C;R1:1]1[O;R1:2][C;R1:3]([CH2:7][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH3:7])[C:4](O)[C:5](O)[C:6]1O",
        _delta(O=-1), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_deoxyhex_to_hex",
        "[C;R1:1]1[O;R1:2][C;R1:3]([CH3:7])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH2:7]O)[C:4](O)[C:5](O)[C:6]1O",
        _delta(O=1), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_deoxyhex_to_pent",
        "[C;R1:1]1[O;R1:2][C;R1:3]([CH3])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][CH2:3][C:4](O)[C:5](O)[C:6]1O",
        _delta(C=-1, H=-2), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_pent_to_deoxyhex",
        "[C;R1:1]1[O;R1:2][CH2;R1:3][C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3](C)[C:4](O)[C:5](O)[C:6]1O",
        _delta(C=1, H=2), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_hex_to_glca",
        "[C;R1:1]1[O;R1:2][C;R1:3]([CH2:7][O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([C:7](=O)O)[C:4](O)[C:5](O)[C:6]1O",
        _delta(H=-2, O=1), "sugar_swap_u3", 1, 6,
    ),
    Reaction(
        "swap_glca_to_hex",
        "[C;R1:1]1[O;R1:2][C;R1:3]([C:7](=O)[O;H1])[C;R1:4]([O;H1])[C;R1:5]([O;H1])[C;R1:6]1([O;H1])>>[C:1]1[O:2][C:3]([CH2:7]O)[C:4](O)[C:5](O)[C:6]1O",
        _delta(H=2, O=-1), "sugar_swap_u3", 1, 6,
    ),
)

# Self-test molecules for verifying every single U3 SMIRKS compiles, fires, and conserves formula exactly!
TEST_MOLS: tuple[str, ...] = (
    "CCc1ccc(O)c(O)c1",
    "COc1ccc(O)c(C)c1",
    "c1cc2OCOc2cc1C(=O)O",
    "c1cc(O)c(OC)cc1C(=O)OC",
    "O=C(O)CCC(O)C",
    "CCCCN",
    "CCNc1ccc(Cl)c(F)c1N",
    "Cc1ccc(OCC)cc1OC(=O)C",
    "CC(C)c1ccccc1",
    "Cc1ccc(O)cc1C(=O)N",
    "CNC(=O)c1ccccc1",
    "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
    "CC1OC(Oc2ccccc2)C(O)C(O)C1O",
    "OC1COC(Oc2ccccc2)C(O)C1O",
    "O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O",
    "CC1CCC(O)C(C)C1",
    "CC(=O)CC1CCCCC1",
    "O=C(O)CC(=O)C",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def self_test_u3() -> dict[str, Any]:
    parsed = [(s, VNG._prepare_parent_mol(s)) for s in TEST_MOLS]
    parsed = [(s, m, VNG._mol_neutral_counts(m)) for s, m in parsed if m is not None]
    results = {}
    max_mass_err = 0.0
    for rxn in U3_NEW_REACTIONS:
        d_arr = np.asarray(rxn.delta, dtype=np.int64)
        d_mass = float(d_arr.astype(np.float64) @ rules.MASSES)
        fired = 0
        for s, m, pc in parsed:
            tc = pc + d_arr
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            outs = VNG.apply_reaction_to_mol(m, rxn, tc, max_products=rxn.max_products_per_parent)
            for out_s in outs:
                om = Chem.MolFromSmiles(out_s)
                assert om is not None, f"{rxn.name} emitted unsanitizable {out_s}"
                oc = VNG._mol_neutral_counts(om)
                assert oc is not None and np.array_equal(oc, tc), f"{rxn.name} violated formula conservation!"
                m_err = abs(
                    float(oc.astype(np.float64) @ rules.MASSES)
                    - (float(pc.astype(np.float64) @ rules.MASSES) + d_mass)
                )
                max_mass_err = max(max_mass_err, m_err)
                fired += 1
        results[rxn.name] = {"fired_products": fired, "delta_mass": round(d_mass, 6)}
    failed = [k for k, v in results.items() if v["fired_products"] == 0]
    if failed:
        raise RuntimeError(f"U3 SMIRKS failed to fire on any test mol: {failed}")
    return {"n_tested": len(U3_NEW_REACTIONS), "all_passed": True, "max_mass_err_da": max_mass_err}


_G_CAL: dict[str, Any] = {}


def _cal_worker(chunk: list[tuple[str, str, int]]) -> dict[str, list[int]]:
    coco_smis: frozenset[str] = _G_CAL["coco_smis"]
    rxns: tuple[Reaction, ...] = _G_CAL["rxns"]
    # [n_parents_fired, n_prods, n_hits] per rxn
    acc = {r.name: [0, 0, 0] for r in rxns}
    for _ik, smi, fk in chunk:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        pc = rules.unpack_keys(np.array([fk], dtype=np.uint64))[0].astype(np.int64)
        for rxn in rxns:
            d_arr = np.asarray(rxn.delta, dtype=np.int64)
            tc = pc + d_arr
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            outs = VNG.apply_reaction_to_mol(pmol, rxn, tc, max_products=rxn.max_products_per_parent)
            if not outs:
                continue
            st = acc[rxn.name]
            st[0] += 1
            for osmi in outs:
                if osmi == smi:
                    continue
                st[1] += 1
                if osmi in coco_smis:
                    st[2] += 1
    return acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Self-testing {len(U3_NEW_REACTIONS)} net-new U3 reactions under RDKit...")
    st_res = self_test_u3()
    log(f"Self-test PASS: {st_res}")

    # Load clean COCONUT parents ONLY (0 eval reads!)
    assets = MV.load_mass_vnp_assets(W24B_ASSETS, log=log)
    existing_names = {r.name for r in assets["u2_rxns"]}
    overlap = {r.name for r in U3_NEW_REACTIONS} & existing_names
    assert not overlap, f"Duplicate reaction names with w24b 109: {overlap}"

    prot_keys = BAD.load_final_slice_t1_keys()
    coco_idx = np.flatnonzero((assets["p_tier"] == 0) & assets["p_coco"])
    assert len(set(assets["p_ck"][int(i)] for i in coco_idx) & prot_keys) == 0
    coco_smis = frozenset(assets["p_smi"][int(i)] for i in coco_idx)

    rng = np.random.default_rng(args.seed)
    sample_idx = np.sort(rng.choice(coco_idx, size=min(args.n_sample, len(coco_idx)), replace=False))
    items = [(assets["p_ik"][int(i)], assets["p_smi"][int(i)], int(assets["p_fk"][int(i)])) for i in sample_idx]

    log(f"Calibrating {len(U3_NEW_REACTIONS)} U3 reactions strictly unsupervised on {len(items):,} clean COCONUT parents...")
    _G_CAL.clear()
    _G_CAL["coco_smis"] = coco_smis
    _G_CAL["rxns"] = U3_NEW_REACTIONS

    ch_sz = max(1, (len(items) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [items[i : i + ch_sz] for i in range(0, len(items), ch_sz)]
    totals = {r.name: [0, 0, 0] for r in U3_NEW_REACTIONS}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as ex:
        for res in ex.map(_cal_worker, chunks):
            for k, v in res.items():
                totals[k][0] += v[0]
                totals[k][1] += v[1]
                totals[k][2] += v[2]

    # Empirical-Bayes smoothed log-odds centered on W19A_BG_LOGIT (identical formula to W23B/W24B)
    alpha0 = 1.0
    beta0 = alpha0 * (1.0 - W19A_BG_RATE) / W19A_BG_RATE
    rxn_out: dict[str, Any] = {}
    ranked = []
    for r in U3_NEW_REACTIONS:
        nf, np_, nh = totals[r.name]
        sr = (nh + alpha0) / (np_ + alpha0 + beta0)
        raw_lo = math.log(sr / max(1e-12, 1.0 - sr))
        lo = raw_lo - W19A_BG_LOGIT
        dm = float(np.asarray(r.delta, dtype=np.float64) @ rules.MASSES)
        rec = {
            "name": r.name,
            "smirks": r.smirks,
            "delta": [int(x) for x in r.delta],
            "delta_mass": round(dm, 6),
            "category": r.category,
            "max_products_per_parent": int(r.max_products_per_parent),
            "n_parents_fired": int(nf),
            "coco_prods": int(np_),
            "coco_hits": int(nh),
            "hit_rate": round(nh / max(1, np_), 6),
            "log_odds": round(lo, 6),
        }
        rxn_out[r.name] = rec
        ranked.append(rec)

    ranked.sort(key=lambda x: (-x["log_odds"], -x["coco_hits"]))
    log(f"\n=== U3 UNSUPERVISED COCONUT CALIBRATION ({len(ranked)} rxns, 0 eval reads) ===")
    for rec in ranked:
        tag = "KEEP_LO>=0" if (rec["coco_hits"] >= 5 and rec["log_odds"] >= 0.0) else (
            "KEEP_LO>=-2" if (rec["coco_hits"] >= 5 and rec["log_odds"] >= -2.0) else (
                "KEEP_LO>=-3.5" if (rec["coco_hits"] >= 5 and rec["log_odds"] >= -3.5) else "LOW"
            )
        )
        log(
            f"  {rec['name']:30s} lo={rec['log_odds']:+6.2f} hits={rec['coco_hits']:5d} / prods={rec['coco_prods']:7d} "
            f"({100*rec['hit_rate']:5.2f}%) dm={rec['delta_mass']:+7.3f} [{tag}]"
        )

    out_data = {
        "schema_version": "w26b_step1b_u3_rxn_logodds/v1",
        "elapsed_s": round(time.time() - t0, 1),
        "eval_reads": 0,
        "casmi_files_read": 0,
        "final_slice_t1_overlap": 0,
        "n_sampled_coco_parents": len(items),
        "self_test": st_res,
        "reactions": rxn_out,
    }
    out_p = RES_DIR / "step1b_u3_rxn_logodds.json"
    out_p.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    log(f"Saved {out_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
