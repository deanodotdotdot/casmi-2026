"""Targeted Glycoside, Acyl-Conjugate & Core Recombination Generator (Track 2, Wave 2-C).

Targets out-of-index natural products missed by `deep_reach` (`vnp1 + vnp2 + regio_swap`),
specifically glycosides, acylated sugars, disaccharides, phenolic/organic acyl esters & amides,
quinate/shikimate conjugates, C/N-glycosides, and geranyl/prenyl-glycoside conjugates:

  1. **MS2 Diagnostic Evidence (`detect_ms2_conjugate_evidence`)**:
     Detects exact sugar, disaccharide, acyl, and conjugate neutral losses (`precursor - mz`)
     and diagnostic product ions directly from query MS2 spectra. Used strictly for intra-generated
     prioritization (never against known candidates).
  2. **Parent-Grounded Conjugate Recombination (`find_grounded_conjugate_parents` +
     `generate_conjugate_recomb_candidates`)**:
     Finds reference-spectrum-grounded parents in `RefParentIndex` at exact conjugate/acyl/
     disaccharide formula deltas `ΔF = F_query - F_parent` (strictly honoring `hide_{mode}.parquet`
     and Condition B `excluded_parent_keys_by_mol`), then applies curated multi-unit sugar,
     acylated-sugar, forward phenolic/aliphatic acylation, quinate/shikimate, C/N-glycosylation,
     and geranyl/prenyl-glycoside SMIRKS reactions to valid OH/NH/COOH/aromatic-CH sites.
  3. **Top-K Known Core Sugar/Acyl Site-Migration (`generate_core_recomb_candidates`)**:
     De-glycosylates / de-acylates Top-K known DB seeds (Condition B safe: answer removed first)
     to recover their aglycone/core, then re-attaches the cleaved sugar/acyl moiety at all other
     chemically valid OH/NH/COOH sites of that core (`ΔF = 0` whole-conjugate positional isomers
     that single-atom `regio_gen` cannot produce).

All sources enforce:
  - Strict `hide` enforcement (`mol_idx * ref.n + ref_spec_idx`) and Condition B `deleted_keys`.
  - Exact formula conservation (`structures.neutral_form(smi).formula_key == target_fk`).
  - GLACIER/FLARE simulability (`3 <= n_heavy <= 100`, `max_degree <= 7`, 10 elements).
  - Exact `structures.competition_key()` deduplication against `index.arrow`.
  - `OMP_NUM_THREADS=1` inside multiprocessing worker pools via `pipeline.threading_guard`.

Zero imports from `pipeline.results.*` or `legacy-pipeline/` — safe for offline Kaggle/Colab.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
import os
import time
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA
from pipeline.isomer_rank.reference import Reference
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

VERSION = "1.0"
SOURCE_GLYCO_PARENT = "glyco_parent"
SOURCE_GLYCO_CORE = "glyco_core"
ALL_GLYCO_SOURCES: tuple[str, ...] = (SOURCE_GLYCO_PARENT, SOURCE_GLYCO_CORE)

D = VNG._delta

# ---------------------------------------------------------------------------
# Curated Conjugate, Acylated-Sugar, Disaccharide & Phenolic Acyl SMIRKS
# ---------------------------------------------------------------------------

CONJUGATE_REACTIONS: tuple[VNG.Reaction, ...] = (
    # --- Acylated Hexoses (1-step attachment at 6'-O of beta-D-glucopyranose) ---
    VNG.Reaction(
        "o_malonyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)CC(=O)O)C(O)C(O)C1O",
        D(C=9, H=12, O=8),
        "acylated_sugar",
        1,
        10,
    ),
    VNG.Reaction(
        "o_acetyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)C)C(O)C(O)C1O",
        D(C=8, H=12, O=6),
        "acylated_sugar",
        1,
        10,
    ),
    VNG.Reaction(
        "o_galloyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)c2cc(O)c(O)c(O)c2)C(O)C(O)C1O",
        D(C=13, H=14, O=9),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_coumaroyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)C=Cc2ccc(O)cc2)C(O)C(O)C1O",
        D(C=15, H=16, O=7),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_caffeoyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)C=Cc2ccc(O)c(O)c2)C(O)C(O)C1O",
        D(C=15, H=16, O=8),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_feruloyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)C=Cc2ccc(O)c(OC)c2)C(O)C(O)C1O",
        D(C=16, H=18, O=8),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_sinapoyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)C=Cc2cc(OC)c(O)c(OC)c2)C(O)C(O)C1O",
        D(C=17, H=20, O=9),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_benzoyl_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COC(=O)c2ccccc2)C(O)C(O)C1O",
        D(C=13, H=14, O=6),
        "acylated_sugar",
        1,
        8,
    ),
    VNG.Reaction(
        "o_sulfate_hexosylation",
        "[O;H1:1]>>[O:1]C1OC(COS(=O)(=O)O)C(O)C(O)C1O",
        D(C=6, H=10, O=8, S=1),
        "acylated_sugar",
        1,
        8,
    ),
    # --- Disaccharides (both 1->6 and 1->2 linkages) ---
    VNG.Reaction(
        "o_rutinosylation",
        "[O;H1:1]>>[O:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O",
        D(C=12, H=20, O=9),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_neohesperidosylation",
        "[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1OC2OC(C)C(O)C(O)C2O",
        D(C=12, H=20, O=9),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_gentiobiosylation",
        "[O;H1:1]>>[O:1]C1OC(COC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O",
        D(C=12, H=20, O=10),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_sophorosylation",
        "[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1OC2OC(CO)C(O)C(O)C2O",
        D(C=12, H=20, O=10),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_primeverosylation",
        "[O;H1:1]>>[O:1]C1OC(COC2OCC(O)C(O)C2O)C(O)C(O)C1O",
        D(C=11, H=18, O=9),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_sambubiosylation",
        "[O;H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1OC2OCC(O)C(O)C2O",
        D(C=11, H=18, O=9),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_dideoxyhexosylation",
        "[O;H1:1]>>[O:1]C1OC(C)C(O)C(O)C1OC2OC(C)C(O)C(O)C2O",
        D(C=12, H=20, O=8),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_hex_glucuronidation",
        "[O;H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1OC2OC(CO)C(O)C(O)C2O",
        D(C=12, H=18, O=11),
        "disaccharide",
        1,
        8,
    ),
    VNG.Reaction(
        "o_dipentosylation",
        "[O;H1:1]>>[O:1]C1OCC(O)C(O)C1OC2OCC(O)C(O)C2O",
        D(C=10, H=16, O=8),
        "disaccharide",
        1,
        8,
    ),
    # --- Reverse disaccharide / acylated-sugar cleavages ---
    VNG.Reaction(
        "o_derutinosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2][C;R1]2[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        D(C=-12, H=-20, O=-9),
        "disaccharide_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_deneohesperidosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;X2][C;R1]2[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))>>[#6:1][O;H1:2]",
        D(C=-12, H=-20, O=-9),
        "disaccharide_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_degentiobiosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2][C;R1]2[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        D(C=-12, H=-20, O=-10),
        "disaccharide_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_desophorosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;X2][C;R1]2[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))>>[#6:1][O;H1:2]",
        D(C=-12, H=-20, O=-10),
        "disaccharide_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_deprimeverosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2][C;R1]2[O;R1][CH2;R1][C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        D(C=-11, H=-18, O=-9),
        "disaccharide_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_demalonyl_hexosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2]C(=O)[CH2]C(=O)[O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        D(C=-9, H=-12, O=-8),
        "acylated_sugar_cleave",
        1,
        6,
    ),
    # --- Forward Phenolic & Aromatic Acylations (O-ester & N-amide) ---
    VNG.Reaction(
        "o_coumaroylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1",
        D(C=9, H=6, O=2),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "n_coumaroylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)cc1",
        D(C=9, H=6, O=2),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_caffeoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1",
        D(C=9, H=6, O=3),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "n_caffeoylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(O)c1",
        D(C=9, H=6, O=3),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_feruloylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1",
        D(C=10, H=8, O=3),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "n_feruloylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(OC)c1",
        D(C=10, H=8, O=3),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_sinapoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1",
        D(C=11, H=10, O=4),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "n_sinapoylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1",
        D(C=11, H=10, O=4),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_galloylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1",
        D(C=7, H=4, O=4),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_benzoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1ccccc1",
        D(C=7, H=4, O=1),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "n_benzoylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)c1ccccc1",
        D(C=7, H=4, O=1),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_cinnamoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccccc1",
        D(C=9, H=6, O=1),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "n_cinnamoylation",
        "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccccc1",
        D(C=9, H=6, O=1),
        "phenolic_acyl",
        1,
        8,
    ),
    VNG.Reaction(
        "o_p_hydroxybenzoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1ccc(O)cc1",
        D(C=7, H=4, O=2),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_vanilloylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1ccc(O)c(OC)c1",
        D(C=8, H=6, O=3),
        "phenolic_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_syringoylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1cc(OC)c(O)c(OC)c1",
        D(C=9, H=8, O=4),
        "phenolic_acyl",
        1,
        8,
    ),
    # --- Forward Aliphatic / Terpenoid Acylations ---
    VNG.Reaction(
        "o_tigloylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)=CC",
        D(C=5, H=6, O=1),
        "aliph_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_senecioylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=C(C)C",
        D(C=5, H=6, O=1),
        "aliph_acyl",
        2,
        10,
    ),
    VNG.Reaction(
        "o_isobutyrylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)C",
        D(C=4, H=6, O=1),
        "aliph_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_butyrylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CCC",
        D(C=4, H=6, O=1),
        "aliph_acyl",
        2,
        10,
    ),
    VNG.Reaction(
        "o_isovalerylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CC(C)C",
        D(C=5, H=8, O=1),
        "aliph_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_methylbutyrylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)CC",
        D(C=5, H=8, O=1),
        "aliph_acyl",
        2,
        10,
    ),
    VNG.Reaction(
        "o_propionylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CC",
        D(C=3, H=4, O=1),
        "aliph_acyl",
        1,
        10,
    ),
    VNG.Reaction(
        "o_succinylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CCC(=O)O",
        D(C=4, H=4, O=3),
        "aliph_acyl",
        1,
        8,
    ),
    # --- Reverse Aliphatic / Phenolic Acyl Cleavages (complementing VNG) ---
    VNG.Reaction(
        "o_detigloylation",
        "[#6:1][O;X2:2]C(=O)C([CH3])=[CH1][CH3]>>[#6:1][O;H1:2]",
        D(C=-5, H=-6, O=-1),
        "aliph_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_deisobutyrylation",
        "[#6:1][O;X2:2]C(=O)[CH1]([CH3])[CH3]>>[#6:1][O;H1:2]",
        D(C=-4, H=-6, O=-1),
        "aliph_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_deisovalerylation",
        "[#6:1][O;X2:2]C(=O)[CH2][CH1]([CH3])[CH3]>>[#6:1][O;H1:2]",
        D(C=-5, H=-8, O=-1),
        "aliph_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_depropionylation",
        "[#6:1][O;X2:2]C(=O)[CH2][CH3]>>[#6:1][O;H1:2]",
        D(C=-3, H=-4, O=-1),
        "aliph_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_desinapoylation",
        "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1cc(O[CH3])c([O;H1])c(O[CH3])c1>>[#6:1][O;H1:2]",
        D(C=-11, H=-10, O=-4),
        "phenolic_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_decinnamoylation",
        "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1ccccc1>>[#6:1][O;H1:2]",
        D(C=-9, H=-6, O=-1),
        "phenolic_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_dep_hydroxybenzoylation",
        "[#6:1][O;X2:2]C(=O)c1ccc([O;H1])cc1>>[#6:1][O;H1:2]",
        D(C=-7, H=-4, O=-2),
        "phenolic_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_devanilloylation",
        "[#6:1][O;X2:2]C(=O)c1ccc([O;H1])c(O[CH3])c1>>[#6:1][O;H1:2]",
        D(C=-8, H=-6, O=-3),
        "phenolic_acyl_cleave",
        1,
        6,
    ),
    VNG.Reaction(
        "o_desyringoylation",
        "[#6:1][O;X2:2]C(=O)c1cc(O[CH3])c([O;H1])c(O[CH3])c1>>[#6:1][O;H1:2]",
        D(C=-9, H=-8, O=-4),
        "phenolic_acyl_cleave",
        1,
        6,
    ),
    # --- Quinate / Shikimate Ester Conjugation (chlorogenic / coumaroylquinic acids) ---
    VNG.Reaction(
        "acid_to_quinate_5",
        "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])OC1CC(O)(C(=O)O)CC(O)C1O",
        D(C=7, H=10, O=5),
        "quinate_shikimate",
        1,
        6,
    ),
    VNG.Reaction(
        "acid_to_quinate_4",
        "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])OC1C(O)CC(O)(C(=O)O)CC1O",
        D(C=7, H=10, O=5),
        "quinate_shikimate",
        1,
        6,
    ),
    VNG.Reaction(
        "acid_to_shikimate_5",
        "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])OC1CC(C(=O)O)=CC(O)C1O",
        D(C=7, H=8, O=4),
        "quinate_shikimate",
        1,
        6,
    ),
    VNG.Reaction(
        "acid_to_shikimate_3",
        "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])OC1C=C(C(=O)O)CC(O)C1O",
        D(C=7, H=8, O=4),
        "quinate_shikimate",
        1,
        6,
    ),
    # --- Forward C-Glycosylation & N-Glycosylation (missing from VNG) ---
    VNG.Reaction(
        "c_hexosylation",
        "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
        D(C=6, H=10, O=5),
        "c_glycosylation",
        2,
        10,
    ),
    VNG.Reaction(
        "c_pentosylation",
        "[c;H1:1]>>[c:1]C1OCC(O)C(O)C1O",
        D(C=5, H=8, O=4),
        "c_glycosylation",
        2,
        10,
    ),
    VNG.Reaction(
        "c_deoxyhexosylation",
        "[c;H1:1]>>[c:1]C1OC(C)C(O)C(O)C1O",
        D(C=6, H=10, O=4),
        "c_glycosylation",
        2,
        10,
    ),
    VNG.Reaction(
        "n_hexosylation",
        "[N,n;H1,H2;!$(N=*):1]>>[N,n:1]C1OC(CO)C(O)C(O)C1O",
        D(C=6, H=10, O=5),
        "n_glycosylation",
        2,
        8,
    ),
    # --- Geranylation & Prenyl-Glycoside Combos ---
    VNG.Reaction(
        "c_geranylation_arom",
        "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)C",
        D(C=10, H=16),
        "geranylation",
        1,
        10,
    ),
    VNG.Reaction(
        "o_geranylation",
        "[O;H1;!$(O-C=O):1]>>[O:1]CC=C(C)CCC=C(C)C",
        D(C=10, H=16),
        "geranylation",
        1,
        8,
    ),
    VNG.Reaction(
        "degeranylation",
        "[c,O:1][CH2][CH1]=C([CH3])[CH2][CH2][CH1]=C([CH3])[CH3]>>[c,O:1]",
        D(C=-10, H=-16),
        "geranylation",
        1,
        6,
    ),
)

CONJUGATE_BY_NAME: dict[str, VNG.Reaction] = {r.name: r for r in CONJUGATE_REACTIONS}
CONJUGATE_BY_DELTA: dict[tuple[int, ...], tuple[VNG.Reaction, ...]] = {}
for _r in CONJUGATE_REACTIONS:
    CONJUGATE_BY_DELTA.setdefault(_r.delta, ())
    CONJUGATE_BY_DELTA[_r.delta] = (*CONJUGATE_BY_DELTA[_r.delta], _r)

# Two-step prenyl + glycoside combo deltas (handled via sequential 2-step helper)
PRENYL_GLYCO_COMBOS: dict[tuple[int, ...], tuple[tuple[str, str], ...]] = {
    D(C=11, H=18, O=5): (
        ("c_prenylation_arom", "o_hexosylation"),
        ("o_prenylation", "o_hexosylation"),
    ),
    D(C=11, H=18, O=4): (
        ("c_prenylation_arom", "o_deoxyhexosylation"),
        ("o_prenylation", "o_deoxyhexosylation"),
    ),
    D(C=10, H=16, O=4): (
        ("c_prenylation_arom", "o_pentosylation"),
    ),
}

CONJUGATE_DELTAS: tuple[tuple[int, ...], ...] = tuple(
    dict.fromkeys((*CONJUGATE_BY_DELTA.keys(), *PRENYL_GLYCO_COMBOS.keys()))
)
CONJUGATE_DELTA_MASSES: dict[tuple[int, ...], float] = {
    d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in CONJUGATE_DELTAS
}

# Diagnostic MS2 product ions (positive [M+H]+ / acylium or negative [M-H]-) per positive delta
DIAGNOSTIC_IONS_BY_DELTA: dict[tuple[int, ...], tuple[float, ...]] = {
    D(C=9, H=6, O=2): (147.0441, 119.0491, 163.0401),   # coumaroyl+ / -H
    D(C=9, H=6, O=3): (163.0390, 135.0441, 179.0350),   # caffeoyl+ / -H
    D(C=10, H=8, O=3): (177.0546, 145.0284, 193.0506),  # feruloyl+ / -H
    D(C=11, H=10, O=4): (207.0652, 175.0390, 223.0612), # sinapoyl+ / -H
    D(C=7, H=4, O=4): (153.0182, 169.0142),             # galloyl+ / gallate-H
    D(C=7, H=4, O=1): (105.0335, 121.0295),             # benzoyl+ / benzoate-H
    D(C=9, H=6, O=1): (131.0491, 103.0542),             # cinnamoyl+
    D(C=7, H=4, O=2): (121.0284, 137.0244),             # p-hydroxybenzoyl+ / -H
    D(C=8, H=6, O=3): (151.0390, 167.0350),             # vanilloyl+ / -H
    D(C=9, H=8, O=4): (181.0495, 197.0455),             # syringoyl+ / -H
    D(C=5, H=6, O=1): (83.0491,),                       # tigloyl/angeloyl+
    D(C=7, H=10, O=5): (191.0561, 173.0455),            # quinate-H / dehydr-quinate-H
    D(C=7, H=8, O=4): (173.0455, 155.0350),             # shikimate-H
    D(C=15, H=16, O=7): (147.0441, 309.0969),           # coumaroyl-hex
    D(C=15, H=16, O=8): (163.0390, 325.0918),           # caffeoyl-hex
    D(C=16, H=18, O=8): (177.0546, 339.1074),           # feruloyl-hex
    D(C=13, H=14, O=9): (153.0182, 315.0711),           # galloyl-hex
}


# ---------------------------------------------------------------------------
# Part 1: MS2 Diagnostic Neutral-Loss & Product-Ion Evidence Detector
# ---------------------------------------------------------------------------

def detect_ms2_conjugate_evidence(
    mol_ids: Sequence[str],
    flat_spec: Mapping[str, Any],
    *,
    deltas: Sequence[tuple[int, ...]] = CONJUGATE_DELTAS,
    tol_da: float = 0.025,
) -> dict[str, dict[tuple[int, ...], float]]:
    """Detect exact sugar/acyl neutral losses and diagnostic product ions in query MS2 spectra.

    Returns `{mol_id: {delta: support_score}}` where `support_score in [0.0, 1.0]` reflects
    normalized peak intensity of matched neutral loss (`precursor - mz ≈ delta_mass`) or
    diagnostic acylium/conjugate product ion. Used strictly for intra-generated prioritization.
    """
    pos_deltas = [(d, CONJUGATE_DELTA_MASSES.get(d, float(np.asarray(d, dtype=np.float64) @ rules.MASSES))) for d in deltas]
    pos_deltas = [(d, m) for d, m in pos_deltas if m >= 40.0]

    offsets = flat_spec["off"]
    mz_all = flat_spec["mz"]
    inten_all = flat_spec["it"]
    precursor_all = flat_spec["precursor_mz"]
    mol_arr = flat_spec["mol"]

    mol_to_specs: list[list[int]] = [[] for _ in range(len(mol_ids))]
    for si, mi in enumerate(mol_arr):
        mii = int(mi)
        if 0 <= mii < len(mol_ids):
            mol_to_specs[mii].append(si)

    out: dict[str, dict[tuple[int, ...], float]] = {}
    for mi, mid in enumerate(mol_ids):
        m = str(mid)
        s_idxs = mol_to_specs[mi]
        ev: dict[tuple[int, ...], float] = {}
        for si in s_idxs:
            a = int(offsets[si])
            b = int(offsets[si + 1])
            if b <= a:
                continue
            prec = float(precursor_all[si])
            if not np.isfinite(prec) or prec <= 0.0:
                continue
            mz = mz_all[a:b]
            inten = inten_all[a:b]
            max_i = float(np.max(inten)) if len(inten) else 0.0
            if max_i <= 0.0:
                continue
            rel_i = inten / max_i
            nls = prec - mz

            for d, dm in pos_deltas:
                best = ev.get(d, 0.0)
                # 1. Exact neutral loss (precursor - mz == delta_mass) or hydrated NL (+H2O)
                hit_nl = np.abs(nls - dm) <= tol_da
                if np.any(hit_nl):
                    sc = min(1.0, float(np.max(rel_i[hit_nl])) ** 0.5)
                    if sc > best:
                        best = sc
                # 2. Diagnostic product ions
                dions = DIAGNOSTIC_IONS_BY_DELTA.get(d)
                if dions:
                    for ion_mz in dions:
                        hit_ion = np.abs(mz - ion_mz) <= tol_da
                        if np.any(hit_ion):
                            sc_i = 0.85 * min(1.0, float(np.max(rel_i[hit_ion])) ** 0.5)
                            if sc_i > best:
                                best = sc_i
                if best > 0.0:
                    ev[d] = best
        out[m] = ev
    return out


# ---------------------------------------------------------------------------
# Part 2: Parent-Grounded Conjugate / Acyl / Disaccharide Recombination
# ---------------------------------------------------------------------------

def find_grounded_conjugate_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    *,
    hidden: np.ndarray | None = None,
    visible: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    deltas: Sequence[tuple[int, ...]] = CONJUGATE_DELTAS,
    max_parents_per_mol: int = 8,
    min_modcos: float = 0.45,
    min_matched_peaks: int = VNG.DEFAULT_MIN_MATCHED_PEAKS,
    cross_adduct: bool = True,
    tol: float = TOL_DA,
    below_precursor: float = BELOW_PRECURSOR,
    np_parents_only: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Find reference-spectrum-grounded parents at conjugate/acyl/disaccharide `ΔF`."""
    return VNG.find_grounded_parents(
        mol_ids,
        mol_top_formulas,
        spectra,
        ref,
        parent_index,
        hidden=hidden,
        visible=visible,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        deltas=deltas,
        max_parents_per_mol=max_parents_per_mol,
        min_modcos=min_modcos,
        min_matched_peaks=min_matched_peaks,
        cross_adduct=cross_adduct,
        tol=tol,
        below_precursor=below_precursor,
        np_parents_only=np_parents_only,
    )


def _generate_conjugate_for_molecule_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Worker: apply conjugate SMIRKS (and prenyl+glyco 2-step combos) to grounded parents."""
    RDLogger.DisableLog("rdApp.*")
    mid, parents, known_keys_by_fkey, deleted_keys, ms2_ev, max_virtual = task
    if not parents:
        return mid, []

    agg: dict[str, dict[str, Any]] = {}
    pmol_cache: dict[str, Any] = {}
    counts_cache: dict[int, np.ndarray] = {}

    for p in parents:
        tfk = int(p["target_fkey"])
        delta = tuple(p["delta"])
        psmi = str(p["parent_smiles"])
        if psmi not in pmol_cache:
            pmol_cache[psmi] = VNG._prepare_parent_mol(psmi)
        pmol = pmol_cache[psmi]
        if pmol is None:
            continue
        if tfk not in counts_cache:
            counts_cache[tfk] = rules.unpack_keys([tfk])[0]
        t_counts = counts_cache[tfk]
        known_set = known_keys_by_fkey.get(tfk, set())
        modcos = float(p["modcos"])
        n_mp = int(p.get("n_matched", 0) or 0)
        ms2_sc = float(ms2_ev.get(delta, 0.0))

        # 1. Direct 1-step conjugate reactions
        for rxn in CONJUGATE_BY_DELTA.get(delta, ()):
            prods = VNG.apply_reaction_to_mol(pmol, rxn, t_counts, max_products=rxn.max_products_per_parent)
            for smi in prods:
                ckey = structures.competition_key(smi)
                if not ckey:
                    continue
                if ckey in known_set and ckey not in deleted_keys:
                    continue
                rec = agg.get(ckey)
                if rec is None:
                    agg[ckey] = {
                        "molecule_id": mid,
                        "key": ckey,
                        "smiles": smi,
                        "formula_key": tfk,
                        "source_family": SOURCE_GLYCO_PARENT,
                        "parent_modcos": modcos,
                        "parent_n_matched": n_mp,
                        "best_parent_key": str(p["parent_key"]),
                        "best_reaction": rxn.name,
                        "reaction_category": rxn.category,
                        "ms2_support": ms2_sc,
                        "n_routes": 1,
                    }
                else:
                    rec["n_routes"] += 1
                    if ms2_sc > rec["ms2_support"]:
                        rec["ms2_support"] = ms2_sc
                    if modcos > rec["parent_modcos"]:
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = n_mp
                        rec["best_parent_key"] = str(p["parent_key"])
                        rec["best_reaction"] = rxn.name
                        rec["reaction_category"] = rxn.category

        # 2. Prenyl + glycoside 2-step combos
        if delta in PRENYL_GLYCO_COMBOS:
            p_counts = VNG._mol_neutral_counts(pmol)
            if p_counts is not None:
                for r1_name, r2_name in PRENYL_GLYCO_COMBOS[delta]:
                    r1 = VNG.REACTIONS_BY_NAME.get(r1_name)
                    r2 = VNG.REACTIONS_BY_NAME.get(r2_name)
                    if r1 is None or r2 is None:
                        continue
                    inter_counts = p_counts + np.asarray(r1.delta, dtype=np.int64)
                    if (inter_counts < 0).any() or (inter_counts > rules.KEY_MAX).any():
                        continue
                    inter_smis = VNG.apply_reaction_to_mol(pmol, r1, inter_counts, max_products=4)
                    for is_smi in inter_smis:
                        imol = Chem.MolFromSmiles(is_smi)
                        if imol is None:
                            continue
                        prods2 = VNG.apply_reaction_to_mol(imol, r2, t_counts, max_products=4)
                        for smi in prods2:
                            ckey = structures.competition_key(smi)
                            if not ckey:
                                continue
                            if ckey in known_set and ckey not in deleted_keys:
                                continue
                            rec = agg.get(ckey)
                            rcombo = f"{r1_name}+{r2_name}"
                            if rec is None:
                                agg[ckey] = {
                                    "molecule_id": mid,
                                    "key": ckey,
                                    "smiles": smi,
                                    "formula_key": tfk,
                                    "source_family": SOURCE_GLYCO_PARENT,
                                    "parent_modcos": modcos,
                                    "parent_n_matched": n_mp,
                                    "best_parent_key": str(p["parent_key"]),
                                    "best_reaction": rcombo,
                                    "reaction_category": "prenyl_glyco",
                                    "ms2_support": ms2_sc,
                                    "n_routes": 1,
                                }
                            else:
                                rec["n_routes"] += 1
                                if modcos > rec["parent_modcos"]:
                                    rec["parent_modcos"] = modcos
                                    rec["parent_n_matched"] = n_mp
                                    rec["best_parent_key"] = str(p["parent_key"])
                                    rec["best_reaction"] = rcombo

    rows = list(agg.values())
    rows.sort(
        key=lambda r: (
            -(r["parent_modcos"] + 0.08 * r["ms2_support"]),
            -r["n_routes"],
            r["key"],
        )
    )
    return mid, rows[:max_virtual]


def generate_conjugate_recomb_candidates(
    parents_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    ms2_evidence_by_mol: Mapping[str, Mapping[tuple[int, ...], float]] | None = None,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_virtual_per_mol: int = 16,
    processes: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate novel conjugate/acylated-sugar/disaccharide candidates from grounded parents."""
    t0 = time.time()
    needed_fkeys: set[int] = set()
    for plist in parents_by_mol.values():
        for p in plist:
            needed_fkeys.add(int(p["target_fkey"]))

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = (
            set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()
        )

    tasks = []
    for mid, plist in parents_by_mol.items():
        if not plist:
            continue
        mol_fkeys = {int(p["target_fkey"]) for p in plist}
        local_known = {fk: known_by_fkey[fk] for fk in mol_fkeys}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        ms2_ev = dict(ms2_evidence_by_mol.get(mid, {})) if ms2_evidence_by_mol else {}
        tasks.append((str(mid), plist, local_known, del_keys, ms2_ev, int(max_virtual_per_mol)))

    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in parents_by_mol}
    n_proc = min(processes or (os.cpu_count() or 1), 5, max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_conjugate_for_molecule_worker, tasks, chunksize=4):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_conjugate_for_molecule_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    n_mols_with = sum(1 for v in out.values() if v)
    stats = {
        "molecules_processed": len(parents_by_mol),
        "molecules_with_candidates": int(n_mols_with),
        "total_candidates": int(n_total),
        "mean_per_mol": round(n_total / max(1, len(parents_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Part 3: Top-K Known Core Sugar/Acyl Site-Migration (`ΔF = 0` Recombination)
# ---------------------------------------------------------------------------

# Pairs of (cleavage_reaction, reattachment_reaction) on the SAME aglycone/core.
# Moves a whole sugar, disaccharide, or acyl moiety from one OH/NH/COOH/C site to another!
CORE_MIGRATION_PAIRS: tuple[tuple[str, VNG.Reaction, tuple[VNG.Reaction, ...]], ...] = (
    # Single sugars (O -> O or C)
    (
        "migrate_hexose",
        VNG.REACTIONS_BY_NAME["o_deglycosylation_hex"],
        (VNG.REACTIONS_BY_NAME["o_hexosylation"], CONJUGATE_BY_NAME["c_hexosylation"]),
    ),
    (
        "migrate_deoxyhexose",
        VNG.REACTIONS_BY_NAME["o_dedeoxyhexosylation"],
        (VNG.REACTIONS_BY_NAME["o_deoxyhexosylation"], CONJUGATE_BY_NAME["c_deoxyhexosylation"]),
    ),
    (
        "migrate_pentose_pyr",
        VNG.REACTIONS_BY_NAME["o_depentosylation_pyr"],
        (VNG.REACTIONS_BY_NAME["o_pentosylation"], CONJUGATE_BY_NAME["c_pentosylation"]),
    ),
    (
        "migrate_glucuronide",
        VNG.REACTIONS_BY_NAME["o_deglucuronidation"],
        (VNG.REACTIONS_BY_NAME["o_glucuronidation"],),
    ),
    # Disaccharides & acylated sugars
    (
        "migrate_rutinoside",
        CONJUGATE_BY_NAME["o_derutinosylation"],
        (CONJUGATE_BY_NAME["o_rutinosylation"], CONJUGATE_BY_NAME["o_neohesperidosylation"]),
    ),
    (
        "migrate_neohesperidoside",
        CONJUGATE_BY_NAME["o_deneohesperidosylation"],
        (CONJUGATE_BY_NAME["o_rutinosylation"], CONJUGATE_BY_NAME["o_neohesperidosylation"]),
    ),
    (
        "migrate_gentiobioside",
        CONJUGATE_BY_NAME["o_degentiobiosylation"],
        (CONJUGATE_BY_NAME["o_gentiobiosylation"], CONJUGATE_BY_NAME["o_sophorosylation"]),
    ),
    (
        "migrate_sophoroside",
        CONJUGATE_BY_NAME["o_desophorosylation"],
        (CONJUGATE_BY_NAME["o_gentiobiosylation"], CONJUGATE_BY_NAME["o_sophorosylation"]),
    ),
    (
        "migrate_primeveroside",
        CONJUGATE_BY_NAME["o_deprimeverosylation"],
        (CONJUGATE_BY_NAME["o_primeverosylation"], CONJUGATE_BY_NAME["o_sambubiosylation"]),
    ),
    (
        "migrate_malonyl_hex",
        CONJUGATE_BY_NAME["o_demalonyl_hexosylation"],
        (CONJUGATE_BY_NAME["o_malonyl_hexosylation"],),
    ),
    # Phenolic & aliphatic acyls
    (
        "migrate_coumaroyl",
        VNG.REACTIONS_BY_NAME["o_decoumaroylation"],
        (CONJUGATE_BY_NAME["o_coumaroylation"],),
    ),
    (
        "migrate_caffeoyl",
        VNG.REACTIONS_BY_NAME["o_decaffeoylation"],
        (CONJUGATE_BY_NAME["o_caffeoylation"],),
    ),
    (
        "migrate_feruloyl",
        VNG.REACTIONS_BY_NAME["o_deferuloylation"],
        (CONJUGATE_BY_NAME["o_feruloylation"],),
    ),
    (
        "migrate_sinapoyl",
        CONJUGATE_BY_NAME["o_desinapoylation"],
        (CONJUGATE_BY_NAME["o_sinapoylation"],),
    ),
    (
        "migrate_galloyl",
        VNG.REACTIONS_BY_NAME["o_degalloylation"],
        (CONJUGATE_BY_NAME["o_galloylation"],),
    ),
    (
        "migrate_benzoyl",
        VNG.REACTIONS_BY_NAME["o_debenzoylation"],
        (CONJUGATE_BY_NAME["o_benzoylation"],),
    ),
    (
        "migrate_cinnamoyl",
        CONJUGATE_BY_NAME["o_decinnamoylation"],
        (CONJUGATE_BY_NAME["o_cinnamoylation"],),
    ),
    (
        "migrate_p_hydroxybenzoyl",
        CONJUGATE_BY_NAME["o_dep_hydroxybenzoylation"],
        (CONJUGATE_BY_NAME["o_p_hydroxybenzoylation"],),
    ),
    (
        "migrate_vanilloyl",
        CONJUGATE_BY_NAME["o_devanilloylation"],
        (CONJUGATE_BY_NAME["o_vanilloylation"],),
    ),
    (
        "migrate_syringoyl",
        CONJUGATE_BY_NAME["o_desyringoylation"],
        (CONJUGATE_BY_NAME["o_syringoylation"],),
    ),
    (
        "migrate_acetyl",
        VNG.REACTIONS_BY_NAME["o_deacetylation"],
        (VNG.REACTIONS_BY_NAME["o_acetylation"],),
    ),
    (
        "migrate_malonyl",
        VNG.REACTIONS_BY_NAME["o_demalonylation"],
        (VNG.REACTIONS_BY_NAME["o_malonylation"],),
    ),
    (
        "migrate_tigloyl",
        CONJUGATE_BY_NAME["o_detigloylation"],
        (CONJUGATE_BY_NAME["o_tigloylation"], CONJUGATE_BY_NAME["o_senecioylation"]),
    ),
    (
        "migrate_isobutyryl",
        CONJUGATE_BY_NAME["o_deisobutyrylation"],
        (CONJUGATE_BY_NAME["o_isobutyrylation"], CONJUGATE_BY_NAME["o_butyrylation"]),
    ),
    (
        "migrate_isovaleryl",
        CONJUGATE_BY_NAME["o_deisovalerylation"],
        (CONJUGATE_BY_NAME["o_isovalerylation"], CONJUGATE_BY_NAME["o_methylbutyrylation"]),
    ),
    (
        "migrate_sulfate",
        VNG.REACTIONS_BY_NAME["o_desulfation"],
        (VNG.REACTIONS_BY_NAME["o_sulfation"],),
    ),
)


def _generate_core_recomb_worker(task: tuple) -> tuple[str, list[dict[str, Any]]]:
    """Worker: cleave sugar/acyl from Top-K known seeds and reattach at all valid core sites."""
    RDLogger.DisableLog("rdApp.*")
    mid, seeds, known_keys_by_fkey, deleted_keys, max_cands = task
    if not seeds:
        return mid, []

    agg: dict[str, dict[str, Any]] = {}
    counts_cache: dict[int, np.ndarray] = {}

    for s in seeds:
        fk = int(s["formula_key"])
        smi_s = str(s["smiles"])
        srank = int(s["rank"])
        sscore = float(s.get("score", 0.0) or 0.0)
        skey = str(s.get("key", ""))
        smol = VNG._prepare_parent_mol(smi_s)
        if smol is None:
            continue
        if fk not in counts_cache:
            counts_cache[fk] = rules.unpack_keys([fk])[0]
        t_counts = counts_cache[fk]
        s_counts = VNG._mol_neutral_counts(smol)
        if s_counts is None or not np.array_equal(s_counts, t_counts):
            continue
        known_set = known_keys_by_fkey.get(fk, set())

        for mig_name, cleave_rxn, attach_rxns in CORE_MIGRATION_PAIRS:
            core_counts = t_counts + np.asarray(cleave_rxn.delta, dtype=np.int64)
            if (core_counts < 0).any() or (core_counts > rules.KEY_MAX).any():
                continue
            cores = VNG.apply_reaction_to_mol(smol, cleave_rxn, core_counts, max_products=4)
            if not cores:
                continue
            for csmi in cores:
                cmol = Chem.MolFromSmiles(csmi)
                if cmol is None:
                    continue
                for arxn in attach_rxns:
                    prods = VNG.apply_reaction_to_mol(cmol, arxn, t_counts, max_products=10)
                    for psmi in prods:
                        ckey = structures.competition_key(psmi)
                        if not ckey or ckey == skey:
                            continue
                        if ckey in known_set and ckey not in deleted_keys:
                            continue
                        rec = agg.get(ckey)
                        if rec is None:
                            agg[ckey] = {
                                "molecule_id": mid,
                                "key": ckey,
                                "smiles": psmi,
                                "formula_key": fk,
                                "source_family": SOURCE_GLYCO_CORE,
                                "parent_modcos": 0.0,
                                "parent_n_matched": 0,
                                "best_parent_key": skey,
                                "best_reaction": mig_name,
                                "reaction_category": "core_migration",
                                "ms2_support": 0.0,
                                "n_routes": 1,
                                "min_seed_rank": srank,
                                "best_seed_score": sscore,
                            }
                        else:
                            rec["n_routes"] += 1
                            if srank < rec["min_seed_rank"]:
                                rec["min_seed_rank"] = srank
                            if sscore > rec["best_seed_score"]:
                                rec["best_seed_score"] = sscore

    rows = list(agg.values())
    rows.sort(key=lambda r: (-r["n_routes"], r["min_seed_rank"], -r["best_seed_score"], r["key"]))
    return mid, rows[:max_cands]


def generate_core_recomb_candidates(
    seeds_by_mol: Mapping[str, list[dict[str, Any]]],
    idx: Index,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_candidates_per_mol: int = 32,
    processes: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Generate whole-sugar / whole-acyl site-migration isomers from Top-K known seeds."""
    t0 = time.time()
    needed_fkeys: set[int] = set()
    for slist in seeds_by_mol.values():
        for s in slist:
            needed_fkeys.add(int(s["formula_key"]))

    known_by_fkey: dict[int, set[str]] = {}
    for fk in sorted(needed_fkeys):
        a, b = idx.span(fk)
        known_by_fkey[fk] = (
            set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()
        )

    tasks = []
    for mid, slist in seeds_by_mol.items():
        if not slist:
            continue
        mol_fkeys = {int(s["formula_key"]) for s in slist}
        local_known = {fk: known_by_fkey[fk] for fk in mol_fkeys}
        del_keys = set(deleted_keys_by_mol.get(mid, ())) if deleted_keys_by_mol else set()
        tasks.append((str(mid), slist, local_known, del_keys, int(max_candidates_per_mol)))

    tasks.sort(key=lambda t: -max((len(s["smiles"]) for s in t[1]), default=0))
    out: dict[str, list[dict[str, Any]]] = {str(m): [] for m in seeds_by_mol}
    n_proc = min(processes or (os.cpu_count() or 1), 5, max(1, len(tasks)))
    if n_proc > 1 and len(tasks) >= 8:
        with ProcessPoolExecutor(
            n_proc,
            mp_context=get_context("spawn"),
            initializer=mp_worker_initializer,
        ) as ex:
            for mid, rows in ex.map(_generate_core_recomb_worker, tasks, chunksize=2):
                out[mid] = rows
    else:
        for t in tasks:
            mid, rows = _generate_core_recomb_worker(t)
            out[mid] = rows

    n_total = sum(len(v) for v in out.values())
    n_mols_with = sum(1 for v in out.values() if v)
    stats = {
        "molecules_processed": len(seeds_by_mol),
        "molecules_with_candidates": int(n_mols_with),
        "total_candidates": int(n_total),
        "mean_per_mol": round(n_total / max(1, len(seeds_by_mol)), 2),
        "seconds": round(time.time() - t0, 2),
    }
    return out, stats


def merge_glyco_sources(
    mol_ids: Sequence[str],
    parent_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    core_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate and merge `glyco_parent` and `glyco_core` candidate pools per molecule."""
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mol_ids:
        m = str(mid)
        agg: dict[str, dict[str, Any]] = {}
        for src_name, src_map in (
            (SOURCE_GLYCO_PARENT, parent_by_mol),
            (SOURCE_GLYCO_CORE, core_by_mol),
        ):
            for r in src_map.get(m, ()):
                k = str(r["key"])
                rec = agg.get(k)
                modcos = float(r.get("parent_modcos", 0.0) or 0.0)
                n_mp = int(r.get("parent_n_matched", 0) or 0)
                n_rt = int(r.get("n_routes", 1) or 1)
                ms2_sc = float(r.get("ms2_support", 0.0) or 0.0)
                if rec is None:
                    agg[k] = {
                        "molecule_id": m,
                        "key": k,
                        "smiles": str(r["smiles"]),
                        "formula_key": int(r["formula_key"]),
                        "sources": [src_name],
                        "primary_source": src_name,
                        "has_glyco_parent": src_name == SOURCE_GLYCO_PARENT,
                        "has_glyco_core": src_name == SOURCE_GLYCO_CORE,
                        "parent_modcos": modcos,
                        "parent_n_matched": n_mp,
                        "best_parent_key": str(r.get("best_parent_key", "")),
                        "best_reaction": str(r.get("best_reaction", "")),
                        "reaction_category": str(r.get("reaction_category", "")),
                        "ms2_support": ms2_sc,
                        "n_routes": n_rt,
                        "min_seed_rank": int(r.get("min_seed_rank", 99) or 99),
                    }
                else:
                    if src_name not in rec["sources"]:
                        rec["sources"].append(src_name)
                    rec["has_glyco_parent"] = rec["has_glyco_parent"] or (src_name == SOURCE_GLYCO_PARENT)
                    rec["has_glyco_core"] = rec["has_glyco_core"] or (src_name == SOURCE_GLYCO_CORE)
                    rec["n_routes"] += n_rt
                    if ms2_sc > rec["ms2_support"]:
                        rec["ms2_support"] = ms2_sc
                    if modcos > rec["parent_modcos"]:
                        rec["parent_modcos"] = modcos
                        rec["parent_n_matched"] = n_mp
                        rec["best_parent_key"] = str(r.get("best_parent_key", ""))
                        rec["best_reaction"] = str(r.get("best_reaction", ""))
                        rec["reaction_category"] = str(r.get("reaction_category", ""))
                    if int(r.get("min_seed_rank", 99) or 99) < rec["min_seed_rank"]:
                        rec["min_seed_rank"] = int(r.get("min_seed_rank", 99) or 99)
        out[m] = list(agg.values())
    return out
