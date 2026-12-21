#!/usr/bin/env python3
"""Upgrade 2 — Step 1 (Wave 23B): Expanded Natural-Product Biochemical Reaction Catalog,
Pure-RDKit Self-Test (`MASS_SPEC_DISABLE_FAST_CHEM=1`), and Unsupervised COCONUT->COCONUT
Empirical Log-Odds Calibration (`0` eval reads, `0` CASMI, `0` `final_slice_t1`).

Tests ~54 net-new chemically valid exact-mass SMIRKS reactions strictly beyond the 67
existing `VNG.CURATED_REACTIONS`:
  - Forward phenolic acylations (galloyl, coumaroyl, caffeoyl, feruloyl, benzoyl, cinnamoyl, sinapoyl)
    + reverse cinnamoyl/sinapoyl + N-hydroxycinnamoylation (plant phenolamides!)
  - Aliphatic / terpenoid acylations & deacylations (tigloyl/angeloyl, senecioyl, isovaleryl,
    2-methylbutyryl, butyryl, isobutyryl, propionyl)
  - Disaccharide, C-glycoside, & acyl-glycoside single-step jumps (C-hexosylation, dihexose 1->6/1->2,
    rutinose 1->6, neohesperidose 1->2, 6''-acetylhexose, 6''-malonylhexose, + reverse cleavages)
  - Terpene / polyketide / chain & heteroatom steps (chain_elongate_c2, geranylation/degeranylation,
    N-formylation, N-oxidation, S-oxidation/deoxygenation, O-phosphorylation/dephosphorylation,
    lactam_hydrolysis, S-methylation/demethylation, O-carbamoylation/decarbamoylation,
    N-benzoylation/debenzoylation, bromination/debromination, fluorination/defluorination)
  - Amino-acid / N-acyl conjugations (glycination, alanination, glutamylation, taurination + reverses)

Scores EVERY new reaction using the exact W19A unsupervised COCONUT->COCONUT sampler (`5,000`
clean COCONUT parents, `0` eval reads, centered against W19A's exact `background_logit = -3.946685`
so 67 original log-odds stay 100% bit-exact!).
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
import pyarrow.parquet as pq

from pipeline.evaluation import boardsim_ac_data as BAD
from pipeline.formula import rules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.virtual_np_grounded import Reaction, _delta
from pipeline.paths import INPUTS, OUT

OUT_DIR = OUT / "w23b_mass_vnp_v3_reach"
RES_DIR = Path(__file__).resolve().parent
W20C_DIR = INPUTS / "w20c_mass_vnp_v2"

# All net-new candidate natural-product biochemical reactions (strictly disjoint from VNG.CURATED_REACTIONS)
NEW_NP_REACTIONS: tuple[Reaction, ...] = (
    # --- Group A: Forward Phenolic / Aromatic Acylations & Phenolamides ---
    Reaction("o_galloylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1", _delta(C=7, H=4, O=4), "phenolic_acylation", 2, 8),
    Reaction("o_coumaroylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1", _delta(C=9, H=6, O=2), "phenolic_acylation", 2, 8),
    Reaction("o_caffeoylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1", _delta(C=9, H=6, O=3), "phenolic_acylation", 2, 8),
    Reaction("o_feruloylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1", _delta(C=10, H=8, O=3), "phenolic_acylation", 2, 8),
    Reaction("o_benzoylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)c1ccccc1", _delta(C=7, H=4, O=1), "phenolic_acylation", 2, 8),
    Reaction("o_cinnamoylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1ccccc1", _delta(C=9, H=6, O=1), "phenolic_acylation", 2, 8),
    Reaction("o_decinnamoylation", "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1ccccc1>>[#6:1][O;H1:2]", _delta(C=-9, H=-6, O=-1), "phenolic_acylation", 1, 6),
    Reaction("o_sinapoylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1", _delta(C=11, H=10, O=4), "phenolic_acylation", 2, 8),
    Reaction("o_desinapoylation", "[#6:1][O;X2:2]C(=O)[CH1]=[CH1]c1cc(O[CH3])c([O;H1])c(O[CH3])c1>>[#6:1][O;H1:2]", _delta(C=-11, H=-10, O=-4), "phenolic_acylation", 1, 6),
    Reaction("n_benzoylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)c1ccccc1", _delta(C=7, H=4, O=1), "phenolic_acylation", 2, 6),
    Reaction("n_debenzoylation", "[#7:1]C(=O)c1ccccc1>>[#7:1]", _delta(C=-7, H=-4, O=-1), "phenolic_acylation", 1, 6),
    Reaction("n_coumaroylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)cc1", _delta(C=9, H=6, O=2), "phenolic_acylation", 2, 6),
    Reaction("n_decoumaroylation", "[#7:1]C(=O)[CH1]=[CH1]c1ccc([O;H1])cc1>>[#7:1]", _delta(C=-9, H=-6, O=-2), "phenolic_acylation", 1, 6),
    Reaction("n_caffeoylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(O)c1", _delta(C=9, H=6, O=3), "phenolic_acylation", 2, 6),
    Reaction("n_decaffeoylation", "[#7:1]C(=O)[CH1]=[CH1]c1ccc([O;H1])c([O;H1])c1>>[#7:1]", _delta(C=-9, H=-6, O=-3), "phenolic_acylation", 1, 6),
    Reaction("n_feruloylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C=Cc1ccc(O)c(OC)c1", _delta(C=10, H=8, O=3), "phenolic_acylation", 2, 6),
    Reaction("n_deferuloylation", "[#7:1]C(=O)[CH1]=[CH1]c1ccc([O;H1])c(O[CH3])c1>>[#7:1]", _delta(C=-10, H=-8, O=-3), "phenolic_acylation", 1, 6),
    # --- Group B: Aliphatic & Terpenoid Acylations / Deacylations ---
    Reaction("o_tigloylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)=CC", _delta(C=5, H=6, O=1), "aliph_acylation", 2, 8),
    Reaction("o_detigloylation", "[#6:1][O;X2:2]C(=O)[C]([CH3])=[CH1][CH3]>>[#6:1][O;H1:2]", _delta(C=-5, H=-6, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_senecioylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C=C(C)C", _delta(C=5, H=6, O=1), "aliph_acylation", 2, 8),
    Reaction("o_desenecioylation", "[#6:1][O;X2:2]C(=O)[CH1]=[C]([CH3])[CH3]>>[#6:1][O;H1:2]", _delta(C=-5, H=-6, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_isovalerylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CC(C)C", _delta(C=5, H=8, O=1), "aliph_acylation", 2, 8),
    Reaction("o_deisovalerylation", "[#6:1][O;X2:2]C(=O)[CH2][CH1]([CH3])[CH3]>>[#6:1][O;H1:2]", _delta(C=-5, H=-8, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_2methylbutyrylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)CC", _delta(C=5, H=8, O=1), "aliph_acylation", 2, 8),
    Reaction("o_de2methylbutyrylation", "[#6:1][O;X2:2]C(=O)[CH1]([CH3])[CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-5, H=-8, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_butyrylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CCC", _delta(C=4, H=6, O=1), "aliph_acylation", 2, 8),
    Reaction("o_isobutyrylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)C(C)C", _delta(C=4, H=6, O=1), "aliph_acylation", 2, 8),
    Reaction("o_debutyrylation", "[#6:1][O;X2:2]C(=O)[CH2][CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-4, H=-6, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_deisobutyrylation", "[#6:1][O;X2:2]C(=O)[CH1]([CH3])[CH3]>>[#6:1][O;H1:2]", _delta(C=-4, H=-6, O=-1), "aliph_acylation", 1, 6),
    Reaction("o_propionylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)CC", _delta(C=3, H=4, O=1), "aliph_acylation", 2, 8),
    Reaction("o_depropionylation", "[#6:1][O;X2:2]C(=O)[CH2][CH3]>>[#6:1][O;H1:2]", _delta(C=-3, H=-4, O=-1), "aliph_acylation", 1, 6),
    # --- Group C: Disaccharides, C-Glycosides, & Acyl-Glycosides ---
    Reaction("c_hexosylation", "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O", _delta(C=6, H=10, O=5), "glycosylation_ext", 2, 8),
    Reaction("o_dihexosylation_16", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(COC2OC(CO)C(O)C(O)C2O)C(O)C(O)C1O", _delta(C=12, H=20, O=10), "glycosylation_ext", 2, 6),
    Reaction("o_dihexosylation_12", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1OC2OC(CO)C(O)C(O)C2O", _delta(C=12, H=20, O=10), "glycosylation_ext", 2, 6),
    Reaction(
        "o_dedihexosylation_16",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2][C;R1]2[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        _delta(C=-12, H=-20, O=-10), "glycosylation_ext", 1, 6,
    ),
    Reaction(
        "o_dedihexosylation_12",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;X2][C;R1]2[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))>>[#6:1][O;H1:2]",
        _delta(C=-12, H=-20, O=-10), "glycosylation_ext", 1, 6,
    ),
    Reaction("o_rutinosylation", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O", _delta(C=12, H=20, O=9), "glycosylation_ext", 2, 6),
    Reaction("o_neohesperidosylation", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1OC2OC(C)C(O)C(O)C2O", _delta(C=12, H=20, O=9), "glycosylation_ext", 2, 6),
    Reaction(
        "o_derutinosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2][C;R1]2[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        _delta(C=-12, H=-20, O=-9), "glycosylation_ext", 1, 6,
    ),
    Reaction(
        "o_deneohesperidosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;X2][C;R1]2[O;R1][C;R1]([CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]2([O;H1]))>>[#6:1][O;H1:2]",
        _delta(C=-12, H=-20, O=-9), "glycosylation_ext", 1, 6,
    ),
    Reaction("o_acetylhexosylation", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(COC(=O)C)C(O)C(O)C1O", _delta(C=8, H=12, O=6), "glycosylation_ext", 2, 6),
    Reaction(
        "o_deacetylhexosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2]C(=O)[CH3])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        _delta(C=-8, H=-12, O=-6), "glycosylation_ext", 1, 6,
    ),
    Reaction("o_malonylhexosylation", "[O;H1;!$(O-C=O):1]>>[O:1]C1OC(COC(=O)CC(=O)O)C(O)C(O)C1O", _delta(C=9, H=12, O=8), "glycosylation_ext", 2, 6),
    Reaction(
        "o_demalonylhexosylation",
        "[#6:1][O;X2:2][C;R1]1[O;R1][C;R1]([CH2][O;X2]C(=O)[CH2]C(=O)[O;H1])[C;R1]([O;H1])[C;R1]([O;H1])[C;R1]1([O;H1])>>[#6:1][O;H1:2]",
        _delta(C=-9, H=-12, O=-8), "glycosylation_ext", 1, 6,
    ),
    # --- Group D: Terpene / Polyketide / Chain & Heteroatom Steps ---
    Reaction("chain_elongate_c2", "[#6;!R:1][CH2;!R:2][CH3:3]>>[#6:1][CH2:2]CC[CH3:3]", _delta(C=2, H=4), "chain_ext", 1, 6),
    Reaction("c_geranylation_arom", "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)C", _delta(C=10, H=16), "terpene_ext", 2, 6),
    Reaction("o_geranylation", "[O;H1;!$(O-C=O):1]>>[O:1]CC=C(C)CCC=C(C)C", _delta(C=10, H=16), "terpene_ext", 2, 6),
    Reaction("degeranylation", "[c,O:1][CH2][CH1]=[C]([CH3])[CH2][CH2][CH1]=[C]([CH3])[CH3]>>[c,O:1]", _delta(C=-10, H=-16), "terpene_ext", 1, 6),
    Reaction("n_formylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C=O", _delta(C=1, O=1), "heteroatom_ext", 1, 6),
    Reaction("n_oxidation_aliph", "[#7;X3;H0;+0;!$(N=O);!$(N-O);!$(N-C=O);!a:1]>>[#7+:1][O-]", _delta(O=1), "heteroatom_ext", 1, 6),
    Reaction("n_oxidation_arom", "[n;X2;H0;+0:1]>>[n+:1][O-]", _delta(O=1), "heteroatom_ext", 1, 6),
    Reaction("s_oxidation_thioether", "[#16;X2;H0;+0;!a:1]>>[#16:1]=O", _delta(O=1), "heteroatom_ext", 1, 6),
    Reaction("s_oxidation_sulfoxide", "[#16;X3;+0:1]=[O:2]>>[#16:1](=[O:2])=O", _delta(O=1), "heteroatom_ext", 1, 6),
    Reaction("s_deoxygenation", "[#16;X3:1]=O>>[#16;X2:1]", _delta(O=-1), "heteroatom_ext", 1, 6),
    Reaction("o_phosphorylation", "[O;H1;!$(O-C=O);!$(O-P):1]>>[O:1]P(=O)(O)O", _delta(H=1, O=3, P=1), "heteroatom_ext", 1, 8),
    Reaction("o_dephosphorylation", "[#6:1][O;X2:2]P(=O)([O;H1])[O;H1]>>[#6:1][O;H1:2]", _delta(H=-1, O=-3, P=-1), "heteroatom_ext", 1, 6),
    Reaction("lactam_hydrolysis", "([C;R:1](=[O:2])[N;R:3][#6;R:4])>>([C:1](=[O:2])O.[N:3][#6:4])", _delta(H=2, O=1), "heteroatom_ext", 1, 6),
    Reaction("s_methylation", "[S;H1:1]>>[S:1]C", _delta(C=1, H=2), "heteroatom_ext", 1, 6),
    Reaction("s_demethylation", "[#6:1][S;X2:2][CH3]>>[#6:1][S;H1:2]", _delta(C=-1, H=-2), "heteroatom_ext", 1, 6),
    Reaction("o_carbamoylation", "[O;H1;!$(O-C=O):1]>>[O:1]C(=O)N", _delta(C=1, H=1, N=1, O=1), "heteroatom_ext", 2, 6),
    Reaction("o_decarbamoylation", "[#6:1][O;X2:2]C(=O)[NH2]>>[#6:1][O;H1:2]", _delta(C=-1, H=-1, N=-1, O=-1), "heteroatom_ext", 1, 6),
    Reaction("bromination_arom", "[c;H1:1]>>[c:1]Br", _delta(H=-1, Br=1), "halogen_ext", 2, 6),
    Reaction("debromination_arom", "[c:1]Br>>[c:1]", _delta(H=1, Br=-1), "halogen_ext", 1, 6),
    Reaction("fluorination_arom", "[c;H1:1]>>[c:1]F", _delta(H=-1, F=1), "halogen_ext", 2, 6),
    Reaction("defluorination_arom", "[c:1]F>>[c:1]", _delta(H=1, F=-1), "halogen_ext", 1, 6),
    # --- Group E: Amino-Acid / N-Acyl Conjugations ---
    Reaction("acid_glycination", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])NCC(=O)O", _delta(C=2, H=3, N=1, O=1), "aa_conjugation", 1, 6),
    Reaction("amine_glycination", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)CN", _delta(C=2, H=3, N=1, O=1), "aa_conjugation", 1, 6),
    Reaction("acid_deglycination", "[C:1](=[O:2])[NH1][CH2]C(=O)[O;H1]>>[C:1](=[O:2])O", _delta(C=-2, H=-3, N=-1, O=-1), "aa_conjugation", 1, 6),
    Reaction("amine_deglycination", "[#7:1]C(=O)[CH2][NH2]>>[#7:1]", _delta(C=-2, H=-3, N=-1, O=-1), "aa_conjugation", 1, 6),
    Reaction("acid_alanination", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])NC(C)C(=O)O", _delta(C=3, H=5, N=1, O=1), "aa_conjugation", 2, 6),
    Reaction("amine_alanination", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)C(C)N", _delta(C=3, H=5, N=1, O=1), "aa_conjugation", 2, 6),
    Reaction("acid_dealanination", "[C:1](=[O:2])[NH1][CH1]([CH3])C(=O)[O;H1]>>[C:1](=[O:2])O", _delta(C=-3, H=-5, N=-1, O=-1), "aa_conjugation", 1, 6),
    Reaction("amine_dealanination", "[#7:1]C(=O)[CH1]([CH3])[NH2]>>[#7:1]", _delta(C=-3, H=-5, N=-1, O=-1), "aa_conjugation", 1, 6),
    Reaction("amine_glutamylation", "[N;H1,H2;!$(N=*);!$(N-C=O):1]>>[N:1]C(=O)CCC(N)C(=O)O", _delta(C=5, H=7, N=1, O=3), "aa_conjugation", 2, 6),
    Reaction("acid_glutamylation", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])NC(CCC(=O)O)C(=O)O", _delta(C=5, H=7, N=1, O=3), "aa_conjugation", 2, 6),
    Reaction("amine_deglutamylation", "[#7:1]C(=O)[CH2][CH2][CH1]([NH2])C(=O)[O;H1]>>[#7:1]", _delta(C=-5, H=-7, N=-1, O=-3), "aa_conjugation", 1, 6),
    Reaction("acid_deglutamylation", "[C:1](=[O:2])[NH1][CH1](C(=O)[O;H1])[CH2][CH2]C(=O)[O;H1]>>[C:1](=[O:2])O", _delta(C=-5, H=-7, N=-1, O=-3), "aa_conjugation", 1, 6),
    Reaction("acid_taurination", "[C:1](=[O:2])[O;H1]>>[C:1](=[O:2])NCCS(=O)(=O)O", _delta(C=2, H=5, N=1, O=2, S=1), "aa_conjugation", 1, 6),
    Reaction("acid_detaurination", "[C:1](=[O:2])[NH1][CH2][CH2]S(=O)(=O)[O;H1]>>[C:1](=[O:2])O", _delta(C=-2, H=-5, N=-1, O=-2, S=-1), "aa_conjugation", 1, 6),
)

NEW_RXNS_BY_NAME: dict[str, Reaction] = {r.name: r for r in NEW_NP_REACTIONS}
EXISTING_RXN_NAMES = frozenset(r.name for r in VNG.CURATED_REACTIONS)
assert len(NEW_RXNS_BY_NAME) == len(NEW_NP_REACTIONS), "Duplicate reaction name in NEW_NP_REACTIONS!"
assert not (set(NEW_RXNS_BY_NAME) & EXISTING_RXN_NAMES), f"Overlap with VNG: {set(NEW_RXNS_BY_NAME) & EXISTING_RXN_NAMES}"


def self_test_reactions() -> dict[str, Any]:
    """Verify every single new SMIRKS compiles, fires on a real test molecule, and strictly
    conserves exact formula delta under pure RDKit!"""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    # Small bank of diverse real organic test scaffolds so every reaction fires at least once
    test_scaffolds = [
        "Oc1ccc(CC(=O)O)cc1",                                  # 4-hydroxyphenylacetic acid (phenol + COOH + arom CH)
        "NCCc1ccc(O)cc1",                                      # tyramine (NH2 + phenol + arom CH)
        "CCCCCC(=O)O",                                         # hexanoic acid (chain_elongate_c2 + COOH)
        "CN(C)CCc1ccccc1",                                     # tertiary amine
        "c1ccncc1C",                                           # pyridine
        "CSCc1ccccc1",                                         # thioether + S-methyl
        "C[S](=O)Cc1ccccc1",                                   # sulfoxide
        "SCc1ccccc1",                                          # thiol
        "O=C1CCCN1C",                                          # lactam
        "Brc1ccccc1F",                                         # aryl Br + F
        # Reverse-direction substrates:
        "O=C(C=Cc1ccccc1)Oc1ccccc1",                           # cinnamate ester
        "COc1cc(C=CC(=O)Oc2ccccc2)cc(OC)c1O",                  # sinapate ester
        "O=C(c1ccccc1)NCCc1ccccc1",                            # N-benzoyl
        "O=C(C=Cc1ccc(O)cc1)NCCc1ccccc1",                      # N-coumaroyl
        "O=C(C=Cc1ccc(O)c(O)c1)NCCc1ccccc1",                   # N-caffeoyl
        "COc1cc(C=CC(=O)NCCc2ccccc2)ccc1O",                    # N-feruloyl
        "CC=C(C)C(=O)Oc1ccccc1",                               # tigloyl ester
        "CC(C)=CC(=O)Oc1ccccc1",                               # senecioyl ester
        "CC(C)CC(=O)Oc1ccccc1",                                # isovaleryl ester
        "CCC(C)C(=O)Oc1ccccc1",                                # 2-methylbutyryl ester
        "CCCC(=O)Oc1ccccc1",                                   # butyryl ester
        "CC(C)C(=O)Oc1ccccc1",                                 # isobutyryl ester
        "CCC(=O)Oc1ccccc1",                                    # propionyl ester
        "CC(C)=CCCC(C)=CCc1ccc(O)cc1",                         # geranyl phenol
        "O=P(O)(O)Oc1ccccc1",                                  # aryl phosphate
        "NC(=O)Oc1ccccc1",                                     # carbamate
        "O=C(O)CNC(=O)c1ccccc1",                               # hippuric acid (acid_deglycination)
        "NCC(=O)Nc1ccccc1",                                    # glycinamide (amine_deglycination)
        "CC(NC(=O)c1ccccc1)C(=O)O",                            # N-benzoylalanine
        "CC(N)C(=O)Nc1ccccc1",                                 # alaninamide
        "NC(CCC(=O)Nc1ccccc1)C(=O)O",                          # gamma-glutamylamide
        "O=C(O)CCC(NC(=O)c1ccccc1)C(=O)O",                     # N-benzoylglutamate
        "O=C(NCCS(=O)(=O)O)c1ccccc1",                          # taurine conjugate
        "OCC1OC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C(O)C(O)C1O",     # 1->6 dihexoside
        "OCC1OC(Oc2ccccc2)C(OC2OC(CO)C(O)C(O)C2O)C(O)C1O",     # 1->2 dihexoside
        "CC1OC(OCC2OC(Oc3ccccc3)C(O)C(O)C2O)C(O)C(O)C1O",      # rutinoside
        "CC1OC(OC2C(O)C(O)C(CO)OC2Oc2ccccc2)C(O)C(O)C1O",      # neohesperidoside
        "CC(=O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",                  # 6''-acetylglucoside
        "O=C(O)CC(=O)OCC1OC(Oc2ccccc2)C(O)C(O)C1O",            # 6''-malonylglucoside
    ]
    mols = []
    for s in test_scaffolds:
        m = VNG._prepare_parent_mol(s)
        assert m is not None, f"Failed test scaffold {s}"
        c = VNG._mol_neutral_counts(m)
        assert c is not None
        mols.append((s, m, c))

    tested = {}
    for r in NEW_NP_REACTIONS:
        d_arr = np.asarray(r.delta, dtype=np.int64)
        n_ok = 0
        ex_prod = ""
        for _s, pmol, pc in mols:
            tc = pc + d_arr
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            prods = VNG.apply_reaction_to_mol(pmol, r, tc, max_products=4)
            if prods:
                n_ok += len(prods)
                if not ex_prod:
                    ex_prod = prods[0]
        assert n_ok > 0, f"Reaction {r.name} NEVER fired on any test scaffold! SMIRKS={r.smirks}"
        tested[r.name] = {"n_test_prods": n_ok, "example": ex_prod}
    return tested


_COCO_KEYS: frozenset[str] = frozenset()


def _init_worker(coco_keys: frozenset[str]) -> None:
    global _COCO_KEYS
    _COCO_KEYS = coco_keys


def _calibrate_chunk(chunk: list[tuple[str, int]]) -> dict[str, tuple[int, int, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    rxns = NEW_NP_REACTIONS
    deltas = [np.asarray(r.delta, dtype=np.int64) for r in rxns]
    coco_keys = _COCO_KEYS

    fired = [0] * len(rxns)
    n_prod = [0] * len(rxns)
    n_hit = [0] * len(rxns)
    for smi, fk in chunk:
        pmol = VNG._prepare_parent_mol(smi)
        if pmol is None:
            continue
        pc = rules.unpack_keys([fk])[0]
        for ri, r in enumerate(rxns):
            tc = pc + deltas[ri]
            if (tc < 0).any() or (tc > rules.KEY_MAX).any():
                continue
            if not rules.valid(tc.reshape(1, -1))[0]:
                continue
            prods = VNG.apply_reaction_to_mol(pmol, r, tc, max_products=16)
            if not prods:
                continue
            fired[ri] += 1
            n_prod[ri] += len(prods)
            for psmi in prods:
                m = Chem.MolFromSmiles(psmi)
                if m is None:
                    continue
                try:
                    pik = Chem.MolToInchiKey(m)[:14]
                except Exception:
                    continue
                if pik in coco_keys:
                    n_hit[ri] += 1
    return {rxns[i].name: (fired[i], n_prod[i], n_hit[i]) for i in range(len(rxns))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-sample", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BAD.assert_no_casmi([W20C_DIR / "clean_parents.parquet", W20C_DIR / "rxn_logodds.json"])

    # 1. Pure-RDKit unit self-test on every new SMIRKS reaction
    tested = self_test_reactions()
    print(f"[self-test] ALL {len(tested)}/{len(NEW_NP_REACTIONS)} new SMIRKS reactions PASSED exact formula conservation!", flush=True)

    # 2. Unsupervised COCONUT->COCONUT calibration (exact W19A sampler & background_logit!)
    prot_keys = BAD.load_final_slice_t1_keys()
    parents = pq.read_table(
        W20C_DIR / "clean_parents.parquet",
        columns=["comp_key", "ik14", "smiles", "formula_key", "in_coconut", "parent_tier"],
    ).to_pandas()
    assert int(parents["comp_key"].isin(prot_keys).sum()) == 0
    assert int(parents["ik14"].isin(prot_keys).sum()) == 0
    coco = parents.loc[(parents["parent_tier"] == 0) & (parents["in_coconut"] == True)].reset_index(drop=True)  # noqa: E712
    coco_keys = frozenset(coco["ik14"].astype(str).tolist()) | frozenset(coco["comp_key"].astype(str).tolist())

    w19a_lo = json.loads((W20C_DIR / "rxn_logodds.json").read_text(encoding="utf-8"))
    p_bg = float(w19a_lo["background_hit_rate"])
    logit_bg = float(w19a_lo["background_logit"])
    prior_n = 10.0  # Empirical-Bayes prior centered at p_bg (0-hit/0-prod rxns get lo=0.0 instead of +3.95!)

    rng = np.random.default_rng(args.seed)
    n_take = min(int(args.n_sample), len(coco))
    sel = np.sort(rng.choice(len(coco), size=n_take, replace=False))
    sampled = list(zip(coco["smiles"].iloc[sel].tolist(), coco["formula_key"].iloc[sel].to_numpy(dtype=np.uint64).tolist()))

    n_w = min(int(args.workers), 16)
    chunk_sz = max(1, (len(sampled) + n_w * 4 - 1) // (n_w * 4))
    chunks = [sampled[i : i + chunk_sz] for i in range(0, len(sampled), chunk_sz)]
    totals: dict[str, list[int]] = {r.name: [0, 0, 0] for r in NEW_NP_REACTIONS}
    with ProcessPoolExecutor(
        max_workers=n_w, mp_context=get_context("fork"), initializer=_init_worker, initargs=(coco_keys,)
    ) as ex:
        for part in ex.map(_calibrate_chunk, chunks):
            for rn, (fc, pc, hc) in part.items():
                totals[rn][0] += fc
                totals[rn][1] += pc
                totals[rn][2] += hc

    per_rxn: dict[str, Any] = {}
    new_logodds: dict[str, float] = {}
    existing_deltas = set(VNG.UNIQUE_DELTAS)
    for r in NEW_NP_REACTIONS:
        fc, pc, hc = totals[r.name]
        p_r = (hc + prior_n * p_bg) / (pc + prior_n)
        raw_lo = math.log(p_r / max(1e-12, 1.0 - p_r))
        centered_lo = raw_lo - logit_bg
        new_logodds[r.name] = round(centered_lo, 6)
        per_rxn[r.name] = {
            "category": r.category,
            "delta": list(r.delta),
            "delta_mass": round(float(np.asarray(r.delta, dtype=np.float64) @ rules.MASSES), 6),
            "is_new_delta": bool(r.delta not in existing_deltas),
            "n_parents_fired": int(fc),
            "n_products": int(pc),
            "n_coco_hits": int(hc),
            "hit_rate": round(hc / max(1, pc), 6),
            "smoothed_rate": round(p_r, 6),
            "logodds": round(centered_lo, 6),
        }

    # Merged logodds (exact W19A 67 + new reactions)
    merged_lo = dict(w19a_lo["logodds"])
    merged_lo.update(new_logodds)
    payload = {
        "schema_version": "w23b_u2_rxn_logodds/v1",
        "casmi_files_read": 0,
        "eval_reads": 0,
        "seed": int(args.seed),
        "n_sampled_coco_parents": int(n_take),
        "background_logit_w19a_anchor": logit_bg,
        "n_existing_rxns": len(VNG.CURATED_REACTIONS),
        "n_new_rxns": len(NEW_NP_REACTIONS),
        "n_new_unique_deltas": len({r.delta for r in NEW_NP_REACTIONS} - existing_deltas),
        "new_logodds": new_logodds,
        "merged_logodds": merged_lo,
        "new_reactions": per_rxn,
        "seconds": round(time.time() - t0, 2),
    }
    (OUT_DIR / "u2_rxn_logodds.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (RES_DIR / "u2_rxn_logodds.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== UNSUPERVISED COCONUT->COCONUT CALIBRATION ({len(NEW_NP_REACTIONS)} NEW REACTIONS, {payload['seconds']}s) ===", flush=True)
    for rn, info in sorted(per_rxn.items(), key=lambda kv: (-kv[1]["n_coco_hits"], -kv[1]["logodds"])):
        tag = "NEW_Δ" if info["is_new_delta"] else "ADD_R"
        print(
            f"  {rn:28s} [{tag}] dm={info['delta_mass']:+8.3f} | fired={info['n_parents_fired']:4d} "
            f"prods={info['n_products']:5d} hits={info['n_coco_hits']:4d} ({100*info['hit_rate']:5.2f}%) | lo={info['logodds']:+6.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
