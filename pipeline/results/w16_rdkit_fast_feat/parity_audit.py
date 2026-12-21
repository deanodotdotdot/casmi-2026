"""Phase 3: 100% bit-exact parity audit on 10,000+ real dev04 SMILES + nasty edge cases.

Strictly enforces read-time predicates (`is_dev04 == True`, folds 0-4, ZERO CASMI / sealed_1_3 / external_check).
Verifies every single component against the production Python/RDKit reference implementations:
  - `competition_key` (`pipeline/formula_to_isomer/structures.py`)
  - `ens4` Morgan-4096 r=2 count FP (`pipeline/isomer_rank/fingerprint.py`)
  - `W13-C1` `fp5286` (`pipeline/subformula_ranker/fp_targets.py`)
  - `F7-AnaCross` `chem_record` (`pipeline/orth_anacross/common.py`)
  - `GLACIER v2` / `FLARE` / `W13-C1` compact molecular graph (`pipeline/flare/graph_data.py`)
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from pipeline.fast_chem import batch_featurize_all
from pipeline.flare.graph_data import featurize_compact_graph
from pipeline.formula_to_isomer.structures import competition_key
from pipeline.isomer_rank.fingerprint import fingerprint as ens4_fingerprint
from pipeline.orth_anacross.common import chem_record as anacross_chem_record
from pipeline.results.w16_rdkit_fast_feat.bench_baseline import load_dev04_smiles
from pipeline.subformula_ranker.fp_targets import compute_fp_5286, pack_bits_5286

EDGE_CASES: list[tuple[str, str]] = [
    ("empty", ""),
    ("invalid_syntax", "not_a_smiles!!!"),
    ("invalid_valence", "C(C)(C)(C)(C)C"),
    ("disconnected_salt", "CC(=O)[O-].[Na+]"),
    ("zwitterion_glycine", "C(C(=O)[O-])[NH3+]"),
    ("zwitterion_betaine", "C[N+](C)(C)CC(=O)[O-]"),
    ("quaternary_ammonium", "C[N+](C)(C)C"),
    ("keto_enol_acetylacetone", "CC(=O)CC(=O)C"),
    ("keto_enol_enol_form", "CC(=O)C=C(O)C"),
    ("lactam_2_pyridone", "O=c1cccc[nH]1"),
    ("lactim_2_hydroxypyridine", "Oc1ccccn1"),
    ("imidazole_taut_1", "Cc1c[nH]cn1"),
    ("imidazole_taut_2", "Cc1nc[nH]c1"),
    ("emodin_polyphenol", "Cc1cc(O)c2c(c1)C(=O)c1cc(O)cc(O)c1C2=O"),
    ("isotope_13C_deuterium", "[13CH3][2H]"),
    ("isotope_benzene", "[13c]1ccccc1"),
    ("radical_tempo", "CC1(C)CCCC(C)(C)N1[O]"),
    ("stereoisomer_R", "N[C@@H](C)C(=O)O"),
    ("stereoisomer_S", "N[C@H](C)C(=O)O"),
    ("ez_alkene_E", "C/C=C/C"),
    ("ez_alkene_Z", "C/C=C\\C"),
    ("fused_polyaromatic_pyrene", "c1cc2ccc3cccc4ccc(c1)c2c34"),
    ("halogens_all", "FC(Cl)(Br)I"),
    ("organophosphate", "COP(=O)(OC)OC"),
    ("phosphonic_acid", "CP(=O)(O)O"),
    ("sulfoxide_sulfone", "CS(=O)C.CS(=O)(=O)C"),
    ("nitro_methane", "C[N+](=O)[O-]"),
    ("aci_nitro", "C=[N+]([O-])O"),
    ("oxime_acetoxime", "CC(=NO)C"),
    ("guanidine", "NC(=N)N"),
    ("peptide_multi_amide", "CC(N)C(=O)NC(C)C(=O)NC(C)C(=O)NC(C)C(=O)O"),
    ("small_2_atom", "CO"),
    ("single_atom_C", "C"),
    ("boron_compound", "OB(O)c1ccccc1"),
    ("silicon_compound", "C[Si](C)(C)O"),
    ("selenium_compound", "C[Se]C"),
    ("r1_dev04_phosphonic_single_bonds", "CCCCOCC(C)OCC(C)OCC(C)OP(O)OC(C)COC(C)COC(C)COCCCC"),
    ("r1_phosphorous_acid", "OP(O)O"),
    ("r1_sulfinic_acid", "OC(C)=S(=O)=O"),
    ("r1_seleninic_amidine", "NC(N)=[Se](=O)=O"),
    ("r1_deuterated_methanol", "[2H]OC"),
    ("r1_deuterated_formaldehyde", "[2H]C([2H])=O"),
    ("r1_deuterated_imidic_acid", "[2H]OC(=N)C"),
]


def _ref_chunk(smis: list[str]) -> list[dict[str, Any]]:
    out = []
    for s in smis:
        ck = competition_key(s)
        e4 = ens4_fingerprint(s)
        fp5 = pack_bits_5286(compute_fp_5286(s))
        ana = anacross_chem_record(s)
        g = featurize_compact_graph(s, fp16_x=False)
        out.append({"ck": ck, "e4": e4, "fp5": fp5, "ana": ana, "g": g})
    return out


def audit_batch(smiles: list[str], n_workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    got = batch_featurize_all(smiles, fp16_x=False, n_threads=min(n_workers, 8))
    t_native = time.perf_counter() - t0

    # Compute Python/RDKit references in parallel (<= 8 processes)
    chunk_size = max(1, (len(smiles) + n_workers - 1) // n_workers)
    chunks = [smiles[i : i + chunk_size] for i in range(0, len(smiles), chunk_size)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(n_workers, 8)) as ex:
        ref_parts = list(ex.map(_ref_chunk, chunks))
    refs = [r for p in ref_parts for r in p]
    t_ref = time.perf_counter() - t0

    lens, idx, cnt = got["ens4"]
    offs = np.r_[0, np.cumsum(np.maximum(lens, 0))]

    mismatches = {
        "competition_key": 0,
        "ens4": 0,
        "fp5286": 0,
        "anacross_ok": 0,
        "anacross_ik14": 0,
        "anacross_mass": 0,
        "anacross_elem": 0,
        "anacross_fps": 0,
        "graph_none": 0,
        "graph_chem75": 0,
        "graph_rwpe_gt1e6": 0,
        "graph_degree": 0,
        "graph_spatial_pos": 0,
        "graph_bond_feats": 0,
        "graph_path_edge_idx": 0,
    }
    max_abs_diff = {
        "anacross_mass": 0.0,
        "graph_chem75": 0.0,
        "graph_rwpe_f32": 0.0,
        "graph_bond_feats": 0.0,
    }
    examples: list[dict[str, Any]] = []

    for i, (s, ref) in enumerate(zip(smiles, refs)):
        # 1. competition_key
        if ref["ck"] != got["competition_keys"][i]:
            mismatches["competition_key"] += 1
            if len(examples) < 10:
                examples.append({"type": "competition_key", "i": i, "s": s, "ref": ref["ck"], "got": got["competition_keys"][i]})

        # 2. ens4
        if ref["e4"] is None:
            if lens[i] != -1:
                mismatches["ens4"] += 1
        else:
            ri, rc = ref["e4"]
            gi = idx[offs[i] : offs[i + 1]]
            gc = cnt[offs[i] : offs[i + 1]]
            if not (np.array_equal(ri, gi) and np.array_equal(rc, gc)):
                mismatches["ens4"] += 1
                if len(examples) < 10:
                    examples.append({"type": "ens4", "i": i, "s": s})

        # 3. fp5286
        if not np.array_equal(ref["fp5"], got["fp5286"][0][i]):
            mismatches["fp5286"] += 1
            if len(examples) < 10:
                examples.append({"type": "fp5286", "i": i, "s": s})

        # 4. anacross
        ra = ref["ana"]
        if ra is None:
            if got["anacross"]["ok"][i]:
                mismatches["anacross_ok"] += 1
        else:
            if not got["anacross"]["ok"][i]:
                mismatches["anacross_ok"] += 1
            else:
                if got["anacross"]["ik14"][i] != ra["ik14"]:
                    mismatches["anacross_ik14"] += 1
                dm = abs(float(got["anacross"]["mass"][i]) - float(ra["mass"]))
                max_abs_diff["anacross_mass"] = max(max_abs_diff["anacross_mass"], dm)
                if dm > 0.0:
                    mismatches["anacross_mass"] += 1
                if not np.array_equal(got["anacross"]["elem"][i], ra["elem"]):
                    mismatches["anacross_elem"] += 1
                if not (
                    np.array_equal(got["anacross"]["fp1"][i], ra["fp1"])
                    and np.array_equal(got["anacross"]["fp2"][i], ra["fp2"])
                    and np.array_equal(got["anacross"]["fp3"][i], ra["fp3"])
                    and np.array_equal(got["anacross"]["fpm"][i], ra["fpm"])
                ):
                    mismatches["anacross_fps"] += 1

        # 5. graph
        rg = ref["g"]
        gg = got["graphs"][i]
        if (rg is None) != (gg is None):
            mismatches["graph_none"] += 1
            if len(examples) < 10:
                examples.append({"type": "graph_none", "i": i, "s": s, "ref_none": rg is None, "got_none": gg is None})
        elif rg is not None:
            d_chem = float(np.max(np.abs(rg["x"][:, :75] - gg["x"][:, :75])))
            d_rwpe = float(np.max(np.abs(rg["x"][:, 75:] - gg["x"][:, 75:])))
            d_bf = float(np.max(np.abs(rg["bond_feats"] - gg["bond_feats"])))
            max_abs_diff["graph_chem75"] = max(max_abs_diff["graph_chem75"], d_chem)
            max_abs_diff["graph_rwpe_f32"] = max(max_abs_diff["graph_rwpe_f32"], d_rwpe)
            max_abs_diff["graph_bond_feats"] = max(max_abs_diff["graph_bond_feats"], d_bf)
            if d_chem > 0.0:
                mismatches["graph_chem75"] += 1
            if d_rwpe > 1e-6:
                mismatches["graph_rwpe_gt1e6"] += 1
            if not np.array_equal(rg["degree"], gg["degree"]):
                mismatches["graph_degree"] += 1
            if not np.array_equal(rg["spatial_pos"], gg["spatial_pos"]):
                mismatches["graph_spatial_pos"] += 1
            if d_bf > 0.0:
                mismatches["graph_bond_feats"] += 1
            if not np.array_equal(rg["path_edge_idx"], gg["path_edge_idx"]):
                mismatches["graph_path_edge_idx"] += 1

    return {
        "n_molecules": len(smiles),
        "native_seconds_8c": t_native,
        "ref_seconds_8p": t_ref,
        "mismatches": mismatches,
        "total_mismatches": sum(mismatches.values()),
        "max_abs_diff": max_abs_diff,
        "examples": examples,
    }


def main() -> None:
    n_dev04 = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    print(f"Auditing {len(EDGE_CASES)} nasty edge cases...")
    edge_res = audit_batch([s for _, s in EDGE_CASES], n_workers=4)
    print(f"  Edge cases total_mismatches={edge_res['total_mismatches']} max_abs_diff={edge_res['max_abs_diff']}")
    if edge_res["examples"]:
        print("  Edge examples:", edge_res["examples"])

    print(f"Loading {n_dev04} unique real dev04 candidate SMILES (folds 0-4, is_dev04=True)...")
    dev_smis = load_dev04_smiles(n_samples=n_dev04, seed=42)
    print(f"Running full 5-component parity audit on {len(dev_smis)} dev04 SMILES...")
    dev_res = audit_batch(dev_smis, n_workers=8)
    print(f"  dev04 ({len(dev_smis)} mols) total_mismatches={dev_res['total_mismatches']}")
    print(f"  mismatches={dev_res['mismatches']}")
    print(f"  max_abs_diff={dev_res['max_abs_diff']}")
    if dev_res["examples"]:
        print("  dev04 examples:", dev_res["examples"])

    out = {"edge_cases": edge_res, "dev04": dev_res}
    out_path = Path(__file__).resolve().parent / "parity_audit.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    assert edge_res["total_mismatches"] == 0, f"Edge case mismatches: {edge_res['mismatches']}"
    assert dev_res["total_mismatches"] == 0, f"dev04 mismatches: {dev_res['mismatches']}"


if __name__ == "__main__":
    main()
