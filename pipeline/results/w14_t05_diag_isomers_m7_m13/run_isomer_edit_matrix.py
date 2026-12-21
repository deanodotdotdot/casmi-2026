"""Wave 14 Task Card T05 (M13): Structural Edit-Type Close-Isomer Matrix Across All 7+ Channels.

Read-only CPU diagnostic (0 CU, ZERO CASMI / external_check reads).
Extends PG-04's close-isomer pair audit (Morgan r=2 2048-bit Tanimoto >= 0.50, same formula)
across all dev04_cube channels (GLACIER v2, ICEBERG, ranker_ens4, FLARE v1, FLARE v2,
W13-C1 H1, W13-C1 H2, W13-C1 H1+H2, combiner_v2 spectral & total, and measured Reference)
split by RDKit rdFMCS structural edit type, dataset slice, polarity, adduct class, and
element class (CHO vs CHNO).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFMCS, rdFingerprintGenerator  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as JUDGE  # noqa: E402
from pipeline.isomer_rank import combiner as COMBINER  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as SCV2  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS_DIR = Path(__file__).resolve().parent
CUBE_DIR = INPUTS / "dev04_cube"
W13C1_PARQUET = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

EDIT_TYPES: tuple[str, ...] = (
    "hydroxyl_position",
    "methyl_methoxy_position",
    "sugar_position",
    "ring_scaffold_change",
    "stereoisomer",
    "other_functional_group",
)

CHANNELS: tuple[tuple[str, str], ...] = (
    ("glacier_v2", "GLACIER v2"),
    ("iceberg", "ICEBERG"),
    ("ranker_ens4", "ranker_ens4"),
    ("flare_v1", "FLARE v1"),
    ("flare_v2", "FLARE v2"),
    ("w13c1_h1", "W13-C1 H1"),
    ("w13c1_h2", "W13-C1 H2"),
    ("w13c1_h12_shipped_75_25", "W13-C1 H1+H2 (75/25 shipped)"),
    ("w13c1_h12_50_50_not_shipped", "W13-C1 H1+H2 (50/50 unshipped)"),
    ("combiner_v2_spec", "combiner_v2 (spectral)"),
    ("combiner_v2_tot", "combiner_v2 (total)"),
    ("reference", "Reference"),
)

SEED = 20261205


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Structural edit-type classifier (RDKit rdFMCS + sp3 glycoside + scaffold)
# ---------------------------------------------------------------------------
def sugar_ring_atom_sets(mol: Chem.Mol) -> list[set[int]]:
    """Detect true pyranose (6-ring) and furanose (5-ring) sugar rings.

    Requires:
      - 5- or 6-membered aliphatic ring with exactly 1 ring oxygen and (len-1) sp3 ring carbons
      - NO carbonyl (=O) attached to any ring carbon (excludes lactones / limonoids!)
      - At least 3 (6-ring) or 2 (5-ring) ring carbons carrying a single-bonded exocyclic O or N
        (hydroxyl, glycosidic ether, or amino sugar substituent), OR >=2 with an exocyclic -CH2OH/-CH2OR.
    """
    ri = mol.GetRingInfo()
    sugars: list[set[int]] = []
    for ring in ri.AtomRings():
        rlen = len(ring)
        if rlen not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        o_atoms = [a for a in atoms if a.GetAtomicNum() == 8 and not a.GetIsAromatic()]
        c_atoms = [
            a
            for a in atoms
            if a.GetAtomicNum() == 6
            and not a.GetIsAromatic()
            and a.GetHybridization() == Chem.HybridizationType.SP3
        ]
        if len(o_atoms) != 1 or len(c_atoms) != rlen - 1:
            continue
        ring_set = set(ring)
        has_carbonyl = False
        exo_on = 0
        has_ch2o = False
        for c in c_atoms:
            c_has_on = False
            for bond in c.GetBonds():
                nb = bond.GetOtherAtom(c)
                if nb.GetIdx() in ring_set:
                    continue
                if bond.GetBondType() != Chem.BondType.SINGLE:
                    if nb.GetAtomicNum() == 8:
                        has_carbonyl = True
                    continue
                if nb.GetAtomicNum() in (7, 8):
                    c_has_on = True
                elif nb.GetAtomicNum() == 6 and nb.GetHybridization() == Chem.HybridizationType.SP3:
                    # Check exocyclic -CH2OH / -CH2OR (C6 of hexose or C5 of furanose)
                    for b2 in nb.GetBonds():
                        nb2 = b2.GetOtherAtom(nb)
                        if nb2.GetIdx() != c.GetIdx() and nb2.GetAtomicNum() == 8 and b2.GetBondType() == Chem.BondType.SINGLE:
                            has_ch2o = True
            if c_has_on:
                exo_on += 1
        if has_carbonyl:
            continue
        min_exo = 3 if (rlen == 6 and not has_ch2o) else 2
        if exo_on >= min_exo:
            sugars.append(ring_set)
    return sugars


def ring_signature(mol: Chem.Mol) -> tuple[int, ...]:
    return tuple(sorted(len(r) for r in mol.GetRingInfo().AtomRings()))


def generic_scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumAtoms() == 0:
            return ""
        gen = MurckoScaffold.MakeScaffoldGeneric(sc)
        return Chem.MolToSmiles(gen)
    except Exception:
        return ""


_FG_SMARTS: tuple[tuple[str, Chem.Mol], ...] = tuple(
    (name, Chem.MolFromSmarts(smarts))
    for name, smarts in (
        ("hydroxyl", "[OX2H]"),
        ("aldehyde", "[CX3H1](=O)[#6]"),
        ("ketone", "[#6][CX3](=O)[#6]"),
        ("carboxyl", "[CX3](=O)[OX2H1]"),
        ("ester", "[#6][CX3](=O)[OX2][#6]"),
        ("methoxy", "[OX2]([#6])[CX4H3]"),
        ("amine_nh2", "[NX3;H2;!$(NC=O)]"),
    )
)


def fg_profile(mol: Chem.Mol) -> tuple[int, ...]:
    """Counts of key functional groups to distinguish positional isomerism from FG isomerism."""
    return tuple(len(mol.GetSubstructMatches(pat)) for _, pat in _FG_SMARTS)


def _is_pure_hydroxyl(mol: Chem.Mol, rem_idxs: set[int]) -> bool:
    if not rem_idxs:
        return False
    for idx in rem_idxs:
        a = mol.GetAtomWithIdx(idx)
        if a.GetAtomicNum() != 8 or a.GetDegree() != 1 or a.GetTotalNumHs() < 1:
            return False
    return True


def _is_pure_methyl_methoxy(mol: Chem.Mol, rem_idxs: set[int]) -> bool:
    if not rem_idxs:
        return False
    for idx in rem_idxs:
        a = mol.GetAtomWithIdx(idx)
        z = a.GetAtomicNum()
        if z == 6 and a.GetDegree() == 1 and a.GetTotalNumHs() == 3:
            continue  # -CH3 (includes O-methylation swaps where CH3 moves between -OH sites)
        if z == 8 and a.GetDegree() == 2 and a.GetTotalNumHs() == 0:
            has_ch3 = any(
                nb.GetIdx() in rem_idxs
                and nb.GetAtomicNum() == 6
                and nb.GetDegree() == 1
                and nb.GetTotalNumHs() == 3
                for nb in a.GetNeighbors()
            )
            if has_ch3:
                continue  # -O- of -OCH3
            return False
        return False
    return True


def classify_pair_edit_type(smi_a: str, smi_b: str, *, mcs_timeout: int = 1) -> tuple[str, dict[str, Any]]:
    """Classify one same-formula close-isomer pair (smi_a, smi_b) into one of the 6 edit types."""
    ma = Chem.MolFromSmiles(smi_a)
    mb = Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return "other_functional_group", {"parse_error": True}

    # (e) Stereoisomer check: identical flat connectivity (IK14 after removing stereo)
    ma_ns = Chem.Mol(ma)
    mb_ns = Chem.Mol(mb)
    Chem.RemoveStereochemistry(ma_ns)
    Chem.RemoveStereochemistry(mb_ns)
    ika = Chem.MolToInchiKey(ma_ns)[:14]
    ikb = Chem.MolToInchiKey(mb_ns)[:14]
    if ika and ika == ikb:
        return "stereoisomer", {"same_flat_ik14": True, "mcs_canceled": False}

    sug_a = sugar_ring_atom_sets(ma)
    sug_b = sugar_ring_atom_sets(mb)
    same_sug_count = len(sug_a) > 0 and len(sug_a) == len(sug_b)
    rsig_same = ring_signature(ma) == ring_signature(mb)
    gscaf_same = generic_scaffold_smiles(ma) == generic_scaffold_smiles(mb)

    # Fast exact path: if no matching sugars and ring/scaffold topology already differs,
    # it is guaranteed to be ring_scaffold_change without needing an expensive MCS timeout.
    if (not same_sug_count) and (not rsig_same or not gscaf_same):
        return "ring_scaffold_change", {
            "fast_scaffold_diff": True,
            "rsig_same": rsig_same,
            "gscaf_same": gscaf_same,
            "n_sug_a": len(sug_a),
            "n_sug_b": len(sug_b),
            "mcs_canceled": False,
        }

    # Run RDKit rdFMCS
    p = rdFMCS.MCSParameters()
    p.Timeout = int(mcs_timeout)
    p.AtomTyper = rdFMCS.AtomCompare.CompareElements
    p.BondTyper = rdFMCS.BondCompare.CompareOrderExact
    p.AtomCompareParameters.RingMatchesRingOnly = True
    p.BondCompareParameters.RingMatchesRingOnly = True
    p.BondCompareParameters.CompleteRingsOnly = True
    mcs = rdFMCS.FindMCS([ma, mb], p)

    na, nb = ma.GetNumHeavyAtoms(), mb.GetNumHeavyAtoms()
    if mcs.numAtoms == 0:
        cat = "sugar_position" if same_sug_count else "ring_scaffold_change"
        return cat, {"mcs_atoms": 0, "mcs_canceled": bool(mcs.canceled)}

    q = Chem.MolFromSmarts(mcs.smartsString)
    match_a = ma.GetSubstructMatch(q) if q is not None else ()
    match_b = mb.GetSubstructMatch(q) if q is not None else ()
    rem_a = set(range(na)) - set(match_a)
    rem_b = set(range(nb)) - set(match_b)

    meta = {
        "mcs_atoms": int(mcs.numAtoms),
        "mcs_frac": round(float(mcs.numAtoms) / max(1, min(na, nb)), 4),
        "rem_a": len(rem_a),
        "rem_b": len(rem_b),
        "mcs_canceled": bool(mcs.canceled),
        "n_sug_a": len(sug_a),
        "n_sug_b": len(sug_b),
    }

    # (c) Sugar / glycosylation position
    if same_sug_count:
        sug_atoms_a = set().union(*sug_a)
        sug_atoms_b = set().union(*sug_b)
        touches_sugar = bool((rem_a & sug_atoms_a) or (rem_b & sug_atoms_b))
        if touches_sugar or (not gscaf_same):
            meta["sugar_touches_ring"] = touches_sugar
            return "sugar_position", meta

    # (d) Ring / scaffold change
    if (
        (not rsig_same)
        or (not gscaf_same)
        or any(ma.GetAtomWithIdx(i).IsInRing() for i in rem_a)
        or any(mb.GetAtomWithIdx(i).IsInRing() for i in rem_b)
    ):
        return "ring_scaffold_change", meta

    # Require preserved functional-group profile for pure positional isomerism (excludes ketone vs aldehyde, etc.)
    same_fg = fg_profile(ma) == fg_profile(mb)

    # (a) Hydroxyl (-OH) position
    if same_fg and _is_pure_hydroxyl(ma, rem_a) and _is_pure_hydroxyl(mb, rem_b):
        return "hydroxyl_position", meta

    # (b) Methyl / methoxy (-CH3 / -OCH3) position
    if same_fg and _is_pure_methyl_methoxy(ma, rem_a) and _is_pure_methyl_methoxy(mb, rem_b):
        return "methyl_methoxy_position", meta

    # (f) Other functional-group isomerism
    return "other_functional_group", meta


def _classify_chunk(pairs: list[tuple[str, str]]) -> list[tuple[str, str, str, bool, bool]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str, str, bool, bool]] = []
    for sa, sb in pairs:
        cat, meta = classify_pair_edit_type(sa, sb, mcs_timeout=1)
        out.append((sa, sb, cat, bool(meta.get("mcs_canceled", False)), bool(meta.get("sugar_touches_ring", False))))
    return out


def _zscore_1d_shortlist(vals: np.ndarray) -> np.ndarray:
    """Exact parity with `pipeline.subformula_ranker.scorer._zscore_1d` over one molecule's shortlist."""
    out = np.zeros(len(vals), dtype=np.float64)
    fin = np.isfinite(vals)
    if int(fin.sum()) < 2:
        return out
    v = vals[fin].astype(np.float64, copy=False)
    mu = float(np.mean(v))
    sd = float(np.std(v))
    if sd > 1e-12:
        out[fin] = (v - mu) / sd
    return out


def compute_shipped_w13c1_blend(
    base: pd.DataFrame,
    h2_raw: np.ndarray,
    h1_raw: np.ndarray,
    *,
    h1_frac: float = 0.25,
) -> np.ndarray:
    """Compute exact shipped W13-C1 blend: `(1 - h1_frac) * z_h2_sl + h1_frac * z_h1_sl` over each molecule's shortlist."""
    out = np.full(len(base), np.nan, dtype=np.float64)
    sl_mask = base["in_shortlist"].to_numpy(dtype=bool)
    sl_idx = np.flatnonzero(sl_mask)
    keys = base["dataset"].astype(str).to_numpy()[sl_idx] + "|" + base["molecule_id"].astype(str).to_numpy()[sl_idx]
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    boundaries = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(order)]
    w_h2 = 1.0 - float(h1_frac)
    w_h1 = float(h1_frac)
    for s, e in zip(starts, ends):
        rows = sl_idx[order[s:e]]
        zh2 = _zscore_1d_shortlist(h2_raw[rows])
        zh1 = _zscore_1d_shortlist(h1_raw[rows])
        fin = np.isfinite(h2_raw[rows]) & np.isfinite(h1_raw[rows])
        out[rows[fin]] = w_h2 * zh2[fin] + w_h1 * zh1[fin]
    return out


# ---------------------------------------------------------------------------
# Combiner v2 scoring on dev04_cube (exact wave_d_s4_t1a parity, 0 CASMI)
# ---------------------------------------------------------------------------
def compute_combiner_v2_scores(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact combiner_v2 spectral-only (`sp`) and total (`tot`) scores on dev04_cube."""
    w_ship = COMBINER.resolve(JUDGE.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), float(w_ship["l"]), float(w_ship["an"])
    cv2_cfg, _ = SCV2.load_config(COMBINER_V2_JSON)
    has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]

    rk_parts = [
        channels["ranker_ens4"][col].to_numpy(dtype=np.float64)
        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
    ]
    gl_full = channels["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)
    f1_full = channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    f2_full = channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    ic_full = channels["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)

    mol_meta = molecules.set_index(molecules["molecule_id"].astype(str))
    n_rows = len(base)
    sp_out = np.full(n_rows, np.nan, dtype=np.float64)
    tot_out = np.full(n_rows, np.nan, dtype=np.float64)

    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        assert "casmi" not in ds.lower(), f"STRICT CASMI LOCK: {ds}"
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp_map).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)

        valid_mol_mask = np.array(
            [str(mol_meta.at[m, "fold"]) != "external_check" for m in mols],
            dtype=bool,
        )
        rk = JUDGE._combine_ranker_parts(
            [p[ds_idx] for p in rk_parts],
            mol_arr,
            n_mol,
            "zscore_mean",
            valid_mol_mask=valid_mol_mask,
        )
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]
        regimes = [str(mol_meta.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana

        base_anchor = (
            b_w * np.nan_to_num(rk[short], nan=0.0)
            + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
            + (fla[short] if has_fla_ch else 0.0)
        )
        chan_dict: dict[str, np.ndarray] = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[short]

        new_sp, _ = SCV2.apply_combiner(
            cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes
        )
        sp_sl = new_sp if has_fla_ch else (fla[short] + new_sp)

        sp_ds = np.full(len(ds_idx), np.nan, dtype=np.float64)
        tot_ds = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        sp_ds[short] = sp_sl
        tot_ds[short] = prior[short] + a_w * fllr[short] + sp_sl

        sp_out[ds_idx] = sp_ds
        tot_out[ds_idx] = tot_ds

    return sp_out, tot_out


# ---------------------------------------------------------------------------
# Cluster-bootstrap pairwise accuracy & paired difference helpers
# ---------------------------------------------------------------------------
def pairwise_win(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """PG-04 exact win(true, rival): 1.0 if a > b, 0.5 if a == b, 0.0 if a < b, NaN if either non-finite."""
    ok = np.isfinite(a) & np.isfinite(b)
    out = np.full(len(a), np.nan, dtype=np.float64)
    out[ok] = np.where(a[ok] > b[ok], 1.0, np.where(a[ok] == b[ok], 0.5, 0.0))
    return out


def cluster_bootstrap_stat(
    vals: np.ndarray,
    mol_keys: np.ndarray,
    *,
    reps: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute mean and molecule-cluster bootstrap 95% CI on finite values."""
    ok = np.isfinite(vals)
    v = vals[ok]
    if len(v) == 0:
        return {"n_pairs": 0, "n_mols": 0, "acc": None, "ci95": None}
    mk = mol_keys[ok]
    # Group sums and counts by molecule for fast O(reps * n_mols) cluster bootstrap
    _, inv = np.unique(mk, return_inverse=True)
    n_mols = int(inv.max()) + 1
    mol_sum = np.bincount(inv, weights=v, minlength=n_mols)
    mol_cnt = np.bincount(inv, minlength=n_mols).astype(np.float64)
    mean_val = float(mol_sum.sum() / mol_cnt.sum())
    if n_mols < 2:
        return {
            "n_pairs": int(len(v)),
            "n_mols": n_mols,
            "acc": round(mean_val, 4),
            "ci95": [round(mean_val, 4), round(mean_val, 4)],
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_mols, size=(reps, n_mols))
    boot = mol_sum[idx].sum(axis=1) / mol_cnt[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_pairs": int(len(v)),
        "n_mols": n_mols,
        "acc": round(mean_val, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def classify_adduct_bucket(adducts_csv: str) -> str:
    """Assign each query molecule to an adduct stratum for [M+H]+ vs [M+Na]+ vs [M-H]- analysis."""
    parts = {p.strip() for p in str(adducts_csv or "").split(",") if p.strip()}
    has_mh = "[M+H]+" in parts
    has_mna = "[M+Na]+" in parts
    has_mneg = "[M-H]-" in parts
    if parts == {"[M+H]+"}:
        return "[M+H]+_only"
    if parts == {"[M-H]-"}:
        return "[M-H]-_only"
    if parts == {"[M+Na]+"}:
        return "[M+Na]+_only"
    if has_mna and not has_mneg:
        return "[M+Na]+_with_pos"
    if has_mh and has_mneg and not has_mna:
        return "[M+H]+_and_[M-H]-"
    if has_mna and has_mneg:
        return "[M+Na]+_and_[M-H]-"
    if has_mneg:
        return "[M-H]-_other"
    if has_mh:
        return "[M+H]+_other"
    return "other_adduct"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6, help="MP worker count (capped <= 6 while Wave 14 shares box)")
    ap.add_argument("--tanimoto-min", type=float, default=0.50, help="PG-04 close-isomer Tanimoto threshold")
    ap.add_argument("--reps", type=int, default=2000, help="Cluster-bootstrap replicates")
    args = ap.parse_args()

    workers = max(1, min(6, int(args.workers)))
    t0 = time.time()
    log(f"Starting T05 (M13) close-isomer edit-type matrix (workers={workers}, Tanimoto>={args.tanimoto_min})")

    # 1. Load dev04_cube (STRICT dev folds 0-4 ONLY, ZERO CASMI / external_check)
    mols = pd.read_parquet(CUBE_DIR / "molecules.parquet")
    assert not mols["dataset"].astype(str).str.lower().str.contains("casmi").any(), "CASMI detected in molecules!"
    m04 = mols[mols["is_dev04"].astype(bool) & mols["fold"].astype(str).isin(list("01234"))].copy()
    assert not (m04["fold"].astype(str) == "external_check").any(), "external_check leak!"
    m04["element_class"] = DC.molecule_element_classes(m04)
    m04["adduct_bucket"] = m04["adducts_csv"].map(classify_adduct_bucket)
    m04["has_mna_adduct"] = m04["adducts_csv"].fillna("").astype(str).str.contains(r"\[M\+Na\]\+", regex=True)
    m04["has_mh_adduct"] = m04["adducts_csv"].fillna("").astype(str).str.contains(r"\[M\+H\]\+", regex=True)
    m04["has_mneg_adduct"] = m04["adducts_csv"].fillna("").astype(str).str.contains(r"\[M-H\]-", regex=True)

    base = pd.read_parquet(CUBE_DIR / "base_candidates.parquet")
    channels = {
        "glacier_v2": pd.read_parquet(CUBE_DIR / "channels" / "glacier_v2.parquet"),
        "iceberg_backfill": pd.read_parquet(CUBE_DIR / "channels" / "iceberg_backfill.parquet"),
        "ranker_ens4": pd.read_parquet(CUBE_DIR / "channels" / "ranker_ens4.parquet"),
        "flare_v1_v2": pd.read_parquet(CUBE_DIR / "channels" / "flare_v1_v2.parquet"),
        "lib_t1a": pd.read_parquet(CUBE_DIR / "channels" / "lib_t1a.parquet"),
    }
    w13 = pd.read_parquet(W13C1_PARQUET)
    DC.verify_key_alignment(base[["dataset", "molecule_id", "key", "orig_row"]], w13, "w13c1_v2")

    log(f"Loaded dev04_cube ({len(base):,} rows, {len(m04):,} dev04 molecules) in {time.time() - t0:.1f}s")

    # 2. Compute exact combiner_v2 spectral & total scores on dev04_cube
    cv2_sp, cv2_tot = compute_combiner_v2_scores(mols, base, channels)
    log(f"Computed combiner_v2 spectral & total scores in {time.time() - t0:.1f}s")

    # Attach all 11 channel score columns onto base
    df = base[["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "has_ref", "is_answer", "prior", "lib_twins_exact"]].copy()
    df["glacier_v2"] = channels["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)
    df["iceberg"] = channels["iceberg_backfill"]["iceberg_hybrid"].to_numpy(dtype=np.float64)
    df["ranker_ens4"] = channels["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    df["flare_v1"] = channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(dtype=np.float64)
    df["flare_v2"] = channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)
    # Use raw h1_bce, h2 for finite masking; compute exact shipped 75/25 shortlist-z blend + retain 50/50 unshipped for comparison
    h1_raw = w13["h1_bce"].to_numpy(dtype=np.float64)
    h2_raw = w13["h2"].to_numpy(dtype=np.float64)
    h12_unshipped_raw = w13["h12_blend"].to_numpy(dtype=np.float64)
    h12_unshipped_masked = np.where(np.isfinite(h1_raw) & np.isfinite(h2_raw), h12_unshipped_raw, np.nan)
    h12_shipped = compute_shipped_w13c1_blend(base, h2_raw, h1_raw, h1_frac=0.25)
    df["w13c1_h1"] = h1_raw
    df["w13c1_h2"] = h2_raw
    df["w13c1_h12_shipped_75_25"] = h12_shipped
    df["w13c1_h12_50_50_not_shipped"] = h12_unshipped_masked
    df["combiner_v2_spec"] = cv2_sp
    df["combiner_v2_tot"] = cv2_tot
    df["reference"] = channels["lib_t1a"]["lib_twins_t1a"].to_numpy(dtype=np.float64)

    # Filter strictly to dev04 molecules + shortlist
    valid_mids = set(zip(m04["dataset"].astype(str), m04["molecule_id"].astype(str)))
    mask_04 = np.array(
        [(d, m) in valid_mids for d, m in zip(df["dataset"].astype(str), df["molecule_id"].astype(str))],
        dtype=bool,
    )
    sl = df[mask_04 & df["in_shortlist"].to_numpy(dtype=bool)].copy()

    # 3. Construct all same-formula true-vs-rival pairs
    ans = sl[sl["is_answer"].to_numpy(dtype=bool)].copy()
    assert not ans.duplicated(["dataset", "molecule_id"]).any(), "Multiple answers per query!"
    ans_idx = ans.set_index(["dataset", "molecule_id"])

    rivals = sl[~sl["is_answer"].to_numpy(dtype=bool)].copy()
    ans_cols = ["key", "smiles", "formula_key", "has_ref", "prior", "lib_twins_exact"] + [c for c, _ in CHANNELS]
    ans_rename = {c: f"ans_{c}" for c in ans_cols}
    merged = rivals.merge(
        ans[["dataset", "molecule_id"] + ans_cols].rename(columns=ans_rename),
        on=["dataset", "molecule_id"],
        how="inner",
    )
    same_f = merged[merged["formula_key"] == merged["ans_formula_key"]].copy()
    n_same_key = int((same_f["key"] == same_f["ans_key"]).sum())
    log(f"Same-formula true-vs-rival pairs: {len(same_f):,} (same competition_key={n_same_key})")

    # 4. Compute Morgan r=2 2048-bit Tanimoto (exact PG-04 fingerprint protocol)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    uniq_smi = pd.unique(np.concatenate([same_f["smiles"].to_numpy(), same_f["ans_smiles"].to_numpy()]))
    fps: dict[str, Any] = {}
    for s in uniq_smi:
        m = Chem.MolFromSmiles(s)
        fps[s] = gen.GetFingerprint(m) if m is not None else None
    same_f["tanimoto"] = [
        float(DataStructs.TanimotoSimilarity(fps[a], fps[b])) if (fps[a] is not None and fps[b] is not None) else np.nan
        for a, b in zip(same_f["ans_smiles"], same_f["smiles"])
    ]
    close = same_f[same_f["tanimoto"] >= float(args.tanimoto_min)].copy().reset_index(drop=True)
    log(f"Close-isomer pairs (Tanimoto >= {args.tanimoto_min}): {len(close):,} across {close.groupby(['dataset', 'molecule_id']).ngroups:,} queries ({time.time() - t0:.1f}s)")

    # 5. Classify unique (ans_smiles, rival_smiles) pairs via RDKit rdFMCS (parallel, capped <= 6 workers)
    uniq_pairs_df = close[["ans_smiles", "smiles"]].drop_duplicates().reset_index(drop=True)
    uniq_pairs = list(zip(uniq_pairs_df["ans_smiles"], uniq_pairs_df["smiles"]))
    log(f"Classifying {len(uniq_pairs):,} unique close-isomer SMILES pairs via RDKit rdFMCS ({workers} workers)...")
    t_mcs = time.time()
    chunk_size = max(1, (len(uniq_pairs) + workers * 8 - 1) // (workers * 8))
    chunks = [uniq_pairs[i : i + chunk_size] for i in range(0, len(uniq_pairs), chunk_size)]
    pair_cat: dict[tuple[str, str], str] = {}
    pair_canc: dict[tuple[str, str], bool] = {}
    pair_sug_touch: dict[tuple[str, str], bool] = {}
    n_canceled = 0
    if workers > 1:
        with mp.Pool(processes=workers) as pool:
            for res_chunk in pool.imap_unordered(_classify_chunk, chunks):
                for sa, sb, cat, canc, stouch in res_chunk:
                    pair_cat[(sa, sb)] = cat
                    pair_canc[(sa, sb)] = canc
                    pair_sug_touch[(sa, sb)] = stouch
                    if canc:
                        n_canceled += 1
    else:
        for res_chunk in (_classify_chunk(c) for c in chunks):
            for sa, sb, cat, canc, stouch in res_chunk:
                pair_cat[(sa, sb)] = cat
                pair_canc[(sa, sb)] = canc
                pair_sug_touch[(sa, sb)] = stouch
                if canc:
                    n_canceled += 1
    log(f"Classified {len(pair_cat):,} unique pairs in {time.time() - t_mcs:.1f}s (MCS timeouts={n_canceled:,})")

    close["edit_type"] = [pair_cat[(a, b)] for a, b in zip(close["ans_smiles"], close["smiles"])]
    close["mcs_canceled"] = [pair_canc[(a, b)] for a, b in zip(close["ans_smiles"], close["smiles"])]
    close["sugar_touches_ring"] = [pair_sug_touch[(a, b)] for a, b in zip(close["ans_smiles"], close["smiles"])]

    # Merge molecule metadata (polarity, adducts, element_class)
    meta_cols = ["dataset", "molecule_id", "fold", "polarity", "adducts_csv", "adduct_bucket", "element_class", "has_mh_adduct", "has_mna_adduct", "has_mneg_adduct", "is_light_le348"]
    close = close.merge(m04[meta_cols], on=["dataset", "molecule_id"], how="left")
    close["mol_uid"] = close["dataset"].astype(str) + "|" + close["molecule_id"].astype(str)

    # 6. Compute pairwise win arrays for every channel
    for ch_key, _ in CHANNELS:
        close[f"win_{ch_key}"] = pairwise_win(
            close[f"ans_{ch_key}"].to_numpy(dtype=np.float64),
            close[ch_key].to_numpy(dtype=np.float64),
        )

    mol_uids = close["mol_uid"].to_numpy()
    ds_arr = close["dataset"].astype(str).to_numpy()
    is_np = np.isin(ds_arr, ["enveda_natural_products", "timsbench_plant_standards", "public_natural_products"])
    el_arr = close["element_class"].astype(str).to_numpy()
    pol_arr = close["polarity"].astype(str).to_numpy()
    ed_arr = close["edit_type"].astype(str).to_numpy()

    def eval_mask(mask: np.ndarray) -> dict[str, Any]:
        idx = np.flatnonzero(mask)
        out: dict[str, Any] = {
            "n_pairs": int(len(idx)),
            "n_mols": int(len(np.unique(mol_uids[idx]))) if len(idx) else 0,
            "channels": {},
        }
        for ch_key, _ in CHANNELS:
            w = close[f"win_{ch_key}"].to_numpy(dtype=np.float64)[idx]
            out["channels"][ch_key] = cluster_bootstrap_stat(w, mol_uids[idx], reps=args.reps)
        # Paired deltas: shipped W13-C1 H1+H2 (75/25 shortlist-z) vs GLACIER v2, FLARE v2, ranker_ens4, combiner_v2_spec
        paired: dict[str, Any] = {}
        w_w13 = close["win_w13c1_h12_shipped_75_25"].to_numpy(dtype=np.float64)[idx]
        for ref_ch in ("glacier_v2", "flare_v2", "ranker_ens4", "combiner_v2_spec"):
            w_ref = close[f"win_{ref_ch}"].to_numpy(dtype=np.float64)[idx]
            diff = np.where(np.isfinite(w_w13) & np.isfinite(w_ref), w_w13 - w_ref, np.nan)
            paired[f"w13c1_shipped_minus_{ref_ch}"] = cluster_bootstrap_stat(diff, mol_uids[idx], reps=args.reps)
        # Conditional rescue: when GLACIER v2 fails (win == 0.0), how often does each channel win?
        w_gl = close["win_glacier_v2"].to_numpy(dtype=np.float64)[idx]
        gl_fail = np.isfinite(w_gl) & (w_gl == 0.0)
        rescue: dict[str, Any] = {"n_glacier_fail_pairs": int(gl_fail.sum())}
        if gl_fail.sum() > 0:
            for ch_key in ("w13c1_h1", "w13c1_h2", "w13c1_h12_shipped_75_25", "w13c1_h12_50_50_not_shipped", "flare_v2", "ranker_ens4", "combiner_v2_spec", "reference"):
                wc = close[f"win_{ch_key}"].to_numpy(dtype=np.float64)[idx][gl_fail]
                rescue[ch_key] = cluster_bootstrap_stat(wc, mol_uids[idx][gl_fail], reps=args.reps)
        out["paired_deltas"] = paired
        out["glacier_fail_rescue"] = rescue
        return out

    # 7. Build all matrices
    dataset_masks: dict[str, np.ndarray] = {
        "enveda_0_4": ds_arr == "enveda_natural_products",
        "timsbench": ds_arr == "timsbench_plant_standards",
        "public_np_0_4": ds_arr == "public_natural_products",
        "np_0_4": is_np,
        "np_cho": is_np & (el_arr == "CHO"),
        "np_chno": is_np & (el_arr == "CHNO"),
        "gnps_0_4": ds_arr == "gnps_timstof_stress",
        "dev_0_4": np.ones(len(close), dtype=bool),
    }

    report: dict[str, Any] = {
        "schema_version": "w14_t05_m13_isomer_matrix/v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "tanimoto_min": float(args.tanimoto_min),
            "fingerprint": "Morgan r=2, 2048-bit (PG-04 parity)",
            "same_formula": True,
            "shortlist_only": True,
            "strict_dev04_no_casmi": True,
            "zero_external_check": True,
            "cluster_bootstrap_reps": int(args.reps),
            "n_same_formula_pairs_total": int(len(same_f)),
            "n_close_isomer_pairs_total": int(len(close)),
            "n_unique_close_smiles_pairs": int(len(uniq_pairs)),
            "n_same_competition_key_pairs": n_same_key,
            "n_mcs_timeouts": int(n_canceled),
            "n_both_has_ref_pairs": int((close["has_ref"].to_numpy(dtype=bool) & close["ans_has_ref"].to_numpy(dtype=bool)).sum()),
            "n_both_lib_twins_t1a_finite_pairs": int(np.isfinite(close["win_reference"].to_numpy(dtype=np.float64)).sum()),
            "mcs_timeout_rate_by_edit_type_np04": {
                ed: {
                    "n_pairs": int((is_np & (ed_arr == ed)).sum()),
                    "n_timeouts": int((is_np & (ed_arr == ed) & close["mcs_canceled"].to_numpy(dtype=bool)).sum()),
                    "timeout_rate": round(float((is_np & (ed_arr == ed) & close["mcs_canceled"].to_numpy(dtype=bool)).sum()) / max(1, int((is_np & (ed_arr == ed)).sum())), 4),
                }
                for ed in EDIT_TYPES
            },
            "sugar_position_breakdown_np04": {
                "n_pairs": int((is_np & (ed_arr == "sugar_position")).sum()),
                "n_touches_sugar_ring": int((is_np & (ed_arr == "sugar_position") & close["sugar_touches_ring"].to_numpy(dtype=bool)).sum()),
                "n_aglycone_scaf_diff_only": int((is_np & (ed_arr == "sugar_position") & (~close["sugar_touches_ring"].to_numpy(dtype=bool))).sum()),
            },
            "w13c1_blend_note": (
                "Primary W13-C1 H1+H2 channel (`w13c1_h12_shipped_75_25`) uses the exact shipped pipeline blend "
                "0.75*z_h2 + 0.25*z_h1_bce with z-scores computed over each molecule's shortlist (matching "
                "pipeline/subformula_ranker/scorer.py:97-108,473-474). `w13c1_h12_50_50_not_shipped` is the "
                "unshipped 50/50 all-candidate h12_blend column from w13c1_v2_dev04_scores.parquet."
            ),
            "stereoisomer_note": (
                "competition_key() strips stereochemistry and canonicalizes tautomers before taking "
                "InChIKey[:14], and dev04 shortlist candidates are deduplicated by competition_key; "
                "therefore pure stereoisomers collapse into the same competition_key and n=0 compete as rivals."
            ),
        },
        "channels": [{"key": k, "label": lbl} for k, lbl in CHANNELS],
        "edit_types": list(EDIT_TYPES),
        "by_dataset": {name: eval_mask(m) for name, m in dataset_masks.items()},
        "by_edit_type": {
            scope: {ed: eval_mask(smask & (ed_arr == ed)) for ed in EDIT_TYPES}
            for scope, smask in (
                ("np_0_4", is_np),
                ("enveda_0_4", ds_arr == "enveda_natural_products"),
                ("np_cho", is_np & (el_arr == "CHO")),
                ("dev_0_4", np.ones(len(close), dtype=bool)),
            )
        },
        "by_polarity": {
            scope: {
                "pos_only": eval_mask(smask & (pol_arr == "pos_only")),
                "neg_only": eval_mask(smask & (pol_arr == "neg_only")),
                "both_pol": eval_mask(smask & (pol_arr == "both")),
            }
            for scope, smask in (("np_0_4", is_np), ("dev_0_4", np.ones(len(close), dtype=bool)))
        },
        "by_adduct_class": {
            scope: {
                "[M+H]+_only": eval_mask(smask & (close["adduct_bucket"].to_numpy() == "[M+H]+_only")),
                "[M+Na]+_any": eval_mask(smask & close["has_mna_adduct"].to_numpy(dtype=bool)),
                "[M+Na]+_only": eval_mask(smask & (close["adduct_bucket"].to_numpy() == "[M+Na]+_only")),
                "[M-H]-_only": eval_mask(smask & (close["adduct_bucket"].to_numpy() == "[M-H]-_only")),
                "[M+H]+_and_[M-H]-": eval_mask(smask & (close["adduct_bucket"].to_numpy() == "[M+H]+_and_[M-H]-")),
            }
            for scope, smask in (("np_0_4", is_np), ("dev_0_4", np.ones(len(close), dtype=bool)))
        },
        "by_element_class": {
            scope: {
                "CHO": eval_mask(smask & (el_arr == "CHO")),
                "CHNO": eval_mask(smask & (el_arr == "CHNO")),
                "other": eval_mask(smask & (~np.isin(el_arr, ["CHO", "CHNO"]))),
            }
            for scope, smask in (("np_0_4", is_np), ("dev_0_4", np.ones(len(close), dtype=bool)))
        },
        "by_edit_type_x_polarity_np04": {
            ed: {
                "pos_only": eval_mask(is_np & (ed_arr == ed) & (pol_arr == "pos_only")),
                "neg_only": eval_mask(is_np & (ed_arr == ed) & (pol_arr == "neg_only")),
                "both_pol": eval_mask(is_np & (ed_arr == ed) & (pol_arr == "both")),
            }
            for ed in EDIT_TYPES
        },
        "by_edit_type_x_element_np04": {
            ed: {
                "CHO": eval_mask(is_np & (ed_arr == ed) & (el_arr == "CHO")),
                "CHNO": eval_mask(is_np & (ed_arr == ed) & (el_arr == "CHNO")),
            }
            for ed in EDIT_TYPES
        },
    }

    # 8. Write JSON and tidy CSV tables
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "isomer_edit_matrix.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    # Flatten main tables into tidy CSVs
    csv_rows: list[dict[str, Any]] = []
    def add_rows(table_name: str, scope: str, group_name: str, block: dict[str, Any]) -> None:
        for ch_key, ch_lbl in CHANNELS:
            st = block["channels"][ch_key]
            csv_rows.append(
                {
                    "table": table_name,
                    "scope": scope,
                    "group": group_name,
                    "channel_key": ch_key,
                    "channel": ch_lbl,
                    "n_pairs": st["n_pairs"],
                    "n_mols": st["n_mols"],
                    "acc": st["acc"],
                    "ci95_lo": st["ci95"][0] if st["ci95"] else None,
                    "ci95_hi": st["ci95"][1] if st["ci95"] else None,
                }
            )

    for ds_name, blk in report["by_dataset"].items():
        add_rows("by_dataset", "dev04", ds_name, blk)
    for scope, ed_map in report["by_edit_type"].items():
        for ed_name, blk in ed_map.items():
            add_rows("by_edit_type", scope, ed_name, blk)
    for scope, p_map in report["by_polarity"].items():
        for p_name, blk in p_map.items():
            add_rows("by_polarity", scope, p_name, blk)
    for scope, a_map in report["by_adduct_class"].items():
        for a_name, blk in a_map.items():
            add_rows("by_adduct_class", scope, a_name, blk)
    for scope, e_map in report["by_element_class"].items():
        for e_name, blk in e_map.items():
            add_rows("by_element_class", scope, e_name, blk)

    csv_path = RESULTS_DIR / "isomer_edit_matrix.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    log(f"Wrote {json_path} and {csv_path} in {time.time() - t0:.1f}s total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
