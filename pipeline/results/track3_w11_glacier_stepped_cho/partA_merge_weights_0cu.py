"""Part A (Idea #61): 0-CU full `dev04_cube` check of empirical `(0.64, 0.24, 0.12)` [20, 40, 60] eV
stepped-ramp merge weights vs shipped `ENVEDA_MERGE_WEIGHTS = (0.507, 0.331, 0.162)` on BOTH
`wave_d_s4_t1a` and `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import judge
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.isomer_rank import simulated as SIM
from pipeline.isomer_rank.stage import resolve
from pipeline.paths import INPUTS
from pipeline.results.track1_w9d_analogue_prior.common import (
    Dev04T1Av2T1CHarness,
    format_diff,
    paired_diff,
    summarize_against_base,
)

OUT_DIR = Path(__file__).resolve().parent
EMPIRICAL_WEIGHTS = ((20.0, 0.64), (40.0, 0.24), (60.0, 0.12))
SHIPPED_WEIGHTS = ((20.0, 0.507), (40.0, 0.331), (60.0, 0.162))


def _read_parquet_cache(cache_dir: Path, want_smiles: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not cache_dir.is_dir():
        return out
    for p in sorted(cache_dir.glob("part-*.parquet")):
        t = pq.read_table(p, columns=["smiles", "mz", "intensity"])
        smis = t.column("smiles").to_pylist()
        mzs = t.column("mz").to_pylist()
        its = t.column("intensity").to_pylist()
        for s, m, it in zip(smis, mzs, its):
            if s in want_smiles and s not in out:
                out[s] = (np.asarray(m, dtype=np.float64), np.asarray(it, dtype=np.float64))
    return out


def load_affected_stores(base_df):
    """Identify dev04 molecules whose routed positive query plan uses `merge204060`
    and load their GLACIER v2 pos/neg parquet caches once."""
    pos_root = INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF"
    neg_root = INPUTS / "glacier_v2" / "simulations_neg"
    pos_grid = (20.0, 35.0, 40.0, 60.0)
    neg_grid = (20.0, 35.0)

    affected_by_ds: dict[str, set[str]] = {}
    qpath_by_ds: dict[str, Path] = {}
    for ds in judge.DC.DEV_DATASETS:
        qp = resolve(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra")
        qpath_by_ds[ds] = qp
        ds_mols = sorted(base_df.loc[base_df["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        q_spec, _ = SIM.query_spectra_routed(
            qp, ds_mols, grid=pos_grid, null_policy="merge204060", merge_mode="bpi",
            pos_mode="mh", neg_mode="adduct_energy", neg_null_policy="35ev",
        )
        aff: set[str] = set()
        for mi, sps in q_spec.items():
            for sp in sps:
                if sp[4] == "H" and len(sp[5]) == 3 and tuple(e for e, _ in sp[5]) == (20.0, 40.0, 60.0):
                    aff.add(ds_mols[mi])
                    break
        affected_by_ds[ds] = aff

    ds_aff_mask = np.zeros(len(base_df), dtype=bool)
    for ds, aff in affected_by_ds.items():
        if aff:
            ds_aff_mask |= (base_df["dataset"] == ds).to_numpy() & base_df["molecule_id"].isin(aff).to_numpy()
    aff_mask = base_df["in_shortlist"].to_numpy(dtype=bool) & ds_aff_mask
    want_smiles = set(base_df.loc[aff_mask, "smiles"].astype(str).unique().tolist())
    print(f"Affected molecules: {sum(len(v) for v in affected_by_ds.values())} ({ {k: len(v) for k, v in affected_by_ds.items()} }), shortlist SMILES: {len(want_smiles):,}", flush=True)

    pos_sims: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for ev in pos_grid:
        pos_sims[ev] = _read_parquet_cache(pos_root / f"e{int(ev)}", want_smiles)
        print(f"  pos e{int(ev)}: loaded {len(pos_sims[ev]):,}/{len(want_smiles):,}", flush=True)

    neg_sims: dict[tuple[str, float], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for add, tag, evs in (
        ("[M-H]-", "MH_neg", (20.0, 35.0)),
        ("[M+CH2O2-H]-", "MFormate_neg", (35.0,)),
        ("[M+Cl]-", "MCl_neg", (35.0,)),
    ):
        for ev in evs:
            neg_sims[(add, ev)] = _read_parquet_cache(neg_root / tag / "timsTOF" / f"e{int(ev)}", want_smiles)
            print(f"  neg {tag} e{int(ev)}: loaded {len(neg_sims[(add, ev)]):,}/{len(want_smiles):,}", flush=True)

    return pos_grid, neg_grid, affected_by_ds, qpath_by_ds, pos_sims, neg_sims


def recompute_g2_hybrid_for_affected(
    base_df,
    g2_df,
    weights_tuple: tuple[tuple[float, float], ...],
    loaded_stores,
) -> tuple[np.ndarray, dict[str, Any]]:
    pos_grid, neg_grid, affected_by_ds, qpath_by_ds, pos_sims, neg_sims = loaded_stores
    out_col = g2_df["g2_hybrid"].to_numpy(dtype=np.float64).copy()
    orig_w = SIM.ENVEDA_MERGE_WEIGHTS
    n_updated_rows = 0
    try:
        SIM.ENVEDA_MERGE_WEIGHTS = weights_tuple
        for ds in judge.DC.DEV_DATASETS:
            aff = affected_by_ds[ds]
            if not aff:
                continue
            row_mask = (
                base_df["in_shortlist"].to_numpy(dtype=bool)
                & (base_df["dataset"] == ds).to_numpy()
                & base_df["molecule_id"].isin(aff).to_numpy()
                & np.isfinite(out_col)
            )
            row_idx = np.flatnonzero(row_mask)
            if len(row_idx) == 0:
                continue
            sub = base_df.iloc[row_idx]
            mols_ordered = sorted(sub["molecule_id"].astype(str).unique().tolist())
            mol_to_code = {m: i for i, m in enumerate(mols_ordered)}
            q_spec, _ = SIM.query_spectra_routed(
                qpath_by_ds[ds], mols_ordered, grid=pos_grid, null_policy="merge204060", merge_mode="bpi",
                pos_mode="mh", neg_mode="adduct_energy", neg_null_policy="35ev",
            )
            c_mol = sub["molecule_id"].astype(str).map(mol_to_code).to_numpy(dtype=np.int64)
            c_smi = sub["smiles"].astype(str).to_numpy()

            def _has_all(m: int, s: str) -> bool:
                if m not in q_spec:
                    return False
                for sp in q_spec[m]:
                    fam = sp[4]
                    if fam == "H":
                        for ev, _ in sp[5]:
                            if s not in pos_sims.get(ev, {}):
                                return False
                    elif fam == "N":
                        add = sp[6] if len(sp) > 6 else "[M-H]-"
                        for ev, _ in sp[5]:
                            if s not in neg_sims.get((add, ev), {}):
                                return False
                return True

            sim_mask = np.array([_has_all(int(m), s) for m, s in zip(c_mol, c_smi)], dtype=bool)
            if sim_mask.any():
                scores = SIM.routed_cosines(
                    c_mol[sim_mask], c_smi[sim_mask], q_spec, pos_sims, neg_sims,
                    processes=1, metric="hybrid", metric_scope="all", entropy_weight=0.5,
                )
                ok = np.isfinite(scores)
                tgt = row_idx[sim_mask][ok]
                out_col[tgt] = scores[ok]
                n_updated_rows += int(ok.sum())
    finally:
        SIM.ENVEDA_MERGE_WEIGHTS = orig_w

    return out_col, {
        "n_affected_mols": int(sum(len(v) for v in affected_by_ds.values())),
        "affected_by_ds": {k: len(v) for k, v in affected_by_ds.items()},
        "n_updated_rows": n_updated_rows,
    }


def _extract_rr(df, mols_df, mode: str) -> np.ndarray:
    """Align `score_arrangement_on_cube` output to `mols_df` molecule order with zero NaNs."""
    col = f"rr_{mode}"
    s = df.set_index("molecule_id")[col].reindex(mols_df["molecule_id"]).fillna(0.0)
    return s.to_numpy(dtype=np.float64)


def main() -> None:
    t0 = time.time()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base_df = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}
    masks = judge.build_slice_masks(mols_df, tier="dev04")

    loaded_stores = load_affected_stores(base_df)
    g2_orig = channels["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)
    g2_ship, stats = recompute_g2_hybrid_for_affected(base_df, channels["glacier_v2"], SHIPPED_WEIGHTS, loaded_stores)
    assert stats["n_updated_rows"] > 1000, f"Expected >1,000 updated rows, got {stats['n_updated_rows']}"
    fin = np.isfinite(g2_orig) & np.isfinite(g2_ship)
    max_parity_diff = float(np.max(np.abs(g2_orig[fin] - g2_ship[fin])))
    print(f"Parity check (shipped 0.507/0.331/0.162 vs cube g2_hybrid, n_updated={stats['n_updated_rows']:,}): max_abs_diff={max_parity_diff:.2e}", flush=True)

    g2_emp, _ = recompute_g2_hybrid_for_affected(base_df, channels["glacier_v2"], EMPIRICAL_WEIGHTS, loaded_stores)
    # Apply pure delta (g2_emp - g2_ship) onto g2_orig so non-merge204060 spectra stay bit-exact
    g2_delta = np.where(np.isfinite(g2_emp) & np.isfinite(g2_ship), g2_emp - g2_ship, 0.0)
    g2_applied = g2_orig + g2_delta
    max_emp_change = float(np.max(np.abs(g2_delta)))
    print(f"Max pure g2_hybrid delta under (0.64, 0.24, 0.12) vs shipped: {max_emp_change:.4f}", flush=True)

    ch_emp = dict(channels)
    ch_emp["glacier_v2"] = channels["glacier_v2"].copy()
    ch_emp["glacier_v2"]["g2_hybrid"] = g2_applied

    res_t1a_base_df = judge.score_arrangement_on_cube(mols_df, base_df, channels, spec, tier="dev04", modes=("noref", "twins", "nolib"), cube_dir=cube_dir)
    res_t1a_emp_df = judge.score_arrangement_on_cube(mols_df, base_df, ch_emp, spec, tier="dev04", modes=("noref", "twins", "nolib"), cube_dir=cube_dir)

    t1a_summary: dict[str, Any] = {}
    print("\n=== Part A: Empirical (0.64, 0.24, 0.12) vs Shipped on wave_d_s4_t1a ===", flush=True)
    for mode in ("noref", "twins", "nolib"):
        t1a_summary[mode] = {}
        a = _extract_rr(res_t1a_emp_df, mols_df, mode)
        b = _extract_rr(res_t1a_base_df, mols_df, mode)
        for sl in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "np_chno", "dev_pubchem_only", "dev_0_4"):
            d = paired_diff(a, b, masks[sl])
            t1a_summary[mode][sl] = d
            if sl in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "np_cho", "dev_0_4"):
                print(f"  {mode:5s} {sl:16s}: {format_diff(d)}", flush=True)

    print("\n=== Part A: Empirical (0.64, 0.24, 0.12) vs Shipped on wave_d_s4_t1a_v2_t1c ===", flush=True)
    harness = Dev04T1Av2T1CHarness()

    def v2_hook(ds: str, ctx: dict[str, Any]):
        cached = harness.cache[(ds, ctx["mode"])]
        ctx2 = dict(ctx)
        ctx2["lib_sim"] = cached["lib"]
        ctx2["lib_cut"] = cached["eff_cut"]
        return BDN.cube_hook_recommended(ds, ctx2)

    res_v2_emp_df = judge.score_arrangement_on_cube(
        mols_df, base_df, ch_emp, spec, tier="dev04", modes=("noref", "twins", "nolib"), hook=v2_hook, cube_dir=cube_dir
    )
    res_v2_emp = {m: _extract_rr(res_v2_emp_df, mols_df, m) for m in ("noref", "twins", "nolib")}
    v2_summary = summarize_against_base(res_v2_emp, harness.base_rr, harness.masks, harness.has_ref_mask, modes=("noref", "twins", "nolib"))
    for mode in ("noref", "twins", "nolib"):
        for sl in ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "np_cho", "dev_0_4"):
            print(f"  {mode:5s} {sl:16s}: {format_diff(v2_summary[mode][sl])}", flush=True)

    out = {
        "part": "Part A (0-CU empirical merge weights)",
        "shipped_weights": [[e, w] for e, w in SHIPPED_WEIGHTS],
        "empirical_weights": [[e, w] for e, w in EMPIRICAL_WEIGHTS],
        "parity_max_abs_diff": max_parity_diff,
        "max_emp_g2_change": max_emp_change,
        "stats": stats,
        "vs_wave_d_s4_t1a": t1a_summary,
        "vs_wave_d_s4_t1a_v2_t1c": v2_summary,
        "seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "partA_merge_weights_0cu.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {OUT_DIR / 'partA_merge_weights_0cu.json'} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
