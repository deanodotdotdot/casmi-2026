"""Audit 3 (Step 1): Prepare FIORA [M-H]- simulation tasks for strictly unseen (`~pluskal_ms2`)
`neg_only` dev04 molecules (`public_np_0_4` + `enveda_0_4`).

Zero CASMI files read. Writes task list to worktree `build/wave8_diag/fiora_tasks.parquet`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

from clean.adducts import norm_adduct
from pipeline.evaluation import catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import simulated as S
from pipeline.paths import INPUTS, OUT

WORK = OUT / "wave8_diag"
SIM_CACHE = INPUTS / "fiora" / "sim_cache" / "part-00000.parquet"
FIXED_NCE = (20.0, 35.0, 60.0)
ROUND_NCE, NCE_RANGE = 5.0, (10.0, 80.0)


def pluskal_keys() -> set[str]:
    ds = pds.dataset(INPUTS / "clean" / "combined.parquet")
    t = ds.to_table(
        columns=["molecule_key", "inchikey14"],
        filter=pc.field("ingest_lib") == "pluskal_ms2",
    )
    keys = set(t["molecule_key"].to_pylist()) | set(t["inchikey14"].to_pylist())
    return {str(k) for k in keys if k is not None}


def energy_steps(ev, precursor_mz) -> tuple[float, ...]:
    if ev is None or precursor_mz is None or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return ()
    out = []
    for v in np.atleast_1d(np.asarray(ev, dtype=object)):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f > 0:
            n = ROUND_NCE * np.floor(f * 500.0 / float(precursor_mz) / ROUND_NCE + 0.5)
            out.append(float(min(max(n, NCE_RANGE[0]), NCE_RANGE[1])))
    return tuple(sorted(set(out)))


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    cdir = DC.resolve_cube_dir(None)
    mols = pq.read_table(cdir / "molecules.parquet").to_pandas()
    dev = mols.loc[mols["is_dev04"].to_numpy(bool)].copy()
    DC.assert_no_casmi(dev["dataset"].astype(str).unique().tolist())

    base = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "smiles", "is_answer", "in_shortlist"],
    ).to_pandas()

    msn = pluskal_keys()
    neg_only = dev.loc[dev["polarity"] == "neg_only"].copy()

    # Check ALL answer keys from catalog AND base_candidates against pluskal_ms2
    cat_ans_by_ds: dict[str, dict[str, set[str]]] = {}
    for ds in sorted(neg_only["dataset"].astype(str).unique()):
        ans_tbl = catalog.answers(ds)
        cat_ans_by_ds[ds] = ans_tbl.groupby("case_id")["metric_key"].agg(set).to_dict()

    base_ans = base.loc[base["is_answer"].to_numpy(bool)].groupby("molecule_id")["key"].agg(set).to_dict()

    seen_flags = []
    for mid, ds in zip(neg_only["molecule_id"].astype(str), neg_only["dataset"].astype(str)):
        ks = set(cat_ans_by_ds.get(ds, {}).get(mid, set())) | set(base_ans.get(mid, set()))
        seen_flags.append(bool(ks & msn))
    neg_only["fiora_seen"] = seen_flags

    unseen = neg_only.loc[~neg_only["fiora_seen"]].copy().reset_index(drop=True)
    unseen_mids = set(unseen["molecule_id"].astype(str))
    unseen.to_parquet(WORK / "unseen_neg_only_molecules.parquet", index=False)

    # Read existing sim_cache so we don't re-simulate what's already cached
    existing: set[tuple[str, str, float]] = set()
    if SIM_CACHE.is_file():
        sc = pd.read_parquet(SIM_CACHE, columns=["smiles", "adduct", "energy"])
        existing = set(zip(sc["smiles"].astype(str), sc["adduct"].astype(str), sc["energy"].astype(float)))

    # Collect required energies per unseen neg_only molecule
    sub = base.loc[base["molecule_id"].isin(unseen_mids) & base["in_shortlist"].to_numpy(bool)].copy()
    tasks_set: set[tuple[str, str, float]] = set()
    mol_spectra_meta: dict[str, list[dict]] = {}

    for ds in sorted(unseen["dataset"].astype(str).unique()):
        ds_mids = set(unseen.loc[unseen["dataset"] == ds, "molecule_id"].astype(str))
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        t = pq.read_table(
            sp_path,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        ).to_pandas()
        t = t.loc[t["molecule_id"].astype(str).isin(ds_mids)]
        mol_energies: dict[str, set[float]] = {}
        for m, a, p, mz, it, ev in zip(
            t["molecule_id"].astype(str), t["adduct"], t["precursor_mz"],
            t["ms2_mzs"], t["ms2_normalized_intensities"], t["collision_energy_ev"],
        ):
            a_norm = norm_adduct(a)
            if a_norm not in S.FAMILY or S.FAMILY[a_norm] != "N":
                continue
            comp = S.comparable(mz, it, p, a_norm)
            if comp is None:
                continue
            steps = energy_steps(ev, p)
            use_steps = steps if steps else FIXED_NCE
            mol_energies.setdefault(m, set()).update(use_steps)
            mol_spectra_meta.setdefault(m, []).append({"adduct": a_norm, "steps": list(use_steps)})

        ds_sub = sub.loc[sub["dataset"] == ds]
        for mid, g in ds_sub.groupby("molecule_id", sort=False):
            ens = mol_energies.get(str(mid), set())
            if not ens:
                continue
            for smi in g["smiles"].astype(str).unique():
                for e in ens:
                    key = (smi, "[M-H]-", float(e))
                    if key not in existing:
                        tasks_set.add(key)

    tasks_df = pd.DataFrame(sorted(tasks_set), columns=["smiles", "adduct", "energy"])
    tasks_path = WORK / "fiora_tasks.parquet"
    tasks_df.to_parquet(tasks_path, index=False)

    info = {
        "n_neg_only_total": int(len(neg_only)),
        "n_neg_only_fiora_seen_excluded": int(neg_only["fiora_seen"].sum()),
        "n_neg_only_unseen": int(len(unseen)),
        "by_dataset_unseen": unseen["dataset"].value_counts().to_dict(),
        "n_unseen_with_comparable_neg_spectrum": len(mol_spectra_meta),
        "n_shortlist_rows": int(len(sub)),
        "n_unique_shortlist_smiles": int(sub["smiles"].nunique()),
        "n_existing_sim_cache_entries": len(existing),
        "n_new_tasks_to_simulate": int(len(tasks_df)),
        "n_unique_smiles_to_simulate": int(tasks_df["smiles"].nunique()) if len(tasks_df) else 0,
    }
    (WORK / "fiora_prepare_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
