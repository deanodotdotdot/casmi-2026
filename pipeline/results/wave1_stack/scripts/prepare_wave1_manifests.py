"""Build compact Colab GPU simulation manifests for Wave 1 stacked evaluation:
  1. s3_arm3_manifest.parquet: positive [M+H]+ timsTOF multi-energy jobs
     - core (Enveda, TIMS Bench, Public NP unseen, CASMI 2022, CASMI 2017) base U t2_cross x {20, 35, 40, 60, 80 eV}
     - gnps_extra (GNPS unseen beyond core; all null-CE) base U t2_cross x {35 eV}
  2. s2_neg_delta_manifest.parquet: ONLY the missing negative s2_neg jobs across all 6 datasets (base U t2_cross)
     not already present in Exp 3's existing dev_unseen_s2neg_sims.parquet and casmi_s2neg_sims.parquet
     (covering mh35 timsTOF, mh35 auto, adduct_energy timsTOF, and adduct_energy auto).

Reads Exp 0's compact eval packs and Exp 3's negative stores READ-ONLY (zero duplication!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from clean.instruments import instrument_class  # noqa: E402
from pipeline.formula_rank.stage import sha256  # noqa: E402
from pipeline.glacier._chem import normalize_smiles  # noqa: E402
from pipeline.isomer_rank import simulated  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
EXP0_PACKS = Path("/home/dean/mass-spec-exp-pos-energy/build/pos_energy/packs")
EXP3_NEG_DEV = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/dev_unseen_s2neg_sims.parquet")
EXP3_NEG_CASMI = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/downstream/casmi_s2neg_sims.parquet")
CKPT_S3_ARM3 = Path("/home/dean/mass-spec-exp-glacier-stage3/build/glacier_stage3/s3_arm3/best.pt")
CKPT_S2_NEG = Path("/home/dean/mass-spec-exp-glacier-neg/build/glacier_neg/stage2/s2_neg/best.pt")

ALL_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
    "casmi2022_transfer",
    "casmi2017",
)
CORE_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "casmi2022_transfer",
    "casmi2017",
)
ALLOWED_INSTRUMENTS = ("Orbitrap", "QTOF", "timsTOF")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def query_instrument(ds: str, raw_inst) -> str:
    if ds in ("enveda_natural_products", "timsbench_plant_standards"):
        return "timsTOF"
    if ds == "casmi2022_transfer":
        return "Orbitrap"
    if ds == "casmi2017":
        return "QTOF"
    ic = instrument_class(str(raw_inst)) if (raw_inst is not None and pd.notna(raw_inst)) else ""
    return ic if ic in ALLOWED_INSTRUMENTS else "QTOF"


def gpu_safe_smiles_map(smiles_list: list[str]) -> dict[str, tuple[str | None, int]]:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: dict[str, tuple[str | None, int]] = {}
    for s in smiles_list:
        gs = normalize_smiles(s)
        if gs is None:
            out[s] = (None, 0)
            continue
        m = Chem.MolFromSmiles(gs)
        if m is None or m.GetNumAtoms() == 0 or m.GetNumAtoms() > 100 or Chem.GetFormalCharge(m) != 0:
            out[s] = (None, 0)
            continue
        hm = Chem.RemoveHs(m)
        if hm is None or hm.GetNumAtoms() == 0 or any(
            (a.GetTotalDegree() - a.GetTotalNumHs()) >= 8 or (a.GetTotalDegree() - a.GetTotalNumHs()) < 0
            for a in hm.GetAtoms()
        ):
            out[s] = (None, 0)
            continue
        out[s] = (gs, int(hm.GetNumAtoms()))
    return out


def main() -> None:
    t0 = time.time()
    out_dir = OUT / "wave1_stack" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing Exp 3 negative simulation keys so we NEVER re-simulate existing negative jobs
    existing_neg: set[tuple[str, str, float, str]] = set()
    for p in (EXP3_NEG_DEV, EXP3_NEG_CASMI):
        t = pq.read_table(p, columns=["glacier_smiles", "adduct", "energy", "instrument"])
        for gs, ad, en, ins in zip(
            t["glacier_smiles"].to_pylist(),
            t["adduct"].to_pylist(),
            t["energy"].to_pylist(),
            t["instrument"].to_pylist(),
        ):
            existing_neg.add((str(gs), str(ad), float(en), str(ins)))
    log(f"Loaded {len(existing_neg):,} existing Exp 3 s2_neg keys (reused read-only)")

    core_pos_smiles: set[str] = set()
    gnps_pos_smiles: set[str] = set()
    smi_to_key: dict[str, str] = {}
    neg_delta_jobs: set[tuple[str, str, float, str, int]] = set()
    per_ds = {}

    for ds in ALL_DATASETS:
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        packs = [
            pq.read_table(EXP0_PACKS / m / f"{ds}.parquet", columns=["molecule_id", "key", "smiles", "in_shortlist"]).to_pandas()
            for m in ("base", "t2_cross")
        ]
        target_mols = set(packs[0]["molecule_id"].unique())
        sp = pq.read_table(inp["spectra"], columns=["molecule_id", "adduct", "collision_energy_ev", "instrument_type"]).to_pandas()
        sp = sp[sp["molecule_id"].isin(target_mols)].copy()
        sp["na"] = sp["adduct"].map(norm_adduct)
        sp["fam"] = sp["na"].map(simulated.FAMILY).fillna("OTHER")

        pos_mols = set(sp.loc[sp["fam"] == "H", "molecule_id"])
        neg_sp = sp[sp["fam"] == "N"]
        neg_mols = set(neg_sp["molecule_id"])

        pos_smis_ds: set[str] = set()
        neg_smis_by_mol: dict[str, set[str]] = {}
        for dfp in packs:
            sl = dfp[dfp["in_shortlist"]]
            psl = sl[sl["molecule_id"].isin(pos_mols)]
            for s, k in zip(psl["smiles"].tolist(), psl["key"].tolist()):
                pos_smis_ds.add(s)
                if s not in smi_to_key:
                    smi_to_key[s] = str(k)
            if neg_mols:
                nsl = sl[sl["molecule_id"].isin(neg_mols)]
                for mid, grp in nsl.groupby("molecule_id"):
                    neg_smis_by_mol.setdefault(str(mid), set()).update(grp["smiles"].tolist())

        if ds in CORE_DATASETS:
            core_pos_smiles |= pos_smis_ds
        else:
            gnps_pos_smiles |= pos_smis_ds

        n_neg_before = len(neg_delta_jobs)
        if neg_smis_by_mol:
            uniq_neg_s = sorted({s for ss in neg_smis_by_mol.values() for s in ss})
            gmap = gpu_safe_smiles_map(uniq_neg_s)
            for r in neg_sp.itertuples(index=False):
                mid = str(r.molecule_id)
                ad = str(r.na)
                ic = query_instrument(ds, r.instrument_type)
                plan = simulated.resolve_energy_plan(r.collision_energy_ev, null_policy="35ev", merge_mode="bpi")
                grid_evs = [float(e) for e, _ in plan]
                for s in neg_smis_by_mol.get(mid, ()):
                    gs, ha = gmap[s]
                    if gs is None:
                        continue
                    # Cover mh35 (timsTOF + auto), adduct_energy on grid (timsTOF + auto)
                    want_quads = {
                        (gs, "[M-H]-", 35.0, "timsTOF"),
                        (gs, "[M-H]-", 35.0, ic),
                    }
                    for ev in grid_evs:
                        want_quads.add((gs, ad, ev, "timsTOF"))
                        want_quads.add((gs, ad, ev, ic))
                    for q in want_quads:
                        if q not in existing_neg:
                            neg_delta_jobs.add((*q, ha))

        per_ds[ds] = {
            "pos_shortlist_smiles": len(pos_smis_ds),
            "neg_molecules": len(neg_mols),
            "neg_delta_jobs_added": len(neg_delta_jobs) - n_neg_before,
        }
        log(f"[{ds}] {per_ds[ds]}")

    gnps_extra_smiles = gnps_pos_smiles - core_pos_smiles
    # Build s3_arm3 manifest: core x {20, 35, 40, 60, 80} + gnps_extra x {35}
    s3_jobs: list[tuple[str, str, float, str]] = []
    for s in sorted(core_pos_smiles):
        k = smi_to_key[s]
        for ev in (20.0, 35.0, 40.0, 60.0, 80.0):
            s3_jobs.append((s, k, ev, "timsTOF"))
    for s in sorted(gnps_extra_smiles):
        s3_jobs.append((s, smi_to_key[s], 35.0, "timsTOF"))

    s3_path = out_dir / "s3_arm3_manifest.parquet"
    pq.write_table(
        pa.table({
            "smiles": pa.array([j[0] for j in s3_jobs], pa.string()),
            "molecule_key": pa.array([j[1] for j in s3_jobs], pa.string()),
            "energy": pa.array([j[2] for j in s3_jobs], pa.float32()),
            "instrument": pa.array([j[3] for j in s3_jobs], pa.string()),
        }),
        s3_path,
        compression="zstd",
    )

    neg_rows = sorted(neg_delta_jobs, key=lambda x: (x[4], x[0], x[3], x[1], x[2]))
    neg_path = out_dir / "s2_neg_delta_manifest.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(neg_rows, columns=["glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms"]),
            preserve_index=False,
        ),
        neg_path,
        compression="zstd",
    )

    by_e = {}
    for _, _, e, _ in s3_jobs:
        k = str(int(e))
        by_e[k] = by_e.get(k, 0) + 1
    rec = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seconds": round(time.time() - t0, 1),
        "s3_arm3_ckpt_sha256": sha256(CKPT_S3_ARM3),
        "s2_neg_ckpt_sha256": sha256(CKPT_S2_NEG),
        "core_pos_smiles": len(core_pos_smiles),
        "gnps_extra_pos_smiles": len(gnps_extra_smiles),
        "s3_arm3_jobs": len(s3_jobs),
        "s3_arm3_by_energy_ev": by_e,
        "s3_arm3_manifest_bytes": s3_path.stat().st_size,
        "s2_neg_delta_jobs": len(neg_rows),
        "s2_neg_delta_manifest_bytes": neg_path.stat().st_size,
        "per_dataset": per_ds,
    }
    (out_dir / "manifests_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    log(
        f"Manifests ready in {rec['seconds']} s: "
        f"s3_arm3={len(s3_jobs):,} jobs ({s3_path.stat().st_size / 1e6:.1f} MB), "
        f"s2_neg_delta={len(neg_rows):,} jobs ({neg_path.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
