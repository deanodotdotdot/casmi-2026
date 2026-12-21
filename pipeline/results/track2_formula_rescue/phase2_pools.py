"""Phase 2 of Idea #22: the formula rescue on top of the installed Reach v2 `live` pool.

Sub-commands (0 CU; no CASMI file; reads the installed baseline read-only; writes only to this checkout's
`build/track2_formula_rescue/phase2/` and to this folder):

  recheck   The disjoint count of Phase 1, repeated against the installed `live` pools: for every dev04 molecule
            whose answer the rescue reaches in Condition B, is the answer in the `live` Condition-B pool? Counted
            uncapped, under the pre-filter (`min(CAP, BUDGET - n)` rescue rows not already in the pool, where `n`
            is the molecule's `live` pool size in that condition) and under flat caps. -> `phase2_recheck.json`
  prepare   The rescue rows that go into the variant pool, per dataset, library mode and condition (Condition A
            rows come only from the Condition-A rescue pools, Condition B rows only from the Condition-B pools),
            and the (molecule, key) pairs among them that the installed Stage-2 tables do not hold. Writes the
            candidates file, the spectra slice and the exact `colab_batch_score.py --mode local` command.
            -> `phase2_prepare.json`
  ingest    Checks the local scores (profile, the installed checkpoints' SHA-256, the candidates file's SHA-256,
            every planned pair scored, finite channels), then builds this experiment's own score cache: COPIES of
            the installed gen files and Stage-2 tables, the new pairs appended to the Stage-2 tables (installed rows
            unchanged), and one new base gen file per dataset and mode, `{ds}_{mode}_wide_rescue_gen_v1.json` =
            the installed `wide` rows + the rescue rows. -> `phase2_ingest.json` and the cache's own manifest.

  .venv/bin/python -I pipeline/results/track2_formula_rescue/phase2_pools.py recheck|prepare|ingest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.paths import INPUTS, OUT

HERE = Path(__file__).resolve().parent
INSTALLED = INPUTS / "track2_reach_v2" / "score_cache"
RESCUE = OUT / "track2_formula_rescue" / "phase1"
P2 = OUT / "track2_formula_rescue" / "phase2"
CACHE = P2 / "score_cache"
SCORE_DIR = P2 / "local_score"
MODES = ("noref", "twins")
CAP = 16
BUDGET = 32
FLAT_CAPS = (1, 2, 4, 8, 16)
PROFILE = "wave_d_s4_t1a"
PROCESSES = min(6, int(os.environ.get("SWARM_MAX_CORES", "4")))  # the swarm's CPU budget; at most 6
STAGE2_COLS = ["molecule_id", "key", "smiles", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B",
               "flare_v1", "flare_v2", "glacier_v2", "iceberg_bf"]
RENAME = {"glacier_v2_hybrid": "glacier_v2", "flare_v1_score": "flare_v1", "flare_v2_score": "flare_v2",
          "iceberg_hybrid": "iceberg_bf"}
GEN_POOLS = ("wide_gen_v1", "unified24_gen_v1", "mmp_gen_v1", "mmp_live_gen_v1", "glyco_live_gen_v1")
FAMILY_FLAGS = {  # rescue family -> (Reach v2 source label, flag the merge and the specialist read)
    "vnp1": ("vnp_1step", "has_vnp1"),
    "vnp2": ("vnp_2step", "has_vnp2"),
    "glyco": ("glyco_parent", "has_glyco_parent"),
    "mmp": ("mmp_ref_parent", "has_mmp_parent"),
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _truth() -> dict[str, set[str]]:
    _, _, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    return J._load_truth_keys(tuple(DC.DEV_DATASETS), base=base)


def _molecules() -> pd.DataFrame:
    _, molecules, _, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    return molecules


def live_pool(ds: str, mode: str) -> dict[tuple[str, str], set[str]]:
    """(molecule_id, condition A|B) -> keys of the installed `live` pool."""
    d = pq.read_table(INSTALLED / "pools" / f"{ds}_{mode}_live.parquet", columns=["molecule_id", "condition", "key"]).to_pandas()
    out: dict[tuple[str, str], set[str]] = {}
    for (m, c), g in d.groupby(["molecule_id", "condition"], sort=False):
        out[(str(m), str(c))] = set(g["key"].astype(str))
    return out


def rescue_pool(ds: str, cond: str, mode: str) -> pd.DataFrame:
    p = RESCUE / ds / f"pool_{cond}_{mode}.parquet"
    d = pd.read_parquet(p)
    if len(d) and not (d["condition"].astype(str) == cond).all():
        raise RuntimeError(f"{p}: rows of another condition")
    return d.sort_values(["molecule_id", "pos"], kind="mergesort").reset_index(drop=True)


def prefilter(resc: pd.DataFrame, live: dict[tuple[str, str], set[str]], cond: str, *, cap: int = CAP,
              budget: int | None = BUDGET) -> pd.DataFrame:
    """Per molecule, the first `min(cap, budget - n)` rescue rows (rescue order) whose key the `live` pool lacks."""
    keep = []
    for mid, g in resc.groupby("molecule_id", sort=False):
        have = live.get((str(mid), cond), set())
        n = len(have)
        allowed = cap if budget is None else max(0, min(cap, budget - n))
        g = g[~g["key"].astype(str).isin(have)]
        keep.append(g.head(allowed))
    if not keep:
        return resc.iloc[0:0]
    return pd.concat(keep, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------
def run_recheck() -> dict[str, Any]:
    truth = _truth()
    molecules = _molecules()
    masks = J.build_slice_masks(molecules, tier="dev04")
    mid_all = molecules["molecule_id"].astype(str).to_numpy()
    in_np = set(mid_all[masks["np_0_4"]])
    in_ann = set(mid_all[masks["np_annotated"]])
    out: dict[str, Any] = {"installed": str(INSTALLED), "cap": CAP, "budget": BUDGET, "datasets": {}}
    for ds in DC.DEV_DATASETS:
        ds_out = {}
        for mode in MODES:
            live = live_pool(ds, mode)
            resc = rescue_pool(ds, "B", mode)
            is_ans = np.array([str(k) in truth.get(str(m), ()) for m, k in zip(resc["molecule_id"], resc["key"])], dtype=bool)
            reached = resc[is_ans].groupby("molecule_id")["pos"].min().to_dict()
            pre = prefilter(resc, live, "B")
            pre_hit = {str(m) for m, k in zip(pre["molecule_id"], pre["key"]) if str(k) in truth.get(str(m), ())}
            rows = []
            for m, pos in sorted(reached.items()):
                have = live.get((str(m), "B"), set())
                rows.append({"molecule_id": str(m), "rescue_pos": int(pos), "live_pool_size_B": len(have),
                             "answer_in_live_pool": bool(have & truth.get(str(m), set())),
                             "kept_by_prefilter": str(m) in pre_hit, "np_0_4": str(m) in in_np,
                             "np_annotated": str(m) in in_ann})
            out_rows = [r for r in rows if not r["answer_in_live_pool"]]
            ds_out[mode] = {
                "n_reached": len(rows),
                "n_not_in_live_pool_uncapped": len(out_rows),
                "n_not_in_live_pool_prefilter": sum(1 for r in out_rows if r["kept_by_prefilter"]),
                "flat_caps": {f"cap{k}": sum(1 for r in out_rows if r["rescue_pos"] <= k) for k in FLAT_CAPS},
                "molecules": rows,
            }
            print(f"[{ds}/{mode}] reached {len(rows)}, not in live pool {len(out_rows)}, kept by the pre-filter "
                  f"{ds_out[mode]['n_not_in_live_pool_prefilter']}", flush=True)
        out["datasets"][ds] = ds_out
    for mode in MODES:
        np_rows = [r for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
                   for r in out["datasets"][ds][mode]["molecules"] if r["np_0_4"]]
        miss = [r for r in np_rows if not r["answer_in_live_pool"]]
        out[f"np_0_4_{mode}"] = {
            "reached": len(np_rows), "not_in_live_pool_uncapped": len(miss),
            "not_in_live_pool_prefilter": sum(1 for r in miss if r["kept_by_prefilter"]),
            "not_in_live_pool_prefilter_np_annotated": sum(1 for r in miss if r["kept_by_prefilter"] and r["np_annotated"]),
            "flat_caps": {f"cap{k}": sum(1 for r in miss if r["rescue_pos"] <= k) for k in FLAT_CAPS},
        }
    first = json.loads((HERE / "phase1_reach_pool_check.json").read_text())
    out["first_reading_phase1"] = {
        "what": "Phase 1: answers missing from a production rebuild of the Reach v2 Stage-1 pool (np_0_4, noref)",
        "uncapped": sum(first["datasets"][ds]["modes"]["noref"]["n_reached_not_in_reach_v2_pool"]
                        for ds in ("enveda_natural_products", "public_natural_products") if ds in first["datasets"]),
        "prefilter_min16_32_minus_n": 11,
    }
    out["casmi_files_read"] = 0
    (HERE / "phase2_recheck.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k.startswith("np_0_4") or k == "first_reading_phase1"}, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------------------
def variant_rows() -> dict[tuple[str, str], dict[str, pd.DataFrame]]:
    """(ds, mode) -> {"A": rows, "B": rows}: the pre-filtered rescue rows of each condition."""
    out = {}
    for ds in DC.DEV_DATASETS:
        for mode in MODES:
            live = live_pool(ds, mode)
            out[(ds, mode)] = {c: prefilter(rescue_pool(ds, c, mode), live, c) for c in ("A", "B")}
    return out


def run_prepare() -> dict[str, Any]:
    rows = variant_rows()
    need: dict[tuple[str, str], dict[str, Any]] = {}
    per: dict[str, Any] = {}
    for (ds, mode), by_c in rows.items():
        inst = pq.read_table(INSTALLED / f"{ds}_stage2_scores.parquet", columns=["molecule_id", "key"]).to_pandas().astype(str)
        have = set(zip(inst["molecule_id"], inst["key"]))
        for c, df in by_c.items():
            n_new = 0
            for r in df.itertuples(index=False):
                pk = (str(r.molecule_id), str(r.key))
                if pk in have:
                    continue
                n_new += 1
                need.setdefault(pk, {"dataset": ds, "molecule_id": pk[0], "key": pk[1], "smiles": str(r.smiles)})
            per[f"{ds}/{mode}/{c}"] = {"rows": int(len(df)), "molecules": int(df["molecule_id"].nunique()) if len(df) else 0,
                                       "rows_without_installed_score": n_new}
    cand = pd.DataFrame(sorted(need.values(), key=lambda r: (r["molecule_id"], r["key"])))
    rec: dict[str, Any] = {"cap": CAP, "budget": BUDGET, "by_pool": per, "n_new_pairs": int(len(cand))}
    if len(cand) > 10_000:
        rec["note"] = "above 10,000 pairs: plan a Colab session instead (colab_batch_score.py --mode plan)"
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    cand_p = SCORE_DIR / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(cand[["molecule_id", "key", "smiles"]], preserve_index=False), cand_p, compression="zstd")
    parts = []
    for ds in DC.DEV_DATASETS:
        mids = sorted(set(cand.loc[cand["dataset"] == ds, "molecule_id"])) if len(cand) else []
        if not mids:
            continue
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        CBS.enforce_casmi_lock(dataset=ds, spectra_path=sp)
        parts.append(pq.read_table(sp, filters=[("molecule_id", "in", mids)]))
    spec_p = SCORE_DIR / "spectra.parquet"
    if parts:
        pq.write_table(pa.concat_tables(parts, promote_options="default"), spec_p, compression="zstd")
    out_dir = SCORE_DIR / "out"
    rec.update({
        "by_dataset": cand["dataset"].value_counts().sort_index().to_dict() if len(cand) else {},
        "candidates": str(cand_p), "candidates_sha256": _sha256(cand_p),
        "spectra": str(spec_p), "spectra_sha256": _sha256(spec_p) if parts else None, "out_dir": str(out_dir),
        "command": (f"nice -n 10 env OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/isomer_rank/colab_batch_score.py "
                    f"--mode local --candidates {cand_p} --spectra {spec_p} --out {out_dir} --profile {PROFILE} "
                    f"--scorers ens4,glacier_v2,flare_v1,flare_v2,iceberg --device cpu --processes {PROCESSES} --threads 1 "
                    f"--no-local-stores --flare-mol-batch-size 256"),
    })
    (HERE / "phase2_prepare.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("n_new_pairs", "by_dataset", "candidates_sha256")}, indent=1))
    print(rec["command"])
    return rec


# ---------------------------------------------------------------------------------------------------------------
def _gen_row(r: Any) -> dict[str, Any]:
    fams = [f for f in str(r.families).split(",") if f]
    srcs = [FAMILY_FLAGS[f][0] for f in fams]
    row = {
        "molecule_id": str(r.molecule_id), "key": str(r.key), "smiles": str(r.smiles), "formula_key": int(r.formula_key),
        "sources": srcs, "primary_source": srcs[0],
        "has_vnp1": False, "has_vnp2": False, "has_regio": False, "has_glyco_parent": False, "has_glyco_core": False,
        "has_mmp_parent": False, "has_mmp_seed": False, "regio_subfamily": "",
        "parent_modcos": float(r.parent_modcos), "parent_n_matched": int(r.parent_n_matched),
        "best_parent_key": str(r.parent_key), "best_reaction": str(r.best_reaction),
        "n_routes": int(r.n_routes), "min_seed_rank": 99,
        "is_formula_rescue": True, "rescue_family": str(r.family), "rescue_pos": int(r.pos),
    }
    for f in fams:
        row[FAMILY_FLAGS[f][1]] = True
    return row


def run_ingest() -> dict[str, Any]:
    prep = json.loads((HERE / "phase2_prepare.json").read_text())
    cand_p = Path(prep["candidates"])
    if _sha256(cand_p) != prep["candidates_sha256"]:
        raise RuntimeError("the candidates file changed after `prepare`")
    inst_man = json.loads((INSTALLED / "score_cache_manifest.json").read_text())
    out_dir = Path(prep["out_dir"])
    new = pd.DataFrame(columns=STAGE2_COLS)
    score_rec: dict[str, Any] = {}
    if prep["n_new_pairs"]:
        rec = json.loads((out_dir / "scores.record.json").read_text())
        sp = out_dir / "scores.parquet"
        if _sha256(sp) != rec["output"]["scores_sha256"]:
            raise RuntimeError(f"{sp}: SHA-256 differs from its record")
        if rec.get("profile") != PROFILE:
            raise RuntimeError(f"profile {rec.get('profile')!r} is not {PROFILE!r}")
        if (rec.get("inputs") or {}).get("candidates_sha256") != prep["candidates_sha256"]:
            raise RuntimeError("the scores are not of the prepared candidates file")
        ck = {k: v.get("sha256") for k, v in (rec.get("checkpoints") or {}).items()}
        ck_inst = {k: v["sha256"] for k, v in inst_man["checkpoints"].items()}
        if ck != ck_inst:
            raise RuntimeError(f"checkpoints differ from the installed baseline's: {ck} vs {ck_inst}")
        new = pq.read_table(sp).to_pandas().rename(columns=RENAME)
        new["molecule_id"] = new["molecule_id"].astype(str)
        new["key"] = new["key"].astype(str)
        cand = pq.read_table(cand_p).to_pandas().astype(str)
        if set(zip(cand["molecule_id"], cand["key"])) != set(zip(new["molecule_id"], new["key"])):
            raise RuntimeError("scored pairs differ from the candidates file")
        for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
            if not np.isfinite(new[col].to_numpy(np.float64)).all():
                raise RuntimeError(f"non-finite values in {col}")
        g_or_i = np.isfinite(new["glacier_v2"].to_numpy(np.float64)) | np.isfinite(new["iceberg_bf"].to_numpy(np.float64))
        if not g_or_i.all():
            raise RuntimeError(f"{int((~g_or_i).sum())} rows have neither glacier_v2 nor iceberg_bf")
        score_rec = {"scores": str(sp), "scores_sha256": rec["output"]["scores_sha256"], "device": rec.get("device"),
                     "mode": rec.get("mode"), "timing_s": rec.get("timing_s") or rec.get("counts"), "checkpoints_match_installed": True}
    if CACHE.exists():
        shutil.rmtree(CACHE)
    CACHE.mkdir(parents=True)
    rows = variant_rows()
    man: dict[str, Any] = {"profile": PROFILE, "checkpoints": inst_man["checkpoints"], "installed_cache": str(INSTALLED),
                           "installed_manifest_sha256": _sha256(INSTALLED / "score_cache_manifest.json"),
                           "new_scores": score_rec, "datasets": {}, "gen_files": {}}
    new_by_mid = new.copy()
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        for mode in MODES:
            for g in GEN_POOLS:
                shutil.copyfile(INSTALLED / f"{ds}_{mode}_{g}.json", CACHE / f"{ds}_{mode}_{g}.json")
            wide = json.loads((INSTALLED / f"{ds}_{mode}_wide_gen_v1.json").read_text())
            add = {"A": 0, "B": 0}
            for c in ("A", "B"):
                cond = "m" + c
                for r in rows[(ds, mode)][c].itertuples(index=False):
                    wide[cond].setdefault(str(r.molecule_id), []).append(_gen_row(r))
                    add[c] += 1
            p = CACHE / f"{ds}_{mode}_wide_rescue_gen_v1.json"
            p.write_text(json.dumps(wide))
            man["gen_files"][p.name] = {"rescue_rows_A": add["A"], "rescue_rows_B": add["B"], "sha256": _sha256(p)}
        inst = pq.read_table(INSTALLED / f"{ds}_stage2_scores.parquet").to_pandas()
        mids_ds = set(inst["molecule_id"].astype(str))
        ds_mids = {str(m) for (d, _), by_c in rows.items() if d == ds for df in by_c.values() for m in df["molecule_id"]}
        sub = new_by_mid[new_by_mid["molecule_id"].isin(ds_mids | mids_ds)]
        sub = sub[~sub.set_index(["molecule_id", "key"]).index.isin(inst.set_index(["molecule_id", "key"]).index)]
        merged = pd.concat([inst, sub[STAGE2_COLS]], ignore_index=True)
        outp = CACHE / f"{ds}_stage2_scores.parquet"
        DC._atomic_write_parquet(outp, merged)
        man["datasets"][ds] = {"path": str(outp), "rows": int(len(merged)), "installed_rows": int(len(inst)),
                               "new_rows": int(len(sub)), "bytes": outp.stat().st_size, "sha256": _sha256(outp)}
        print(f"[{ds}] {len(inst):,} installed + {len(sub):,} new Stage-2 rows", flush=True)
    man["total_new_rows"] = int(sum(v["new_rows"] for v in man["datasets"].values()))
    if man["total_new_rows"] != prep["n_new_pairs"]:
        raise RuntimeError(f"{man['total_new_rows']} new rows placed, {prep['n_new_pairs']} prepared")
    DC._atomic_write_json(CACHE / "score_cache_manifest.json", man)
    (HERE / "phase2_ingest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("recheck", "prepare", "ingest"))
    args = ap.parse_args(argv)
    {"recheck": run_recheck, "prepare": run_prepare, "ingest": run_ingest}[args.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
