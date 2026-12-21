"""SINGLE LOCKED EXTERNAL EVALUATION: `wave_d_s4_regio` (`crt1_d4_m25`) vs `wave_d_s4`
on `CASMI 2022 transfer` (468 mols) and `CASMI 2017` (164 mols).

STRICT RULES:
  - DO NOT RUN before fresh read-only independent reviewer clears Pre-CASMI gate!
  - Runs the REAL integrated production `pipeline/isomer_rank/stage.py` path with profiles
    `wave_d_s4` vs `wave_d_s4_regio` (verifying `wave_d_s4_regio.json` matches
    `pipeline/results/regio_gen/dev_lock.json` bit-for-bit before touching any CASMI data!).
  - Evaluates BOTH:
      * Condition A (Normal Harm `H`, Answer Present): `wave_d_s4_regio` vs `wave_d_s4`
        with `regio_exclude_ans_keys=None` (production default).
      * Condition B (Answer-Deleted Gain `G`): answer rows strictly deleted from
        `candidates.parquet` (`0` known answer rows) and `regio_exclude_ans_keys=accepted`
        passed to `stage.run` so ONLY the deleted answer key(s) are unblocked in the index.
  - Runs in BOTH `noref` (`hide_noref.parquet`) and `twins` (`hide_twins.parquet`) modes
    (always keeping `analogue_hide=hide_noref.parquet`), reporting:
      * `CASMI 2022 transfer`: `key172`, `pubchem_201`, `unseen_all`, `all` (468),
        plus MassSpecGym overlap stratification (`NOT_in_MSG_train`, `NOT_in_ANY_MSG`, `in_MSG_train`)
        and mass stratification (`ge500`, `lt500`).
      * `CASMI 2017`: `unseen_all`, `all` (164), plus MassSpecGym and mass stratification.
  - Writes ALL temporary files & simulation caches strictly under worktree `OUT / "regio_gen" / "external_casmi"`.
  - Writes final locked record to `pipeline/results/regio_gen/external_casmi_locked.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import config as CFG
from pipeline import submission
from pipeline.evaluation import catalog
from pipeline.formula import stage as formula_stage
from pipeline.formula_rank import stage as formula_rank_stage
from pipeline.formula_to_isomer import INDEX_DIR, stage as f2i_stage
from pipeline.formula_to_isomer.index import KEYS_FILE
from pipeline.isomer_rank import RANKER_DIR, REFERENCE_DIR, combiner, cosine_cache, stage as ir_stage
from pipeline.paths import INPUTS, OUT

DEFAULT_WORKERS = min(28, os.cpu_count() or 1)

EXTERNAL_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
EVAL_RUNS = INPUTS / "evaluation_runs"
DEV_LOCK_PATH = ROOT / "pipeline" / "results" / "regio_gen" / "dev_lock.json"
OUT_JSON = ROOT / "pipeline" / "results" / "regio_gen" / "external_casmi_locked.json"
WORK_DIR = OUT / "regio_gen" / "external_casmi"

CUT = 25
BOOT_N = 5000
BOOT_SEED = 20261130


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_dev_lock_matches_profile() -> tuple[dict[str, Any], CFG.PipelineConfig, CFG.PipelineConfig]:
    """Fail fast unless `wave_d_s4_regio.json` matches `dev_lock.json` bit-for-bit."""
    if not DEV_LOCK_PATH.is_file():
        raise FileNotFoundError(f"missing dev lock file: {DEV_LOCK_PATH}")
    dev_lock = json.loads(DEV_LOCK_PATH.read_text(encoding="utf-8"))
    if not dev_lock.get("strict_casmi_lock"):
        raise ValueError(f"{DEV_LOCK_PATH}: strict_casmi_lock is not True")
    locked_opts = dev_lock["locked"]["locked_options"]

    base_cfg = CFG.PipelineConfig.from_profile("wave_d_s4")
    regio_cfg = CFG.PipelineConfig.from_profile("wave_d_s4_regio")
    assert base_cfg.regio_gen is False, "wave_d_s4 must have regio_gen=False"
    for k, want in locked_opts.items():
        got = getattr(regio_cfg, k)
        if got != want:
            raise ValueError(f"profile wave_d_s4_regio mismatch for {k}: profile={got!r} != dev_lock={want!r}")
    return dev_lock, base_cfg, regio_cfg


def paired_bootstrap_ci(vals: np.ndarray, n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> list[float]:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) == 0:
        return [0.0, 0.0]
    if np.all(np.abs(v) <= 1e-15):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def build_external_slices(ds: str) -> tuple[pd.DataFrame, dict[str, set[str]], dict[str, list[str]]]:
    """Load canonical external slice metadata directly from `catalog.population` (zero worktree deps)."""
    pop = catalog.population(ds).copy()
    pop = pop[pop["in_primary_denominator"].astype(bool)].copy()
    pop["case_id"] = pop["case_id"].astype(str)
    pop = pop.set_index("case_id")

    meta = pd.DataFrame(index=pop.index)
    meta["trained_on"] = (
        pop["in_cleaned_reference"].astype(bool)
        & (~pop["in_legacy_tier1"].astype(bool))
        & (~pop["in_legacy_tier2"].astype(bool))
    )
    meta["reachable"] = pop["structure_availability"].eq("independently_available")
    meta["no_reference_left"] = pop["n_target_references_surviving"].fillna(0).astype(int) == 0
    meta["pubchem_only"] = pop["pubchem_only"].astype(bool)
    assert pop["in_massspecgym_train"].notna().all() and pop["in_massspecgym_any_split"].notna().all(), (
        f"{ds}: missing MassSpecGym overlap labels"
    )
    meta["in_msg_train"] = pop["in_massspecgym_train"].astype(bool)
    meta["in_msg_any"] = pop["in_massspecgym_any_split"].astype(bool)
    meta["exact_mass"] = pop["exact_mass"].astype(float)
    meta["ge500"] = meta["exact_mass"] >= 500.0

    accepted: dict[str, set[str]] = (
        catalog.answers(ds).assign(case_id=lambda d: d["case_id"].astype(str))
        .groupby("case_id")["metric_key"]
        .agg(lambda s: set(str(x) for x in s))
        .to_dict()
    )

    unseen = ~meta["trained_on"]
    no_msg_tr = ~meta["in_msg_train"]
    no_msg_any = ~meta["in_msg_any"]
    in_msg_tr = meta["in_msg_train"]
    ge500 = meta["ge500"]
    lt500 = ~ge500

    slices: dict[str, list[str]] = {
        "all": meta.index.tolist(),
        "unseen_all": meta.index[unseen].tolist(),
        "all_NOT_in_MSG_train": meta.index[no_msg_tr].tolist(),
        "all_NOT_in_ANY_MSG": meta.index[no_msg_any].tolist(),
        "all_in_MSG_train": meta.index[in_msg_tr].tolist(),
        "unseen_NOT_in_MSG_train": meta.index[unseen & no_msg_tr].tolist(),
        "unseen_NOT_in_ANY_MSG": meta.index[unseen & no_msg_any].tolist(),
        "unseen_in_MSG_train": meta.index[unseen & in_msg_tr].tolist(),
        "all_ge500": meta.index[ge500].tolist(),
        "all_lt500": meta.index[lt500].tolist(),
    }
    if ds == "casmi2022_transfer":
        key172 = unseen & meta["reachable"] & meta["no_reference_left"] & (~meta["pubchem_only"])
        pub201 = unseen & meta["reachable"] & meta["no_reference_left"] & meta["pubchem_only"]
        slices["key172"] = meta.index[key172].tolist()
        slices["pubchem_201"] = meta.index[pub201].tolist()
        slices["key172_NOT_in_MSG_train"] = meta.index[key172 & no_msg_tr].tolist()
        slices["key172_NOT_in_ANY_MSG"] = meta.index[key172 & no_msg_any].tolist()
        slices["key172_in_MSG_train"] = meta.index[key172 & in_msg_tr].tolist()
        slices["key172_ge500"] = meta.index[key172 & ge500].tolist()
        slices["key172_lt500"] = meta.index[key172 & lt500].tolist()
        slices["pubchem_201_NOT_in_MSG_train"] = meta.index[pub201 & no_msg_tr].tolist()
        slices["pubchem_201_NOT_in_ANY_MSG"] = meta.index[pub201 & no_msg_any].tolist()

    return meta, accepted, slices


def prepare_wave_d_s4_candidates(
    ds: str,
    spec_path: Path,
    base_cfg: CFG.PipelineConfig,
    accepted: dict[str, set[str]],
    processes: int,
) -> tuple[Path, Path]:
    """Run real `wave_d_s4` upstream chain (`formula -> formula_rank -> formula_to_isomer`) once
    into worktree `WORK_DIR / ds / chain`, and build strictly answer-deleted `candidates_condB`."""
    chain = WORK_DIR / ds / "chain"
    d_f = chain / "formula"
    d_fr = chain / "formula_rank"
    d_f2i = chain / "formula_to_isomer"
    d_f2i_b = chain / "formula_to_isomer_condB"

    if not (d_f / "record.json").is_file():
        log(f"  [{ds}] Running wave_d_s4 formula stage...")
        formula_stage.run(spec_path, d_f, processes=processes, log=log, **base_cfg.to_formula_kwargs())
    if not (d_fr / "record.json").is_file():
        log(f"  [{ds}] Running wave_d_s4 formula_rank stage...")
        formula_rank_stage.run(
            d_f, spec_path, d_fr, restrict_to=INDEX_DIR / KEYS_FILE, processes=processes, log=log,
            **base_cfg.to_formula_rank_kwargs(),
        )
    if not (d_f2i / "record.json").is_file():
        log(f"  [{ds}] Running wave_d_s4 formula_to_isomer stage...")
        f2i_stage.run(d_fr, d_f2i, index=INDEX_DIR, log=log, **base_cfg.to_isomer_kwargs())

    if not (d_f2i_b / "record.json").is_file():
        log(f"  [{ds}] Building strictly answer-deleted candidates_condB...")
        d_f2i_b.mkdir(parents=True, exist_ok=True)
        t = pq.read_table(d_f2i / "candidates.parquet")
        mids_col = t.column("molecule_id").to_pylist()
        keys_col = t.column("key").to_pylist()
        keep_mask = np.array([str(k) not in accepted.get(str(m), set()) for m, k in zip(mids_col, keys_col)], dtype=bool)
        t_b = t.filter(pa.array(keep_mask))
        # Strict leakage assertion: ZERO accepted answer keys remain in Condition B candidates!
        b_mids = t_b.column("molecule_id").to_pylist()
        b_keys = t_b.column("key").to_pylist()
        n_leak = sum(1 for m, k in zip(b_mids, b_keys) if str(k) in accepted.get(str(m), set()))
        assert n_leak == 0, f"LEAKAGE in {d_f2i_b}: {n_leak} answer rows remained!"
        pq.write_table(t_b, d_f2i_b / "candidates.parquet", compression="zstd")
        shutil.copyfile(d_f2i / "molecules.parquet", d_f2i_b / "molecules.parquet")
        shutil.copyfile(d_f2i / "record.json", d_f2i_b / "record.json")
        log(f"  [{ds}] Cond B candidates: dropped {int((~keep_mask).sum()):,} answer rows, kept {t_b.num_rows:,}.")

    return d_f2i, d_f2i_b


def score_ranked_dir(
    ranked_dir: Path,
    all_mids: list[str],
    accepted: dict[str, set[str]],
) -> tuple[dict[str, float], dict[str, float], dict[str, str | None], dict[str, int]]:
    """Read `ranked.parquet` and return per-molecule `(rr25, place, hit_source, n_regio_top25)`."""
    t = ir_stage.read_ranked(ranked_dir, columns=["molecule_id", "rank", "key", "source"])
    df = t.to_pandas()
    df = df[df["rank"] <= CUT]

    rr_map = {m: 0.0 for m in all_mids}
    pl_map = {m: 999.0 for m in all_mids}
    src_map: dict[str, str | None] = {m: None for m in all_mids}
    reg25_map = {m: 0 for m in all_mids}

    for mid, g in df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        acc = accepted.get(mid_s, set())
        reg25_map[mid_s] = int((g["source"] == "regio_gen").sum())
        for rk, key, src in zip(g["rank"].to_numpy(int), g["key"].tolist(), g["source"].tolist()):
            if str(key) in acc:
                rr_map[mid_s] = 1.0 / float(rk)
                pl_map[mid_s] = float(rk)
                src_map[mid_s] = str(src)
                break
    return rr_map, pl_map, src_map, reg25_map


def summarize_slice(
    mids: list[str],
    rr_A_base: dict[str, float],
    pl_A_base: dict[str, float],
    rr_A_reg: dict[str, float],
    pl_A_reg: dict[str, float],
    rr_B_reg: dict[str, float],
    pl_B_reg: dict[str, float],
    reg25_A: dict[str, int],
    reg25_B: dict[str, int],
) -> dict[str, Any]:
    n = len(mids)
    if n == 0:
        return {"n": 0}
    rAb = np.array([rr_A_base[m] for m in mids], dtype=np.float64)
    pAb = np.array([pl_A_base[m] for m in mids], dtype=np.float64)
    rAr = np.array([rr_A_reg[m] for m in mids], dtype=np.float64)
    pAr = np.array([pl_A_reg[m] for m in mids], dtype=np.float64)
    rBr = np.array([rr_B_reg[m] for m in mids], dtype=np.float64)
    pBr = np.array([pl_B_reg[m] for m in mids], dtype=np.float64)

    harm_vec = rAb - rAr  # positive = harm
    gain_vec = rBr        # Cond B baseline = 0.0

    out: dict[str, Any] = {
        "n": int(n),
        "base_A_mrr25": round(float(rAb.mean()), 4),
        "base_A_top1": round(float((pAb == 1).mean()), 4),
        "regio_A_mrr25": round(float(rAr.mean()), 4),
        "regio_A_top1": round(float((pAr == 1).mean()), 4),
        "H_mrr25": round(float(harm_vec.mean()), 4),
        "H_mrr25_ci": paired_bootstrap_ci(harm_vec),
        "H_top1": round(float((pAb == 1).mean() - (pAr == 1).mean()), 4),
        "n_harmed_A": int((harm_vec > 1e-12).sum()),
        "n_helped_A": int((harm_vec < -1e-12).sum()),
        "G_mrr25": round(float(gain_vec.mean()), 4),
        "G_mrr25_ci": paired_bootstrap_ci(gain_vec),
        "G_top1": round(float((pBr == 1).mean()), 4),
        "G_top5": round(float((pBr <= 5).mean()), 4),
        "G_top25": round(float((pBr <= 25).mean()), 4),
        "mean_regio_in_top25_A": round(float(np.mean([reg25_A[m] for m in mids])), 2),
        "mean_regio_in_top25_B": round(float(np.mean([reg25_B[m] for m in mids])), 2),
    }
    for p_c3 in (0.15, 0.25, 0.35):
        net_vec = p_c3 * gain_vec - (1.0 - p_c3) * harm_vec
        lbl = f"net_p{int(round(p_c3 * 100))}"
        out[lbl] = round(float(net_vec.mean()), 4)
        out[f"{lbl}_ci"] = paired_bootstrap_ci(net_vec)
    return out


def ensure_ens4_cosine_caches(
    ds: str,
    label: str,
    cand_dir: Path,
    spec_path: Path,
    base_cfg: CFG.PipelineConfig,
    *,
    threads: int,
    processes: int,
) -> list[Path] | None:
    """Build (or verify existing) SHA-256-checked `cosine_cache.py` caches once per candidate set so
    known-candidate `ens4` cosines are never redundantly recomputed across `noref`/`twins` or `base`/`regio`
    (exact bit-for-bit parity verified by `cosine_cache.build` and `Cache.check`)."""
    w_block = combiner.resolve(base_cfg.weights)
    rfiles = list(w_block.get("ranker_files") or ())
    rshas = list(w_block.get("ranker_sha256s") or ())
    if not rfiles or len(rfiles) != len(rshas):
        return None
    out_dirs: list[Path] = []
    cache_root = WORK_DIR / ds / f"cosines_{label}"
    for fname, want_sha in zip(rfiles, rshas):
        cdir = cache_root / Path(fname).stem
        if (cdir / "record.json").is_file():
            cosine_cache.Cache(cdir).check(cand_dir, spec_path, want_sha)
        else:
            ckpt = RANKER_DIR / fname
            log(f"  [{ds}] Building verified cosine cache ({label}) for {fname}...")
            rec = cosine_cache.build(
                None, candidates=cand_dir, spectra=spec_path, out=cdir, ranker=ckpt,
                threads=threads, processes=processes, log=log,
            )
            assert rec["ranker"]["sha256"] == want_sha, f"{ckpt} sha mismatch: {rec['ranker']['sha256']} != {want_sha}"
            assert rec["check"]["combine_of_the_pairs_equals_cosine_npy"], f"{cdir}: cosine_cache bit-exact check failed"
        out_dirs.append(cdir)
    return out_dirs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processes", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--threads", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--regio-workers", type=int, default=DEFAULT_WORKERS, help="LPT worker processes for regio_gen & verify_exact_keys (does not change output)")
    ap.add_argument("--no-cosine-cache", action="store_true", help="compute ens4 cosines live on every run instead of reusing verified worktree caches")
    a = ap.parse_args()

    t0 = time.time()
    dev_lock, base_cfg, regio_cfg = verify_dev_lock_matches_profile()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    sim_cache_root = WORK_DIR / "sim_cache"
    gl_pos_cache = sim_cache_root / "glacier_pos"
    gl_neg_cache = sim_cache_root / "glacier_neg"
    ice_cache = sim_cache_root / "iceberg"
    for d in (gl_pos_cache, gl_neg_cache, ice_cache):
        d.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "strict_locked_no_casmi_tuning": True,
        "locked_policy_name": dev_lock["locked"]["locked_policy_name"],
        "locked_options": dev_lock["locked"]["locked_options"],
        "datasets": {},
    }

    for ds in EXTERNAL_DATASETS:
        log(f"\n==================== LOCKED EXTERNAL CHECK: {ds} ====================")
        tree = EVAL_RUNS / ds / "up_to_3_spectra"
        spec_path = tree / "spectra" / "spectra.parquet"
        hide_noref = tree / "hide_noref.parquet"
        hide_twins = tree / "hide_twins.parquet"

        meta, accepted, slices = build_external_slices(ds)
        all_mids = meta.index.tolist()
        cand_A, cand_B = prepare_wave_d_s4_candidates(ds, spec_path, base_cfg, accepted, processes=a.processes)
        cosines_A = None if a.no_cosine_cache else ensure_ens4_cosine_caches(
            ds, "condA", cand_A, spec_path, base_cfg, threads=a.threads, processes=a.processes,
        )
        cosines_B = None if a.no_cosine_cache else ensure_ens4_cosine_caches(
            ds, "condB", cand_B, spec_path, base_cfg, threads=a.threads, processes=a.processes,
        )

        ds_report: dict[str, Any] = {
            "n_molecules": len(all_mids),
            "slice_counts": {k: len(v) for k, v in slices.items()},
            "modes": {},
        }

        common_cache_kw = {
            "glacier_pos_cache": str(gl_pos_cache),
            "glacier_neg_cache": str(gl_neg_cache),
            "iceberg_cache": str(ice_cache),
            "simulation_cache": False,
        }

        for mode, hide_p in (("noref", hide_noref), ("twins", hide_twins)):
            log(f"\n--- [{ds}] mode={mode} ---")
            out_A_base = WORK_DIR / ds / f"condA_base_{mode}"
            out_A_reg = WORK_DIR / ds / f"condA_regio_{mode}"
            out_B_reg = WORK_DIR / ds / f"condB_regio_{mode}"

            if not (out_A_base / "record.json").is_file():
                ir_stage.run(
                    cand_A, spec_path, out_A_base, reference=REFERENCE_DIR, hide=hide_p, analogue_hide=hide_noref,
                    profile="wave_d_s4", index=INDEX_DIR, cosines=cosines_A, threads=a.threads, processes=a.processes,
                    log=log, **common_cache_kw,
                )
            if not (out_A_reg / "record.json").is_file():
                ir_stage.run(
                    cand_A, spec_path, out_A_reg, reference=REFERENCE_DIR, hide=hide_p, analogue_hide=hide_noref,
                    profile="wave_d_s4_regio", index=INDEX_DIR, cosines=cosines_A, threads=a.threads, processes=a.processes,
                    regio_workers=a.regio_workers, log=log, **common_cache_kw,
                )
            if not (out_B_reg / "record.json").is_file():
                ir_stage.run(
                    cand_B, spec_path, out_B_reg, reference=REFERENCE_DIR, hide=hide_p, analogue_hide=hide_noref,
                    profile="wave_d_s4_regio", index=INDEX_DIR, cosines=cosines_B, threads=a.threads, processes=a.processes,
                    regio_workers=a.regio_workers, regio_exclude_ans_keys=accepted, log=log, **common_cache_kw,
                )

            # Verify submission validity on real production Condition A regio output!
            sub_A = submission.guesses(out_A_reg)
            submission.check(sub_A, spec_path, parse=True)

            rrAb, plAb, _, _ = score_ranked_dir(out_A_base, all_mids, accepted)
            rrAr, plAr, _, reg25A = score_ranked_dir(out_A_reg, all_mids, accepted)
            rrBr, plBr, srcBr, reg25B = score_ranked_dir(out_B_reg, all_mids, accepted)

            # Strict invariant assertions:
            # 1) Top-2 protection -> ZERO Place-1 and ZERO Place-2 regressions in Condition A!
            for m in all_mids:
                if plAb[m] <= 2.0:
                    assert plAr[m] == plAb[m], f"Top-2 protection violated for {ds}/{mode}/{m}: {plAb[m]} -> {plAr[m]}"
                if plBr[m] <= CUT:
                    assert srcBr[m] == "regio_gen", f"Cond B hit came from non-regio source {srcBr[m]!r} for {m}!"

            slice_results = {
                sname: summarize_slice(smids, rrAb, plAb, rrAr, plAr, rrBr, plBr, reg25A, reg25B)
                for sname, smids in slices.items()
            }
            rec_A_reg = json.loads((out_A_reg / "record.json").read_text())
            rec_B_reg = json.loads((out_B_reg / "record.json").read_text())
            ds_report["modes"][mode] = {
                "slices": slice_results,
                "regio_stats_condA": rec_A_reg["config"]["regio_gen"],
                "regio_stats_condB": rec_B_reg["config"]["regio_gen"],
                "submission_check_parse_passed": True,
            }

            log(f"  [{ds} {mode}] Summary:")
            for sname, sr in slice_results.items():
                if sr["n"] == 0:
                    continue
                log(
                    f"    {sname:28s} (n={sr['n']:3d}): BaseA={sr['base_A_mrr25']:.4f} | "
                    f"H={sr['H_mrr25']:+.4f} {sr['H_mrr25_ci']} (nH={sr['n_harmed_A']:2d}) | "
                    f"G={sr['G_mrr25']:.4f} {sr['G_mrr25_ci']} (T5={sr['G_top5']*100:4.1f}% T25={sr['G_top25']*100:4.1f}%) | "
                    f"Net15={sr['net_p15']:+.4f} Net25={sr['net_p25']:+.4f} {sr['net_p25_ci']}"
                )

        report["datasets"][ds] = ds_report

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    log(f"\nLOCKED EXTERNAL CASMI EVALUATION COMPLETE in {report['elapsed_s']}s. Saved {OUT_JSON}.")


if __name__ == "__main__":
    main()
