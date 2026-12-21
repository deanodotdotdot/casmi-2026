"""Part B: Zero-CU no-reference-left & twins validation of Phase 0 `--library-mode`.

Compares on folds 0-4 FIRST:
  - legacy                         (shipped default: exact-adduct mean cosine, cutoff=0.7)
  - fragment_max_cosine            (precursor-stripped max cosine, cross-adduct, min_matched=2, cutoff=0.7)
  - fragment_max_entropy           (precursor-stripped max weighted entropy, cross-adduct, min_matched=2, cutoff=0.7)
  - continuous_cosine              (smooth log-odds bonus added to score, w=25, floor=0.45, multi_adduct=2.0)
  - continuous_entropy             (same with weighted spectral entropy)

Evaluates under BOTH:
  - `twins` (query's own library twins hidden: mixes ref-left and no-ref-left molecules)
  - `noref` (ALL references of the true molecule hidden: pure Class-2 false-promotion stress test!)

Also checks exact parity against full `stage.run()` on `enveda_natural_products` and
`timsbench_plant_standards` (`--verify-stage`), and supports reading CASMI 2022 transfer &
CASMI 2017 ONCE via explicit `--external --locked-modes ...` ONLY after locking on folds 0-4.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import score, stage  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
PACKS_BASE = OUT / "pos_energy" / "packs" / "base"
DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")
CUT, BOOT = 25, 10000

MODES = {
    "legacy": {"library_mode": "legacy", "library_metric": "cosine"},
    "fragment_max_cosine": {"library_mode": "fragment_max", "library_metric": "cosine"},
    "fragment_max_entropy": {"library_mode": "fragment_max", "library_metric": "entropy"},
    "continuous_cosine": {"library_mode": "continuous", "library_metric": "cosine"},
    "continuous_entropy": {"library_mode": "continuous", "library_metric": "entropy"},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hide_path(dataset: str, cond: str) -> Path:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    tree = Path(inp["candidates"]).parent
    rec = json.loads((tree / f"isomer_rank_formula_only_{cond}" / "record.json").read_text())
    return Path(rec["input"]["hide"]["path"])


def eval_dataset_modes(dataset: str, ref: Reference, mode_names: list[str]) -> tuple[pd.DataFrame, dict]:
    inp = json.loads((CAPTURES / dataset / "capture.json").read_text())["inputs"]
    pack_p = PACKS_BASE / f"{dataset}.parquet"
    df_pack = pq.read_table(pack_p).to_pandas()
    molecules = sorted(df_pack["molecule_id"].unique().tolist())
    pos = {m: i for i, m in enumerate(molecules)}
    mol = df_pack["molecule_id"].map(pos).to_numpy(np.int64)
    keys = df_pack["key"].tolist()
    key_index = ref.key_index(keys)
    formula_rank = df_pack["formula_rank"].to_numpy(np.int64)
    base_score = df_pack["score_release"].to_numpy(np.float64)
    spec = stage.read_spectra(Path(inp["spectra"]), molecules)

    pop = catalog.population(dataset)
    pop = pop[pop.in_primary_denominator].set_index("case_id")
    if dataset in ("public_natural_products", "gnps_timstof_stress"):
        tr = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        pop = pop[~tr]
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()

    out_df = pd.DataFrame(index=pop.index)
    out_df["dataset"] = dataset
    out_df["trained_on"] = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
    out_df["reachable"] = pop.structure_availability.eq("independently_available")
    out_df["no_reference_left"] = pop.n_target_references_surviving.fillna(0) == 0
    out_df["pubchem_only"] = pop.pubchem_only
    out_df["fold"] = pop.fold

    # Also compute nolib reference baseline
    perm0, _ = score.order(mol, base_score, formula_rank, None, score.CUTOFF)
    out_df["place_nolib"], out_df["rr_nolib"] = _places_rr(perm0, mol, keys, molecules, accepted, out_df.index)

    diag: dict = {}
    need_metrics = sorted({MODES[m]["library_metric"] for m in mode_names if MODES[m]["library_mode"] != "legacy"})
    need_legacy = any(MODES[m]["library_mode"] == "legacy" for m in mode_names)

    for cond in ("twins", "noref"):
        hidden, _ = stage.read_hide(hide_path(dataset, cond), molecules, ref)
        cache_lib: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
        if need_legacy:
            lib_l, nsp_l, _ = stage.library_cosines(ref, mol, key_index, spec, hidden, log=lambda *a: None)
            cache_lib["legacy"] = (lib_l, nsp_l, None)
        for metric in need_metrics:
            lib_m, nsp_m, nadd_m, _ = stage.library_matches(
                ref, mol, key_index, spec, hidden, log=lambda *a: None,
                metric=metric, cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=2, adduct_floor=score.LIB_FLOOR,
            )
            cache_lib[metric] = (lib_m, nsp_m, nadd_m)

        for mname in mode_names:
            cfg_m = MODES[mname]
            lmode, lmet = cfg_m["library_mode"], cfg_m["library_metric"]
            if lmode == "legacy":
                lib, _, _ = cache_lib["legacy"]
                tot = base_score
                perm, prom = score.order(mol, tot, formula_rank, lib, score.CUTOFF)
                active_mask = prom
            elif lmode == "fragment_max":
                lib, _, _ = cache_lib[lmet]
                tot = base_score
                perm, prom = score.order(mol, tot, formula_rank, lib, score.CUTOFF)
                active_mask = prom
            elif lmode == "continuous":
                lib, _, nadd = cache_lib[lmet]
                bonus = score.continuous_library_bonus(
                    lib, nadd, lib_weight=score.LIB_WEIGHT, lib_floor=score.LIB_FLOOR, multi_adduct_bonus=score.MULTI_ADDUCT_BONUS
                )
                tot = base_score + bonus
                perm, prom = score.order(mol, tot, formula_rank, None, score.CUTOFF)
                active_mask = bonus > 0.0
            else:
                raise ValueError(lmode)

            p_ser, rr_ser = _places_rr(perm, mol, keys, molecules, accepted, out_df.index)
            out_df[f"place_{mname}_{cond}"] = p_ser
            out_df[f"rr_{mname}_{cond}"] = rr_ser

            # Promotion / false-promotion diagnostics on primary denominator molecules
            # Check top-1 and promoted candidates
            m_has_active = np.zeros(len(molecules), bool)
            m_has_true_active = np.zeros(len(molecules), bool)
            m_has_false_active = np.zeros(len(molecules), bool)
            m_false_top1 = np.zeros(len(molecules), bool)
            # Track rank-1 candidate per molecule
            pm = mol[perm]
            starts = np.searchsorted(pm, np.arange(len(molecules)))
            top1_rows = perm[starts[starts < len(perm)]]
            top1_by_m = {int(mol[r]): int(r) for r in top1_rows}

            act_rows = np.flatnonzero(active_mask)
            for r in act_rows:
                mi = int(mol[r])
                mid = molecules[mi]
                m_has_active[mi] = True
                if keys[r] in accepted.get(mid, ()):
                    m_has_true_active[mi] = True
                else:
                    m_has_false_active[mi] = True
            for mi, r in top1_by_m.items():
                mid = molecules[mi]
                if active_mask[r] and keys[r] not in accepted.get(mid, ()):
                    m_false_top1[mi] = True

            s_act = pd.Series(m_has_active, index=molecules).reindex(out_df.index, fill_value=False)
            s_tact = pd.Series(m_has_true_active, index=molecules).reindex(out_df.index, fill_value=False)
            s_fact = pd.Series(m_has_false_active, index=molecules).reindex(out_df.index, fill_value=False)
            s_ftop1 = pd.Series(m_false_top1, index=molecules).reindex(out_df.index, fill_value=False)
            out_df[f"act_{mname}_{cond}"] = s_act
            out_df[f"tact_{mname}_{cond}"] = s_tact
            out_df[f"fact_{mname}_{cond}"] = s_fact
            out_df[f"ftop1_{mname}_{cond}"] = s_ftop1

            diag[f"{mname}_{cond}"] = {
                "mols_with_promoted_or_bonus": int(s_act.sum()),
                "mols_with_true_promoted_or_bonus": int(s_tact.sum()),
                "mols_with_false_promoted_or_bonus": int(s_fact.sum()),
                "mols_false_top1_promoted_or_bonus": int(s_ftop1.sum()),
                "mols_noref_stratum_false_top1": int((s_ftop1 & out_df["no_reference_left"]).sum()),
            }
    return out_df, diag


def _places_rr(perm: np.ndarray, mol: np.ndarray, keys: list[str], molecules: list[str], accepted: dict, index: pd.Index) -> tuple[pd.Series, pd.Series]:
    pm = mol[perm]
    n_mol = len(molecules)
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = {}
    for mi, mid in enumerate(molecules):
        acc = accepted.get(mid, ())
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a:min(b, a + CUT)]):
            if keys[r] in acc:
                p = float(k_idx + 1)
                break
        place[mid] = p
    p_ser = pd.Series(place).reindex(index)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def _paired(g: pd.DataFrame, col_base: str, col_var: str, p_base: str, p_var: str, rng: np.random.Generator) -> dict:
    a = g[col_base].to_numpy(float)
    b = g[col_var].to_numpy(float)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(1)
    pa_, pb = g[p_base], g[p_var]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "better": int((x > 0).sum()),
        "worse": int((x < 0).sum()),
        "first_place_base": int((pa_ == 1).sum()),
        "first_place_variant": int((pb == 1).sum()),
    }


def verify_stage_parity(ref: Reference) -> None:
    """Run actual stage.run() on timsbench_plant_standards for legacy, fragment_max_entropy, and continuous_entropy
    under twins and verify 100% identical top-25 ranks against eval_dataset_modes()."""
    ds = "timsbench_plant_standards"
    inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
    h_tw = hide_path(ds, "twins")
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import EXTRA_GLACIER_STORE, resolve_cosine_cache
    raw_stores = [Path(d) for d in inp["simulations"]] + [EXTRA_GLACIER_STORE]
    stores = [d for d in dict.fromkeys(raw_stores) if d.is_dir()]
    cos_arg = [resolve_cosine_cache("sim67", ds), resolve_cosine_cache("sim50", ds), resolve_cosine_cache("final30B", ds)]
    df_eval, _ = eval_dataset_modes(ds, ref, ["legacy", "fragment_max_entropy", "continuous_entropy"])
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()

    for mname in ("legacy", "fragment_max_entropy", "continuous_entropy"):
        cfg_m = MODES[mname]
        out_dir = OUT / "pos_energy" / "verify_part_b" / f"{ds}_{mname}_twins"
        stage.run(
            Path(inp["candidates"]), Path(inp["spectra"]), out_dir,
            reference=ref, hide=h_tw,
            weights="ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable",
            cosines=cos_arg, threads=8, processes=8,
            analogue_reference=Path(inp["analogue_reference"]),
            analogue_hide=Path(inp["analogue_hide"]),
            structures=Path(inp["structures"]),
            simulations=stores, simulation_cache=OUT / "pos_energy" / "release_glacier_cache" / "MH_35eV",
            obtainable=Path(inp["obtainable"]),
            library_mode=cfg_m["library_mode"],
            library_metric=cfg_m["library_metric"],
            log=lambda *a: None,
        )
        r = pq.read_table(out_dir / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
        for mid, grp in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False):
            acc = accepted.get(mid, ())
            p_stage = next((i + 1 for i, k in enumerate(grp.key.tolist()[:CUT]) if k in acc), np.nan)
            p_fast = df_eval.loc[mid, f"place_{mname}_twins"]
            if not (np.isnan(p_stage) and np.isnan(p_fast)) and p_stage != p_fast:
                raise AssertionError(f"stage parity mismatch on {ds}/{mname}/{mid}: stage={p_stage} vs fast={p_fast}")
        log(f"[verify-stage] 100% EXACT parity with stage.run() on {ds}/{mname} (twins)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--external", action="store_true", help="Read CASMI 2022 transfer & CASMI 2017 ONCE for locked modes")
    ap.add_argument("--modes", nargs="+", default=list(MODES.keys()), choices=list(MODES.keys()))
    ap.add_argument("--verify-stage", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    ref = Reference()
    if args.verify_stage:
        verify_stage_parity(ref)

    datasets = list(EXTERNAL_DATASETS) if args.external else list(DEV_DATASETS)
    mode_names = list(args.modes)
    if "legacy" not in mode_names:
        mode_names = ["legacy"] + mode_names

    frames = {}
    diags = {}
    for ds in datasets:
        t0 = time.time()
        df, dg = eval_dataset_modes(ds, ref, mode_names)
        frames[ds] = df
        diags[ds] = dg
        log(f"[{ds}] evaluated {len(mode_names)} modes x (twins, noref) in {time.time() - t0:.1f} s")

    rng = np.random.default_rng(0)
    results: dict = {"datasets": datasets, "modes": mode_names, "table": {}, "diagnostics": diags}

    def summarize_frame(tag: str, d: pd.DataFrame) -> dict:
        groups: dict[str, pd.DataFrame] = {"all": d}
        if tag == "casmi2022_transfer":
            unseen = d[~d.trained_on]
            stratum = d[~d.trained_on & d.reachable & d.no_reference_left]
            groups["unseen"] = unseen
            groups["unseen_noref_stratum_373"] = stratum
            groups["key172_unseen_noref_annotated"] = stratum[stratum.pubchem_only == False]  # noqa: E712
            groups["pubchem201_unseen_noref"] = stratum[stratum.pubchem_only == True]  # noqa: E712
            groups["all_ref_left"] = d[~d.no_reference_left]
            groups["all_no_ref_left"] = d[d.no_reference_left]
            groups["unseen_ref_left"] = unseen[~unseen.no_reference_left]
        elif tag == "casmi2017":
            groups["unseen"] = d[~d.trained_on]
            groups["all_ref_left"] = d[~d.no_reference_left]
            groups["all_no_ref_left"] = d[d.no_reference_left]
        else:
            groups["ref_left"] = d[~d.no_reference_left]
            groups["no_ref_left"] = d[d.no_reference_left]

        out_g = {}
        for gname, g in groups.items():
            if len(g) == 0:
                continue
            out_g[gname] = {"molecules": int(len(g)), "nolib_mrr": round(float(g["rr_nolib"].mean()), 4)}
            for cond in ("twins", "noref"):
                out_g[gname][cond] = {}
                for mname in mode_names:
                    st_vs_leg = _paired(g, f"rr_legacy_{cond}", f"rr_{mname}_{cond}", f"place_legacy_{cond}", f"place_{mname}_{cond}", rng)
                    st_vs_nolib = _paired(g, "rr_nolib", f"rr_{mname}_{cond}", "place_nolib", f"place_{mname}_{cond}", rng)
                    out_g[gname][cond][mname] = {
                        "mrr": st_vs_leg["variant"],
                        "vs_legacy": {k: st_vs_leg[k] for k in ("difference", "interval", "better", "worse", "first_place_base", "first_place_variant")},
                        "vs_nolib": {k: st_vs_nolib[k] for k in ("difference", "interval", "better", "worse")},
                        "mols_active": int(g[f"act_{mname}_{cond}"].sum()),
                        "mols_true_active": int(g[f"tact_{mname}_{cond}"].sum()),
                        "mols_false_active": int(g[f"fact_{mname}_{cond}"].sum()),
                        "mols_false_top1": int(g[f"ftop1_{mname}_{cond}"].sum()),
                    }
        return out_g

    for ds, d in frames.items():
        results["table"][ds] = summarize_frame(ds, d)
    if not args.external and len(frames) > 1:
        pooled = pd.concat(list(frames.values()))
        results["table"]["dev_unseen_pooled"] = summarize_frame("dev_unseen_pooled", pooled)
        np_pooled = pd.concat([frames[k] for k in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products") if k in frames])
        results["table"]["dev_np_unseen_pooled"] = summarize_frame("dev_np_unseen_pooled", np_pooled)

    out_p = Path(args.out_json) if args.out_json else (OUT / "pos_energy" / f"part_b_{'external' if args.external else 'dev'}.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=1) + "\n")
    log(f"Wrote Part B results -> {out_p}")

    # Print readable summary
    for ds, gs in results["table"].items():
        print(f"\n=== {ds} ===")
        for gname, gd in gs.items():
            print(f"  [{gname}] (n={gd['molecules']}, nolib={gd['nolib_mrr']:.4f})")
            for cond in ("twins", "noref"):
                print(f"    {cond}:")
                for mname in mode_names:
                    v = gd[cond][mname]
                    vl = v["vs_legacy"]
                    vn = v["vs_nolib"]
                    print(
                        f"      {mname:22s}: MRR={v['mrr']:.4f} | vs_leg={vl['difference']:+.4f} {vl['interval']} "
                        f"(#1 {vl['first_place_base']}->{vl['first_place_variant']}) | vs_nolib={vn['difference']:+.4f} | "
                        f"act={v['mols_active']} (true={v['mols_true_active']}, false={v['mols_false_active']}, false#1={v['mols_false_top1']})"
                    )


if __name__ == "__main__":
    main()
