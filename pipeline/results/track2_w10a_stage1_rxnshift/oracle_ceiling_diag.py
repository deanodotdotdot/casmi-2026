"""Fast 0-CU Oracle Ceiling & Stage-1 Pre-Filter Diagnostic for Idea #62 (`parent_rxn_shift`).

Measures on `np_0_4` (`enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`,
dev04 folds 0-4, Condition B, noref, strict `hide` + `del_map` + `#51a` e180-parent exclusion):
1. Exact raw Stage-1 pools (`v1_raw`, `v2_raw`) and how many true answers sit in `v1_raw` / `v2_raw`
   that are NOT already captured by the shipped `10/6/10` (`wide_gen_v1.json`) union!
2. Whether `parent_rxn_shift` (query vs parent MS2 fragment overlap at `0 Da` + exact `+Δm_rxn`,
   neutral-loss overlap, `parent_modcos`) can even reach the `+15 hits` (`+1.5 pp`) kill gate
   under an ORACLE upper bound on `vnp1` + `vnp2`!
3. Also checks `regio_swap` seed reference-spectrum coverage (how many regio seeds even have a
   measured non-`e180` reference spectrum `S_ref(P)`).

STRICT CASMI LOCK: zero CASMI reads, zero GPU allocation, zero writes to `/home/dean/mass-spec/build/`.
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

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import frozen_baselines as FB  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.formula_to_isomer import regio_gen as RG  # noqa: E402
from pipeline.formula_to_isomer import virtual_np_grounded as VNG  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.isomer_rank import deep_reach_wide as DRW  # noqa: E402
from pipeline.isomer_rank import virtual_np_stage as VNS  # noqa: E402
from pipeline.isomer_rank.library_match import read_hide  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    t0 = time.time()
    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(NP_DATASETS, base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", NP_DATASETS, ("noref",))

    # Load #51a e180-only keys
    e180_path = INPUTS / "isomer_rank" / "e180_only_keys.npy"
    e180_keys = frozenset(str(x) for x in np.load(e180_path, allow_pickle=False).tolist())
    log(f"Loaded {len(e180_keys):,} e180-only keys for #51a parent exclusion.")

    # Load reference (with MetaSci overlay if supported by Reference)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    pidx_keys_non_e180 = set(pidx.keys) - set(e180_keys)
    log(f"Loaded Reference ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,})")

    score_cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    summary: dict[str, Any] = {"per_dataset": {}, "np_0_4": {}}

    tot = {
        "n": 0,
        "base_10_6_10_union": 0,
        "base_10_6_10_v1": 0,
        "base_10_6_10_v2": 0,
        "base_10_6_10_rg": 0,
        "raw_v1_mc50": 0,
        "raw_v2_mc55": 0,
        "raw_v1_mc45": 0,
        "raw_v2_mc45": 0,
        "oracle_add_v1_v2_mc50_55": 0,
        "oracle_add_v1_v2_mc45_45": 0,
        "oracle_add_v1_only_mc50": 0,
        "oracle_add_v2_only_mc55": 0,
        "oracle_add_v1_v2_diff_parent_mc50_55": 0,
        "oracle_add_v1_v2_same_parent_mc50_55": 0,
        "raw_v1_pairs_mc50": 0,
        "raw_v2_pairs_mc55": 0,
        "regio_seeds_total": 0,
        "regio_seeds_in_ref_non_e180": 0,
    }

    for ds in NP_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = [m for m in known["mols"] if truth.get(m)]
        del_map = {m: set(truth[m]) for m in mols}

        # Load existing 10/6/10 wide_gen_v1.json (Condition B, noref)
        wg = json.loads((score_cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text())["mB"]

        # Check regio seed coverage in ref
        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}
        n_seeds = 0
        n_seeds_ref = 0
        for mid in mols:
            df_m = by_mid.get(mid)
            if df_m is None or df_m.empty:
                continue
            df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])].head(5)
            for k in df_b["key"].astype(str).tolist():
                n_seeds += 1
                if k in pidx_keys_non_e180:
                    n_seeds_ref += 1

        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)

        # Exclude both del_map[m] and e180_keys (#51a)
        excl_by_mol = {m: del_map[m] | e180_keys for m in mols}

        p1B, _ = VNG.find_grounded_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_by_mol,
            max_parents_per_mol=12, min_modcos=0.45,
        )
        v1_raw, _ = VNG.generate_grounded_virtual_candidates(
            p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=4,
        )
        p2B, _ = DRW.find_grounded_2step_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_by_mol,
            max_parents_per_mol=8, min_modcos=0.45,
        )
        v2_raw, _ = DRW.generate_raw_2step_candidates(
            p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=20, processes=4,
        )

        # Resolve exact keys ONLY for v1_raw and v2_raw (fast!)
        key_pairs = []
        for src_map in (v1_raw, v2_raw):
            for m in mols:
                for r in src_map.get(m, ()):
                    key_pairs.append((str(r["smiles"]), int(r["formula_key"])))
        exact_key = RG.resolve_exact_keys(list(dict.fromkeys(key_pairs)), workers=4)

        ds_stat = {k: 0 for k in tot}
        ds_stat["n"] = len(mols)
        ds_stat["regio_seeds_total"] = n_seeds
        ds_stat["regio_seeds_in_ref_non_e180"] = n_seeds_ref

        for m in mols:
            tk = del_map[m]
            w_rows = wg.get(m, ())
            # Filter out any e180-parent rows from baseline for fair #51a comparison?
            # Wait: report exact baseline 10/6/10 from wide_gen_v1.json (and check e180 parents too)
            w_u = {str(r["key"]) for r in w_rows}
            w_v1 = {str(r["key"]) for r in w_rows if r.get("has_vnp1")}
            w_v2 = {str(r["key"]) for r in w_rows if r.get("has_vnp2")}
            w_rg = {str(r["key"]) for r in w_rows if r.get("has_regio")}
            w_parents = {str(r.get("best_parent_key", "")) for r in w_rows if r.get("best_parent_key")}

            if w_u & tk:
                ds_stat["base_10_6_10_union"] += 1
            if w_v1 & tk:
                ds_stat["base_10_6_10_v1"] += 1
            if w_v2 & tk:
                ds_stat["base_10_6_10_v2"] += 1
            if w_rg & tk:
                ds_stat["base_10_6_10_rg"] += 1

            r1_50 = [r for r in v1_raw.get(m, ()) if float(r.get("parent_modcos", 0.0)) >= 0.50]
            r2_55 = [r for r in v2_raw.get(m, ()) if float(r.get("parent_modcos", 0.0)) >= 0.55]
            r1_45 = list(v1_raw.get(m, ()))
            r2_45 = list(v2_raw.get(m, ()))

            ds_stat["raw_v1_pairs_mc50"] += len(r1_50)
            ds_stat["raw_v2_pairs_mc55"] += len(r2_55)

            def _keys_and_parents(rows):
                ks = set()
                hit_parents = set()
                for r in rows:
                    ck = exact_key.get((str(r["smiles"]), int(r["formula_key"]))) or str(r["key"])
                    ks.add(ck)
                    if ck in tk:
                        hit_parents.add(str(r.get("best_parent_key", "")))
                return ks, hit_parents

            k1_50, hp1_50 = _keys_and_parents(r1_50)
            k2_55, hp2_55 = _keys_and_parents(r2_55)
            k1_45, _ = _keys_and_parents(r1_45)
            k2_45, _ = _keys_and_parents(r2_45)

            if k1_50 & tk:
                ds_stat["raw_v1_mc50"] += 1
            if k2_55 & tk:
                ds_stat["raw_v2_mc55"] += 1
            if k1_45 & tk:
                ds_stat["raw_v1_mc45"] += 1
            if k2_45 & tk:
                ds_stat["raw_v2_mc45"] += 1

            # Oracle headroom OVER base_10_6_10_union!
            if not (w_u & tk):
                hit_50_55 = bool((k1_50 | k2_55) & tk)
                if k1_50 & tk:
                    ds_stat["oracle_add_v1_only_mc50"] += 1
                if k2_55 & tk:
                    ds_stat["oracle_add_v2_only_mc55"] += 1
                if hit_50_55:
                    ds_stat["oracle_add_v1_v2_mc50_55"] += 1
                    hp = hp1_50 | hp2_55
                    if hp & w_parents:
                        ds_stat["oracle_add_v1_v2_same_parent_mc50_55"] += 1
                    else:
                        ds_stat["oracle_add_v1_v2_diff_parent_mc50_55"] += 1
                if (k1_45 | k2_45) & tk:
                    ds_stat["oracle_add_v1_v2_mc45_45"] += 1

        summary["per_dataset"][ds] = ds_stat
        for k in tot:
            tot[k] += ds_stat[k]
        log(
            f"[{ds}] N={ds_stat['n']} | base10/6/10={ds_stat['base_10_6_10_union']} "
            f"(v1={ds_stat['base_10_6_10_v1']}, v2={ds_stat['base_10_6_10_v2']}, rg={ds_stat['base_10_6_10_rg']}) | "
            f"raw(v1_50={ds_stat['raw_v1_mc50']}, v2_55={ds_stat['raw_v2_mc55']}) | "
            f"ORACLE_ADD(50/55)=+{ds_stat['oracle_add_v1_v2_mc50_55']} "
            f"(diffP={ds_stat['oracle_add_v1_v2_diff_parent_mc50_55']}, sameP={ds_stat['oracle_add_v1_v2_same_parent_mc50_55']}), "
            f"ORACLE_ADD(45/45)=+{ds_stat['oracle_add_v1_v2_mc45_45']}"
        )

    summary["np_0_4"] = tot
    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    log(
        f"\n[NP_0_4 TOTAL] N={tot['n']} | base10/6/10={tot['base_10_6_10_union']} ({100*tot['base_10_6_10_union']/tot['n']:.2f}%) | "
        f"ORACLE_ADD(v1_50|v2_55)=+{tot['oracle_add_v1_v2_mc50_55']} (+{100*tot['oracle_add_v1_v2_mc50_55']/tot['n']:.2f} pp) "
        f"[diffP={tot['oracle_add_v1_v2_diff_parent_mc50_55']}, sameP={tot['oracle_add_v1_v2_same_parent_mc50_55']}] | "
        f"ORACLE_ADD(v1_45|v2_45)=+{tot['oracle_add_v1_v2_mc45_45']} (+{100*tot['oracle_add_v1_v2_mc45_45']/tot['n']:.2f} pp) | "
        f"regio_seeds_in_ref={tot['regio_seeds_in_ref_non_e180']}/{tot['regio_seeds_total']}"
    )
    out_p = ROOT / "pipeline" / "results" / "track2_w10a_stage1_rxnshift" / "oracle_ceiling_diag.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {summary['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
