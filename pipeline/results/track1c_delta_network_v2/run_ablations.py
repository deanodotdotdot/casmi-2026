"""Track 1C v2 ablations against v1, 5-fold out-of-fold choice on `np_0_4`, and the runtime on a batch of 400.

Folds 0 to 4 of the dev04 cube only, `wave_d_s4_t1a` preset contexts (the cube holds no `wave_d_s4_t1a_v2` preset),
v1's batches. Every number is a paired difference per molecule against the same stack with v1
(`RECOMMENDED_CONFIG`); the difference against the stack with no batch term is given for context. Labels are read
only to score. No CASMI file is read.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network_v2/run_ablations.py
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402

V1 = BDN.RECOMMENDED_CONFIG
REPORT_SLICES = ("np_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "dev_pubchem_only", "dev_0_4")

# Every configuration tried (the record lists them all). Fixed, physically motivated values; no grid.
CONFIGS: dict[str, BDN.DeltaNetConfig] = {
    "v1": V1,
    "A_lib_agree_or_conf": replace(V1, anchor_mode="lib_agree_or_conf"),
    "A_conf_or_lib_agree": replace(V1, anchor_mode="conf_or_lib_agree"),
    "B_conjugates": replace(V1, conjugate_deltas=True),
    "C_hop2_a050": replace(V1, hop2=True, hop2_alpha=0.5),
    "BC": replace(V1, conjugate_deltas=True, hop2=True, hop2_alpha=0.5),
    "ABC_lib_agree_or_conf": replace(V1, anchor_mode="lib_agree_or_conf", conjugate_deltas=True, hop2=True, hop2_alpha=0.5),
    "ABC_conf_or_lib_agree": replace(V1, anchor_mode="conf_or_lib_agree", conjugate_deltas=True, hop2=True, hop2_alpha=0.5),
}
# Audit only (leaky): library anchors without the mode-consistent view.
AUDIT_CONFIGS = {"A_lib_agree_or_conf_RAW_VIEW": CONFIGS["A_lib_agree_or_conf"]}


def evaluate_all(captured, spectra, bids, pairs, wide) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Per configuration and mode: the RR per molecule (all datasets, DEV_DATASETS order) and the method's counts."""
    rr: dict[str, dict[str, np.ndarray]] = {}
    info: dict[str, Any] = {}
    allc = {**CONFIGS, **AUDIT_CONFIGS}
    for name, cfg in allc.items():
        rr[name] = {}
        info[name] = {}
        for mode in C.MODES:
            parts = []
            agg: dict[str, Any] = {}
            secs = 0.0
            for ds in C.DEV_DATASETS:
                ctx = captured[(ds, mode)]
                anchor_lib = "ctx"
                n_hidden = 0
                if cfg.anchor_mode in BDN.LIBRARY_ANCHOR_MODES and ctx["lib_sim"] is not None and not name.endswith("RAW_VIEW"):
                    anchor_lib, n_hidden = BDN.evaluation_anchor_library_view(
                        ctx["lib_sim"], ctx["mol_arr"], ctx["keys"], ctx["is_ans"], bids[ds])
                t0 = time.time()
                tot_new, st = C.run_cfg(ctx, spectra[ds], bids[ds], cfg, pairs=pairs[ds],
                                        wide_pairs=wide[ds] if cfg.conjugate_deltas else None, anchor_lib_sim=anchor_lib)
                secs += time.time() - t0
                parts.append(C.rr_from_places(C.places(ctx, tot_new)))
                for k, v in st.items():
                    if isinstance(v, (int, float)) and k != "seconds":
                        agg[k] = agg.get(k, 0) + v
                agg["library_rows_hidden_by_mode_view"] = agg.get("library_rows_hidden_by_mode_view", 0) + n_hidden
            rr[name][mode] = np.concatenate(parts)
            agg["seconds"] = round(secs, 2)
            info[name][mode] = agg
            print(f"  {name:32s} {mode:6s} {agg}", flush=True)
    return rr, info


def describe(diff: np.ndarray) -> dict[str, Any]:
    lo, hi = C.paired_ci(diff)
    return {"n": int(len(diff)), "diff": round(float(diff.mean()), 5) if len(diff) else 0.0, "ci95": [round(lo, 5), round(hi, 5)],
            "better": int((diff > 1e-12).sum()), "worse": int((diff < -1e-12).sum())}


def oof_choice(rr, base_v1, folds, np_mask, names) -> dict[str, Any]:
    """5-fold OOF on np_0_4 (noref), as v1: per held-out fold, choose the configuration with the best mean RR on the
    other four folds (ties keep the earlier name, v1 first), and read it on the held-out fold."""
    oof = base_v1["noref"].copy()
    choices = {}
    for f in ("0", "1", "2", "3", "4"):
        tr = np_mask & (folds != f)
        va = np_mask & (folds == f)
        best, best_val = names[0], -1e9
        for nm in names:
            v = float(rr[nm]["noref"][tr].mean())
            if v > best_val + 1e-12:
                best, best_val = nm, v
        oof[va] = rr[best]["noref"][va]
        choices[f] = {"chosen": best, "train_diff_vs_v1": round(float((rr[best]["noref"][tr] - base_v1["noref"][tr]).mean()), 5),
                      "heldout_diff_vs_v1": round(float((rr[best]["noref"][va] - base_v1["noref"][va]).mean()), 5)}
    d = oof[np_mask] - base_v1["noref"][np_mask]
    return {"candidates": names, "folds": choices, "oof_np_0_4_noref_vs_v1": describe(d)}


def bench_400(cfg: BDN.DeltaNetConfig, captured, spectra, bids) -> dict[str, Any]:
    """Cold single-thread time on one batch of 400 molecules (the first 400 of Public natural products, as v1)."""
    ds = "public_natural_products"
    ctx = captured[(ds, "noref")]
    n = 400
    keep = np.isin(ctx["mol_arr"], np.arange(n))
    for fn in (BDN.morgan_fp, BDN.formula_vector, BDN.murcko_scaffold, BDN.smirks_product_keys):
        fn.cache_clear()
    t0 = time.time()
    _t, st = BDN.apply_batch_delta_network(
        mol_arr=ctx["mol_arr"][keep], n_mol=n, mol_ids=ctx["mols"][:n], tot=ctx["tot"][keep], frank=ctx["frank"][keep],
        keys=ctx["keys"][keep], smiles=ctx["smiles"][keep], formula_key=ctx["formula_key"][keep],
        spectra=spectra[ds][:n], lib_sim=ctx["lib_sim"][keep],
        lib_cut=ctx["lib_cut"][keep] if isinstance(ctx["lib_cut"], np.ndarray) else ctx["lib_cut"],
        batch_ids=None, config=cfg,
    )
    return {"n_molecules": n, "cold_seconds_single_thread": round(time.time() - t0, 2), "stats": st}


def main() -> None:
    t0 = time.time()
    print("1. Contexts...", flush=True)
    captured = C.capture_contexts(C.MODES)
    spectra, bids, pairs, wide = {}, {}, {}, {}
    for ds in C.DEV_DATASETS:
        ctx = captured[(ds, "noref")]
        spectra[ds] = C.spectra_for(ds, ctx["mols"])
        bids[ds] = C.batch_ids(ds, ctx["mols"])
        by_b = C.batches(bids[ds])
        pairs[ds] = C.pairs_for(spectra[ds], by_b, window_da=V1.window_da)
        wide[ds] = C.pairs_for(spectra[ds], by_b, window_da=BDN.CONJUGATE_WINDOW_DA)

    mol_df = pd.concat([captured[(ds, "noref")]["molecules"] for ds in C.DEV_DATASETS], ignore_index=True)
    masks = J.build_slice_masks(mol_df, tier="dev04")
    folds = mol_df["fold"].astype(str).to_numpy()
    base = {mode: np.concatenate([C.rr_from_places(C.places(captured[(ds, mode)], captured[(ds, mode)]["tot"]))
                                  for ds in C.DEV_DATASETS]) for mode in C.MODES}

    print("2. Configurations...", flush=True)
    rr, info = evaluate_all(captured, spectra, bids, pairs, wide)
    v1rr = rr["v1"]

    table: dict[str, Any] = {}
    for name in rr:
        table[name] = {}
        for mode in C.MODES:
            table[name][mode] = {
                "vs_v1": {s: describe(rr[name][mode][masks[s]] - v1rr[mode][masks[s]]) for s in REPORT_SLICES},
                "vs_no_batch_term": {s: describe(rr[name][mode][masks[s]] - base[mode][masks[s]]) for s in REPORT_SLICES},
            }
        nr = table[name]["noref"]["vs_v1"]
        print(f"{name:32s} noref vs v1: np04 {nr['np_0_4']['diff']:+.4f} {nr['np_0_4']['ci95']} (+{nr['np_0_4']['better']}/-{nr['np_0_4']['worse']}) "
              f"env {nr['enveda_0_4']['diff']:+.4f} (+{nr['enveda_0_4']['better']}/-{nr['enveda_0_4']['worse']}) "
              f"tims {nr['timsbench']['diff']:+.4f} cho {nr['np_cho']['diff']:+.4f} pc {nr['dev_pubchem_only']['diff']:+.4f} "
              f"| twins np04 {table[name]['twins']['vs_v1']['np_0_4']['diff']:+.4f} env {table[name]['twins']['vs_v1']['enveda_0_4']['diff']:+.4f}",
              flush=True)

    # Hop 2 alone: molecules whose outcome changes only because of the second pass.
    hop2_only = {}
    for a, b in (("C_hop2_a050", "v1"), ("BC", "B_conjugates")):
        hop2_only[f"{a}_vs_{b}"] = {mode: {s: describe(rr[a][mode][masks[s]] - rr[b][mode][masks[s]]) for s in ("np_0_4", "enveda_0_4", "dev_0_4")}
                                    for mode in C.MODES}

    print("3. 5-fold OOF on np_0_4 (noref)...", flush=True)
    oof = {
        "v1_or_each_component": oof_choice(rr, v1rr, folds, masks["np_0_4"],
                                           ["v1", "A_lib_agree_or_conf", "A_conf_or_lib_agree", "B_conjugates", "C_hop2_a050"]),
        "v1_or_any_tried": oof_choice(rr, v1rr, folds, masks["np_0_4"], list(CONFIGS)),
    }
    for k, v in oof.items():
        print(f"  OOF {k}: {v['oof_np_0_4_noref_vs_v1']} choices={[c['chosen'] for c in v['folds'].values()]}", flush=True)

    print("4. Runtime on 400 molecules...", flush=True)
    bench = {nm: bench_400(CONFIGS[nm], captured, spectra, bids) for nm in ("v1", "B_conjugates", "C_hop2_a050", "BC", "ABC_conf_or_lib_agree")}
    for nm, b in bench.items():
        print(f"  {nm}: {b['cold_seconds_single_thread']} s", flush=True)

    payload = {
        "what": "Track 1C v2 ablations vs v1 on folds 0-4 (dev04 cube, wave_d_s4_t1a preset contexts, v1 batches)",
        "configs": {nm: {k: v for k, v in cfg.__dict__.items()} for nm, cfg in {**CONFIGS, **AUDIT_CONFIGS}.items()},
        "conjugate_deltas": {BDN.CONJUGATE_DELTA_NAMES[d]: round(BDN.CONJUGATE_DELTA_MASSES[d], 4) for d in BDN.CONJUGATE_DELTA_NAMES},
        "method_counts": info,
        "table": table,
        "hop2_only": hop2_only,
        "oof": oof,
        "runtime_400": bench,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out = C.OUT_DIR / "ablations_and_oof.json"
    out.write_text(json.dumps(payload, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n", encoding="utf-8")
    print(f"Saved {out} in {payload['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
