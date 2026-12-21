"""Why conjugate links (b) and hop 2 (c) move no answer on the natural-product folds: per molecule of folds 0-4
whose first-25 order changes, or that has a conjugate link, the answer's place under v1 and under each component.

Labels are read only to report places. Writes `diagnose_b_c.json`.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network_v2/diagnose_b_c.py
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as C  # noqa: E402

import numpy as np  # noqa: E402

from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402

V1 = BDN.RECOMMENDED_CONFIG
CFG = {"B_conjugates": replace(V1, conjugate_deltas=True), "C_hop2_a050": replace(V1, hop2=True, hop2_alpha=0.5)}


def top_keys(ctx, tot, k=25):
    n_mol = len(ctx["mols"])
    perm, _ = S.order(ctx["mol_arr"], np.nan_to_num(tot, nan=-1e9), ctx["frank"], ctx["lib_sim"], ctx["lib_cut"])
    pm = ctx["mol_arr"][perm]
    st = np.searchsorted(pm, np.arange(n_mol))
    en = np.r_[st[1:], len(perm)]
    return [tuple(ctx["keys"][perm[int(st[m]) : min(int(en[m]), int(st[m]) + k)]]) for m in range(n_mol)]


def main() -> None:
    captured = C.capture_contexts(("noref",))
    out = {}
    for ds in C.DEV_DATASETS:
        ctx = captured[(ds, "noref")]
        spectra = C.spectra_for(ds, ctx["mols"])
        bids = C.batch_ids(ds, ctx["mols"])
        by_b = C.batches(bids)
        pairs = C.pairs_for(spectra, by_b, window_da=V1.window_da)
        wide = C.pairs_for(spectra, by_b, window_da=BDN.CONJUGATE_WINDOW_DA)
        t_v1, _ = C.run_cfg(ctx, spectra, bids, V1, pairs=pairs)
        pl_v1 = C.places(ctx, t_v1)
        tk_v1 = top_keys(ctx, t_v1)
        ds_out = {}
        for name, cfg in CFG.items():
            t_c, st = C.run_cfg(ctx, spectra, bids, cfg, pairs=pairs, wide_pairs=wide if cfg.conjugate_deltas else None)
            pl_c = C.places(ctx, t_c)
            tk_c = top_keys(ctx, t_c)
            score_changed = np.zeros(len(ctx["mols"]), bool)
            np.logical_or.at(score_changed, ctx["mol_arr"], t_c != t_v1)
            order_changed = np.array([a != b for a, b in zip(tk_v1, tk_c)])
            rows = []
            for m in np.flatnonzero(score_changed & ctx["is_dev04"]):
                rows.append({"molecule_id": ctx["mols"][m], "place_v1": int(pl_v1[m]), "place_variant": int(pl_c[m]),
                             "first25_order_changed": bool(order_changed[m])})
            ds_out[name] = {
                "dev04_molecules_with_changed_scores": int((score_changed & ctx["is_dev04"]).sum()),
                "dev04_molecules_with_changed_first25": int((order_changed & ctx["is_dev04"]).sum()),
                "dev04_answer_place_changed": int(((pl_c != pl_v1) & ctx["is_dev04"]).sum()),
                "method_counts": {k: v for k, v in st.items() if k != "seconds"},
                "molecules": rows[:200],
            }
            print(ds, name, {k: v for k, v in ds_out[name].items() if k not in ("molecules", "method_counts")}, flush=True)
        out[ds] = ds_out
    (C.OUT_DIR / "diagnose_b_c.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
