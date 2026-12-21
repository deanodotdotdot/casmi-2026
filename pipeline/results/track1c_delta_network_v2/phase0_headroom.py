"""Phase 0 of Track 1C v2 (Deep Research Idea #26): the headroom of each v2 component, measured before any build.

Folds 0 to 4 only, v1's batches and links (modified cosine >= 0.50, >= 4 matched peaks, same polarity), the
`wave_d_s4_t1a` cube context in `noref`, `twins` and `nolib`, and v1 (`RECOMMENDED_CONFIG`) as the reference stack.
Labels are read only to count; they never choose an anchor or a link.

Components:
  (a) `lib_agree_or_conf` anchors: a library-promoted molecule whose promoted candidate is in its first 3 (library
      off) becomes an anchor on that candidate. The anchor's library view respects the mode: in `noref` and `twins`,
      the library value of a row whose key is the answer of ANOTHER molecule of the same batch is hidden (that answer's
      reference spectra are what the mode removes for that molecule). The query's own answer is already hidden by the
      cube's mode column.
  (b) conjugate links: a pair with 200 < |dm| <= 360 Da (beyond v1's window) whose mass difference matches one of the
      curated conjugate deltas (`batch_delta_net.CONJUGATE_DELTAS`) within 0.02 Da.
  (c) hop 2: molecules that pass the anchor gate only after v1's pass ("rescued at hop 1") and are linked to a query
      that did not vote for them in pass 1.
  (d) the union: queries (p1 <= 0.90 library off, the place-1 guard) with at least one NEW link from (a), (b) or (c);
      the ceiling is those whose answer is at places 2 to 25 under the v1 stack, the population at risk those whose
      answer is at place 1.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track1c_delta_network_v2/phase0_headroom.py
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_common as C  # noqa: E402

import numpy as np  # noqa: E402

from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402

V1 = BDN.RECOMMENDED_CONFIG
V1_WINDOW = float(V1.window_da)
WIDE_WINDOW = BDN.CONJUGATE_WINDOW_DA
TOL = float(V1.delta_tol_da)
MODES = ("noref", "twins", "nolib")


def _scope_and_conf(ctx, tot):
    """Per molecule: the scope rows (library-off order of the ORIGINAL scores, first `scope`), p1 and margin over them."""
    n_mol = len(ctx["mols"])
    perm, _ = S.order(ctx["mol_arr"], np.nan_to_num(ctx["tot"], nan=-1e9), ctx["frank"], None, 0.75)
    pm = ctx["mol_arr"][perm]
    st = np.searchsorted(pm, np.arange(n_mol))
    en = np.r_[st[1:], len(perm)]
    scope = [perm[int(st[m]) : min(int(en[m]), int(st[m]) + V1.scope)] for m in range(n_mol)]
    p1 = np.zeros(n_mol)
    margin = np.zeros(n_mol)
    top = np.full(n_mol, -1, dtype=np.int64)
    for m, rows in enumerate(scope):
        if len(rows) == 0:
            continue
        sc_all = np.nan_to_num(tot[rows], nan=-1e9)
        o = np.lexsort((rows, ctx["frank"][rows], -sc_all))  # score desc, formula_rank, row (score.order's keys)
        r_sorted = rows[o]
        sc = sc_all[o]
        margin[m] = float(sc[0] - sc[1]) if len(sc) > 1 else 10.0
        ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0))
        p1[m] = float(ex[0] / ex.sum())
        top[m] = int(r_sorted[0])
    return scope, p1, margin, top


def _promoted_top(ctx, lib):
    n_mol = len(ctx["mols"])
    out = np.full(n_mol, -1, dtype=np.int64)
    if lib is None:
        return out
    perm, prom = S.order(ctx["mol_arr"], np.nan_to_num(ctx["tot"], nan=-1e9), ctx["frank"], lib, ctx["lib_cut"])
    pm = ctx["mol_arr"][perm]
    st = np.searchsorted(pm, np.arange(n_mol))
    en = np.r_[st[1:], len(perm)]
    for m in range(n_mol):
        if en[m] > st[m]:
            r0 = int(perm[int(st[m])])
            if prom[r0]:
                out[m] = r0
    return out


def _mode_consistent_anchor_lib(ctx, b_ids):
    """Hide the library value of rows whose key is the answer of another molecule of the same batch (evaluation only)."""
    lib = ctx["lib_sim"]
    if lib is None:
        return None, 0
    keys = ctx["keys"]
    mol_arr = ctx["mol_arr"]
    ans_rows = np.flatnonzero(ctx["is_ans"])
    ans_keys_by_batch: dict[str, dict[str, set[int]]] = {}
    for r in ans_rows:
        m = int(mol_arr[r])
        ans_keys_by_batch.setdefault(b_ids[m], {}).setdefault(str(keys[r]), set()).add(m)
    out = lib.copy()
    n_hidden = 0
    for r in np.flatnonzero(np.isfinite(lib)):
        m = int(mol_arr[r])
        owners = ans_keys_by_batch.get(b_ids[m], {}).get(str(keys[r]))
        if owners and (owners - {m}):
            out[r] = np.nan
            n_hidden += 1
    return out, n_hidden


def _formula_vec(smi: str):
    return BDN.formula_vector(smi) if smi else None


def audit_dataset_mode(ds: str, mode: str, ctx: dict[str, Any], spectra, b_ids, pairs_v1, pairs_wide) -> dict[str, Any]:
    n_mol = len(ctx["mols"])
    is_dev = ctx["is_dev04"]
    by_b = C.batches(b_ids)

    # The reference stack: v1 on top of wave_d_s4_t1a in this mode.
    tot_v1, _ = C.run_cfg(ctx, spectra, b_ids, V1, pairs=pairs_v1)
    place_v1 = C.places(ctx, tot_v1)
    place_base = C.places(ctx, ctx["tot"])

    scope, p1, margin, top0 = _scope_and_conf(ctx, ctx["tot"])
    unprotected = p1 <= V1.query_max_p1
    gate0 = (p1 >= V1.anchor_min_p1) & (margin >= V1.anchor_min_margin) & (top0 >= 0)
    anc_v1_row = np.where(gate0, top0, -1)

    # (a) lib_agree_or_conf anchors, with the raw mode column and with the mode-consistent view.
    lib_masked, n_hidden = _mode_consistent_anchor_lib(ctx, b_ids)
    prom_raw = _promoted_top(ctx, ctx["lib_sim"])
    prom_msk = _promoted_top(ctx, lib_masked)

    def lib_agree_rows(prom):
        rows = anc_v1_row.copy()
        for m in range(n_mol):
            pr = int(prom[m])
            if pr >= 0 and pr in set(int(x) for x in scope[m][:3]):
                rows[m] = pr
        return rows

    anc_a_raw = lib_agree_rows(prom_raw)
    anc_a = lib_agree_rows(prom_msk)
    is_ans = ctx["is_ans"]

    def precision(rows, sel):
        idx = np.flatnonzero(sel & (rows >= 0) & is_dev)
        return int(len(idx)), int(sum(bool(is_ans[int(rows[m])]) for m in idx))

    new_a = (anc_a >= 0) & (anc_v1_row < 0)
    changed_a = (anc_a >= 0) & (anc_v1_row >= 0) & (anc_a != anc_v1_row)
    lost_a = (anc_a < 0) & (anc_v1_row >= 0)  # cannot happen (lib_agree falls back to the v1 gate); kept as a check
    a_stats = {
        "anchors_v1_nolib_conf": int(((anc_v1_row >= 0) & is_dev).sum()),
        "anchors_lib_agree_or_conf": int(((anc_a >= 0) & is_dev).sum()),
        "extra_anchors": int((new_a & is_dev).sum()),
        "changed_anchor_rows": int((changed_a & is_dev).sum()),
        "lost_anchors_check": int((lost_a & is_dev).sum()),
        "library_rows_hidden_by_mode_view": int(n_hidden),
        "extra_or_changed_without_mode_view": int((((anc_a_raw >= 0) & (anc_v1_row < 0)) | ((anc_a_raw >= 0) & (anc_v1_row >= 0) & (anc_a_raw != anc_v1_row)))[is_dev].sum()),
    }
    a_stats["v1_anchor_place1_precision"] = precision(anc_v1_row, anc_v1_row >= 0)
    a_stats["extra_anchor_place1_precision"] = precision(anc_a, new_a)
    a_stats["changed_anchor_place1_precision"] = precision(anc_a, changed_a)
    a_stats["changed_anchor_v1_row_place1_precision"] = precision(anc_v1_row, changed_a)

    # (c) pass-1 (v1) rescued anchors.
    _s1, p1_1, margin_1, top1 = _scope_and_conf(ctx, tot_v1)
    gate1 = (p1_1 >= V1.anchor_min_p1) & (margin_1 >= V1.anchor_min_margin) & (top1 >= 0)
    rescued = gate1 & (anc_v1_row < 0)
    c_stats = {
        "rescued_anchors": int((rescued & is_dev).sum()),
        "rescued_anchor_place1_precision": precision(top1, rescued),
    }

    # Links per batch.
    new_link ={"a": np.zeros(n_mol, bool), "b": np.zeros(n_mol, bool), "b_any_wide": np.zeros(n_mol, bool),
                "b_actionable": np.zeros(n_mol, bool), "b_answer_formula": np.zeros(n_mol, bool),
                "c": np.zeros(n_mol, bool), "c_only": np.zeros(n_mol, bool)}
    b_pairs = 0
    b_pairs_actionable = 0
    b_by_delta: dict[str, int] = {}
    any_v1_link = np.zeros(n_mol, bool)
    smiles = ctx["smiles"]
    ans_fvec: dict[int, set] = {}
    # answer formula vectors (label read: count only)
    ans_rows_all = np.flatnonzero(is_ans)
    for r in ans_rows_all:
        ans_fvec.setdefault(int(ctx["mol_arr"][r]), set()).add(_formula_vec(str(smiles[r])))

    for bl, idxs in by_b.items():
        if len(idxs) < 2:
            continue
        sim1, sh1 = pairs_v1[bl]
        simw, shw = pairs_wide[bl]
        loc = np.asarray(idxs)
        for ia, ma in enumerate(loc):
            ma = int(ma)
            # v1 contributors to `ma` (anchors linked to it, top n_relatives) -- used for the hop-2 self-vote exclusion.
            for ib, mb in enumerate(loc):
                mb = int(mb)
                if ib == ia:
                    continue
                s1 = float(sim1[ia, ib])
                linked_v1 = s1 >= V1.min_sim
                if linked_v1 and anc_v1_row[mb] >= 0:
                    any_v1_link[ma] = True
            if not unprotected[ma]:
                continue
            for ib, mb in enumerate(loc):
                mb = int(mb)
                if ib == ia:
                    continue
                s1 = float(sim1[ia, ib])
                linked_v1 = s1 >= V1.min_sim
                # (a)
                if linked_v1 and (new_a[mb] or changed_a[mb]):
                    new_link["a"][ma] = True
                # (b): beyond v1's window, matched to a conjugate delta, to a v1 or lib-agree anchor
                sw = float(simw[ia, ib])
                dm = float(shw[ia, ib])
                if (not linked_v1) and sw >= V1.min_sim and abs(dm) > V1_WINDOW and (anc_a[mb] >= 0 or anc_v1_row[mb] >= 0):
                    new_link["b_any_wide"][ma] = True
                    md = [d for d, mass in BDN.CONJUGATE_DELTA_MASSES.items() if abs(mass - dm) <= TOL]
                    if md:
                        b_pairs += int(bool(is_dev[ma]))
                        new_link["b"][ma] = True
                        for d in md:
                            nm = BDN.CONJUGATE_DELTA_NAMES.get(d) or BDN.CONJUGATE_DELTA_NAMES.get(tuple(-x for x in d))
                            sign = "+" if BDN.CONJUGATE_DELTA_MASSES[d] > 0 else "-"
                            if is_dev[ma]:
                                b_by_delta[sign + nm] = b_by_delta.get(sign + nm, 0) + 1
                        a_row = int(anc_a[mb] if anc_a[mb] >= 0 else anc_v1_row[mb])
                        bf = _formula_vec(str(smiles[a_row]))
                        if bf is not None:
                            targets = {tuple(bf[k] + d[k] for k in range(len(bf))) for d in md}
                            cand_f = {_formula_vec(str(smiles[r])) for r in scope[ma]}
                            if targets & cand_f:
                                new_link["b_actionable"][ma] = True
                                b_pairs_actionable += int(bool(is_dev[ma]))
                            if targets & ans_fvec.get(ma, set()):
                                new_link["b_answer_formula"][ma] = True
                # (c): hop 2 from a rescued anchor; the query must not have voted for it in pass 1
                if linked_v1 and rescued[mb]:
                    voted_for_b = anc_v1_row[ma] >= 0 and unprotected[mb]  # ma was an anchor linked to b
                    if not voted_for_b:
                        new_link["c"][ma] = True

    new_link["c_only"] = new_link["c"] & ~any_v1_link

    any_new = new_link["a"] | new_link["b"] | new_link["c"]
    out: dict[str, Any] = {"a": a_stats, "c": c_stats, "b": {"new_conjugate_pairs_dev04_queries": b_pairs,
                                                              "actionable_pairs_dev04_queries": b_pairs_actionable,
                                                              "pairs_by_delta": dict(sorted(b_by_delta.items()))}}
    per_mol = {
        "place_v1": place_v1, "place_base": place_base, "unprotected": unprotected,
        "any_new": any_new, **{f"link_{k}": v for k, v in new_link.items()},
    }
    return out, per_mol


def summarize(sel: np.ndarray, pm: dict[str, np.ndarray]) -> dict[str, Any]:
    pl = pm["place_v1"]
    unp = pm["unprotected"]

    def counts(link):
        s = sel & link
        return {
            "queries": int(s.sum()),
            "answer_places_2_to_25": int((s & (pl >= 2)).sum()),
            "answer_place_1": int((s & (pl == 1)).sum()),
            "answer_beyond_25": int((s & (pl == 0)).sum()),
        }

    return {
        "molecules": int(sel.sum()),
        "unprotected_queries": int((sel & unp).sum()),
        "unprotected_answer_places_2_to_25": int((sel & unp & (pl >= 2)).sum()),
        "a_lib_agree_anchor_links": counts(pm["link_a"]),
        "b_conjugate_links": counts(pm["link_b"]),
        "b_conjugate_links_actionable": counts(pm["link_b"] & pm["link_b_actionable"]),
        "b_conjugate_links_answer_formula_matches": counts(pm["link_b"] & pm["link_b_answer_formula"]),
        "b_any_wide_link_200_360": counts(pm["link_b_any_wide"]),
        "c_hop2_links": counts(pm["link_c"]),
        "c_reachable_only_at_hop2": counts(pm["link_c_only"]),
        "d_union": counts(pm["any_new"]),
        "d_ceiling": int((sel & pm["any_new"] & (pl >= 2)).sum()),
        "d_at_risk": int((sel & pm["any_new"] & (pl == 1)).sum()),
    }


def main() -> None:
    t0 = time.time()
    print("1. Capturing the wave_d_s4_t1a cube contexts...", flush=True)
    captured = C.capture_contexts(MODES)
    result: dict[str, Any] = {
        "what": "Phase 0 headroom audit of Track 1C v2 components on folds 0-4 (labels read only to count)",
        "reference_stack": "wave_d_s4_t1a (dev04 cube preset) + batch_delta_net v1 RECOMMENDED_CONFIG",
        "batches": "v1's: Enveda 1, TIMS Bench 1, Public NP by source_studies (23), GNPS 6 x <=400 (seed 0); "
                   "each batch also holds the dataset's external_check molecules as unlabelled members, as in v1's hook",
        "link": f"modcos >= {V1.min_sim}, >= {V1.min_matched} matched peaks, same polarity; v1 window {V1_WINDOW} Da, wide window {WIDE_WINDOW} Da",
        "conjugate_deltas": {BDN.CONJUGATE_DELTA_NAMES[d]: round(BDN.CONJUGATE_DELTA_MASSES[d], 4) for d in BDN.CONJUGATE_DELTA_NAMES},
        "delta_tol_da": TOL,
        "place1_guard_query_max_p1": V1.query_max_p1,
        "anchor_gate": {"min_p1": V1.anchor_min_p1, "min_margin": V1.anchor_min_margin},
        "modes": {},
    }
    spectra_by_ds, bids_by_ds, p1_by_ds, pw_by_ds = {}, {}, {}, {}
    print("2. Within-batch pairs (v1 window and wide window)...", flush=True)
    for ds in C.DEV_DATASETS:
        ctx = captured[(ds, "noref")]
        spectra_by_ds[ds] = C.spectra_for(ds, ctx["mols"])
        bids_by_ds[ds] = C.batch_ids(ds, ctx["mols"])
        by_b = C.batches(bids_by_ds[ds])
        p1_by_ds[ds] = C.pairs_for(spectra_by_ds[ds], by_b, window_da=V1_WINDOW)
        pw_by_ds[ds] = C.pairs_for(spectra_by_ds[ds], by_b, window_da=WIDE_WINDOW)
    print(f"   done in {time.time() - t0:.1f}s", flush=True)

    for mode in MODES:
        print(f"3. Mode {mode}...", flush=True)
        per_ds: dict[str, Any] = {}
        pm_by_ds: dict[str, dict[str, np.ndarray]] = {}
        for ds in C.DEV_DATASETS:
            ctx = captured[(ds, mode)]
            stats, pm = audit_dataset_mode(ds, mode, ctx, spectra_by_ds[ds], bids_by_ds[ds], p1_by_ds[ds], pw_by_ds[ds])
            pm_by_ds[ds] = pm
            per_ds[ds] = {"components": stats, "counts_dev04": summarize(ctx["is_dev04"], pm)}
        # slices np_0_4 and enveda_0_4
        np_sel = {ds: captured[(ds, mode)]["is_dev04"] if ds in C.NP_DATASETS else np.zeros(len(captured[(ds, mode)]["mols"]), bool)
                  for ds in C.DEV_DATASETS}

        def merged(sel_by_ds):
            keys = pm_by_ds[C.DEV_DATASETS[0]].keys()
            pm_all = {k: np.concatenate([pm_by_ds[ds][k] for ds in C.DEV_DATASETS]) for k in keys}
            sel = np.concatenate([sel_by_ds[ds] for ds in C.DEV_DATASETS])
            return summarize(sel, pm_all)

        env_sel = {ds: (captured[(ds, mode)]["is_dev04"] if ds == "enveda_natural_products" else np.zeros(len(captured[(ds, mode)]["mols"]), bool))
                   for ds in C.DEV_DATASETS}
        result["modes"][mode] = {"np_0_4": merged(np_sel), "enveda_0_4": merged(env_sel), "per_dataset": per_ds}
        nr = result["modes"][mode]["np_0_4"]
        print(f"   np_0_4: ceiling {nr['d_ceiling']}, at risk {nr['d_at_risk']} | a {nr['a_lib_agree_anchor_links']} | "
              f"b {nr['b_conjugate_links']} | c {nr['c_hop2_links']} | c_only {nr['c_reachable_only_at_hop2']}", flush=True)

    ceiling = result["modes"]["noref"]["np_0_4"]["d_ceiling"]
    result["early_stop_rule"] = "stop if the ceiling (d) on np_0_4 (noref) is under 15 molecules"
    result["np_0_4_noref_ceiling"] = ceiling
    result["early_stop"] = bool(ceiling < 15)
    result["elapsed_seconds"] = round(time.time() - t0, 1)
    out = C.OUT_DIR / "phase0_headroom.json"
    out.write_text(json.dumps(result, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n", encoding="utf-8")
    print(f"Saved {out} ({result['elapsed_seconds']}s); np_0_4 noref ceiling = {ceiling}; early stop = {result['early_stop']}")


if __name__ == "__main__":
    main()
