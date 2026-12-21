"""Mandatory fast PG-04 kill-gate evaluator (`0 CU` / `< 2 min`) BEFORE full `dev04` re-simulation.

Compares `base_ckpt` (`s3_arm3_v2.pt`) vs `v3_ckpt` (`best.pt`) strictly on:
  1. `PG-04` `library` CHO close-isomer pairs (`Tanimoto >= 0.5`, `0` dev04 touches, `0` CASMI reads):
     computes `sim_wins` (whether simulated spectrum picks the right close isomer) and `sim_isomer_cos`.
  2. Internal fragment-representation collision hook (`_inten_forward(..., return_internals=True)`):
     measures `token_in`, `post_decoder`, and `hidden` median cosine on active (`>= 0.5%` base peak)
     different-subgraph same-formula fragment pairs across close isomers.
  3. Internal held-out `val_timstof_cos` on `pack_dir/val_spectra.parquet` (`timsTOF` rows, including
     non-`e180` real `metasci`/`timsbench_iimn` timsTOF).

Kill-Gate Criteria (ALL must pass to proceed to paired `dev04` re-simulation):
  - `hidden` active different-subgraph median cosine `< 0.91` (down from `~0.9598` baseline)
  - `library` CHO `sim_wins` improves by `>= +0.025` over `base_ckpt` (`~0.6809`)
  - `val_timstof_cos` does NOT regress (`v3 - base >= -0.005`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
if len(_HERE.parents) > 3 and (_HERE.parents[3] / "pipeline").is_dir():
    ROOT = _HERE.parents[3]
else:
    ROOT = _HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem

from pipeline.glacier.timstof import (
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    simulable_smiles,
    to_device,
)
from pipeline.results.pregate_pg04_glacier_audit.audit_glacier_enum_vs_pool import (
    BELOW,
    FLOOR,
    TOL_DA_LEGACY,
    compare,
    prep,
    spectra_library,
    tanimoto_batch,
    win,
)
from pipeline.results.track3_w13c_glacier_v3.train_glacier_v3 import (
    bin_predicted_spectra,
    bin_target_spectra,
    sqrt_cosine_sim,
)

GATE_HIDDEN_COS_MAX = 0.91
GATE_SIM_WINS_DELTA_MIN = 0.025
GATE_VAL_TIMSTOF_MIN_DELTA = -0.005


def _cos(u: np.ndarray, v: np.ndarray) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def build_library_cho_close_pairs(
    *,
    max_pairs: int = 626,
    min_tanimoto: float = 0.50,
    seed: int = 0,
) -> pd.DataFrame:
    """Build leak-free `[M+H]+` library CHO close-isomer pairs (`0` dev04 touches, `0` CASMI reads)."""
    rng = np.random.default_rng(seed)
    lib = spectra_library("[M+H]+")
    if len(lib) == 0:
        return pd.DataFrame()
    # One representative spectrum per (molecule, instrument, energy)
    rep = lib.drop_duplicates(["key", "instrument", "energy"]).copy()
    rows_out: list[dict[str, Any]] = []
    for (form, inst, eng), g in rep.groupby(["formula", "instrument", "energy"], sort=False):
        if len(g) < 2:
            continue
        recs = list(g.itertuples(index=False))
        cand_pairs = []
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if recs[i].key != recs[j].key:
                    cand_pairs.append((recs[i], recs[j]))
        if not cand_pairs:
            continue
        tans = tanimoto_batch([(a.smiles, b.smiles) for a, b in cand_pairs])
        for (a, b), t in zip(cand_pairs, tans):
            if np.isfinite(t) and t >= min_tanimoto:
                rows_out.append({
                    "formula": str(form),
                    "instrument": str(inst),
                    "energy": float(eng),
                    "tanimoto": float(t),
                    "ik14_a": str(a.key).split("-")[0],
                    "ik14_b": str(b.key).split("-")[0],
                    "smiles_a": str(a.smiles),
                    "smiles_b": str(b.smiles),
                    "precursor_mz": float(a.precursor_mz),
                    "mz_a": a.mz,
                    "it_a": a.it,
                    "mz_b": b.mz,
                    "it_b": b.it,
                })
    df = pd.DataFrame(rows_out)
    if len(df) > max_pairs:
        idx = rng.choice(len(df), size=max_pairs, replace=False)
        df = df.iloc[np.sort(idx)].reset_index(drop=True)
    return df


@torch.no_grad()
def _extract_internals_for_item(
    net: TrainableGLACIER,
    smiles: str,
    inst: str,
    energy: float,
    device: str | torch.device,
) -> dict[str, Any] | None:
    canon = simulable_smiles(smiles, adduct="[M+H]+")
    if canon is None:
        return None
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return None
    feat = features_of(canon)
    cpu_batch = prepare([feat], [float(energy)], ["[M+H]+"], [inst], net.inten_instruments)
    batch = to_device(cpu_batch, device)
    prop = net.proposals(batch)
    if net.own_encoder:
        root_tokens, nodes = net._embed(batch, net.inten_root_module, append_is_timstof=True)
    else:
        root_tokens, nodes = prop["root_tokens"], prop["nodes"]
    res = net._inten_forward(
        root_tokens,
        nodes,
        prop["fragments"],
        prop["counts"],
        batch["root_form_vecs"],
        batch["atom_form_vecs"],
        batch["num_atoms"],
        batch["atom_hs"],
        batch["total_hs"],
        batch["adj_matrices"],
        batch["adduct_mass_shifts"],
        batch["masses"],
        collision_engs=batch["collision_engs"],
        bond_feats=batch["graphormer"]["attn_edge_type"] if net.inten_broken_bond_feats else None,
        inten_instruments=batch.get("inten_instruments"),
        adducts=batch.get("adducts"),
        return_internals=True,
    )
    n_frags = int(prop["counts"][0].item())
    if n_frags == 0:
        return None
    sim_mz, sim_it = merged(net, res["masses"][0], res["inten"][0], n_frags)

    frag_max = res["inten_per_frag"][0, :n_frags].max(dim=-1).values.cpu().numpy()
    bp = float(frag_max.max()) if len(frag_max) else 1.0
    frag_rel = frag_max / (bp if bp > 0.0 else 1.0)

    frag_masks_np = prop["fragments"].cpu().numpy()
    form_vecs_np = res["fragment_form_vecs"][0, :n_frags].cpu().numpy().astype(np.int64)
    frag_keys = [tuple(int(v) for v in form_vecs_np[fi].tolist()) for fi in range(n_frags)]
    frag_sub_smis: list[str] = []
    n_at = mol.GetNumAtoms()
    for fi in range(n_frags):
        atom_idxs = [int(a) for a in np.where(frag_masks_np[fi])[0] if a < n_at]
        try:
            sub = Chem.MolFragmentToSmiles(mol, atomsToUse=atom_idxs, canonical=True) if atom_idxs else ""
        except Exception:
            sub = ""
        frag_sub_smis.append(sub)

    return {
        "sim_mz": sim_mz,
        "sim_it": sim_it,
        "token_in": res["token_in"][0, :n_frags].cpu().numpy().astype(np.float32),
        "post_decoder": res["post_decoder"][0, :n_frags].cpu().numpy().astype(np.float32),
        "hidden": res["hidden"][0, :n_frags].cpu().numpy().astype(np.float32),
        "frag_keys": frag_keys,
        "frag_sub_smis": frag_sub_smis,
        "frag_rel": frag_rel.astype(np.float32),
    }


def evaluate_model_on_pairs(
    net: TrainableGLACIER,
    pairs_df: pd.DataFrame,
    *,
    device: str | torch.device = "cpu",
    max_hook_pairs: int = 100,
) -> dict[str, Any]:
    """Evaluate `sim_wins`, `sim_isomer_cos`, and internal different-subgraph active cosines."""
    net.eval()
    cache: dict[tuple[str, str, float], dict[str, Any] | None] = {}
    wins: list[float] = []
    sim_iso_cos: list[float] = []

    diff_act_tok: list[float] = []
    diff_act_post: list[float] = []
    diff_act_hid: list[float] = []
    diff_act_both: list[float] = []

    for pi, r in enumerate(pairs_df.itertuples(index=False)):
        ka = (str(r.smiles_a), str(r.instrument), float(r.energy))
        kb = (str(r.smiles_b), str(r.instrument), float(r.energy))
        if ka not in cache:
            cache[ka] = _extract_internals_for_item(net, *ka, device=device)
        if kb not in cache:
            cache[kb] = _extract_internals_for_item(net, *kb, device=device)
        ia, ib = cache[ka], cache[kb]
        if ia is None or ib is None:
            continue

        cut = float(r.precursor_mz) - BELOW
        ma = prep(r.mz_a, r.it_a, cut)
        mb = prep(r.mz_b, r.it_b, cut)
        sa = prep(ia["sim_mz"], ia["sim_it"], cut)
        sb = prep(ib["sim_mz"], ib["sim_it"], cut)
        if sa is not None and sb is not None:
            c_iso = compare(sa, sb, TOL_DA_LEGACY)[0]
            if np.isfinite(c_iso):
                sim_iso_cos.append(c_iso)
            if ma is not None:
                wins.append(win(compare(ma, sa, TOL_DA_LEGACY)[0], compare(ma, sb, TOL_DA_LEGACY)[0]))
            if mb is not None:
                wins.append(win(compare(mb, sb, TOL_DA_LEGACY)[0], compare(mb, sa, TOL_DA_LEGACY)[0]))

        if pi < max_hook_pairs:
            by_fk_b: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for j, fk in enumerate(ib["frag_keys"]):
                by_fk_b[fk].append(j)
            for i, fk in enumerate(ia["frag_keys"]):
                if fk not in by_fk_b:
                    continue
                sub_a = ia["frag_sub_smis"][i]
                rel_a = float(ia["frag_rel"][i])
                for j in by_fk_b[fk]:
                    sub_b = ib["frag_sub_smis"][j]
                    if not sub_a or not sub_b or sub_a == sub_b:
                        continue
                    rel_b = float(ib["frag_rel"][j])
                    if rel_a >= FLOOR or rel_b >= FLOOR:
                        diff_act_tok.append(_cos(ia["token_in"][i], ib["token_in"][j]))
                        diff_act_post.append(_cos(ia["post_decoder"][i], ib["post_decoder"][j]))
                        diff_act_hid.append(_cos(ia["hidden"][i], ib["hidden"][j]))
                        diff_act_both.append(1.0 if (rel_a >= FLOOR and rel_b >= FLOOR) else 0.0)

    wins_arr = np.asarray([w for w in wins if np.isfinite(w)], dtype=np.float64)
    return {
        "n_pair_decisions": int(len(wins_arr)),
        "sim_wins": round(float(wins_arr.mean()), 4) if len(wins_arr) else 0.0,
        "sim_isomer_cos_mean": round(float(np.mean(sim_iso_cos)), 4) if sim_iso_cos else 0.0,
        "n_diff_subgraph_active_pairs": int(len(diff_act_hid)),
        "token_in_active_median_cos": round(float(np.median(diff_act_tok)), 4) if diff_act_tok else 1.0,
        "post_decoder_active_median_cos": round(float(np.median(diff_act_post)), 4) if diff_act_post else 1.0,
        "hidden_active_median_cos": round(float(np.median(diff_act_hid)), 4) if diff_act_hid else 1.0,
        "both_pred_active_rate": round(float(np.mean(diff_act_both)), 4) if diff_act_both else 1.0,
    }


@torch.no_grad()
def evaluate_val_timstof_cos(
    net: TrainableGLACIER,
    val_parquet: Path,
    *,
    device: str | torch.device = "cpu",
    max_rows: int = 256,
) -> float:
    val_df = pq.read_table(val_parquet).to_pandas()
    tims = val_df[val_df["instrument"] == "timsTOF"].copy()
    if len(tims) == 0:
        return 0.0
    if len(tims) > max_rows:
        ne = tims[tims["source_group"] == "timstof_non_e180"]
        rest = tims[tims["source_group"] != "timstof_non_e180"]
        rem = max(0, max_rows - len(ne))
        if len(rest) > rem:
            rest = rest.sample(n=rem, random_state=0)
        tims = pd.concat([ne, rest], ignore_index=True)

    net.eval()
    cos_vals = []
    for s0 in range(0, len(tims), 16):
        sub = tims.iloc[s0 : s0 + 16]
        feats = [features_of(s) for s in sub["smiles"].tolist()]
        cpu_b = prepare(
            feats,
            sub["ce_ev"].astype(float).tolist(),
            sub["adduct"].tolist(),
            sub["instrument"].tolist(),
            net.inten_instruments,
        )
        batch = to_device(cpu_b, device)
        m, it, vp, _ = net.spectrum_rows(batch)
        pred = bin_predicted_spectra(m, it, vp, num_bins=int(net.num_bins), upper_limit=float(net.upper_limit))
        targ = bin_target_spectra(
            sub["mz"].tolist(), sub["intensity"].tolist(),
            num_bins=int(net.num_bins), upper_limit=float(net.upper_limit), device=device,
        )
        cos_vals.append(sqrt_cosine_sim(pred, targ).cpu().numpy())
    return round(float(np.concatenate(cos_vals).mean()), 5)


def run_pg04_gate(
    *,
    base_ckpt: Path,
    v3_ckpt: Path,
    val_parquet: Path | None = None,
    train_parquet: Path | None = None,
    out_json: Path | None = None,
    max_pairs: int = 626,
    max_hook_pairs: int = 100,
    device: str = "cpu",
) -> dict[str, Any]:
    t0 = time.time()
    all_pairs_df = build_library_cho_close_pairs(max_pairs=max_pairs)
    base_net = TrainableGLACIER.load(base_ckpt, device=device)
    v3_net = TrainableGLACIER.load(v3_ckpt, device=device)

    # Strictly IK14-disjoint held-out pairs (zero overlap with train_spectra.parquet!)
    heldout_pairs_df = all_pairs_df
    train_ik14_count = 0
    if train_parquet is not None and Path(train_parquet).is_file() and len(all_pairs_df) > 0:
        tr_ik14 = set(pq.read_table(train_parquet, columns=["ik14"]).column("ik14").to_pylist())
        train_ik14_count = len(tr_ik14)
        mask_ho = (~all_pairs_df["ik14_a"].isin(tr_ik14)) & (~all_pairs_df["ik14_b"].isin(tr_ik14))
        heldout_pairs_df = all_pairs_df[mask_ho].reset_index(drop=True)

    # Primary kill-gate runs on strictly IK14-disjoint held-out pairs; full library CHO logged for PG-04 parity
    eval_df = heldout_pairs_df if len(heldout_pairs_df) > 0 else all_pairs_df
    base_rep = evaluate_model_on_pairs(base_net, eval_df, device=device, max_hook_pairs=max_hook_pairs)
    v3_rep = evaluate_model_on_pairs(v3_net, eval_df, device=device, max_hook_pairs=max_hook_pairs)

    parity_rep = None
    if len(heldout_pairs_df) > 0 and len(heldout_pairs_df) < len(all_pairs_df):
        parity_rep = {
            "base": evaluate_model_on_pairs(base_net, all_pairs_df, device=device, max_hook_pairs=max_hook_pairs),
            "v3": evaluate_model_on_pairs(v3_net, all_pairs_df, device=device, max_hook_pairs=max_hook_pairs),
        }

    val_tims_base = None
    val_tims_v3 = None
    val_tims_delta = 0.0
    if val_parquet is not None and Path(val_parquet).is_file():
        val_tims_base = evaluate_val_timstof_cos(base_net, Path(val_parquet), device=device)
        val_tims_v3 = evaluate_val_timstof_cos(v3_net, Path(val_parquet), device=device)
        val_tims_delta = round(val_tims_v3 - val_tims_base, 5)

    sim_wins_delta = round(v3_rep["sim_wins"] - base_rep["sim_wins"], 4)
    hidden_cos_pass = bool(v3_rep["hidden_active_median_cos"] < GATE_HIDDEN_COS_MAX)
    sim_wins_pass = bool(sim_wins_delta >= GATE_SIM_WINS_DELTA_MIN)
    val_tims_pass = True if val_tims_base is None else bool(val_tims_delta >= GATE_VAL_TIMSTOF_MIN_DELTA)

    verdict = "PASS" if (hidden_cos_pass and sim_wins_pass and val_tims_pass) else "KILL"
    report = {
        "schema_version": "w13c3_pg04_fast_gate/v1",
        "base_ckpt": str(base_ckpt),
        "v3_ckpt": str(v3_ckpt),
        "n_library_cho_pairs_all": int(len(all_pairs_df)),
        "n_library_cho_pairs_heldout_ik14_disjoint": int(len(heldout_pairs_df)),
        "train_ik14_excluded": int(train_ik14_count),
        "gate_evaluated_on": "heldout_ik14_disjoint" if len(heldout_pairs_df) > 0 and train_ik14_count > 0 else "all_library_cho",
        "dev04_touched": False,
        "casmi_files_read": 0,
        "base": base_rep,
        "v3": v3_rep,
        "pg04_full_library_parity": parity_rep,
        "val_timstof_cos": {
            "base": val_tims_base,
            "v3": val_tims_v3,
            "delta": val_tims_delta,
        },
        "deltas": {
            "sim_wins_delta": sim_wins_delta,
            "hidden_active_median_cos_delta": round(
                v3_rep["hidden_active_median_cos"] - base_rep["hidden_active_median_cos"], 4
            ),
            "token_in_active_median_cos_delta": round(
                v3_rep["token_in_active_median_cos"] - base_rep["token_in_active_median_cos"], 4
            ),
        },
        "gate_checks": {
            "hidden_cos_lt_0_91": hidden_cos_pass,
            "sim_wins_gain_ge_0_025": sim_wins_pass,
            "val_timstof_no_regress": val_tims_pass,
        },
        "verdict": verdict,
        "seconds": round(time.time() - t0, 2),
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[pg04-gate] verdict={verdict} | deltas={report['deltas']} | checks={report['gate_checks']}", flush=True)
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--v3-ckpt", type=Path, required=True)
    ap.add_argument("--val-parquet", type=Path, default=None)
    ap.add_argument("--train-parquet", type=Path, default=None, help="Optional train_spectra.parquet to filter strictly IK14-disjoint held-out pairs")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=626)
    ap.add_argument("--max-hook-pairs", type=int, default=100)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    run_pg04_gate(
        base_ckpt=args.base_ckpt,
        v3_ckpt=args.v3_ckpt,
        val_parquet=args.val_parquet,
        train_parquet=args.train_parquet,
        out_json=args.out_json,
        max_pairs=args.max_pairs,
        max_hook_pairs=args.max_hook_pairs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
