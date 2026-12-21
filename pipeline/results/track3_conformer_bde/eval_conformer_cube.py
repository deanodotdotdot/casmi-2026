"""Read a conformer-residual checkpoint on the dev04 cube (CPU), after the GPU run; and the bit-exact check on real rows.

How the score enters the stack (fixed before any read of the model on the cube; README, "The decision rule"). The
residual changes only ranker B's structure vectors: t' = normalize(p + ||p|| g(x3d)). For every candidate row in the
shortlist of a development molecule (folds 0 to 4), delta = cos_new - cos_old, both computed here in the same way
(the shipped aggregation: contrastive.cosines' adduct-weighted mean over the molecule's used spectra, the cube's
`up_to_3_spectra` view, the formate_equal table; structure vectors rounded through float16), so a zero branch gives
delta = 0 exactly. A row outside the shortlist, a row without a fingerprint, and every `external_check` row keep delta 0.
Three channels in a writable copy of the cube, as exp-w5-prepool-multispec defined them (pipeline/results/
track3_prepool_multispec/eval_prepool_cube.py on its branch, f87ce254; channels_from_delta is copied below):
  * PRIMARY `conf_ens4`: every ens4 column c_j becomes c_j + delta * sd_j / sd_B (per-molecule sample sd over finite
    rows), then the shipped zscore_mean, so the residual moves each column by the same number of its own standard
    deviations;
  * SECONDARY `conf_b` (reported, not used for the decision): only cos_B_ema + delta;
  * CONTROL `conf_zero`: delta = 0; it must read exactly 0 against the baseline on every slice.

`main` (after the GPU run; CPU only, at most 4 threads and 4 processes):
  1. the checkpoint's own record (conf_best_ema.record.json): its SHA-256, and the health gates (gate 1: every tensor
     meant to adapt moved >= 1%, the zero-initialised layer >= 1% of a default initialisation's norm; gate 2: the
     `unknown` row alive). A failed gate is a failed check of BOTH readings (and the script still writes the record);
  2. the bit-exact check on real cube rows (enveda_natural_products): this script's cosine with B's vectors equals the
     shipped contrastive.cosines bit for bit; the zero branch gives delta = 0 bit for bit; a random branch changes rows;
  3. delta of every row; the three channels; judge.py cube (tier dev04, baseline and preset wave_d_s4_t1a, modes noref,
     twins, nolib), the ranker columns overridden to the channel's four columns;
  4. DECISION applied to the judge's record: a slice of SLICES_READ missing from a report is a failed check, never a 0;
  5. the second pre-registered reading, REFIT: combiner_v2's four spectral weights refit out of fold, "refit with the
     new ranker term" against "refit with the shipped ranker", both refit the same way; the control channel refit
     must equal the second bit for bit. eval_dev04.json sets the two readings side by side.

`--smoke N`: the whole path on N development molecules per dataset with a random residual (the branch's last layer
drawn at random), features computed on the fly; writes only under this worktree's build/ and never logs to the ledger.

  OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/eval_conformer_cube.py \\
      --ckpt build/track3_conformer_bde/colab_run/conf_best_ema.pt
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank import conformer_bde as C  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_conformer_bde"
BRANCH = "exp-w5-conformer-bde"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP / "eval"
B_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
B_SHA256 = "6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030"
ADDUCT_TABLE = "formate_equal"
ENS4_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
CHANNELS = ("conf_ens4", "conf_b", "conf_zero")
SLICES_READ = ("np_0_4", "np_cho", "np_chno", "enveda_0_4", "timsbench", "dev_pubchem_only")
MODES = ("noref", "twins", "nolib")
# The decision rule, fixed before any read (README, "The decision rule"); the Track 3 gate of the roadmap
DECISION = {
    "primary_checkpoint": "conf_best_ema.pt (the best EMA on the B-unseen validation panel among the validations whose EMA passed the health gates); no other checkpoint is read on the cube",
    "health_gates": "the checkpoint's .record.json: health.ok (gate 1 movement >= 1% for every tensor meant to adapt; gate 2 the unknown row alive) and its SHA-256 equal to the file's",
    "enters_stack": ("PRIMARY conf_ens4: every ens4 column c_j + delta * sd_j / sd_B (per-molecule sample sd over finite rows), "
                     "then the shipped zscore_mean; SECONDARY conf_b (reported only): cos_B_ema + delta; combiner and priors frozen"),
    "rows_changed": "the shortlist rows of the development molecules (folds 0 to 4); every other row keeps the cube's value bit for bit",
    "channel_for_decision": "conf_ens4",
    "mode_for_gate": "noref",
    "np_cho_min_gain": 0.020, "np_cho_ci_low_above": 0.0,
    "np_chno_min": -0.005,
    "enveda_0_4_fall": "a paired difference (point estimate) below 0.000 in noref mode",
    "timsbench_fall": "a paired difference (point estimate) below 0.000 in noref mode",
    "judge_verdict_required": "KEEP",
    "control_must_read_zero": True,
    "missing_slice": "a slice of SLICES_READ absent from a report fails the check that reads it (never read as 0)",
    "judge_modes": "noref, twins, nolib (the judge's default; its verdict needs twins)",
}
# The second pre-registered reading (README, "The decision rule"), written before any read of the model on the cube.
REFIT_FOLDS = ("0", "1", "2", "3", "4")
REFIT_CHANNELS = ("ranker", "glacier", "flare_v1", "flare_v2")
REFIT_NP_SHARE = 0.65  # combiner_v2's NP-balanced molecule weights (pipeline/results/combiner_v2/scripts/fit_eval_combiner_v2.py)
REFIT = {
    "name": "oof_spectral_refit",
    "role": "second pre-registered reading, beside the primary; not the roadmap's gate",
    "checkpoint": "the primary checkpoint (conf_best_ema.pt); the ranker channel of the WITH arm is conf_ens4",
    "method": ("5 folds out of fold on folds 0-4, every weight >= 0, 0.0% spectral shrinkage, priors frozen, with combiner_v2's "
               "own fitter: spectral_combiner_v2.fit_combiner_v2, family linear_vp, NP-balanced molecule weights 0.65 NP / "
               "0.35 GNPS timsTOF stress, l2_prior_lambda 0.02 toward equal weights (exp-w5-prepool-multispec's REFIT)"),
    "folds": ("for fold f in 0-4: fit on the folds-0-4 molecules of the other four folds (all four development datasets; "
              "external_check and any molecule whose answer is on the held-out list left out), apply to fold f; "
              "external_check molecules (in no slice) take the fit on all of folds 0-4"),
    "free": ["global_weights of the four channels ranker, glacier, flare_v1, flare_v2 (softmax: each >= 0, sum 1)",
             "global_renorm, set by the variance lock and not by the loss",
             "channel_scales and channel_corr, statistics of the training molecules (as in every combiner_v2 fit)"],
    "fixed": ["prior and the formula term a * formula_llr_fix3", "the fragment, loss and analogue term (f, l, an)",
              "b and c in the shortlist anchor (the shipped weight set)",
              "the library rule (cutoff 0.75, e180 high gate) and every mode of the judge",
              "ICEBERG's backfill into GLACIER at the shipped scale", "aprior_weight 0; family and channel set; preserve_shortlist_mean",
              "the ranker channel: the shipped zscore_mean of four columns"],
    "variance_lock": ("each fold's target spectral std is the mean within-molecule std of the frozen stack's spectral term on "
                      "that fold's training molecules, the same target in both arms: 0.0% shrinkage against the shipped stack"),
    "comparison": ("WITH (ranker channel conf_ens4) against WITHOUT (the cube's ranker_ens4 columns), both refit as above; "
                   "the judge's compare_per_molecule and decide_verdict (tier dev04, modes noref twins nolib)"),
    "thresholds": "those of DECISION, read in noref on WITH against WITHOUT; the health gates as in DECISION",
    "also_reported": ["WITH against the frozen wave_d_s4_t1a (a fall on Enveda natural products or TIMS Bench plant standards there is a fall)",
                      "WITHOUT against the frozen wave_d_s4_t1a (what the refit alone does)"],
    "control": "the refit with the control channel conf_zero must equal WITHOUT for every molecule, bit for bit",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- the checkpoint


def checkpoint_health(ckpt: Path) -> dict[str, Any]:
    """The checkpoint's record: its health gates and its SHA-256 against the file's. Never raises: a missing or broken
    record is a failed gate."""
    rec_p = Path(ckpt).with_suffix(".record.json")
    out: dict[str, Any] = {"record": str(rec_p)}
    try:
        rec = json.loads(rec_p.read_text())
        h = rec["health"]
        out.update({"sha256_matches": rec.get("sha256") == C.sha256_file(ckpt), "health_ok": bool(h["ok"]),
                    "gate_1_no_silent_noop": bool(h["gate_1_no_silent_noop"]), "gate_2_unknown_row_alive": bool(h["gate_2_unknown_row_alive"]),
                    "below_threshold": h.get("below_threshold"), "step": rec.get("step"), "which": rec.get("which"),
                    "rel_l2": {k: h["movement"][k].get("rel_l2") for k in C.ADAPTING},
                    "out_weight_rel_to_reference": h["movement"]["out.weight"].get("rel_to_reference"),
                    "validation_gain": (rec.get("validation") or {}).get("gain"), "std_ratio": (rec.get("validation") or {}).get("std_ratio")})
    except Exception as e:  # noqa: BLE001
        out.update({"error": repr(e), "sha256_matches": False, "health_ok": False})
    out["ok"] = bool(out.get("sha256_matches") and out.get("health_ok"))
    return out


# -------------------------------------------------------------------------------------------- the residual cosine


def molecule_spectra(smol: np.ndarray, n_mol: int) -> list[np.ndarray]:
    smol = np.asarray(smol, np.int64)
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)]
    return [order[first[m]:first[m + 1]] for m in range(n_mol)]


def aggregate_cosines(q: np.ndarray, spec: dict, mol: np.ndarray, n_mol: int, emb_rows: np.ndarray, weights: str = ADDUCT_TABLE,
                      key_codes: np.ndarray | None = None) -> np.ndarray:
    """contrastive.cosines' aggregation with given per-row structure vectors (rows, d) float32 (NaN: no fingerprint):
    per molecule, (its spectra) @ rows^T in float32, then contrastive.weighted_mean over its used spectra. A molecule's
    rows enter the product ordered by `key_codes` (stable), as contrastive.cosines orders them: a float32 product can
    differ in its last bit with the order of its columns. (contrastive.cosines also splits the product where a molecule's
    keys straddle two of its chunks of KEYS_PER_CHUNK keys; there the two can still differ by one float32 step. The
    residual's delta is new - old from this one function on the same rows in the same order, so it is exact.)"""
    from pipeline.isomer_rank import contrastive
    q = np.asarray(q, np.float32)
    has_peaks = np.diff(spec["off"]) > 0
    finite = np.isfinite(q).all(axis=1)
    spec_of = molecule_spectra(spec["mol"], n_mol)
    w_all = contrastive.adduct_weights(spec["adduct"], weights)
    mol = np.asarray(mol, np.int64)
    out = np.full(len(mol), np.nan)
    for m, rows in enumerate(molecule_spectra(mol, n_mol)):
        if not len(rows) or not len(spec_of[m]):
            continue
        if key_codes is not None:
            rows = rows[np.argsort(np.asarray(key_codes)[rows], kind="stable")]
        use = contrastive.used_spectra(has_peaks[spec_of[m]], finite[spec_of[m]])
        if not use.any():
            continue
        sims = q[spec_of[m]] @ emb_rows[rows].T
        out[rows] = contrastive.weighted_mean(sims[use], w_all[spec_of[m]][use], False)
    return out


def residual_delta(structure_encoder, branch, smiles: list[str], feats: dict[str, tuple[np.ndarray, int]], processes: int) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """(old, new) structure vectors of distinct `smiles` (NaN rows without a fingerprint) and the feature counts.
    `feats`: SMILES -> (x, status); a SMILES absent from it is an error (the store must cover every shortlist row)."""
    from pipeline.isomer_rank import fingerprint
    fps = fingerprint.fingerprints(list(smiles), processes=max(1, processes))
    missing = [s for s in smiles if s not in feats]
    if missing:
        raise RuntimeError(f"{len(missing)} SMILES without features in the store, e.g. {missing[:3]}")
    x = np.stack([feats[s][0] for s in smiles]).astype(np.float32) if smiles else np.zeros((0, C.N_FEATURES), np.float32)
    st = np.asarray([feats[s][1] for s in smiles], np.int8)
    ok = C.features_ok(st)
    old = np.empty((len(smiles), structure_encoder.net[-1].out_features), np.float32)
    new = np.empty_like(old)
    for a in range(0, len(smiles), 4096):
        o, n = C.structure_vector_pair(structure_encoder, branch, fps.dense(a, min(a + 4096, len(smiles))), x[a:a + 4096], ok[a:a + 4096])
        old[a:a + len(o)], new[a:a + len(o)] = o, n
    old[~fps.ok] = np.nan
    new[~fps.ok] = np.nan
    return old, new, {"structures": len(smiles), "no_fingerprint": int((~fps.ok).sum()), "features_ok": int(ok.sum()),
                      "unknown_row": int((~ok).sum()), "status": C.status_counts(st)}


def bit_exact_check(threads: int = 2, processes: int = 1, n_mol: int = 4, max_rows: int = 25, dataset: str = "enveda_natural_products",
                    seed: int = 0) -> dict[str, Any]:
    """Real cube rows: the shipped ranker B's cosine (contrastive.cosines) against this script's aggregation with B's
    vectors, and against the residual with a zero branch (exact), then with a random branch (rows change)."""
    import torch
    from pipeline.isomer_rank import contrastive, fingerprint, stage
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "orig_row", "smiles"]).to_pandas()
    ids = sorted(mols_t.loc[(mols_t.dataset == dataset) & (mols_t.fold.astype(str) != "external_check"), "molecule_id"].astype(str))
    has_rows = set(base.loc[base.dataset == dataset, "molecule_id"].astype(str))
    mols = [m for m in ids if m in has_rows][:n_mol]
    spec = stage.read_spectra(DC._spectra_parquet_for(dataset), mols, ranker_columns=True)
    sub = base[(base.dataset == dataset) & base.molecule_id.astype(str).isin(mols)].sort_values(["molecule_id", "orig_row"])
    sub = sub.groupby("molecule_id", sort=True).head(max_rows)
    pos = {m: i for i, m in enumerate(mols)}
    mol = sub.molecule_id.astype(str).map(pos).to_numpy(np.int64)
    uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
    ranker = contrastive.Ranker(B_CKPT, threads=threads, device="cpu", log=lambda *a: None)
    sh = contrastive.cosines(ranker, mol, kc.astype(np.int64), lambda c: [uniq[int(i)] for i in c], spec, len(mols),
                             weights=ADDUCT_TABLE, processes=processes, log=lambda *a: None)
    feats_r = C.featurize_many(list(uniq), processes=1)
    feats = {s: (feats_r["x"][i], int(feats_r["status"][i])) for i, s in enumerate(uniq)}
    branch = C.new_branch()
    old, new0, _ = residual_delta(ranker.model.structure_encoder, branch, list(uniq), feats, processes)
    q = sh["query_vectors"]
    c_old = aggregate_cosines(q, spec, mol, len(mols), old[kc], key_codes=kc)
    c_new0 = aggregate_cosines(q, spec, mol, len(mols), new0[kc], key_codes=kc)
    ship_vec = ranker.embed_dense(fingerprint.fingerprints(list(uniq), processes=1).dense())
    torch.manual_seed(seed)
    with torch.no_grad():
        branch.out.weight.normal_(0.0, 0.02)
    _, new1, _ = residual_delta(ranker.model.structure_encoder, branch, list(uniq), feats, processes)
    c_new1 = aggregate_cosines(q, spec, mol, len(mols), new1[kc], key_codes=kc)
    eq = lambda a, b: bool(np.array_equal(a, b, equal_nan=True))  # noqa: E731
    return {"dataset": dataset, "molecules": len(mols), "rows": int(len(mol)),
            "structure_vectors_equal_shipped": eq(old, ship_vec),
            "aggregation_equals_shipped": eq(c_old, sh["cosine"]),
            "aggregation_max_abs_diff_to_shipped": float(np.nanmax(np.abs(c_old - sh["cosine"]))),
            "zero_branch_vectors_equal": eq(new0, old),
            "zero_branch_delta_exactly_zero": eq(c_new0, c_old),
            "zero_branch_equals_shipped": eq(c_new0, sh["cosine"]),
            "random_branch_changes_rows": bool(np.nanmax(np.abs(c_new1 - c_old)) > 0),
            "random_branch_max_abs_delta": float(np.nanmax(np.abs(c_new1 - c_old)))}


def bit_exact_ok(be: dict[str, Any]) -> bool:
    """The check's pass rule: B's vectors and the zero branch exact; the aggregation equal to the shipped one (exact here:
    one chunk, the shipped row order)."""
    return all(bool(be[k]) for k in ("structure_vectors_equal_shipped", "aggregation_equals_shipped", "zero_branch_vectors_equal",
                                     "zero_branch_delta_exactly_zero", "zero_branch_equals_shipped", "random_branch_changes_rows"))


# ------------------------------------------------------------------------------------------------------ the cube read


def load_cube_features(feat_dir: Path) -> dict[str, tuple[np.ndarray, int]]:
    from pipeline.results.track3_conformer_bde import cube_features as CF
    idx, x = CF.load(feat_dir)
    return {s: (x[i], int(st)) for i, (s, st) in enumerate(zip(idx.smiles.astype(str), idx.status.astype(int)))}


def score_cube(branch, threads: int, processes: int, feats: dict | None, *, smoke: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
    """delta of every row of base_candidates (0 outside the shortlist rows of the development molecules). `feats` None
    (the smoke run): features computed here for the rows read."""
    import torch
    from pipeline.isomer_rank import contrastive, stage
    torch.set_num_threads(threads)
    man = json.loads((DEV04_CUBE / "manifest.json").read_text())
    DC.assert_no_casmi(man["datasets"])
    mols_t = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"]).to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    if not (ens4[list(DC.KEY_COLS)].astype(str).to_numpy() == base[list(DC.KEY_COLS)].astype(str).to_numpy()).all():
        raise RuntimeError("the cube's ranker_ens4 channel is not aligned with base_candidates")
    ranker = contrastive.Ranker(B_CKPT, threads=threads, device="cpu", log=log)
    if ranker.sha256 != B_SHA256:
        raise RuntimeError(f"{B_CKPT}: SHA-256 {ranker.sha256[:12]}..., not ranker B's {B_SHA256[:12]}...")
    delta_all = np.zeros(len(base), np.float64)
    stats: dict[str, Any] = {"base_sha256": ranker.sha256, "datasets": {}}
    for ds in man["datasets"]:
        ids = sorted(mols_t.loc[(mols_t.dataset == ds) & (mols_t.fold.astype(str) != "external_check"), "molecule_id"].astype(str))
        sel = ((base.dataset == ds) & base.molecule_id.astype(str).isin(ids) & base.in_shortlist.astype(bool)).to_numpy()
        rows = np.flatnonzero(sel)
        if smoke:
            keep = sorted(set(base.molecule_id.iloc[rows].astype(str)))[:smoke]
            rows = rows[base.molecule_id.iloc[rows].astype(str).isin(keep).to_numpy()]
        if not len(rows):
            continue
        t0 = time.time()
        sub = base.iloc[rows]
        with_rows = sorted(set(sub.molecule_id.astype(str)))
        pos = {m: i for i, m in enumerate(with_rows)}
        mol = sub.molecule_id.astype(str).map(pos).to_numpy(np.int64)
        spath = DC._spectra_parquet_for(ds)
        spec = stage.read_spectra(spath, with_rows, ranker_columns=True)
        q = ranker.embed_spectra(*contrastive.query_inputs(spec))
        t_q = time.time() - t0
        uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
        if feats is None:
            fr = C.featurize_many(list(uniq), processes=max(1, processes))
            fd = {s: (fr["x"][i], int(fr["status"][i])) for i, s in enumerate(uniq)}
        else:
            fd = feats
        old, new, fst = residual_delta(ranker.model.structure_encoder, branch, list(uniq), fd, processes)
        c_old = aggregate_cosines(q, spec, mol, len(with_rows), old[kc], key_codes=kc)
        c_new = aggregate_cosines(q, spec, mol, len(with_rows), new[kc], key_codes=kc)
        d = np.where(np.isfinite(c_old) & np.isfinite(c_new), c_new - c_old, 0.0)
        delta_all[rows] = d
        cube_b = ens4["cos_B_ema"].to_numpy(np.float64)[rows]
        both = np.isfinite(cube_b) & np.isfinite(c_old)
        stats["datasets"][ds] = {"molecules": len(with_rows), "rows": int(len(rows)), "spectra": int(len(spec["mol"])), **fst,
                                 "spectra_file": str(spath), "spectra_sha256": C.sha256_file(spath),
                                 "seconds": round(time.time() - t0, 1), "seconds_spectra": round(t_q, 1),
                                 "delta_abs_mean": float(np.abs(d).mean()), "delta_abs_p95": float(np.percentile(np.abs(d), 95)),
                                 "cube_cos_B_vs_this_script": {"rows_compared": int(both.sum()), "equal_share": float((cube_b[both] == c_old[both]).mean()) if both.any() else None,
                                                               "max_abs_diff": float(np.abs(cube_b[both] - c_old[both]).max()) if both.any() else None}}
        log(f"  {ds}: {len(rows):,} rows of {len(with_rows):,} molecules, {stats['datasets'][ds]['seconds']} s; mean |delta| {stats['datasets'][ds]['delta_abs_mean']:.5f}")
    stats["rows_changed"] = int((delta_all != 0).sum())
    return delta_all, stats


def channels_from_delta(ens4: pd.DataFrame, delta: np.ndarray, group: np.ndarray) -> dict[str, pd.DataFrame]:
    """The three channels from the per-row delta (module doc; exp-w5-prepool-multispec's function, renamed)."""
    delta = np.asarray(delta, np.float64)
    codes = pd.factorize(group)[0]

    def sd(col: np.ndarray) -> np.ndarray:
        fin = np.isfinite(col)
        out = pd.Series(np.where(fin, col, np.nan)).groupby(codes).std(ddof=1)
        return out.to_numpy()[codes]
    sd_b = sd(ens4["cos_B_ema"].to_numpy(np.float64))
    chans: dict[str, pd.DataFrame] = {}
    for name in CHANNELS:
        ch = ens4[list(DC.KEY_COLS)].copy()
        for c in ENS4_COLS:
            col = ens4[c].to_numpy(np.float64)
            if name == "conf_zero":
                ch[c] = col
            elif name == "conf_b":
                ch[c] = col + delta if c == "cos_B_ema" else col
            else:
                if c == "cos_B_ema":
                    ch[c] = col + delta
                else:
                    f = np.where(np.isfinite(sd_b) & (sd_b > 1e-12), sd(col) / np.where(sd_b > 1e-12, sd_b, 1.0), 0.0)
                    f = np.where(np.isfinite(f), f, 0.0)
                    ch[c] = np.where(delta != 0, col + delta * f, col)
        chans[name] = ch
    return chans


def channel_stats(ens4: pd.DataFrame, chans: dict[str, pd.DataFrame], delta: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    same = delta == 0
    out: dict[str, Any] = {"rows_unchanged": int(same.sum()),
                           "rows_unchanged_bit_exact": all(bool(np.array_equal(ch[c].to_numpy()[same], ens4[c].to_numpy(np.float64)[same], equal_nan=True))
                                                           for ch in chans.values() for c in ENS4_COLS),
                           "control_bit_exact": all(bool(np.array_equal(chans["conf_zero"][c].to_numpy(), ens4[c].to_numpy(np.float64), equal_nan=True)) for c in ENS4_COLS),
                           "per_molecule_std": {}}
    for name, ch in chans.items():
        for c in ENS4_COLS:
            s_old = pd.Series(ens4[c].to_numpy(np.float64)).groupby(group).std()
            s_new = pd.Series(ch[c].to_numpy()).groupby(group).std()
            out["per_molecule_std"][f"{name}:{c}"] = {"before_mean": float(s_old.mean()), "after_mean": float(s_new.mean()),
                                                     "ratio_median": float((s_new / s_old).replace([np.inf, -np.inf], np.nan).median())}
    return out


def copy_cube(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (dst / rel).mkdir(parents=True, exist_ok=True)
        else:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst / rel)


def run_judge(cube: Path, channel: str, out_json: Path, *, no_log: bool) -> dict[str, Any]:
    rc = [[channel, c] for c in ENS4_COLS]
    cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "cube", "--cube", str(cube), "--tier", "dev04",
           "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a", "--modes", ",".join(MODES), "--track", "track3",
           "--override", f"ranker_cols={json.dumps(rc)}", "--override", f"name={EXP}_{channel}", "--out-json", str(out_json)]
    if no_log:
        cmd.append("--no-log")
    log("  judge: " + " ".join(cmd[2:]))
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"judge failed for {channel}: {r.stderr[-3000:]}")
    return json.loads(out_json.read_text())


# ------------------------------------------------------------------------------------------------- the decision


def _slice(rep: dict[str, Any], s: str) -> dict[str, Any] | None:
    r = rep.get(s)
    return r if isinstance(r, dict) and r.get("diff") is not None else None


def gate_checks(report: dict[str, Any], verdict: str | None, health: dict[str, Any]) -> dict[str, bool]:
    """DECISION's thresholds on one judge report (noref) and the checkpoint's health. A missing slice fails its check."""
    rep = report.get(DECISION["mode_for_gate"]) or {}
    cho, chno, env, tims = (_slice(rep, s) for s in ("np_cho", "np_chno", "enveda_0_4", "timsbench"))
    return {
        "health_gates": bool(health.get("ok")),
        "judge_keep": verdict == DECISION["judge_verdict_required"],
        "np_cho_gain": cho is not None and float(cho["diff"]) >= DECISION["np_cho_min_gain"] and float(cho["ci95"][0]) > DECISION["np_cho_ci_low_above"],
        "np_chno_no_fall": chno is not None and float(chno["diff"]) >= DECISION["np_chno_min"],
        "enveda_no_fall": env is not None and float(env["diff"]) >= 0.0,
        "timsbench_no_fall": tims is not None and float(tims["diff"]) >= 0.0,
        "all_slices_present": all(_slice(rep, s) is not None for s in SLICES_READ),
    }


def control_reads_zero(report: dict[str, Any]) -> bool:
    rep = report.get(DECISION["mode_for_gate"]) or {}
    return all(_slice(rep, s) is not None and float(rep[s]["diff"]) == 0.0 for s in SLICES_READ)


def apply_decision(res: dict[str, Any], control: dict[str, Any], health: dict[str, Any]) -> dict[str, Any]:
    checks = {"control_reads_zero": control_reads_zero(control["report"]), **gate_checks(res["report"], res.get("verdict"), health)}
    return {"checks": checks, "track3_gate": all(checks.values()), "verdict_judge": res.get("verdict")}


# ------------------------------------------------------------------------- the second reading: spectral weights refit
# refit_inputs, refit_masks, refit_fold, refit_spread and refit_arm are exp-w5-prepool-multispec's (f87ce254), unchanged.


def refit_inputs(molecules: pd.DataFrame, base: pd.DataFrame, channels: dict[str, pd.DataFrame], spec: dict[str, Any], cube_dir: Path) -> dict[str, Any]:
    """The shortlist arrays of the judge's kernel (judge._evaluate_arrangement_on_cube, the same lines in the same order)
    over the four development datasets, one molecule index = the row of `molecules`."""
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import combiner as CMB
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    if str(spec.get("ranker_combine", "zscore_mean")) != "zscore_mean" or spec.get("aprior_col") or float(spec.get("aprior_weight") or 0.0) != 0.0:
        raise ValueError("the refit reading supports the wave_d_s4_t1a arrangement only (zscore_mean ranker, no aprior)")
    w_ship = CMB.resolve(spec.get("weight_set", J.ENS4_WEIGHT_SET))
    a_w, b_w, c_w, f_w = (float(w_ship[k]) for k in ("a", "b", "c", "f"))
    floor = spec.get("loss_weight_floor", 0.0)
    l_w = max(float(floor), float(w_ship["l"])) if floor is not None else float(w_ship["l"])
    an_w = float(w_ship["an"])
    cfg, _ = scv2.load_config(J._resolve_combiner_path(spec.get("combiner_json", str(J.DEFAULT_COMBINER_V2)), cube_dir=cube_dir))
    if "frag_loss_ana" in cfg["channels"] or tuple(cfg["channels"]) != REFIT_CHANNELS or cfg["family"] != "linear_vp":
        raise ValueError(f"unexpected combiner: {cfg['family']} {cfg['channels']}")
    rk_parts = [J._resolve_col(channels, base, r) for r in spec["ranker_cols"]]
    gl_full, f1_full, f2_full, ic_full = (J._resolve_col(channels, base, spec.get(k)) for k in ("glacier_col", "flare_v1_col", "flare_v2_col", "iceberg_col"))
    use_f3, use_fv2 = bool(spec.get("use_fix3_formula", True)), bool(spec.get("use_frag_v2", True))
    mids = molecules["molecule_id"].astype(str)
    if mids.duplicated().any():
        raise ValueError("molecule_id is not unique across the cube's datasets")
    pos = {m: i for i, m in enumerate(mids)}
    fold_of = dict(zip(mids, molecules["fold"].astype(str)))
    regime_of = dict(zip(mids, molecules["regime"].astype(str)))
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("mol", "ranker", "glacier", "flare_v1", "flare_v2", "iceberg", "anchor", "spectral", "offset", "answer")}
    total = np.full(len(base), np.nan)
    ds_col = base["dataset"].astype(str).to_numpy()
    nz = lambda x: np.nan_to_num(np.asarray(x, np.float64), nan=0.0)  # noqa: E731
    for ds in DC.DEV_DATASETS:
        idx = np.flatnonzero(ds_col == ds)
        if not len(idx):
            continue
        sub = base.iloc[idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        prior = nz(sub["prior"])
        fllr = nz(sub["formula_llr_fix3" if use_f3 else "formula_llr_legacy"])
        frag = nz(sub["raw_frag_v2" if use_fv2 else "raw_frag_water"])
        loss = nz(sub["raw_loss_v2" if use_fv2 else "raw_loss"])
        ana = nz(sub["raw_ana"])
        valid = np.array([fold_of[m] != "external_check" for m in mols], dtype=bool)
        rk = J._combine_ranker_parts([p[idx] for p in rk_parts], mol_arr, len(mols), "zscore_mean", valid_mol_mask=valid)
        gl, f1, f2, ic = gl_full[idx], f1_full[idx], f2_full[idx], ic_full[idx]
        regimes = [regime_of[m] for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        chan = {"ranker": rk[short], "glacier": gl[short], "flare_v1": f1[short], "flare_v2": f2[short], "iceberg": ic[short]}
        sp, _ = scv2.apply_combiner(cfg, mol_arr, short, len(mols), chan, anchor, regimes)
        tot = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot[short] = prior[short] + a_w * fllr[short] + (fla[short] + sp)
        total[idx] = tot
        gmol = np.array([pos[m] for m in mols], np.int64)
        parts["mol"].append(gmol[mol_arr[short]])
        for k, v in chan.items():
            parts[k].append(v)
        parts["anchor"].append(anchor)
        parts["spectral"].append(sp)
        parts["offset"].append(prior[short] + a_w * fllr[short] + fla[short])
        parts["answer"].append(sub["is_answer"].to_numpy(dtype=bool)[short])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out.update({"n_mol": len(molecules), "regimes": [regime_of[m] for m in mids], "total": total, "cfg": cfg})
    return out


def refit_masks(molecules: pd.DataFrame, base: pd.DataFrame, held_out14: set[str]) -> dict[str, Any]:
    fold = molecules["fold"].astype(str).to_numpy()
    dev = np.isin(fold, REFIT_FOLDS)
    ans = base.loc[base["is_answer"].to_numpy(dtype=bool), ["molecule_id", "key"]]
    hit = set(ans.loc[ans["key"].astype(str).str[:14].isin(held_out14), "molecule_id"].astype(str))
    held = molecules["molecule_id"].astype(str).isin(hit).to_numpy()
    is_np = molecules["dataset"].astype(str).isin(DC.NP_DATASETS).to_numpy()
    train_ok = dev & ~held
    n_np, n_other = max(int((train_ok & is_np).sum()), 1), max(int((train_ok & ~is_np).sum()), 1)
    weight = np.where(train_ok, np.where(is_np, REFIT_NP_SHARE / n_np, (1.0 - REFIT_NP_SHARE) / n_other), 0.0)
    return {"fold": fold, "dev": dev, "held_out": held, "train_ok": train_ok, "weight": weight, "held_out_molecules": int(held.sum())}


def refit_fold(inp: dict[str, Any], target: np.ndarray, masks: dict[str, Any], train: np.ndarray) -> dict[str, Any]:
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    shipped = inp["cfg"]
    train = np.asarray(train, bool) & masks["train_ok"]
    ch = {k: inp[k] for k in (*REFIT_CHANNELS, "iceberg")}
    cfg = scv2.fit_combiner_v2(
        inp["mol"], inp["n_mol"], list(REFIT_CHANNELS), ch, target, inp["offset"], inp["answer"], inp["regimes"], train,
        family="linear_vp", mol_sample_weights=masks["weight"],
        iceberg_backfill_into_glacier=bool(shipped["iceberg_backfill_into_glacier"]), iceberg_backfill_scale=float(shipped["iceberg_backfill_scale"]),
        flare_mode=shipped["flare_mode"], flare_v1_adduct_weights=shipped["flare_v1_adduct_weights"], flare_v2_adduct_weights=shipped["flare_v2_adduct_weights"],
        provenance=dict(shipped.get("provenance") or {}, refit=f"{EXP} {REFIT['name']}", train_molecules=int(train.sum())))
    if any(float(v) < 0.0 for v in cfg["global_weights"].values()) or float(cfg["aprior_weight"]) != 0.0:
        raise RuntimeError(f"refit broke a bound: {cfg['global_weights']} aprior {cfg['aprior_weight']}")
    return cfg


def refit_spread(cfg: dict[str, Any], inp: dict[str, Any], target: np.ndarray, mol_mask: np.ndarray) -> dict[str, float]:
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    n_short = len(inp["mol"])
    ch = {k: inp[k] for k in (*REFIT_CHANNELS, "iceberg")}
    sp, _ = scv2.apply_combiner(cfg, inp["mol"], np.arange(n_short, dtype=np.int64), inp["n_mol"], ch, inp["anchor"], inp["regimes"])
    s_new = scv2.mean_within_mol_std(sp, inp["mol"], inp["n_mol"], valid_mol_mask=mol_mask)
    s_ref = scv2.mean_within_mol_std(target, inp["mol"], inp["n_mol"], valid_mol_mask=mol_mask)
    return {"std_refit": round(float(s_new), 6), "std_frozen": round(float(s_ref), 6), "shrinkage_pct": round(100.0 * (1.0 - s_new / s_ref), 6)}


def refit_arm(molecules: pd.DataFrame, base: pd.DataFrame, channels: dict[str, pd.DataFrame], spec: dict[str, Any], cube_dir: Path,
              target: np.ndarray, masks: dict[str, Any], out_dir: Path, *, inp: dict[str, Any] | None = None, score: Any = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    from pipeline.evaluation import judge as J
    from pipeline.isomer_rank import spectral_combiner_v2 as scv2
    if score is None:
        score = lambda sp_: J.score_arrangement_on_cube(molecules, base, channels, sp_, tier="dev04", modes=MODES, cube_dir=cube_dir)  # noqa: E731
    inp = refit_inputs(molecules, base, channels, spec, cube_dir) if inp is None else inp
    out_dir.mkdir(parents=True, exist_ok=True)
    mids = molecules["molecule_id"].astype(str).to_numpy()
    cols = [f"{k}_{m}" for m in MODES for k in ("place", "rr")]
    oof = pd.DataFrame({"molecule_id": mids})
    for c in cols:
        oof[c] = np.nan
    info: dict[str, Any] = {"folds": {}}
    for f in (*REFIT_FOLDS, "all"):
        train = masks["dev"] & (masks["fold"] != f)
        cfg = refit_fold(inp, target, masks, train)
        path = out_dir / f"combiner_fold_{f}.json"
        sha = scv2.save_config(cfg, path)
        pm = score(dict(spec, combiner_json=str(path))).set_index("molecule_id").reindex(mids)
        take = (masks["fold"] == f) if f != "all" else ~masks["dev"]
        for c in cols:
            oof.loc[take, c] = pm[c].to_numpy()[take]
        held = (masks["fold"] == f) if f != "all" else masks["dev"]
        info["folds"][f] = {"weights": {k: round(float(v), 6) for k, v in cfg["global_weights"].items()},
                            "global_renorm": round(float(cfg["global_renorm"]), 6), "train_molecules": int((train & masks["train_ok"]).sum()),
                            "scored_molecules": int(take.sum()), "config": str(path), "config_sha256": sha,
                            "spread_train": refit_spread(cfg, inp, target, train & masks["train_ok"]),
                            "spread_held_out": refit_spread(cfg, inp, target, held)}
    info["mean_oof_weights"] = {k: round(float(np.mean([info["folds"][f]["weights"][k] for f in REFIT_FOLDS])), 6) for k in REFIT_CHANNELS}
    info["shipped_weights"] = {k: round(float(v), 6) for k, v in inp["cfg"]["global_weights"].items()}
    return oof, info


def refit_reading(cube: Path, health: dict[str, Any], work: Path, *, no_log: bool) -> dict[str, Any]:
    """REFIT: WITH (conf_ens4) against WITHOUT (ranker_ens4), both refit out of fold; the control (conf_zero) must equal WITHOUT."""
    from pipeline.evaluation import judge as J
    from pipeline.evaluation.identity import load_protected
    man = json.loads((cube / "manifest.json").read_text())
    spec0 = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube)
    arms = {"without": "ranker_ens4", "with": "conf_ens4", "control": "conf_zero"}
    need = set(J.needed_channels_for_spec(spec0)) | set(arms.values())
    _, molecules, base, channels = DC.load_cube(cube, channels=sorted(need))
    frozen = J._load_frozen_baseline(cube, man, "wave_d_s4_t1a")
    if frozen is None:
        raise RuntimeError("the cube has no frozen wave_d_s4_t1a baseline")
    held14 = {str(k)[:14] for k in load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")["keys"]}
    masks = refit_masks(molecules, base, held14)
    specs = {a: dict(spec0, ranker_cols=[[ch, c] for c in ENS4_COLS]) for a, ch in arms.items()}
    inputs = {a: refit_inputs(molecules, base, channels, specs[a], cube) for a in arms}
    target = inputs["without"]["spectral"]
    pms: dict[str, pd.DataFrame] = {}
    infos: dict[str, Any] = {}
    for a in arms:
        log(f"  refit reading: arm {a} ({arms[a]})")
        pms[a], infos[a] = refit_arm(molecules, base, channels, specs[a], cube, target, masks, work / "refit" / a, inp=inputs[a])
    cols = [c for c in pms["without"].columns if c != "molecule_id"]
    control_equal = all(np.array_equal(pms["control"][c].to_numpy(), pms["without"][c].to_numpy(), equal_nan=True) for c in cols)
    rep = J.compare_per_molecule(molecules, pms["without"], pms["with"], tier="dev04", modes=MODES)
    verdict, reasons = J.decide_verdict(rep, tier="dev04")
    rep_with_frozen = J.compare_per_molecule(molecules, frozen, pms["with"], tier="dev04", modes=MODES)
    rep_without_frozen = J.compare_per_molecule(molecules, frozen, pms["without"], tier="dev04", modes=MODES)
    wf = rep_with_frozen.get("noref") or {}
    checks = {"control_equals_without": control_equal, **gate_checks(rep, verdict, health),
              "enveda_no_fall_vs_shipped": _slice(wf, "enveda_0_4") is not None and float(wf["enveda_0_4"]["diff"]) >= 0.0,
              "timsbench_no_fall_vs_shipped": _slice(wf, "timsbench") is not None and float(wf["timsbench"]["diff"]) >= 0.0}
    for a, pm in pms.items():
        pq.write_table(pa.Table.from_pandas(pm, preserve_index=False), work / "refit" / f"per_molecule_{a}.parquet")
    rec = {"mode": "cube_oof_refit", "tier": "dev04", "baseline": "refit without the new ranker term", "candidate": f"{EXP}_conf_ens4_refit",
           "refit_rule": REFIT, "verdict": verdict, "reasons": reasons, "checks": checks, "refit_gate": all(checks.values()),
           "held_out_list_molecules_in_cube": masks["held_out_molecules"],
           "report": rep, "report_with_vs_shipped": rep_with_frozen, "report_without_vs_shipped": rep_without_frozen,
           "arms": {a: {"channel": arms[a], **infos[a]} for a in arms}, "casmi_files_read": 0,
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not no_log:
        nr = rep.get("noref", {})
        J._log_to_swarm(branch=BRANCH, track="track3", profile=f"{EXP}_conf_ens4_refit_oof", verdict=verdict,
                        summary=(f"[dev04 refit OOF] with vs without: NP04={nr.get('np_0_4', {}).get('diff', 0):+.4f}, "
                                 f"Env={nr.get('enveda_0_4', {}).get('diff', 0):+.4f}, CHO={nr.get('np_cho', {}).get('diff', 0):+.4f}"),
                        metrics={"tier": "dev04", "np04_noref_diff": nr.get("np_0_4", {}).get("diff"), "enveda_noref_diff": nr.get("enveda_0_4", {}).get("diff")},
                        artifact=str(RESULTS / "judge_cube_dev04_refit.json"))
    return rec


# ------------------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, default=OUT / EXP / "colab_run" / "conf_best_ema.pt")
    ap.add_argument("--features", type=Path, default=OUT / EXP / "cube_features")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--no-log", action="store_true", help="do not log the variant's judge runs in the swarm's ledger")
    ap.add_argument("--bit-exact-only", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="N molecules per dataset, a random residual, no ledger, outputs under build/ only")
    ap.add_argument("--skip-refit", action="store_true", help="smoke run only: leave out the refit reading")
    a = ap.parse_args(argv)
    if a.threads > 4 or a.processes > 4:
        raise SystemExit("at most 4 threads and 4 processes")
    if a.skip_refit and not a.smoke:
        raise SystemExit("--skip-refit is for the smoke run only: both readings are pre-registered")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    work = WORK / "smoke" if a.smoke else WORK
    results = work if a.smoke else RESULTS
    no_log = a.no_log or bool(a.smoke)
    work.mkdir(parents=True, exist_ok=True)
    if a.bit_exact_only:
        print(json.dumps(bit_exact_check(threads=a.threads, processes=a.processes), indent=1))
        return 0
    import torch
    from pipeline.isomer_rank.model import PairModel
    if a.smoke:
        branch = C.new_branch()
        torch.manual_seed(1)
        with torch.no_grad():
            branch.out.weight.normal_(0.0, 0.02)
        health = {"ok": False, "smoke": "a random residual: no record; the health gate reads False on purpose"}
        ck_info = {"checkpoint": "random residual (smoke)"}
        feats = None
    else:
        base_m, _ = PairModel.load(B_CKPT, "cpu")
        branch, meta = C.load_checkpoint(a.ckpt, base_sha256=B_SHA256, base_structure_digest=C.structure_digest(base_m.structure_encoder))
        del base_m
        health = checkpoint_health(a.ckpt)
        ck_info = {"checkpoint": str(a.ckpt), "sha256": C.sha256_file(a.ckpt), "step": meta.get("meta", {}).get("step")}
        log(f"checkpoint {a.ckpt.name}: health {health}")
        feats = load_cube_features(a.features)
    log("bit-exact check on real cube rows")
    be = bit_exact_check(threads=a.threads, processes=a.processes)
    if not bit_exact_ok(be):
        raise SystemExit(f"bit-exact check failed: {be}")
    log("scoring the cube")
    delta, stats = score_cube(branch, a.threads, a.processes, feats, smoke=a.smoke)
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=list(DC.KEY_COLS)).to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    group = (base.dataset.astype(str) + "::" + base.molecule_id.astype(str)).to_numpy()
    chans = channels_from_delta(ens4, delta, group)
    stats["channels"] = channel_stats(ens4, chans, delta, group)
    if not (stats["channels"]["rows_unchanged_bit_exact"] and stats["channels"]["control_bit_exact"]):
        raise SystemExit("rows with delta 0, or the control, do not keep the cube's value bit for bit")
    cube = work / "dev04_cube_conf"
    copy_cube(cube)
    for name, ch in chans.items():
        p_ch = work / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(ch, preserve_index=False), p_ch)
        DC.register_channel(cube, name, p_ch, source=f"{EXP} {ck_info['checkpoint']} ({name})")
    control = run_judge(cube, "conf_zero", work / "judge_control.json", no_log=True)
    res = run_judge(cube, "conf_ens4", work / "judge_primary.json", no_log=no_log)
    sec = run_judge(cube, "conf_b", work / "judge_secondary.json", no_log=no_log)
    if not a.smoke:
        shutil.copyfile(work / "judge_control.json", RESULTS / "judge_cube_dev04_control.json")
        shutil.copyfile(work / "judge_primary.json", RESULTS / "judge_cube_dev04.json")
        shutil.copyfile(work / "judge_secondary.json", RESULTS / "judge_cube_dev04_secondary_b_only.json")
    dec = apply_decision(res, control, health)
    log(f"primary (locked weights): verdict {res.get('verdict')}; Track 3 gate {'PASS' if dec['track3_gate'] else 'FAIL'}: {dec['checks']}")
    refit = None
    if not a.skip_refit:
        log("second reading: the spectral weights refit out of fold")
        refit = refit_reading(cube, health, work, no_log=no_log)
        (results / "judge_cube_dev04_refit.json").write_text(json.dumps(refit, indent=1, default=float) + "\n")
        log(f"second reading (refit): verdict {refit['verdict']}; checks {refit['checks']}")
    pick = lambda rep: {m: {s: (rep.get(m) or {}).get(s) for s in SLICES_READ} for m in MODES}  # noqa: E731
    rec = {"experiment": EXP, "smoke": a.smoke or None, "decision_rule": DECISION, "refit_rule": REFIT, "checkpoint": ck_info, "health": health,
           "bit_exact_check": be, "scoring": stats, "decision": dec,
           "side_by_side": {
               "primary_locked_weights": {"comparison": "conf_ens4 against the frozen wave_d_s4_t1a (combiner and priors frozen)",
                                          "verdict": res.get("verdict"), "checks": dec["checks"], "track3_gate": dec["track3_gate"], "slices": pick(res["report"])},
               "second_refit_out_of_fold": None if refit is None else {
                   "comparison": "conf_ens4 refit against ranker_ens4 refit, both out of fold the same way",
                   "verdict": refit["verdict"], "checks": refit["checks"], "refit_gate": refit["refit_gate"], "slices": pick(refit["report"]),
                   "with_vs_shipped": pick(refit["report_with_vs_shipped"]), "without_vs_shipped": pick(refit["report_without_vs_shipped"]),
                   "mean_oof_weights": {k: refit["arms"][k]["mean_oof_weights"] for k in ("with", "without")},
                   "shipped_weights": refit["arms"]["without"]["shipped_weights"]}},
           "secondary_b_only": {"verdict": sec.get("verdict"), "slices": pick(sec["report"])},
           "casmi_files_read": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (results / "eval_dev04.json").write_text(json.dumps(rec, indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
