"""Phase 0 of PrePool-MultiSpec (Deep Research Idea #17): is there headroom for fusing a molecule's spectra before
the encoder pools them? CPU only, 0 compute units. Reads no CASMI file.

The idea: concatenate the raw peaks of all K spectra of one molecule before the DreaMS encoder, so that attention can
link a positive-mode core to a negative-mode loss, or a low-energy intact ion to a high-energy fragment. The shipped
ranker (`ens4_AB_ema`) embeds each spectrum alone and takes the adduct-weighted mean of the cosines
(`pipeline/isomer_rank/contrastive.py`), then the `zscore_mean` of its four checkpoints.

What this script measures, on the development folds 0 to 4 (fold `external_check` left out) of the dev04 cube, the
view every reading uses (`up_to_3_spectra`):

  (a) K, the number of spectra per molecule, and the shares with both polarities, several adducts and several
      collision energies, for each development dataset, in the cube's view and in the full pools (`up_to_8_spectra`,
      `up_to_16_spectra`), and in the competition's placeholder test file (the only test file on this box).
  (b) The ranker's own reciprocal rank of the answer (its order of the cube's candidate rows, MRR@25, ties broken by
      row order as `track3_multispec_setformer` did), K = 1 against K >= 2, and both polarities against one; and the
      shipped stack's own reading (frozen baseline `wave_d_s4_t1a`, `noref` and `nolib`) on the same groups.
  (c) A heuristic ceiling: for each molecule with K >= 2, the shipped ranker on each spectrum alone (the four
      checkpoints' single-spectrum cosines, `zscore_mean`), the best of those reciprocal ranks (an oracle that knows the
      answer), against the fused ranker. Paired difference over every molecule of a slice (K = 1 adds 0). Also read
      through the judge's cube with the ranker's four columns swapped for the oracle spectrum's (`--no-log`: an
      oracle is not a candidate change and must not enter the swarm's ledger). For that read each oracle column is
      moved and scaled, per molecule, to the fused column's mean and standard deviation, so that the ranker term enters
      the stack at its shipped scale. Not a strict bound: a fused model could beat every single spectrum.
  (d) Molecules with both polarities: the ranker on each polarity's spectra alone. How often do the two put a
      different candidate at place 1, and how often is exactly one of them right?
  (e) What training data could teach a fusion: molecules of the permitted real data (`build/clean/combined.parquet`
      after every ban) with K >= 2, both polarities, several energies, several adducts; and what the simulated stores
      on this box add.

STOP RULE (written before the run; the brief's): stop the experiment at Phase 0 if BOTH
  - the ceiling of (c) on np_cho, in the ranker's own reciprocal rank (paired mean of oracle minus fused over all
    np_cho molecules), is under +0.020, AND
  - the population of (d) where exactly one polarity's ranking is right (answer at place 1) holds fewer than 40 np_cho
    molecules.
The script writes `stop_rule` into its record with both numbers and the decision. Nothing is tuned on its output.

Usage (from the worktree root; at most 4 CPU threads and 4 processes):
  nice -n 10 .venv/bin/python -I pipeline/results/track3_prepool_multispec/phase0_headroom.py --threads 4
"""
from __future__ import annotations

import argparse
import hashlib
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

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT  # noqa: E402

EXP = "track3_prepool_multispec"
RESULTS = ROOT / "pipeline" / "results" / EXP
WORK = OUT / EXP / "phase0"
CUT = 25
SEED = 20261202
STOP_CEILING = 0.020
STOP_POPULATION = 40
NP_DATASETS = DC.NP_DATASETS
DEV_DATASETS = DC.DEV_DATASETS
CKPTS: tuple[tuple[str, str], ...] = (
    ("cos_A_ema", "ranker_v2_v2_A_best_ema.pt"),
    ("cos_B_ema", "ranker_v2_v2_B_best_ema.pt"),
    ("cos_sim67", "sim67.pt"),
    ("cos_final30B", "final30B.pt"),
)
ADDUCT_TABLE = "formate_equal"  # the shipped ens4 (CURRENT.md: adduct_weights = formate_equal)
SLICES = ("np_0_4", "np_cho", "enveda_0_4", "timsbench")
PLACEHOLDER_TEST = INPUTS.parent / "data" / "competition" / "test.parquet"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def polarity_of(adduct: Any, mode: Any = None) -> str:
    a = str(adduct or "").strip()
    if a.endswith("+"):
        return "pos"
    if a.endswith("-"):
        return "neg"
    m = str(mode or "").lower()
    return "pos" if m.startswith("pos") else ("neg" if m.startswith("neg") else "unknown")


def energy_tag(ev: Any) -> str:
    """A spectrum's collision energies as one tag ('20', '20,40,60'); '' when unknown."""
    if ev is None:
        return ""
    try:
        vals = sorted({round(float(x), 1) for x in ev if x is not None and np.isfinite(float(x))})
    except TypeError:
        return ""
    return ",".join(f"{v:g}" for v in vals)


def rr_at_cut(place: np.ndarray) -> np.ndarray:
    place = np.asarray(place, dtype=np.float64)
    return np.where(np.isfinite(place) & (place >= 1) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)


def answer_place(scores: np.ndarray, is_ans: np.ndarray) -> float:
    """The answer's 1-based place in descending order of `scores` (NaN last; ties by row order, mergesort), NaN when the
    molecule's rows hold no answer. The same rule as `track3_multispec_setformer`'s standalone table."""
    if not is_ans.any():
        return float("nan")
    s = np.where(np.isfinite(scores), scores, -1e18)
    order = np.argsort(-s, kind="mergesort")
    hits = np.flatnonzero(is_ans[order])
    return float(hits[0] + 1)


def top_row(scores: np.ndarray) -> int:
    s = np.where(np.isfinite(scores), scores, -1e18)
    return int(np.argsort(-s, kind="mergesort")[0])


def boot_mean_ci(x: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> list[float]:
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    if np.all(np.abs(x - x[0]) <= 1e-15):
        return [round(float(x[0]), 4), round(float(x[0]), 4)]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s:s + k] = x[rng.integers(0, len(x), size=(k, len(x)))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def group_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = SEED) -> dict[str, Any]:
    """Unpaired: mean(b) - mean(a), bootstrap 95% interval (each group resampled on its own)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    out: dict[str, Any] = {"n_a": int(len(a)), "n_b": int(len(b))}
    if len(a) == 0 or len(b) == 0:
        return out
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        d[s:s + k] = b[rng.integers(0, len(b), size=(k, len(b)))].mean(1) - a[rng.integers(0, len(a), size=(k, len(a)))].mean(1)
    out.update({"mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4), "diff_b_minus_a": round(float(b.mean() - a.mean()), 4),
                "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]})
    return out


# ----------------------------------------------------------------------------------------------------------- (a)


def k_stats(meta: pd.DataFrame) -> dict[str, Any]:
    """`meta`: one row per spectrum with molecule_id, polarity, adduct, etag. Per-molecule K and shares."""
    if meta.empty:
        return {"molecules": 0}
    g = meta.groupby("molecule_id", sort=False)
    k = g.size()
    pol = g["polarity"].agg(lambda s: frozenset(x for x in s if x in ("pos", "neg")))
    add = g["adduct"].agg(lambda s: frozenset(str(x) for x in s if x))
    en = g["etag"].agg(lambda s: frozenset(x for x in s if x))
    env = g["etag"].agg(lambda s: frozenset(v for x in s if x for v in x.split(",")))
    n = len(k)
    hist = k.value_counts().sort_index()
    return {
        "molecules": int(n),
        "spectra": int(k.sum()),
        "mean_k": round(float(k.mean()), 3),
        "k_hist": {str(int(i)): int(v) for i, v in hist.items()},
        "share_k_ge_2": round(float((k >= 2).mean()), 4),
        "share_both_polarities": round(float((pol.map(len) == 2).mean()), 4),
        "share_several_adducts": round(float((add.map(len) >= 2).mean()), 4),
        "share_several_energy_settings": round(float((en.map(len) >= 2).mean()), 4),
        "share_several_energy_values": round(float((env.map(len) >= 2).mean()), 4),
        "share_energy_unknown_all": round(float((en.map(len) == 0).mean()), 4),
        "n_both_polarities": int((pol.map(len) == 2).sum()),
        "n_several_adducts": int((add.map(len) >= 2).sum()),
        "n_several_energy_settings": int((en.map(len) >= 2).sum()),
    }


def part_a(cube_mols: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"definition": {
        "K": "spectra of one molecule in the view's query file",
        "several_energy_settings": "at least two distinct collision-energy lists among the molecule's spectra (a merged "
                                   "spectrum such as [20, 40, 60] is one setting); unknown energies do not count",
        "several_energy_values": "at least two distinct energy values over all of the molecule's spectra",
        "folds": "0 to 4 (external_check left out); the cube's view keeps only the cube's molecules (never-seen "
                 "molecules of Public natural products and GNPS timsTOF stress, all of Enveda and TIMS Bench)",
    }}
    dev_ids = set(cube_mols.loc[cube_mols.fold.astype(str) != "external_check", "molecule_id"].astype(str))
    for ds in DEV_DATASETS:
        DC.assert_no_casmi([ds])
        e = catalog.entry(ds)
        splits = pd.read_parquet(e["splits"], columns=["case_id", "fold"])
        fold0_4 = set(splits.loc[splits.fold.astype(str) != "external_check", "case_id"].astype(str))
        res: dict[str, Any] = {}
        for view in ("up_to_3_spectra", "up_to_8_spectra", "up_to_16_spectra"):
            name = view + ("__conditional_adducts" if ds == "timsbench_plant_standards" else "")
            q = pq.read_table(e["queries"][name], columns=["molecule_id", "adduct", "ionization_mode", "collision_energy_ev"]).to_pandas()
            q["molecule_id"] = q["molecule_id"].astype(str)
            q = q[q.molecule_id.isin(fold0_4)]
            q["polarity"] = [polarity_of(a, m) for a, m in zip(q.adduct, q.ionization_mode)]
            q["etag"] = [energy_tag(v) for v in q.collision_energy_ev]
            res[f"{view}_all_folds_0_4"] = k_stats(q)
            if view == "up_to_3_spectra":
                res["up_to_3_spectra_cube_molecules"] = k_stats(q[q.molecule_id.isin(dev_ids)])
        out[ds] = res
        log(f"  (a) {ds}: up_to_3 cube K mean {res['up_to_3_spectra_cube_molecules'].get('mean_k')}, "
            f"up_to_16 K mean {res['up_to_16_spectra_all_folds_0_4'].get('mean_k')}")
    # the competition's placeholder test file: read with a parser, metadata columns only
    t = pq.read_table(PLACEHOLDER_TEST, columns=["molecule_id", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev"]).to_pandas()
    t["polarity"] = [polarity_of(a, m) for a, m in zip(t.adduct, t.ionization_mode)]
    t["etag"] = [energy_tag(v) for v in t.collision_energy_ev]
    st = k_stats(t)
    st["instrument_types"] = {str(k): int(v) for k, v in t.instrument_type.value_counts().items()}
    st["energy_settings_top"] = {str(k): int(v) for k, v in t.etag.value_counts().head(8).items()}
    st["sha256"] = sha256_file(PLACEHOLDER_TEST)
    st["note"] = ("the placeholder test.parquet on this box (data/README.md: 1,213 rows of the enveda-180 training library, "
                  "400 molecules). The hidden test file is not visible; no repository record measures its K. The board probes "
                  "(pipeline/results/board_probes/) read places, not spectra counts.")
    out["placeholder_test_file"] = st
    return out


# --------------------------------------------------------------------------------------- per-spectrum cosines


def pair_cosines(base: pd.DataFrame, cube_mols: pd.DataFrame, threads: int, processes: int) -> dict[str, Any]:
    """Every (candidate row, query spectrum) cosine of the four ens4 checkpoints, for the NP datasets' dev-fold molecules,
    with the production code (`contrastive.cosines(..., pairs=True)`, adduct weights `formate_equal`)."""
    from pipeline.isomer_rank import contrastive, stage
    keep = cube_mols[(cube_mols.dataset.isin(NP_DATASETS)) & (cube_mols.fold.astype(str) != "external_check")]
    out: dict[str, Any] = {"datasets": {}}
    rankers = {}
    for col, fname in CKPTS:
        rankers[col] = contrastive.Ranker(INPUTS / "isomer_rank" / "ranker" / fname, threads=threads, device="cpu", log=log)
    out["checkpoints"] = {col: {"file": fname, "sha256": rankers[col].sha256} for col, fname in CKPTS}
    for ds in NP_DATASETS:
        mols = sorted(keep.loc[keep.dataset == ds, "molecule_id"].astype(str).unique().tolist())
        sel = (base.dataset == ds) & base.molecule_id.isin(mols)
        rows = np.flatnonzero(sel.to_numpy())
        sub = base.iloc[rows]
        pos = {m: i for i, m in enumerate(mols)}
        mol = sub.molecule_id.map(pos).to_numpy(np.int64)
        uniq, kc = np.unique(sub.smiles.astype(str).to_numpy(), return_inverse=True)
        spath = DC._spectra_parquet_for(ds)
        spec = stage.read_spectra(spath, mols, ranker_columns=True)
        res_ds: dict[str, Any] = {"rows": rows, "mol": mol, "mols": mols, "spec": spec, "spectra_file": str(spath),
                                  "spectra_sha256": sha256_file(spath)}
        for col, _ in CKPTS:
            t0 = time.time()
            # a cache of this computation in this worktree's build/ (npz, no pickle), keyed by the checkpoint, the
            # spectra file and the rows, so that a rerun after a later failure does not embed everything again
            tag = hashlib.sha256((rankers[col].sha256 + res_ds["spectra_sha256"] + ADDUCT_TABLE).encode() + rows.tobytes() + kc.astype(np.int64).tobytes()).hexdigest()[:16]
            cache = WORK / f"pairs_{ds}_{col}_{tag}.npz"
            if cache.exists():
                z = np.load(cache, allow_pickle=False)
                res_ds[col] = {k: z[k] for k in ("cosine", "pair_cosine", "pair_offsets", "finite")}
                log(f"  {ds} {col}: {len(rows):,} rows read from {cache.name}")
                continue
            r = contrastive.cosines(rankers[col], mol, kc.astype(np.int64), lambda c, u=uniq: [u[int(i)] for i in c], spec, len(mols),
                                    weights=ADDUCT_TABLE, processes=processes, pairs=True, log=lambda *a: None)
            res_ds[col] = {"cosine": r["cosine"], "pair_cosine": r["pair_cosine"], "pair_offsets": r["pair_offsets"],
                           "finite": np.isfinite(r["query_vectors"]).all(axis=1)}
            np.savez(cache, **res_ds[col])
            log(f"  {ds} {col}: {len(rows):,} rows, {len(spec['mol']):,} spectra, {time.time() - t0:.0f} s")
        out["datasets"][ds] = res_ds
    return out


def molecule_spectra(spec: dict, n_mol: int) -> list[np.ndarray]:
    smol = np.asarray(spec["mol"], np.int64)
    order = np.argsort(smol, kind="stable")
    per = np.bincount(smol, minlength=n_mol)
    first = np.r_[0, np.cumsum(per)]
    return [order[first[m]:first[m + 1]] for m in range(n_mol)]


def match_scale(new: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """`new` moved and scaled to `ref`'s mean and sample std (one molecule's rows): the order of `new` is kept and the
    ranker term enters the stack at the fused cosine's scale (the variance stays locked for the oracle read)."""
    new = np.asarray(new, np.float64)
    ref = np.asarray(ref, np.float64)
    fin = np.isfinite(new) & np.isfinite(ref)
    if fin.sum() < 2:
        return new
    sn, sr = new[fin].std(ddof=1), ref[fin].std(ddof=1)
    if sn <= 1e-12 or sr <= 1e-12:
        return new
    return ref[fin].mean() + (new - new[fin].mean()) * (sr / sn)


def zscore_combine(parts: list[np.ndarray], mol: np.ndarray, n_mol: int) -> np.ndarray:
    """The shipped `zscore_mean` of the checkpoints, then the shipped fill of missing cosines."""
    from pipeline.isomer_rank import scorers
    z = scorers.combine_checkpoint_cosines(parts, mol, mode="zscore_mean")
    z, _, _ = scorers.fill_missing_cosines(z, mol, n_mol)
    return z


# ------------------------------------------------------------------------------------------------ (b), (c), (d)


def per_molecule_tables(pc: dict[str, Any], base: pd.DataFrame, ens4: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, np.ndarray]]:
    """Per molecule: K, polarity set, fused / oracle / per-polarity places. Per spectrum: single-spectrum place. Also
    the oracle channel's four columns (for the judge) and the parity of the recomputed fused cosines with the cube."""
    from pipeline.isomer_rank import contrastive
    w_tab = contrastive.resolve_adduct_weights(ADDUCT_TABLE)
    is_ans_all = base["is_answer"].to_numpy(bool)
    keys_all = base["key"].astype(str).to_numpy()
    oracle_cols = {col: ens4[col].to_numpy(np.float64).copy() for col, _ in CKPTS}
    polor_cols = {col: ens4[col].to_numpy(np.float64).copy() for col, _ in CKPTS}
    refused_cols = {col: ens4[col].to_numpy(np.float64).copy() for col, _ in CKPTS}
    parity: dict[str, Any] = {}
    mrows: list[dict[str, Any]] = []
    srows: list[dict[str, Any]] = []
    for ds, d in pc["datasets"].items():
        rows, mol, mols, spec = d["rows"], d["mol"], d["mols"], d["spec"]
        n_mol = len(mols)
        spec_of = molecule_spectra(spec, n_mol)
        has_peaks = np.diff(spec["off"]) > 0
        adducts = list(spec["adduct"])
        pols = np.array([polarity_of(a) for a in adducts])
        etags = [energy_tag(e) for e in spec["energies"]]
        wts = contrastive.adduct_weights(adducts, ADDUCT_TABLE)
        # parity of the recomputed fused per-checkpoint cosines with the cube's channel
        for col, _ in CKPTS:
            ref = ens4[col].to_numpy(np.float64)[rows]
            got = d[col]["cosine"]
            both = np.isfinite(ref) & np.isfinite(got)
            parity.setdefault(col, {"max_abs_diff": 0.0, "n_rows": 0, "nan_mismatch": 0})
            parity[col]["max_abs_diff"] = max(parity[col]["max_abs_diff"], float(np.max(np.abs(ref[both] - got[both]))) if both.any() else 0.0)
            parity[col]["n_rows"] += int(len(rows))
            parity[col]["nan_mismatch"] += int((np.isfinite(ref) != np.isfinite(got)).sum())
            refused_cols[col][rows] = got
        fused_re = zscore_combine([d[col]["cosine"] for col, _ in CKPTS], mol, n_mol)
        fused_cube = ens4["cos_ens4_zscore_mean"].to_numpy(np.float64)[rows]
        # rows of each molecule
        r_order = np.argsort(mol, kind="stable")
        r_per = np.bincount(mol, minlength=n_mol)
        r_first = np.r_[0, np.cumsum(r_per)]
        # single-spectrum cosines per checkpoint: (rows, K_m) blocks; pair_offsets index row-major per row
        for m in range(n_mol):
            rr_idx = r_order[r_first[m]:r_first[m + 1]]  # positions within this dataset's rows
            if len(rr_idx) == 0:  # a molecule of the cube without candidate rows: nothing to rank
                mrows.append({"dataset": ds, "molecule_id": mols[m], "K": int(len(spec_of[m])), "n_rows": 0})
                continue
            sp = spec_of[m]
            K = len(sp)
            gl = rows[rr_idx]  # global cube rows
            ans = is_ans_all[gl]
            place_fused = answer_place(fused_cube[rr_idx], ans)
            place_fused_re = answer_place(fused_re[rr_idx], ans)
            used = contrastive.used_spectra(has_peaks[sp], np.all([d[col]["finite"][sp] for col, _ in CKPTS], axis=0))
            single_places = []
            single_cols: list[dict[str, np.ndarray]] = []
            for j in range(K):
                per_ck = {}
                for col, _ in CKPTS:
                    po = d[col]["pair_offsets"]
                    pcos = d[col]["pair_cosine"]
                    per_ck[col] = pcos[po[rr_idx] + j].astype(np.float64)
                z = zscore_combine([per_ck[c] for c, _ in CKPTS], np.zeros(len(rr_idx), np.int64), 1)
                pl = answer_place(z, ans)
                single_places.append(pl)
                single_cols.append(per_ck)
                srows.append({"dataset": ds, "molecule_id": mols[m], "slot": j, "adduct": adducts[sp[j]], "polarity": pols[sp[j]],
                              "energy": etags[sp[j]], "has_peaks": bool(has_peaks[sp[j]]), "used": bool(used[j]),
                              "n_peaks": int(spec["off"][sp[j] + 1] - spec["off"][sp[j]]), "place_single": pl,
                              "top_key_single": keys_all[gl[top_row(z)]]})
            # oracle: the best single spectrum among the used ones (K >= 2 only; K = 1 keeps the fused value)
            place_oracle = place_fused
            oracle_slot = -1
            if K >= 2:
                cand = [j for j in range(K) if used[j]] or list(range(K))
                best_j = min(cand, key=lambda j: (np.inf if not np.isfinite(single_places[j]) else single_places[j], j))
                if np.isfinite(single_places[best_j]) and (not np.isfinite(place_fused) or single_places[best_j] < place_fused):
                    place_oracle = single_places[best_j]
                    oracle_slot = best_j
                    for col, _ in CKPTS:
                        oracle_cols[col][gl] = match_scale(single_cols[best_j][col], d[col]["cosine"][rr_idx])
            # per polarity
            pset = sorted({pols[s] for s, u in zip(sp, used) if u and pols[s] in ("pos", "neg")})
            pol_res: dict[str, Any] = {}
            if len(pset) == 2:
                for p in ("pos", "neg"):
                    js = [j for j in range(K) if used[j] and pols[sp[j]] == p]
                    w = wts[sp[js]]
                    per_ck = {}
                    for col, _ in CKPTS:
                        po = d[col]["pair_offsets"]
                        pcos = d[col]["pair_cosine"]
                        sims = np.stack([pcos[po[rr_idx] + j] for j in js])
                        per_ck[col] = contrastive.weighted_mean(sims, w)
                    z = zscore_combine([per_ck[c] for c, _ in CKPTS], np.zeros(len(rr_idx), np.int64), 1)
                    pol_res[p] = {"place": answer_place(z, ans), "top_key": keys_all[gl[top_row(z)]], "cols": per_ck}
                best_p = min(("pos", "neg"), key=lambda p: (np.inf if not np.isfinite(pol_res[p]["place"]) else pol_res[p]["place"]))
                if np.isfinite(pol_res[best_p]["place"]) and (not np.isfinite(place_fused) or pol_res[best_p]["place"] < place_fused):
                    for col, _ in CKPTS:
                        polor_cols[col][gl] = match_scale(pol_res[best_p]["cols"][col], d[col]["cosine"][rr_idx])
            mrows.append({
                "dataset": ds, "molecule_id": mols[m], "K": K, "K_used": int(used.sum()),
                "polarities": ",".join(pset), "n_adducts": len({adducts[s] for s in sp}),
                "n_energy_settings": len({etags[s] for s in sp if etags[s]}),
                "has_answer_row": bool(ans.any()),
                "place_fused": place_fused, "place_fused_recomputed": place_fused_re,
                "place_oracle_single": place_oracle, "oracle_slot": oracle_slot,
                "place_best_single_any": float(np.nanmin(single_places)) if np.isfinite(single_places).any() else float("nan"),
                "place_pos_only": pol_res.get("pos", {}).get("place", np.nan), "place_neg_only": pol_res.get("neg", {}).get("place", np.nan),
                "top_key_pos": pol_res.get("pos", {}).get("top_key", ""), "top_key_neg": pol_res.get("neg", {}).get("top_key", ""),
                "top_key_fused": keys_all[gl[top_row(fused_cube[rr_idx])]],
            })
        log(f"  per-molecule tables: {ds} done ({n_mol} molecules)")
    for col in parity:
        parity[col]["max_abs_diff"] = float(f"{parity[col]['max_abs_diff']:.3e}")
    chans = {"oracle_single": oracle_cols, "oracle_polarity": polor_cols, "refused": refused_cols}
    return pd.DataFrame(mrows), pd.DataFrame(srows), parity, chans


def slice_masks(cube_mols: pd.DataFrame, mt: pd.DataFrame) -> dict[str, np.ndarray]:
    from pipeline.evaluation.judge import build_slice_masks
    masks = build_slice_masks(cube_mols, tier="dev04")
    key = (cube_mols.dataset.astype(str) + "::" + cube_mols.molecule_id.astype(str)).to_numpy()
    idx = {k: i for i, k in enumerate(key)}
    pos = np.array([idx[f"{d}::{m}"] for d, m in zip(mt.dataset, mt.molecule_id)])
    return {s: masks[s][pos] for s in (*SLICES, "np_chno", "np_both_polarities")}


def part_b(mt: pd.DataFrame, masks: dict[str, np.ndarray], baseline: pd.DataFrame) -> dict[str, Any]:
    rr_f = rr_at_cut(mt.place_fused.to_numpy())
    out: dict[str, Any] = {"definition": "ranker's own MRR@25 over the cube's candidate rows of each molecule (cos_ens4_zscore_mean); "
                           "stack_noref / stack_nolib: the frozen baseline wave_d_s4_t1a's own per-molecule reciprocal rank"}
    for s in SLICES:
        mk = masks[s]
        k1 = mk & (mt.K.to_numpy() == 1)
        k2 = mk & (mt.K.to_numpy() >= 2)
        both = mk & (mt.polarities.to_numpy() == "neg,pos")
        single = mk & (mt.polarities.to_numpy() != "neg,pos")
        res: dict[str, Any] = {"n": int(mk.sum()), "ranker_mrr": round(float(rr_f[mk].mean()), 4) if mk.any() else None}
        for lab, col in (("ranker", None), ("stack_noref", "rr_noref"), ("stack_nolib", "rr_nolib")):
            v = rr_f if col is None else baseline[col].to_numpy(np.float64)
            res[f"{lab}_k1_vs_k2"] = group_diff(v[k1], v[k2])
            res[f"{lab}_single_vs_both_polarities"] = group_diff(v[single], v[both])
            lost = 1.0 - v[mk]
            res[f"{lab}_share_of_lost_score_in_k_ge_2"] = round(float(lost[(mt.K.to_numpy() >= 2)[mk]].sum() / max(lost.sum(), 1e-12)), 4)
            res[f"{lab}_share_of_lost_score_in_both_polarities"] = round(float(lost[(mt.polarities.to_numpy() == "neg,pos")[mk]].sum() / max(lost.sum(), 1e-12)), 4)
            res[f"{lab}_top1_k1"] = round(float((v[k1] >= 1.0 - 1e-12).mean()), 4) if k1.any() else None
            res[f"{lab}_top1_k2"] = round(float((v[k2] >= 1.0 - 1e-12).mean()), 4) if k2.any() else None
        res["share_k_ge_2"] = round(float(k2.sum() / max(mk.sum(), 1)), 4)
        res["share_both_polarities"] = round(float(both.sum() / max(mk.sum(), 1)), 4)
        out[s] = res
    return out


def part_c(mt: pd.DataFrame, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    from pipeline.evaluation.judge import paired_boot
    pf, po = mt.place_fused.to_numpy(np.float64), mt.place_oracle_single.to_numpy(np.float64)
    out: dict[str, Any] = {"definition": "paired over every molecule of the slice: oracle (best used single spectrum's ranker-own place, "
                           "kept only when better than the fused place) minus fused; K = 1 molecules add 0. Heuristic ceiling, "
                           "not a strict bound."}
    for s in SLICES:
        mk = masks[s]
        k2 = mk & (mt.K.to_numpy() >= 2)
        out[s] = {"all_molecules": paired_boot(rr_at_cut(pf[mk]), rr_at_cut(po[mk]), pf[mk], po[mk]),
                  "k_ge_2_only": paired_boot(rr_at_cut(pf[k2]), rr_at_cut(po[k2]), pf[k2], po[k2])}
        # how often fusing loses to its own best single spectrum, and how often fusing beats every single spectrum
        bs = mt.place_best_single_any.to_numpy(np.float64)[k2]
        f = pf[k2]
        out[s]["k_ge_2_fused_better_than_every_single"] = int(np.sum(np.isfinite(f) & (~np.isfinite(bs) | (f < bs))))
        out[s]["k_ge_2_fused_worse_than_best_single"] = int(np.sum(np.isfinite(bs) & (~np.isfinite(f) | (bs < f))))
        out[s]["k_ge_2_fused_equal_best_single"] = int(np.sum((np.isfinite(bs) & np.isfinite(f) & (bs == f)) | (~np.isfinite(bs) & ~np.isfinite(f))))
    return out


def part_d(mt: pd.DataFrame, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    from pipeline.evaluation.judge import paired_boot
    out: dict[str, Any] = {"definition": "molecules with used spectra of both polarities; each polarity's ranking is the shipped ranker "
                           "over that polarity's spectra alone (formate_equal weighted mean per checkpoint, then zscore_mean). "
                           "'right' = the answer at place 1"}
    dual = mt.polarities.to_numpy() == "neg,pos"
    pp, pn, pf = (mt[c].to_numpy(np.float64) for c in ("place_pos_only", "place_neg_only", "place_fused"))
    for s in SLICES:
        mk = masks[s] & dual
        rp, rn, rf = pp[mk] == 1, pn[mk] == 1, pf[mk] == 1
        disagree = (mt.top_key_pos.to_numpy()[mk] != mt.top_key_neg.to_numpy()[mk])
        one = rp ^ rn
        best_pol = np.fmin(pp[mk], pn[mk])
        oracle_pol = np.where(np.isfinite(best_pol) & (~np.isfinite(pf[mk]) | (best_pol < pf[mk])), best_pol, pf[mk])
        out[s] = {
            "n_dual": int(mk.sum()),
            "top1_disagree": int(disagree.sum()),
            "exactly_one_polarity_right": int(one.sum()),
            "exactly_one_right_pos": int((rp & ~rn).sum()), "exactly_one_right_neg": int((rn & ~rp).sum()),
            "both_right": int((rp & rn).sum()), "neither_right": int((~rp & ~rn).sum()),
            "fused_right_when_exactly_one_right": int((one & rf).sum()),
            "fused_right_when_neither_right": int((~rp & ~rn & rf).sum()),
            "fused_wrong_when_both_right": int((rp & rn & ~rf).sum()),
            "pos_only_mrr": round(float(rr_at_cut(pp[mk]).mean()), 4) if mk.any() else None,
            "neg_only_mrr": round(float(rr_at_cut(pn[mk]).mean()), 4) if mk.any() else None,
            "fused_mrr": round(float(rr_at_cut(pf[mk]).mean()), 4) if mk.any() else None,
            "polarity_oracle_vs_fused": paired_boot(rr_at_cut(pf[mk]), rr_at_cut(oracle_pol), pf[mk], oracle_pol),
        }
    return out


# ----------------------------------------------------------------------------------------------------------- (e)


def part_e() -> dict[str, Any]:
    from pipeline.flare.data import build_banned_key_set, verify_banned_keys_cover_holdouts
    from pipeline.isomer_rank.featurise import ADDUCT_VOCAB
    frozen = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
    dev_keys: set[str] = set()
    for ds in DEV_DATASETS:  # every answer of the four development datasets, every fold, both keys
        DC.assert_no_casmi([ds])
        ans = catalog.answers(ds)
        for c in ("metric_key", "plain_ik14"):
            dev_keys |= {str(k).strip() for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
    banned, counts = build_banned_key_set(frozen, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    cover = verify_banned_keys_cover_holdouts(banned, frozen_dir=frozen)
    b14 = {k[:14] for k in banned if len(k) >= 14}
    cols = ["inchikey", "inchikey14", "molecular_formula", "ionization_mode", "adduct", "collision_energy_ev", "instrument_class", "ingest_lib"]
    t = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols).to_pandas()
    n_rows = len(t)
    ik = t.inchikey.fillna("").astype(str)
    ik14 = t.inchikey14.fillna("").astype(str)
    bad = ik.isin(banned) | ik.str[:14].isin(b14) | ik14.isin(b14)
    t = t[~bad & t.adduct.isin(set(ADDUCT_VOCAB) - {"unknown"})].copy()
    t["block"] = t.inchikey14.fillna(t.inchikey.astype(str).str[:14]).astype(str)
    t["polarity"] = [polarity_of(a, m) for a, m in zip(t.adduct, t.ionization_mode)]
    t["etag"] = [energy_tag(v) for v in t.collision_energy_ev]
    t["molecule_id"] = t["block"]
    t["cho"] = [DC.element_class_of(f) == "CHO" for f in t.molecular_formula]
    real = {"all": k_stats(t[["molecule_id", "polarity", "adduct", "etag"]])}
    tt = t[t.instrument_class.astype(str) == "timsTOF"]
    real["timsTOF_only"] = k_stats(tt[["molecule_id", "polarity", "adduct", "etag"]])
    cho_blocks = set(t.loc[t.cho, "block"])
    real["CHO"] = k_stats(t[t.block.isin(cho_blocks)][["molecule_id", "polarity", "adduct", "etag"]])
    real["e180_only"] = k_stats(t[t.ingest_lib.astype(str).str.contains("180")][["molecule_id", "polarity", "adduct", "etag"]])
    out: dict[str, Any] = {"bans": {**counts, "dev_answer_keys_all_folds_both_keys": len(dev_keys), "banned_blocks14": len(b14),
                                    "holdout_cover": cover},
                           "real_rows_read": int(n_rows), "real_rows_banned": int(bad.sum()), "real_rows_kept": int(len(t)),
                           "real": real, "ingest_libs_kept": {str(k): int(v) for k, v in t.ingest_lib.value_counts().head(20).items()}}
    # simulated stores on this box
    sim: dict[str, Any] = {}
    v1_keys: dict[str, set[str]] = {}
    for e in ("MH_20eV", "MH_35eV", "MH_60eV"):
        ks: set[str] = set()
        for p in sorted((INPUTS / "glacier" / "simulations" / e).glob("part-*.parquet")):
            tb = pq.read_table(p, columns=["molecule_key", "error"])
            err = tb.column("error").to_pylist()
            ks.update(k for k, er in zip(tb.column("molecule_key").to_pylist(), err) if k and not er)
        v1_keys[e] = {k for k in ks if k[:14] not in b14}
        sim[f"glacier_v1_{e}"] = {"structures_after_bans": len(v1_keys[e]), "banned": len(ks) - len(v1_keys[e])}
    all3 = v1_keys["MH_20eV"] & v1_keys["MH_35eV"] & v1_keys["MH_60eV"]
    sim["glacier_v1_all_three_energies"] = len(all3)
    neg_keys: set[str] = set()
    for sub in ("MH_neg", "MCl_neg", "MFormate_neg"):
        ks = set()
        for p in sorted((INPUTS / "glacier_v2" / "simulations_neg" / sub).rglob("part-*.parquet")):
            tb = pq.read_table(p, columns=["molecule_key", "error"])
            ks.update(k for k, er in zip(tb.column("molecule_key").to_pylist(), tb.column("error").to_pylist()) if k and not er)
        kept = {k for k in ks if k[:14] not in b14}
        sim[f"glacier_v2_neg_{sub}"] = {"structures": len(ks), "after_bans": len(kept)}
        neg_keys |= kept
    sim["glacier_v2_neg_any_after_bans"] = len(neg_keys)
    sim["v1_pos_three_energies_and_v2_neg_after_bans"] = len(all3 & neg_keys)
    sim["note"] = ("GLACIER v1 (glacier_msg.ckpt, QTOF, [M+H]+) at 20/35/60 eV over the annotated-structure population; the GLACIER v2 "
                   "negative stores are the shipped scorer's simulation caches of candidate structures (timsTOF), not a training set. "
                   "The 814k simulated set of the research report (the simulation factory's timsTOF positive + negative + formate "
                   "spectra) is not on this box.")
    out["simulated"] = sim
    return out


# ------------------------------------------------------------------------------------------- the judge's cube read


def judge_oracle(chans: dict[str, dict[str, np.ndarray]], ens4: pd.DataFrame, cube_copy: Path) -> dict[str, Any]:
    """Register the oracle channels in a writable copy of the cube in this worktree's build/ and read them with the
    judge (`--no-log`). `refused` (the recomputed fused cosines) is the control: it must read 0 against the baseline."""
    if cube_copy.exists():
        shutil.rmtree(cube_copy)
    cube_copy.mkdir(parents=True)
    for p in DEV04_CUBE.rglob("*"):
        rel = p.relative_to(DEV04_CUBE)
        if p.is_dir():
            (cube_copy / rel).mkdir(parents=True, exist_ok=True)
        else:
            (cube_copy / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, cube_copy / rel)
    out: dict[str, Any] = {}
    keys = ens4[list(DC.KEY_COLS)].copy()
    for name, cols in chans.items():
        df = keys.copy()
        for c, v in cols.items():
            df[c] = v
        tmp = WORK / f"chan_{name}.parquet"
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp)
        DC.register_channel(cube_copy, name, tmp, source=f"{EXP} phase0 {name}")
        rc = [[name, c] for c, _ in CKPTS]
        jp = WORK / f"judge_{name}.json"
        cmd = [sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "cube", "--cube", str(cube_copy), "--tier", "dev04",
               "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a", "--modes", "noref,nolib", "--override", f"ranker_cols={json.dumps(rc)}",
               "--override", f"name=phase0_{name}", "--no-log", "--out-json", str(jp)]
        log("  judge: " + " ".join(cmd[2:]))
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"judge failed for {name}: {r.stderr[-2000:]}")
        res = json.loads(jp.read_text())
        rec = {"verdict_if_it_were_a_change": res["verdict"]}
        for mode in ("noref", "nolib"):
            rep = res["report"].get(mode, {})
            rec[mode] = {s: {k: rep.get(s, {}).get(k) for k in ("n", "base", "variant", "diff", "ci95", "better", "worse", "top1_base", "top1_var")}
                         for s in (*SLICES, "np_chno", "np_both_polarities")}
        out[name] = rec
        shutil.copyfile(jp, RESULTS / f"phase0_judge_{name}.json")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, default=4, help="torch threads (at most 4)")
    ap.add_argument("--processes", type=int, default=4, help="fingerprint processes (at most 4)")
    ap.add_argument("--skip-e", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="debug: N molecules per NP dataset, no judge, no (e), output under build/ only")
    a = ap.parse_args(argv)
    if a.threads > 4 or a.processes > 4:  # the brief: at most 4 processes
        raise SystemExit("the brief allows at most 4 threads and 4 processes")
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    t_start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    DC.assert_no_casmi(json.loads((DEV04_CUBE / "manifest.json").read_text())["datasets"])
    cube_mols = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "is_answer", "in_shortlist"]).to_pandas()
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    assert (ens4[list(DC.KEY_COLS)].astype(str).to_numpy() == base[list(DC.KEY_COLS)].astype(str).to_numpy()).all()
    baseline_pm = pq.read_table(DEV04_CUBE / "baselines" / "wave_d_s4_t1a_per_mol.parquet").to_pandas()
    record: dict[str, Any] = {"experiment": EXP, "phase": 0, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "cube": str(DEV04_CUBE), "cube_manifest_sha256": sha256_file(DEV04_CUBE / "manifest.json"),
                              "casmi_files_read": 0, "compute_units": 0}
    log("(a) K per molecule")
    record["a_k_per_molecule"] = part_a(cube_mols)
    log("per-spectrum cosines of the four ens4 checkpoints (NP datasets, folds 0 to 4)")
    if a.smoke:
        keep_ids = set()
        for ds in NP_DATASETS:
            ids = cube_mols.loc[(cube_mols.dataset == ds) & (cube_mols.fold.astype(str) != "external_check"), "molecule_id"]
            keep_ids |= {f"{ds}::{m}" for m in sorted(ids.astype(str))[: a.smoke]}
        km = (cube_mols.dataset.astype(str) + "::" + cube_mols.molecule_id.astype(str)).isin(keep_ids) | ~cube_mols.dataset.isin(NP_DATASETS)
        pc = pair_cosines(base, cube_mols[km], a.threads, a.processes)
    else:
        pc = pair_cosines(base, cube_mols, a.threads, a.processes)
    record["checkpoints"] = pc["checkpoints"]
    record["spectra_files"] = {ds: {"path": d["spectra_file"], "sha256": d["spectra_sha256"]} for ds, d in pc["datasets"].items()}
    mt, st, parity, chans = per_molecule_tables(pc, base, ens4)
    record["parity_recomputed_vs_cube"] = parity
    mt.to_parquet(WORK / "per_molecule.parquet", index=False)
    st.to_parquet(WORK / "per_spectrum.parquet", index=False)
    pf, pr = mt.place_fused.to_numpy(np.float64), mt.place_fused_recomputed.to_numpy(np.float64)
    record["parity_recomputed_vs_cube"]["ens4_place_equal_share"] = round(float(np.mean((pf == pr) | (~np.isfinite(pf) & ~np.isfinite(pr)))), 5)
    # align the baseline to mt
    bidx = {f"{d}::{m}": i for i, (d, m) in enumerate(zip(cube_mols.dataset, cube_mols.molecule_id))}
    bl = baseline_pm.iloc[[bidx[f"{d}::{m}"] for d, m in zip(mt.dataset, mt.molecule_id)]].reset_index(drop=True)
    masks = slice_masks(cube_mols, mt)
    record["slices_n"] = {s: int(v.sum()) for s, v in masks.items()}
    log("(b) where the ranker loses, by K and by polarity")
    record["b_where_the_ranker_loses"] = part_b(mt, masks, bl)
    log("(c) the best-single-spectrum oracle")
    record["c_single_spectrum_oracle"] = part_c(mt, masks)
    log("(d) complementary evidence across polarities")
    record["d_cross_polarity"] = part_d(mt, masks)
    if not a.smoke:
        log("(c, d) through the judge's cube (oracles; --no-log)")
        record["c_d_judge_cube_oracles"] = judge_oracle(chans, ens4, OUT / EXP / "dev04_cube_phase0")
    if not a.skip_e and not a.smoke:
        log("(e) training data that could teach a fusion")
        record["e_training_data"] = part_e()
    ceiling = float(record["c_single_spectrum_oracle"]["np_cho"]["all_molecules"]["diff"])
    pop = int(record["d_cross_polarity"]["np_cho"]["exactly_one_polarity_right"])
    stop = (ceiling < STOP_CEILING) and (pop < STOP_POPULATION)
    record["stop_rule"] = {"rule": f"stop if ceiling_c_np_cho < {STOP_CEILING} AND exactly_one_polarity_right_np_cho < {STOP_POPULATION}",
                           "ceiling_c_np_cho": ceiling, "exactly_one_polarity_right_np_cho": pop, "stop": bool(stop)}
    record["seconds"] = round(time.time() - t_start, 1)
    outp = (WORK / "smoke_phase0_headroom.json") if a.smoke else (RESULTS / "phase0_headroom.json")
    outp.write_text(json.dumps(record, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    log(f"wrote {outp}; stop rule: {record['stop_rule']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
