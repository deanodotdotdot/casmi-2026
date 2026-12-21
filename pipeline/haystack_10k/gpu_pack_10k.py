"""Build the zero-answer-label GPU pack for `w16-haystack-10k` (Phase 1 + Phase 2).

Key guarantees:
  1. ZERO answer labels uploaded (`contains_answers: false`, strips `is_truth`, `source`, `tier`,
     `decoy_rank_order`, `is_adversarial_regio`, `tanimoto_to_truth`, etc. from `manifest.parquet`)
     AND deterministically shuffles candidate rows within every query so truth is NEVER at index 0.
  2. Strict 4-way tautomer-safe `T < 0.72` Class 3B exclusion for `F7-AnaCross` using Z7's
     precomputed `ref_structs_taut_fp.npy` for ALL 100 main queries AND ALL 20 blind queries
     (excluding BOTH target AND donor truths/T>=0.72 relatives!), serialized strictly as banned
     reference library keys and verified `0` leaks.
  3. Compact pruned `F7-AnaCross` reference bundle (`pack/anacross_ref/`) containing ONLY
     mass-window-reachable reference structures and their top-64-peak representative spectra.
  4. Zero-collision parity rows (`150` `known_w13c1` + `150` `reach_spectral`) carrying reference
     values for ALL 6 required channels (`ens4`, `w13c1_h2`, `w13c1_h1_bce`, `flare_v1`, `flare_v2`,
     `glacier_v2`).
  5. Lossless `uint64` `formula_key` (never cast to signed `int64`!).
  6. Runs strictly inside upgraded `ReadGuard`, writing `gpu_pack_10k{tag}_read_guard.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Sequence

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.haystack_10k import (  # noqa: E402
    BUILD_SEED,
    FORBIDDEN_LABEL_COLS,
    MAX_CPU_WORKERS,
    RESULTS,
    WORK,
    ReadGuard,
)
from pipeline.haystack_recog import common as C  # noqa: E402
from pipeline.haystack_recog import gpu_pack as GP1K  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

SCHEMA = "w16_haystack_10k_pack/v2"
PACK_DEFAULT = WORK / "haystack_10k_gpu_pack"
UPLOADS_DEFAULT = WORK / "haystack_10k_uploads.json"
PARITY_N_DEFAULT = 150
BLIND_N_QUERIES_DEFAULT = 20
BLIND_DECOYS_PER_QUERY = 50
MAX_PEAKS_COMPACT = 64


def to_uint64_series(s: pd.Series) -> pd.Series:
    """Convert a Series of formula_key values (int, uint64, or numeric string) to lossless `uint64`."""
    arr = np.array([int(x) for x in s.tolist()], dtype=np.uint64)
    return pd.Series(arr, index=s.index, dtype="uint64")


def shuffle_within_queries(df: pd.DataFrame, *, seed: int = BUILD_SEED) -> pd.DataFrame:
    """Deterministically shuffle candidate rows within each `(dataset, molecule_id)` query so
    answer identity NEVER leaks through row order (e.g., truth at index 0)."""
    if len(df) == 0:
        return df.copy()
    parts: list[pd.DataFrame] = []
    for (ds, mid), g in df.groupby(["dataset", "molecule_id"], sort=True):
        # Deterministic per-query seed derived from (seed, ds, mid)
        import hashlib

        h = int.from_bytes(hashlib.sha256(f"{seed}:{ds}:{mid}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(h)
        perm = rng.permutation(len(g))
        parts.append(g.iloc[perm])
    return pd.concat(parts, ignore_index=True)


def _top_peaks_64(mz: np.ndarray, inten: np.ndarray, max_peaks: int = MAX_PEAKS_COMPACT) -> tuple[np.ndarray, np.ndarray]:
    """Keep top-`max_peaks` peaks by intensity, returned in ascending m/z order (matching `orth_anacross.common`)."""
    n = len(mz)
    if n <= max_peaks:
        return mz, inten
    top = np.argpartition(-inten, max_peaks)[:max_peaks]
    top = top[np.argsort(mz[top], kind="stable")]
    return mz[top], inten[top]


def build_parity_rows_6ch(
    mids: set[str],
    truth_keys_by_mid: dict[str, set[str]],
    exclude: set[tuple[str, str, str]],
    spectra3_of: dict[str, Path],
    *,
    n: int = PARITY_N_DEFAULT,
    seed: int = 0,
    n_threads: int = 4,
) -> pd.DataFrame:
    """Build zero-collision parity rows carrying reference values for ALL 6 required channels:
      - `known_w13c1`: `ref_w13c1_h2`, `ref_w13c1_h1_bce` (from T07 cache in `PLACER_CANDS`)
      - `reach_spectral`: `ref_ens4_mean` (computed via FP32 CPU `contrastive.Ranker`), `ref_glacier_v2`,
        `ref_flare_v1`, `ref_flare_v2` (from Big 1C Stage-2 cache in `PLACER_CANDS`).
    Strictly excludes every `(dataset, molecule_id, key)` in `exclude` and every answer key.
    Note: NO `source` column emitted (Finding #2).
    """
    from pipeline.isomer_rank import combiner, contrastive, scorers
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.isomer_rank.virtual_np_stage import ENS4_WEIGHT_SET

    if n <= 0 or not mids:
        return pd.DataFrame()
    c = pq.read_table(
        C.PLACER_CANDS,
        columns=[
            "episode_id",
            "dataset",
            "molecule_id",
            "key",
            "smiles",
            "formula_key",
            "source",
            "is_novel",
            "is_truth",
            "w13c1_h2",
            "w13c1_h1_bce",
            "glacier_v2",
            "flare_v1",
            "flare_v2",
        ],
        filters=[("molecule_id", "in", sorted(mids))],
    ).to_pandas()
    c = c[c["episode_id"].astype(str).str.endswith(":" + C.CONDITION) & ~c["is_truth"].astype(bool)]
    c = c[
        np.array(
            [str(k) not in truth_keys_by_mid.get(str(m), set()) for m, k in zip(c["molecule_id"], c["key"])],
            dtype=bool,
        )
    ]
    taken = set(exclude)
    c = c[np.array([t not in taken for t in GP1K.row_ident(c)], dtype=bool)]
    rng = np.random.default_rng(seed)
    out: list[pd.DataFrame] = []

    base = pq.read_table(
        C.DEV04_BASE_CANDS_PATH,
        columns=["dataset", "molecule_id", "key", "in_shortlist"],
        filters=[("molecule_id", "in", sorted(mids))],
    ).to_pandas()
    sl = set(
        map(
            tuple,
            base.loc[base["in_shortlist"].astype(bool), ["dataset", "molecule_id", "key"]].astype(str).to_numpy(),
        )
    )

    kn = c[
        ~c["is_novel"].astype(bool)
        & np.isfinite(pd.to_numeric(c["w13c1_h2"], errors="coerce"))
        & np.isfinite(pd.to_numeric(c["w13c1_h1_bce"], errors="coerce"))
    ]
    kn = kn[
        np.array([(str(d), str(m), str(k)) in sl for d, m, k in zip(kn["dataset"], kn["molecule_id"], kn["key"])], dtype=bool)
    ].drop_duplicates(["dataset", "molecule_id", "key"])
    if len(kn):
        kn = kn.iloc[rng.choice(len(kn), size=min(n, len(kn)), replace=False)]
        taken |= set(GP1K.row_ident(kn))
        out.append(
            pd.DataFrame(
                {
                    "dataset": kn["dataset"].astype(str),
                    "molecule_id": kn["molecule_id"].astype(str),
                    "key": kn["key"].astype(str),
                    "smiles": kn["smiles"].astype(str),
                    "formula_key": to_uint64_series(kn["formula_key"]),
                    "full_10k_eval": False,
                    "parity_kind": "known_w13c1",
                    "ref_w13c1_h2": kn["w13c1_h2"].astype(float),
                    "ref_w13c1_h1_bce": kn["w13c1_h1_bce"].astype(float),
                }
            )
        )

    r1 = c[c["source"] == "reach1hop"].drop_duplicates(["dataset", "molecule_id", "key"])
    r1 = r1[np.array([t not in taken for t in GP1K.row_ident(r1)], dtype=bool)]
    ok = np.ones(len(r1), dtype=bool)
    for col in ("glacier_v2", "flare_v1", "flare_v2"):
        ok &= np.isfinite(pd.to_numeric(r1[col], errors="coerce").to_numpy(np.float64))
    r1 = r1[ok]
    if len(r1):
        r1 = r1.iloc[rng.choice(len(r1), size=min(n, len(r1)), replace=False)].reset_index(drop=True)
        # Compute exact FP32 CPU reference `ens4_mean` on these <= 150 rows (~2s)
        w_ship = combiner.resolve(ENS4_WEIGHT_SET)
        rk_paths = [scorers.resolve_ranker_checkpoint(fn) for fn in w_ship["ranker_files"]]
        rk_models = [contrastive.Ranker(p, device="cpu", threads=n_threads) for p in rk_paths]
        ref_ens4 = np.full(len(r1), np.nan, dtype=np.float64)
        for ds, idx in r1.groupby("dataset", sort=True).indices.items():
            ix = np.asarray(idx, dtype=np.int64)
            sub = r1.iloc[ix]
            mols = sorted(set(sub["molecule_id"].astype(str).tolist()))
            mol_to_i = {m: i for i, m in enumerate(mols)}
            vmol = sub["molecule_id"].astype(str).map(mol_to_i).to_numpy(np.int64)
            smis = sub["smiles"].astype(str).tolist()
            uniq_s, inv = np.unique(np.asarray(smis, dtype=object), return_inverse=True)
            uniq_list = uniq_s.tolist()
            spec_rk = read_spectra(Path(spectra3_of[str(ds)]), mols, ranker_columns=True)
            rk_res = contrastive.cosines_of_several(
                rk_models,
                vmol,
                inv.astype(np.int64),
                lambda codes: [uniq_list[int(c_)] for c_ in codes],
                spec_rk,
                len(mols),
                weights="formate_equal",
                processes=n_threads,
                pooling="weighted-mean",
                log=lambda *_: None,
            )
            parts = [np.asarray(r["cosine"], dtype=np.float64) for r in rk_res]
            ref_ens4[ix] = np.mean(np.stack(parts, axis=0), axis=0)
        del rk_models

        out.append(
            pd.DataFrame(
                {
                    "dataset": r1["dataset"].astype(str),
                    "molecule_id": r1["molecule_id"].astype(str),
                    "key": r1["key"].astype(str),
                    "smiles": r1["smiles"].astype(str),
                    "formula_key": to_uint64_series(r1["formula_key"]),
                    "full_10k_eval": False,
                    "parity_kind": "reach_spectral",
                    "ref_ens4_mean": ref_ens4,
                    **{f"ref_{col}": r1[col].astype(float) for col in ("glacier_v2", "flare_v1", "flare_v2")},
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def build_compact_anacross_ref(
    cohort: pd.DataFrame,
    out_dir: Path,
    *,
    shortlist_keys: dict[tuple[str, str], set[str]],
    hides_by_ds: dict[str, Path],
    blind_meta: list[dict[str, Any]] | None = None,
    tau: float = C.TAU,
) -> dict[str, Any]:
    """Build a compact, 0-leak `F7-AnaCross` reference bundle under `out_dir`:
      - `reference/`: valid `Reference` directory with only mass-window-reachable keys & top-64-peak spectra
      - `ref_structs_v1.parquet`: filtered `ref_structs` rows
      - `ref_meta.npz`: filtered `ref_meta` arrays aligned 1:1 with `reference/`
      - `excluded_ref_keys.json`: per `(dataset:molecule_id)` banned **reference library keys**
        for ALL main queries AND ALL `blind__*` queries (excluding BOTH target and donor truths & T>=0.72!)
      - `hides.json`: per `(dataset:molecule_id)` hidden spectrum indices (main + blind union target/donor)
    """
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank.reference import Reference
    from pipeline.orth_anacross import common as OA_C
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import retrieval as OA_R

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Reference(REFERENCE_DIR)
    ref_side = PS.load_reference_side({}, ref, C.REF_STRUCTS_PATH, C.REF_META_PATH, log=C.log)
    rs = ref_side["rs"]
    rsp = ref_side["rsp"]
    ref_kidx = ref_side["ref_kidx"]
    allowed = ref_side["allowed"]

    # 1. Mass-window filter: keep allowed ref_structs within STRUCT_WINDOW_DA + 5.0 Da of any query exact mass
    q_masses = cohort["exact_mass"].to_numpy(dtype=np.float64)
    window = float(OA_C.STRUCT_WINDOW_DA) + 5.0
    in_mass_win = np.zeros(len(rs), dtype=bool)
    rs_mass = rs.mass
    for qm in q_masses:
        if np.isfinite(qm):
            in_mass_win |= np.abs(rs_mass - qm) <= window
    keep_rs_mask = allowed & in_mass_win
    keep_rs_rows = np.flatnonzero(keep_rs_mask)
    keep_ref_kidxs = sorted({int(ref_kidx[r]) for r in keep_rs_rows if ref_kidx[r] >= 0})

    # 2. Read hide_noref for our queries
    orig_hides: dict[tuple[str, str], np.ndarray] = {}
    keys_with_hides: set[int] = set()
    for ds, g in cohort.groupby("dataset", sort=True):
        hp = hides_by_ds.get(str(ds))
        if hp is None or not hp.is_file():
            continue
        ids = sorted(set(g["molecule_id"].astype(str)))
        h_map, _ = PS.read_hides({}, hp, ref, ids)
        for m, arr in h_map.items():
            if len(arr):
                orig_hides[(str(ds), str(m))] = arr
                keys_with_hides.update(int(x) for x in np.unique(ref.spectrum_key[arr]))

    # 3. Select spectra to retain in compact Reference
    keep_spec_set: set[int] = set()
    for k in keep_ref_kidxs:
        s0, s1 = int(rsp.key_start[k]), int(rsp.key_start[k + 1])
        if k in keys_with_hides:
            for sp in range(s0, s1):
                if int(rsp.sign[sp]) != 0:
                    keep_spec_set.add(sp)
        else:
            sp_pos = int(rsp.representative(k, 1))
            sp_neg = int(rsp.representative(k, -1))
            if sp_pos >= 0:
                keep_spec_set.add(sp_pos)
            if sp_neg >= 0:
                keep_spec_set.add(sp_neg)

    keep_specs = np.array(sorted(keep_spec_set), dtype=np.int64)

    # 4. Build compact Reference arrays (sorted by key, adduct, obs)
    old_sk = ref.spectrum_key[keep_specs].astype(np.int64)
    old_sa = ref.spectrum_adduct[keep_specs].astype(np.int16)
    old_so = ref.spectrum_observation_key[keep_specs]
    old_sp = ref.spectrum_precursor_mz[keep_specs].astype(np.float64)

    uniq_old_k = np.unique(old_sk)
    new_keys = ref.keys[uniq_old_k]
    old_to_new_k = np.full(len(ref.keys), -1, dtype=np.int32)
    old_to_new_k[uniq_old_k] = np.arange(len(uniq_old_k), dtype=np.int32)
    new_sk = old_to_new_k[old_sk]

    order = np.lexsort((old_so, old_sa, new_sk))
    keep_specs = keep_specs[order]
    old_to_new_spec = {int(old): new for new, old in enumerate(keep_specs.tolist())}
    new_sk = new_sk[order]
    new_sa = old_sa[order]
    new_so = old_so[order]
    new_sp = old_sp[order]

    n_spec = len(keep_specs)
    n_adducts = len(ref.adducts)
    gcode = new_sk.astype(np.int64) * n_adducts + new_sa.astype(np.int64)
    if n_spec > 0:
        first = np.r_[True, gcode[1:] != gcode[:-1]]
        new_group_codes = gcode[first]
        new_group_starts = np.r_[np.flatnonzero(first), n_spec].astype(np.int64)
    else:
        new_group_codes = np.zeros(0, dtype=np.int64)
        new_group_starts = np.zeros(1, dtype=np.int64)

    mz_parts: list[np.ndarray] = []
    it_parts: list[np.ndarray] = []
    new_peak_starts = np.empty(n_spec + 1, dtype=np.int64)
    cur_p = 0
    for i, sp_old in enumerate(keep_specs.tolist()):
        p0, p1 = int(ref.spectrum_peak_starts[sp_old]), int(ref.spectrum_peak_starts[sp_old + 1])
        mz_i, it_i = _top_peaks_64(ref.peak_mz[p0:p1], ref.peak_intensity[p0:p1], MAX_PEAKS_COMPACT)
        new_peak_starts[i] = cur_p
        mz_parts.append(np.asarray(mz_i, dtype=np.float64))
        it_parts.append(np.asarray(it_i, dtype=np.float64))
        cur_p += len(mz_i)
    new_peak_starts[n_spec] = cur_p
    new_peak_mz = np.concatenate(mz_parts) if mz_parts else np.zeros(0, dtype=np.float64)
    new_peak_it = np.concatenate(it_parts) if it_parts else np.zeros(0, dtype=np.float64)

    ref_out = out_dir / "reference"
    ref_out.mkdir(parents=True, exist_ok=True)
    np.save(ref_out / "keys.npy", new_keys)
    np.save(ref_out / "group_codes.npy", new_group_codes)
    np.save(ref_out / "group_starts.npy", new_group_starts)
    np.save(ref_out / "spectrum_key.npy", new_sk)
    np.save(ref_out / "spectrum_adduct.npy", new_sa)
    np.save(ref_out / "spectrum_observation_key.npy", new_so)
    np.save(ref_out / "spectrum_precursor_mz.npy", new_sp)
    np.save(ref_out / "spectrum_peak_starts.npy", new_peak_starts)
    np.save(ref_out / "peak_mz.npy", new_peak_mz)
    np.save(ref_out / "peak_intensity.npy", new_peak_it)
    rec = {
        "version": ref.record.get("version", "1"),
        "adducts": list(ref.adducts),
        "counts": {
            "spectra": int(n_spec),
            "keys": int(len(new_keys)),
            "groups": int(len(new_group_codes)),
            "peaks": int(cur_p),
        },
        "compact_top_peaks": MAX_PEAKS_COMPACT,
    }
    (ref_out / "record.json").write_text(json.dumps(rec, indent=2) + "\n")

    # 5. Write filtered ref_structs_v1.parquet and ref_meta.npz
    rs_df = pq.read_table(C.REF_STRUCTS_PATH).to_pandas()
    kept_key_set = {k.decode("ascii") if isinstance(k, bytes) else str(k) for k in new_keys.tolist()}
    rs_sub = rs_df.iloc[keep_rs_rows]
    rs_sub = rs_sub[rs_sub["key"].astype(str).isin(kept_key_set)].reset_index(drop=True)
    rs_sub.to_parquet(out_dir / "ref_structs_v1.parquet", index=False)

    with np.load(C.REF_META_PATH, allow_pickle=False) as meta_in:
        meta_out = {
            "format": meta_in["format"],
            "n_ref": np.array([n_spec], dtype=np.int64),
            "obs_keys_sha256": np.array([OA_R.observation_keys_sha256(new_so)]),
        }
        for arr_name in OA_R.REF_META_ARRAYS:
            meta_out[arr_name] = meta_in[arr_name][keep_specs]
    np.savez(out_dir / "ref_meta.npz", **meta_out)

    # 6. Compute strict 4-way tautomer-safe T >= 0.72 banned REFERENCE LIBRARY KEYS for main + blind queries
    forms = {
        (str(d), str(m)): C.tautomer_forms([str(s)])
        for d, m, s in zip(cohort["dataset"], cohort["molecule_id"], cohort["truth_smiles_canon"])
    }
    if any(not v for v in forms.values()):
        raise SystemExit("A Class 3B molecule has no parsable answer form")
    taut_excl = GP1K.ref_taut_excluded_names(forms, tau=tau)

    rs_compact = OA_R.RefStructs.from_parquet(out_dir / "ref_structs_v1.parquet")
    excluded_ref_keys: dict[str, list[str]] = {}
    leak_count = 0
    total_banned = 0

    for q in cohort.itertuples(index=False):
        ds, mid = str(q.dataset), str(q.molecule_id)
        key_dm = f"{ds}:{mid}"
        ans_forms = forms[(ds, mid)]
        names: set[str] = set(taut_excl.get((ds, mid), set()))
        names |= set(shortlist_keys.get((ds, mid), set()))
        names.add(str(q.truth_key))
        for s in ans_forms:
            qf = C.packed_morgan2048(s)
            if qf is not None:
                tt = C.tanimoto_packed(rs_compact.fp, qf)
                rows_hit = np.flatnonzero(tt >= tau)
                names |= {str(x) for x in rs_compact.keys[rows_hit]}
                names |= {str(x) for x in rs_compact.ik14[rows_hit] if x}
        banned_rows = rs_compact.rows_of_names(names)
        banned_keys = sorted({str(rs_compact.keys[r]) for r in banned_rows})
        excluded_ref_keys[key_dm] = banned_keys
        total_banned += len(banned_keys)

        banned_set = set(banned_keys)
        for s in ans_forms:
            qf = C.packed_morgan2048(s)
            if qf is not None:
                tt = C.tanimoto_packed(rs_compact.fp, qf)
                for r in np.flatnonzero(tt >= tau):
                    if str(rs_compact.keys[r]) not in banned_set:
                        leak_count += 1

    # Finding #6: strict 4-way T < 0.72 exclusion for ALL blind queries (union of BOTH target AND donor!)
    n_blind_excl = 0
    for b in blind_meta or []:
        ds = str(b["dataset"])
        t_mid = str(b["target_mid"])
        d_mid = str(b["donor_mid"])
        b_mid = str(b["blind_mid"])
        union_banned = sorted(set(excluded_ref_keys.get(f"{ds}:{t_mid}", [])) | set(excluded_ref_keys.get(f"{ds}:{d_mid}", [])))
        excluded_ref_keys[f"{ds}:{b_mid}"] = union_banned
        n_blind_excl += 1
        b_set = set(union_banned)
        for src_mid in (t_mid, d_mid):
            for s in forms.get((ds, src_mid), []):
                qf = C.packed_morgan2048(s)
                if qf is not None:
                    tt = C.tanimoto_packed(rs_compact.fp, qf)
                    for r in np.flatnonzero(tt >= tau):
                        if str(rs_compact.keys[r]) not in b_set:
                            leak_count += 1

    if leak_count != 0:
        raise AssertionError(f"AnaCross compact ref exclusion leak detected: {leak_count}")
    (out_dir / "excluded_ref_keys.json").write_text(json.dumps(excluded_ref_keys, sort_keys=True) + "\n")

    # 7. Remap hides to compact spectrum indices (main + blind union of target & donor)
    compact_hides: dict[str, list[int]] = {}
    for (ds, mid), arr in orig_hides.items():
        mapped = sorted({old_to_new_spec[int(x)] for x in arr.tolist() if int(x) in old_to_new_spec})
        if mapped:
            compact_hides[f"{ds}:{mid}"] = mapped
    for b in blind_meta or []:
        ds = str(b["dataset"])
        h_union = sorted(
            set(compact_hides.get(f"{ds}:{b['target_mid']}", [])) | set(compact_hides.get(f"{ds}:{b['donor_mid']}", []))
        )
        if h_union:
            compact_hides[f"{ds}:{b['blind_mid']}"] = h_union
    (out_dir / "hides.json").write_text(json.dumps(compact_hides, sort_keys=True) + "\n")

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    info = {
        "n_ref_structs_kept": int(len(rs_sub)),
        "n_ref_keys_kept": int(len(new_keys)),
        "n_ref_spectra_kept": int(n_spec),
        "n_ref_peaks_kept": int(cur_p),
        "n_queries_with_exclusions": int(len(excluded_ref_keys)),
        "n_blind_queries_with_exclusions": int(n_blind_excl),
        "mean_banned_ref_keys_per_query": round(total_banned / max(1, len(cohort)), 1),
        "anacross_exclusion_leaks": int(leak_count),
        "n_queries_with_hides": int(len(compact_hides)),
        "compact_bytes": int(total_bytes),
        "seconds": round(time.time() - t0, 1),
    }
    C.log(f"Built compact AnaCross ref bundle: {json.dumps(info)}")
    return info


def build_pack(a: argparse.Namespace) -> dict[str, Any]:
    from pipeline.c3_placer import gpu_score as G
    from pipeline.evaluation import dev04_cube as DC

    t0 = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    guard_path = RESULTS / f"gpu_pack_10k{a.tag}_read_guard.json"

    with ReadGuard(guard_path) as guard:
        cohort = pd.read_parquet(a.cohort).sort_values("query_id").reset_index(drop=True)
        pool = pd.read_parquet(a.pool)

        all_mids = set(cohort["molecule_id"].astype(str))
        guard.dev_ids = set(all_mids)
        truth_keys_by_mid = {str(m): {str(k)} for m, k in zip(cohort["molecule_id"], cohort["truth_key"])}

        if a.limit > 0:
            keep_qids = sorted(cohort["query_id"].unique())[: a.limit]
            cohort = cohort[cohort["query_id"].isin(keep_qids)].copy().reset_index(drop=True)
            pool = pool[pool["query_id"].isin(keep_qids)].copy()

        if a.max_decoys_per_query > 0:
            kept_parts = []
            for _, g in pool.groupby("query_id", sort=True):
                t_part = g[g["is_truth"].astype(bool)]
                d_part = g[~g["is_truth"].astype(bool)].sort_values("decoy_rank_order").head(a.max_decoys_per_query)
                kept_parts.append(pd.concat([t_part, d_part], ignore_index=True))
            pool = pd.concat(kept_parts, ignore_index=True)

        # Label-free manifest rows for the 10k haystack pool (Finding #2: NO `source`, shuffled per query; Finding #9: uint64)
        man_pool = pd.DataFrame(
            {
                "dataset": pool["dataset"].astype(str),
                "molecule_id": pool["molecule_id"].astype(str),
                "key": pool["key"].astype(str),
                "smiles": pool["smiles"].astype(str),
                "formula_key": to_uint64_series(pool["formula_key"]),
                "full_10k_eval": pool["full_10k_eval"].astype(bool),
                "parity_kind": "",
            }
        ).drop_duplicates(["dataset", "molecule_id", "key"])
        man_pool = shuffle_within_queries(man_pool, seed=BUILD_SEED)

        # Optional 20-query spectrum-blind control subset (label-free, deranged spectra, shuffled per query)
        blind_remap_by_ds: dict[str, dict[str, str]] = {}
        blind_meta: list[dict[str, Any]] = []
        man_blind = pd.DataFrame()
        if a.blind_n > 0 and len(cohort) >= 2:
            rng_b = np.random.default_rng(C.DEFAULT_SEED + 999)
            main_ds = cohort["dataset"].value_counts().index[0]
            ds_q = cohort[cohort["dataset"] == main_ds].sort_values("query_id")
            n_b = min(int(a.blind_n), len(ds_q))
            if n_b >= 2:
                chosen = ds_q.iloc[rng_b.choice(len(ds_q), size=n_b, replace=False)].sort_values("query_id")
                mids_b = chosen["molecule_id"].astype(str).tolist()
                qids_b = chosen["query_id"].astype(int).tolist()
                donors = mids_b[1:] + mids_b[:1]
                remap = {donor: f"blind__{target}" for target, donor in zip(mids_b, donors)}
                blind_remap_by_ds[str(main_ds)] = remap
                blind_parts = []
                for qid, target_mid, donor_mid in zip(qids_b, mids_b, donors):
                    g = pool[pool["query_id"] == qid]
                    t_r = g[g["is_truth"].astype(bool)]
                    d_r = g[~g["is_truth"].astype(bool)].sort_values("decoy_rank_order").head(BLIND_DECOYS_PER_QUERY)
                    sub = pd.concat([t_r, d_r], ignore_index=True)
                    blind_parts.append(
                        pd.DataFrame(
                            {
                                "dataset": str(main_ds),
                                "molecule_id": f"blind__{target_mid}",
                                "key": sub["key"].astype(str),
                                "smiles": sub["smiles"].astype(str),
                                "formula_key": to_uint64_series(sub["formula_key"]),
                                "full_10k_eval": False,
                                "parity_kind": "",
                            }
                        )
                    )
                    blind_meta.append(
                        {
                            "query_id": qid,
                            "dataset": str(main_ds),
                            "target_mid": target_mid,
                            "donor_mid": donor_mid,
                            "blind_mid": f"blind__{target_mid}",
                        }
                    )
                man_blind = pd.concat(blind_parts, ignore_index=True).drop_duplicates(["dataset", "molecule_id", "key"])
                man_blind = shuffle_within_queries(man_blind, seed=BUILD_SEED + 77)

        pack = Path(a.pack)
        if pack.exists():
            shutil.rmtree(pack)
        (pack / "spectra").mkdir(parents=True)

        # Write spectra first so build_parity_rows_6ch can compute ref_ens4_mean on the exact pack spectra
        all_ds_needed = sorted(set(man_pool["dataset"].astype(str)) | (set(man_blind["dataset"].astype(str)) if len(man_blind) else set()))
        # Also include any dataset from full cohort for parity rows
        all_ds_needed = sorted(set(all_ds_needed) | set(pd.read_parquet(a.cohort)["dataset"].astype(str)))
        all_cohort_full = pd.read_parquet(a.cohort)
        spectra3, spectra16 = {}, {}
        for ds in all_ds_needed:
            ids = sorted(set(all_cohort_full.loc[all_cohort_full["dataset"] == ds, "molecule_id"].astype(str)))
            remap = blind_remap_by_ds.get(ds)
            GP1K.write_spectra_subset(DC._spectra_parquet_for(ds), ids, pack / "spectra" / f"{ds}_up3.parquet", blind_remap=remap)
            spectra3[ds] = f"spectra/{ds}_up3.parquet"
            p16 = GP1K.spectra16_path(ds)
            if p16 is not None:
                GP1K.write_spectra_subset(p16, ids, pack / "spectra" / f"{ds}_up16.parquet", blind_remap=remap)
                spectra16[ds] = f"spectra/{ds}_up16.parquet"
            else:
                spectra16[ds] = spectra3[ds]

        pool_ids = set(GP1K.row_ident(man_pool)) | (set(GP1K.row_ident(man_blind)) if len(man_blind) else set())
        par = (
            build_parity_rows_6ch(
                all_mids,
                truth_keys_by_mid,
                exclude=pool_ids,
                spectra3_of={d: pack / p for d, p in spectra3.items()},
                n=a.parity_n,
                n_threads=min(4, int(a.processes)),
            )
            if a.parity_n > 0
            else pd.DataFrame()
        )

        man_parts = [man_pool]
        if len(man_blind):
            man_parts.append(man_blind)
        if len(par):
            man_parts.append(par)
        man = pd.concat(man_parts, ignore_index=True)
        man["formula_key"] = to_uint64_series(man["formula_key"])

        # Strict zero-collision & zero-label assertions (Finding #2)
        dup = man.duplicated(["dataset", "molecule_id", "key"], keep=False)
        if dup.any():
            raise SystemExit(f"Manifest key collision: {int(dup.sum())} duplicate (dataset, molecule_id, key) rows!")
        leaked_cols = FORBIDDEN_LABEL_COLS & set(man.columns)
        if leaked_cols:
            raise SystemExit(f"Manifest carries forbidden label columns: {sorted(leaked_cols)}")

        man.to_parquet(pack / "manifest.parquet", index=False)

        # Local-only blind control map (NEVER inside pack/)
        if blind_meta:
            C.dump_json(pack.parent / f"blind_control_map{a.tag}.json", blind_meta)

        # Build compact F7-AnaCross reference bundle with strict 4-way T < 0.72 exclusion (main + blind!)
        mids_cur = sorted(set(cohort["molecule_id"].astype(str)))
        base = pq.read_table(
            C.DEV04_BASE_CANDS_PATH,
            columns=["dataset", "molecule_id", "key", "in_shortlist"],
            filters=[("molecule_id", "in", mids_cur)],
        ).to_pandas()
        sl = {
            (str(k[0]), str(k[1])): set(v.loc[v["in_shortlist"].astype(bool), "key"].astype(str))
            for k, v in base.groupby(["dataset", "molecule_id"])
        }
        hides_by_ds = {}
        for ds in sorted(set(cohort["dataset"].astype(str))):
            hp = INPUTS / "evaluation_runs" / str(ds) / "up_to_3_spectra" / "hide_noref.parquet"
            if hp.is_file():
                hides_by_ds[ds] = hp

        ana_info = build_compact_anacross_ref(
            cohort,
            pack / "anacross_ref",
            shortlist_keys=sl,
            hides_by_ds=hides_by_ds,
            blind_meta=blind_meta,
            tau=C.TAU,
        )

        rels = [G.W13C1_FILE, *G.SPECTRAL_FILES, *G.ANACROSS_FILES]
        files = G.file_table(INPUTS, rels)

        n_calib_q = int(cohort["full_10k_eval"].astype(bool).sum())
        n_calib_rows = int(man_pool["full_10k_eval"].astype(bool).sum())
        n_noncalib_q = int(len(cohort) - n_calib_q)
        est_phase2_rows = n_calib_rows + n_noncalib_q * 2100 + len(man_blind) + int((man["parity_kind"] == "reach_spectral").sum())

        plan = {
            "schema": SCHEMA,
            "files": files,
            "spectra3": spectra3,
            "spectra16": spectra16,
            "anacross_ref_dir": "anacross_ref",
            "contains_answers": False,
            "rows_shuffled_per_query": True,
            "formula_key_dtype": "uint64",
            "n_queries": int(cohort["query_id"].nunique()),
            "n_calib_queries": n_calib_q,
            "calib_rows": n_calib_rows,
            "pool_rows": int(len(man_pool)),
            "blind_rows": int(len(man_blind)),
            "manifest_rows": int(len(man)),
            "est_phase2_rows": int(est_phase2_rows),
            "parity_rows": {str(k): int(v) for k, v in man["parity_kind"].value_counts().items()},
            "anacross_ref": ana_info,
            "ref_taut_exclusion": True,
            "manifest_columns": list(man.columns),
        }
        (pack / "plan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")

        uploads = []
        for p in sorted(pack.rglob("*")):
            if p.is_file():
                rel = p.relative_to(pack).as_posix()
                uploads.append(
                    {
                        "local": str(p),
                        "dest": f"pack/{rel}",
                        "flat": GP1K.flat_name(f"pack/{rel}"),
                        "bytes": p.stat().st_size,
                        "sha256": G.sha256_file(p),
                    }
                )
        for f in files:
            uploads.append(
                {
                    "local": str(INPUTS / f["rel"]),
                    "dest": f"inputs/{f['rel']}",
                    "flat": GP1K.flat_name(f"inputs/{f['rel']}"),
                    "bytes": f["bytes"],
                    "sha256": f["sha256"],
                }
            )
        Path(a.uploads).parent.mkdir(parents=True, exist_ok=True)
        Path(a.uploads).write_text(json.dumps(uploads, indent=2) + "\n")

        summ = {
            k: plan[k]
            for k in (
                "schema",
                "n_queries",
                "n_calib_queries",
                "calib_rows",
                "pool_rows",
                "blind_rows",
                "manifest_rows",
                "est_phase2_rows",
                "parity_rows",
                "contains_answers",
                "rows_shuffled_per_query",
                "formula_key_dtype",
                "ref_taut_exclusion",
                "anacross_ref",
            )
        }
        summ["upload_bytes"] = int(sum(u["bytes"] or 0 for u in uploads))
        summ["n_uploads"] = len(uploads)
        summ["seconds"] = round(time.time() - t0, 1)
        summ["read_guard_receipt"] = str(guard_path.relative_to(ROOT))
        C.dump_json(RESULTS / f"gpu_pack_10k{a.tag}.json", {**summ, "files": files})

    C.log(f"Built 10k GPU pack {pack.name}: {json.dumps({k: summ[k] for k in ('n_queries', 'pool_rows', 'manifest_rows', 'est_phase2_rows', 'upload_bytes', 'seconds')})}")
    return summ


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cohort", type=Path, default=WORK / "queries_10k.parquet")
    ap.add_argument("--pool", type=Path, default=WORK / "haystack_10k_pool.parquet")
    ap.add_argument("--limit", type=int, default=0, help="first N queries only (for CPU smoke)")
    ap.add_argument("--max-decoys-per-query", type=int, default=0, help="cap decoys per query (for CPU smoke)")
    ap.add_argument("--parity-n", type=int, default=PARITY_N_DEFAULT)
    ap.add_argument("--blind-n", type=int, default=BLIND_N_QUERIES_DEFAULT)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--pack", type=Path, default=PACK_DEFAULT)
    ap.add_argument("--uploads", type=Path, default=UPLOADS_DEFAULT)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if a.processes > MAX_CPU_WORKERS:
        raise SystemExit(f"processes capped at {MAX_CPU_WORKERS}")
    build_pack(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
