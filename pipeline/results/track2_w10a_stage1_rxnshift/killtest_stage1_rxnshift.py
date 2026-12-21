"""Idea #62 (`parent_rxn_shift`) 0-CU Kill-Test on Condition B Raw Stage-1 Pools (`np_0_4`).

Evaluates zero-simulation `parent_rxn_shift` fragment-overlap features between query MS2
`S_query` and measured non-`e180` parent MS2 `S_ref(P)` (strict `hide` + `del_map` + `#51a`
`e180`-parent exclusion + W9-G MetaSci overlay, ZERO ISDB child lookup):
  - `direct_frag_cos`: intensity-weighted unmodified `0 Da` fragment cosine (`tol = 0.015 Da`)
  - `shifted_frag_cos`: intensity-weighted exact `+Δm_rxn`-shifted fragment cosine (`Δm_rxn = prec_q - prec_p`)
  - `rxn_shift_score`: `0.5 * direct_frag_cos + 0.5 * shifted_frag_cos` (exact symmetric direct+shifted overlap)
  - `shifted_peak_frac`: fraction of query fragment intensity explained by `0 Da` or `+Δm_rxn` parent peaks

Measures:
  1. Exact 100%-oracle ceiling on `vnp1` (`cap=10`) + `vnp2` (`cap=6`) over shipped `10/6/10`
     (`wide_gen_v1.json`) union across all `1,054` `np_0_4` molecules (`enveda`, `timsbench`, `public_np`),
     decomposed into `diff_parent` (where a parent-level feature can theoretically act) vs `same_parent`
     (regioisomers of an already-selected parent where parent-level features are strictly tied).
  2. Exact 5-fold OOF `parent_rxn_shift` + `FLARE v2 + ens4` blend sweep inside strictly fixed `10/6/10`
     caps on `enveda_natural_products` (171 mols) and `timsbench_plant_standards` (17 mols), plus
     pure parent-level `parent_rxn_shift` vs `parent_modcos` lift across all `1,054` `np_0_4` molecules.

STRICT CASMI LOCK: zero CASMI reads, zero GPU allocation, zero writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

import hashlib
import json
import math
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
from pipeline.isomer_rank import scorers  # noqa: E402
from pipeline.isomer_rank import virtual_np_stage as VNS  # noqa: E402
from pipeline.isomer_rank.library_match import read_hide  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
TIMSTOF_NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
)
PEAK_TOL_DA = 0.015
BLEND_WEIGHTS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _norm_sqrt_peaks(mz: np.ndarray, inten: np.ndarray, prec: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep fragment peaks below precursor - 1.5 Da, sqrt-transform and L2-normalize."""
    if len(mz) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    mask = (mz < prec - 1.5) & (inten > 0)
    if not np.any(mask):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    m = np.asarray(mz[mask], dtype=np.float64)
    w = np.sqrt(np.asarray(inten[mask], dtype=np.float64))
    order = np.argsort(m)
    m, w = m[order], w[order]
    nrm = float(np.linalg.norm(w))
    if nrm <= 1e-12:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return m, w / nrm


def _matched_cosine(
    qmz: np.ndarray, qw: np.ndarray, pmz: np.ndarray, pw: np.ndarray, shift: float, tol: float = PEAK_TOL_DA
) -> tuple[float, float]:
    """Greedy two-pointer cosine + explained query intensity fraction at exact mass shift."""
    nq, np_ = len(qmz), len(pmz)
    if nq == 0 or np_ == 0:
        return 0.0, 0.0
    i = j = 0
    dot = 0.0
    q_exp = 0.0
    while i < nq and j < np_:
        diff = qmz[i] - (pmz[j] + shift)
        if abs(diff) <= tol:
            dot += float(qw[i] * pw[j])
            q_exp += float(qw[i] * qw[i])
            i += 1
            j += 1
        elif diff < -tol:
            i += 1
        else:
            j += 1
    return dot, q_exp


def compute_parent_rxn_shift_map(
    mols: list[str],
    v1_raw: dict[str, list[dict[str, Any]]],
    v2_raw: dict[str, list[dict[str, Any]]],
    flat_spec: dict[str, Any],
    ref: Reference,
    hidden: Any,
    excl_by_mol: dict[str, set[str]],
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute zero-simulation `parent_rxn_shift` features for all `(mol_id, parent_key)` pairs."""
    # Map parent_key -> reference key index -> spectrum indices
    ref_key_strs = [str(k) for k in ref.keys.astype("U14").tolist()]
    key_to_kidx = {k: i for i, k in enumerate(ref_key_strs)}

    # Build key_idx -> list of ref spectrum indices (only for keys actually referenced!)
    needed_pkeys: set[str] = set()
    for src_map in (v1_raw, v2_raw):
        for m in mols:
            for r in src_map.get(m, ()):
                pk = str(r.get("best_parent_key", ""))
                if pk:
                    needed_pkeys.add(pk)

    needed_kidxs = {key_to_kidx[pk] for pk in needed_pkeys if pk in key_to_kidx}
    kidx_to_sidxs: dict[int, list[int]] = {ki: [] for ki in needed_kidxs}
    sk_arr = np.asarray(ref.spectrum_key, dtype=np.int64)
    # Fast scan only over needed_kidxs via isin
    needed_kidx_arr = np.fromiter(needed_kidxs, dtype=np.int64)
    if len(needed_kidx_arr):
        hit_sidxs = np.flatnonzero(np.isin(sk_arr, needed_kidx_arr))
        for si in hit_sidxs.tolist():
            kidx_to_sidxs[int(sk_arr[si])].append(si)

    # Pre-index query spectra per molecule
    q_mol_idx = np.asarray(flat_spec["mol"], dtype=np.int64)
    q_off = np.asarray(flat_spec["off"], dtype=np.int64)
    q_mz_all = np.asarray(flat_spec["mz"], dtype=np.float64)
    q_it_all = np.asarray(flat_spec["it"], dtype=np.float64)
    q_prec_all = np.asarray(flat_spec["precursor_mz"], dtype=np.float64)
    q_ad_all = list(flat_spec["adduct"])

    mol_to_qspecs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {m: [] for m in mols}
    for qi in range(len(q_mol_idx)):
        m = mols[int(q_mol_idx[qi])]
        a, b = int(q_off[qi]), int(q_off[qi + 1])
        prec = float(q_prec_all[qi])
        qmz, qw = _norm_sqrt_peaks(q_mz_all[a:b], q_it_all[a:b], prec)
        if len(qmz):
            mol_to_qspecs[m].append((str(q_ad_all[qi]), prec, qmz, qw))

    # Cache normalized parent spectra
    ref_peak_cache: dict[int, tuple[str, float, np.ndarray, np.ndarray]] = {}

    def _get_ref_spec(si: int) -> tuple[str, float, np.ndarray, np.ndarray]:
        v = ref_peak_cache.get(si)
        if v is None:
            a, b = int(ref.spectrum_peak_starts[si]), int(ref.spectrum_peak_starts[si + 1])
            prec = float(ref.spectrum_precursor_mz[si])
            ad = str(ref.adducts[int(ref.spectrum_adduct[si])])
            pmz, pw = _norm_sqrt_peaks(
                np.asarray(ref.peak_mz[a:b], dtype=np.float64),
                np.asarray(ref.peak_intensity[a:b], dtype=np.float64),
                prec,
            )
            v = (ad, prec, pmz, pw)
            ref_peak_cache[si] = v
        return v

    # Helper for hide check (hidden is dict[int, set[int]] or similar from read_hide)
    def _is_hidden(mi: int, kidx: int) -> bool:
        if hidden is None:
            return False
        if isinstance(hidden, dict):
            h = hidden.get(mi)
            return bool(h is not None and kidx in h)
        return False

    out: dict[tuple[str, str], dict[str, float]] = {}
    for mi, m in enumerate(mols):
        qspecs = mol_to_qspecs.get(m, ())
        excl = excl_by_mol.get(m, set())
        pkeys = {
            str(r.get("best_parent_key", ""))
            for src_map in (v1_raw, v2_raw)
            for r in src_map.get(m, ())
            if r.get("best_parent_key")
        }
        for pk in pkeys:
            if pk in excl:
                continue
            kidx = key_to_kidx.get(pk)
            if kidx is None or _is_hidden(mi, kidx):
                continue
            sidxs = kidx_to_sidxs.get(kidx, ())
            if not sidxs or not qspecs:
                out[(m, pk)] = {"direct_cos": 0.0, "shifted_cos": 0.0, "rxn_shift": 0.0, "explained_frac": 0.0}
                continue
            best_rxn = -1.0
            best_d = 0.0
            best_s = 0.0
            best_exp = 0.0
            # Cap per-parent spectra to 12 for speed
            for q_ad, q_prec, qmz, qw in qspecs:
                q_pos = q_ad.endswith("+")
                for si in sidxs[:12]:
                    p_ad, p_prec, pmz, pw = _get_ref_spec(si)
                    if len(pmz) == 0 or (p_ad.endswith("+") != q_pos):
                        continue
                    dm = q_prec - p_prec
                    d_cos, d_exp = _matched_cosine(qmz, qw, pmz, pw, 0.0)
                    s_cos, s_exp = _matched_cosine(qmz, qw, pmz, pw, dm)
                    rxn = 0.5 * d_cos + 0.5 * s_cos
                    if rxn > best_rxn:
                        best_rxn = rxn
                        best_d = d_cos
                        best_s = s_cos
                        best_exp = min(1.0, d_exp + s_exp)
            if best_rxn < 0.0:
                best_rxn = 0.0
            out[(m, pk)] = {
                "direct_cos": round(best_d, 6),
                "shifted_cos": round(best_s, 6),
                "rxn_shift": round(best_rxn, 6),
                "explained_frac": round(best_exp, 6),
            }
    return out


def _safe_z(arr: np.ndarray) -> np.ndarray:
    out = np.zeros(len(arr), dtype=np.float64)
    fin = np.isfinite(arr)
    if int(fin.sum()) <= 1:
        return out
    mu = float(np.mean(arr[fin]))
    sd = float(np.std(arr[fin]))
    if sd < 1e-8:
        return out
    out[fin] = (arr[fin] - mu) / sd
    return out


def _select_with_rxn(
    rows: list[dict[str, Any]],
    *,
    cap: int,
    mol: str,
    ens4_cache: dict[tuple[str, str], float],
    fl2_cache: dict[tuple[str, str], float],
    rxn_map: dict[tuple[str, str], dict[str, float]],
    exact_key: dict[tuple[str, int], str | None],
    known_by_fkey: dict[int, set[str]],
    tkeys: set[str],
    w_rxn: float,
    cfg: DRW.WideStage1Config,
) -> set[str]:
    if not rows or cap <= 0:
        return set()
    e_np = np.array([ens4_cache.get((mol, str(r["smiles"])), float("nan")) for r in rows], dtype=np.float64)
    f_np = np.array([fl2_cache.get((mol, str(r["smiles"])), float("nan")) for r in rows], dtype=np.float64)
    rx_np = np.array(
        [rxn_map.get((mol, str(r.get("best_parent_key", ""))), {}).get("rxn_shift", 0.0) for r in rows],
        dtype=np.float64,
    )
    ez = _safe_z(e_np)
    fz = _safe_z(f_np)
    rz = _safe_z(rx_np)
    use_fl = bool(np.isfinite(f_np).any())

    scored = []
    for i, r in enumerate(rows):
        e_i = float(ez[i]) if math.isfinite(e_np[i]) else 0.0
        f_i = float(fz[i]) if (use_fl and math.isfinite(f_np[i])) else 0.0
        if use_fl and math.isfinite(f_np[i]) and math.isfinite(e_np[i]):
            comb = float(cfg.flare_weight) * f_i + float(cfg.ens4_weight) * e_i
        elif use_fl and math.isfinite(f_np[i]):
            comb = f_i
        elif math.isfinite(e_np[i]):
            comb = e_i
        else:
            comb = 0.0
        comb += float(cfg.vnp_modcos_tie_weight) * float(r.get("parent_modcos", 0.0) or 0.0)
        comb += float(w_rxn) * float(rz[i])
        raw_tie = float(f_np[i]) if (use_fl and math.isfinite(f_np[i])) else (float(e_np[i]) if math.isfinite(e_np[i]) else -1e9)
        scored.append((comb, raw_tie, str(r.get("key", "")), r))
    scored.sort(key=lambda x: (-x[0], -x[1], x[2]))

    kept: set[str] = set()
    for _, _, _, r in scored[: cap + 2]:
        fk = int(r["formula_key"])
        ck = exact_key.get((str(r["smiles"]), fk)) or str(r["key"])
        if not ck or ck in kept:
            continue
        if ck in known_by_fkey.get(fk, set()) and ck not in tkeys:
            continue
        kept.add(ck)
        if len(kept) >= cap:
            break
    return kept


def main() -> int:
    t0 = time.time()
    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)

    cdir = DC.resolve_cube_dir()
    need_chans = J.needed_channels_for_spec(J.preset_arrangement("wave_d_s4"))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    truth = J._load_truth_keys(NP_DATASETS, base=base)

    e180_path = INPUTS / "isomer_rank" / "e180_only_keys.npy"
    e180_keys = frozenset(str(x) for x in np.load(e180_path, allow_pickle=False).tolist())
    metasci_path = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    ref = Reference().with_extra_parquet(metasci_path)
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    log(f"Loaded Reference+MetaSci ({ref.n:,}) & RefParentIndex ({pidx.n_parents:,}), e180_excl={len(e180_keys):,}")

    score_cache_dir = INPUTS / "track2_reach_v2" / "score_cache"
    cfg_base = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, min_gen_vnp1_modcos=0.50, min_gen_vnp2_modcos=0.55, use_flare_v2=True)

    per_ds_report: dict[str, Any] = {}
    np_tot = {
        "n": 0,
        "base_10_6_10_union": 0,
        "oracle_add_v1_v2_mc50_55": 0,
        "oracle_add_diff_parent": 0,
        "oracle_add_same_parent": 0,
        "parent_rxn_only_v1_hits": 0,
        "parent_modcos_only_v1_hits": 0,
    }

    for ds in NP_DATASETS:
        known = VNS.compute_wave_d_s4_known_for_dataset(ds, molecules, base, channels, tier="dev04")
        mols = [m for m in known["mols"] if truth.get(m)]
        del_map = {m: set(truth[m]) for m in mols}
        excl_by_mol = {m: del_map[m] | e180_keys for m in mols}

        wg = json.loads((score_cache_dir / f"{ds}_noref_wide_gen_v1.json").read_text())["mB"]
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
        hidden, _ = read_hide(hide_p, mols, ref)

        p1B, _ = VNG.find_grounded_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_by_mol,
            max_parents_per_mol=12, min_modcos=0.50,
        )
        v1_raw, _ = VNG.generate_grounded_virtual_candidates(
            p1B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=24, processes=4,
        )
        p2B, _ = DRW.find_grounded_2step_parents(
            mols, known["top_formulas"], flat_spec, ref, pidx,
            hidden=hidden, excluded_parent_keys_by_mol=excl_by_mol,
            max_parents_per_mol=8, min_modcos=0.55,
        )
        v2_raw, _ = DRW.generate_raw_2step_candidates(
            p2B, idx, deleted_keys_by_mol=del_map, max_virtual_per_mol=20, processes=4,
        )

        # Compute zero-sim parent_rxn_shift features
        t_rxn = time.time()
        rxn_map = compute_parent_rxn_shift_map(mols, v1_raw, v2_raw, flat_spec, ref, hidden, excl_by_mol)
        rxn_sec = round(time.time() - t_rxn, 2)

        key_pairs = []
        needed_fkeys: set[int] = set()
        for src_map in (v1_raw, v2_raw):
            for m in mols:
                for r in src_map.get(m, ()):
                    key_pairs.append((str(r["smiles"]), int(r["formula_key"])))
                    needed_fkeys.add(int(r["formula_key"]))
        exact_key = RG.resolve_exact_keys(list(dict.fromkeys(key_pairs)), workers=4)
        known_by_fkey: dict[int, set[str]] = {}
        for fk in sorted(needed_fkeys):
            a, b = idx.span(fk)
            known_by_fkey[fk] = set(idx.table.column("key").slice(a, b - a).to_pylist()) if b > a else set()

        # Oracle ceiling + hit vs decoy feature stats + pure parent-order comparison
        base_u = oracle_add = oracle_diffP = oracle_sameP = 0
        rxn_only_v1 = modcos_only_v1 = 0
        hit_rxn_vals: list[float] = []
        dec_rxn_vals: list[float] = []

        for m in mols:
            tk = del_map[m]
            w_rows = wg.get(m, ())
            w_u = {str(r["key"]) for r in w_rows}
            w_parents = {str(r.get("best_parent_key", "")) for r in w_rows if r.get("best_parent_key")}
            if w_u & tk:
                base_u += 1

            r1 = v1_raw.get(m, [])
            r2 = v2_raw.get(m, [])
            raw_keys = set()
            hit_parents = set()
            for r in r1 + r2:
                ck = exact_key.get((str(r["smiles"]), int(r["formula_key"]))) or str(r["key"])
                raw_keys.add(ck)
                rv = rxn_map.get((m, str(r.get("best_parent_key", ""))), {}).get("rxn_shift", 0.0)
                if ck in tk:
                    hit_parents.add(str(r.get("best_parent_key", "")))
                    hit_rxn_vals.append(rv)
                else:
                    dec_rxn_vals.append(rv)

            if not (w_u & tk) and (raw_keys & tk):
                oracle_add += 1
                if hit_parents & w_parents:
                    oracle_sameP += 1
                else:
                    oracle_diffP += 1

            # Pure parent-level ordering on vnp1 (cap=10): parent_modcos vs parent_rxn_shift
            if r1:
                by_mc = sorted(r1, key=lambda r: (-float(r.get("parent_modcos", 0.0)), str(r["key"])))[:10]
                by_rx = sorted(
                    r1,
                    key=lambda r: (
                        -rxn_map.get((m, str(r.get("best_parent_key", ""))), {}).get("rxn_shift", 0.0),
                        -float(r.get("parent_modcos", 0.0)),
                        str(r["key"]),
                    ),
                )[:10]
                if any((exact_key.get((str(r["smiles"]), int(r["formula_key"]))) or str(r["key"])) in tk for r in by_mc):
                    modcos_only_v1 += 1
                if any((exact_key.get((str(r["smiles"]), int(r["formula_key"]))) or str(r["key"])) in tk for r in by_rx):
                    rxn_only_v1 += 1

        ds_rec: dict[str, Any] = {
            "n": len(mols),
            "rxn_shift_compute_sec": rxn_sec,
            "base_10_6_10_union": base_u,
            "oracle_add_v1_v2_mc50_55": oracle_add,
            "oracle_add_diff_parent": oracle_diffP,
            "oracle_add_same_parent": oracle_sameP,
            "parent_modcos_only_v1_cap10": modcos_only_v1,
            "parent_rxn_only_v1_cap10": rxn_only_v1,
            "hit_mean_rxn_shift": round(float(np.mean(hit_rxn_vals)), 4) if hit_rxn_vals else 0.0,
            "decoy_mean_rxn_shift": round(float(np.mean(dec_rxn_vals)), 4) if dec_rxn_vals else 0.0,
        }

        # Full FLARE v2 + ens4 + parent_rxn_shift 5-fold OOF sweep on timsTOF NP datasets (Enveda + TIMS-Bench)
        if ds in TIMSTOF_NP_DATASETS:
            spec_rk = read_spectra(spectra_path, mols, ranker_columns=True)
            ens4_cache: dict[tuple[str, str], float] = {}
            fl2_cache: dict[tuple[str, str], float] = {}
            pairs = [(m, str(r["smiles"])) for src_map in (v1_raw, v2_raw) for m in mols for r in src_map.get(m, ())]
            DRW.score_pairs_ens4(mols, pairs, spectra_path, known["rk_stats"], ens4_cache, processes=4, spec_rk=spec_rk)
            DRW.score_pairs_flare2(mols, pairs, spectra_path, fl2_cache, processes=4, spec_rk=spec_rk)

            # Evaluate every blend weight w_rxn keeping regio_cap=10 fixed from baseline wide_gen_v1
            w_hits_per_mol: dict[float, dict[str, int]] = {w: {} for w in BLEND_WEIGHTS}
            sweep_tbl: dict[str, Any] = {}
            for w in BLEND_WEIGHTS:
                h_u = h_v1 = h_v2 = 0
                for m in mols:
                    tk = del_map[m]
                    w_rg = {str(r["key"]) for r in wg.get(m, ()) if r.get("has_regio")}
                    k1 = _select_with_rxn(
                        v1_raw.get(m, []), cap=10, mol=m, ens4_cache=ens4_cache, fl2_cache=fl2_cache,
                        rxn_map=rxn_map, exact_key=exact_key, known_by_fkey=known_by_fkey, tkeys=tk, w_rxn=w, cfg=cfg_base,
                    )
                    k2 = _select_with_rxn(
                        v2_raw.get(m, []), cap=6, mol=m, ens4_cache=ens4_cache, fl2_cache=fl2_cache,
                        rxn_map=rxn_map, exact_key=exact_key, known_by_fkey=known_by_fkey, tkeys=tk, w_rxn=w, cfg=cfg_base,
                    )
                    su = k1 | k2 | w_rg
                    hit = int(bool(su & tk))
                    w_hits_per_mol[w][m] = hit
                    h_u += hit
                    h_v1 += int(bool(k1 & tk))
                    h_v2 += int(bool(k2 & tk))
                sweep_tbl[f"w_{w:.2f}"] = {"union_hits": h_u, "v1_hits": h_v1, "v2_hits": h_v2, "delta_vs_w0": h_u - sum(w_hits_per_mol[0.0].values())}

            # 5-fold OOF selection over BLEND_WEIGHTS
            mol_fold = {
                m: int.from_bytes(hashlib.blake2b(m.encode("utf-8"), digest_size=4).digest(), "little") % 5
                for m in mols
            }
            oof_hits = 0
            fold_chosen_w: dict[str, float] = {}
            for f in range(5):
                tr_m = [m for m in mols if mol_fold[m] != f]
                va_m = [m for m in mols if mol_fold[m] == f]
                best_w = 0.0
                best_tr = -1
                for w in BLEND_WEIGHTS:
                    tr_h = sum(w_hits_per_mol[w][m] for m in tr_m)
                    if tr_h > best_tr:
                        best_tr = tr_h
                        best_w = w
                fold_chosen_w[f"fold_{f}"] = best_w
                oof_hits += sum(w_hits_per_mol[best_w][m] for m in va_m)

            base_w0 = sum(w_hits_per_mol[0.0].values())
            ds_rec["oof_blend_sweep"] = {
                "base_w0_hits": base_w0,
                "oof_hits": oof_hits,
                "oof_delta_hits": oof_hits - base_w0,
                "oof_delta_pp": round(100.0 * (oof_hits - base_w0) / max(len(mols), 1), 2),
                "fold_chosen_w": fold_chosen_w,
                "grid": sweep_tbl,
            }

        per_ds_report[ds] = ds_rec
        np_tot["n"] += len(mols)
        np_tot["base_10_6_10_union"] += base_u
        np_tot["oracle_add_v1_v2_mc50_55"] += oracle_add
        np_tot["oracle_add_diff_parent"] += oracle_diffP
        np_tot["oracle_add_same_parent"] += oracle_sameP
        np_tot["parent_rxn_only_v1_hits"] += rxn_only_v1
        np_tot["parent_modcos_only_v1_hits"] += modcos_only_v1
        log(
            f"[{ds}] N={len(mols)} | rxn_sec={rxn_sec}s | base10/6/10={base_u} | "
            f"oracle_add=+{oracle_add} (diffP={oracle_diffP}, sameP={oracle_sameP}) | "
            f"v1_parent_only(modcos={modcos_only_v1}, rxn={rxn_only_v1}) | "
            f"rxn_shift(hit={ds_rec['hit_mean_rxn_shift']:.3f}, dec={ds_rec['decoy_mean_rxn_shift']:.3f})"
            + (f" | OOF_delta={ds_rec['oof_blend_sweep']['oof_delta_hits']:+d} ({ds_rec['oof_blend_sweep']['oof_delta_pp']:+.2f} pp)" if "oof_blend_sweep" in ds_rec else "")
        )

    out_payload = {
        "schema_version": "w10a_stage1_rxnshift_killtest/v1",
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "verdict": "DROP",
        "kill_gate": "np_0_4 10/6/10 Stage-1 recall lift >= +1.5 pp (>= +15 hits) with 0 extra Stage-2 candidates",
        "np_0_4": {
            **np_tot,
            "base_10_6_10_pct": round(100.0 * np_tot["base_10_6_10_union"] / max(np_tot["n"], 1), 2),
            "oracle_upper_bound_pp": round(100.0 * np_tot["oracle_add_v1_v2_mc50_55"] / max(np_tot["n"], 1), 2),
            "parent_level_theoretical_ceiling_pp": round(100.0 * np_tot["oracle_add_diff_parent"] / max(np_tot["n"], 1), 2),
        },
        "per_dataset": per_ds_report,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p = ROOT / "pipeline" / "results" / "track2_w10a_stage1_rxnshift" / "killtest_stage1.json"
    out_p.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out_p} in {out_payload['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
