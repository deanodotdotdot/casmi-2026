"""PG-01 Domain-Shortcut Classifier & CPU Sim-Matching Augmentation Audit (0 CU, 0 CASMI).

Evaluates IK14-disjoint HGBC + Logistic domain classifiers across:
  - glacier_v2_coconut
  - glacier_v2_cho50k
  - real_e180 (real_combined_e180)
  - real_other (real_combined_other + real_metasci_timstof + real_timsbench_iimn)
  - enveda_0_4 (dev04 folds 0-4 ONLY, zero CASMI reads, zero external_check reads)

Pairs simulated spectra on-the-fly with IK14-disjoint real templates drawn strictly from
`real_spectra.parquet` (simulating the W13-C1 / W13-C2 training loader's 1.5M real pool)
and verifies:
  - Baseline sim vs real AUC (HGBC + Logistic)
  - Augmented sim_aug vs real AUC (target < 0.60)
  - Pairwise AUCs across all 5 domains + 5-class OvR macro AUC
  - Zero-shot `sim_aug vs enveda_0_4` domain alignment (raw & 0.001-cleaned)
  - Permutation feature importances (top shortcut features)
  - `attention_mask_mode` verification in `pipeline/flare/model.py` and `_dreams.py`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.flare import _dreams as flare_dreams
from pipeline.flare import model as flare_model
from pipeline.isomer_rank import dreams_layers as ranker_dreams
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg01_pack_audit.sim_augment import (
    FEATURE_NAMES_NO_ADDUCT,
    FEATURE_NAMES_WITH_ADDUCT,
    SHARED_SIM_ADDUCTS,
    RealSpectrumTemplate,
    SimAugmentConfig,
    augment_sim_batch_from_templates,
    extract_real_template,
    extract_spectrum_features,
)
from pipeline.threading_guard import configure_worker_threads

PACK_DIR = INPUTS / "w13_unified_timstof_pack"
ENVEDA_DIR = INPUTS / "evaluation" / "enveda_natural_products" / "3a087f5cd97bb869"
OUT_DIR = Path(__file__).resolve().parent


def _load_domains_and_templates(
    n_per_domain: int = 8000,
    seed: int = 20261204,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[RealSpectrumTemplate]]]:
    rng = np.random.default_rng(seed)
    domains: dict[str, dict[str, Any]] = {}
    shared = set(SHARED_SIM_ADDUCTS)

    # 1. Real spectra from w13_unified_timstof_pack
    rt = pq.read_table(
        PACK_DIR / "real_spectra.parquet",
        columns=["ik14", "source_kind", "adduct", "precursor_mz", "ce_ev", "is_stepped_ce", "mz", "inten"],
    )
    sk_r = rt["source_kind"].to_numpy()
    add_r = rt["adduct"].to_pylist()
    ik_r = rt["ik14"].to_pylist()

    idx_e180 = np.where(sk_r == "real_combined_e180")[0]
    idx_other = np.where(sk_r != "real_combined_e180")[0]

    eval_real_ik14s: set[str] = set()
    for name, idx in (("real_e180", idx_e180), ("real_other", idx_other)):
        if len(idx) > n_per_domain:
            idx = np.sort(rng.choice(idx, size=n_per_domain, replace=False))
        sub = rt.take(idx)
        iks = sub["ik14"].to_pylist()
        eval_real_ik14s.update(iks)
        domains[name] = {
            "ik14": iks,
            "adduct": sub["adduct"].to_pylist(),
            "precursor_mz": sub["precursor_mz"].to_numpy().astype(np.float64),
            "ce_ev": sub["ce_ev"].to_numpy().astype(np.float64),
            "is_stepped_ce": sub["is_stepped_ce"].to_numpy().astype(bool),
            "mz": sub["mz"].to_pylist(),
            "inten": sub["inten"].to_pylist(),
            "is_sim": False,
        }

    # Build strictly IK14-disjoint online template pools per shared adduct (matched to real_e180 + real_other mix!)
    # Compute the exact real_e180 vs real_other shared-3 counts in eval to mirror real_spectra training mix
    n_e180_sh = sum(1 for a in domains["real_e180"]["adduct"] if a in shared)
    n_other_sh = sum(1 for a in domains["real_other"]["adduct"] if a in shared)
    frac_e180 = n_e180_sh / max(n_e180_sh + n_other_sh, 1)

    pool_e180_by_add: dict[str, list[int]] = {a: [] for a in SHARED_SIM_ADDUCTS}
    pool_other_by_add: dict[str, list[int]] = {a: [] for a in SHARED_SIM_ADDUCTS}
    for i in range(len(sk_r)):
        a = add_r[i]
        if a not in shared or ik_r[i] in eval_real_ik14s:
            continue
        if sk_r[i] == "real_combined_e180":
            pool_e180_by_add[a].append(i)
        else:
            pool_other_by_add[a].append(i)

    # Build global mixed template pool (2 * n_per_domain = 16,000 unique IK14-disjoint real templates)
    n_tpl_total = 2 * n_per_domain
    n_tpl_e180 = int(round(n_tpl_total * frac_e180))
    n_tpl_other = n_tpl_total - n_tpl_e180

    all_e180_cands = np.array([i for a in SHARED_SIM_ADDUCTS for i in pool_e180_by_add[a]], dtype=np.int64)
    all_other_cands = np.array([i for a in SHARED_SIM_ADDUCTS for i in pool_other_by_add[a]], dtype=np.int64)
    sel_e180 = rng.choice(all_e180_cands, size=min(n_tpl_e180, len(all_e180_cands)), replace=False)
    sel_other = rng.choice(all_other_cands, size=min(n_tpl_other, len(all_other_cands)), replace=False)
    sel_mix = np.concatenate([sel_e180, sel_other])
    rng.shuffle(sel_mix)

    sub_mix = rt.take(sel_mix)
    cfg_default = SimAugmentConfig()
    mix_templates = [
        extract_real_template(
            sub_mix["mz"][k].as_py(),
            sub_mix["inten"][k].as_py(),
            float(sub_mix["precursor_mz"][k].as_py()),
            float(sub_mix["ce_ev"][k].as_py()),
            bool(sub_mix["is_stepped_ce"][k].as_py()),
            cfg=cfg_default,
        )
        for k in range(len(sel_mix))
    ]

    # Also build an e180-only (timsTOF) template pool to check zero-shot alignment vs enveda_0_4!
    sel_tims = rng.choice(all_e180_cands, size=min(n_per_domain, len(all_e180_cands)), replace=False)
    sub_tims = rt.take(sel_tims)
    tims_templates = [
        extract_real_template(
            sub_tims["mz"][k].as_py(),
            sub_tims["inten"][k].as_py(),
            float(sub_tims["precursor_mz"][k].as_py()),
            float(sub_tims["ce_ev"][k].as_py()),
            bool(sub_tims["is_stepped_ce"][k].as_py()),
            cfg=cfg_default,
        )
        for k in range(len(sel_tims))
    ]
    template_pools = {"real_mix": mix_templates, "real_timstof": tims_templates}

    # 2. Sim spectra from w13_unified_timstof_pack
    st = pq.read_table(
        PACK_DIR / "sim_spectra.parquet",
        columns=["ik14", "source_kind", "adduct", "precursor_mz", "ce_ev", "is_stepped_ce", "mz", "inten"],
    )
    sk_s = st["source_kind"].to_numpy()
    for name in ("glacier_v2_coconut", "glacier_v2_cho50k"):
        idx = np.where(sk_s == name)[0]
        if len(idx) > n_per_domain:
            idx = np.sort(rng.choice(idx, size=n_per_domain, replace=False))
        sub = st.take(idx)
        domains[name] = {
            "ik14": sub["ik14"].to_pylist(),
            "adduct": sub["adduct"].to_pylist(),
            "precursor_mz": sub["precursor_mz"].to_numpy().astype(np.float64),
            "ce_ev": sub["ce_ev"].to_numpy().astype(np.float64),
            "is_stepped_ce": sub["is_stepped_ce"].to_numpy().astype(bool),
            "mz": sub["mz"].to_pylist(),
            "inten": sub["inten"].to_pylist(),
            "is_sim": True,
        }

    # 3. Enveda 0-4 (STRICTLY folds 0..4 only; zero external_check, zero CASMI reads!)
    splits = pq.read_table(ENVEDA_DIR / "splits.parquet")
    case_to_comp = {}
    valid_cases = set()
    for cid, comp, fold in zip(
        splits["case_id"].to_pylist(),
        splits["component_id"].to_pylist(),
        splits["fold"].to_pylist(),
    ):
        if fold in {"0", "1", "2", "3", "4"}:
            valid_cases.add(cid)
            case_to_comp[cid] = comp[2:] if isinstance(comp, str) and comp.startswith("g_") else str(cid)

    eq = pq.read_table(ENVEDA_DIR / "queries" / "up_to_8_spectra.parquet")
    mask_e = [m in valid_cases for m in eq["molecule_id"].to_pylist()]
    eq = eq.filter(mask_e)
    ces_e: list[float] = []
    stepped_e: list[bool] = []
    for c in eq["collision_energy_ev"].to_pylist():
        if c is None or len(c) == 0:
            ces_e.append(-1.0)
            stepped_e.append(False)
        elif len(c) == 1:
            ces_e.append(float(c[0]))
            stepped_e.append(False)
        else:
            ces_e.append(float(np.mean(c)))
            stepped_e.append(True)

    raw_mzs = eq["ms2_mzs"].to_pylist()
    raw_its = eq["ms2_normalized_intensities"].to_pylist()
    # Also compute 0.001-cleaned Enveda (matching pipeline/spectra inference floor)
    cln_mzs, cln_its = [], []
    for m, it in zip(raw_mzs, raw_its):
        ma = np.asarray(m, dtype=np.float64)
        ia = np.asarray(it, dtype=np.float64)
        mx = ia.max() if len(ia) else 1.0
        if mx > 0:
            ia = ia / mx
        keep = ia >= 0.001
        if keep.any():
            ma, ia = ma[keep], ia[keep]
        cln_mzs.append(ma.astype(np.float32))
        cln_its.append(ia.astype(np.float32))

    domains["enveda_0_4"] = {
        "ik14": [case_to_comp[m] for m in eq["molecule_id"].to_pylist()],
        "adduct": eq["adduct"].to_pylist(),
        "precursor_mz": eq["precursor_mz"].to_numpy().astype(np.float64),
        "ce_ev": np.asarray(ces_e, dtype=np.float64),
        "is_stepped_ce": np.asarray(stepped_e, dtype=bool),
        "mz": raw_mzs,
        "inten": raw_its,
        "mz_clean001": cln_mzs,
        "inten_clean001": cln_its,
        "is_sim": False,
    }
    return domains, template_pools


def _eval_binary_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    include_adduct: bool,
    compute_importance: bool = False,
    seed: int = 20261204,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    oof_hgbc = np.zeros(len(y), dtype=np.float64)
    oof_log = np.zeros(len(y), dtype=np.float64)
    n_num = X.shape[1] - (1 if include_adduct else 0)
    num_cols = list(range(n_num))

    imp_accum = np.zeros(X.shape[1], dtype=np.float64)
    n_imp_folds = 0

    for fold_idx, (tr, va) in enumerate(gkf.split(X, y, groups)):
        cat_feat = [n_num] if include_adduct else None
        hgbc = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=40,
            categorical_features=cat_feat,
            random_state=seed + fold_idx,
        )
        hgbc.fit(X[tr], y[tr])
        oof_hgbc[va] = hgbc.predict_proba(X[va])[:, 1]

        if compute_importance and fold_idx == 0:
            pi = permutation_importance(
                hgbc, X[va], y[va], scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=1
            )
            imp_accum += pi.importances_mean
            n_imp_folds += 1

        if include_adduct:
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n_num]),
                ]
            )
        else:
            pre = ColumnTransformer([("num", StandardScaler(), num_cols)])
        clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=500, C=1.0))])
        clf.fit(X[tr], y[tr])
        oof_log[va] = clf.predict_proba(X[va])[:, 1]

    res: dict[str, Any] = {
        "n_samples": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "n_unique_ik14": int(len(set(groups.tolist()))),
        "hgbc_auc": round(float(roc_auc_score(y, oof_hgbc)), 5),
        "logistic_auc": round(float(roc_auc_score(y, oof_log)), 5),
    }
    if compute_importance and n_imp_folds > 0:
        imp = imp_accum / n_imp_folds
        order = np.argsort(imp)[::-1]
        res["top_features"] = [
            {"feature": feature_names[i], "perm_auc_drop": round(float(imp[i]), 5)}
            for i in order[:10]
        ]
    return res


def _eval_multiclass_cv(
    X: np.ndarray,
    y_cls: np.ndarray,
    groups: np.ndarray,
    class_names: list[str],
    *,
    include_adduct: bool,
    seed: int = 20261204,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    n_cls = len(class_names)
    oof_hgbc = np.zeros((len(y_cls), n_cls), dtype=np.float64)
    oof_log = np.zeros((len(y_cls), n_cls), dtype=np.float64)
    n_num = X.shape[1] - (1 if include_adduct else 0)
    num_cols = list(range(n_num))

    for fold_idx, (tr, va) in enumerate(gkf.split(X, y_cls, groups)):
        cat_feat = [n_num] if include_adduct else None
        hgbc = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=40,
            categorical_features=cat_feat,
            random_state=seed + fold_idx,
        )
        hgbc.fit(X[tr], y_cls[tr])
        oof_hgbc[va] = hgbc.predict_proba(X[va])

        if include_adduct:
            pre = ColumnTransformer(
                [
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [n_num]),
                ]
            )
        else:
            pre = ColumnTransformer([("num", StandardScaler(), num_cols)])
        clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=500, C=1.0))])
        clf.fit(X[tr], y_cls[tr])
        oof_log[va] = clf.predict_proba(X[va])

    per_class_hgbc = {}
    per_class_log = {}
    for ci, cname in enumerate(class_names):
        yb = (y_cls == ci).astype(np.int32)
        per_class_hgbc[cname] = round(float(roc_auc_score(yb, oof_hgbc[:, ci])), 5)
        per_class_log[cname] = round(float(roc_auc_score(yb, oof_log[:, ci])), 5)

    return {
        "hgbc_macro_ovr_auc": round(float(np.mean(list(per_class_hgbc.values()))), 5),
        "logistic_macro_ovr_auc": round(float(np.mean(list(per_class_log.values()))), 5),
        "hgbc_per_class_ovr_auc": per_class_hgbc,
        "logistic_per_class_ovr_auc": per_class_log,
    }


def _build_domain_features(
    domains: dict[str, dict[str, Any]],
    *,
    augment_sim: bool,
    templates: list[RealSpectrumTemplate],
    cfg: SimAugmentConfig,
    seed: int = 20261204,
) -> dict[str, dict[str, Any]]:
    feats: dict[str, dict[str, Any]] = {}
    # Split template pool cleanly across coconut and cho50k (zero overlap!)
    half = len(templates) // 2
    tpl_slices = {
        "glacier_v2_coconut": templates[:half],
        "glacier_v2_cho50k": templates[half:],
    }
    for idx_d, (name, d) in enumerate(domains.items()):
        mzs, intens, ces, stepped = d["mz"], d["inten"], d["ce_ev"], d["is_stepped_ce"]
        if augment_sim and d["is_sim"]:
            mzs, intens, ces, stepped = augment_sim_batch_from_templates(
                mzs,
                intens,
                d["precursor_mz"],
                ces,
                stepped,
                tpl_slices[name],
                seed=seed + idx_d * 1009,
                cfg=cfg,
                cycle_without_replacement=True,
            )
        X_all, names_all = extract_spectrum_features(
            mzs, intens, d["precursor_mz"], ces, stepped, d["adduct"], include_adduct=True
        )
        shared_mask = np.array([a in SHARED_SIM_ADDUCTS for a in d["adduct"]], dtype=bool)
        entry: dict[str, Any] = {
            "X": X_all,
            "ik14": np.asarray(d["ik14"]),
            "shared_mask": shared_mask,
            "names": names_all,
        }
        if "mz_clean001" in d:
            X_cln, _ = extract_spectrum_features(
                d["mz_clean001"], d["inten_clean001"], d["precursor_mz"], ces, stepped, d["adduct"], include_adduct=True
            )
            entry["X_clean001"] = X_cln
        feats[name] = entry
    return feats


def _audit_attention_mask_mode() -> dict[str, Any]:
    flare_default = flare_model.DEFAULT_DREAMS_ARGS["attention_mask_mode"]
    flare_modes = tuple(flare_dreams.ATTENTION_MASK_MODES)
    ranker_modes = tuple(ranker_dreams.ATTENTION_MASK_MODES)

    key_padding_rejected = False
    try:
        flare_dreams._validate_attention_mask_mode("key_padding")
    except ValueError:
        key_padding_rejected = True

    key_accepted = flare_dreams._validate_attention_mask_mode("key") == "key"
    return {
        "flare_default_dreams_args_mode": flare_default,
        "flare_valid_modes": list(flare_modes),
        "ranker_valid_modes": list(ranker_modes),
        "recommended_scratch_retrain_mode": "key",
        "spec_prose_key_padding_rejected": key_padding_rejected,
        "key_mode_validated": key_accepted,
        "required_constructor_kwarg": 'attention_mask_mode="key"',
        "verified_locations": [
            "pipeline/flare/model.py:92 (DEFAULT_DREAMS_ARGS['attention_mask_mode'] = 'legacy_query')",
            "pipeline/flare/model.py:1187 (FlareMaxSimModel.build(..., attention_mask_mode='key'))",
            "pipeline/flare/model.py:1266 (FlareMaxSimModel.from_pretrained(..., attention_mask_mode='key'))",
            "pipeline/flare/_dreams.py:156 (ATTENTION_MASK_MODES = ('legacy_query', 'key'))",
            "pipeline/isomer_rank/dreams_layers.py:157 (ATTENTION_MASK_MODES = ('legacy_query', 'key'))",
        ],
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_worker_threads(1)

    print("[PG-01] Loading domains & IK14-disjoint real template pool (0 CASMI files read)...", flush=True)
    domains, template_pools = _load_domains_and_templates(n_per_domain=8000, seed=20261204)
    for k, v in domains.items():
        print(f"  {k}: {len(v['mz']):,} rows, {len(set(v['ik14'])):,} unique IK14", flush=True)
    print(f"  real_mix templates: {len(template_pools['real_mix']):,}, real_timstof templates: {len(template_pools['real_timstof']):,}", flush=True)

    cfg = SimAugmentConfig()
    attn_audit = _audit_attention_mask_mode()
    results: dict[str, Any] = {
        "casmi_files_read": 0,
        "attention_mask_mode_audit": attn_audit,
        "sim_augment_config": cfg.to_dict(),
    }

    for tag, do_aug in (("baseline_unaugmented", False), ("augmented_sim_matching", True)):
        print(f"\n[PG-01] Extracting features & running 5-fold IK14-disjoint classifiers ({tag})...", flush=True)
        F = _build_domain_features(
            domains, augment_sim=do_aug, templates=template_pools["real_mix"], cfg=cfg
        )
        block: dict[str, Any] = {}

        sim_X = np.vstack([F["glacier_v2_coconut"]["X"], F["glacier_v2_cho50k"]["X"]])
        sim_g = np.concatenate([F["glacier_v2_coconut"]["ik14"], F["glacier_v2_cho50k"]["ik14"]])

        real_X_all = np.vstack([F["real_e180"]["X"], F["real_other"]["X"]])
        real_g_all = np.concatenate([F["real_e180"]["ik14"], F["real_other"]["ik14"]])
        real_sh = np.concatenate([F["real_e180"]["shared_mask"], F["real_other"]["shared_mask"]])

        # A. Overall sim vs real (shared 3 adducts, no adduct + with adduct)
        X_sh = np.vstack([sim_X, real_X_all[real_sh]])
        y_sh = np.concatenate([np.ones(len(sim_X), dtype=np.int32), np.zeros(int(real_sh.sum()), dtype=np.int32)])
        g_sh = np.concatenate([sim_g, real_g_all[real_sh]])
        block["sim_vs_real_shared3_no_adduct"] = _eval_binary_cv(
            X_sh[:, :-1], y_sh, g_sh, FEATURE_NAMES_NO_ADDUCT, include_adduct=False, compute_importance=True
        )
        block["sim_vs_real_shared3_with_adduct"] = _eval_binary_cv(
            X_sh, y_sh, g_sh, FEATURE_NAMES_WITH_ADDUCT, include_adduct=True, compute_importance=True
        )

        # B. sim vs enveda_0_4 (raw AND 0.001-cleaned, shared 3 adducts)
        env_sh = F["enveda_0_4"]["shared_mask"]
        X_se_raw = np.vstack([sim_X, F["enveda_0_4"]["X"][env_sh]])
        y_se = np.concatenate([np.ones(len(sim_X), dtype=np.int32), np.zeros(int(env_sh.sum()), dtype=np.int32)])
        g_se = np.concatenate([sim_g, F["enveda_0_4"]["ik14"][env_sh]])
        block["sim_vs_enveda04_raw_shared3_no_adduct"] = _eval_binary_cv(
            X_se_raw[:, :-1], y_se, g_se, FEATURE_NAMES_NO_ADDUCT, include_adduct=False
        )
        X_se_cln = np.vstack([sim_X, F["enveda_0_4"]["X_clean001"][env_sh]])
        block["sim_vs_enveda04_clean001_shared3_no_adduct"] = _eval_binary_cv(
            X_se_cln[:, :-1], y_se, g_se, FEATURE_NAMES_NO_ADDUCT, include_adduct=False
        )

        # C. Pairwise domain AUCs (shared 3 adducts, no adduct)
        pairs = [
            ("glacier_v2_coconut", "real_e180"),
            ("glacier_v2_coconut", "real_other"),
            ("glacier_v2_coconut", "enveda_0_4"),
            ("glacier_v2_cho50k", "real_e180"),
            ("glacier_v2_cho50k", "real_other"),
            ("glacier_v2_cho50k", "enveda_0_4"),
            ("real_e180", "enveda_0_4"),
            ("real_other", "enveda_0_4"),
        ]
        pairwise = {}
        for a, b in pairs:
            ma, mb = F[a]["shared_mask"], F[b]["shared_mask"]
            Xa = F[a]["X_clean001"][ma, :-1] if "X_clean001" in F[a] else F[a]["X"][ma, :-1]
            Xb = F[b]["X_clean001"][mb, :-1] if "X_clean001" in F[b] else F[b]["X"][mb, :-1]
            Xp = np.vstack([Xa, Xb])
            yp = np.concatenate([np.ones(len(Xa), dtype=np.int32), np.zeros(len(Xb), dtype=np.int32)])
            gp = np.concatenate([F[a]["ik14"][ma], F[b]["ik14"][mb]])
            pairwise[f"{a}_vs_{b}"] = _eval_binary_cv(
                Xp, yp, gp, FEATURE_NAMES_NO_ADDUCT, include_adduct=False
            )
        block["pairwise_shared3_no_adduct"] = pairwise

        # D. 5-class OvR macro AUC (shared 3 adducts, no adduct)
        cls_names = ["glacier_v2_coconut", "glacier_v2_cho50k", "real_e180", "real_other", "enveda_0_4"]
        X_5 = np.vstack([
            (F[c]["X_clean001"] if "X_clean001" in F[c] else F[c]["X"])[F[c]["shared_mask"], :-1]
            for c in cls_names
        ])
        y_5 = np.concatenate([np.full(int(F[c]["shared_mask"].sum()), i, dtype=np.int32) for i, c in enumerate(cls_names)])
        g_5 = np.concatenate([F[c]["ik14"][F[c]["shared_mask"]] for c in cls_names])
        block["five_class_ovr_shared3_no_adduct"] = _eval_multiclass_cv(
            X_5, y_5, g_5, cls_names, include_adduct=False
        )

        results[tag] = block
        print(
            f"  [{tag}] sim_vs_real (shared3, no_adduct): HGBC={block['sim_vs_real_shared3_no_adduct']['hgbc_auc']:.5f}, "
            f"LogReg={block['sim_vs_real_shared3_no_adduct']['logistic_auc']:.5f}",
            flush=True,
        )
        print(
            f"  [{tag}] sim_vs_real (shared3, with_adduct): HGBC={block['sim_vs_real_shared3_with_adduct']['hgbc_auc']:.5f}, "
            f"LogReg={block['sim_vs_real_shared3_with_adduct']['logistic_auc']:.5f}",
            flush=True,
        )
        print(
            f"  [{tag}] sim_vs_enveda04_clean001 (shared3, no_adduct): HGBC={block['sim_vs_enveda04_clean001_shared3_no_adduct']['hgbc_auc']:.5f}, "
            f"LogReg={block['sim_vs_enveda04_clean001_shared3_no_adduct']['logistic_auc']:.5f}",
            flush=True,
        )

    # Export reproducible sim_augmentation_spec.json
    spec_payload = {
        "schema_version": "pg01_sim_augmentation_spec/v1",
        "casmi_files_read": 0,
        "attention_mask_mode": attn_audit["recommended_scratch_retrain_mode"],
        "attention_mask_mode_audit": attn_audit,
        "sim_augment_config": cfg.to_dict(),
        "verified_domain_auc": {
            "baseline_sim_vs_real_hgbc_auc": results["baseline_unaugmented"]["sim_vs_real_shared3_no_adduct"]["hgbc_auc"],
            "baseline_sim_vs_real_logistic_auc": results["baseline_unaugmented"]["sim_vs_real_shared3_no_adduct"]["logistic_auc"],
            "augmented_sim_vs_real_hgbc_auc": results["augmented_sim_matching"]["sim_vs_real_shared3_no_adduct"]["hgbc_auc"],
            "augmented_sim_vs_real_logistic_auc": results["augmented_sim_matching"]["sim_vs_real_shared3_no_adduct"]["logistic_auc"],
            "augmented_sim_vs_enveda04_clean001_hgbc_auc": results["augmented_sim_matching"]["sim_vs_enveda04_clean001_shared3_no_adduct"]["hgbc_auc"],
            "augmented_sim_vs_enveda04_clean001_logistic_auc": results["augmented_sim_matching"]["sim_vs_enveda04_clean001_shared3_no_adduct"]["logistic_auc"],
            "target_auc_lt_060_passed": bool(
                results["augmented_sim_matching"]["sim_vs_real_shared3_no_adduct"]["hgbc_auc"] < 0.60
                and results["augmented_sim_matching"]["sim_vs_real_shared3_no_adduct"]["logistic_auc"] < 0.60
            ),
        },
    }
    (OUT_DIR / "sim_augmentation_spec.json").write_text(
        json.dumps(spec_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    results["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "domain_audit.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[PG-01] Wrote {out_path} and sim_augmentation_spec.json in {results['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
