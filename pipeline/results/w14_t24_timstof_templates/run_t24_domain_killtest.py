"""T24 Mandatory 0-CU Kill-Test — Exact PG-01 IK14-Disjoint Domain Classifier Protocol.

Compares against enveda_0_4 (folds 0-4 ONLY, 0.001-cleaned primary + raw, 0 CASMI reads):
  (a) raw unaugmented GLACIER v2 sims vs enveda_0_4
  (b) legacy sim_augment.py (PG-01 real_mix templates) vs enveda_0_4 (~0.8888 baseline)
  (c) timstof_np_unlabelled (516k real Bruker timsTOF NP pool) vs enveda_0_4
  (d) [M+H]+ positive-only slice + [M+Na]+ ICEBERG sims styled with timsTOF alkali templates
  (e) Diagnostic ablation: timstof_np_unlabelled keeping sim CE metadata

Kill rule: If sim_aug ("timstof_np_unlabelled") vs enveda_0_4 (clean001) HGBC AUC > 0.75 -> DROP.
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
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.paths import INPUTS, OUT
from pipeline.results.pregate_pg01_pack_audit.run_pg01_domain_audit import (
    _load_domains_and_templates,
)
from pipeline.results.pregate_pg01_pack_audit.sim_augment import (
    FEATURE_NAMES_NO_ADDUCT,
    SHARED_SIM_ADDUCTS,
    extract_spectrum_features,
)
from pipeline.subformula_ranker.sim_augment import (
    SimAugmentConfig,
    TimstofTemplateBank,
    augment_sim_batch_from_templates,
    augment_sim_batch_from_timstof_bank,
)
from pipeline.threading_guard import configure_worker_threads

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "domain_killtest.json"
ICEBERG_MNA_DIR = INPUTS / "iceberg_timstof" / "simulations" / "M_Na" / "timsTOF"


def _bootstrap_group_auc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 20261205,
) -> tuple[float, float]:
    """IK14-cluster bootstrap 95% CI for ROC-AUC."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    # Pre-group indices by class-pure or mixed IK14
    g_to_idx: list[np.ndarray] = [np.where(inv == i)[0] for i in range(len(uniq_g))]
    n_g = len(uniq_g)
    aucs = np.empty(n_boot, dtype=np.float64)
    valid = 0
    for _ in range(n_boot * 2):
        if valid >= n_boot:
            break
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([g_to_idx[c] for c in chosen])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aucs[valid] = roc_auc_score(yb, scores[idx])
        valid += 1
    lo, hi = np.quantile(aucs[:valid], [0.025, 0.975])
    return round(float(lo), 5), round(float(hi), 5)


def _eval_binary_cv_with_ci(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    compute_importance: bool = True,
    seed: int = 20261204,
) -> dict[str, Any]:
    gkf = GroupKFold(n_splits=5)
    oof_hgbc = np.zeros(len(y), dtype=np.float64)
    oof_log = np.zeros(len(y), dtype=np.float64)
    num_cols = list(range(X.shape[1]))

    imp_accum = np.zeros(X.shape[1], dtype=np.float64)
    n_imp_folds = 0

    for fold_idx, (tr, va) in enumerate(gkf.split(X, y, groups)):
        hgbc = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.06,
            min_samples_leaf=40,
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

        pre = ColumnTransformer([("num", StandardScaler(), num_cols)])
        clf = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=500, C=1.0))])
        clf.fit(X[tr], y[tr])
        oof_log[va] = clf.predict_proba(X[va])[:, 1]

    hgbc_auc = round(float(roc_auc_score(y, oof_hgbc)), 5)
    log_auc = round(float(roc_auc_score(y, oof_log)), 5)
    hgbc_ci = _bootstrap_group_auc_ci(y, oof_hgbc, groups, n_boot=500, seed=seed + 17)
    log_ci = _bootstrap_group_auc_ci(y, oof_log, groups, n_boot=500, seed=seed + 29)

    res: dict[str, Any] = {
        "n_samples": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "n_unique_ik14": int(len(set(groups.tolist()))),
        "hgbc_auc": hgbc_auc,
        "hgbc_ci95": list(hgbc_ci),
        "logistic_auc": log_auc,
        "logistic_ci95": list(log_ci),
    }
    if compute_importance and n_imp_folds > 0:
        imp = imp_accum / n_imp_folds
        order = np.argsort(imp)[::-1]
        res["top_features"] = [
            {"feature": FEATURE_NAMES_NO_ADDUCT[i], "perm_auc_drop": round(float(imp[i]), 5)}
            for i in order[:8]
        ]
    return res


def _load_iceberg_mna(n_sample: int = 2000, seed: int = 20261205) -> dict[str, Any]:
    """Load [M+Na]+ ICEBERG timsTOF simulated spectra across e20/e40/e60."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, inchi

    rng = np.random.default_rng(seed)
    rows_mz: list[Any] = []
    rows_it: list[Any] = []
    rows_ce: list[float] = []
    rows_pmz: list[float] = []
    rows_ik14: list[str] = []

    per_ce = n_sample // 3 + 1
    na_mass = 22.98976928
    for ce_val, sub_dir in ((20.0, "e20"), (40.0, "e40"), (60.0, "e60")):
        files = sorted((ICEBERG_MNA_DIR / sub_dir).glob("*.parquet"))
        tbl = pq.read_table(files[0], columns=["smiles", "mz", "intensity", "error"])
        errs = tbl["error"].to_pylist()
        valid_idx = [i for i, e in enumerate(errs) if not e]
        if len(valid_idx) > per_ce:
            sel = rng.choice(valid_idx, size=per_ce, replace=False)
        else:
            sel = np.array(valid_idx, dtype=np.int64)
        sub = tbl.take(sel)
        for smi, m, it in zip(sub["smiles"].to_pylist(), sub["mz"].to_pylist(), sub["intensity"].to_pylist()):
            mol = Chem.MolFromSmiles(smi)
            if mol is None or not m or not it:
                continue
            pmz = float(Descriptors.ExactMolWt(mol) + na_mass)
            ik = inchi.MolToInchiKey(mol)[:14]
            rows_mz.append(m)
            rows_it.append(it)
            rows_ce.append(ce_val)
            rows_pmz.append(pmz)
            rows_ik14.append(ik)
    return {
        "mz": rows_mz[:n_sample],
        "inten": rows_it[:n_sample],
        "precursor_mz": np.asarray(rows_pmz[:n_sample], dtype=np.float64),
        "ce_ev": np.asarray(rows_ce[:n_sample], dtype=np.float64),
        "is_stepped_ce": np.zeros(min(n_sample, len(rows_mz)), dtype=bool),
        "adduct": ["[M+Na]+"] * min(n_sample, len(rows_mz)),
        "ik14": np.asarray(rows_ik14[:n_sample]),
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_worker_threads(1)

    print("[T24] Loading PG-01 domains & real_mix templates (0 CASMI files read)...", flush=True)
    domains, template_pools = _load_domains_and_templates(n_per_domain=8000, seed=20261204)

    bank_path = OUT / "w14_t24_timstof_templates" / "timstof_np_templates.npz"
    bank = TimstofTemplateBank.from_npz(bank_path)
    print(f"[T24] Loaded TimstofTemplateBank: {bank_path} ({len(bank):,} templates)", flush=True)

    # Extract Enveda 0-4 features (clean001 and raw)
    env = domains["enveda_0_4"]
    X_env_cln, _ = extract_spectrum_features(
        env["mz_clean001"], env["inten_clean001"], env["precursor_mz"], env["ce_ev"], env["is_stepped_ce"], env["adduct"], include_adduct=False
    )
    X_env_raw, _ = extract_spectrum_features(
        env["mz"], env["inten"], env["precursor_mz"], env["ce_ev"], env["is_stepped_ce"], env["adduct"], include_adduct=False
    )
    env_ik14 = np.asarray(env["ik14"])
    env_add = np.asarray(env["adduct"])
    env_sh_mask = np.array([a in SHARED_SIM_ADDUCTS for a in env["adduct"]], dtype=bool)
    env_pos_mask = env_add == "[M+H]+"
    env_mna_mask = env_add == "[M+Na]+"

    # Helper to combine glacier_v2_coconut + glacier_v2_cho50k
    sim_names = ("glacier_v2_coconut", "glacier_v2_cho50k")
    sim_ik14 = np.concatenate([np.asarray(domains[n]["ik14"]) for n in sim_names])
    sim_add = np.concatenate([np.asarray(domains[n]["adduct"]) for n in sim_names])
    sim_pos_mask = sim_add == "[M+H]+"

    def _run_sim_arm(mode: str) -> tuple[np.ndarray, dict[str, Any]]:
        X_parts: list[np.ndarray] = []
        half = len(template_pools["real_mix"]) // 2
        tpl_slices = {
            "glacier_v2_coconut": template_pools["real_mix"][:half],
            "glacier_v2_cho50k": template_pools["real_mix"][half:],
        }
        cfg_legacy = SimAugmentConfig(template_source="legacy")
        cfg_tims = SimAugmentConfig(template_source="timstof_np_unlabelled")

        for idx_d, name in enumerate(sim_names):
            d = domains[name]
            mzs, intens, ces, stepped = d["mz"], d["inten"], d["ce_ev"], d["is_stepped_ce"]
            if mode == "raw":
                pass
            elif mode == "legacy":
                mzs, intens, ces, stepped = augment_sim_batch_from_templates(
                    mzs, intens, d["precursor_mz"], ces, stepped,
                    tpl_slices[name],
                    seed=20261204 + (idx_d + 2) * 1009,
                    cfg=cfg_legacy,
                    cycle_without_replacement=True,
                )
            elif mode == "timstof_np_unlabelled":
                mzs, intens, ces, stepped = augment_sim_batch_from_timstof_bank(
                    mzs, intens, d["precursor_mz"], ces, stepped, d["adduct"],
                    bank,
                    seed=20261204 + (idx_d + 2) * 1009,
                    cfg=cfg_tims,
                )
            elif mode == "timstof_np_unlabelled_keep_sim_ce":
                mzs, intens, _, _ = augment_sim_batch_from_timstof_bank(
                    mzs, intens, d["precursor_mz"], ces, stepped, d["adduct"],
                    bank,
                    seed=20261204 + (idx_d + 2) * 1009,
                    cfg=cfg_tims,
                )
            else:
                raise ValueError(mode)
            Xd, _ = extract_spectrum_features(
                mzs, intens, d["precursor_mz"], ces, stepped, d["adduct"], include_adduct=False
            )
            X_parts.append(Xd)

        X_sim = np.vstack(X_parts)

        # 1. Primary: shared-3 vs enveda_0_4 clean001
        X_cln = np.vstack([X_sim, X_env_cln[env_sh_mask]])
        y_cln = np.concatenate([np.ones(len(X_sim), dtype=np.int32), np.zeros(int(env_sh_mask.sum()), dtype=np.int32)])
        g_cln = np.concatenate([sim_ik14, env_ik14[env_sh_mask]])
        res_cln = _eval_binary_cv_with_ci(X_cln, y_cln, g_cln, compute_importance=True)

        # 2. Secondary: shared-3 vs enveda_0_4 raw
        X_raw = np.vstack([X_sim, X_env_raw[env_sh_mask]])
        res_raw = _eval_binary_cv_with_ci(X_raw, y_cln, g_cln, compute_importance=False)

        # 3. Positive-only [M+H]+ slice vs enveda_0_4 clean001 [M+H]+
        X_pos = np.vstack([X_sim[sim_pos_mask], X_env_cln[env_pos_mask]])
        y_pos = np.concatenate([np.ones(int(sim_pos_mask.sum()), dtype=np.int32), np.zeros(int(env_pos_mask.sum()), dtype=np.int32)])
        g_pos = np.concatenate([sim_ik14[sim_pos_mask], env_ik14[env_pos_mask]])
        res_pos = _eval_binary_cv_with_ci(X_pos, y_pos, g_pos, compute_importance=True)

        return X_sim, {
            "sim_vs_enveda04_clean001_shared3": res_cln,
            "sim_vs_enveda04_raw_shared3": res_raw,
            "sim_vs_enveda04_clean001_mh_pos_only": res_pos,
        }

    arms: dict[str, Any] = {}
    for mode in ("raw", "legacy", "timstof_np_unlabelled", "timstof_np_unlabelled_keep_sim_ce"):
        print(f"\n[T24] Evaluating arm: {mode} ...", flush=True)
        _, metrics = _run_sim_arm(mode)
        arms[mode] = metrics
        p = metrics["sim_vs_enveda04_clean001_shared3"]
        pos = metrics["sim_vs_enveda04_clean001_mh_pos_only"]
        print(
            f"  [{mode}] clean001 shared3: HGBC={p['hgbc_auc']:.5f} {p['hgbc_ci95']}, LogReg={p['logistic_auc']:.5f} {p['logistic_ci95']}",
            flush=True,
        )
        print(
            f"  [{mode}] clean001 [M+H]+ : HGBC={pos['hgbc_auc']:.5f} {pos['hgbc_ci95']}, LogReg={pos['logistic_auc']:.5f} {pos['logistic_ci95']}",
            flush=True,
        )

    # [M+Na]+ ICEBERG sims styled with timsTOF alkali templates vs enveda_0_4 [M+Na]+
    print("\n[T24] Evaluating [M+Na]+ ICEBERG sims vs enveda_0_4 [M+Na]+ (n=44)...", flush=True)
    ice_mna = _load_iceberg_mna(n_sample=2000, seed=20261205)
    X_ice_raw, _ = extract_spectrum_features(
        ice_mna["mz"], ice_mna["inten"], ice_mna["precursor_mz"], ice_mna["ce_ev"], ice_mna["is_stepped_ce"], ice_mna["adduct"], include_adduct=False
    )
    aug_m, aug_i, aug_c, aug_s = augment_sim_batch_from_timstof_bank(
        ice_mna["mz"], ice_mna["inten"], ice_mna["precursor_mz"], ice_mna["ce_ev"], ice_mna["is_stepped_ce"], ice_mna["adduct"],
        bank, seed=20261205, cfg=SimAugmentConfig(template_source="timstof_np_unlabelled"),
    )
    X_ice_tims, _ = extract_spectrum_features(
        aug_m, aug_i, ice_mna["precursor_mz"], aug_c, aug_s, ice_mna["adduct"], include_adduct=False
    )
    y_mna = np.concatenate([np.ones(len(X_ice_raw), dtype=np.int32), np.zeros(int(env_mna_mask.sum()), dtype=np.int32)])
    g_mna = np.concatenate([ice_mna["ik14"], env_ik14[env_mna_mask]])
    iceberg_mna_res = {
        "raw_iceberg_mna_vs_enveda04_mna": _eval_binary_cv_with_ci(
            np.vstack([X_ice_raw, X_env_cln[env_mna_mask]]), y_mna, g_mna, compute_importance=True
        ),
        "timstof_alkali_iceberg_mna_vs_enveda04_mna": _eval_binary_cv_with_ci(
            np.vstack([X_ice_tims, X_env_cln[env_mna_mask]]), y_mna, g_mna, compute_importance=True
        ),
    }
    print(
        f"  [ICEBERG M+Na] raw={iceberg_mna_res['raw_iceberg_mna_vs_enveda04_mna']['hgbc_auc']:.5f} "
        f"-> timstof_alkali={iceberg_mna_res['timstof_alkali_iceberg_mna_vs_enveda04_mna']['hgbc_auc']:.5f}",
        flush=True,
    )

    primary_auc = arms["timstof_np_unlabelled"]["sim_vs_enveda04_clean001_shared3"]["hgbc_auc"]
    verdict = "KEEP" if primary_auc <= 0.75 else "DROP"

    payload = {
        "schema_version": "w14_t24_domain_killtest/v1",
        "casmi_files_read": 0,
        "kill_rule_threshold_hgbc_auc": 0.75,
        "primary_hgbc_auc": primary_auc,
        "verdict": verdict,
        "arms": arms,
        "iceberg_mna_alkali_check": iceberg_mna_res,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"\n[T24] VERDICT={verdict} (primary timstof_np_unlabelled HGBC AUC={primary_auc:.5f}, threshold <= 0.75). "
        f"Wrote {OUT_JSON} in {payload['elapsed_seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
