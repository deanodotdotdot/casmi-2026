"""Tests for the zero-MRR orthogonal scorecard (pipeline/evaluation/orthogonal_scorecard.py, task S0-0).

Most tests run on a small synthetic universe so they need no built inputs; the read-path tests build a miniature
INPUTS tree in tmp_path. One smoke test reads the real dev04 cube and is skipped when it is not installed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.evaluation import orthogonal_scorecard as OS

# ----------------------------------------------------------------------------- synthetic universe

_POOL = [
    "CCc1ccccc1O", "CCc1cccc(O)c1", "CCc1ccc(O)cc1", "Cc1ccccc1CO", "Cc1cccc(CO)c1", "Cc1ccc(CO)cc1",
    "COc1ccccc1C", "COc1cccc(C)c1", "COc1ccc(C)cc1", "CCOc1ccccc1", "OCCc1ccccc1", "CC(O)c1ccccc1",
]


def _registry() -> dict:
    ch = lambda bases, **kw: {"source": "base", "bases": bases, "fill": "set_mean", "positive_evidence": True, **kw}
    return {
        "schema_version": "orth_basis_registry/v1",
        "channels": {
            "b1": ch(["B_full", "B_spec", "B_neural"], column="b1"),
            "b2": ch(["B_full", "B_spec", "B_neural"], column="b2"),
            "b3": ch(["B_full", "B_spec"], column="b3"),
            "prior": ch(["B_full"], column="prior", role="frozen_offset"),
        },
        "controls": {},
        "additional_channels": {},
    }


def _synthetic_universe(n_per_ds: int = 50, k: int = 6, seed: int = 0) -> OS.Universe:
    rng = np.random.default_rng(seed)
    rows, mols = [], []
    for ds in OS.DEV_DATASETS:
        for i in range(n_per_ds):
            mid = f"{ds[:4]}-{i:03d}"
            pick = rng.choice(len(_POOL), size=k, replace=False)
            fold = str(i % 5)
            for j, p in enumerate(pick):
                ans = j == 0
                rows.append({
                    "dataset": ds, "molecule_id": mid, "key": hashlib.sha1(_POOL[p].encode()).hexdigest()[:14].upper(),
                    "orig_row": j, "smiles": _POOL[p], "formula_key": 7, "is_answer": ans,
                    "b1": 1.0 * ans + rng.normal(), "b2": 0.6 * ans + rng.normal(), "b3": rng.normal(),
                    "prior": 0.3 * ans + rng.normal(0, 0.5) - 3.0, "hidden": 1.2 * ans + rng.normal(),
                })
            mols.append({
                "dataset": ds, "molecule_id": mid, "fold": fold, "component_id": f"g_{ds[:2]}{i}",
                "scaffold_group_id": f"sg-{ds[:2]}{i // 2}", "split": "sel", "inspected": False,
                "polarity": "pos_only", "neutral_mass": 122.07 + rng.uniform(0, 30), "primary_adduct_class": "protonated",
                "ce_kind": "single" if i % 2 else "stepped",
            })
    r = pd.DataFrame(rows).sort_values(["dataset", "molecule_id", "orig_row"]).reset_index(drop=True)
    m = pd.DataFrame(mols).sort_values(["dataset", "molecule_id"]).reset_index(drop=True)
    return OS.Universe(rows=r, molecules=m, channels=["b1", "b2", "b3", "prior"], registry=_registry(), population="sel")


@pytest.fixture(scope="module")
def syn_sc() -> OS.Scorecard:
    return OS.Scorecard(_synthetic_universe())


def _np_eq(res: dict, key: str = "B_full|native|S") -> float:
    return res["axis_c"][key]["union"]["population"]["np_eq"]["point"]


# ----------------------------------------------------------------------------- locks and reads


@pytest.mark.parametrize("bad", [
    "build/evaluation/casmi2022_transfer/x.parquet", "/tmp/CASMI/y.parquet", "build/casmi_2017/a.json",
    "build/evaluation/foo/Sealed_1_3/z.parquet", "build/sealed_1_3.parquet",
])
def test_manifest_refuses_locked_paths(bad: str) -> None:
    M = OS.OpenedPathManifest()
    with pytest.raises(PermissionError):
        M.check(bad)
    with pytest.raises(PermissionError):
        M.read_parquet(bad)
    assert bad in M.refused
    assert M.to_json()["n_locked_paths_opened"] == 0


def test_manifest_refuses_symlink_into_locked_dir_and_outside_roots(tmp_path: Path) -> None:
    locked = tmp_path / "casmi_x"
    locked.mkdir()
    pq.write_table(pa.table({"a": [1]}), locked / "t.parquet")
    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    M = OS.OpenedPathManifest(allowed_roots=[ok_dir])
    with pytest.raises(PermissionError):
        M.read_parquet(locked / "t.parquet")
    other = tmp_path / "other.parquet"
    pq.write_table(pa.table({"a": [1]}), other)
    with pytest.raises(PermissionError):
        M.read_parquet(other)
    pq.write_table(pa.table({"a": [1, 2]}), ok_dir / "t.parquet")
    assert len(M.read_parquet(ok_dir / "t.parquet")) == 2
    rec = M.to_json()
    assert rec["n_files_opened"] == 1 and rec["files"][0]["bytes"] > 0
    assert rec["files"][0]["sha256"] == hashlib.sha256((ok_dir / "t.parquet").read_bytes()).hexdigest()


def _mini_inputs(root: Path) -> tuple[Path, dict]:
    """A miniature INPUTS tree: cube with an external_check molecule and a casmi dataset, splits, queries, a T07-like
    channel file with fewer rows and shuffled order. Returns (registry path, expectations)."""
    cube = root / "dev04_cube"
    (cube / "channels").mkdir(parents=True)
    mols, base = [], []
    rng = np.random.default_rng(1)
    expected_sel = set()
    for ds in OS.DEV_DATASETS + ("casmi2022_transfer",):
        for i in range(12):
            mid = f"{ds[:3]}-{i}"
            fold = "external_check" if (i == 11 or ds.startswith("casmi")) else str(i % 5)
            mols.append({"molecule_id": mid, "dataset": ds, "fold": fold, "is_dev04": fold != "external_check",
                         "polarity": "pos_only", "neutral_mass": 150.0 + i})
            for j in range(4):
                base.append({"dataset": ds, "molecule_id": mid, "key": f"K{j}{i}", "orig_row": j,
                             "smiles": _POOL[j], "formula_key": 7 if j < 3 else 8, "in_shortlist": j != 2 or i % 2 == 0,
                             "is_answer": j == 0, "has_ref": False, "prior": -2.0 - j, "raw_frag_v2": rng.normal()})
    pq.write_table(pa.Table.from_pylist(mols), cube / "molecules.parquet")
    bdf = pd.DataFrame(base)
    pq.write_table(pa.Table.from_pandas(bdf, preserve_index=False), cube / "base_candidates.parquet")
    ch = bdf[list(OS.KEY_COLS)].copy()
    ch["c1"] = np.arange(len(ch), dtype=float)
    pq.write_table(pa.Table.from_pandas(ch, preserve_index=False), cube / "channels" / "c.parquet")
    (cube / "manifest.json").write_text(json.dumps({"channels": {"c": {"path": "channels/c.parquet"}}}))
    t07 = ch.rename(columns={"c1": "h"}).sample(frac=1.0, random_state=0)
    t07 = t07[~((t07["molecule_id"] == "enve-3") | (t07["key"] == "K13"))]  # fewer rows than base
    t07["h"] = t07["orig_row"] * 10.0 + t07["molecule_id"].str.len()
    (root / "t07").mkdir()
    pq.write_table(pa.Table.from_pandas(t07, preserve_index=False), root / "t07" / "s.parquet")
    for ds, h in OS.DEV_DATASET_HASHES.items():
        d = root / "evaluation" / ds / h
        (d / "queries").mkdir(parents=True)
        sp = [{"case_id": f"{ds[:3]}-{i}", "component_id": f"g_{ds[:3]}{i}", "scaffold_group_id": f"sg{i}",
               "fold": "external_check" if i == 11 else str(i % 5)} for i in range(12)]
        pq.write_table(pa.Table.from_pylist(sp), d / "splits.parquet")
        for s in sp:
            if s["fold"] != "external_check" and OS.is_s_sel(s["component_id"]):
                expected_sel.add((ds, s["case_id"]))
        q = [{"molecule_id": f"{ds[:3]}-{i}", "adduct": "[M+H]+", "ionization_mode": "positive",
              "collision_energy_orig": "20", "collision_energy_ev": [20.0]} for i in range(12)]
        pq.write_table(pa.Table.from_pylist(q), d / "queries" / "up_to_3_spectra.parquet")
    sha = hashlib.sha256((root / "t07" / "s.parquet").read_bytes()).hexdigest()
    reg = {"schema_version": "orth_basis_registry/v1",
           "channels": {"c1": {"source": "cube", "cube_channel": "c", "column": "c1", "bases": ["B_full", "B_spec", "B_neural"]},
                        "h": {"source": "inputs_file", "path": "t07/s.parquet", "sha256": sha, "column": "h",
                              "bases": ["B_full", "B_spec", "B_neural"]},
                        "raw_frag_v2": {"source": "base", "column": "raw_frag_v2", "bases": ["B_full", "B_spec"]},
                        "prior": {"source": "base", "column": "prior", "bases": ["B_full"], "role": "frozen_offset"}},
           "controls": {}, "additional_channels": {}}
    rp = root / "registry.json"
    rp.write_text(json.dumps(reg))
    return rp, {"sel": expected_sel}


def test_reader_filters_external_check_conf_and_aligns_on_keys(tmp_path: Path) -> None:
    rp, exp = _mini_inputs(tmp_path)
    M = OS.OpenedPathManifest()
    U = OS.load_dev04_universe(population="sel", manifest=M, registry_path=rp, inputs_root=tmp_path)
    got = set(zip(U.molecules["dataset"], U.molecules["molecule_id"]))
    assert got and got <= exp["sel"]
    assert (U.molecules["fold"] != "external_check").all()
    assert U.provenance["n_external_check_rows_loaded"] == 0
    assert (U.molecules["split"] == "sel").all()
    assert not U.rows["dataset"].str.contains("casmi").any()
    # same-formula only, every row in shortlist, answer present
    assert (U.rows["formula_key"] == 7).all() and U.rows["in_shortlist"].all()
    # exact-key alignment of a shuffled, shorter channel file
    r = U.rows
    want = np.where((r["molecule_id"] == "enve-3") | (r["key"] == "K13"), np.nan, r["orig_row"] * 10.0 + r["molecule_id"].str.len())
    np.testing.assert_array_equal(np.isnan(r["h"].to_numpy()), np.isnan(want))
    np.testing.assert_allclose(r["h"].to_numpy()[~np.isnan(want)], want[~np.isnan(want)])
    assert U.provenance["channel_coverage"]["h"]["n_rows_missing_key"] > 0
    rec = M.to_json()
    assert rec["n_locked_paths_opened"] == 0 and rec["n_files_opened"] >= 10
    assert all(len(f["sha256"]) == 64 and f["bytes"] > 0 for f in rec["files"])
    # population="all" sees conf molecules too, still no external_check
    Ua = OS.load_dev04_universe(population="all", registry_path=rp, inputs_root=tmp_path)
    assert set(Ua.molecules["split"]) <= {"sel", "conf"} and len(Ua.molecules) >= len(U.molecules)
    assert (Ua.molecules["fold"] != "external_check").all()


def test_reader_rejects_registry_sha_mismatch(tmp_path: Path) -> None:
    rp, _ = _mini_inputs(tmp_path)
    reg = json.loads(rp.read_text())
    reg["channels"]["h"]["sha256"] = "0" * 64
    rp.write_text(json.dumps(reg))
    with pytest.raises(ValueError, match="sha256"):
        OS.load_dev04_universe(population="sel", registry_path=rp, inputs_root=tmp_path)


@pytest.mark.slow
def test_real_universe_smoke() -> None:
    if not (OS.INPUTS / "dev04_cube" / "manifest.json").is_file():
        pytest.skip("dev04 cube not installed")
    M = OS.OpenedPathManifest()
    U = OS.load_dev04_universe(population="sel", manifest=M, max_molecules_per_dataset=15)
    assert U.provenance["n_external_check_rows_loaded"] == 0
    assert (U.molecules["split"] == "sel").all() and not U.molecules["inspected"].any()
    assert set(U.mol_dataset) <= set(OS.DEV_DATASETS)
    assert M.to_json()["n_locked_paths_opened"] == 0
    assert not any(OS.path_is_locked(p) for p in M.entries)
    OS.audit_folds(U)


# ----------------------------------------------------------------------------- split


def test_split_hash_rule_is_exact_and_global() -> None:
    cid = "g_QQTZGKRXYRFKIF"
    v = int.from_bytes(hashlib.sha256(f"orth_split_v1|{cid}".encode("utf-8")).digest()[:8], "big") / float(1 << 64)
    assert OS.split_value(cid) == v
    assert OS.is_s_sel(cid) == (v < 0.70)
    ids = [f"g_{i:08d}" for i in range(20000)]
    frac = np.mean([OS.is_s_sel(c) for c in ids])
    assert 0.68 < frac < 0.72
    df = OS.split_sel_conf(pd.DataFrame({"component_id": ["g_A", "g_A"], "molecule_id": ["ev-083fcd23cc8c93a5", "x"]}))
    assert df["split"].nunique() == 1  # same component, same split, regardless of molecule/dataset
    assert df["inspected"].tolist() == [True, False]
    assert not df.loc[0, "confirmatory_eligible"]


def test_inspected_set_is_the_eight_molecules() -> None:
    assert len(OS.INSPECTED_ENVEDA_MOLS) == 8
    assert {"ev-083fcd23cc8c93a5", "ev-2380823eb4c738cc"} <= OS.INSPECTED_ENVEDA_MOLS


# ----------------------------------------------------------------------------- core math


def test_conditional_logit_gradient_and_nonneg() -> None:
    rng = np.random.default_rng(0)
    sizes = rng.integers(2, 9, size=200)
    gp = np.r_[0, np.cumsum(sizes)]
    n = gp[-1]
    ans = gp[:-1] + rng.integers(0, sizes)
    y = np.zeros(n)
    y[ans] = 1
    X = np.column_stack([y * 1.5 + rng.normal(size=n), -y + rng.normal(size=n)])
    w = OS.conditional_logit_fit(X, gp, ans, nonneg=True, l2=1e-6)
    assert w[0] > 0.5 and w[1] == 0.0
    w2 = OS.conditional_logit_fit(X, gp, ans, nonneg=False, l2=1e-6)
    assert w2[1] < -0.3
    # finite-difference check of the per-set NLL
    w0 = np.array([0.3, -0.2])
    eps = 1e-6
    f = lambda w_: OS.conditional_logit_nll(w_, X, gp, ans).sum()
    num = [(f(w0 + eps * e) - f(w0 - eps * e)) / (2 * eps) for e in np.eye(2)]
    nll, p = OS._clogit_core(w0, X, gp[:-1], OS._row_group(gp), ans, None)
    ana = X.T @ p - X[ans].sum(0)
    np.testing.assert_allclose(num, ana, rtol=1e-4)
    # an offset enters with coefficient 1
    off = rng.normal(size=n)
    np.testing.assert_allclose(OS.conditional_logit_nll(np.zeros(0), np.zeros((n, 0)), gp, ans, off),
                               OS.conditional_logit_nll(np.array([1.0]), off[:, None], gp, ans))


def test_rank_normal_is_monotone_invariant_and_native_is_unclipped() -> None:
    gp = np.array([0, 5, 9])
    v = np.array([1.0, 50.0, -3.0, np.nan, 2.0, 0.1, 0.2, 1000.0, -1000.0])
    a = OS.within_set_rank_normal(v, gp)
    b = OS.within_set_rank_normal(np.exp(v / 100.0) ** 3, gp)
    np.testing.assert_allclose(a, b)
    assert a[3] == 0.0
    c = OS.within_set_fill_center(v, gp)
    assert c.max() > 500 and c.min() < -500  # no +-4 clipping
    np.testing.assert_allclose(np.add.reduceat(c, gp[:-1]), 0.0, atol=1e-9)


def test_cluster_bootstrap_and_holm() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(0.1, 1.0, size=400)
    cl = np.repeat(np.arange(100), 4)
    ds = np.where(np.arange(400) % 2, "enveda_natural_products", "public_natural_products")
    r = OS.cluster_bootstrap_ci(v, cl, ds, {"enveda_natural_products": 0.5, "public_natural_products": 0.5}, n_boot=500)
    want = 0.5 * v[ds == "enveda_natural_products"].mean() + 0.5 * v[ds == "public_natural_products"].mean()
    assert abs(r["point"] - want) < 1e-12 and r["lo"] < r["point"] < r["hi"]
    h = OS.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"]["p_holm"] == pytest.approx(0.03) and h["a"]["reject"]
    assert h["c"]["p_holm"] == pytest.approx(0.06) and not h["c"]["reject"] and not h["b"]["reject"]


# ----------------------------------------------------------------------------- nested OOF


@pytest.mark.slow
def test_nested_oof_has_no_leakage() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    row_fold = np.array([str(i % 5) for i in range(n)])
    F = np.column_stack([np.arange(n, dtype=float), rng.normal(size=n)])  # a unique row id is memorizable
    y = rng.integers(0, 2, size=n)
    ref = OS.nested_nonlinear_reference(F, y, row_fold)
    from sklearn.metrics import roc_auc_score

    for f, r in ref.items():
        assert f not in r["trained_on_folds"]
        assert set(row_fold[r["test_idx"]]) == {f}
        assert not set(r["train_idx"]) & set(r["test_idx"])
        auc = roc_auc_score(y[r["test_idx"]], r["test"][:, 0])
        assert abs(auc - 0.5) < 0.08, f"fold {f}: test AUC {auc} on pure-noise labels"
        assert np.isfinite(r["train"]).all()


@pytest.mark.slow
def test_callable_signal_receives_only_outer_train_rows(syn_sc: OS.Scorecard) -> None:
    seen = []

    def sig(f, tr, te):
        assert f not in set(tr["fold"]) and set(te["fold"]) == {f}
        seen.append(f)
        return tr["hidden"].to_numpy(), te["hidden"].to_numpy()

    res = OS.evaluate_signal(syn_sc, sig, name="hidden_callable", n_knockoffs=3, n_boot=100, axis_b=False)
    assert sorted(seen) == list(OS.DEV_FOLDS)
    arr = OS.evaluate_signal(syn_sc, syn_sc.U.rows["hidden"].to_numpy(), name="hidden", n_knockoffs=3, n_boot=100, axis_b=False)
    assert _np_eq(res) == pytest.approx(_np_eq(arr), abs=1e-9)


# ----------------------------------------------------------------------------- calibration controls


@pytest.mark.slow
def test_duplicate_channel_scores_about_zero_and_new_information_scores_high(syn_sc: OS.Scorecard) -> None:
    U = syn_sc.U
    dup = OS.evaluate_signal(syn_sc, U.rows["b1"].to_numpy(), name="dup_b1", n_knockoffs=5, n_boot=200)
    assert abs(_np_eq(dup)) < 3e-3
    assert abs(_np_eq(dup, "B_full|rank_normal|S")) < 3e-3
    assert not dup["gate_stage0"]["go"]
    new = OS.evaluate_signal(syn_sc, U.rows["hidden"].to_numpy(), name="hidden", n_knockoffs=10, n_boot=200)
    assert _np_eq(new) > 0.05 and new["axis_c"]["B_full|native|S"]["union"]["population"]["np_eq"]["lo"] > 0
    assert new["axis_c"]["knockoff"]["pass"]
    assert new["axis_b"]["one_minus_r2_nl_B_full"]["one_minus_r2_nl"] > 0.8
    assert dup["axis_b"]["one_minus_r2_nl_B_full"]["one_minus_r2_nl"] < 0.2
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_baseline_scorecard", Path(OS.__file__).resolve().parents[1] / "results" / "orth_s0_scorecard" / "run_baseline_scorecard.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    text = json.dumps(new).lower()
    assert not any(t in text for t in rb.FORBIDDEN_TOKENS)


@pytest.mark.slow
def test_knockoff_gate_rejects_nonlinear_transform_of_basis(syn_sc: OS.Scorecard) -> None:
    r = syn_sc.U.rows
    s = np.exp(1.5 * r["b1"].to_numpy()) + 0.5 * r["b2"].to_numpy() ** 3
    res = OS.evaluate_signal(syn_sc, s, name="nl_of_basis", n_knockoffs=20, n_boot=200)
    assert not res["axis_c"]["knockoff"]["pass"]
    assert abs(_np_eq(res, "B_full|rank_normal|S")) < 0.02
    assert not res["gate_stage0"]["go"]


def test_coverage_mask_gives_zero_evidence_outside(syn_sc: OS.Scorecard) -> None:
    U = syn_sc.U
    cov = pd.Series(U.molecules["ce_kind"].eq("single").to_numpy(),
                    index=pd.MultiIndex.from_frame(U.molecules[["dataset", "molecule_id"]]))
    s = U.rows["hidden"].to_numpy().copy()
    s[~cov.to_numpy()[U.row_group]] = np.nan  # the answer score is NaN for uncovered molecules: never filtered out
    res = OS.evaluate_signal(syn_sc, s, name="covered", coverage_mask=cov, n_knockoffs=3, n_boot=100, axis_b=False)
    assert res["n_molecules"] == U.n_molecules
    c = res["axis_c"]["B_full|native|S"]["union"]
    assert c["covered_population"]["np_eq"]["point"] > c["population"]["np_eq"]["point"] > 0
    assert res["signal_coverage"]["coverage_mask"]["n_uncovered_molecules"] == int((~cov).sum())


def test_twin_swap_cancels_candidate_and_spectrum_priors() -> None:
    rng = np.random.default_rng(3)
    mols = [f"m{i}" for i in range(30)]
    cands = {m: f"K{i}" for i, m in enumerate(mols)}
    a_c = {c: rng.normal(0, 50) for c in cands.values()}  # arbitrary candidate-only prior
    b_s = {m: rng.normal(0, 50) for m in mols}  # arbitrary spectrum-only offset
    gamma = 0.7
    rows = []
    for s in mols:
        for m, c in cands.items():
            rows.append({"dataset": "public_natural_products", "spectrum_molecule_id": s, "candidate_key": c,
                         "score": a_c[c] + b_s[s] + gamma * (m == s)})
    pairs = pd.DataFrame([{"dataset": "public_natural_products", "mol_a": mols[i], "mol_b": mols[j],
                           "key_a": cands[mols[i]], "key_b": cands[mols[j]], "smiles_a": "C", "smiles_b": "C",
                           "cluster": f"c{i % 7}"} for i in range(30) for j in range(i + 1, 30)])
    res = OS.twin_swap_statistic(pairs, pd.DataFrame(rows), n_boot=200)
    pub = res["per_dataset"]["public_np_0_4"]
    assert pub["mean_T"] == pytest.approx(2 * gamma, abs=1e-9)
    assert pub["lo"] == pytest.approx(2 * gamma, abs=1e-9) and pub["status"] == "PASS"
    # a purely additive (prior + offset) score has T == 0 exactly
    rows0 = pd.DataFrame(rows).assign(score=lambda d: [a_c[c] + b_s[s] for c, s in zip(d["candidate_key"], d["spectrum_molecule_id"])])
    r0 = OS.twin_swap_statistic(pairs, rows0, n_boot=200)["per_dataset"]["public_np_0_4"]
    assert abs(r0["mean_T"]) < 1e-9 and r0["status"] == "FAIL"
    small = OS.twin_swap_statistic(pairs.head(10), pd.DataFrame(rows), n_boot=50)
    assert small["status"] == "INCONCLUSIVE_LOW_SUPPORT"


def test_spectrum_centered_score_cancels_spectrum_blind_prior(syn_sc: OS.Scorecard) -> None:
    U = syn_sc.U
    donors = OS.build_compat_null_donors(U)
    m = U.molecules.set_index(["dataset", "molecule_id"])
    d = donors.dropna(subset=["donor_molecule_id"])
    assert (d["abs_dmass"] <= 15.0).all() and (d.groupby(["dataset", "molecule_id"]).size() <= 5).all()
    for col in ("fold", "polarity", "primary_adduct_class", "ce_kind"):
        a = m.loc[list(zip(d["dataset"], d["molecule_id"])), col].to_numpy()
        b = m.loc[list(zip(d["dataset"], d["donor_molecule_id"])), col].to_numpy()
        assert (a == b).all()
    v = U.rows["prior"].to_numpy()
    rows = U.rows[list(OS.KEY_COLS)].assign(score=v)
    null = rows.merge(d[["dataset", "molecule_id", "donor_molecule_id"]], on=["dataset", "molecule_id"])
    s_star, _, st = OS.spectrum_centered_scores(U, v, null)
    matched = np.isfinite(s_star)
    np.testing.assert_allclose(s_star[matched], 0.0, atol=1e-12)
    assert st["n_unmatched_molecules"] == int((donors.groupby(["dataset", "molecule_id"])["n_donors"].first() == 0).sum())
    # a structure-only score that separates answers without any spectrum fails the spectrum-blind control
    blind = U.rows[list(OS.KEY_COLS)].assign(score=U.rows["b1"].to_numpy())
    res = OS.evaluate_signal(syn_sc, v, name="prior", null_scores=null, blind_scores=blind, n_knockoffs=0, n_boot=100,
                             axis_b=False, axis_c=False)
    assert res["axis_a"]["p3_purity"]["spectrum_blind"]["status"] == "FAIL"
    assert res["axis_a"]["standalone_oof_same_formula_s_star"]["native"]["np_eq_dnll_samef"] == pytest.approx(0.0, abs=1e-6)


def test_stereo_invariance_control(syn_sc: OS.Scorecard) -> None:
    U = syn_sc.U
    v = U.rows["hidden"].to_numpy()
    frame = U.rows[list(OS.KEY_COLS)].assign(score=v)
    ok = OS.evaluate_signal(syn_sc, v, stereo_scores=frame, n_knockoffs=0, n_boot=50, axis_b=False, axis_c=False)
    assert ok["axis_a"]["p3_purity"]["stereo_invariance"]["status"] == "PASS"
    bad = OS.evaluate_signal(syn_sc, v, stereo_scores=frame.assign(score=v + 1e-3), n_knockoffs=0, n_boot=50,
                             axis_b=False, axis_c=False)
    assert bad["axis_a"]["p3_purity"]["stereo_invariance"]["status"] == "FAIL"


# ----------------------------------------------------------------------------- chemistry


# The answer and a close same-formula rival of two inspected Enveda molecules (dev04 cube, same-formula shortlist).
EV_083_ANSWER = "Cc1cc(O)c2c(c1)C(=O)C1=C(C2=O)C(O)=CC(=O)C1"  # non-aromatic keto tautomer of an anthraquinone
EV_083_RIVAL = "Cc1cc(O)c2c(c1)C(=O)c1c(O)cc(O)cc1C2=O"  # QXGCQVUIZNDQAM
EV_238_ANSWER = "CC1CCN2CC34CC5(C(O)=Nc6c5ccc5c6OC=CC(C)(C)O5)C(C)(C)C3CC12C(=O)N4C"  # lactim
EV_238_RIVAL = "CC1CCN2CC34CC5(C(=O)Nc6c5ccc5c6OC=CC(C)(C)O5)C(C)(C)C3CC12N(C)C4=O"  # lactam + regio (REQIHHINNNXGQV)


def test_tautomer_flagger_catches_inspected_enveda_pairs() -> None:
    assert OS.is_probable_tautomer_pair(EV_083_ANSWER, EV_083_RIVAL)
    assert OS.is_probable_tautomer_pair(EV_238_ANSWER, EV_238_RIVAL)
    assert OS.is_probable_tautomer_pair(EV_083_RIVAL, EV_083_ANSWER)


@pytest.mark.parametrize("a,b,want", [
    ("Oc1ccccn1", "O=c1cccc[nH]1", "exact_tautomer"),  # 2-hydroxypyridine / 2-pyridone
    ("CC(=O)CC(C)=O", "CC(O)=CC(C)=O", "exact_tautomer"),  # keto / enol
    ("Cc1ccccc1O", "Cc1cccc(O)c1", None),  # plain regioisomers
    ("COc1ccccc1", "Cc1ccccc1O", None),  # methoxy vs methylphenol
    ("CCO", "CCO", None),
])
def test_tautomer_flagger_cases(a: str, b: str, want: str | None) -> None:
    assert OS.tautomer_pair_reason(a, b) == want


@pytest.mark.parametrize("a,b,want", [
    ("COc1ccccc1O", "COc1cccc(O)c1", "methyl_methoxy_position"),
    ("Oc1ccc2ccccc2c1", "Oc1cccc2ccccc12", "hydroxyl_position"),
    ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "stereo_only"),
    ("c1ccc2ccccc2c1", "c1ccc(-c2ccccc2)cc1C#C", "ring_scaffold_change"),
    ("CC1CCCCC1", "C1CCCCCC1", "ring_scaffold_change"),
    ("COc1ccccc1", "Cc1ccccc1O", "methyl_methoxy_position"),
])
def test_edit_classifier_rules(a: str, b: str, want: str) -> None:
    assert OS.classify_edit_deterministic(a, b) == want


def test_edit_classifier_is_deterministic_and_order_invariant() -> None:
    from rdkit import Chem

    pairs = [(EV_083_ANSWER, EV_083_RIVAL), (EV_238_ANSWER, EV_238_RIVAL), ("COc1ccccc1O", "COc1cccc(O)c1"),
             ("CCc1ccccc1O", "CC(O)c1ccccc1")]
    for a, b in pairs:
        first = OS.classify_edit_deterministic(a, b)
        for _ in range(3):
            assert OS.classify_edit_deterministic(a, b) == first
        ra = Chem.MolToSmiles(Chem.MolFromSmiles(a), doRandom=True, canonical=False)
        rb = Chem.MolToSmiles(Chem.MolFromSmiles(b), doRandom=True, canonical=False)
        assert OS.classify_edit_deterministic(ra, rb) == first
    import inspect

    src = inspect.getsource(OS)
    assert "rdFMCS" not in src and "FindMCS" not in src


def test_close_pairs_and_universe_report(syn_sc: OS.Scorecard) -> None:
    pairs = syn_sc.close_pairs()
    assert len(pairs) > 0 and (pairs["tanimoto"] >= 0.5).all()
    assert (pairs["ans_row"].map(lambda i: bool(syn_sc.U.rows["is_answer"].iloc[i]))).all()
    rep = OS.universe_report(syn_sc.U, pairs)
    assert rep["fold_audit"]["n_component_ids_crossing_folds"] == 0
    assert rep["close_isomer_pairs"]["n_pairs"] == len(pairs)


def test_component_crossing_folds_is_rejected() -> None:
    U = _synthetic_universe(n_per_ds=10)
    U.molecules.loc[0, "component_id"] = U.molecules.loc[1, "component_id"]
    assert U.molecules.loc[0, "fold"] != U.molecules.loc[1, "fold"]
    with pytest.raises(AssertionError, match="cross folds"):
        OS.audit_folds(U)


def test_registry_file_bases() -> None:
    reg = OS.load_registry()
    assert OS.basis_members(reg, "B_full") == ["ranker_ens4", "glacier_v2_bf", "flare_v1", "flare_v2", "w13_t07_h1",
                                                "w13_t07_h2", "raw_frag_v2", "raw_ana", "lib_noref_t1a"]
    assert OS.basis_offset(reg, "B_full") == "prior"
    assert OS.basis_offset(reg, "B_spec") is None
    assert len(OS.basis_members(reg, "B_spec")) == 8 and len(OS.basis_members(reg, "B_neural")) == 6
    assert OS.basis_members(reg, "B_full", exclude=["w13_t07_h1"]).count("w13_t07_h2") == 1
    assert "cos_B_ema" not in OS.basis_members(reg, "B_full")


# ----------------------------------------------------------------------------- fail-closed gate


@pytest.mark.slow
def test_gate_is_fail_closed_on_unchecked_purity_and_passes_with_all_controls(syn_sc: OS.Scorecard) -> None:
    U = syn_sc.U
    v = U.rows["hidden"].to_numpy()
    bare = OS.evaluate_signal(syn_sc, v, name="hidden_bare", n_knockoffs=10, n_boot=200)
    g = bare["gate_stage0"]
    assert g["axis_c_go"] and not g["go"]
    assert g["purity"]["p1_spectrum_centered"] == OS.PURITY_UNCHECKED
    assert g["purity"]["p3_spectrum_blind"] == OS.PURITY_UNCHECKED
    assert g["purity"]["p3_stereo_invariance"] == OS.PURITY_UNCHECKED
    keys = U.rows[list(OS.KEY_COLS)]
    donors = OS.build_compat_null_donors(U).dropna(subset=["donor_molecule_id"])
    null = keys.merge(donors[["dataset", "molecule_id", "donor_molecule_id"]], on=["dataset", "molecule_id"]).assign(score=0.0)
    full = OS.evaluate_signal(syn_sc, v, name="hidden_full", null_scores=null, blind_scores=keys.assign(score=0.0),
                              stereo_scores=keys.assign(score=v), n_knockoffs=10, n_boot=200)
    g2 = full["gate_stage0"]
    assert g2["purity"] == {"p1_spectrum_centered": "PASS", "p2_twin_swap_public_np": "PASS",
                            "p3_spectrum_blind": "PASS", "p3_stereo_invariance": "PASS"}, g2["purity"]
    assert g2["go"]
    holm = OS.apply_holm_gate({"hidden_full": full, "hidden_bare": bare})
    assert holm["hidden_full"]["m_families"] == 2
    assert holm["hidden_full"]["go_after_holm"] and not holm["hidden_bare"]["go_after_holm"]


def test_twin_low_support_blocks_go() -> None:
    res = {"axis_a": {"p1_spectrum_centered": {"status": "COMPUTED"},
                      "p2_twin_swap": {"status": "INCONCLUSIVE_LOW_SUPPORT"},
                      "p3_purity": {"spectrum_blind": {"status": "PASS"}, "stereo_invariance": {"status": "PASS"}}},
           "axis_c": {"B_full|native|S_star": {"union": {"population": {"np_eq": {"lo": 0.01}}}}}}
    st = OS._purity_status(res)
    assert st["p1_spectrum_centered"] == "PASS" and st["p2_twin_swap_public_np"] == "INCONCLUSIVE_LOW_SUPPORT"


def test_close_pairs_never_pair_two_answers_or_same_structure() -> None:
    U = _synthetic_universe(n_per_ds=10)
    # make one rival the answer's stereo variant-free duplicate: same SMILES as the answer
    g = 0
    a, b = U.group_ptr[g], U.group_ptr[g + 1]
    rows = U.rows.copy()
    rows.loc[a + 1, "smiles"] = rows.loc[U.answer_idx[g], "smiles"]
    U2 = OS.Universe(rows=rows, molecules=U.molecules, channels=U.channels, registry=U.registry, population="sel")
    pairs = OS.build_close_isomer_pairs(U2, annotate=False)
    assert pairs.attrs["n_excluded_same_structure_rivals"] >= 1
    assert not ((pairs["group"] == g) & (pairs["riv_row"] == a + 1)).any()
    assert U2.rows["is_answer"].to_numpy()[pairs["riv_row"].to_numpy()].sum() == 0
    bad = U.rows.copy()
    bad.loc[a + 1, "is_answer"] = True
    with pytest.raises(ValueError, match="exactly one answer"):
        OS.Universe(rows=bad, molecules=U.molecules, channels=U.channels, registry=U.registry, population="sel")


def test_stereo_strip_mode_calls_signal_on_stripped_rows() -> None:
    U = _synthetic_universe(n_per_ds=10)
    rows = U.rows.copy()
    rows.loc[0, "smiles"] = "C[C@H](O)c1ccccc1"
    U = OS.Universe(rows=rows, molecules=U.molecules, channels=U.channels, registry=U.registry, population="sel")
    sc = OS.Scorecard(U)

    def blind_to_stereo(f, tr, te):
        return tr["hidden"].to_numpy(), te["hidden"].to_numpy()

    def sees_stereo(f, tr, te):
        bump = lambda d: d["hidden"].to_numpy() + d["smiles"].str.contains("@").to_numpy() * 0.5
        return bump(tr), bump(te)

    ok = OS.evaluate_signal(sc, blind_to_stereo, stereo_scores="strip", n_knockoffs=0, n_boot=50, axis_b=False, axis_c=False)
    st = ok["axis_a"]["p3_purity"]["stereo_invariance"]
    assert st["status"] == "PASS" and st["n_rows_with_stereo_removed"] == 1 and st["mode"] == "harness_strip"
    bad = OS.evaluate_signal(sc, sees_stereo, stereo_scores="strip", n_knockoffs=0, n_boot=50, axis_b=False, axis_c=False)
    assert bad["axis_a"]["p3_purity"]["stereo_invariance"]["status"] == "FAIL"
