"""W16 Big 1C: Class 3 rank-1..3 admission and placement model (`pipeline/c3_placer/`).

Synthetic episodes cover the schema, plug-in compatibility, the leakage audit, the placement invariants, gradient flow,
monotone weights, the model_health record and CPU latency. Slow tests use built inputs when present: replay parity
against `boardsim_ac.evaluate_board` (batch-delta-net off), the Tier 3B / protected / CASMI exclusions of the built
episodes, and the Colab launcher's dry run (0 CU).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

from pipeline.c3_placer import episodes as EP
from pipeline.c3_placer import features as FE
from pipeline.c3_placer import model as M
from pipeline.c3_placer import placement as P
from pipeline.c3_placer import schema as S
from pipeline.c3_placer import train as T
from pipeline.paths import INPUTS, OUT

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "pipeline/results/w16_big1c_c3_placer"
BUILT = OUT / "w16_big1c_c3_placer"


# ----------------------------------------------------------------------------- synthetic episodes


def synth(n_mol: int = 40, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    qrows, crows = [], []
    for i in range(n_mol):
        ds = "enveda_natural_products" if i % 2 else "timsbench_plant_standards"
        mid = f"m{i:03d}"
        for cond in S.CONDITIONS:
            eid = f"{ds}:{mid}:{cond}"
            in_db = cond in S.IN_DB_CONDITIONS
            known = [f"K{i}_{j}" for j in range(S.N_KNOWN)]
            novel = [f"N{i}_{j}" for j in range(6)]
            truth = known[int(rng.integers(0, 3))] if in_db else novel[int(rng.integers(0, 6))]
            base = known if in_db else [k for k in known]
            rows = []
            for j, k in enumerate(known + novel):
                is_nov = k in novel
                sig = 1.5 if k == truth else 0.0
                rows.append({
                    "key": k, "smiles": "C" * (3 + j), "formula_key": 1, "source": "reach1hop" if is_nov else "known",
                    "is_novel": is_nov, "known_rank": np.nan if is_nov else j + 1, "promoted_row": 0.0,
                    "glacier_v2": rng.normal(sig, 1.0), "flare_v1": rng.normal(sig, 1.0), "flare_v2": rng.normal(0, 1),
                    "iceberg_bf": np.nan, "ranker_z": rng.normal(0, 1), "formula_llr": 0.0,
                    "prior": np.nan if is_nov else rng.normal(0, 1), "sp_neural": rng.normal(0, 1),
                    "w13c1_h2": rng.normal(sig, 1.0), "w13c1_h1_bce": rng.normal(0, 1), "anacross_pot": np.nan,
                    "lib_sim": np.nan, "episode_id": eid, "slot": len(rows), "is_truth": k == truth,
                    "base_pos": np.nan if is_nov else j, "dataset": ds, "molecule_id": mid,
                    "parent_modcos": rng.uniform(0.5, 0.9) if is_nov else np.nan,
                    "parent_n_matched": np.nan, "n_routes": 1.0 if is_nov else np.nan,
                    "min_parent_rank": np.nan, "edit_hops": 1.0 if is_nov else np.nan,
                    "specialist_prob": rng.uniform() if is_nov else np.nan, "gen_h1_z": np.nan, "gen_h2": np.nan})
            crows += rows
            qrows.append({
                "episode_id": eid, "dataset": ds, "molecule_id": mid, "condition": cond, "cluster_id": f"c{i // 2}",
                "fold": str(i % 5), "in_db": in_db, "promoted": 0.0, "known_spectral_margin": rng.normal(),
                "top1_spectral_vs_prior_gap": rng.normal(), "top1_formula_prob": 1.0, "n_known_isomers": 3.0,
                "max_parent_modcos": 0.8, "n_novel": 2.0, "log_neutral_mass": 6.0, "n_spectra": 1.0, "has_pos": 1.0,
                "has_neg": 0.0, "max_lib_sim": 0.5, "adduct": "[M+H]+" if i % 3 else "[M-H]-",
                "instrument": "timsTOF", "ce_bucket": int(i % S.N_CE_BUCKETS), "base_json": json.dumps(base),
                "truth_json": json.dumps([truth]), "promoted_json": "[]", "truth_in_known": in_db,
                "truth_in_novel": not in_db, "excluded_json": json.dumps([] if in_db else [f"D{i}"]),
                "anchor_sealed": False, "base_mrr": P.mrr(base, [truth])})
    return pd.DataFrame(qrows), pd.DataFrame(crows)


@pytest.fixture(scope="module")
def data():
    return synth()


# ----------------------------------------------------------------------------- schema / plug-ins


def test_schema_has_no_label_or_identity_inputs():
    S.validate_features(S.CAND_FEATURES)
    S.validate_features(S.QUERY_FEATURES)
    assert not (set(S.CAND_FEATURES) | set(S.QUERY_FEATURES)) & S.FORBIDDEN_INPUTS
    with pytest.raises(ValueError):
        S.validate_features(["glacier_v2", "is_truth"])


def test_plugin_schema_fields_are_model_inputs():
    for f in ("log_p_editor", "editor_beam_rank", "editor_n_parents", "deriv_prerank_score"):
        assert f in S.PLUGIN_FEATURES and f in S.CAND_FEATURES


def test_plugin_candidate_maps_new_generators_without_model_change():
    p = S.PluginCandidate.from_mapping({"key": "K", "smiles": "CCO", "formula_key": 3, "source": "w16_deriv_preranker",
                                        "deriv_prerank_score": 1.5, "hops": 2, "parent_key": "PK", "reaction": "ox"})
    assert p.source == "deriv" and p.scores == {"deriv_prerank_score": 1.5, "edit_hops": 2.0}
    e = S.PluginCandidate.from_mapping({"key": "K", "smiles": "CCO", "source": "editor", "log_p_editor": -1.2,
                                        "editor_beam_rank": 3, "editor_n_parents": 2})
    assert e.scores["log_p_editor"] == -1.2
    with pytest.raises(ValueError):
        S.PluginCandidate.from_mapping({"key": "K", "smiles": "CCO", "source": "editor", "is_truth": True})
    with pytest.raises(ValueError):
        S.PluginCandidate.from_mapping({"key": "K", "smiles": "CCO", "source": "nonsense"})


def test_plugin_rows_collate_into_the_same_model(data):
    q, c = data
    e = q.episode_id.iloc[3]
    extra = c[c.episode_id == e].iloc[:1].copy()
    extra["key"], extra["source"], extra["slot"] = "X1", "deriv", 99
    extra["deriv_prerank_score"] = 2.0
    c2 = pd.concat([c, extra], ignore_index=True)
    b = FE.collate(q[q.episode_id == e], c2)
    mdl = M.C3Placer(M.PlacerConfig(d_model=32, n_layers=1, d_ff=64))
    out = mdl(b)
    assert out["logits"].shape[1] == 1 + b["cand_x"].shape[1]
    j = S.CAND_FEATURES.index("deriv_prerank_score")
    assert float(b["cand_m"][0, -1, j]) == 1.0


# ----------------------------------------------------------------------------- leakage


def test_leakage_audit_passes_clean_synthetic(data):
    q, c = data
    assert EP.leakage_audit(q, c)["violations"] == 0


def test_leakage_audit_flags_deleted_rows_in_class3_known_set(data):
    q, c = data
    c2 = c.copy()
    e = q[q.condition == "B_tier3a"].iloc[0]
    trow = c2[(c2.episode_id == e.episode_id) & c2.is_truth].index[0]
    kn = c2[(c2.episode_id == e.episode_id) & ~c2.is_novel].index[0]
    c2.loc[kn, "key"] = c2.loc[trow, "key"]
    with pytest.raises(AssertionError):
        EP.leakage_audit(q, c2)


def test_leakage_audit_flags_reverse_mask_bit_leak(data):
    """Audit #157 (2): a score MISSING on answer rows but present on the others is a leak too."""
    q, c = data
    c2 = c.copy()
    nov = c2.is_novel.astype(bool)
    c2.loc[nov, "anacross_pot"] = np.where(c2.loc[nov, "is_truth"], np.nan, 0.5)
    with pytest.raises(AssertionError, match="mask-bit"):
        EP.leakage_audit(q, c2)


def test_manifest_scores_class3_answer_that_is_a_cond_a_known_row(data):
    """Audit #157 (2): the Class 3 answer is regenerated under the key it has as a known row in Cond A. The manifest
    must still score its generated row, and attach_scores must give it the fresh score."""
    from pipeline.c3_placer import gpu_score as G

    q, c = data
    c2 = c.copy()
    mid = "m001"
    t = c2[(c2.molecule_id == mid) & c2.episode_id.str.endswith("B_tier3a") & c2.is_truth].index[0]
    ka = c2[(c2.molecule_id == mid) & c2.episode_id.str.endswith("A_twins") & ~c2.is_novel].index[0]
    c2.loc[t, "key"] = c2.loc[ka, "key"]
    man = G.build_manifest(q, c2, known_w13c1={}, parity_n=0)
    hit = man[(man.molecule_id == mid) & (man.key == c2.loc[ka, "key"])]
    assert len(hit) == 1 and hit.need_w13c1.all()
    w13 = man[["dataset", "molecule_id", "key"]].assign(w13c1_h2=1.25, w13c1_h1_bce=0.5)
    out = G.attach_scores(c2, w13=w13)
    assert out.loc[t, "w13c1_h2"] == 1.25
    assert out.loc[ka, "w13c1_h2"] == c2.loc[ka, "w13c1_h2"]  # the known row keeps its cache value
    gen = out[out.is_novel]
    assert gen.w13c1_h2.notna().all()


def test_leakage_audit_does_not_flag_live_library_evidence_on_known_rows(data):
    """Known rows carry the live pipeline's own evidence (library similarity is present more often on the answer when
    the library holds its spectrum, on the hidden board too); the mask audit covers generated rows."""
    q, c = data
    c2 = c.copy()
    kn = ~c2.is_novel.astype(bool)
    c2.loc[kn, "lib_sim"] = np.where(c2.loc[kn, "is_truth"], 0.9, np.nan)
    assert EP.leakage_audit(q, c2)["violations"] == 0


def test_leakage_audit_flags_mask_bit_leak(data):
    q, c = data
    c2 = c.copy()
    nov = c2.is_novel.astype(bool)
    c2.loc[nov, "anacross_pot"] = np.where(c2.loc[nov, "is_truth"], 1.0, np.nan)
    with pytest.raises(AssertionError, match="mask-bit"):
        EP.leakage_audit(q, c2)


def test_source_symmetry_drops_generated_source_without_in_db_rows(data):
    q, c = data
    c2 = c.copy()
    cl3 = c2.episode_id.str.endswith(("B_tier3a", "B_tier3b")) & c2.is_novel
    c2.loc[cl3 & (c2.slot == 10), "source"] = "twohop"
    out, info = EP.check_source_symmetry(q, c2)
    assert "twohop" not in set(out.source) and not info["twohop"]["kept"]


def test_n_novel_counts_only_rows_present(data):
    """Audit #157 (3a): a count recorded before a source was dropped must not survive as a Class 3 marker."""
    q, c = data
    q2 = q.copy()
    q2.loc[q2.condition.isin(S.CLASS3_CONDITIONS), "n_novel"] = 9.0  # stale build-time count
    b = FE.collate(q2, c)
    j = S.QUERY_FEATURES.index("n_novel")
    vals = b["query_x"][:, j].numpy()
    want = np.log1p(c.groupby("episode_id").is_novel.sum().reindex(q2.episode_id).to_numpy())
    np.testing.assert_allclose(vals, want, rtol=1e-6)
    r = EP.refresh_query_counts(q2, c)
    np.testing.assert_allclose(r.n_novel.to_numpy(), want)


def test_in_sample_specialist_is_not_an_input():
    assert "specialist_prob" not in S.CAND_FEATURES and "specialist_prob" in S.EXCLUDED_STORED


def test_cluster_folds_are_disjoint(data):
    q, _ = data
    f = T.assign_folds(q)
    assert f.groupby("cluster_id").cv_fold.nunique().max() == 1
    assert T.cluster_fold("abc") == T.cluster_fold("abc")


# ----------------------------------------------------------------------------- placement invariants


def test_rank23_strict_never_changes_slot1():
    rng = np.random.default_rng(1)
    for _ in range(500):
        base = [f"k{j}" for j in range(25)]
        nov = [f"n{j}" for j in range(5)]
        probs = {k: float(rng.uniform()) for k in base + nov}
        pol = P.Policy("rank23_strict", theta=float(rng.uniform(0, 0.5)), gamma=float(rng.uniform(0, 2)), kmax_top=3)
        fin = P.place(base, probs, nov, pol)
        assert fin[0] == base[0] and len(fin) == 25
        P.assert_rank1_locked(base, fin)


def test_h_top1_zero_for_rank23_and_rank4plus():
    q, c = synth(20, seed=3)
    rng = np.random.default_rng(3)
    probs = {e: rng.dirichlet(np.ones(len(g))) for e, g in c.groupby("episode_id")}
    eps = EP.episodes_for_policy(q, c, probs, {e: 1.0 for e in probs})
    for mode in ("rank23_strict", "rank4plus"):
        rows = P.evaluate_episodes(eps, P.Policy(mode, theta=0.0, gamma=0.0))
        assert sum(r["h_top1"] for r in rows) == 0


def test_rank4plus_keeps_deep_promoted_rows():
    base = [f"k{j}" for j in range(25)]
    prom = [f"k{j}" for j in range(7)]
    fin = P.place(base, {"n0": 0.99, "n1": 0.9}, ["n0", "n1"], P.Policy("rank4plus", theta=0.1, kmax_top=2),
                  promoted_keys=prom)
    assert fin[:7] == base[:7] and fin[7:9] == ["n0", "n1"]


def test_low_gamma_never_inverts_generated_order():
    base = [f"k{j}" for j in range(25)]
    probs = {"n0": 0.5, "n1": 0.4, "k0": 0.9, "k1": 0.01, "k2": 0.01}
    for mode in ("rank23_strict", "rank13_cal"):
        fin = P.place(base, probs, ["n0", "n1"], P.Policy(mode, theta=0.1, gamma=0.5, theta1=0.99, kmax_top=2))
        assert fin.index("n0") < fin.index("n1"), (mode, fin[:5])


def test_generated_row_already_in_place_is_not_jumped():
    """Audit #168: n0 (higher probability) already sits at slot 2 in the base list; n1 must not go above it."""
    base = ["k0", "n0", "k1"] + [f"k{j}" for j in range(2, 24)]
    probs = {"n0": 0.5, "n1": 0.4, "k0": 0.9, "k1": 0.01}
    fin = P.place(base, probs, ["n0", "n1"], P.Policy("rank23_strict", theta=0.1, gamma=0.75, kmax_top=2))
    assert fin.index("n0") < fin.index("n1"), fin[:4]
    base4 = [f"k{j}" for j in range(3)] + ["n0"] + [f"k{j}" for j in range(3, 24)]
    fin4 = P.place(base4, {"n0": 0.9, "n1": 0.8}, ["n0", "n1"], P.Policy("rank4plus", theta=0.1, kmax_top=2))
    assert fin4.index("n0") < fin4.index("n1"), fin4[:6]


def test_rank4plus_never_enters_top3():
    base = [f"k{j}" for j in range(25)]
    fin = P.place(base, {"n0": 0.99, "k0": 0.0}, ["n0"], P.Policy("rank4plus", theta=0.1))
    assert fin[:3] == base[:3] and fin[3] == "n0"


def test_promoted_rows_never_displaced():
    base = [f"k{j}" for j in range(25)]
    probs = {"n0": 0.99, **{k: 0.0 for k in base}}
    for mode in P.MODES:
        fin = P.place(base, probs, ["n0"], P.Policy(mode, theta=0.1, gamma=0.0, gamma1=0.0, theta1=0.0),
                      promoted_keys=["k0", "k1", "k2"])
        assert fin[:3] == base[:3]


def test_rank13_slot1_needs_both_bars():
    base = [f"k{j}" for j in range(25)]
    probs = {"n0": 0.7, "k0": 0.3}
    pol = P.Policy("rank13_cal", theta=0.1, gamma=1.0, theta1=0.6, gamma1=2.0)
    assert P.place(base, probs, ["n0"], pol)[0] == "n0"
    assert P.place(base, {"n0": 0.55, "k0": 0.3}, ["n0"], pol)[0] == "k0"
    assert P.place(base, {"n0": 0.7, "k0": 0.4}, ["n0"], pol)[0] == "k0"


def test_bootstrap_is_cluster_paired():
    m, lo, hi = P.paired_cluster_bootstrap(np.array([0.1, 0.1, -0.1, 0.3]), ["a", "a", "b", "c"], n_boot=500)
    assert lo <= m <= hi


# ----------------------------------------------------------------------------- model: gradients, monotone, health


def _small_cfg():
    return M.PlacerConfig(d_model=48, n_heads=4, n_layers=2, d_ff=96, dropout=0.0)


def test_gradient_reaches_every_module_and_conditioning_embedding(data):
    q, c = data
    torch.manual_seed(0)
    mdl = M.C3Placer(_small_cfg()).train()
    FE.fit_scalers(mdl, q, c)
    b = FE.collate(q, c)
    M.total_loss(mdl(b), b)["loss"].backward()
    for name in M.ADAPTING_MODULES:
        g = sum(float(p.grad.abs().sum()) for p in getattr(mdl, name).parameters() if p.grad is not None)
        assert g > 0, f"no gradient into {name}"
    assert float(mdl.pool_token.grad.abs().sum()) > 0 and float(mdl.mono_raw.grad.abs().sum()) > 0
    for name in M.CONDITIONING:
        emb = getattr(mdl, name)
        assert float(emb.weight.grad.abs().sum()) > 0, f"no gradient into {name}"
        assert float(emb.weight.detach().norm()) > 0
    # The fallback rows are trained through token dropout: adduct <unk>, CE <unk>, generated source "other".
    assert float(mdl.adduct_emb.weight.grad[0].abs().sum()) > 0
    assert float(mdl.ce_emb.weight.grad[0].abs().sum()) > 0
    assert float(mdl.source_emb.weight.grad[S.SOURCES.index("other")].abs().sum()) > 0
    assert not hasattr(mdl, "instrument_emb")


def test_embeddings_start_small():
    mdl = M.C3Placer(_small_cfg())
    for name in M.CONDITIONING:
        assert float(getattr(mdl, name).weight.detach().std()) < 0.05


def test_health_snapshot_is_a_copy():
    mdl = M.C3Placer(_small_cfg())
    init = M.module_params(mdl)
    with torch.no_grad():
        for p in mdl.parameters():
            p.add_(1.0)
    rec = M.health_record(mdl, init)
    assert min(rec["rel_l2"].values()) > 0


def test_monotone_weights_non_negative():
    mdl = M.C3Placer(_small_cfg())
    with torch.no_grad():
        mdl.mono_raw.fill_(-50.0)
    assert bool((mdl.monotone_weights() >= 0).all())
    names = [S.CAND_FEATURES[i] for i in mdl.cfg.monotone_idx]
    assert names and all(n.startswith("z_") and n[2:] in S.POSITIVE_EVIDENCE for n in names)


def test_spectrum_blind_arm_masks_every_spectral_input(data):
    q, c = data
    b = FE.collate(q.iloc[:5], c, blind=T.SPECTRAL_BLIND)
    for f in T.SPECTRAL_BLIND:
        for name in (f, f"z_{f}", f"delta_{f}"):
            if name in S.CAND_FEATURES:
                assert float(b["cand_m"][..., S.CAND_FEATURES.index(name)].abs().sum()) == 0, name
    for f in S.SPECTRAL_QUERY_FEATURES + ("n_routes", "min_parent_rank"):
        assert f in T.SPECTRAL_BLIND
    for f in S.SPECTRAL_QUERY_FEATURES:
        assert float(b["query_m"][:, S.QUERY_FEATURES.index(f)].abs().sum()) == 0, f


def test_policy_grid_sweeps_admission_gate_and_guards_each_anchor():
    for mode in P.MODES:
        assert {p.admit_gate for p in T.policy_grid(mode)} == set(T.ADMIT_GATES)
    # A policy that gains on Enveda but loses on TIMS Bench must be rejected (each anchor separately).
    base = [f"k{j}" for j in range(25)]
    eps = [
        {"base": base, "truth": ["n0"], "probs": {"n0": 0.9}, "novel_keys": ["n0"], "condition": "B_tier3a",
         "dataset": "enveda_natural_products", "molecule_id": "a", "cluster_id": "a", "in_db": False},
        {"base": base, "truth": ["k3"], "probs": {"n0": 0.9}, "novel_keys": ["n0"], "condition": "A_noref",
         "dataset": "timsbench_plant_standards", "molecule_id": "b", "cluster_id": "b", "in_db": True},
    ]
    pol, info = T.select_policy(eps, "rank4plus", weights={"C2A": 0.5, "C3A": 0.5})
    assert pol.theta > 1.0  # only the no-op survives


def _random_episodes(n: int, seed: int) -> list[dict]:
    """Synthetic episodes over every condition and both anchor datasets, with promoted rows and generated rows."""
    rng = np.random.default_rng(seed)
    eps = []
    dss = ("enveda_natural_products", "timsbench_plant_standards", "gnps_timstof_stress")
    for i in range(n):
        mid, ds = f"m{i // 5}", dss[(i // 5) % 3]
        cond = S.CONDITIONS[i % 5]
        base = [f"k{j}" for j in range(25)]
        nov = [f"n{j}" for j in range(int(rng.integers(0, 5)))]
        keys = base[:5] + nov
        p = rng.dirichlet(np.full(len(keys), 0.4))
        truth = [str(rng.choice(nov))] if (cond.startswith("B_") and nov and rng.random() < 0.6) else \
            [base[int(rng.choice([0, 0, 0, 1, 2, 3, 7]))]]
        eps.append({"episode_id": f"{mid}:{cond}", "base": base, "truth": truth, "probs": dict(zip(keys, p)),
                    "novel_keys": nov, "promoted_keys": ["k0"] if rng.random() < 0.1 else [],
                    "p_admit": float(rng.random()), "condition": cond, "dataset": ds, "molecule_id": mid,
                    "cluster_id": mid, "in_db": cond.startswith("A_")})
    return eps


def _slow_select(eps, mode, cap, grid, weights):
    """The pre-#262 selection loop (summarize over every episode for every policy)."""
    best = None
    for pol in T.policy_grid(mode, grid) + [P.Policy(mode, theta=2.0)]:
        rows = P.evaluate_episodes(eps, pol)
        sm = P.summarize(rows, weights=weights, cond_to_stratum=S.COND_TO_STRATUM, n_boot=0)
        if sm["H_top1"] > cap + 1e-12:
            continue
        if any(np.mean([r["mrr_new"] - r["mrr_base"] for r in rows if r["dataset"] == ds]) < -1e-12
               for ds in T.ANCHOR_DATASETS if any(r["dataset"] == ds for r in rows)):
            continue
        g = float(sm.get("weighted", {}).get("diff", 0.0))
        if best is None or g > best[0] + 1e-12:
            best = (g, pol)
    return best


@pytest.mark.slow
def test_fast_policy_selection_equals_the_summarize_loop():
    w = {"Class1_twins": 0.2, "Class2A_coconut": 0.2, "Class2B_unannot": 0.1, "Class3A_1hop": 0.3,
         "Class3B_cluster": 0.2}
    eps = _random_episodes(300, 1)
    for mode, cap in (("rank4plus", 0.0), ("rank23_strict", 0.0), ("rank13_cal", 0.002), ("rank13_cal", 0.05)):
        g, pol = _slow_select(eps, mode, cap, "v1", w)
        p2, info = T.select_policy(eps, mode, weights=w, max_h_top1=cap, grid="v1")
        assert p2 == pol and abs(info["weighted_gain"] - g) < 1e-12, mode
    sc = T._PolicyScorer(eps, w)
    for pol in T.policy_grid("rank13_cal", "v2")[::97]:
        rows = P.evaluate_episodes(eps, pol)
        sm = P.summarize(rows, weights=w, cond_to_stratum=S.COND_TO_STRATUM, n_boot=0)
        gain, h, _ = sc.score(pol)
        assert abs(gain - sm["weighted"]["diff"]) < 1e-12 and abs(h - sm["H_top1"]) < 1e-12


@pytest.mark.slow
def test_rank13_cal_subsumes_rank23_strict_and_never_falls_back_to_noop():
    w = {"Class1_twins": 0.2, "Class2A_coconut": 0.2, "Class2B_unannot": 0.1, "Class3A_1hop": 0.3,
         "Class3B_cluster": 0.2}
    eps = _random_episodes(400, 2)
    # Every rank23_strict policy has a rank13_cal twin (slot 1 closed) that places exactly the same way.
    g13 = T.policy_grid("rank13_cal", "v2")
    for x in T.policy_grid("rank23_strict", "v2"):
        tw = P.Policy("rank13_cal", theta=x.theta, gamma=x.gamma, theta1=T.NO_SLOT1, gamma1=2.0,
                      kmax_top=x.kmax_top, admit_gate=x.admit_gate)
        assert tw in g13
    for pol in T.policy_grid("rank23_strict", "v2")[::7]:
        tw = P.Policy("rank13_cal", theta=pol.theta, gamma=pol.gamma, theta1=T.NO_SLOT1, kmax_top=pol.kmax_top,
                      admit_gate=pol.admit_gate)
        for e in eps:
            kw = dict(promoted_keys=e["promoted_keys"], p_admit=e["p_admit"])
            assert P.place(e["base"], e["probs"], e["novel_keys"], pol, **kw) == \
                P.place(e["base"], e["probs"], e["novel_keys"], tw, **kw)
    # With a cap no slot-1 policy can meet, v2 rank13_cal still keeps the best rank23_strict gain (v1 fell to noop).
    p23, i23 = T.select_policy(eps, "rank23_strict", weights=w, max_h_top1=0.0, grid="v2")
    p13, i13 = T.select_policy(eps, "rank13_cal", weights=w, max_h_top1=0.0, grid="v2")
    assert i23["weighted_gain"] > 0 and not i13["is_noop"]
    assert i13["weighted_gain"] >= i23["weighted_gain"] - 1e-12
    p13s, _ = T.select(eps, "rank13_safe", weights=w, grid="v2")
    assert p13s.mode == "rank13_cal"


def test_rank13_safe_guards_cond_a_of_each_anchor_dataset():
    base = [f"k{j}" for j in range(25)]
    w = {"Class2A_coconut": 0.5, "Class3A_1hop": 0.5}
    eps = [  # gains a lot on Enveda Class 3A, loses a rank-2 answer on TIMS Bench Cond A, gains on TIMS Bench 3A
        {"base": base, "truth": ["n0"], "probs": {"n0": 0.9, "k0": 0.05, "k1": 0.05}, "novel_keys": ["n0"],
         "condition": "B_tier3a", "dataset": "enveda_natural_products", "molecule_id": "a", "cluster_id": "a",
         "in_db": False},
        {"base": base, "truth": ["k1"], "probs": {"n0": 0.9, "k0": 0.05, "k1": 0.05}, "novel_keys": ["n0"],
         "condition": "A_noref", "dataset": "timsbench_plant_standards", "molecule_id": "b", "cluster_id": "b",
         "in_db": True},
        {"base": base, "truth": ["n0"], "probs": {"n0": 0.9, "k0": 0.05, "k1": 0.05}, "novel_keys": ["n0"],
         "condition": "B_tier3a", "dataset": "timsbench_plant_standards", "molecule_id": "b", "cluster_id": "b",
         "in_db": False},
    ]
    pc, ic = T.select(eps, "rank13_cal", weights=w, grid="v2")
    ps, is_ = T.select(eps, "rank13_safe", weights=w, grid="v2")
    assert ic["weighted_gain"] > 0 and not ic["is_noop"]  # TIMS Bench as a whole still gains
    assert is_["is_noop"]  # but its Cond A loses, so the safe rule admits nothing


@pytest.mark.slow
def test_cpu_smoke_checkpoint_passes_model_health(data, tmp_path):
    q, c = data
    torch.set_num_threads(1)
    mdl, info = T.fit_model(q, c, cfg=_small_cfg(), epochs=25, patience=25, seed=0)  # default lr and schedule
    for name in M.CONDITIONING:
        assert float(getattr(mdl, name).weight.detach().norm()) > 0
    ck = tmp_path / "smoke.pt"
    M.save_checkpoint(ck, mdl, {"tag": "test"})
    mdl2, meta = M.load_checkpoint(ck)
    b = FE.collate(q.iloc[:4], c)
    mdl.eval(), mdl2.eval()
    with torch.no_grad():
        assert torch.allclose(mdl(b)["logits"], mdl2(b)["logits"])
    rec = M.health_record(mdl, info["init_params"], {"tag": "test"})
    rp = tmp_path / "smoke.record.json"
    rp.write_text(json.dumps(rec))
    r = subprocess.run([sys.executable, "-I", str(ROOT / "pipeline/model_health.py"), str(rp)], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_parameter_count_and_cpu_latency():
    mdl = M.C3Placer(M.PlacerConfig()).eval()
    n = sum(p.numel() for p in mdl.parameters())
    assert 1_000_000 <= n <= 5_000_000, n
    q, c = synth(1, seed=5)
    b = FE.collate(q.iloc[:1], c)
    torch.set_num_threads(1)
    with torch.no_grad():
        mdl(b)
        t = time.perf_counter()
        mdl(b)
        assert time.perf_counter() - t < 1.0


# ----------------------------------------------------------------------------- GPU scorer (CPU-checkable parts)


def test_gpu_parity_report_requires_rows():
    from pipeline.c3_placer import gpu_score as G

    man = pd.DataFrame({"dataset": ["d"] * 6, "molecule_id": ["m"] * 6, "key": list("abcdef"),
                        "parity_kind": ["known_w13c1"] * 6, "ref_w13c1_h2": np.arange(6.0)})
    good = man[["dataset", "molecule_id", "key"]].assign(w13c1_h2=np.arange(6.0) + 1e-5)
    assert G.parity_report(man, None, good)["passed"]
    bad = good.assign(w13c1_h2=np.arange(6.0) + 0.1)
    assert not G.parity_report(man, None, bad)["passed"]
    assert not G.parity_report(man, None, good.iloc[:2])["passed"]
    assert not G.parity_report(man, None, None)["passed"]


def test_gpu_manifest_scores_every_generated_row_and_samples_parity(data):
    from pipeline.c3_placer import gpu_score as G

    q, c = data
    kw = {(d, m, k): 0.1 for d, m, k, n in zip(c.dataset, c.molecule_id, c.key, c.is_novel) if not n}
    man = G.build_manifest(q, c, known_w13c1=kw, parity_n=10)
    gen = man[man.parity_kind == ""]
    assert len(gen) == c[c.is_novel].drop_duplicates(["dataset", "molecule_id", "key"]).shape[0]
    assert gen.need_w13c1.all() and not gen[gen.source == "reach1hop"].need_spectral.any()
    assert (man.parity_kind == "known_w13c1").sum() == 10


def test_parity_and_attach_keep_overlapping_tautomer_rows_apart(data):
    """Audit #168: a known parity row and a generated row share (dataset, molecule_id, key) but differ in SMILES
    (tautomers) and score. Parity compares the known row only; attach_scores writes the generated row's score only."""
    from pipeline.c3_placer import gpu_score as G

    key = dict(dataset="d", molecule_id="m", key="K")
    man = pd.DataFrame([
        {**key, "smiles": "NC(=O)C", "source": "reach1hop", "parity_kind": ""},
        {**key, "smiles": "N=C(O)C", "source": "known", "parity_kind": "known_w13c1", "ref_w13c1_h2": 0.888122},
    ] + [{"dataset": "d", "molecule_id": "m", "key": f"P{i}", "smiles": f"C{'C' * i}O", "source": "known",
          "parity_kind": "known_w13c1", "ref_w13c1_h2": float(i)} for i in range(5)])
    w13 = man[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].copy()
    w13["w13c1_h2"] = [0.886268, 0.888122] + [float(i) for i in range(5)]
    w13["w13c1_h1_bce"] = 0.0
    rep = G.parity_report(man, None, w13)
    assert rep["passed"] and rep["channels"]["w13c1_h2"]["n"] == 6, rep
    cands = pd.DataFrame([{**key, "episode_id": "e", "smiles": "NC(=O)C", "is_novel": True, "w13c1_h2": np.nan,
                           "w13c1_h1_bce": np.nan},
                          {**key, "episode_id": "e2", "smiles": "N=C(O)C", "is_novel": False, "w13c1_h2": 0.888122,
                           "w13c1_h1_bce": 0.1}])
    out = G.attach_scores(cands, w13=w13)
    assert out.loc[0, "w13c1_h2"] == 0.886268 and out.loc[1, "w13c1_h2"] == 0.888122


def test_build_manifest_parity_rows_are_unique(data):
    from pipeline.c3_placer import gpu_score as G

    q, c = data
    c2 = pd.concat([c, c[~c.is_novel].head(50)], ignore_index=True)  # duplicate known rows across episodes
    kw = {(d, m, k): 0.1 for d, m, k, n in zip(c2.dataset, c2.molecule_id, c2.key, c2.is_novel) if not n}
    man = G.build_manifest(q, c2, known_w13c1=kw, parity_n=150)
    pr = man[man.parity_kind == "known_w13c1"]
    assert not pr.duplicated(["dataset", "molecule_id", "key"]).any()


def test_remote_verification_rejects_a_changed_file(tmp_path):
    from pipeline.c3_placer import gpu_score as G

    (tmp_path / "a").mkdir()
    f = tmp_path / "a" / "w.pt"
    f.write_bytes(b"x")
    tab = G.file_table(tmp_path, ["a/w.pt"])
    G.verify_files(tmp_path, tab)
    f.write_bytes(b"y")
    with pytest.raises(RuntimeError, match="sha256"):
        G.verify_files(tmp_path, tab)


# ----------------------------------------------------------------------------- built inputs (skipped when absent)


def _built(tag: str = "full"):
    qp, cp = BUILT / f"queries_{tag}.parquet", BUILT / f"cands_{tag}.parquet"
    if not (qp.is_file() and cp.is_file()):
        pytest.skip("built episodes absent (run build_episodes.py)")
    return pd.read_parquet(qp), pd.read_parquet(cp)


@pytest.mark.slow
def test_built_episodes_have_no_protected_casmi_or_tier3b_leak():
    from pipeline.evaluation import boardsim_ac_data as BD
    from pipeline.evaluation import identity

    q, c = _built()
    assert set(q.fold.astype(str)) <= {"0", "1", "2", "3", "4"}
    assert not any("casmi" in d for d in q.dataset.unique())
    prot = identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")
    assert not (set(q.molecule_id.astype(str)) & set(prot["ids"]))
    # A protected key may appear as a library decoy (as it does live); it is never a protected molecule's answer here.
    assert not (set(c.loc[c.is_truth.astype(bool), "key"].astype(str)) & set(prot["keys"]))
    assert not q.anchor_sealed.astype(bool).any()
    EP.leakage_audit(q, c)
    # Tier 3B: no known rival of a B_tier3b episode is a T >= 0.72 congener of the answer (deleted keys).
    b = q[q.condition == "B_tier3b"].set_index("episode_id")
    kn = c[~c.is_novel.astype(bool) & c.episode_id.isin(b.index)]
    for e, g in kn.groupby("episode_id"):
        assert not set(g.key) & set(json.loads(b.loc[e, "excluded_json"]))
    assert hasattr(BD, "compute_congener_exclusions")


@pytest.mark.slow
def test_replay_matches_boardsim_without_batch_delta_net(tmp_path):
    from dataclasses import replace
    import importlib.util

    from pipeline.c3_placer import replay as R
    from pipeline.evaluation import boardsim_ac as BAC
    from pipeline.results.w15_ma1a_lite.read_guard import ReadGuard

    if not (INPUTS / "dev04_cube").is_dir():
        pytest.skip("INPUTS absent")
    spec_ = importlib.util.spec_from_file_location("c3_build", RES / "build_episodes.py")
    be = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(be)
    with ReadGuard(tmp_path / "guard.json", extra_protected=[INPUTS / "evaluation_runs", INPUTS / "track2_reach_v2"]) as guard:
        q = be.read_cohort(guard, False)
        q = pd.concat([q[q.dataset == d].head(3) for d in sorted(q.dataset.unique())]).reset_index(drop=True)
        guard.dev_ids = set(q.molecule_id.astype(str))
        with guard.delegated_phase():
            ctx = BAC.BoardSimContext(q, cache_dir=tmp_path / "board", load_bdn=False, load_reach=True, log=lambda *_: None)
        spec = replace(BAC.profile_spec_from_json(be.PROFILE), batch_delta_net=False)
        rows = [(d, m, s) for d, m in zip(q.dataset, q.molecule_id) for s in BAC.STRATA]
        board = pd.DataFrame(rows, columns=["dataset", "molecule_id", "stratum"])
        ref = np.asarray(BAC.evaluate_board(ctx, board, spec)["mrr"], float)
        got = R.replay_board(ctx, spec, board)
    np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.slow
def test_colab_launcher_dry_run_passes(tmp_path):
    up = BUILT / "gpu_uploads_smoke.json"
    if not up.is_file():
        pytest.skip("GPU pack absent (run prepare_gpu_pack.py --episodes smoke)")
    rec = tmp_path / "dryrun.json"
    r = subprocess.run([sys.executable, "-I", str(RES / "launch_colab.py"), "--episodes", "smoke", "--dry-run",
                        "--session", "w16-c3-placer-test", "--record-out", str(rec),
                        "--out-dir", str(tmp_path / "colab")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["status"] == "ok" and out["gpus"] == ["H100", "A100", "L4"]
    assert json.loads(rec.read_text())["status"] == "ok"
    import tarfile

    with tarfile.open(tmp_path / "colab" / "job_code.tar.gz") as tf:
        names = set(tf.getnames())
    for rel in ("pipeline/c3_placer/gpu_score.py", "pipeline/subformula_ranker/scorer.py",
                "pipeline/orth_anacross/scoring.py", "pipeline/isomer_rank/virtual_np_stage.py"):
        assert any(n.endswith(rel) for n in names), rel


@pytest.mark.slow
def test_remote_shell_body_runs_and_stops_its_sync_loop(tmp_path):
    """The detached remote body, run here with a stand-in scorer: the final tarball is written, the exit code of the
    scorer is kept, and no sync loop outlives the job."""
    import importlib.util
    import tarfile

    spec_ = importlib.util.spec_from_file_location("c3_launch", RES / "launch_colab.py")
    L = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(L)
    cmd = L.remote_command("w13c1", 600, False)
    assert " -u -m pipeline.c3_placer.gpu_score" in cmd
    body = cmd[len("bash -c "):]
    import shlex

    body = shlex.split(body)[0]
    root = tmp_path / "c3"
    body = body.replace(L.REMOTE, str(root))
    body = body.replace(body[body.index("cd /content/code"):], f"echo done > {root}/out/status.json; exit 7\n")
    r = subprocess.run(["bash", "-c", body], capture_output=True, text=True, timeout=60)
    assert r.returncode == 7
    with tarfile.open(root / "out.tgz") as tf:
        assert "out/status.json" in tf.getnames()
    ps = subprocess.run(["pgrep", "-f", f"{root}/.stop_sync"], capture_output=True, text=True)
    assert ps.stdout.strip() == ""


def test_setup_script_creates_every_upload_folder():
    import ast
    import importlib.util

    spec_ = importlib.util.spec_from_file_location("c3_launch2", RES / "launch_colab.py")
    L = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(L)
    src = L.remote_setup_script(["/content/c3/pack/spectra/a.parquet", "/content/c3/inputs/orth_anacross/s1.pt"])
    ast.parse(src)
    assert "/content/c3/pack/spectra" in src and "/content/c3/inputs/orth_anacross" in src and "rdkit" in src


# ----------------------------------------------------------------------------- Phase 2: unbiased Reach, generators


def _fake_rep(novels, probs, base_extra=()):
    df = pd.DataFrame({"key": ["K1", "K2", "K3"], "smiles": ["C", "CC", "CCC"], "formula_key": [11, 11, 22],
                       "formula_llr": [-1.0, -1.0, -3.0], "sp_plus_f": [3.0, 2.0, 1.0], "in_shortlist": [True] * 3})
    return {"df": df, "truth_keys": ["N9"], "base": ["K1", *base_extra, "K2", "K3"], "perm": np.array([0, 1, 2]),
            "prom": np.zeros(3, bool), "novels": novels, "probs": np.asarray(probs, float), "dataset": "d",
            "molecule_id": "m", "promoted": False, "lib": None, "excluded_keys": []}


def _novel(k, sp):
    return {"key": k, "smiles": f"O{k}", "formula_key": 11, "sp_neural": sp, "ranker_z": 0.0}


def test_reach_order_sp_neural_ignores_the_in_sample_specialist():
    # The specialist prefers N1; the raw spectral sum prefers N3. A base-list row (N2) always comes first.
    nov = [_novel("N1", 0.1), _novel("N2", 0.0), _novel("N3", 0.9)]
    rep = _fake_rep(nov, [0.9, 0.0, 0.1], base_extra=("N2",))
    kw = dict(condition="B_tier3a", episode_id="e", cluster_id="c", fold="0", raw_sp={}, w13c1={}, m_reach=2)
    _, rows_s = EP.build_episode(rep, **kw)
    _, rows_n = EP.build_episode(rep, reach_order="sp_neural", **kw)
    gen = lambda rows: [r["key"] for r in rows if r["is_novel"]]  # noqa: E731
    assert gen(rows_s) == ["N2", "N1"] and gen(rows_n) == ["N2", "N3"]
    assert all("specialist_prob" not in r for r in rows_n)
    with pytest.raises(ValueError):
        EP.build_episode(rep, reach_order="bogus", **kw)


def test_blind_top3_is_label_free_and_filters_denovo_formulas():
    from pipeline.results.w16_big1c_c3_placer import build_episodes as BE

    df = pd.DataFrame({"formula_key": [1, 1, 2, 3, 4], "formula_llr": [-1.0, -0.5, -2.0, -0.1, -9.0]})
    assert [k for k, _ in EP.blind_top3(df)] == [3, 1, 2]
    rows = [{"key": f"X{f}", "formula_key": f} for f in (4, 2, 1)]
    assert [r["key"] for r in BE.denovo_for_condition(rows, df)] == ["X2", "X1"]
    assert EP.blind_top3(df.iloc[:0]) == []


def test_denovo_rows_are_plugin_candidates_and_deduplicated_against_known_keys():
    nov = [_novel("N1", 0.5)]
    rep = _fake_rep(nov, [0.5])
    pool = [{"key": "K2", "smiles": "CC", "formula_key": 11, "log_p_editor": -1.0, "editor_beam_rank": 1.0},
            {"key": "D1", "smiles": "OCC", "formula_key": 11, "log_p_editor": -2.0, "editor_beam_rank": 2.0}]
    _, rows = EP.build_episode(rep, condition="A_twins", episode_id="e", cluster_id="c", fold="0", raw_sp={},
                               w13c1={}, other_pools={"denovo": pool}, reach_order="sp_neural")
    dn = [r for r in rows if r["source"] == "denovo"]
    assert [r["key"] for r in dn] == ["D1"] and dn[0]["log_p_editor"] == -2.0 and dn[0]["editor_beam_rank"] == 2.0
    assert dn[0]["formula_llr"] == -1.0  # the formula's own LLR, like-for-like with the known rows


def test_manifest_reuses_earlier_w13c1_rows_by_exact_identity(data):
    from pipeline.c3_placer import gpu_score as G

    q, c = data
    nov = c[c.is_novel].drop_duplicates(["dataset", "molecule_id", "key"])
    first = nov.iloc[0]
    done = {(first.dataset, first.molecule_id, first.key, first.smiles),
            (first.dataset, first.molecule_id, first.key, first.smiles + "X")}  # another tautomer: no effect
    man = G.build_manifest(q, c, known_w13c1={}, parity_n=0, w13c1_done=done)
    assert (~man.need_w13c1).sum() == 1
    r = man[~man.need_w13c1].iloc[0]
    assert (r.molecule_id, r.key, r.smiles) == (first.molecule_id, first.key, first.smiles)


def test_spectral_mapping_uses_live_functions_and_never_overwrites_cached_rows():
    from pipeline.c3_placer import gpu_score as G
    from pipeline.isomer_rank import virtual_np_stage as VNS

    st = {"b_mean": 0.2, "b_std": 1.5, "z_mean": 0.1, "z_std": 0.9, "k_means": [0.1, 0.2, 0.3, 0.4],
          "k_stds": [0.5, 0.5, 0.5, 0.5]}
    cfg = {"channels": ["ranker", "glacier", "flare_v1", "flare_v2"], "channel_scales": {
        "ranker": 1.0, "glacier": 2.0, "flare_v1": 1.0, "flare_v2": 1.0},
        "global_weights": {"ranker": 1.0, "glacier": 0.5, "flare_v1": 0.5, "flare_v2": 1.0}, "global_renorm": 2.0}
    kn = {"d": {"mols": ["m0", "m1"], "rk_stats": [st, st], "cv2_cfg": cfg, "comb_offsets": np.array([0.0, 1.0])}}
    spec = pd.DataFrame({"dataset": ["d", "d", "z"], "molecule_id": ["m1", "m9", "m0"], "key": ["A", "B", "C"],
                         "smiles": ["C", "CC", "CCC"], "parity_kind": [""] * 3, "cos_A_ema": [0.3] * 3,
                         "cos_B_ema": [0.2] * 3, "cos_sim67": [0.4] * 3, "cos_final30B": [0.1] * 3,
                         "glacier_v2": [0.5] * 3, "flare_v1": [0.2] * 3, "flare_v2": [0.3] * 3, "iceberg_bf": [np.nan] * 3})
    out = G.map_spectral_to_live_scale(spec, kn)
    rk = VNS._map_virtual_ranker_zscore([np.array([v]) for v in (0.3, 0.2, 0.4, 0.1)], np.array([1]), [st, st])
    sp = VNS._compute_virtual_combiner_sp(np.array([1]), rk, np.array([0.5]), np.array([0.2]), np.array([0.3]),
                                          np.array([np.nan]), cfg, np.array([0.0, 1.0]))
    assert out.loc[0, "ranker_z"] == pytest.approx(rk[0]) and out.loc[0, "sp_neural"] == pytest.approx(sp[0])
    assert out.loc[1:, "sp_neural"].isna().all()  # unknown molecule / dataset: masked, never a borrowed scale
    cands = pd.DataFrame({"dataset": ["d", "d"], "molecule_id": ["m1", "m1"], "key": ["A", "A"], "episode_id": ["e", "f"],
                          "is_novel": [True, False], "sp_neural": [np.nan, 7.0], "ranker_z": [np.nan, 7.0],
                          "glacier_v2": [np.nan, 7.0], "flare_v1": [np.nan] * 2, "flare_v2": [np.nan] * 2,
                          "iceberg_bf": [np.nan] * 2})
    att = G.attach_scores(cands, spectral=out)
    assert att.loc[0, "sp_neural"] == pytest.approx(sp[0]) and att.loc[1, "sp_neural"] == 7.0


@pytest.mark.slow
def test_phase2_built_episodes_are_symmetric_and_leak_free():
    from pipeline.evaluation import identity

    q, c = _built("p2_full")
    c, sym = EP.check_source_symmetry(q, c)
    assert all(v["kept"] for v in sym.values()) and {"reach1hop", "twohop", "denovo"} <= set(sym)
    EP.leakage_audit(EP.refresh_query_counts(q, c), c)
    assert "specialist_prob" not in c.columns
    cond = c.episode_id.map(q.set_index("episode_id")["condition"])
    nov = c.is_novel.astype(bool)
    assert not (c.is_truth.astype(bool) & nov & cond.isin(S.IN_DB_CONDITIONS)).any()
    prot = set(identity.load_protected(ROOT / "legacy-pipeline/benchmark/frozen")["keys"])
    assert not set(c.loc[nov, "key"].astype(str)) & prot


# ----------------------------------------------------------------------------- Phase-2 audit #215 regressions


def _cross_source_cands():
    """Key S1 is a one-hop row (cached spectral stack) in B_tier3a and a two-hop row (no cache) in B_tier3b."""
    base = dict(dataset="d", molecule_id="m", formula_key=1, is_truth=False)
    rows = [
        {**base, "episode_id": "m:B_tier3a", "key": "S1", "smiles": "CCO", "source": "reach1hop", "is_novel": True,
         "glacier_v2": 0.7, "sp_neural": 1.0, "flare_v1": 0.1, "flare_v2": 0.2, "iceberg_bf": np.nan, "ranker_z": 0.3},
        {**base, "episode_id": "m:B_tier3b", "key": "S1", "smiles": "CCO", "source": "twohop", "is_novel": True,
         "glacier_v2": np.nan, "sp_neural": np.nan, "flare_v1": np.nan, "flare_v2": np.nan, "iceberg_bf": np.nan,
         "ranker_z": np.nan},
        {**base, "episode_id": "m:B_tier3b", "key": "K1", "smiles": "C", "source": "known", "is_novel": False,
         "glacier_v2": 0.5, "sp_neural": 0.5, "flare_v1": 0.1, "flare_v2": 0.1, "iceberg_bf": np.nan, "ranker_z": 0.1},
    ]
    c = pd.DataFrame(rows)
    q = pd.DataFrame({"episode_id": ["m:B_tier3a", "m:B_tier3b"], "dataset": "d", "molecule_id": "m"})
    return q, c


def test_manifest_scores_a_key_that_is_one_hop_elsewhere_and_attach_fills_it():
    from pipeline.c3_placer import gpu_score as G

    q, c = _cross_source_cands()
    man = G.build_manifest(q, c, known_w13c1={}, parity_n=0)
    r = man[man.key == "S1"]
    assert len(r) == 1 and bool(r.need_spectral.iloc[0])
    G.manifest_coverage(c, man)
    spec = pd.DataFrame({"dataset": ["d"], "molecule_id": ["m"], "key": ["S1"], "smiles": ["CCO"], "parity_kind": [""],
                         "glacier_v2": [0.69], "flare_v1": [0.11], "flare_v2": [0.21], "iceberg_bf": [np.nan],
                         "ranker_z": [0.31], "sp_neural": [0.99]})
    out = G.attach_scores(c, spectral=spec)
    two = out[(out.key == "S1") & (out.source == "twohop")].iloc[0]
    one = out[(out.key == "S1") & (out.source == "reach1hop")].iloc[0]
    assert two.sp_neural == 0.99 and two.glacier_v2 == 0.69  # filled
    assert one.sp_neural == 1.0 and one.glacier_v2 == 0.7    # cached one-hop values kept
    bad = man.copy()
    bad["need_spectral"] = False
    with pytest.raises(AssertionError, match="unscored"):
        G.manifest_coverage(c, bad)


def test_reach_spectral_parity_rows_keep_their_w13c1_scores_reused_or_fresh(data):
    from pipeline.c3_placer import gpu_score as G

    q, c = data
    r1 = c[c.source == "reach1hop"]
    reach = {(d, m, k): {"glacier_v2": 0.5, "flare_v1": 0.1, "flare_v2": 0.2}
             for d, m, k in zip(r1.dataset, r1.molecule_id, r1.key)}
    nov = c[c.is_novel].drop_duplicates(["dataset", "molecule_id", "key"])
    done = {t for i, t in enumerate(zip(nov.dataset, nov.molecule_id, nov.key, nov.smiles)) if i % 2 == 0}
    man = G.build_manifest(q, c, known_w13c1={}, reach_cache=reach, parity_n=30, w13c1_done=done)
    pr = man[man.parity_kind == "reach_spectral"]
    assert len(pr) == 30 and (~pr.need_w13c1).any() and pr.need_w13c1.any()
    fresh = man[man.need_w13c1.astype(bool)][["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
        w13c1_h2=0.4, w13c1_h1_bce=0.0)
    reused = nov[[t in done for t in zip(nov.dataset, nov.molecule_id, nov.key, nov.smiles)]][
        ["dataset", "molecule_id", "key", "smiles"]].assign(parity_kind="", w13c1_h2=0.6, w13c1_h1_bce=0.0)
    out = G.attach_scores(c, w13=pd.concat([fresh, reused], ignore_index=True))
    assert out.loc[out.is_novel.astype(bool), "w13c1_h2"].notna().all()
    pk = set(zip(pr.dataset, pr.molecule_id, pr.key))
    sel = np.array([(d, m, k) in pk for d, m, k in zip(out.dataset, out.molecule_id, out.key)]) & out.is_novel.astype(bool).to_numpy()
    hit = out[sel]
    assert len(hit) and hit.w13c1_h2.notna().all()


def test_glacier_parity_gate_is_distributional_and_continuous_channels_stay_tight():
    from pipeline.c3_placer import gpu_score as G

    n = 200
    rng = np.random.default_rng(0)
    man = pd.DataFrame({"dataset": "d", "molecule_id": [f"m{i}" for i in range(n)], "key": [f"K{i}" for i in range(n)],
                        "smiles": "C", "parity_kind": "reach_spectral", "ref_glacier_v2": 0.5, "ref_flare_v1": 0.1,
                        "ref_flare_v2": 0.2})
    d = np.where(rng.random(n) < 0.6, 0.0, rng.uniform(0, 5e-4, n))
    d[7] = 2.35e-3  # one discrete proposal flip on a one-spectrum molecule (#215)
    spec = man[["dataset", "molecule_id", "key", "smiles", "parity_kind"]].assign(
        glacier_v2=0.5 + d, flare_v1=0.1, flare_v2=0.2)
    assert G.parity_report(man, spec, None)["passed"]
    spec2 = spec.assign(glacier_v2=0.5 + 3e-4)  # a systematic shift fails the median rule
    assert not G.parity_report(man, spec2, None)["passed"]
    spec3 = spec.assign(flare_v2=0.2 + np.where(np.arange(n) == 3, 3e-3, 0.0))  # continuous channel: max-abs
    assert not G.parity_report(man, spec3, None)["passed"]
