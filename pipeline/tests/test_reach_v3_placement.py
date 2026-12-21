"""Tests for Reach v3 (Deep Research Idea #15): unified Stage-1 budget, feature schema v2,
tiered placement and the pure-NumPy HistGradientBoosting export."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS

REPO = Path(__file__).resolve().parents[2]
PROD_SPEC_DIR = INPUTS / "track2_deep_reach_wide" / "production_specialist"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _known_rows(n: int, sps: list[float] | None = None, promoted: set[int] | None = None) -> list[dict]:
    promoted = promoted or set()
    sps = sps if sps is not None else [10.0 - 0.8 * i for i in range(n)]
    rows = []
    for i in range(n):
        rows.append({
            "molecule_id": "m",
            "key": f"KNOWN{i + 1:09d}",
            "smiles": "CCO",
            "formula_key": 1,
            "formula_rank": 1,
            "rank": i + 1,
            "score": sps[i] + 3.0,
            "prior": 3.0,
            "formula": 1.0,
            "spectral": sps[i] - 1.0,
            "fragment": 0.0,
            "analogue": 0.0,
            "promoted": (i + 1) in promoted,
            "source": "index",
            "is_generated": False,
            "sp_plus_f": sps[i],
        })
    return rows


def _novel(key: str, sp: float, *, src: str = "vnp1", **extra) -> dict:
    row = {
        "molecule_id": "m",
        "key": key,
        "smiles": "CCCO",
        "formula_key": 1,
        "formula_rank": 1,
        "sp_plus_f": sp,
        "sp_neural": sp - 1.0,
        "formula": 1.0,
        "rk_v": 0.6,
        "glacier_v2": 0.6,
        "flare_v1": 0.8,
        "flare_v2": 0.85,
        "parent_modcos": 0.8 if src in ("vnp1", "glyco_parent", "mmp_parent") else 0.0,
        "parent_n_matched": 8,
        "n_routes": 2,
        "min_seed_rank": 99 if src != "regio" else 2,
        "has_vnp1": src == "vnp1",
        "has_vnp2": src == "vnp2",
        "has_regio": src == "regio",
        "has_glyco_parent": src == "glyco_parent",
        "has_glyco_core": src == "glyco_core",
        "has_mmp_parent": src == "mmp_parent",
        "has_mmp_seed": src == "mmp_seed",
        "is_generated": True,
    }
    row.update(extra)
    return row


REACH_V2 = LIR.SpecialistAdmissionPolicy(
    kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
    prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
)


def _gen_ranks(out: list[dict]) -> list[int]:
    return [i + 1 for i, r in enumerate(out) if r.get("is_generated")]


def _known_order(out: list[dict]) -> list[str]:
    return [r["key"] for r in out if not r.get("is_generated")]


def _load_main_lir(tmp_path: Path):
    """Import `local_isomer_reranker.py` as committed on `main` (skips when git cannot show it)."""
    try:
        src = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(REPO), "show", "main:pipeline/isomer_rank/local_isomer_reranker.py"],
            check=True, capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"cannot read main's local_isomer_reranker.py: {exc}")
    if "FEATURE_SCHEMA_V2" in src:
        pytest.skip("main already carries schema v2; legacy comparison not meaningful")
    p = tmp_path / "lir_main.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("lir_main_for_parity", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lir_main_for_parity"] = mod
    spec.loader.exec_module(mod)
    return mod


def _random_pool(rng: np.random.Generator, n_known: int, n_gen: int, *, promoted: set[int] | None = None):
    k_sps = sorted((float(x) for x in rng.normal(8.0, 2.0, n_known)), reverse=True)
    known = _known_rows(n_known, k_sps, promoted)
    srcs = ["vnp1", "vnp2", "regio", "glyco_parent", "glyco_core", "mmp_parent", "mmp_seed"]
    novels = []
    for j in range(n_gen):
        src = srcs[int(rng.integers(0, len(srcs)))]
        sp = float(k_sps[0] + rng.normal(-1.0, 3.0))
        novels.append(_novel(
            f"GEN{j:011d}", sp, src=src,
            rk_v=float(rng.uniform(0.2, 0.9)), glacier_v2=float(rng.uniform(0.2, 0.9)),
            flare_v1=float(rng.uniform(0.2, 0.95)), flare_v2=float(rng.uniform(0.2, 0.95)),
            mmp_count=int(rng.integers(0, 2000)) if src.startswith("mmp") else 0,
            iceberg_bf=float(rng.uniform(0.0, 0.8)) if rng.random() < 0.7 else float("nan"),
        ))
    probs = rng.uniform(0.0, 1.0, n_gen)
    return known, novels, probs


# ---------------------------------------------------------------------------
# (b) Unified cross-source Stage-1 budget
# ---------------------------------------------------------------------------

def test_unified_stage1_config_validation() -> None:
    DRW.WideStage1Config(unified_total_cap=24).validate()
    DRW.WideStage1Config(unified_total_cap=32, unified_min_per_source=2).validate()
    for bad in (
        dict(unified_total_cap=0),
        dict(unified_total_cap=DRW.UNIFIED_MAX_TOTAL_CAP + 1),
        dict(unified_total_cap=True),
        dict(unified_total_cap=24, total_cap_per_mol=20),
        dict(unified_total_cap=6, unified_min_per_source=3),
        dict(unified_total_cap=24, unified_min_per_source=-1),
        dict(unified_total_cap=24, unified_buffer_extra=-1),
    ):
        with pytest.raises(ValueError):
            DRW.WideStage1Config(**bad).validate()
    # Off by default: the legacy per-source path is untouched.
    assert DRW.WideStage1Config().unified_total_cap is None


def test_unified_pool_ranks_all_sources_on_one_scale_and_respects_budget() -> None:
    cfg = DRW.WideStage1Config(unified_total_cap=3)
    rows = {
        DRW.SOURCE_VNP_1STEP: [
            {"smiles": "A", "formula_key": 1, "parent_modcos": 0.70},
            {"smiles": "B", "formula_key": 1, "parent_modcos": 0.60},
        ],
        DRW.SOURCE_VNP_2STEP: [{"smiles": "D", "formula_key": 1, "parent_modcos": 0.65}],
        DRW.SOURCE_REGIO_SWAP: [
            {"smiles": "B", "formula_key": 1, "n_routes": 3},
            {"smiles": "C", "formula_key": 1, "n_routes": 1},
            {"smiles": "E", "formula_key": 1, "n_routes": 1},
            {"smiles": "NOENS4", "formula_key": 1, "n_routes": 9},
        ],
    }
    ens4 = {"A": 0.1, "B": 0.5, "C": 0.2, "D": 0.3, "E": 0.25}
    fl2 = {"A": 0.3, "B": 0.2, "C": 0.9, "D": 0.4, "E": 0.85}
    ranked = DRW.score_unified_pool_for_mol(rows, ens4_scores=ens4, flare2_scores=fl2, cfg=cfg)
    smis = [r["smiles"] for r in ranked]
    assert "NOENS4" not in smis  # regio rows need a finite ens4 screen
    assert sorted(smis) == ["A", "B", "C", "D", "E"]  # one entry per SMILES across sources
    assert [r["score"] for r in ranked] == sorted((r["score"] for r in ranked), reverse=True)
    b = next(r for r in ranked if r["smiles"] == "B")
    assert b["sources"] == [DRW.SOURCE_VNP_1STEP, DRW.SOURCE_REGIO_SWAP]
    # Monotone in FLARE v2: raising one candidate's FLARE never lowers its rank.
    fl2_up = dict(fl2, A=0.99)
    ranked_up = DRW.score_unified_pool_for_mol(rows, ens4_scores=ens4, flare2_scores=fl2_up, cfg=cfg)
    assert [r["smiles"] for r in ranked_up].index("A") <= smis.index("A")

    exact = {(s, 1): f"K{s}" for s in "ABCDE"}
    sel = DRW.select_unified_verified_for_mol(
        ranked, exact_keys=exact, known_keys_by_fkey={1: {"KC"}}, deleted_keys=set(), total_cap=3,
    )
    kept = {r["key"] for rows_ in sel.values() for r in rows_}
    assert len(kept) == 3 and "KC" not in kept  # a known index key is never re-generated
    expect = [r["smiles"] for r in ranked if r["smiles"] != "C"][:3]
    assert kept == {f"K{s}" for s in expect}
    # Condition B: the deleted answer is not "known" any more and may be kept.
    sel_b = DRW.select_unified_verified_for_mol(
        ranked, exact_keys=exact, known_keys_by_fkey={1: {"KC"}}, deleted_keys={"KC"}, total_cap=3,
    )
    kept_b = [r["key"] for rows_ in sel_b.values() for r in rows_]
    assert "KC" in kept_b
    for rows_ in sel.values():
        for r in rows_:
            assert {"stage1_pf_score", "stage1_ens4_z", "stage1_flare_v2"} <= set(r)


def test_unified_selection_floor_and_dedup() -> None:
    ranked = [
        {"smiles": s, "score": 10.0 - i, "raw_tie": 0.0, "ens4_z": 0.0, "flare_v2": 0.0,
         "sources": [src], "rows": [(src, {"smiles": s, "formula_key": 1})]}
        for i, (s, src) in enumerate([
            ("R1", DRW.SOURCE_REGIO_SWAP), ("R2", DRW.SOURCE_REGIO_SWAP), ("R3", DRW.SOURCE_REGIO_SWAP),
            ("R4", DRW.SOURCE_REGIO_SWAP), ("V1", DRW.SOURCE_VNP_1STEP), ("W1", DRW.SOURCE_VNP_2STEP),
        ])
    ]
    exact = {(r["smiles"], 1): f"K{r['smiles']}" for r in ranked}
    exact[("R2", 1)] = "KR1"  # same exact key as R1 -> kept once
    no_floor = DRW.select_unified_verified_for_mol(ranked, exact_keys=exact, known_keys_by_fkey={}, deleted_keys=None, total_cap=3)
    assert [r["key"] for r in no_floor[DRW.SOURCE_REGIO_SWAP]] == ["KR1", "KR3", "KR4"]
    assert no_floor[DRW.SOURCE_VNP_1STEP] == [] and no_floor[DRW.SOURCE_VNP_2STEP] == []
    floor = DRW.select_unified_verified_for_mol(ranked, exact_keys=exact, known_keys_by_fkey={}, deleted_keys=None, total_cap=3, min_per_source=1)
    assert [r["key"] for r in floor[DRW.SOURCE_REGIO_SWAP]] == ["KR1"]
    assert [r["key"] for r in floor[DRW.SOURCE_VNP_1STEP]] == ["KV1"]
    assert [r["key"] for r in floor[DRW.SOURCE_VNP_2STEP]] == ["KW1"]


class _FakeIndex:
    """Minimal stand-in for `formula_to_isomer.lookup.Index` (sorted key column, spans per formula key)."""

    def __init__(self, keys_by_fk: dict[int, list[str]]) -> None:
        import pyarrow as pa

        self._spans: dict[int, tuple[int, int]] = {}
        allk: list[str] = []
        for fk in sorted(keys_by_fk):
            a = len(allk)
            allk.extend(keys_by_fk[fk])
            self._spans[fk] = (a, len(allk))
        self.table = pa.table({"key": allk})

    def span(self, fk: int) -> tuple[int, int]:
        return self._spans.get(int(fk), (0, 0))


def test_prefilter_unified_tail_caps_and_respects_known_and_deleted(monkeypatch) -> None:
    cfg = DRW.WideStage1Config(unified_total_cap=4, unified_buffer_extra=2)
    smis = [f"S{i}" for i in range(10)]
    v1 = {"m": [{"smiles": s, "formula_key": 7, "parent_modcos": 0.6} for s in smis[:4]]}
    v2 = {"m": [{"smiles": s, "formula_key": 7, "parent_modcos": 0.6} for s in smis[4:6]]}
    rg = {"m": [{"smiles": s, "formula_key": 7, "n_routes": 1} for s in smis[6:]]}
    # S9 and S8 score best; S9 resolves to a known index key, S8 to the deleted Condition B answer.
    ens4 = {("m", s): 0.1 * i for i, s in enumerate(smis)}
    fl2 = {("m", s): 0.05 * i for i, s in enumerate(smis)}
    calls: list[list] = []

    def _fake_resolve(pairs, workers=1):
        calls.append(list(pairs))
        return {p: f"K{p[0]}" for p in pairs}

    monkeypatch.setattr(DRW.RG, "resolve_exact_keys", _fake_resolve)
    idx = _FakeIndex({7: ["KS8", "KS9"]})
    key_cache: dict = {}
    kw = dict(st_ens4={}, st_fl2={}, t0=0.0, processes=1, log=lambda *_: None)
    merged, stats = DRW._prefilter_unified_tail(
        "toy", ["m"], v1, v2, rg, {"m": -1e9}, idx, cfg,
        deleted_keys_by_mol={"m": {"KS8"}}, ens4_cache=ens4, flare2_cache=fl2, exact_key_cache=key_cache, **kw,
    )
    keys = [r["key"] for r in merged["m"]]
    assert len(keys) == 4 == stats["n_merged"]
    assert "KS9" not in keys  # a known index key is never generated again
    assert "KS8" in keys      # the deleted answer (Condition B) may be generated
    assert len(calls) == 1 and len(calls[0]) <= 4 + 2  # only the verification buffer is resolved
    assert [r["stage1_pf_score"] for r in merged["m"]] == sorted((r["stage1_pf_score"] for r in merged["m"]), reverse=True)
    # Condition A: the answer is a known key, so it is dropped; the cache means no new resolution.
    merged_a, _ = DRW._prefilter_unified_tail(
        "toy", ["m"], v1, v2, rg, {"m": -1e9}, idx, cfg,
        deleted_keys_by_mol=None, ens4_cache=ens4, flare2_cache=fl2, exact_key_cache=key_cache, **kw,
    )
    keys_a = [r["key"] for r in merged_a["m"]]
    assert "KS8" not in keys_a and "KS9" not in keys_a and len(keys_a) == 4
    assert len(calls) == 1  # the same buffer is already in the exact-key cache: no new resolution


# ---------------------------------------------------------------------------
# (a) Feature schema v2
# ---------------------------------------------------------------------------

def test_schema_v1_features_are_bit_exact_with_main(tmp_path: Path) -> None:
    main_lir = _load_main_lir(tmp_path)
    assert tuple(main_lir.SPECIALIST_FEATURES) == LIR.SPECIALIST_FEATURES
    assert set(main_lir.MONOTONE_POS_FEATURES) == set(LIR.MONOTONE_POS_FEATURES)
    assert main_lir.monotone_constraints_vector() == LIR.monotone_constraints_vector()
    rng = np.random.default_rng(7)
    for _ in range(40):
        _known, novels, _p = _random_pool(rng, 12, int(rng.integers(1, 15)))
        ctx = {"max_known_sp": 9.0, "top5_known_sp": 9.0, "med_known_sp": 6.0, "top1_known_sp": 9.0,
               "max_known_glacier_v2": 0.7, "max_known_rk_v": 0.6, "max_known_flare_v1": 0.8, "max_known_flare_v2": 0.8,
               "rank2_known_sp": 8.5, "rank3_known_sp": 8.0}
        a = main_lir.extract_pool_features(novels, ctx)
        b = LIR.extract_pool_features(novels, ctx)
        assert a.shape == b.shape and np.array_equal(a, b)


def test_schema_v2_unaliases_sources_and_appends_features() -> None:
    assert LIR.SPECIALIST_FEATURES_V2[: len(LIR.SPECIALIST_FEATURES)] == LIR.SPECIALIST_FEATURES
    assert len(LIR.SPECIALIST_FEATURES_V2) == len(LIR.SPECIALIST_FEATURES) + 8
    for f in ("log1p_mmp_count", "sp_minus_rank2k", "sp_minus_rank3k", "flare2_vs_pool_second"):
        assert f in LIR.MONOTONE_POS_FEATURES_V2
    for f in ("has_glyco_parent", "has_glyco_core", "has_mmp_parent", "has_mmp_seed"):
        assert f not in LIR.MONOTONE_POS_FEATURES_V2  # source flags are free in sign
    rows = [
        _novel("G1", 9.0, src="glyco_parent"),
        _novel("G2", 8.0, src="mmp_seed", mmp_count=99, flare_v2=0.5),
        _novel("G3", 7.0, src="vnp1", flare_v2=0.95),
    ]
    ctx = {"max_known_sp": 9.5, "top1_known_sp": 9.5, **LIR.known_rank_context([9.5, 8.5, 7.5])}
    X1 = LIR.extract_pool_features(rows, ctx)
    X2 = LIR.extract_pool_features(rows, ctx, schema=LIR.FEATURE_SCHEMA_V2)
    F = list(LIR.SPECIALIST_FEATURES_V2)
    col = {f: X2[:, F.index(f)] for f in F}
    # v1 aliases glyco_parent onto has_vnp1 and mmp_seed onto has_regio; v2 does not.
    assert X1[0, F.index("has_vnp1")] == 1.0 and col["has_vnp1"][0] == 0.0
    assert X1[1, F.index("has_regio")] == 1.0 and col["has_regio"][1] == 0.0
    assert col["has_vnp1"][2] == 1.0
    assert list(col["has_glyco_parent"]) == [1.0, 0.0, 0.0]
    assert list(col["has_mmp_seed"]) == [0.0, 1.0, 0.0]
    assert col["log1p_mmp_count"][1] == pytest.approx(math.log1p(99))
    assert col["sp_minus_rank2k"][0] == pytest.approx(0.5)
    assert col["sp_minus_rank3k"][2] == pytest.approx(-0.5)
    assert col["flare2_vs_pool_second"][2] == pytest.approx(0.95 - 0.85)
    assert np.isfinite(X2).all()
    # Every other v1 column is unchanged.
    same = [j for j, f in enumerate(LIR.SPECIALIST_FEATURES) if f not in ("has_vnp1", "has_regio")]
    assert np.array_equal(X1[:, same], X2[:, same])
    assert LIR.extract_pool_features([], ctx, schema="v2").shape == (0, len(F))
    with pytest.raises(ValueError):
        LIR.extract_pool_features(rows, ctx, schema="v9")


def test_known_rank_context_fallbacks() -> None:
    assert LIR.known_rank_context([]) == {"rank2_known_sp": 0.0, "rank3_known_sp": 0.0}
    assert LIR.known_rank_context([5.0]) == {"rank2_known_sp": 5.0, "rank3_known_sp": 5.0}
    assert LIR.known_rank_context([5.0, 4.0, float("nan")]) == {"rank2_known_sp": 4.0, "rank3_known_sp": 4.0}


def test_merge_reach_v2_carries_mmp_count_and_ms2_support() -> None:
    base = {"m": [{"molecule_id": "m", "key": "K1", "smiles": "C", "formula_key": 1, "sources": ["vnp_1step"], "has_vnp1": True}]}
    glyco = {"m": [{"key": "K2", "smiles": "CC", "formula_key": 1, "sources": ["glyco_core"], "has_glyco_core": True, "ms2_support": 0.4}]}
    mmp = {"m": [
        {"key": "K1", "smiles": "C", "formula_key": 1, "sources": ["mmp_ref_parent"], "mmp_count": 40, "mmp_parent_modcos": 0.7},
        {"key": "K1", "smiles": "C", "formula_key": 1, "sources": ["mmp_seed_df0"], "mmp_count": 15, "seed_ens4": float("nan")},
        {"key": "K3", "smiles": "CCC", "formula_key": 1, "sources": ["mmp_seed_df0"], "mmp_count": float("nan")},
    ]}
    out = {r["key"]: r for r in DRS.merge_reach_v2_sources(["m"], base, glyco_by_mol=glyco, mmp_by_mol=mmp)["m"]}
    assert out["K1"]["mmp_count"] == 40 and out["K1"]["has_mmp_parent"] and out["K1"]["has_mmp_seed"]
    assert out["K2"]["ms2_support"] == pytest.approx(0.4)
    assert out["K3"]["mmp_count"] == 0


# ---------------------------------------------------------------------------
# (c) Tiered placement
# ---------------------------------------------------------------------------

def test_tier_policy_validation() -> None:
    LIR.SpecialistAdmissionPolicy(**{**REACH_V2.__dict__, "tier3_prob": 0.65, "tier2_prob": 0.85}).validate()
    for bad in (
        {"tier3_prob": 1.2},
        {"tier2_prob": -0.1},
        {"tier3_prob": 0.9, "tier2_prob": 0.8},
        {"tier2_prob": 0.9, "tier2_margin": -1.0},
        {"tier3_prob": 0.7, "tier3_margin": float("inf")},
        {"tier3_prob": True},
    ):
        with pytest.raises(ValueError):
            LIR.SpecialistAdmissionPolicy(**{**REACH_V2.__dict__, **bad}).validate()
    assert not REACH_V2.tiered
    assert DRS._specialist_tier_kwargs({}) == {}
    assert DRS._specialist_tier_kwargs({"deep_reach_specialist_tier3_prob": 0.65}) == {"tier3_prob": 0.65}


def test_legacy_admission_bit_exact_with_main(tmp_path: Path) -> None:
    main_lir = _load_main_lir(tmp_path)
    main_pol = main_lir.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-3.0, sp_slot_margin=1.0, regio_slot_margin=2.5,
    )
    rng = np.random.default_rng(11)
    for trial in range(300):
        promoted = {int(rng.integers(1, 12))} if rng.random() < 0.3 else set()
        known, novels, probs = _random_pool(rng, int(rng.integers(3, 30)), int(rng.integers(0, 12)), promoted=promoted)
        a = main_lir.admit_specialist_candidates(copy.deepcopy(known), copy.deepcopy(novels), probs, main_pol, top_k=25)
        b = LIR.admit_specialist_candidates(copy.deepcopy(known), copy.deepcopy(novels), probs, REACH_V2, top_k=25)
        assert a == b, f"trial {trial}"


def test_tiered_path_with_unreached_tiers_equals_legacy_without_low_promoted() -> None:
    """With no candidate reaching a tier, the tiered merge equals the legacy merge when no promoted
    known sits below the protected head (the legacy path then pulls nothing forward)."""
    pol = LIR.SpecialistAdmissionPolicy(**{**REACH_V2.__dict__, "tier3_prob": 1.0, "tier2_prob": 1.0})
    rng = np.random.default_rng(5)
    n_cmp = 0
    for _ in range(400):
        promoted = {int(rng.integers(1, 4))} if rng.random() < 0.3 else set()
        known, novels, probs = _random_pool(rng, int(rng.integers(3, 30)), int(rng.integers(0, 12)), promoted=promoted)
        probs = np.minimum(probs, 0.999)
        a = LIR.admit_specialist_candidates(copy.deepcopy(known), copy.deepcopy(novels), probs, REACH_V2, top_k=25)
        b = LIR.admit_specialist_candidates(copy.deepcopy(known), copy.deepcopy(novels), probs, pol, top_k=25)
        for r in b:
            r.pop("tier_place", None)
        assert a == b
        n_cmp += 1
    assert n_cmp == 400


def _tier_pol(**kw) -> LIR.SpecialistAdmissionPolicy:
    base = {**REACH_V2.__dict__, "tier3_prob": 0.65, "tier2_prob": 0.85, "tier2_margin": 2.0}
    base.update(kw)
    return LIR.SpecialistAdmissionPolicy(**base)


def test_tiered_never_touches_rank1_and_caps_kmax() -> None:
    rng = np.random.default_rng(3)
    pol = _tier_pol(tier2_margin=0.0, tier3_prob=0.0, tier2_prob=0.0)
    for _ in range(300):
        known, novels, probs = _random_pool(rng, int(rng.integers(1, 30)), int(rng.integers(1, 12)))
        probs = np.ones(len(novels))
        for n in novels:
            n["sp_plus_f"] += 50.0  # overwhelmingly strong generated candidates
        out = LIR.admit_specialist_candidates(copy.deepcopy(known), novels, probs, pol, top_k=25)
        assert out[0]["key"] == known[0]["key"]  # H_top1 guard: place 1 is never opened
        assert len(_gen_ranks(out)) <= 2
        assert all(r >= 2 for r in _gen_ranks(out))
        assert _known_order(out) == [k["key"] for k in known][: len(_known_order(out))]  # knowns keep their order
        assert [r["rank"] for r in out] == list(range(1, len(out) + 1))


def test_tier3_and_tier2_places_and_margins() -> None:
    known = _known_rows(10, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    pol = _tier_pol()
    # Low-confidence admitted candidate: legacy place 4 at the earliest.
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GLOW", 9.5)], np.array([0.3]), pol, top_k=25)
    assert _gen_ranks(out) == [4]
    # Tier 3: beats place-3 known (8.0) by more than the slot margin (1.0) -> place 3.
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GT3", 9.5)], np.array([0.7]), pol, top_k=25)
    assert _gen_ranks(out) == [3] and out[2]["tier_place"] == 3
    # Tier 2 confidence but sp not above place-2 known (9.0) + tier2_margin (2.0) -> place 3 only.
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GT2A", 10.5)], np.array([0.9]), pol, top_k=25)
    assert _gen_ranks(out) == [3]
    # Tier 2 confidence and sp > 9.0 + 2.0 -> place 2 (never place 1, even above the top known).
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GT2B", 11.5)], np.array([0.9]), pol, top_k=25)
    assert _gen_ranks(out) == [2] and out[0]["key"] == known[0]["key"]
    # Tier 3 margin override is stricter than the slot margin.
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GT3M", 9.5)], np.array([0.7]), _tier_pol(tier3_margin=2.0), top_k=25)
    assert _gen_ranks(out) == [4]
    # Pure regio uses the stricter regio slot margin (2.5): 10.2 > 8.0 + 2.5 is false -> after place 3.
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GRG", 10.2, src="regio")], np.array([0.7]), pol, top_k=25)
    assert _gen_ranks(out) == [4]


def test_tiered_respects_library_hits() -> None:
    known = _known_rows(10, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], promoted={5})
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("GT2", 30.0)], np.array([0.99]), _tier_pol(), top_k=25)
    # The promoted known stays at place 5; the generated candidate goes after it.
    assert out[4]["key"] == known[4]["key"] and out[4]["promoted"]
    assert _gen_ranks(out) == [6]


def test_tiered_two_candidates_order_and_kmax() -> None:
    known = _known_rows(10, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    novels = [_novel("GA", 11.5), _novel("GB", 9.6), _novel("GC", 12.0)]
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), novels, np.array([0.9, 0.7, 0.2]), _tier_pol(), top_k=25)
    gens = [r["key"] for r in out if r.get("is_generated")]
    assert len(gens) <= 2
    assert out[0]["key"] == known[0]["key"]


def test_tiered_never_passes_known_with_nonfinite_spectral_or_score() -> None:
    """Warning #2 guard: a known candidate with non-finite sp_plus_f/spectral/score cannot be passed in the tier path."""
    pol = _tier_pol(tier3_prob=0.65, tier2_prob=0.85, tier2_margin=1.5)
    # Case 1: place 2 known has spectral=NaN and no sp_plus_f (falls back to formula=1.0 in known_pure_sp_plus_f)
    known = _known_rows(6, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    known[1].pop("sp_plus_f", None)
    known[1]["spectral"] = float("nan")
    out = LIR.admit_specialist_candidates(copy.deepcopy(known), [_novel("G_STRONG", 25.0)], np.array([0.99]), pol, top_k=25)
    assert out[0]["key"] == known[0]["key"]
    assert out[1]["key"] == known[1]["key"]  # non-finite place 2 cannot be passed
    assert _gen_ranks(out) == [3]  # inserted before finite place 3 instead

    # Case 2: place 3 known has sp_plus_f=NaN (even though spectral/formula are finite)
    known2 = _known_rows(6, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
    known2[2]["sp_plus_f"] = float("nan")
    out2 = LIR.admit_specialist_candidates(copy.deepcopy(known2), [_novel("G_T3", 9.5)], np.array([0.75]), pol, top_k=25)
    assert out2[2]["key"] == known2[2]["key"]
    assert _gen_ranks(out2) == [4]

    # Case 3: place 2 known has score=NaN or spectral=None (missing spectral)
    for field, bad_val in (("score", float("nan")), ("score", None), ("spectral", None), ("fragment", float("inf"))):
        known3 = _known_rows(6, [10.0, 9.0, 8.0, 7.0, 6.0, 5.0])
        if field == "spectral":
            known3[1].pop("sp_plus_f", None)
        known3[1][field] = bad_val
        out3 = LIR.admit_specialist_candidates(copy.deepcopy(known3), [_novel("G_T2", 25.0)], np.array([0.99]), pol, top_k=25)
        assert out3[1]["key"] == known3[1]["key"], f"passed non-finite/None {field}={bad_val}"
        assert _gen_ranks(out3) == [3]


# ---------------------------------------------------------------------------
# Monotone sign checks (schema v2) and (d) pure-NumPy HGBR export
# ---------------------------------------------------------------------------

def _synthetic_v2(n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    F = list(LIR.SPECIALIST_FEATURES_V2)
    X = rng.normal(0.0, 1.0, (n, len(F)))
    for f in ("has_vnp1", "has_vnp2", "has_regio", "has_glyco_parent", "has_glyco_core", "has_mmp_parent", "has_mmp_seed"):
        X[:, F.index(f)] = (rng.random(n) < 0.3).astype(float)
    z = 1.2 * X[:, F.index("sp_plus_f")] + 0.8 * X[:, F.index("flare_v2")] - 1.0
    # Make the new monotone features anti-correlated with the label: the fit must still keep w >= 0.
    z -= 0.9 * X[:, F.index("sp_minus_rank2k")] + 0.6 * X[:, F.index("log1p_mmp_count")]
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(float)
    X[rng.random(X.shape) < 0.02] = np.nan  # exercise the missing-value branch of the trees
    return X, y


def test_v2_monotone_sign_bounds_and_monotonic_cst(tmp_path: Path) -> None:
    X, y = _synthetic_v2()
    spec = LIR.LocalIsomerSpecialist(feature_schema="v2", hgbr_max_iter=40).fit(np.nan_to_num(X), y)
    F = list(LIR.SPECIALIST_FEATURES_V2)
    for j, f in enumerate(F):
        if f in LIR.MONOTONE_POS_FEATURES_V2:
            assert spec.logit_.w_[j] >= 0.0, f
    assert list(spec.hgbr_.monotonic_cst) == LIR.monotone_constraints_vector("v2")
    # Empirical monotonicity of the blended probability in every +1 feature.
    base = np.nan_to_num(X[:200])
    p0 = spec.predict_proba(base)
    for f in ("sp_minus_rank2k", "sp_minus_rank3k", "log1p_mmp_count", "flare2_vs_pool_second", "sp_plus_f"):
        Xu = base.copy()
        Xu[:, F.index(f)] += 1.5
        assert np.all(spec.predict_proba(Xu) >= p0 - 1e-12), f


def test_numpy_hgbr_matches_sklearn_and_loader_prefers_json(tmp_path: Path) -> None:
    X, y = _synthetic_v2(seed=1)
    spec = LIR.LocalIsomerSpecialist(feature_schema="v2", hgbr_max_iter=60).fit(np.nan_to_num(X), y)
    # Refit the trees on X with NaNs so the missing-value routes are used.
    from sklearn.ensemble import HistGradientBoostingClassifier

    spec.hgbr_ = HistGradientBoostingClassifier(
        max_iter=60, learning_rate=0.05, max_depth=3, max_leaf_nodes=12, min_samples_leaf=30,
        l2_regularization=5.0, monotonic_cst=LIR.monotone_constraints_vector("v2"), random_state=0,
    ).fit(X, y.astype(int))
    d = LIR.export_hgbr_to_dict(spec.hgbr_, feature_schema="v2")
    np_model = LIR.NumpyHGBClassifier(json.loads(json.dumps(d)))
    p_sk = spec.hgbr_.predict_proba(X)[:, 1]
    p_np = np_model.predict_proba(X)[:, 1]
    assert np.max(np.abs(p_sk - p_np)) <= 1e-12
    assert LIR.hgbr_json_parity(spec.hgbr_, d, X) <= 1e-12

    out = tmp_path / "spec"
    rec = LIR.save_production_specialist(spec, out, policy=REACH_V2, parity_X=X)
    assert rec["feature_schema"] == "v2"
    assert rec["hgbr_json_parity_max_abs_dp"] <= 1e-12
    assert (out / "monotone_hgbr.json").is_file() and (out / "monotone_hgbr.joblib").is_file()
    s_json, pol_json, _ = LIR.load_production_specialist(out)
    s_jl, _, _ = LIR.load_production_specialist(out, prefer_json=False)
    assert isinstance(s_json.hgbr_, LIR.NumpyHGBClassifier)
    assert not isinstance(s_jl.hgbr_, LIR.NumpyHGBClassifier)
    assert s_json.feature_schema == "v2" and pol_json == REACH_V2
    # The blended model sees finite features only (the extractor clears NaN); the trees alone were
    # checked on rows with NaN above.
    Xf = np.nan_to_num(X)
    assert np.max(np.abs(s_json.predict_proba(Xf) - s_jl.predict_proba(Xf))) <= 1e-12
    assert np.max(np.abs(s_json.hgbr_.predict_proba(X)[:, 1] - s_jl.hgbr_.predict_proba(X)[:, 1])) <= 1e-12

    # A JSON file that does not match its recorded SHA-256 is refused.
    txt = (out / "monotone_hgbr.json").read_text()
    (out / "monotone_hgbr.json").write_text(txt.replace('"n_trees"', '"n_trees" ', 1))
    with pytest.raises(ValueError, match="SHA-256"):
        LIR.load_production_specialist(out)


def test_numpy_hgbr_rejects_malformed_json() -> None:
    X, y = _synthetic_v2(n=400, seed=2)
    spec = LIR.LocalIsomerSpecialist(feature_schema="v2", hgbr_max_iter=5).fit(np.nan_to_num(X), y)
    d = LIR.export_hgbr_to_dict(spec.hgbr_, feature_schema="v2")
    bad = json.loads(json.dumps(d))
    bad["schema_version"] = "other"
    with pytest.raises(ValueError):
        LIR.NumpyHGBClassifier(bad)
    bad = json.loads(json.dumps(d))
    bad["trees"][0]["left"][0] = 10_000
    with pytest.raises(ValueError):
        LIR.NumpyHGBClassifier(bad)
    with pytest.raises(ValueError):
        LIR.export_hgbr_to_dict(spec.hgbr_, feature_schema="v1")  # 50 features vs v1's 42
    with pytest.raises(ValueError):
        LIR.NumpyHGBClassifier(d).predict_proba(np.zeros((3, 7)))


@pytest.mark.skipif(not (PROD_SPEC_DIR / "monotone_hgbr.joblib").is_file(), reason="production specialist not built")
def test_production_specialist_json_export_parity(tmp_path: Path) -> None:
    rec = LIR.export_specialist_dir_to_json(PROD_SPEC_DIR, tmp_path / "prod_json", n_random_probe=5000)
    assert rec["hgbr_json_parity_max_abs_dp"] <= 1e-12
    s_json, pol_json, _ = LIR.load_production_specialist(tmp_path / "prod_json")
    s_jl, pol_jl, _ = LIR.load_production_specialist(PROD_SPEC_DIR)
    assert s_json.feature_schema == "v1" and pol_json == pol_jl
    rng = np.random.default_rng(9)
    Xp = s_jl.logit_.mu_ + rng.standard_normal((2000, len(s_jl.logit_.mu_))) * s_jl.logit_.sd_
    assert np.max(np.abs(s_json.predict_proba(Xp) - s_jl.predict_proba(Xp))) <= 1e-12
    assert not (tmp_path / "prod_json" / "monotone_hgbr.joblib").exists()
