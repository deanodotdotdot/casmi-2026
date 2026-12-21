"""Unit and regression tests for W12 Reach v4 Unlocked Stack (#57 Tier-1, Adaptive Tail kmax,
#51b 350 Da, config/profile/notebook parity, and legacy bit-exactness)."""
from __future__ import annotations

import math

import pytest

import pipeline.config as CFG
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import local_isomer_reranker as LIR

pytestmark = pytest.mark.slow


def _make_knowns(n: int = 12, *, promoted_at: set[int] | None = None, base_sp: float = 20.0) -> list[dict]:
    prom = promoted_at or set()
    rows = []
    for i in range(n):
        sp = base_sp - 0.5 * i
        rows.append({
            "molecule_id": "mol-1",
            "key": f"K{i:02d}",
            "rank": i + 1,
            "score": sp + 1.0,
            "prior": 1.0,
            "formula": 0.0,
            "spectral": sp,
            "sp_plus_f": sp,
            "fragment": 0.0,
            "analogue": 0.0,
            "promoted": (i in prom),
            "source": "index",
            "is_generated": False,
        })
    return rows


def _make_novels(specs: list[tuple[str, float, int]]) -> list[dict]:
    out = []
    for key, sp, n_routes in specs:
        out.append({
            "molecule_id": "mol-1",
            "key": key,
            "smiles": "CCO",
            "formula_key": 123,
            "formula_rank": 1,
            "sp_plus_f": sp,
            "sp_neural": sp,
            "formula": 0.0,
            "has_vnp1": True,
            "n_routes": n_routes,
            "sources": ("vnp_1step", "glyco_parent") if n_routes >= 2 else ("vnp_1step",),
        })
    return out


def test_legacy_bit_exact_when_reach_v4_options_unset() -> None:
    knowns = _make_knowns(12)
    novs = _make_novels([("G1", 25.0, 2), ("G2", 21.0, 1), ("G3", 19.5, 1), ("G4", 19.0, 1)])
    probs = [0.98, 0.50, 0.08, 0.06]
    pol_v3 = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
    )
    out = LIR.admit_specialist_candidates(knowns, novs, probs, pol_v3, top_k=25)
    assert out[0]["key"] == "K00"
    assert out[1]["key"] == "G1"
    assert sum(1 for r in out if r["is_generated"]) == 2


def test_tier1_promotes_multiparent_unpromoted_only() -> None:
    novs = _make_novels([("G1", 23.0, 2), ("G2", 20.5, 1)])
    probs = [0.97, 0.40]
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tier1_prob=0.96, tier1_margin=2.5,
    )
    # !promoted + multi-parent + prob>=0.96 + sp_diff=3.0>=2.5 -> Place 1
    out_unp = LIR.admit_specialist_candidates(_make_knowns(10), novs, probs, pol, top_k=25)
    assert out_unp[0]["key"] == "G1"
    assert out_unp[0]["tier_place"] == 1
    assert out_unp[0]["prior"] == 0.0
    assert out_unp[1]["key"] == "K00"

    # promoted query -> NEVER promotes to Place 1
    out_pro = LIR.admit_specialist_candidates(_make_knowns(10, promoted_at={0}), novs, probs, pol, top_k=25)
    assert out_pro[0]["key"] == "K00"

    # single-parent candidate -> NEVER promotes to Place 1
    novs_sp = _make_novels([("G1", 23.0, 1), ("G2", 20.5, 1)])
    out_sp = LIR.admit_specialist_candidates(_make_knowns(10), novs_sp, probs, pol, top_k=25)
    assert out_sp[0]["key"] == "K00"
    assert out_sp[1]["key"] == "G1"


def test_adaptive_tail_kmax_places_only_in_tail_and_unpromoted() -> None:
    knowns = _make_knowns(15, base_sp=20.0)
    novs = _make_novels([
        ("G1", 19.2, 1),
        ("G2", 18.8, 1),
        ("G3", 18.5, 1),
        ("G4", 18.2, 1),
        ("G5", 18.0, 1),
        ("G6", 17.8, 1),
    ])
    probs = [0.60, 0.30, 0.09, 0.07, 0.05, 0.045]
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    out = LIR.admit_specialist_candidates(knowns, novs, probs, pol, top_k=25)
    gen_rows = [r for r in out if r["is_generated"]]
    assert len(gen_rows) == 5
    # Places 1..2 untouched; G3..G5 strictly at rank >= 8
    assert out[0]["key"] == "K00"
    assert out[1]["key"] == "K01"
    tail_ranks = {r["key"]: r["rank"] for r in gen_rows if r["key"] in {"G3", "G4", "G5"}}
    assert set(tail_ranks.keys()) == {"G3", "G4", "G5"}
    assert all(rnk >= 8 for rnk in tail_ranks.values())
    assert all(r["prior"] == 0.0 for r in gen_rows)

    # On promoted query, adaptive tail does NOT activate (stays <= kmax=2)
    out_pro = LIR.admit_specialist_candidates(_make_knowns(15, promoted_at={0}), novs, probs, pol, top_k=25)
    assert sum(1 for r in out_pro if r["is_generated"]) <= 2


def test_tail_admits_when_max_prob_below_slot1() -> None:
    """Blocker 1 regression: when max(probs) < prob_threshold_slot1 (0.12) but >= tail_prob_threshold (0.04),
    adaptive tail MUST still admit candidates into Places >= tail_min_place on !promoted queries."""
    knowns = _make_knowns(15, base_sp=20.0)
    novs = _make_novels([("G1", 19.0, 1), ("G2", 18.5, 1), ("G3", 18.0, 1)])
    probs = [0.08, 0.06, 0.05]  # all < 0.12!
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    out = LIR.admit_specialist_candidates(knowns, novs, probs, pol, top_k=25)
    gen_rows = [r for r in out if r["is_generated"]]
    assert len(gen_rows) == 3
    assert all(r["rank"] >= 8 for r in gen_rows)
    assert all(r["prior"] == 0.0 for r in gen_rows)
    assert all("_multi_parent" not in r for r in out)


def test_tail_never_jumps_ahead_of_higher_prob_admitted_generated() -> None:
    """Tail ordering regression: a lower-prob tail candidate must NEVER jump ahead of an already-admitted
    higher-prob generated candidate (fixes timsbench ev-b2e4afbcd516b5d3)."""
    knowns = _make_knowns(18, base_sp=20.0)
    # G1 has high prob (0.875) but lands at rank 14 (low sp=14.0); G3 has lower prob (0.07) and higher sp=17.5
    novs = _make_novels([("G1", 14.0, 1), ("G2", 13.5, 1), ("G3", 17.5, 1)])
    probs = [0.875, 0.240, 0.070]
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        min_sp_minus_maxk=-10.0,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tail_kmax=5, tail_prob_threshold=0.04, tail_min_place=8, tail_slot_margin=0.0,
    )
    out = LIR.admit_specialist_candidates(knowns, novs, probs, pol, top_k=25)
    ranks = {r["key"]: r["rank"] for r in out}
    assert ranks["G3"] > ranks["G1"]
    assert ranks["G3"] > ranks["G2"]


def test_tier1_guards_nan_and_known_key_duplicates() -> None:
    """Blocker 1 regression: NaN probabilities or duplicate known keys never break Tier-1 selection."""
    knowns = _make_knowns(10, base_sp=20.0)
    novs = _make_novels([("K00", 25.0, 2), ("G_NAN", 25.0, 2), ("G_OK", 23.0, 2)])
    probs = [0.99, float("nan"), 0.97]
    pol = LIR.SpecialistAdmissionPolicy(
        kmax=2, protect_top_m=2, min_place=4, protect_library_hits=True,
        prob_threshold_slot1=0.12, prob_threshold_slot2=0.12,
        tier3_prob=0.70, tier2_prob=0.90, tier2_margin=1.5,
        tier1_prob=0.96, tier1_margin=2.5,
    )
    out = LIR.admit_specialist_candidates(knowns, novs, probs, pol, top_k=25)
    assert out[0]["key"] == "G_OK"
    assert out[0]["tier_place"] == 1


def test_config_and_profile_reach_v4_unlocked() -> None:
    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2_t1c_reach_v4_unlocked")
    assert cfg.deep_reach is True
    assert cfg.deep_reach_specialist_tier1_prob == pytest.approx(0.96)
    assert cfg.deep_reach_specialist_tier1_margin == pytest.approx(2.5)
    assert cfg.deep_reach_tail_kmax == 5
    assert cfg.deep_reach_tail_prob_threshold == pytest.approx(0.04)
    assert cfg.deep_reach_tail_min_place == 8
    assert cfg.deep_reach_tail_slot_margin == pytest.approx(0.0)
    assert cfg.reach_novel_formula_min_mass == pytest.approx(350.0)
    assert cfg.reach_novel_formula_min_modcos == pytest.approx(0.72)
    assert cfg.top_high_mw == 250
    assert cfg.high_mw_threshold == pytest.approx(500.0)

    kw = DRS._specialist_tier_kwargs(cfg.to_dict())
    pol = LIR.SpecialistAdmissionPolicy(**kw)
    pol.validate()
    assert pol.tier1_prob == pytest.approx(0.96)
    assert pol.tail_kmax == 5
    assert pol.tail_min_place == 8


def test_policy_validation_rejects_invalid_v4_bounds() -> None:
    with pytest.raises(ValueError, match="tail_kmax"):
        LIR.SpecialistAdmissionPolicy(tail_kmax=7).validate()
    with pytest.raises(ValueError, match="tail_min_place"):
        LIR.SpecialistAdmissionPolicy(tail_kmax=4, tail_min_place=5).validate()
    with pytest.raises(ValueError, match="tier1_prob"):
        LIR.SpecialistAdmissionPolicy(tier2_prob=0.90, tier1_prob=0.85).validate()
