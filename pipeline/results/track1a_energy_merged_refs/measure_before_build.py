"""Measure before the judge (Track 1A, energy-merged composite references; folds 0-4 only, no CASMI file read).

Three counts, written to `measure_before_build.json`:
  1. the reference: groups (key, adduct, instrument class, source) with two or more single energies, from the
     composite store's record;
  2. the development queries: spectra measured at several energies (stepped or merged) per dataset, and molecules with
     at least one such spectrum;
  3. the oracle: per dataset and mode, the answers that the current rule (`wave_d_s4_t1a_v2`) does not promote although
     a visible reference exists (true-hit misses), and how many of them the composites would lift over the same
     effective cutoff (same metric, matched-peak shrinkage, linear-cosine floor, polarity blend, light and e180 cutoffs).
     The answer is read alone here; whether a wrong candidate also rises is the judge's question.
     A leaky reference point, labelled as one: the same with no composite ever hidden (`leaky_upper_bound_*`). It lets
     a composite carry a hidden twin back in, so it is NOT a candidate rule and not a reading. It shows how many misses
     a composite could lift at all if hiding cost nothing; a rule that rebuilds a part-hidden composite from its
     visible members sits between the drop rule and this point (not a strict bound: a rebuilt composite has fewer
     members and could score higher or lower than either).

  .venv/bin/python -I pipeline/results/track1a_energy_merged_refs/measure_before_build.py \
      --composites build/isomer_rank/reference_energy_merged
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import CompositeReference, Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra, resolve  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
FOLDS = {"0", "1", "2", "3", "4"}
HERE = Path(__file__).resolve().parent


class _NoHide:
    """The composite store with hiding switched off: for the leaky upper bound only, never for a reading."""

    def __init__(self, comp):
        self._c = comp

    def __getattr__(self, name):
        return getattr(self._c, name)

    def hidden_codes(self, base_hidden, rebuild=True):
        return np.zeros(0, np.int64), {"composites_withheld": 0, "leaky_upper_bound": True}, None


def v2_library(ref, mol, key_index, spec, hidden, e180_mask, cfg, composites=None, rebuild=True):
    min_m = int(cfg.library_min_matched)
    per_cand_mm = np.where(e180_mask, max(int(cfg.e180_high_gate_min_matched), min_m), min_m).astype(np.int64)
    lib, _, _, info = LM.library_matches(
        ref, mol, key_index, spec, hidden, log=lambda *a: None, metric=str(cfg.library_metric), cross_adduct=bool(cfg.library_cross_adduct),
        below_precursor=BELOW_PRECURSOR, min_matched_peaks=min_m, adduct_floor=float(cfg.lib_floor), per_candidate_min_matched=per_cand_mm,
        polarity_blend=float(cfg.library_polarity_blend), min_linear_cosine=float(cfg.library_min_linear_cosine), composites=composites,
        composites_rebuild=rebuild)
    eff = LM.effective_library_cutoff(float(cfg.library_cutoff), mol, spec, e180_mask=e180_mask, e180_high_gate_cutoff=float(cfg.e180_high_gate_cutoff),
                                      light_cutoff=cfg.library_light_cutoff, light_precursor_mz=float(cfg.library_light_precursor_mz))
    return lib, eff, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--composites", type=Path, required=True)
    ap.add_argument("--cube", type=Path, default=INPUTS / "dev04_cube")
    ap.add_argument("--out", type=Path, default=HERE / "measure_before_build.json")
    a = ap.parse_args()

    cfg = CFG.PipelineConfig.from_profile("wave_d_s4_t1a_v2")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    comp = CompositeReference(a.composites, ref)
    rec = comp.record
    out: dict = {"profile": "wave_d_s4_t1a_v2", "composites": {"path": str(a.composites), "counts": rec["counts"], "params": rec["params"]},
                 "folds": sorted(FOLDS), "datasets": {}}

    molecules = pd.read_parquet(a.cube / "molecules.parquet", columns=["molecule_id", "dataset", "fold"])
    base = pd.read_parquet(a.cube / "base_candidates.parquet", columns=["dataset", "molecule_id", "key", "is_answer", "e180_mask"])
    base_place = pd.read_parquet(a.cube / "baselines" / "wave_d_s4_t1a_per_mol.parquet")
    base_place = base_place.set_index(base_place["molecule_id"].astype(str))

    for ds in DATASETS:
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        mds = molecules[(molecules.dataset == ds) & molecules.fold.astype(str).isin(FOLDS)]
        mols = sorted(mds.molecule_id.astype(str))
        pos = {m: i for i, m in enumerate(mols)}
        d: dict = {"molecules_0_4": len(mols)}

        # 2. the queries' energies
        q = pq.read_table(resolve(run_dir / "spectra"), columns=["molecule_id", "collision_energy_ev", "collision_energy_orig"]).to_pandas()
        q = q[q.molecule_id.astype(str).isin(pos)]
        nce = q.collision_energy_ev.map(lambda x: 0 if x is None else len(x))
        orig = q.collision_energy_orig.astype(str).str.lower()
        multi = (nce >= 2) | orig.str.contains("step") | orig.str.contains("ramp")
        d["query_spectra"] = int(len(q))
        d["query_spectra_energy_unknown"] = int((nce == 0).sum())
        d["query_spectra_multi_energy"] = int(multi.sum())
        d["molecules_with_a_multi_energy_spectrum"] = int(q.molecule_id[multi].nunique())
        d["top_multi_energy_strings"] = q.collision_energy_orig[multi].astype(str).value_counts().head(8).to_dict()
        multi_mols = set(q.molecule_id[multi].astype(str))

        # 3. the oracle on the answers
        ans = base[(base.dataset == ds) & base.is_answer & base.molecule_id.astype(str).isin(pos)].drop_duplicates("molecule_id")
        mol = ans.molecule_id.astype(str).map(pos).to_numpy(np.int64)
        keys = ans.key.astype(str).tolist()
        kidx = ref.key_index(keys)
        e180 = ans.e180_mask.to_numpy(bool)
        spec = read_spectra(resolve(run_dir / "spectra"), mols)
        ckey = comp.own_key_index(kidx)
        d["answers_in_candidates"] = int(len(ans))
        d["answers_with_a_reference_key"] = int((kidx >= 0).sum())
        d["answers_with_a_composite_key"] = int((ckey >= 0).sum())
        for mode in ("twins", "noref"):
            hidden, hide_info = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            lib0, eff, _ = v2_library(ref, mol, kidx, spec, hidden, e180, cfg)
            lib1, _, info1 = v2_library(ref, mol, kidx, spec, hidden, e180, cfg, composites=comp)
            libD, _, _ = v2_library(ref, mol, kidx, spec, hidden, e180, cfg, composites=comp, rebuild=False)
            libL, _, _ = v2_library(ref, mol, kidx, spec, hidden, e180, cfg, composites=_NoHide(comp))
            has = np.isfinite(lib0)
            prom0 = has & (lib0 >= eff)
            prom1 = np.isfinite(lib1) & (lib1 >= eff)
            miss = has & ~prom0
            rescued = miss & prom1
            rescued_leaky = miss & np.isfinite(libL) & (libL >= eff)
            rescued_drop = miss & np.isfinite(libD) & (libD >= eff)
            rise = np.nan_to_num(lib1, nan=0.0) - np.nan_to_num(lib0, nan=0.0)
            gap = eff - lib0
            ids = ans.molecule_id.astype(str).to_numpy()
            pl = base_place.reindex(ids)[f"place_{mode}"].to_numpy(np.float64)
            md = {
                "answers_with_a_visible_reference": int(has.sum()),
                "answers_promoted_by_the_rule": int(prom0.sum()),
                "true_hit_misses": int(miss.sum()),
                "true_hit_misses_with_a_multi_energy_query": int(sum(1 for i in np.flatnonzero(miss) if ids[i] in multi_mols)),
                "oracle_rescued_by_composites": int(rescued.sum()),
                "oracle_rescued_with_a_multi_energy_query": int(sum(1 for i in np.flatnonzero(rescued) if ids[i] in multi_mols)),
                "oracle_rescued_not_at_place_1_in_frozen_t1a": int(np.sum(rescued & ~(pl == 1))),
                "answers_whose_library_score_rose": int(np.sum(np.nan_to_num(lib1, nan=-1) > np.nan_to_num(lib0, nan=-1) + 1e-12)),
                "answers_lost": int(np.sum(prom0 & ~prom1)),
                "misses_whose_score_rose": int(np.sum(miss & (rise > 1e-12))),
                "rise_among_misses_that_rose": {"median": round(float(np.median(rise[miss & (rise > 1e-12)])), 4) if np.any(miss & (rise > 1e-12)) else None,
                                                "p90": round(float(np.quantile(rise[miss & (rise > 1e-12)], 0.9)), 4) if np.any(miss & (rise > 1e-12)) else None},
                "gap_to_cutoff_among_misses": {"median": round(float(np.median(gap[miss])), 4) if miss.any() else None,
                                               "share_within_0.05": round(float(np.mean(gap[miss] <= 0.05)), 4) if miss.any() else None},
                "multi_energy_query_misses_whose_score_rose": int(sum(1 for i in np.flatnonzero(miss & (rise > 1e-12)) if ids[i] in multi_mols)),
                "oracle_rescued_drop_only_no_rebuild": int(rescued_drop.sum()),
                "leaky_upper_bound_rescued": int(rescued_leaky.sum()),
                "leaky_upper_bound_rescued_not_at_place_1_in_frozen_t1a": int(np.sum(rescued_leaky & ~(pl == 1))),
                "composite_counts": {k: v for k, v in info1["counts"].items() if k.startswith("composite")},
                "rescued_examples": [{"molecule_id": ids[i], "lib_v2": round(float(lib0[i]), 4), "lib_with_composites": round(float(lib1[i]), 4),
                                      "cutoff": round(float(eff[i]), 3), "place_t1a": None if not np.isfinite(pl[i]) else int(pl[i]),
                                      "multi_energy_query": bool(ids[i] in multi_mols)} for i in np.flatnonzero(rescued)[:25]],
            }
            d[mode] = md
            print(f"{ds} {mode}: visible {md['answers_with_a_visible_reference']}, promoted {md['answers_promoted_by_the_rule']}, "
                  f"misses {md['true_hit_misses']}, oracle rescued {md['oracle_rescued_by_composites']} "
                  f"(multi-energy query {md['oracle_rescued_with_a_multi_energy_query']}, not at place 1 in t1a {md['oracle_rescued_not_at_place_1_in_frozen_t1a']}); "
                  f"misses rose {md['misses_whose_score_rose']}, drop-only {md['oracle_rescued_drop_only_no_rebuild']}, leaky bound {md['leaky_upper_bound_rescued']}")
        out["datasets"][ds] = d
    tot = {mode: {k: int(sum(out["datasets"][ds][mode][k] for ds in DATASETS)) for k in
                  ("answers_with_a_visible_reference", "answers_promoted_by_the_rule", "true_hit_misses", "oracle_rescued_by_composites",
                   "oracle_rescued_with_a_multi_energy_query", "oracle_rescued_not_at_place_1_in_frozen_t1a", "answers_lost",
                   "misses_whose_score_rose", "multi_energy_query_misses_whose_score_rose", "oracle_rescued_drop_only_no_rebuild", "leaky_upper_bound_rescued",
                   "leaky_upper_bound_rescued_not_at_place_1_in_frozen_t1a")} for mode in ("twins", "noref")}
    np_tot = {mode: {k: int(sum(out["datasets"][ds][mode][k] for ds in DATASETS if ds != "gnps_timstof_stress")) for k in tot[mode]} for mode in ("twins", "noref")}
    out["total_dev_0_4"] = tot
    out["total_np_0_4"] = np_tot
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"total_dev_0_4": tot, "total_np_0_4": np_tot}, indent=1))


if __name__ == "__main__":
    main()
