"""Lossless `ranker_ens4` scores of generated structures, on the scale of the query's known rows.

  * Cosines: production's `contrastive.cosines_of_several` (the 4 checkpoints of the profile's weight set, its adduct
    weights, pooling and instrument override from `colab_batch_score.resolve_stack_assets`), fp16 structure embeddings
    as stored by production. No quantization.
  * Scale: production's `virtual_np_stage._map_virtual_ranker_zscore`, which maps the 4 raw cosines of a generated
    structure onto the molecule's known `cos_ens4_zscore_mean` scale (per-checkpoint z by the known rows' statistics).
    This is exactly how the one-hop Reach rows get their `ranker_z`, so a seed-edit row and a Reach row of the same
    molecule share one scale.

The statistics depend on the query's known rows only (not on the evaluation condition and not on the generated pool),
so a structure gets the same `ranker_z` in every condition of a molecule.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PROFILE = "w15_0492_anacross"
CKPT_TAGS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")  # the cube's column names, in profile order


def resolve(profile: str = PROFILE) -> dict[str, Any]:
    """The profile's ens4 assets (files, adduct weights, pooling, instrument override, combine mode)."""
    from pipeline.isomer_rank import colab_batch_score as CBS
    assets = CBS.resolve_stack_assets(profile, ("ens4",))
    e = dict(assets["ens4"])
    names = [Path(f).name for f in e["files"]]
    if names != ["ranker_v2_v2_A_best_ema.pt", "ranker_v2_v2_B_best_ema.pt", "sim67.pt", "final30B.pt"]:
        raise ValueError(f"unexpected ens4 checkpoints for {profile!r}: {names}")
    return e


class Ens4:
    """Holds the 4 rankers. `cosines` scores (molecule, SMILES) rows against `spectra` (`stage.read_spectra(...,
    ranker_columns=True)` of the molecules, mol index = position in that call's molecule list)."""

    def __init__(self, profile: str = PROFILE, threads: int = 1, device: str = "cpu", log=print):
        from pipeline.isomer_rank import contrastive
        self.cfg = resolve(profile)
        self.rankers = [contrastive.Ranker(f, threads=threads, log=log, device=device) for f in self.cfg["files"]]
        self.log = log

    def cosines(self, mol: np.ndarray, smiles: Sequence[str], spectra: dict, n_molecules: int,
                processes: int = 3) -> np.ndarray:
        """(4, n) float64 raw cosines, one row per checkpoint (CKPT_TAGS order); NaN where production gives NaN."""
        from pipeline.isomer_rank import contrastive
        smiles = list(smiles)
        if not smiles:
            return np.zeros((len(self.rankers), 0))
        uniq = np.asarray(sorted(set(smiles)), dtype=object)
        code = {s: i for i, s in enumerate(uniq.tolist())}
        key_codes = np.fromiter((code[s] for s in smiles), dtype=np.int64, count=len(smiles))
        res = contrastive.cosines_of_several(
            self.rankers, np.asarray(mol, np.int64), key_codes, lambda c: uniq[c].tolist(), spectra, n_molecules,
            weights=self.cfg["adduct_weights"], processes=processes, pooling=self.cfg["pooling"],
            strip_stereo=False, instrument_override=self.cfg["instrument_override"],
            lse_tau=self.cfg.get("lse_tau"), log=lambda *_: None)
        # seconds summed over the 4 checkpoints: waiting for fingerprints (CPU workers), embedding structures (the part
        # a GPU takes over), and the cosines with the query spectra
        self.last_timing = {k: float(sum(r["timing_s"].get(k, 0.0) for r in res)) for k in
                            ("embed_spectra", "embed_structures", "cosines")}
        self.last_timing["fingerprints_wait"] = float(res[0]["timing_s"].get("fingerprints_wait", 0.0))
        return np.stack([np.asarray(r["cosine"], np.float64) for r in res], axis=0)


def ranker_z(cos_parts: np.ndarray, vmol: np.ndarray, rk_stats: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Production's mapping of raw 4-checkpoint cosines onto each molecule's known zscore_mean scale."""
    from pipeline.isomer_rank import virtual_np_stage as VNS
    return VNS._map_virtual_ranker_zscore([cos_parts[k] for k in range(cos_parts.shape[0])], np.asarray(vmol, np.int64),
                                          rk_stats)


def known_rk_stats(known_cos_parts: np.ndarray) -> dict[str, Any]:
    """One molecule's reference statistics from its known rows' raw cosines ((4, n_known)), as
    `virtual_np_stage.compute_wave_d_s4_known_for_dataset` computes them (for live use without the dev cube)."""
    stacked = np.asarray(known_cos_parts, np.float64)
    am = stacked.mean(axis=0)
    fin = np.isfinite(am)
    if fin.sum() < 2:
        return {"b_mean": 0.0, "b_std": 0.0, "k_means": [0.0] * len(stacked), "k_stds": [0.0] * len(stacked),
                "z_mean": 0.0, "z_std": 0.0}
    k_means = [float(np.mean(stacked[k][fin])) for k in range(len(stacked))]
    k_stds = [float(np.std(stacked[k][fin], ddof=1)) for k in range(len(stacked))]
    z = np.zeros(int(fin.sum()))
    n_act = 0
    for k in range(len(stacked)):
        if k_stds[k] > 1e-12:
            z += (stacked[k][fin] - k_means[k]) / k_stds[k]
            n_act += 1
    z = z / max(1, n_act)
    return {"b_mean": float(np.mean(am[fin])), "b_std": float(np.std(am[fin], ddof=1)), "k_means": k_means,
            "k_stds": k_stds, "z_mean": float(np.mean(z)), "z_std": float(np.std(z, ddof=1))}
