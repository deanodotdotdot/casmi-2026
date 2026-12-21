"""Train the FLARE-Cross-Stoich head on frozen FLARE v2 + GLACIER v2, and score the dev04 evaluation pack.

Training (`--pack DIR --out DIR`):
  * One epoch = every eligible training molecule of the pack in a seeded random order: each simulated molecule once
    (one of its three collision energies, uniformly), each real molecule `--real-repeats` times (`--real-cho-repeats`
    for CHO molecules), a real spectrum drawn with probability proportional to the pack's `sample_weight` (timsTOF,
    negative mode and CHO weigh more). Eligible: at least one same-formula isomer with another 14-character block.
  * Each sample is one spectrum and up to `--k-cands` candidates: the answer and same-formula isomers from the pack's
    pools (never one sharing the answer's 14-character block). Candidates of other formulas are never mixed in: the
    head's stoichiometry tokens assume the candidate's formula.
  * Loss: InfoNCE on `score = anchor + w * centred(c)` with FLARE v2's own trained logit scale (99.994, a fixed
    constant here) + `--aux-weight` x InfoNCE on the head score `c` alone (gives every head table a gradient from
    step 1, while w = 0).
  * Unknown dropout on the head's context: the adduct id -> unknown with probability `--p-unknown-adduct`, the
    instrument id and the energy vector likewise. The anchor always reads the true context (FLARE v2 is frozen).
  * AdamW on the head alone, warm-up then cosine decay, gradient clipping, EMA of the head (`--ema-decay`).
  * Validation on the pack's disjoint panel (each real validation molecule: one spectrum, the answer and up to 31
    same-formula decoys): MRR for the anchor, the head alone and the final score, overall and by slice.
  * Resumable segments: `--max-segment-seconds` stops cleanly (state in `train_state.pt`, `status.json`), `--resume`
    continues. `--resume` refuses to run without `train_state.pt` and `head_init.pt`, and a run without `--resume`
    refuses an output directory that already holds either: a resume can never restart from step 0 unnoticed.
    Outputs: `flare_cross_stoich_best_ema.pt` (+ `.record.json`), `flare_cross_stoich_last_ema.pt`,
    `train_log.jsonl`, `status.json`.
  * The `.record.json` holds the model-health audit: per-module relative L2 movement of the head (EMA and raw);
    the movement of every conditioning table and unknown row from its initial value against a threshold
    (`table_movement`); frozen-backbone SHA-256 digests before and after (equal = moved by exactly 0); the learnable
    gate `w` (a final w <= 0 fails the run); the gradient norms each table received on the first step; and, at the
    end of training, a validation-panel ablation (the head without its stoichiometry tokens, without its atom and
    bond classes). It also carries the pack's evaluation scope: the model may be read only on the dev04 cube's
    molecules, never on a whole development dataset (`evaluation_scope`).
  * On a GPU the first batch of every segment also computes the anchor in float32 (TF32 off) and fails the segment
    when the bfloat16 anchor of training differs from it by more than `--max-bf16-anchor-gap`.

Scoring (`--score-dev04 PACK --ckpt CKPT --out DIR`): every shortlisted row of the four development datasets, with
FLARE's production featurization and pooling (fp32, TF32 off; used spectra; `formate_equal` adduct weights;
`contrastive.weighted_mean`). Writes `dev04_fcs_scores.parquet` with `fcs_anchor` (FLARE v2 recomputed: must equal
the cube's `flare_v2_score_fe`), `fcs_cross`, `fcs_cross_centered`, `fcs_delta` and `fcs_score = anchor + delta`.
`--head-strip-stereo` scores with the head reading stereo-free molecules (the anchor unchanged) and writes
`dev04_fcs_scores_head_nostereo.parquet` instead: the check that the head's gain does not come from stereo marks.

Never reads a CASMI file: the dev04 pack holds the four development datasets only, and this script refuses a dataset
name containing "casmi".
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve()
for _cand in (_HERE.parents[3] if len(_HERE.parents) > 3 else None, Path(os.environ.get("FCS_CODE_ROOT", "")) or None):
    if _cand is not None and (_cand / "pipeline").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import ENERGY_BIN_EV, N_ENERGY_BINS, UNKNOWN_ID  # noqa: E402
from pipeline.isomer_rank.flare_cross_stoich import (  # noqa: E402
    ARCH_NAME,
    EVALUATION_SCOPE,
    HEAD_ABLATIONS,
    STOICH_CAT_NAMES,
    UNKNOWN_ADDUCT_ID,
    UNKNOWN_INSTRUMENT_ID,
    FlareCrossStoichModel,
    ablated,
    align_atom_states,
    collate_cross_graphs,
    collate_head_nostereo,
    collate_spectrum_items,
    conditioning_norms,
    copy_state,
    featurize_cross_graph,
    featurize_many,
    featurize_many_head_nostereo,
    frozen_digest,
    movement_report,
    scalar_headroom,
    sha256_file,
    spectrum_item,
    table_movement,
    validate_cross_graph_batch,
)
from pipeline.formula.rules import unpack_keys  # noqa: E402
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer  # noqa: E402

BEST_NAME = "flare_cross_stoich_best_ema.pt"
LAST_NAME = "flare_cross_stoich_last_ema.pt"
STATE_NAME = "train_state.pt"
SCORES_NAME = "dev04_fcs_scores.parquet"
SCORES_NAME_NOSTEREO = "dev04_fcs_scores_head_nostereo.parquet"
ENERGY_UNKNOWN = int(UNKNOWN_ID["energy"])
FLARE_V2_TRAINED_LOGIT_SCALE = 99.99443054199219  # FLARE v2's scorer.scale (frozen; not learnable here)
DEV04_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
# The anchor of training (bfloat16 autocast) against the float32 anchor of scoring, on the first batch of a GPU segment.
# Measured with CPU bfloat16 autocast on 8 real training batches of the pack (1,969 pairs, 128 spectra, real FLARE v2;
# `bf16_anchor_gap.py` -> `bf16_anchor_gap.json`): largest gap 0.0024, mean 0.00033, the same top-1 candidate in every
# spectrum; the median gap between the top two candidates is 0.003-0.038. The bounds are about 4x (largest) and 6x
# (mean) those values.
DEFAULT_MAX_BF16_ANCHOR_GAP = 0.01
DEFAULT_MAX_BF16_ANCHOR_MEAN_GAP = 0.002
# The launcher runs each segment under a `timeout` at least 300 s after --max-segment-seconds. The closing work of a
# finished run (validation, checkpoints, the panel ablation) may use FINAL_WORK_GRACE_SECONDS of it; the last 60 s are
# kept for the records, `train_state.pt` and `status.json`.
FINAL_WORK_GRACE_SECONDS = 240


class ResumeError(RuntimeError):
    """A resume that cannot continue from the saved state (it would restart from step 0)."""


def final_ablation_fits(val_seconds: float, max_segment_seconds: float, elapsed_seconds: float) -> tuple[bool, float, float]:
    """(run it, seconds it needs, seconds left): the closing panel ablation reads the panel six times (three with the
    last weights, three with the best), each about as long as the closing validation took, plus 30 s of loading and
    records. Without a segment limit it always runs."""
    need = 6.0 * float(val_seconds) + 30.0
    if not max_segment_seconds:
        return True, need, float("inf")
    left = float(max_segment_seconds) + FINAL_WORK_GRACE_SECONDS - float(elapsed_seconds)
    return need <= left, need, left


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _p14_hash(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(str(key)[:14].encode(), digest_size=8).digest(), "little", signed=True)


def energies_from_bits(bits: int) -> list[float] | None:
    """The bin centres of a packed energy multi-hot (None for the unknown bit alone): `energy_multihot` of the
    result gives back the same bits."""
    out = [(i + 0.5) * ENERGY_BIN_EV for i in range(N_ENERGY_BINS) if (int(bits) >> i) & 1]
    return out or None


def _worker_init(_wid: int) -> None:
    """Initializer of the forked DataLoader workers: one thread for BLAS, OpenMP and PyTorch (pipeline/threading_guard).

    Numba is left alone on purpose. `numba.set_num_threads` launches Numba's thread pool, and in a child forked from a
    parent that has run PyTorch's OpenMP kernels that launch deadlocks: the CPU smoke run of 2 December 2026 hung
    with both workers in a futex wait (32 threads each) inside the first torch reduction. The Numba kernels used here
    (`graph_data`, `subformula`) are serial (no `parallel=True`), so Numba's thread count has no effect on them.
    `test_forked_dataloader_workers_after_parent_forward` guards this."""
    configure_worker_threads(1, set_env=True, set_torch=True, set_numba=False)
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------------------------------------- the pack


class _Coded:
    """A column of strings stored as int32 codes into a small vocabulary. Indexing returns the string. Numpy arrays of
    Python string objects would be copied page by page into every forked DataLoader worker as their reference counts
    change; codes stay shared."""

    def __init__(self, values) -> None:
        codes, uniq = pd.factorize(pd.Series(values).astype(str), sort=True)
        self.codes = codes.astype(np.int32)
        self.vocab = [str(x) for x in uniq]

    def __getitem__(self, i: int) -> str:
        return self.vocab[int(self.codes[int(i)])]

    def __len__(self) -> int:
        return len(self.codes)

    def equals(self, value: str) -> np.ndarray:
        return self.codes == (self.vocab.index(value) if value in self.vocab else -1)


class PackData:
    """The training pack, read once in the parent (DataLoader workers share it by fork)."""

    def __init__(self, pack: Path):
        self.pack = Path(pack)
        mols = pq.read_table(self.pack / "molecules.parquet", columns=[
            "mol_id", "molecule_key", "formula", "formula_key", "el_class", "split", "is_simulated", "struct_id",
        ]).to_pandas()
        if not np.array_equal(mols["mol_id"].to_numpy(), np.arange(len(mols))):
            raise ValueError("molecules.parquet: mol_id must be 0..n-1 in order")
        self.n_mols = len(mols)
        self.mol_formula = _Coded(mols["formula"])
        self.mol_fk = mols["formula_key"].to_numpy(dtype=np.uint64)
        self.mol_struct = mols["struct_id"].to_numpy(dtype=np.int64)
        self.mol_train = (mols["split"].astype(str) == "train").to_numpy()
        self.mol_sim = mols["is_simulated"].to_numpy(dtype=bool)
        self.mol_cho = (mols["el_class"].astype(str) == "CHO").to_numpy()
        self.mol_p14 = np.array([_p14_hash(k) for k in mols["molecule_key"].astype(str)], dtype=np.int64)

        spec = pq.read_table(self.pack / "spectra_meta.parquet").to_pandas()
        if not np.array_equal(spec["spec_id"].to_numpy(), np.arange(len(spec))):
            raise ValueError("spectra_meta.parquet: spec_id must be 0..n-1 in order")
        self.spec_mol = spec["mol_id"].to_numpy(dtype=np.int64)
        self.spec_off = spec["off"].to_numpy(dtype=np.int64)
        self.spec_n = spec["n_peaks"].to_numpy(dtype=np.int64)
        self.spec_prec = spec["precursor_mz"].to_numpy(dtype=np.float64)
        self.spec_adduct = _Coded(spec["adduct"])
        self.spec_inst = _Coded(spec["instrument"])
        self.spec_ebits = spec["energy_bits"].to_numpy(dtype=np.int64)
        self.spec_w = spec["sample_weight"].to_numpy(dtype=np.float64)
        self.spec_neg = spec["is_negative"].to_numpy(dtype=bool)
        self.spec_tims = spec["is_real_timstof"].to_numpy(dtype=bool)
        order = np.argsort(self.spec_mol, kind="stable")
        self.mol_spec_rows = order
        self.mol_spec_ptr = np.zeros(self.n_mols + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.spec_mol, minlength=self.n_mols), out=self.mol_spec_ptr[1:])
        self.mz = np.load(self.pack / "peaks_mz.npy", mmap_mode="r")
        self.it = np.load(self.pack / "peaks_int.npy", mmap_mode="r")

        st = pq.read_table(self.pack / "structures.parquet", columns=["struct_id", "molecule_key", "smiles"])
        if not np.array_equal(st.column("struct_id").to_numpy(), np.arange(st.num_rows)):
            raise ValueError("structures.parquet: struct_id must be 0..n-1 in order")
        self.struct_smiles = st.column("smiles").combine_chunks()
        self.struct_p14 = np.array([_p14_hash(k) for k in st.column("molecule_key").to_pylist()], dtype=np.int64)

        pools = pq.read_table(self.pack / "isomer_pools.parquet").to_pandas().sort_values("formula_key", kind="stable")
        self.pool_fk = pools["formula_key"].to_numpy(dtype=np.uint64)
        tr = [np.asarray(x, dtype=np.int64) for x in pools["train_struct_ids"]]
        self.pool_ptr = np.zeros(len(tr) + 1, dtype=np.int64)
        np.cumsum([len(x) for x in tr], out=self.pool_ptr[1:])
        self.pool_ids = np.concatenate(tr) if tr else np.zeros(0, dtype=np.int64)
        pi = np.searchsorted(self.pool_fk, self.mol_fk)
        found = (pi < len(self.pool_fk)) & (self.pool_fk[np.minimum(pi, max(len(self.pool_fk) - 1, 0))] == self.mol_fk)
        self.mol_pool = np.where(found, pi, -1).astype(np.int64)

        n_neg = np.zeros(self.n_mols, dtype=np.int64)
        for m in np.flatnonzero(self.mol_train & (self.mol_pool >= 0)):
            p = self.mol_pool[m]
            ids = self.pool_ids[self.pool_ptr[p]:self.pool_ptr[p + 1]]
            n_neg[m] = int((self.struct_p14[ids] != self.mol_p14[m]).sum())
        has_spec = np.diff(self.mol_spec_ptr) > 0
        self.mol_n_neg = n_neg
        self.eligible = self.mol_train & (n_neg >= 1) & has_spec

        vp = pq.read_table(self.pack / "val_panel.parquet").to_pandas()
        self.val_panel = vp
        audit_p = self.pack / "leakage_audit.json"
        self.audit = json.loads(audit_p.read_text()) if audit_p.is_file() else {}

    def counts(self) -> dict[str, int]:
        e = self.eligible
        return {
            "molecules": int(self.n_mols),
            "train_molecules": int(self.mol_train.sum()),
            "eligible_train_molecules": int(e.sum()),
            "eligible_sim": int((e & self.mol_sim).sum()),
            "eligible_real": int((e & ~self.mol_sim).sum()),
            "eligible_cho": int((e & self.mol_cho).sum()),
            "spectra": int(len(self.spec_mol)),
            "structures": int(len(self.struct_p14)),
            "pools": int(len(self.pool_fk)),
            "val_panel": int(len(self.val_panel)),
        }

    def epoch_samples(self, epoch: int, seed: int, real_repeats: int, real_cho_repeats: int) -> np.ndarray:
        elig = np.flatnonzero(self.eligible)
        reps = np.where(self.mol_sim[elig], 1, np.where(self.mol_cho[elig], int(real_cho_repeats), int(real_repeats)))
        samples = np.repeat(elig, reps)
        np.random.default_rng([int(seed), 7919, int(epoch)]).shuffle(samples)
        return samples

    def spectrum_of(self, spec_row: int) -> tuple[np.ndarray, np.ndarray]:
        a = int(self.spec_off[spec_row])
        b = a + int(self.spec_n[spec_row])
        return np.asarray(self.mz[a:b], dtype=np.float64), np.asarray(self.it[a:b], dtype=np.float64)

    def pick_spectrum(self, mol: int, rng: np.random.Generator) -> int:
        rows = self.mol_spec_rows[self.mol_spec_ptr[mol]:self.mol_spec_ptr[mol + 1]]
        if len(rows) == 1:
            return int(rows[0])
        if self.mol_sim[mol]:
            return int(rows[rng.integers(len(rows))])
        w = self.spec_w[rows]
        return int(rows[rng.choice(len(rows), p=w / w.sum())])

    def negatives_of(self, mol: int, k: int, rng: np.random.Generator) -> np.ndarray:
        p = self.mol_pool[mol]
        if p < 0 or k <= 0:
            return np.zeros(0, dtype=np.int64)
        ids = self.pool_ids[self.pool_ptr[p]:self.pool_ptr[p + 1]]
        ids = ids[self.struct_p14[ids] != self.mol_p14[mol]]
        if len(ids) > k:
            ids = ids[np.sort(rng.choice(len(ids), size=k, replace=False))]
        return ids

    def smiles(self, struct_id: int) -> str:
        return str(self.struct_smiles[int(struct_id)].as_py())


class BatchBuilder(torch.utils.data.Dataset):
    """`dataset[(epoch, batch_no)]` -> one collated training batch (built inside a DataLoader worker)."""

    def __init__(self, data: PackData, samples_by_epoch: dict[int, np.ndarray], args: dict[str, Any]):
        self.data = data
        self.samples_by_epoch = samples_by_epoch
        self.batch_size = int(args["batch_size"])
        self.k_cands = int(args["k_cands"])
        self.seed = int(args["seed"])
        self.p_unk = (float(args["p_unknown_adduct"]), float(args["p_unknown_instrument"]), float(args["p_unknown_energy"]))
        self.cache: collections.OrderedDict[int, dict[str, Any] | None] = collections.OrderedDict()
        self.cache_max = int(args.get("graph_cache", 20000))

    def __len__(self) -> int:  # not used by the sampler
        return 0

    def graph(self, sid: int) -> dict[str, Any] | None:
        if sid in self.cache:
            self.cache.move_to_end(sid)
            return self.cache[sid]
        g = featurize_cross_graph(self.data.smiles(sid))
        self.cache[sid] = g
        if len(self.cache) > self.cache_max:
            self.cache.popitem(last=False)
        return g

    def __getitem__(self, key: tuple[int, int]) -> dict[str, Any]:
        epoch, b = int(key[0]), int(key[1])
        samples = self.samples_by_epoch[epoch]
        mols = samples[b * self.batch_size:(b + 1) * self.batch_size]
        rng = np.random.default_rng([self.seed, 104729, epoch, b])
        return build_training_batch(self.data, mols, rng, self.k_cands, self.p_unk, self.graph)


def build_training_batch(data: PackData, mols: np.ndarray, rng: np.random.Generator, k_cands: int,
                         p_unk: tuple[float, float, float], graph_fn) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    pair_item: list[int] = []
    pair_slot: list[int] = []
    pair_sid: list[int] = []
    n_failed = 0
    frac_matched: list[float] = []
    is_sim: list[bool] = []
    for m in mols.tolist():
        srow = data.pick_spectrum(m, rng)
        mz, it = data.spectrum_of(srow)
        pos = int(data.mol_struct[m])
        g_pos = graph_fn(pos)
        if g_pos is None:
            n_failed += 1
            continue
        negs = [int(x) for x in data.negatives_of(m, k_cands - 1, rng) if graph_fn(int(x)) is not None]
        if not negs:
            n_failed += 1
            continue
        item = spectrum_item(mz, it, float(data.spec_prec[srow]), str(data.spec_adduct[srow]), str(data.spec_inst[srow]),
                             energies_from_bits(int(data.spec_ebits[srow])), str(data.mol_formula[m]))
        i = len(items)
        items.append(item)
        frac_matched.append(float(item["stoich_stats"]["frac_matched"]))
        is_sim.append(bool(data.mol_sim[m]))
        for slot, sid in enumerate([pos] + negs):
            pair_item.append(i)
            pair_slot.append(slot)
            pair_sid.append(sid)
    if not items:
        raise RuntimeError("an empty training batch (every sample failed featurization)")
    uniq = sorted(set(pair_sid))
    loc = {s: j for j, s in enumerate(uniq)}
    gb = collate_cross_graphs([graph_fn(s) for s in uniq])
    validate_cross_graph_batch(gb)
    it_t = collate_spectrum_items(items)
    n = len(items)
    head_adduct = it_t["adduct"].clone()
    head_inst = it_t["instrument"].clone()
    head_energy = it_t["energy"].clone()
    drop_a = torch.from_numpy(rng.random(n) < p_unk[0])
    drop_i = torch.from_numpy(rng.random(n) < p_unk[1])
    drop_e = torch.from_numpy(rng.random(n) < p_unk[2])
    head_adduct[drop_a] = UNKNOWN_ADDUCT_ID
    head_inst[drop_i] = UNKNOWN_INSTRUMENT_ID
    unk_e = torch.zeros(head_energy.shape[1], dtype=head_energy.dtype)
    unk_e[ENERGY_UNKNOWN] = 1
    head_energy[drop_e] = unk_e
    return {
        "items": it_t,
        "head": {"adduct": head_adduct, "instrument": head_inst, "energy": head_energy},
        "graphs": gb,
        "pair_item": torch.tensor(pair_item, dtype=torch.long),
        "pair_slot": torch.tensor(pair_slot, dtype=torch.long),
        "pair_mol": torch.tensor([loc[s] for s in pair_sid], dtype=torch.long),
        "stats": {
            "n_items": n, "n_pairs": len(pair_item), "n_failed": n_failed,
            "n_unknown_adduct": int(drop_a.sum()), "n_unknown_instrument": int(drop_i.sum()), "n_unknown_energy": int(drop_e.sum()),
            "true_unknown_adduct": int((it_t["adduct"] == UNKNOWN_ADDUCT_ID).sum()),
            "frac_matched_mean": float(np.mean(frac_matched)), "n_sim": int(sum(is_sim)),
        },
    }


def _to(d: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


# --------------------------------------------------------------------------------------------- losses


def ranking_losses(out: dict[str, torch.Tensor], pair_item: torch.Tensor, pair_slot: torch.Tensor, n_items: int,
                   logit_scale: float) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """InfoNCE (answer in slot 0) on the final score (x logit_scale) and on the head score alone."""
    k_max = int(pair_slot.max().item()) + 1
    dev = pair_item.device
    neg_inf = torch.finfo(torch.float32).min
    main = torch.full((n_items, k_max), neg_inf, device=dev)
    aux = torch.full((n_items, k_max), neg_inf, device=dev)
    main[pair_item, pair_slot] = float(logit_scale) * out["score"].float()
    aux[pair_item, pair_slot] = out["cross"].float()
    present = torch.zeros((n_items, k_max), dtype=torch.bool, device=dev)
    present[pair_item, pair_slot] = True
    rows = present[:, 0] & (present.sum(dim=1) >= 2)
    tgt = torch.zeros(int(rows.sum()), dtype=torch.long, device=dev)
    l_main = F.cross_entropy(main[rows], tgt)
    l_aux = F.cross_entropy(aux[rows], tgt)
    with torch.no_grad():
        anc = torch.full((n_items, k_max), neg_inf, device=dev)
        anc[pair_item, pair_slot] = out["anchor"].float()
        stats = {
            "top1_final": float((main[rows].argmax(dim=1) == 0).float().mean()),
            "top1_anchor": float((anc[rows].argmax(dim=1) == 0).float().mean()),
            "top1_cross": float((aux[rows].argmax(dim=1) == 0).float().mean()),
        }
    return l_main, l_aux, stats


# --------------------------------------------------------------------------------------------- validation panel


def _rank_of_answer(scores: np.ndarray) -> float:
    """1 + candidates scoring above the answer + candidates tied with it (pessimistic)."""
    s0 = scores[0]
    return float(1 + int((scores[1:] > s0).sum()) + int((scores[1:] == s0).sum()))


class ValPanel:
    def __init__(self, data: PackData, max_rows: int, processes: int, cands_per_row: int = 32):
        vp = data.val_panel
        if max_rows and len(vp) > max_rows:
            vp = vp.iloc[:max_rows]
        self.rows = vp.reset_index(drop=True)
        sids = sorted({int(s) for _, r in self.rows.iterrows() for s in [r["pos_struct_id"], *list(r["neg_struct_ids"])[:cands_per_row - 1]]})
        smis = [data.smiles(s) for s in sids]
        graphs = _featurize_parallel(smis, processes)
        self.graph = dict(zip(sids, graphs))
        self.items: list[dict[str, Any] | None] = []
        self.cands: list[list[int]] = []
        for _, r in self.rows.iterrows():
            srow = int(r["spec_id"])
            m = int(r["mol_id"])
            mz, it = data.spectrum_of(srow)
            cands = [int(r["pos_struct_id"])] + [int(x) for x in list(r["neg_struct_ids"])[:cands_per_row - 1]]
            cands = [c for c in cands if self.graph.get(c) is not None]
            if not cands or cands[0] != int(r["pos_struct_id"]) or len(cands) < 2:
                self.items.append(None)
                self.cands.append([])
                continue
            self.items.append(spectrum_item(mz, it, float(data.spec_prec[srow]), str(data.spec_adduct[srow]),
                                            str(data.spec_inst[srow]), energies_from_bits(int(data.spec_ebits[srow])),
                                            str(data.mol_formula[m])))
            self.cands.append(cands)
        self.slices = {
            "all": np.ones(len(self.rows), dtype=bool),
            "cho": (self.rows["el_class"].astype(str) == "CHO").to_numpy(),
            "chno": (self.rows["el_class"].astype(str) == "CHNO").to_numpy(),
            "negative": self.rows["is_negative"].to_numpy(dtype=bool),
            "real_timstof": self.rows["is_real_timstof"].to_numpy(dtype=bool),
        }

    def ablation(self, model: FlareCrossStoichModel, device: torch.device, batch_spectra: int, autocast: bool) -> dict[str, Any]:
        """The panel with the full head, without its stoichiometry tokens, and without its atom and bond classes: the
        MRR of the final score in each case and the change from the full head (model-health gate: a table that
        moved but carries no information shows a change of about 0)."""
        out: dict[str, Any] = {"full": self.evaluate(model, device, batch_spectra, autocast)}
        for name in HEAD_ABLATIONS:
            with ablated(model.head, name):
                out[f"without_{name}"] = self.evaluate(model, device, batch_spectra, autocast)
        for name in HEAD_ABLATIONS:
            r = out[f"without_{name}"]
            out[f"change_without_{name}"] = {sl: {"mrr_final": r[sl]["mrr_final"] - out["full"][sl]["mrr_final"],
                                                  "mrr_cross": r[sl]["mrr_cross"] - out["full"][sl]["mrr_cross"]}
                                             for sl in r}
        return out

    @torch.no_grad()
    def evaluate(self, model: FlareCrossStoichModel, device: torch.device, batch_spectra: int, autocast: bool) -> dict[str, Any]:
        was_training = model.training
        model.eval()
        ranks = {k: np.full(len(self.rows), np.nan) for k in ("anchor", "cross", "final")}
        idx = [i for i, x in enumerate(self.items) if x is not None]
        for b0 in range(0, len(idx), batch_spectra):
            bi = idx[b0:b0 + batch_spectra]
            items = collate_spectrum_items([self.items[i] for i in bi])
            sids = sorted({c for i in bi for c in self.cands[i]})
            loc = {s: j for j, s in enumerate(sids)}
            gb = collate_cross_graphs([self.graph[s] for s in sids])
            validate_cross_graph_batch(gb)
            pi, pm = [], []
            for j, i in enumerate(bi):
                for c in self.cands[i]:
                    pi.append(j)
                    pm.append(loc[c])
            items_d = _to(items, device)
            gb_d = _to(gb, device)
            so = model.encode_items(items_d, autocast=autocast)
            mo = model.encode_mols(gb_d, autocast=autocast)
            pit = torch.tensor(pi, dtype=torch.long, device=device)
            out = model.score_pairs(items_d, so, gb_d, mo, pit, torch.tensor(pm, dtype=torch.long, device=device), pit, autocast=autocast)
            arr = {k: out[v].float().cpu().numpy() for k, v in (("anchor", "anchor"), ("cross", "cross"), ("final", "score"))}
            pos = 0
            for j, i in enumerate(bi):
                n = len(self.cands[i])
                for k in ranks:
                    ranks[k][i] = _rank_of_answer(arr[k][pos:pos + n])
                pos += n
        res: dict[str, Any] = {}
        for sl, mask in self.slices.items():
            ok = mask & np.isfinite(ranks["anchor"])
            res[sl] = {"n": int(ok.sum())}
            for k, r in ranks.items():
                rr = r[ok]
                res[sl][f"mrr_{k}"] = float(np.mean(1.0 / rr)) if len(rr) else float("nan")
                res[sl][f"top1_{k}"] = float(np.mean(rr == 1)) if len(rr) else float("nan")
        model.train(was_training)
        return res


def _featurize_parallel(smiles: list[str], processes: int) -> list[dict[str, Any] | None]:
    if processes <= 1 or len(smiles) < 2000:
        return featurize_many(smiles)
    chunk = max(500, (len(smiles) + processes * 4 - 1) // (processes * 4))
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with get_context("spawn").Pool(processes, initializer=mp_worker_initializer) as pool:
        out = pool.map(featurize_many, parts, chunksize=1)
    return [g for part in out for g in part]


# --------------------------------------------------------------------------------------------- health record


def health_record(model: FlareCrossStoichModel, init_state: dict[str, torch.Tensor], raw_state: dict[str, torch.Tensor],
                  digests_before: dict[str, str], first_grads: dict[str, float], grad_seen: dict[str, int],
                  min_rel_l2: float) -> dict[str, Any]:
    """The model-health audit of the head now in `model` (the EMA weights when called from `write_record`).

    Failures: a module group that starts at random values and moves less than `min_rel_l2`; a conditioning table or
    unknown row below its `table_movement` threshold (a zero-initialised table is judged by its RMS against 1% of
    the standard-init RMS of the same layer, not by "moved at all"); a frozen backbone that changed or holds
    trainable parameters; a table that never received a gradient; a final gate w <= 0 (the head would then be off
    or reverse its own ranking)."""
    ema_state = model.head_state()
    mv_ema = movement_report(init_state, ema_state)
    mv_raw = movement_report(init_state, raw_state)
    tables = table_movement(init_state, ema_state, float(min_rel_l2))
    digests_after = {"flare_v2": frozen_digest(model.backbones.flare), "glacier_v2": frozen_digest(model.backbones.glacier_mol)}
    frozen = {name: {"digest_before": digests_before[name], "digest_after": digests_after[name],
                     "rel_l2": 0.0 if digests_before[name] == digests_after[name] else None,
                     "requires_grad_params": int(sum(p.requires_grad for p in (model.backbones.flare if name == "flare_v2" else model.backbones.glacier_mol).parameters()))}
              for name in digests_after}
    cond = conditioning_norms(model.head)
    scal = scalar_headroom(model)
    zero_init_groups = {"stoich_tokens", "structure_classes", "delta_gate"}
    failures: list[str] = []
    for g, v in mv_ema.items():
        if g == "head_total" or g in zero_init_groups:
            continue  # zero-initialised groups: judged table by table below; delta_gate: by its sign below
        if v["rel_l2"] is None or v["rel_l2"] < min_rel_l2:
            failures.append(f"group {g} moved rel_l2={v['rel_l2']} < {min_rel_l2}")
    for name, v in tables["tables"].items():
        if not v["passed"]:
            failures.append(f"table {name}: {v['metric']} {v['value']} < threshold {v['threshold']}")
    for name, v in tables["unknown_rows"].items():
        if not v["passed"]:
            failures.append(f"{name}: rel_l2 {v['value']} < threshold {v['threshold']}")
    w_final = float(model.head.delta_gate.detach().item())
    if not w_final > 0.0:
        failures.append(f"final gate w = {w_final:.6g} <= 0: the head is off or reverses its own ranking")
    if (mv_ema["head_total"]["rel_l2"] or 0.0) < min_rel_l2:
        failures.append("head_total moved less than the threshold")
    for name, f in frozen.items():
        if f["rel_l2"] != 0.0:
            failures.append(f"frozen {name} changed")
        if f["requires_grad_params"] != 0:
            failures.append(f"frozen {name} has trainable parameters")
    for name, v in cond.items():
        if isinstance(v, dict) and not v["norm"] > 0.0:
            failures.append(f"conditioning table {name} has zero norm")
    for name in first_grads:
        if name not in grad_seen:
            failures.append(f"no gradient ever reached {name}")
    for name, v in scal["learnable"].items():
        if v["within_5pct_of_bound"]:
            failures.append(f"scalar {name} within 5% of a bound")
    return {
        "movement_ema": mv_ema,
        "movement_raw": mv_raw,
        "frozen": frozen,
        "scalars": scal,
        "gate_w": {"value": w_final, "rule": "w > 0", "passed": w_final > 0.0},
        "table_movement": tables,
        "conditioning_norms": cond,
        "first_step_grad_norms": first_grads,
        "grad_first_seen_step": grad_seen,
        "min_rel_l2": float(min_rel_l2),
        "failures": failures,
        "passed": not failures,
    }


def first_step_grad_norms(model: FlareCrossStoichModel) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, w in model.head.conditioning_tables().items():
        out[name] = float(w.grad.detach().float().norm()) if w.grad is not None else 0.0
    w = model.head.adduct_emb.weight
    out["adduct_unknown_row"] = float(w.grad[UNKNOWN_ADDUCT_ID].float().norm()) if w.grad is not None else 0.0
    w = model.head.instrument_emb.weight
    out["instrument_unknown_row"] = float(w.grad[UNKNOWN_INSTRUMENT_ID].float().norm()) if w.grad is not None else 0.0
    w = model.head.energy_in.weight
    out["energy_unknown_column"] = float(w.grad[:, ENERGY_UNKNOWN].float().norm()) if w.grad is not None else 0.0
    out["delta_gate"] = float(model.head.delta_gate.grad.abs()) if model.head.delta_gate.grad is not None else 0.0
    return out


def anchor_gap_check(anchor_bf16: torch.Tensor, anchor_fp32: torch.Tensor, pair_item: torch.Tensor,
                     pair_slot: torch.Tensor, n_items: int, bound: float,
                     mean_bound: float = DEFAULT_MAX_BF16_ANCHOR_MEAN_GAP) -> dict[str, Any]:
    """The gap between the anchor of training (bfloat16 autocast) and the float32 anchor of scoring, on one batch.
    Raises when the largest absolute gap passes `bound` or the mean gap passes `mean_bound`: the head would then be
    trained on an anchor that differs from the one it is scored with by more than the stated tolerance."""
    a = anchor_bf16.detach().double()
    b = anchor_fp32.detach().double()
    gap = (a - b).abs()
    k_max = int(pair_slot.max().item()) + 1
    neg = torch.full((n_items, k_max), -1e30, dtype=torch.float64, device=a.device)
    ma, mb = neg.clone(), neg.clone()
    ma[pair_item, pair_slot] = a
    mb[pair_item, pair_slot] = b
    same_top1 = float((ma.argmax(dim=1) == mb.argmax(dim=1)).double().mean())
    out = {"max_abs_gap": float(gap.max()), "mean_abs_gap": float(gap.mean()), "pairs": int(gap.numel()),
           "same_top1_fraction": same_top1, "bound": float(bound), "mean_bound": float(mean_bound)}
    out["passed"] = out["max_abs_gap"] <= float(bound) and out["mean_abs_gap"] <= float(mean_bound)
    if not out["passed"]:
        raise RuntimeError(f"bfloat16 anchor differs from the float32 anchor by up to {out['max_abs_gap']:.4g} (bound {bound}), "
                           f"mean {out['mean_abs_gap']:.4g} (bound {mean_bound}): rerun with --no-autocast, or raise "
                           "the bounds with a reason")
    return out


def frozen_grad_count(model: FlareCrossStoichModel) -> int:
    return int(sum(1 for p in model.backbones.parameters() if p.grad is not None))


# --------------------------------------------------------------------------------------------- training


def _param_groups(head: torch.nn.Module, lr: float, wd: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for n, p in head.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "emb" in n or "norm" in n or n == "delta_gate":
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd, "lr": lr}, {"params": no_decay, "weight_decay": 0.0, "lr": lr}]


def _lr_at(step: int, total: int, warmup: int, base: float, floor_frac: float) -> float:
    if step < warmup:
        return base * float(step + 1) / float(max(warmup, 1))
    t = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
    return base * (floor_frac + (1.0 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * t)))


def train(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    t_start = time.monotonic()
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    log(f"loading pack {args.pack}")
    data = PackData(Path(args.pack))
    pack_counts = data.counts()
    log(f"pack: {pack_counts}")

    model = FlareCrossStoichModel.new(args.flare_v2_ckpt, args.glacier_v2_ckpt, device=device, seed=int(args.seed),
                                      head_kwargs={"d": args.d, "n_layers": args.n_layers, "n_heads": args.n_heads,
                                                   "dropout": args.dropout})
    model.meta["main_logit_scale"] = float(args.logit_scale)
    model.meta["evaluation_scope"] = str(data.audit.get("evaluation_scope") or EVALUATION_SCOPE)
    model.meta["dev_answers_outside_cube_trained_on"] = data.audit.get("dev_answers_outside_cube_trained_on")
    model.meta["pack_schema"] = data.audit.get("schema")
    model.meta["pack_files"] = data.audit.get("files")
    n_head = sum(p.numel() for p in model.head.parameters())
    n_frozen = sum(p.numel() for p in model.backbones.parameters())
    log(f"head params {n_head:,}; frozen params {n_frozen:,}; device {device}")
    digests_before = {"flare_v2": frozen_digest(model.backbones.flare), "glacier_v2": frozen_digest(model.backbones.glacier_mol)}

    init_path = out_dir / "head_init.pt"
    state_path = out_dir / STATE_NAME
    opt = torch.optim.AdamW(_param_groups(model.head, args.lr, args.weight_decay), lr=args.lr, betas=(0.9, 0.98))
    ema = {k: v.detach().clone() for k, v in model.head.state_dict().items()}  # on the head's device
    st: dict[str, Any] = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_metric": -1.0, "val_history": [],
                          "first_grads": None, "grad_first_seen_step": {}, "frozen_grad_params_seen": 0, "samples_seen": 0,
                          "unknown_counts": collections.Counter(), "segments": 0, "train_seconds": 0.0}
    has_state, has_init = state_path.is_file(), init_path.is_file()
    if args.resume and not (has_state and has_init):
        raise ResumeError(f"--resume needs {STATE_NAME} and head_init.pt in {out_dir} (found {STATE_NAME}: {has_state}, "
                          f"head_init.pt: {has_init}); refusing to restart from step 0")
    if not args.resume and (has_state or has_init):
        raise ResumeError(f"{out_dir} already holds {STATE_NAME} or head_init.pt: pass --resume to continue that run, "
                          "or choose a new --out")
    if args.resume:
        ck = torch.load(state_path, map_location="cpu", weights_only=True)
        if ck.get("arch") != ARCH_NAME:
            raise ValueError("train_state.pt is not a flare_cross_stoich_v1 state")
        model.head.load_state_dict(ck["head_raw"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        ema = {k: v.to(device) for k, v in ck["head_ema"].items()}
        st.update(ck["st"])
        st["unknown_counts"] = collections.Counter(st["unknown_counts"])
        init_state = torch.load(init_path, map_location="cpu", weights_only=True)
        torch.set_rng_state(ck["torch_rng"])
        log(f"resumed at step {st['step']} (epoch {st['epoch']}, batch {st['batch_in_epoch']})")
    else:
        init_state = copy_state(model.head.state_dict())
        torch.save(init_state, init_path)
    model.head.to(device)

    samples = {e: data.epoch_samples(e, args.seed, args.real_repeats, args.real_cho_repeats) for e in range(int(args.epochs))}
    steps_per_epoch = len(samples[0]) // int(args.batch_size)
    total_steps = int(args.epochs) * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, int(args.max_steps))
    log(f"epoch = {len(samples[0]):,} samples = {steps_per_epoch:,} steps of {args.batch_size}; planned total {total_steps:,} steps")

    val = ValPanel(data, int(args.val_max_rows), int(args.workers), cands_per_row=int(args.val_cands))
    log(f"validation panel: {sum(x is not None for x in val.items)} usable rows")
    autocast = device.type == "cuda" and not args.no_autocast
    builder = BatchBuilder(data, samples, vars(args))
    st.setdefault("anchor_gaps", [])
    gap_checked = not autocast  # without autocast training reads the float32 anchor itself
    seg_t0 = time.monotonic()
    log_f = open(out_dir / "train_log.jsonl", "a")

    def ema_swap_in() -> dict[str, torch.Tensor]:
        raw = copy_state(model.head.state_dict())
        model.head.load_state_dict(ema, strict=True)
        return raw

    def run_val(tag: str) -> dict[str, Any]:
        raw = ema_swap_in()
        res = val.evaluate(model, device, int(args.val_batch), autocast)
        model.head.load_state_dict(raw, strict=True)
        rec = {"tag": tag, "step": st["step"], "epoch": st["epoch"], "val": res}
        st["val_history"].append(rec)
        log(f"val[{tag}] step {st['step']}: all anchor {res['all']['mrr_anchor']:.4f} final {res['all']['mrr_final']:.4f} "
            f"cross {res['all']['mrr_cross']:.4f} | CHO anchor {res['cho']['mrr_anchor']:.4f} final {res['cho']['mrr_final']:.4f}")
        log_f.write(json.dumps({"val": rec}) + "\n")
        log_f.flush()
        return res

    def save_ckpt(name: str, extra: dict[str, Any]) -> Path:
        raw = ema_swap_in()
        p = model.save(out_dir / name, init_state=init_state, extra=extra)
        model.head.load_state_dict(raw, strict=True)
        return p

    def save_state() -> None:
        torch.save({"arch": ARCH_NAME, "head_raw": copy_state(model.head.state_dict()), "head_ema": copy_state(ema),
                    "optimizer": opt.state_dict(), "st": {**st, "unknown_counts": dict(st["unknown_counts"])},
                    "torch_rng": torch.get_rng_state()}, str(state_path) + ".tmp")
        os.replace(str(state_path) + ".tmp", state_path)

    def write_record(name: str, tag: str, ablation: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = ema_swap_in()
        health = health_record(model, init_state, raw, digests_before, st["first_grads"] or {}, st["grad_first_seen_step"],
                               float(args.min_rel_l2))
        model.head.load_state_dict(raw, strict=True)
        ck = out_dir / name
        rec = {
            "arch": ARCH_NAME,
            "evaluation_scope": model.meta["evaluation_scope"],
            "dev_answers_outside_cube_trained_on": model.meta.get("dev_answers_outside_cube_trained_on"),
            "checkpoint": name,
            "checkpoint_sha256": sha256_file(ck) if ck.is_file() else None,
            "tag": tag,
            "meta": model.meta,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "pack_counts": pack_counts,
            "params": {"head": int(n_head), "frozen": int(n_frozen)},
            "progress": {"step": st["step"], "total_steps_planned": total_steps, "steps_per_epoch": steps_per_epoch,
                         "epoch": st["epoch"], "batch_in_epoch": st["batch_in_epoch"], "samples_seen": st["samples_seen"],
                         "epoch_samples": int(len(samples[0])), "segments": st["segments"],
                         "train_seconds": round(st["train_seconds"], 1)},
            "unknown_dropout_counts": dict(st["unknown_counts"]),
            "frozen_grad_params_seen": int(st["frozen_grad_params_seen"]),
            "bf16_anchor_gap": st.get("anchor_gaps", []),
            "panel_ablation": ablation,
            "val_history": st["val_history"],
            "best_metric": st["best_metric"],
            "health": health,
        }
        (out_dir / (Path(name).stem + ".record.json")).write_text(json.dumps(rec, indent=2, default=float) + "\n")
        return rec

    if st["step"] == 0 and not st["val_history"]:
        run_val("init")
    finished = st["step"] >= total_steps
    stop_for_time = False
    model.train()
    while not finished and not stop_for_time:
        e = int(st["epoch"])
        start_b = int(st["batch_in_epoch"])
        if e >= int(args.epochs) or start_b >= steps_per_epoch:
            st["epoch"], st["batch_in_epoch"] = e + 1, 0
            if st["epoch"] >= int(args.epochs):
                finished = True
            continue
        keys = [(e, b) for b in range(start_b, steps_per_epoch)]
        loader = torch.utils.data.DataLoader(
            builder, batch_size=None, sampler=keys, num_workers=int(args.workers),
            worker_init_fn=_worker_init if int(args.workers) > 0 else None,
            prefetch_factor=4 if int(args.workers) > 0 else None, persistent_workers=False,
            pin_memory=device.type == "cuda",
        )
        t_log = time.monotonic()
        agg: collections.defaultdict[str, float] = collections.defaultdict(float)
        n_agg = 0
        for batch in loader:
            step = int(st["step"])
            lr = _lr_at(step, total_steps, int(args.warmup_steps), float(args.lr), float(args.lr_floor))
            for g in opt.param_groups:
                g["lr"] = lr
            items = _to(batch["items"], device)
            head_items = {**items, **_to(batch["head"], device)}
            gb = _to(batch["graphs"], device)
            pit = batch["pair_item"].to(device)
            pslot = batch["pair_slot"].to(device)
            pmol = batch["pair_mol"].to(device)
            so = model.encode_items(items, autocast=autocast)
            mo = model.encode_mols(gb, autocast=autocast)
            out = model.score_pairs(items, so, gb, mo, pit, pmol, pit, head_items=head_items, autocast=autocast)
            if not gap_checked:
                gap_checked = True
                tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                try:
                    with torch.no_grad():
                        so32 = model.encode_items(items, autocast=False)
                        mo32 = model.encode_mols(gb, autocast=False)
                        out32 = model.score_pairs(items, so32, gb, mo32, pit, pmol, pit, head_items=head_items, autocast=False)
                    gap = anchor_gap_check(out["anchor"], out32["anchor"], pit, pslot, int(batch["stats"]["n_items"]),
                                           float(args.max_bf16_anchor_gap), float(args.max_bf16_anchor_mean_gap))
                finally:
                    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
                    del so32, mo32
                gap["step"] = step
                st["anchor_gaps"].append(gap)
                log(f"bf16 vs fp32 anchor on the first batch: {gap}")
                log_f.write(json.dumps({"anchor_gap": gap}) + "\n")
                log_f.flush()
            l_main, l_aux, stats = ranking_losses(out, pit, pslot, int(batch["stats"]["n_items"]), float(args.logit_scale))
            loss = l_main + float(args.aux_weight) * l_aux
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if st["first_grads"] is None or len(st["grad_first_seen_step"]) < len(st["first_grads"]):
                gnorms = first_step_grad_norms(model)
                if st["first_grads"] is None:
                    st["first_grads"] = gnorms
                    log(f"first-step gradient norms: {gnorms}")
                for name, v in gnorms.items():
                    if v > 0.0 and name not in st["grad_first_seen_step"]:
                        st["grad_first_seen_step"][name] = int(step) + 1
            st["frozen_grad_params_seen"] = max(int(st["frozen_grad_params_seen"]), frozen_grad_count(model))
            gn = torch.nn.utils.clip_grad_norm_(model.head.parameters(), float(args.clip))
            opt.step()
            with torch.no_grad():
                d = float(args.ema_decay) if step >= int(args.warmup_steps) else 0.0
                for k, v in model.head.state_dict().items():
                    ema[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            st["step"] = step + 1
            st["batch_in_epoch"] = int(st["batch_in_epoch"]) + 1
            st["samples_seen"] = int(st["samples_seen"]) + int(batch["stats"]["n_items"])
            for k in ("n_unknown_adduct", "n_unknown_instrument", "n_unknown_energy", "true_unknown_adduct", "n_failed", "n_items", "n_sim"):
                st["unknown_counts"][k] += int(batch["stats"][k])
            agg["loss"] += float(loss.detach())
            agg["l_main"] += float(l_main.detach())
            agg["l_aux"] += float(l_aux.detach())
            agg["grad_norm"] += float(gn)
            agg["frac_matched"] += float(batch["stats"]["frac_matched_mean"])
            for k, v in stats.items():
                agg[k] += v
            n_agg += 1
            if st["step"] % int(args.log_every) == 0 or st["step"] == 1:
                dt = time.monotonic() - t_log
                rec = {k: v / max(n_agg, 1) for k, v in agg.items()}
                rec.update({"step": st["step"], "epoch": e, "lr": lr, "delta_gate": float(model.head.delta_gate.detach()),
                            "steps_per_s": n_agg / max(dt, 1e-6)})
                log_f.write(json.dumps({"train": rec}) + "\n")
                log_f.flush()
                log(f"step {st['step']}/{total_steps} loss {rec['loss']:.4f} main {rec['l_main']:.4f} aux {rec['l_aux']:.4f} "
                    f"top1 anchor {rec['top1_anchor']:.3f} final {rec['top1_final']:.3f} cross {rec['top1_cross']:.3f} "
                    f"w {rec['delta_gate']:+.4f} {rec['steps_per_s']:.2f} it/s")
                agg.clear()
                n_agg = 0
                t_log = time.monotonic()
            if int(args.val_every) and st["step"] % int(args.val_every) == 0:
                res = run_val(f"step{st['step']}")
                metric = 0.5 * (res["all"]["mrr_final"] + res["cho"]["mrr_final"])
                if metric > st["best_metric"]:
                    st["best_metric"] = metric
                    save_ckpt(BEST_NAME, {"step": st["step"], "val": res})
                    write_record(BEST_NAME, f"best@{st['step']}")
                model.train()
            if st["step"] >= total_steps:
                finished = True
                break
            # the segment's clock starts with the process (pack loading and set-up included), so that
            # `--max-segment-seconds` bounds the whole remote command, which runs under `timeout`
            if float(args.max_segment_seconds) and time.monotonic() - t_start >= float(args.max_segment_seconds):
                stop_for_time = True
                break
        del loader
        if not finished and not stop_for_time and int(st["batch_in_epoch"]) >= steps_per_epoch:
            st["epoch"], st["batch_in_epoch"] = e + 1, 0
            if st["epoch"] >= int(args.epochs):
                finished = True
    st["train_seconds"] = float(st["train_seconds"]) + (time.monotonic() - seg_t0)
    st["segments"] = int(st["segments"]) + 1
    if finished:
        t_val = time.monotonic()
        res = run_val("final")
        t_val = time.monotonic() - t_val
        metric = 0.5 * (res["all"]["mrr_final"] + res["cho"]["mrr_final"])
        if metric > st["best_metric"] or not (out_dir / BEST_NAME).is_file():
            st["best_metric"] = max(metric, st["best_metric"])
            save_ckpt(BEST_NAME, {"step": st["step"], "val": res})
        save_ckpt(LAST_NAME, {"step": st["step"], "val": res})
        abl_last = abl_best = None
        # the ablation reads the panel six more times; it must not run into the remote `timeout` (otherwise
        # `--panel-ablation` reads it later, on any machine)
        abl_run, abl_need, abl_left = final_ablation_fits(t_val, float(args.max_segment_seconds), time.monotonic() - t_start)
        if not args.no_final_ablation and not abl_run:
            skip = {"skipped": f"needs about {abl_need:.0f} s, {abl_left:.0f} s left in the segment: run --panel-ablation"}
            abl_last = abl_best = skip
            log(f"panel ablation skipped: {skip['skipped']}")
        elif not args.no_final_ablation:
            raw = ema_swap_in()
            abl_last = val.ablation(model, device, int(args.val_batch), autocast)
            best_ck = torch.load(out_dir / BEST_NAME, map_location="cpu", weights_only=True)
            model.head.load_state_dict(best_ck["head_state_dict"], strict=True)
            abl_best = val.ablation(model, device, int(args.val_batch), autocast)
            model.head.load_state_dict(raw, strict=True)
            log(f"panel ablation (best): {json.dumps({k: v for k, v in abl_best.items() if k.startswith('change')})}")
        rec_last = write_record(LAST_NAME, f"last@{st['step']}", ablation=abl_last)
        # the best record: its health from the best checkpoint's own weights, the final frozen digests, its ablation
        raw = copy_state(model.head.state_dict())
        ema_keep = {k: v.clone() for k, v in ema.items()}
        best_ck = torch.load(out_dir / BEST_NAME, map_location="cpu", weights_only=True)
        ema.clear()
        ema.update({k: v.to(device) for k, v in best_ck["head_state_dict"].items()})
        rec_best = write_record(BEST_NAME, f"best@{int(best_ck['extra'].get('step', -1))}", ablation=abl_best)
        ema.clear()
        ema.update(ema_keep)
        model.head.load_state_dict(raw, strict=True)
        rec_best["health_final_check"] = rec_last["health"]["frozen"]
        (out_dir / (Path(BEST_NAME).stem + ".record.json")).write_text(json.dumps(rec_best, indent=2, default=float) + "\n")
    save_state()
    status = {"finished": bool(finished), "step": st["step"], "total_steps": total_steps, "steps_per_epoch": steps_per_epoch,
              "epoch": st["epoch"],
              "batch_in_epoch": st["batch_in_epoch"], "segments": st["segments"],
              "train_seconds": round(float(st["train_seconds"]), 1),
              "elapsed_s": round(time.monotonic() - t_start, 1), "best_metric": st["best_metric"]}
    (out_dir / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    log_f.close()
    log(f"segment done: {status}")
    return status


# --------------------------------------------------------------------------------------------- dev04 scoring


def score_dev04(args: argparse.Namespace) -> dict[str, Any]:
    pack = Path(args.score_dev04)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t0 = time.monotonic()
    model, ck = FlareCrossStoichModel.load(args.ckpt, flare_v2_ckpt=args.flare_v2_ckpt, glacier_v2_ckpt=args.glacier_v2_ckpt,
                                           device=device, verify_sha=not args.no_verify_sha)
    model.eval()
    sl = pq.read_table(pack / "shortlist.parquet").to_pandas()
    sp = pq.read_table(pack / "spectra.parquet").to_pandas()
    for ds in set(sl["dataset"].astype(str)) | set(sp["dataset"].astype(str)):
        if "casmi" in ds.lower() or ds not in DEV04_DATASETS:
            raise ValueError(f"refusing dataset {ds!r}: only the four development datasets are scored")
    if args.max_molecules:
        keep = sorted(sl["eval_mol_idx"].unique())[: int(args.max_molecules)]
        sl = sl[sl["eval_mol_idx"].isin(keep)].reset_index(drop=True)
        sp = sp[sp["eval_mol_idx"].isin(keep)].reset_index(drop=True)
    n_rows = len(sl)
    res = {k: np.full(n_rows, np.nan, dtype=np.float64) for k in ("fcs_anchor", "fcs_cross", "fcs_cross_centered", "fcs_delta", "fcs_score")}
    simulable = np.zeros(n_rows, dtype=bool)
    sl_mol = sl["eval_mol_idx"].to_numpy(dtype=np.int64)
    sl_fk = sl["formula_key"].to_numpy(dtype=np.uint64)
    sl_smi = sl["smiles"].astype(str).tolist()
    rows_of = collections.defaultdict(list)
    for r, m in enumerate(sl_mol.tolist()):
        rows_of[m].append(r)
    spec_of = collections.defaultdict(list)
    for r, m in enumerate(sp["eval_mol_idx"].to_numpy(dtype=np.int64).tolist()):
        spec_of[m].append(r)
    mol_ids = sorted(rows_of)
    fk_counts = {int(fk): c for fk, c in zip(np.unique(sl_fk), unpack_keys(np.unique(sl_fk)))}
    timing = collections.Counter()
    counts = collections.Counter()
    pool = get_context("spawn").Pool(int(args.workers), initializer=mp_worker_initializer) if int(args.workers) > 1 else None
    try:
        chunk: list[int] = []
        chunks: list[list[int]] = []
        acc = 0
        for m in mol_ids:
            chunk.append(m)
            acc += len(rows_of[m])
            if acc >= int(args.chunk_rows):
                chunks.append(chunk)
                chunk, acc = [], 0
        if chunk:
            chunks.append(chunk)
        for ci, mols in enumerate(chunks):
            t_f = time.monotonic()
            smis = sorted({sl_smi[r] for m in mols for r in rows_of[m]})
            feat_fn = featurize_many_head_nostereo if args.head_strip_stereo else featurize_many
            if pool is not None:
                step = max(200, (len(smis) + int(args.workers) * 4 - 1) // (int(args.workers) * 4))
                parts = pool.map(feat_fn, [smis[i:i + step] for i in range(0, len(smis), step)], chunksize=1)
                graphs = [g for part in parts for g in part]
            else:
                graphs = feat_fn(smis)
            gmap = dict(zip(smis, graphs))
            timing["featurize"] += time.monotonic() - t_f
            t_s = time.monotonic()
            for m in mols:
                _score_one_molecule(model, device, m, rows_of[m], spec_of[m], sp, sl_smi, sl_fk, fk_counts, gmap, res, simulable,
                                    counts, head_strip_stereo=bool(args.head_strip_stereo))
            timing["score"] += time.monotonic() - t_s
            log(f"chunk {ci + 1}/{len(chunks)}: {len(mols)} molecules, {len(smis):,} SMILES "
                f"(featurize {timing['featurize']:.0f} s, score {timing['score']:.0f} s)")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    out = sl[["dataset", "molecule_id", "key", "orig_row"]].copy()
    for k, v in res.items():
        out[k] = v
    out["fcs_simulable"] = simulable
    p = out_dir / (SCORES_NAME_NOSTEREO if args.head_strip_stereo else SCORES_NAME)
    out.to_parquet(p, index=False)
    summary = {
        "arch": ARCH_NAME,
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sha256_file(args.ckpt),
        "pack": str(pack),
        "rows": int(n_rows),
        "rows_scored": int(np.isfinite(res["fcs_score"]).sum()),
        "rows_unsimulable": int((~simulable).sum()),
        "counts": dict(counts),
        "timing_s": {k: round(v, 1) for k, v in timing.items()},
        "seconds": round(time.monotonic() - t0, 1),
        "scores_sha256": sha256_file(p),
        "precision": "float32, TF32 off, autocast off" if device.type == "cuda" else "float32 CPU",
        "pooling": "used spectra, formate_equal adduct weights, contrastive.weighted_mean",
        "delta_gate": float(model.head.delta_gate.detach()),
        "head_strip_stereo": bool(args.head_strip_stereo),
        "evaluation_scope": str(model.meta.get("evaluation_scope") or EVALUATION_SCOPE),
    }
    summary_name = "dev04_fcs_summary_head_nostereo.json" if args.head_strip_stereo else "dev04_fcs_summary.json"
    (out_dir / summary_name).write_text(json.dumps(summary, indent=2) + "\n")
    log(f"dev04 scored: {summary}")
    return summary


@torch.no_grad()
def _score_one_molecule(model, device, m, rows, srows, sp, sl_smi, sl_fk, fk_counts, gmap, res, simulable, counts, *,
                        head_strip_stereo: bool = False) -> None:
    ok_rows = [r for r in rows if gmap.get(sl_smi[r]) is not None]
    for r in ok_rows:
        simulable[r] = True
    if not ok_rows or not srows:
        counts["molecules_without_rows_or_spectra"] += 1
        return
    mzs = [np.asarray(sp.at[s, "mz"], dtype=np.float64) for s in srows]
    its = [np.asarray(sp.at[s, "it"], dtype=np.float64) for s in srows]
    adducts = [str(sp.at[s, "adduct"]) for s in srows]
    insts = [sp.at[s, "instrument"] for s in srows]
    energies = [sp.at[s, "energies"] for s in srows]
    energies = [None if e is None else list(e) for e in energies]
    precs = [float(sp.at[s, "precursor_mz"]) for s in srows]
    has_peaks = np.array([len(x) > 0 for x in mzs], dtype=bool)
    uniq_smis = sorted({sl_smi[r] for r in ok_rows})
    loc = {s: j for j, s in enumerate(uniq_smis)}
    fks = sorted({int(sl_fk[r]) for r in ok_rows})
    fk_loc = {fk: j for j, fk in enumerate(fks)}
    # items: one per (spectrum, candidate formula)
    items, item_spec = [], []
    for si in range(len(srows)):
        for fk in fks:
            items.append(spectrum_item(mzs[si], its[si], precs[si], adducts[si], insts[si], energies[si], fk_counts[fk]))
            item_spec.append(si)
    spec_items = collate_spectrum_items([items[si * len(fks)] for si in range(len(srows))])
    so = model.encode_items(_to(spec_items, device), autocast=False)
    finite = (torch.isfinite(so["global_vec"]).all(dim=1) & torch.isfinite(so["peak_tokens"]).all(dim=(1, 2))
              & torch.isfinite(so["peak_weights"]).all(dim=1)).cpu().numpy()
    used = contrastive.used_spectra(has_peaks, finite)
    if not used.any():
        counts["molecules_without_used_spectra"] += 1
        return
    it_all = collate_spectrum_items(items)
    it_all["item_spec"] = torch.tensor(item_spec, dtype=torch.long)
    it_d = _to(it_all, device)
    gb = collate_cross_graphs([gmap[s] for s in uniq_smis])
    validate_cross_graph_batch(gb)
    gb_d = _to(gb, device)
    mo = model.encode_mols(gb_d, autocast=False)
    head_states = None
    if head_strip_stereo:
        hb, perm = collate_head_nostereo([gmap[s] for s in uniq_smis])
        validate_cross_graph_batch({**gb, **hb})
        mo_h = model.encode_mols(_to(hb, device), autocast=False)
        n_a = int(gb["atom_mask"].shape[1])
        head_states = (align_atom_states(mo_h["flare_atom_states"], perm, n_a),
                       align_atom_states(mo_h["glacier_atom_states"], perm, n_a))
    used_idx = np.flatnonzero(used)
    pi, pm = [], []
    for si in used_idx.tolist():
        for r in ok_rows:
            pi.append(si * len(fks) + fk_loc[int(sl_fk[r])])
            pm.append(loc[sl_smi[r]])
    pit = torch.tensor(pi, dtype=torch.long, device=device)
    out = model.score_pairs(it_d, so, gb_d, mo, pit, torch.tensor(pm, dtype=torch.long, device=device), pit,
                            head_mol_states=head_states, autocast=False)
    w = contrastive.adduct_weights([adducts[i] for i in used_idx], "formate_equal")
    k = len(ok_rows)
    for name, key in (("fcs_anchor", "anchor"), ("fcs_cross", "cross"), ("fcs_cross_centered", "cross_centered"),
                      ("fcs_delta", "delta"), ("fcs_score", "score")):
        mat = out[key].float().cpu().numpy().astype(np.float32).reshape(len(used_idx), k)
        pooled = contrastive.weighted_mean(mat, w, capped=False)
        res[name][ok_rows] = np.where(np.isfinite(pooled), pooled, np.nan)
    counts["molecules_scored"] += 1
    counts["pairs"] += len(pi)
    counts["items"] += len(items)


def panel_ablation(args: argparse.Namespace) -> dict[str, Any]:
    """The validation-panel ablation of a saved checkpoint (the same as the end of training)."""
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = FlareCrossStoichModel.load(args.panel_ablation, flare_v2_ckpt=args.flare_v2_ckpt,
                                          glacier_v2_ckpt=args.glacier_v2_ckpt, device=device,
                                          verify_sha=not args.no_verify_sha)
    data = PackData(Path(args.pack))
    val = ValPanel(data, int(args.val_max_rows), int(args.workers), cands_per_row=int(args.val_cands))
    autocast = device.type == "cuda" and not args.no_autocast
    res = val.ablation(model, device, int(args.val_batch), autocast)
    res["checkpoint"] = str(args.panel_ablation)
    res["checkpoint_sha256"] = sha256_file(args.panel_ablation)
    out = Path(args.out) / (Path(args.panel_ablation).stem + ".ablation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=float) + "\n")
    log(f"panel ablation written to {out}")
    return res


# --------------------------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train or score FLARE-Cross-Stoich (flare_cross_stoich_v1).")
    ap.add_argument("--pack", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flare-v2-ckpt", type=Path, required=True)
    ap.add_argument("--glacier-v2-ckpt", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=20261202)
    # model
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    # data
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--k-cands", type=int, default=16)
    ap.add_argument("--real-repeats", type=int, default=3)
    ap.add_argument("--real-cho-repeats", type=int, default=4)
    ap.add_argument("--p-unknown-adduct", type=float, default=0.15)
    ap.add_argument("--p-unknown-instrument", type=float, default=0.15)
    ap.add_argument("--p-unknown-energy", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--graph-cache", type=int, default=20000)
    # optimisation
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--logit-scale", type=float, default=FLARE_V2_TRAINED_LOGIT_SCALE)
    ap.add_argument("--no-autocast", action="store_true")
    # validation / logging / segments
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-max-rows", type=int, default=0)
    ap.add_argument("--val-cands", type=int, default=32)
    ap.add_argument("--val-batch", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-segment-seconds", type=float, default=0.0,
                    help="stop after the first step past this many seconds from process start, save train_state.pt (0: no limit)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--min-rel-l2", type=float, default=0.01)
    ap.add_argument("--max-bf16-anchor-gap", type=float, default=DEFAULT_MAX_BF16_ANCHOR_GAP,
                    help="fail a GPU segment when the bfloat16 anchor of its first batch differs from the float32 anchor "
                         "by more than this on any pair (absolute score units)")
    ap.add_argument("--max-bf16-anchor-mean-gap", type=float, default=DEFAULT_MAX_BF16_ANCHOR_MEAN_GAP,
                    help="the same, for the mean absolute gap over the batch's pairs")
    ap.add_argument("--no-final-ablation", action="store_true", help="skip the validation-panel ablation at the end")
    # scoring
    ap.add_argument("--score-dev04", type=Path, default=None, help="dev04_eval_pack directory: score it instead of training")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--chunk-rows", type=int, default=30000)
    ap.add_argument("--max-molecules", type=int, default=0)
    ap.add_argument("--no-verify-sha", action="store_true")
    ap.add_argument("--head-strip-stereo", action="store_true",
                    help="scoring: the head reads stereo-free molecules (the anchor keeps stereo); writes "
                         f"{SCORES_NAME_NOSTEREO}")
    ap.add_argument("--panel-ablation", type=Path, default=None,
                    help="a checkpoint: run the validation-panel ablation of --pack on it and write <stem>.ablation.json")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.panel_ablation is not None:
        if args.pack is None:
            raise SystemExit("--panel-ablation needs --pack")
        panel_ablation(args)
        return 0
    if args.score_dev04 is not None:
        if args.ckpt is None:
            raise SystemExit("--score-dev04 needs --ckpt")
        score_dev04(args)
        return 0
    if args.pack is None:
        raise SystemExit("--pack is required for training")
    status = train(args)
    return 0 if status["finished"] or float(args.max_segment_seconds) else 1


if __name__ == "__main__":
    raise SystemExit(main())
