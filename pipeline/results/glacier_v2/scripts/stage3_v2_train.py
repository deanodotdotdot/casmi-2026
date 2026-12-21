"""Unified Stage 3 Contrastive Hard-Isomer GPU trainer for GLACIER v2 (BOTH positive AND negative!).

Upgrades over `glacier_stage3/scripts/stage3_train.py`:
  - Full multi-adduct support for BOTH polarities:
      - `--polarity positive` (`s3_arm3_v2`): `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`
      - `--polarity negative` (`s3_neg_v2`):  `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-` (NEW in v2!)
  - All `exp-glacier-fixes` defaults baked in: `tau=0.12`, `lambda_rank=0.5`, `lambda_recon=1.0`,
    `lambda_anchor=0.5`, `lambda_anchor_rival=0.2`, `energy_dropout_mode="off"`, `anchor_eval_mode=True`,
    `scale_microbatch_loss=True`, `min_lr_ratio=0.01`, `SelectionSmoother(window=2)`, `TopKCheckpointManager(k=3)`,
    and full observability (`grad_norm_rank/recon/anchor`, `grad_norm_modules`, `clip_rate`, `rival_std`,
    `exp_h_by_energy`, `gate_summary`).
  - Chemical-class + MW draw weighting targeting Steroids/Terpenoids, Lipids, and High-MW (`>= 500 Da`).
  - BF16 mixed precision (`--amp-dtype bf16|none`; never FP16) with strict FP32 masses, losses, anchor, and
    non-TF32 validation (`V2.tf32_disabled()`).
  - VRAM-aware microbatching (`--effective-groups 32`) auto-scaling seamlessly across H100/G4/A100/L4/T4.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/stage3_v2_train.py \
      --polarity positive --name s3_arm3_v2 --init build/glacier_v2/pos_stage2/s2_arm3_v2/best.pt --steps 10000 --device cuda
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/stage3_v2_train.py \
      --polarity negative --name s3_neg_v2 --init build/glacier_v2/neg_stage2/s2_neg_v2/best.pt --steps 8000 --device cuda
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_stage3" / "scripts"))

import common as POS_C  # noqa: E402
import stage3_train as S3  # noqa: E402
import train as S1  # noqa: E402
import v2_common as V2  # noqa: E402
from pipeline.glacier import merge_rows, strongest  # noqa: E402
from pipeline.glacier.timstof import (  # noqa: E402
    TrainableGLACIER,
    features_of,
    merged,
    prepare,
    to_device,
)
from pipeline.paths import lock  # noqa: E402

UPPER = V2.GLACIER_UPPER_LIMIT
SCALE = V2.GLACIER_SCALE
TERM_MAX_PEAKS = V2.TERM_MEASURED_TOP


class Stage3V2GroupDataset(torch.utils.data.Dataset):
    """Multi-adduct grouped contrastive dataset `(pos + K same-formula rivals)` for BOTH positive & negative polarities."""

    def __init__(
        self,
        table_dir: Path,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        adducts: np.ndarray,
        mol_ids: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        precursor_mz: np.ndarray,
        rival_store: S3.CompactRivalStore,
        inten_instruments: tuple[str, ...],
        num_rivals: int = 7,
        hard_rivals: int = 5,
        energy_dropout_35: float = 0.15,
        energy_dropout_mode: str = "off",
        is_merged: np.ndarray | None = None,
        seed: int = 0,
        start_microbatch: int = 0,
        cache_max_mols: int = 8000,
    ):
        if energy_dropout_mode not in S3.VALID_ENERGY_DROPOUT_MODES:
            raise ValueError(f"unknown energy_dropout_mode {energy_dropout_mode!r}")
        self.table_dir = Path(table_dir)
        self.batches = batches
        self.smiles = smiles
        self.adducts = adducts
        self.mol_ids = mol_ids
        self.instruments = instruments
        self.energies = energies
        self.precursor_mz = precursor_mz
        self.rival_store = rival_store
        self.inten_instruments = tuple(inten_instruments)
        self.num_rivals = int(num_rivals)
        self.hard_rivals = int(hard_rivals)
        self.energy_dropout_35 = float(energy_dropout_35)
        self.energy_dropout_mode = str(energy_dropout_mode)
        self.is_merged = is_merged
        self.seed = int(seed)
        self.start_microbatch = int(start_microbatch)
        self.cache_max_mols = int(cache_max_mols)
        self._mz = None
        self._it = None
        self._off = None
        self._cache: collections.OrderedDict[str, dict | None] | None = None

    def _init_worker(self) -> None:
        if self._mz is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._mz = np.load(self.table_dir / "peaks_mz.npy", mmap_mode="r")
            self._it = np.load(self.table_dir / "peaks_it.npy", mmap_mode="r")
            self._off = np.load(self.table_dir / "offsets.npy")
            self._cache = collections.OrderedDict()

    def _feat(self, s: str) -> dict | None:
        assert self._cache is not None
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        try:
            f = features_of(s, compact_edge_input=True)
        except Exception:  # noqa: BLE001
            f = None
        self._cache[s] = f
        if len(self._cache) > self.cache_max_mols:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        self._init_worker()
        rows_in = self.batches[idx]
        global_mb = self.start_microbatch + idx
        rng = np.random.default_rng((self.seed * 1000003 + global_mb * 9176 + 17) & 0xFFFFFFFF)

        feats: list[dict] = []
        en_list: list[float] = []
        ad_list: list[str] = []
        inst_list: list[str] = []
        group_ids: list[int] = []
        group_offsets: list[int] = [0]
        kept_rows: list[int] = []
        cuts: list[float] = []
        tgt_mzs: list[np.ndarray] = []
        tgt_ws: list[np.ndarray] = []

        g_idx = 0
        for r in rows_in:
            r = int(r)
            s_pos = str(self.smiles[r])
            f_pos = self._feat(s_pos)
            if f_pos is None:
                continue
            mid = int(self.mol_ids[r])
            riv_smis = self.rival_store.sample_rivals(mid, self.num_rivals, self.hard_rivals, rng)
            riv_feats = []
            for rs in riv_smis:
                rf = self._feat(rs)
                if rf is not None:
                    riv_feats.append(rf)
            if not riv_feats:
                continue

            a, b = int(self._off[r]), int(self._off[r + 1])
            pmz = float(self.precursor_mz[r])
            ad = str(self.adducts[r])
            rmz = np.asarray(self._mz[a:b], dtype=np.float64)
            rit = np.asarray(self._it[a:b], dtype=np.float64)
            tv = V2.term_peaks_for_adduct(rmz, rit, pmz, ad)
            if tv is None:
                continue
            cut, t_mz, t_w, _ = tv
            cut = min(cut, UPPER - 1e-6)
            m_ok = t_mz <= cut
            t_mz, t_w = t_mz[m_ok], t_w[m_ok]
            if len(t_mz) == 0:
                continue
            nw = float(np.linalg.norm(t_w))
            if nw <= 0.0:
                continue
            t_w = (t_w / nw).astype(np.float32)

            is_m = bool(self.is_merged[r]) if self.is_merged is not None else False
            use_e, _ = S3.resolve_query_energy(
                float(self.energies[r]),
                self.energy_dropout_mode,
                self.energy_dropout_35,
                rng,
                is_merged_spectrum=is_m,
            )
            use_inst = str(self.instruments[r])

            n_grp = 1 + len(riv_feats)
            feats.append(f_pos)
            feats.extend(riv_feats)
            en_list.extend([use_e] * n_grp)
            ad_list.extend([ad] * n_grp)
            inst_list.extend([use_inst] * n_grp)
            group_ids.extend([g_idx] * n_grp)
            group_offsets.append(len(feats))
            kept_rows.append(r)
            cuts.append(cut)
            tgt_mzs.append(t_mz)
            tgt_ws.append(t_w)
            g_idx += 1

        if g_idx == 0:
            return None

        batch = prepare(feats, en_list, ad_list, inst_list, self.inten_instruments)
        tgt_bin = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.long)
        tgt_w = torch.zeros((g_idx, TERM_MAX_PEAKS), dtype=torch.float32)
        for j, (mz, w) in enumerate(zip(tgt_mzs, tgt_ws)):
            k = min(len(mz), TERM_MAX_PEAKS)
            tgt_bin[j, :k] = torch.from_numpy(np.floor(mz[:k] * SCALE).astype(np.int64) + 1)
            tgt_w[j, :k] = torch.from_numpy(w[:k])
        cut_bin = torch.tensor([int(math.floor(c * SCALE)) + 1 for c in cuts], dtype=torch.long)
        return {
            "batch": batch,
            "rows": torch.tensor(kept_rows, dtype=torch.long),
            "group_ids": torch.tensor(group_ids, dtype=torch.long),
            "group_offsets": torch.tensor(group_offsets, dtype=torch.long),
            "tgt_bin": tgt_bin,
            "tgt_w": tgt_w,
            "cut_bin": cut_bin,
        }


class V2ValBatchDataset(torch.utils.data.Dataset):
    """Multi-adduct validation batch dataset for Stage 3 closeness + sparsity monitoring."""

    def __init__(
        self,
        batches: list[np.ndarray],
        smiles: np.ndarray,
        adducts: np.ndarray,
        instruments: np.ndarray,
        energies: np.ndarray,
        inten_instruments: tuple[str, ...],
    ):
        self.batches = batches
        self.smiles = smiles
        self.adducts = adducts
        self.instruments = instruments
        self.energies = energies
        self.inten_instruments = tuple(inten_instruments)
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 4000:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        ad = [str(self.adducts[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ad, inst, self.inten_instruments)
        return {"rows": torch.tensor(rows, dtype=torch.long), "batch": batch}


class SimpleQuadDataset(torch.utils.data.Dataset):
    """Size-sorted batched Graphormer featurizer for `(glacier_smiles, adduct, energy, instrument)` val ranking."""

    def __init__(self, quads_df: pd.DataFrame, base_batch: int, inten_instruments: tuple[str, ...]):
        self.smiles = quads_df["glacier_smiles"].astype(str).to_numpy()
        self.adducts = quads_df["adduct"].astype(str).to_numpy()
        self.energies = quads_df["energy"].to_numpy(dtype=np.float64)
        self.instruments = quads_df["instrument"].astype(str).to_numpy()
        self.heavy = quads_df["heavy_atoms"].to_numpy(dtype=np.int32)
        self.inten_instruments = tuple(inten_instruments)
        self.batches: list[np.ndarray] = []
        n = len(quads_df)
        i = 0
        while i < n:
            ha = int(self.heavy[i])
            bs = base_batch if ha <= 60 else max(4, base_batch // 2) if ha <= 75 else max(2, base_batch // 4)
            j = min(n, i + bs)
            while j > i + 1 and int(self.heavy[j - 1]) > 60 and ha <= 60:
                j -= 1
            self.batches.append(np.arange(i, j, dtype=np.int64))
            i = j
        self._cache: collections.OrderedDict[str, dict] | None = None

    def _feat(self, s: str) -> dict:
        if self._cache is None:
            if torch.utils.data.get_worker_info() is not None:
                torch.set_num_threads(1)
            self._cache = collections.OrderedDict()
        if s in self._cache:
            self._cache.move_to_end(s)
            return self._cache[s]
        f = features_of(s, compact_edge_input=True)
        self._cache[s] = f
        if len(self._cache) > 4000:
            self._cache.popitem(last=False)
        return f

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int):
        rows = self.batches[idx]
        feats = [self._feat(str(self.smiles[r])) for r in rows]
        ad = [str(self.adducts[r]) for r in rows]
        en = [float(self.energies[r]) for r in rows]
        inst = [str(self.instruments[r]) for r in rows]
        batch = prepare(feats, en, ad, inst, self.inten_instruments)
        return {"rows": rows, "batch": batch}


def build_val_rank_panel_v2(
    df_all: pd.DataFrame,
    val_idx: np.ndarray,
    va_rivals_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    val_rank_limit: int = 500,
    seed: int = 0,
) -> dict:
    """Stratified multi-adduct validation ranking panel (includes Steroid/Terpene, Lipid, High-MW, CHO, Glycosides)."""
    vdf = df_all.iloc[val_idx].copy()
    vdf["row_idx"] = val_idx
    for col in ("is_steroid_terpene", "is_lipid", "is_high_mw", "is_glycoside", "cho_only"):
        if col not in vdf.columns:
            vdf[col] = False

    mols = vdf.groupby("molecule_key", as_index=False).agg(
        glacier_smiles=("glacier_smiles", "first"),
        heavy_atoms=("heavy_atoms", "first"),
        cho_only=("cho_only", "first"),
        is_glycoside=("is_glycoside", "first"),
        is_steroid_terpene=("is_steroid_terpene", "first"),
        is_lipid=("is_lipid", "first"),
        is_high_mw=("is_high_mw", "first"),
        is_enveda180=("ingest_lib", lambda x: bool((x == "enveda-180").any())),
    )
    has_riv = set(va_rivals_df["molecule_key"].astype(str).unique())
    mols = mols[mols["molecule_key"].astype(str).isin(has_riv)].reset_index(drop=True)

    if val_rank_limit > 0 and len(mols) > val_rank_limit:
        must = (
            mols["cho_only"].to_numpy(dtype=bool)
            | mols["is_glycoside"].to_numpy(dtype=bool)
            | mols["is_steroid_terpene"].to_numpy(dtype=bool)
            | mols["is_lipid"].to_numpy(dtype=bool)
            | mols["is_high_mw"].to_numpy(dtype=bool)
        )
        must_df = mols[must]
        rest_df = mols[~must]
        rng = np.random.default_rng(seed + 1337)
        if len(must_df) >= val_rank_limit:
            panel_mols = must_df.iloc[np.sort(rng.choice(len(must_df), size=val_rank_limit, replace=False))].reset_index(drop=True)
        else:
            rem = val_rank_limit - len(must_df)
            if len(rest_df) > rem:
                r_env = rest_df[rest_df["is_enveda180"]]
                r_oth = rest_df[~rest_df["is_enveda180"]]
                n_oth = min(len(r_oth), rem // 2)
                n_env = min(len(r_env), rem - n_oth)
                n_oth = min(len(r_oth), rem - n_env)
                pick_parts = []
                if n_env > 0:
                    pick_parts.append(r_env.iloc[np.sort(rng.choice(len(r_env), size=n_env, replace=False))])
                if n_oth > 0:
                    pick_parts.append(r_oth.iloc[np.sort(rng.choice(len(r_oth), size=n_oth, replace=False))])
                panel_mols = pd.concat([must_df, *pick_parts], ignore_index=True)
            else:
                panel_mols = mols
    else:
        panel_mols = mols

    panel_keys = set(panel_mols["molecule_key"].astype(str))
    panel_spectra = vdf[vdf["molecule_key"].astype(str).isin(panel_keys)].reset_index(drop=True)

    id_to_smi = dict(zip(pool_df["rival_id"].to_numpy(), pool_df["glacier_smiles"].astype(str).to_numpy()))
    id_to_ha = dict(zip(pool_df["rival_id"].to_numpy(), pool_df["heavy_atoms"].to_numpy()))
    vr_sub = va_rivals_df[va_rivals_df["molecule_key"].astype(str).isin(panel_keys)].sort_values(["molecule_key", "rank"])
    rivals_by_mk: dict[str, list[str]] = {}
    ha_by_smi: dict[str, int] = dict(zip(panel_mols["glacier_smiles"].astype(str), panel_mols["heavy_atoms"].astype(int)))
    for mk, rid in zip(vr_sub["molecule_key"].astype(str), vr_sub["rival_id"].to_numpy()):
        s = id_to_smi[int(rid)]
        rivals_by_mk.setdefault(mk, []).append(s)
        ha_by_smi.setdefault(s, int(id_to_ha[int(rid)]))

    quads: set[tuple[str, str, float, str]] = set()
    for row in panel_spectra.itertuples(index=False):
        mk = str(row.molecule_key)
        ans_s = str(row.glacier_smiles)
        ad = str(row.adduct)
        e_own = float(row.energy)
        inst = str(row.instrument_class)
        for s in (ans_s, *rivals_by_mk.get(mk, ())):
            quads.add((s, ad, e_own, inst))
            quads.add((s, ad, 35.0, inst))

    quads_df = pd.DataFrame(
        [(s, ad, e, inst, ha_by_smi.get(s, 30)) for (s, ad, e, inst) in sorted(quads)],
        columns=["glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms"],
    ).sort_values(["heavy_atoms", "glacier_smiles", "adduct", "instrument", "energy"], kind="mergesort").reset_index(drop=True)

    return {
        "panel_mols": panel_mols,
        "panel_spectra": panel_spectra,
        "rivals_by_mk": rivals_by_mk,
        "quads_df": quads_df,
    }


@torch.no_grad()
def evaluate_validation_stage3_v2(
    net: TrainableGLACIER,
    val_loader,
    rank_panel: dict,
    rank_loader,
    df_all: pd.DataFrame,
    peaks_mz: np.ndarray,
    peaks_it: np.ndarray,
    offsets: np.ndarray,
    device: str,
    selection_weights: tuple[float, float, float] = (0.55, 0.15, 0.30),
) -> dict:
    """Strict FP32 non-TF32 multi-adduct Stage 3 validation: closeness + sparsity + hard same-formula isomer MRR@25."""
    net.dropout(False)
    t0 = time.time()
    row_records = []
    val_eh_sum: dict[str, float] = {}
    val_eh_cnt: dict[str, int] = {}

    with V2.tf32_disabled(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")
        for item in val_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            masses, inten, _, counts = net.spectrum_rows(batch, prop=prop)
            rows_cpu = item["rows"].tolist()
            counts_cpu = counts.detach().cpu().tolist()
            m_cpu = masses.detach().cpu()
            i_cpu = inten.detach().cpu()
            for j, r in enumerate(rows_cpu):
                smz, sit = merged(net, m_cpu[j], i_cpu[j], counts_cpu[j])
                smz_s, sit_s = strongest(smz, sit)
                p1, p5, eh = S3.spectrum_sparsity(smz_s, sit_s)
                eb = S3.canonical_energy_bin(float(df_all["energy"].iat[r]))
                val_eh_sum[eb] = val_eh_sum.get(eb, 0.0) + float(eh)
                val_eh_cnt[eb] = val_eh_cnt.get(eb, 0) + 1
                a, b = int(offsets[r]), int(offsets[r + 1])
                pmz = float(df_all["precursor_mz"].iat[r])
                ad = str(df_all["adduct"].iat[r])
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                fv = V2.full_peaks_for_adduct(rmz, rit, pmz, ad)
                cos_full = POS_C.cosine_against_sim(fv[0], fv[1], fv[2], smz_s, sit_s) if fv is not None else float("nan")
                tv = V2.term_peaks_for_adduct(rmz, rit, pmz, ad)
                cos_term = POS_C.cosine_against_sim(tv[0], tv[1], tv[2], smz_s, sit_s) if tv is not None else float("nan")
                row_records.append((
                    str(df_all["molecule_key"].iat[r]),
                    str(df_all["ingest_lib"].iat[r]),
                    ad,
                    bool(df_all["cho_only"].iat[r]),
                    bool(df_all["is_steroid_terpene"].iat[r]) if "is_steroid_terpene" in df_all.columns else False,
                    bool(df_all["is_lipid"].iat[r]) if "is_lipid" in df_all.columns else False,
                    bool(df_all["is_high_mw"].iat[r]) if "is_high_mw" in df_all.columns else False,
                    cos_full,
                    cos_term,
                    p1,
                    p5,
                    eh,
                ))

        vdf = pd.DataFrame(
            row_records,
            columns=[
                "molecule_key", "ingest_lib", "adduct", "cho_only", "is_steroid_terpene",
                "is_lipid", "is_high_mw", "cos_full", "cos_term", "p1", "p5", "exp_h",
            ],
        )
        mol_agg = vdf.groupby("molecule_key", as_index=False).agg(
            cos_full=("cos_full", "mean"),
            cos_term=("cos_term", "mean"),
            p1=("p1", "mean"),
            p5=("p5", "mean"),
            exp_h=("exp_h", "mean"),
            cho_only=("cho_only", "first"),
            is_steroid_terpene=("is_steroid_terpene", "first"),
            is_lipid=("is_lipid", "first"),
            is_high_mw=("is_high_mw", "first"),
            is_enveda180=("ingest_lib", lambda x: bool((x == "enveda-180").any())),
        )

        # Simulate ranking panel quads in strict FP32 non-TF32
        quads_df = rank_panel["quads_df"]
        sm_arr = quads_df["glacier_smiles"].to_numpy()
        ad_arr = quads_df["adduct"].to_numpy()
        en_arr = quads_df["energy"].to_numpy(dtype=np.float64)
        in_arr = quads_df["instrument"].to_numpy()
        upper, nbins = float(net.upper_limit), int(net.num_bins)
        per = net.shifts * net.output_size

        sim_map: dict[tuple[str, str, float, str], tuple[np.ndarray, np.ndarray]] = {}
        for item in rank_loader:
            rows = item["rows"]
            batch = to_device(item["batch"], device)
            prop = net.proposals(batch)
            m_t, i_t, _, counts_t = net.spectrum_rows(batch, prop=prop)
            m_np = m_t.detach().cpu().numpy().astype(np.float64)
            i_np = i_t.detach().cpu().numpy().astype(np.float64)
            c_np = counts_t.detach().cpu().numpy()
            for j, r in enumerate(rows):
                k = int(c_np[j]) * per
                mz, it = merge_rows(m_np[j, :k], i_np[j, :k], upper, nbins)
                mz, it = strongest(mz, it)
                sim_map[(str(sm_arr[r]), str(ad_arr[r]), float(en_arr[r]), str(in_arr[r]))] = (mz, it)

    net.dropout(True)

    rivals_by_mk = rank_panel["rivals_by_mk"]
    spec_by_mk: dict[str, list] = {}
    for row in rank_panel["panel_spectra"].itertuples(index=False):
        spec_by_mk.setdefault(str(row.molecule_key), []).append(row)

    def _eval_mode(fixed35: bool) -> dict[str, float]:
        wins_all, mrrs_all = [], []
        mrrs_cho, mrrs_ster, mrrs_lip, mrrs_hmw = [], [], [], []
        ans_cos_l, riv_mean_l, riv_std_l, margin_l = [], [], [], []
        for pm in rank_panel["panel_mols"].itertuples(index=False):
            mk = str(pm.molecule_key)
            ans_s = str(pm.glacier_smiles)
            rivs = rivals_by_mk.get(mk, [])
            srows = spec_by_mk.get(mk, [])
            if not rivs or not srows:
                continue
            ans_scores = []
            riv_mat = []
            for sr in srows:
                r_idx = int(sr.row_idx)
                a, b = int(offsets[r_idx]), int(offsets[r_idx + 1])
                pmz = float(sr.precursor_mz)
                ad = str(sr.adduct)
                rmz = np.asarray(peaks_mz[a:b], dtype=np.float64)
                rit = np.asarray(peaks_it[a:b], dtype=np.float64)
                tv = V2.term_peaks_for_adduct(rmz, rit, pmz, ad)
                if tv is None:
                    continue
                cut, t_mz, t_w, _ = tv
                e_q = 35.0 if fixed35 else float(sr.energy)
                inst_q = str(sr.instrument_class)
                amz, ait = sim_map.get((ans_s, ad, e_q, inst_q), (np.zeros(0), np.zeros(0)))
                ans_scores.append(POS_C.cosine_against_sim(cut, t_mz, t_w, amz, ait))
                rc = []
                for rs in rivs:
                    rmz_s, rit_s = sim_map.get((rs, ad, e_q, inst_q), (np.zeros(0), np.zeros(0)))
                    rc.append(POS_C.cosine_against_sim(cut, t_mz, t_w, rmz_s, rit_s))
                riv_mat.append(rc)
            if not ans_scores:
                continue
            a_mean = float(np.mean(ans_scores))
            r_mean_vec = np.mean(np.asarray(riv_mat, dtype=np.float64), axis=0)
            w_val, mrr_val = POS_C.separation_metrics(a_mean, r_mean_vec)
            wins_all.append(w_val)
            mrrs_all.append(mrr_val)
            ans_cos_l.append(a_mean)
            riv_mean_l.append(float(r_mean_vec.mean()))
            riv_std_l.append(float(r_mean_vec.std()))
            margin_l.append(a_mean - float(r_mean_vec.mean()))
            if bool(pm.cho_only):
                mrrs_cho.append(mrr_val)
            if bool(pm.is_steroid_terpene):
                mrrs_ster.append(mrr_val)
            if bool(pm.is_lipid):
                mrrs_lip.append(mrr_val)
            if bool(pm.is_high_mw):
                mrrs_hmw.append(mrr_val)

        return {
            "n_panel": int(len(wins_all)),
            "hard_win": round(float(np.mean(wins_all)), 5) if wins_all else float("nan"),
            "hard_mrr25": round(float(np.mean(mrrs_all)), 5) if mrrs_all else float("nan"),
            "cho_hard_mrr25": round(float(np.mean(mrrs_cho)), 5) if mrrs_cho else float("nan"),
            "steroid_terpene_mrr25": round(float(np.mean(mrrs_ster)), 5) if mrrs_ster else float("nan"),
            "lipid_mrr25": round(float(np.mean(mrrs_lip)), 5) if mrrs_lip else float("nan"),
            "high_mw_mrr25": round(float(np.mean(mrrs_hmw)), 5) if mrrs_hmw else float("nan"),
            "panel_ans_cos": round(float(np.mean(ans_cos_l)), 5) if ans_cos_l else float("nan"),
            "panel_rival_cos": round(float(np.mean(riv_mean_l)), 5) if riv_mean_l else float("nan"),
            "panel_rival_std": round(float(np.mean(riv_std_l)), 5) if riv_std_l else float("nan"),
            "panel_margin": round(float(np.mean(margin_l)), 5) if margin_l else float("nan"),
        }

    own_rk = _eval_mode(fixed35=False)
    f35_rk = _eval_mode(fixed35=True)
    sel_score = S3.compute_selection_score(
        own_rk["hard_mrr25"], own_rk["cho_hard_mrr25"], f35_rk["hard_mrr25"], weights=selection_weights
    )

    by_adduct = {
        str(ad): {"n_mols": int(g["molecule_key"].nunique()), "cos_term": round(float(g.groupby("molecule_key")["cos_term"].mean().mean()), 5)}
        for ad, g in vdf.groupby("adduct")
    }

    return {
        "n_spectra": int(len(vdf)),
        "n_molecules": int(len(mol_agg)),
        "cos_term_mol": round(float(mol_agg["cos_term"].mean()), 6),
        "cos_full_mol": round(float(mol_agg["cos_full"].mean()), 6),
        "cho_cos_term": round(float(mol_agg.loc[mol_agg["cho_only"], "cos_term"].mean()), 6) if mol_agg["cho_only"].any() else None,
        "steroid_terpene_cos_term": round(float(mol_agg.loc[mol_agg["is_steroid_terpene"], "cos_term"].mean()), 6) if mol_agg["is_steroid_terpene"].any() else None,
        "lipid_cos_term": round(float(mol_agg.loc[mol_agg["is_lipid"], "cos_term"].mean()), 6) if mol_agg["is_lipid"].any() else None,
        "high_mw_cos_term": round(float(mol_agg.loc[mol_agg["is_high_mw"], "cos_term"].mean()), 6) if mol_agg["is_high_mw"].any() else None,
        "by_adduct": by_adduct,
        "peaks_ge1pct": round(float(mol_agg["p1"].mean()), 2),
        "peaks_ge5pct": round(float(mol_agg["p5"].mean()), 2),
        "exp_h": round(float(mol_agg["exp_h"].mean()), 2),
        "exp_h_by_energy": S3.finalize_exp_entropy_by_energy(val_eh_sum, val_eh_cnt),
        "val_hard_mrr25": own_rk["hard_mrr25"],
        "val_hard_win": own_rk["hard_win"],
        "val_cho_hard_mrr25": own_rk["cho_hard_mrr25"],
        "val_steroid_terpene_mrr25": own_rk["steroid_terpene_mrr25"],
        "val_lipid_mrr25": own_rk["lipid_mrr25"],
        "val_high_mw_mrr25": own_rk["high_mw_mrr25"],
        "val_fixed35_hard_mrr25": f35_rk["hard_mrr25"],
        "val_fixed35_hard_win": f35_rk["hard_win"],
        "val_panel_ans_cos": own_rk["panel_ans_cos"],
        "val_panel_rival_cos": own_rk["panel_rival_cos"],
        "val_panel_rival_std": own_rk["panel_rival_std"],
        "val_panel_margin": own_rk["panel_margin"],
        "selection_score": round(float(sel_score), 6),
        "n_rank_panel": own_rk["n_panel"],
        "seconds": round(time.time() - t0, 1),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--polarity", choices=("positive", "negative"), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--table", default=None)
    ap.add_argument("--rivals", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--init", required=True)
    ap.add_argument("--anchor-ckpt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--stop-step", type=int, default=0)
    ap.add_argument("--effective-groups", type=int, default=32, help="target contrastive groups per optimizer step")
    ap.add_argument("--batch-groups", type=int, default=16, help="requested groups per microbatch (clamped safely by VRAM)")
    ap.add_argument("--grad-accum", type=int, default=0, help="explicit grad_accum (0 = auto from effective-groups & VRAM)")
    ap.add_argument("--amp-dtype", choices=("bf16", "none", "auto"), default="auto")
    ap.add_argument("--num-rivals", type=int, default=7)
    ap.add_argument("--hard-rivals", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.12)
    ap.add_argument("--lambda-rank", type=float, default=0.5)
    ap.add_argument("--lambda-recon", type=float, default=1.0)
    ap.add_argument("--lambda-anchor", type=float, default=0.5)
    ap.add_argument("--lambda-anchor-rival", type=float, default=0.2)
    ap.add_argument("--energy-dropout-mode", choices=S3.VALID_ENERGY_DROPOUT_MODES, default="off")
    ap.add_argument("--energy-dropout-35", type=float, default=0.15)
    ap.add_argument("--anchor-eval-mode", action="store_true", default=True)
    ap.add_argument("--no-anchor-eval-mode", dest="anchor_eval_mode", action="store_false")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--inten-enc-lr", type=float, default=8e-6)
    ap.add_argument("--inten-dec-lr", type=float, default=2.0e-5)
    ap.add_argument("--gate-lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--min-lr-ratio", type=float, default=0.01)
    ap.add_argument("--scale-microbatch-loss", action="store_true", default=True)
    ap.add_argument("--no-scale-microbatch-loss", dest="scale_microbatch_loss", action="store_false")
    ap.add_argument("--selection-smooth-window", type=int, default=2)
    ap.add_argument("--keep-top-k", type=int, default=3)
    ap.add_argument("--selection-weights", nargs=3, type=float, default=[0.55, 0.15, 0.30])
    # Draw weights
    ap.add_argument("--timstof-share", type=float, default=0.35)
    ap.add_argument("--cho-weight", type=float, default=3.5)
    ap.add_argument("--steroid-terpene-weight", type=float, default=2.5)
    ap.add_argument("--lipid-weight", type=float, default=2.0)
    ap.add_argument("--high-mw-weight", type=float, default=2.5)
    ap.add_argument("--large-weight", type=float, default=1.5)
    ap.add_argument("--max-struct-mult", type=float, default=8.0)
    ap.add_argument("--np-weight", type=float, default=1.5)
    ap.add_argument("--timstof-cl-weight", type=float, default=3.5)
    ap.add_argument("--pos-non-mh-timstof-boost", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--val-rank-limit", type=int, default=500)
    ap.add_argument("--val-batch", type=int, default=48)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    warnings.filterwarnings("ignore", message=".*nested tensors is in prototype.*")

    if args.table is None:
        args.table = str(V2.POS_TABLE_DIR if args.polarity == "positive" else V2.NEG_TABLE_DIR)
    if args.rivals is None:
        args.rivals = str(V2.POS_RIVALS_DIR if args.polarity == "positive" else V2.NEG_RIVALS_DIR)
    if args.out_root is None:
        args.out_root = str(V2.POS_STAGE3_DIR if args.polarity == "positive" else V2.NEG_STAGE3_DIR)

    is_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if args.amp_dtype == "auto":
        use_bf16 = bool(is_cuda and torch.cuda.is_bf16_supported())
    else:
        use_bf16 = args.amp_dtype == "bf16"
    dev_type = "cuda" if is_cuda else "cpu"

    if not is_cuda:
        torch.set_num_threads(args.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.grad_accum > 0:
        micro_g = max(1, int(args.batch_groups))
        grad_accum = int(args.grad_accum)
        vram_gb = (
            round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 1)
            if is_cuda else 0.0
        )
    else:
        micro_g, grad_accum, vram_gb = V2.resolve_vram_microbatch(
            args.effective_groups, args.batch_groups, 1, args.device, stage="stage3"
        )

    table_dir = Path(args.table)
    rivals_dir = Path(args.rivals)
    out = Path(args.out_root) / args.name
    out.mkdir(parents=True, exist_ok=True)
    adducts_meta = list(V2.POS_ADDUCTS if args.polarity == "positive" else V2.NEG_ADDUCTS)
    exp_h_lo, exp_h_hi = (5.0, 15.0) if args.polarity == "positive" else (3.0, 15.0)

    with lock(out):
        mine_rec_path = rivals_dir / "mine_record.json"
        if not mine_rec_path.exists():
            raise FileNotFoundError(f"Refusing to train without zero-leakage audit record: {mine_rec_path}")
        mrec = json.loads(mine_rec_path.read_text())
        audit = mrec.get("zero_leakage_audit", {})
        if not audit or any(v != 0 for v in audit.values()):
            raise RuntimeError(f"Refusing to train: mine_record.json audit failed: {audit}")
        V2.log(f"Verified mine_record.json zero-leakage audit: {audit}")

        cfg_doc = {
            **vars(args),
            "resolved_batch_groups": micro_g,
            "resolved_grad_accum": grad_accum,
            "resolved_effective_groups": micro_g * grad_accum,
            "use_bf16": use_bf16,
            "vram_gb": vram_gb,
        }
        if not args.resume or not (out / "config.json").exists():
            V2.write_json(cfg_doc, out / "config.json")

        df = pd.read_parquet(table_dir / "spectra.parquet")
        assert set(df["split"].unique()) <= {"train", "val"}, "Refusing to train on unexpected splits!"
        peaks_mz = np.load(table_dir / "peaks_mz.npy", mmap_mode="r")
        peaks_it = np.load(table_dir / "peaks_it.npy", mmap_mode="r")
        offsets = np.load(table_dir / "offsets.npy")

        V2.log(f"Loading Stage 3 v2 [{args.polarity}] rival store from {rivals_dir}...")
        train_store, mol_ids, va_rivals_df, pool_df = S3.load_rival_stores(rivals_dir, df)

        has_frag = (df["n_peaks_frag"] > 0).to_numpy()
        has_rival = np.array([train_store.count(int(m)) >= 1 for m in mol_ids], dtype=bool)
        train_idx = np.flatnonzero((df["split"] == "train").to_numpy() & has_frag & has_rival)
        val_idx = np.flatnonzero((df["split"] == "val").to_numpy() & has_frag)
        if args.val_limit > 0 and len(val_idx) > args.val_limit:
            rng_v = np.random.default_rng(args.seed)
            val_idx = np.sort(rng_v.choice(val_idx, size=args.val_limit, replace=False))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        probs = V2.compute_v2_draw_weights(
            train_df,
            polarity=args.polarity,
            timstof_share=args.timstof_share,
            cho_weight=args.cho_weight,
            steroid_terpene_weight=args.steroid_terpene_weight,
            lipid_weight=args.lipid_weight,
            high_mw_weight=args.high_mw_weight,
            large_weight=args.large_weight,
            max_struct_mult=args.max_struct_mult,
            np_weight=args.np_weight,
            timstof_cl_weight=args.timstof_cl_weight,
            pos_non_mh_timstof_boost=args.pos_non_mh_timstof_boost,
        )
        total_mbs = int(args.steps) * grad_accum + 64
        train_batches = S3.build_group_batch_plan(
            train_idx, train_df["heavy_atoms"].to_numpy(), probs, total_mbs, micro_g, args.seed
        )
        val_batches = S1.build_eval_batches(val_idx, df["heavy_atoms"].to_numpy()[val_idx], args.val_batch)
        rank_panel = build_val_rank_panel_v2(df, val_idx, va_rivals_df, pool_df, val_rank_limit=args.val_rank_limit, seed=args.seed)
        del pool_df, va_rivals_df
        gc.collect()

        bucket_weights = S1.effective_bucket_weights(
            train_batches, df["heavy_atoms"].to_numpy(), micro_g, S3.GROUP_SIZE_BUCKETS, scale_microbatch=args.scale_microbatch_loss
        )
        V2.log(
            f"GLACIER v2 Stage 3 [{args.polarity}] {args.name}: device={args.device} (vram={vram_gb}GB, bf16={use_bf16}), "
            f"groups={micro_g} x accum={grad_accum} (eff={micro_g * grad_accum}), "
            f"train={len(train_idx):,} rows ({train_df['molecule_key'].nunique():,} mols), "
            f"val_panel={len(rank_panel['panel_mols'])} mols ({len(rank_panel['quads_df']):,} quads)"
        )

        start_step = 0
        best_sel_score = -1e9
        best_unconstrained = -1e9
        step0_cos_term = None
        step0_cos_full = None
        resume_state = None
        anchor_ckpt_path = args.anchor_ckpt or args.init

        if args.resume:
            rpath = Path(args.resume) / "train_state.pt" if Path(args.resume).is_dir() else Path(args.resume)
            resume_state = torch.load(rpath, map_location="cpu", weights_only=False)
            local_last = rpath.parent / "last.pt"
            load_p = local_last if local_last.exists() else Path(resume_state["model_path"])
            net = TrainableGLACIER.load(load_p, device=args.device)
            start_step = int(resume_state["step"])
            best_sel_score = float(resume_state["best_sel_score"])
            best_unconstrained = float(resume_state.get("best_unconstrained", -1e9))
            step0_cos_term = resume_state.get("step0_cos_term")
            step0_cos_full = resume_state.get("step0_cos_full")
            anchor_ckpt_path = args.anchor_ckpt or resume_state.get("anchor_path", args.init)
            V2.log(f"Resumed Stage 3 {args.name} from step {start_step} (best_sel={best_sel_score:.6f})")
        else:
            net = TrainableGLACIER.load(args.init, device=args.device)

        anchor = None
        if args.lambda_anchor > 0.0 or args.lambda_anchor_rival > 0.0:
            anchor = TrainableGLACIER.load(anchor_ckpt_path, device=args.device)
            anchor.eval().requires_grad_(False)

        n_workers = int(args.workers)
        cache_max_mols = 8000
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    if int(line.split()[1]) / (1024 * 1024) < 24.0:
                        n_workers = min(n_workers, 2)
                        cache_max_mols = 2000
                    break
        except Exception:  # noqa: BLE001
            pass

        sm_arr = df["glacier_smiles"].to_numpy()
        ad_arr = df["adduct"].astype(str).to_numpy()
        inst_arr = df["instrument_class"].astype(str).to_numpy()
        en_arr = df["energy"].to_numpy(dtype=np.float64)
        pmz_arr = df["precursor_mz"].to_numpy(dtype=np.float64)
        is_merged_arr = df["is_merged"].to_numpy(dtype=bool) if "is_merged" in df.columns else None

        stop_target = args.stop_step if args.stop_step > 0 else args.steps
        start_mb = start_step * grad_accum
        stop_mb = stop_target * grad_accum
        remaining_batches = train_batches[start_mb : min(len(train_batches), stop_mb + 32)]

        train_ds = Stage3V2GroupDataset(
            table_dir, remaining_batches, sm_arr, ad_arr, mol_ids, inst_arr, en_arr, pmz_arr,
            train_store, net.inten_instruments,
            num_rivals=args.num_rivals, hard_rivals=args.hard_rivals,
            energy_dropout_35=args.energy_dropout_35, energy_dropout_mode=args.energy_dropout_mode,
            is_merged=is_merged_arr, seed=args.seed, start_microbatch=start_mb, cache_max_mols=cache_max_mols,
        )
        val_ds = V2ValBatchDataset(val_batches, sm_arr, ad_arr, inst_arr, en_arr, net.inten_instruments)
        rank_ds = SimpleQuadDataset(rank_panel["quads_df"], args.val_batch, net.inten_instruments)

        pin_mem = is_cuda
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=4 if n_workers else None, persistent_workers=bool(n_workers), pin_memory=pin_mem,
            generator=torch.Generator().manual_seed(args.seed),
        )
        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=2 if n_workers else None, persistent_workers=False, pin_memory=pin_mem,
            generator=torch.Generator().manual_seed(args.seed),
        )
        rank_loader = torch.utils.data.DataLoader(
            rank_ds, batch_size=None, shuffle=False, num_workers=n_workers,
            prefetch_factor=2 if n_workers else None, persistent_workers=False, pin_memory=pin_mem,
            generator=torch.Generator().manual_seed(args.seed),
        )

        opt, params = S3.make_stage3_optimizer(
            net,
            inten_enc_lr=args.inten_enc_lr,
            inten_dec_lr=args.inten_dec_lr,
            gate_lr=args.gate_lr,
            weight_decay=args.weight_decay,
        )
        base_lrs = [g["lr"] for g in opt.param_groups]
        if resume_state is not None:
            opt.load_state_dict(resume_state["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor) and k != "step":
                        st[k] = v.to(args.device)

        sel_weights = tuple(float(w) for w in args.selection_weights)
        smoother = S1.SelectionSmoother.from_state_dict(
            resume_state.get("selection_smoother") if resume_state else None,
            default_window=args.selection_smooth_window,
        )
        top_k_mgr = S1.TopKCheckpointManager.from_state_dict(
            out,
            resume_state.get("top_k_manager") if resume_state else None,
            default_k=args.keep_top_k,
        )

        net.dropout(True)
        log_path = out / "log.jsonl"
        t0 = time.time()

        def write_log(rec: dict) -> None:
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if start_step == 0:
            vres = evaluate_validation_stage3_v2(
                net, val_loader, rank_panel, rank_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
            )
            best_sel_score = float(vres["selection_score"])
            best_unconstrained = best_sel_score
            step0_cos_term = float(vres["cos_term_mol"])
            step0_cos_full = float(vres["cos_full_mol"])
            V2.log(f"step 0 val: {json.dumps(vres)}")
            write_log({"step": 0, "seconds": round(time.time() - t0, 1), "val": vres, "bucket_weights": bucket_weights})
            meta0 = {"step": 0, "val": vres, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
            net.save(out / "step_0.pt", meta0)
            net.save(out / "best.pt", meta0)
            net.save(out / "best_unconstrained.pt", meta0)

        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        # Restore RNG states AFTER anchor/model/optimizer/DataLoader setup so nothing clobbers them
        if resume_state is not None:
            if "torch_rng_state" in resume_state:
                torch.set_rng_state(resume_state["torch_rng_state"])
            if is_cuda and "cuda_rng_state_all" in resume_state and len(resume_state["cuda_rng_state_all"]) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(resume_state["cuda_rng_state_all"])

        acc_rank = acc_recon = acc_ap = acc_an = acc_tot = 0.0
        acc_pos = acc_rm = acc_rx = acc_rstd = acc_p0 = acc_win = acc_top1 = acc_gn = 0.0
        acc_gn_rank = acc_gn_recon = acc_gn_anc = 0.0
        acc_mod_enc = acc_mod_dec = acc_mod_gate = 0.0
        acc_clipped = acc_comp_n = acc_mb = acc_opt_steps = 0
        exp_h_sum: dict[str, float] = {}
        exp_h_cnt: dict[str, int] = {}
        t_last = time.time()

        opt.zero_grad(set_to_none=True)
        mb_in_step = 0
        cur_step = start_step

        for item in train_loader:
            if item is None:
                continue
            batch = to_device(item["batch"], args.device)
            group_ids = item["group_ids"].to(args.device, non_blocking=True)
            group_offsets = item["group_offsets"]
            cut_bin = item["cut_bin"].to(args.device, non_blocking=True)[group_ids]
            tgt_bin = item["tgt_bin"].to(args.device, non_blocking=True)[group_ids]
            tgt_w = item["tgt_w"].to(args.device, non_blocking=True)[group_ids]

            with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=use_bf16):
                prop = net.proposals(batch)
                masses, inten, valid_pos, _ = net.spectrum_rows(batch, prop=prop)

            # Strict FP32 contrastive + recon + anchor losses outside autocast
            inten_f = inten.float()
            prop_fp32 = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v) for k, v in prop.items()}
            scores = S3.fragment_cosine_sim(masses, inten_f, valid_pos, cut_bin, tgt_bin, tgt_w)
            rank_loss, rdiag = S3.contrastive_group_loss(scores, group_offsets, tau=args.tau)
            pos_idx = group_offsets[:-1].to(args.device, non_blocking=True)
            recon_loss = (1.0 - scores[pos_idx]).mean()
            anc_pos, anc_neg = S3.compute_stage3_anchor(
                net, anchor, batch, prop_fp32, pos_idx, inten_f, valid_pos, anchor_eval_mode=args.anchor_eval_mode
            )

            rank_term = args.lambda_rank * rank_loss
            recon_term = args.lambda_recon * recon_loss
            anchor_term = args.lambda_anchor * anc_pos + args.lambda_anchor_rival * anc_neg
            total_loss = rank_term + recon_term + anchor_term
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite loss at step {cur_step + 1}: {total_loss.item()}")

            mb_weight = S1.microbatch_loss_scale(
                int(rdiag["n_groups"]), micro_g, grad_accum=grad_accum, enabled=args.scale_microbatch_loss
            )

            will_step = (mb_in_step + 1) >= grad_accum
            next_step = cur_step + 1
            if will_step and (next_step % args.log_every == 0 or next_step == args.steps or next_step == stop_target):
                scale_full = S1.microbatch_loss_scale(
                    int(rdiag["n_groups"]), micro_g, grad_accum=1, enabled=args.scale_microbatch_loss
                )
                comp_gn = S3.compute_component_grad_norms(
                    rank_term * scale_full if args.lambda_rank != 0.0 else None,
                    recon_term * scale_full if args.lambda_recon != 0.0 else None,
                    anchor_term * scale_full if (anchor is not None and (args.lambda_anchor != 0.0 or args.lambda_anchor_rival != 0.0)) else None,
                    params,
                )
                acc_gn_rank += comp_gn["grad_norm_rank"]
                acc_gn_recon += comp_gn["grad_norm_recon"]
                acc_gn_anc += comp_gn["grad_norm_anchor"]
                acc_comp_n += 1

            (total_loss * mb_weight).backward()

            with torch.no_grad():
                S3.accumulate_exp_entropy_by_energy(
                    exp_h_sum, exp_h_cnt, inten_f[pos_idx], valid_pos[pos_idx], batch["collision_engs"][pos_idx]
                )

            acc_rank += float(rank_loss.detach().item())
            acc_recon += float(recon_loss.detach().item())
            acc_ap += float(anc_pos.detach().item())
            acc_an += float(anc_neg.detach().item())
            acc_tot += float(total_loss.detach().item())
            acc_pos += rdiag["pos_cos"]
            acc_rm += rdiag["rival_mean_cos"]
            acc_rx += rdiag["rival_max_cos"]
            acc_rstd += rdiag["rival_std"]
            acc_p0 += rdiag["p0_mean"]
            acc_win += rdiag["group_win"]
            acc_top1 += rdiag["group_top1"]
            acc_mb += 1
            mb_in_step += 1

            if mb_in_step < grad_accum:
                continue

            cur_step += 1
            sc = S1.lr_scale(cur_step, args.warmup, args.steps, min_lr_ratio=args.min_lr_ratio)
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * sc

            mod_gn = S3.module_grad_norms(net)
            acc_mod_enc += mod_gn["inten_root_module"]
            acc_mod_dec += mod_gn["inten_decoder"]
            acc_mod_gate += mod_gn["gate"]

            gn = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item())
            if gn > float(args.grad_clip):
                acc_clipped += 1
            opt.step()
            opt.zero_grad(set_to_none=True)
            net.clamp_gates_()
            mb_in_step = 0
            acc_gn += gn
            acc_opt_steps += 1

            if cur_step % args.log_every == 0 or cur_step == args.steps or cur_step == stop_target:
                el = time.time() - t_last
                denom_mb = max(1, acc_mb)
                denom_st = max(1, acc_opt_steps)
                denom_cp = max(1, acc_comp_n)
                gs = net.gate_summary()
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if is_cuda else 0.0
                mod_dict = {
                    "inten_root_module": round(acc_mod_enc / denom_st, 4),
                    "inten_decoder": round(acc_mod_dec / denom_st, 4),
                    "gate": round(acc_mod_gate / denom_st, 4),
                }
                rec = {
                    "step": cur_step,
                    "seconds": round(time.time() - t0, 1),
                    "sec_per_step": round(el / denom_st, 4),
                    "lr_scale": round(sc, 6),
                    "loss": round(acc_tot / denom_mb, 5),
                    "rank_loss": round(acc_rank / denom_mb, 5),
                    "recon_loss": round(acc_recon / denom_mb, 5),
                    "anchor_pos": round(acc_ap / denom_mb, 5),
                    "anchor_neg": round(acc_an / denom_mb, 5),
                    "pos_cos": round(acc_pos / denom_mb, 4),
                    "rival_mean_cos": round(acc_rm / denom_mb, 4),
                    "rival_max_cos": round(acc_rx / denom_mb, 4),
                    "rival_std": round(acc_rstd / denom_mb, 4),
                    "p0_mean": round(acc_p0 / denom_mb, 4),
                    "group_win": round(acc_win / denom_mb, 4),
                    "group_top1": round(acc_top1 / denom_mb, 4),
                    "grad_norm": round(acc_gn / denom_st, 4),
                    "clip_rate": round(acc_clipped / float(denom_st), 4),
                    "grad_norm_rank": round(acc_gn_rank / denom_cp, 4),
                    "grad_norm_recon": round(acc_gn_recon / denom_cp, 4),
                    "grad_norm_anchor": round(acc_gn_anc / denom_cp, 4),
                    "grad_norm_modules": mod_dict,
                    "exp_h_by_energy": S3.finalize_exp_entropy_by_energy(exp_h_sum, exp_h_cnt),
                    "peak_vram_mb": peak_mb,
                    **gs,
                }
                V2.log(
                    f"step {cur_step}/{args.steps}: tot={rec['loss']:.4f} rank={rec['rank_loss']:.4f} "
                    f"rec={rec['recon_loss']:.4f} anc=({rec['anchor_pos']:.4f},{rec['anchor_neg']:.4f}) "
                    f"cos=({rec['pos_cos']:.3f} vs {rec['rival_mean_cos']:.3f} std={rec['rival_std']:.3f}) "
                    f"win={rec['group_win']:.3f} gn={rec['grad_norm']:.2f}(clip={rec['clip_rate']:.2f}) "
                    f"{rec['sec_per_step']:.3f}s/st vram={peak_mb:.0f}MB"
                )
                write_log(rec)
                acc_rank = acc_recon = acc_ap = acc_an = acc_tot = 0.0
                acc_pos = acc_rm = acc_rx = acc_rstd = acc_p0 = acc_win = acc_top1 = acc_gn = 0.0
                acc_gn_rank = acc_gn_recon = acc_gn_anc = 0.0
                acc_mod_enc = acc_mod_dec = acc_mod_gate = 0.0
                acc_clipped = acc_comp_n = acc_mb = acc_opt_steps = 0
                exp_h_sum.clear()
                exp_h_cnt.clear()
                t_last = time.time()

            is_eval_step = (cur_step % args.eval_every == 0) or (cur_step == args.steps)
            is_stop_step = cur_step >= stop_target
            meta_s = None
            if is_eval_step:
                vres = evaluate_validation_stage3_v2(
                    net, val_loader, rank_panel, rank_loader, df, peaks_mz, peaks_it, offsets, args.device, selection_weights=sel_weights
                )
                raw_sel = float(vres.get("selection_score", float("nan")))
                sel = smoother.update(raw_sel)
                vres["selection_score_raw"] = round(raw_sel, 6) if np.isfinite(raw_sel) and raw_sel > S1.INVALID_SCORE_SENTINEL else None
                vres["selection_score_smooth"] = round(sel, 6) if np.isfinite(sel) else None
                guard_ok = (
                    (step0_cos_term is None or float(vres["cos_term_mol"]) >= step0_cos_term - 0.015)
                    and (step0_cos_full is None or float(vres["cos_full_mol"]) >= step0_cos_full - 0.020)
                    and (exp_h_lo <= float(vres["exp_h"]) <= exp_h_hi)
                )
                is_best = bool(guard_ok and np.isfinite(sel) and sel > best_sel_score)
                is_best_unc = bool(np.isfinite(sel) and sel > best_unconstrained)
                meta_s = {"step": cur_step, "val": vres, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
                if is_best:
                    best_sel_score = sel
                    net.save(out / "best.pt", meta_s)
                if is_best_unc:
                    best_unconstrained = sel
                    net.save(out / "best_unconstrained.pt", meta_s)
                if guard_ok:
                    top_k_mgr.record(net, cur_step, sel, meta_s)
                V2.log(
                    f"step {cur_step} val (best={is_best}, guard={guard_ok}): "
                    f"sel={sel:.5f} mrr={vres['val_hard_mrr25']:.4f} f35={vres['val_fixed35_hard_mrr25']:.4f} "
                    f"ster={vres['val_steroid_terpene_mrr25']} lip={vres['val_lipid_mrr25']} "
                    f"hmw={vres['val_high_mw_mrr25']} cos={vres['cos_term_mol']:.4f} exp_h={vres['exp_h']:.2f}"
                )
                write_log({
                    "step": cur_step, "seconds": round(time.time() - t0, 1),
                    "val": vres, "guard_ok": guard_ok, "is_best": is_best, "is_best_unc": is_best_unc,
                })

            if is_eval_step or is_stop_step:
                if meta_s is None:
                    meta_s = {"step": cur_step, "config": cfg_doc, "polarity": args.polarity, "adducts": adducts_meta}
                net.save(out / "last.pt", meta_s)
                state_tmp = out / "train_state.pt.tmp"
                state_payload = {
                    "step": cur_step,
                    "best_sel_score": best_sel_score,
                    "best_unconstrained": best_unconstrained,
                    "step0_cos_term": step0_cos_term,
                    "step0_cos_full": step0_cos_full,
                    "selection_smoother": smoother.state_dict(),
                    "top_k_manager": top_k_mgr.state_dict(),
                    "model_path": str(out / "last.pt"),
                    "anchor_path": str(anchor_ckpt_path),
                    "optimizer_state": opt.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                }
                if is_cuda:
                    state_payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
                torch.save(state_payload, state_tmp)
                state_tmp.rename(out / "train_state.pt")

            if is_stop_step:
                break


if __name__ == "__main__":
    main()
