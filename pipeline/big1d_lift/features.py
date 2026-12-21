"""Spectrum featurizer, multi-view collation, and EvalPack reader (clean port from Big 1D v3, no RDKit)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pipeline.big1d_lift import tokenizer as T

MAX_PEAKS = 128
PREC_MARGIN_DA = 1.5
MAX_COUNT = 255
MAX_TARGET_TOKENS = 202
MAX_VIEWS = 6
PEAK_BUDGET = 256
MIN_PEAKS_PER_VIEW = 32
ADDUCT_VOCAB: tuple[str, ...] = (
    "<unk>", "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+",
    "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-",
)
N_CE_BUCKETS = 13
POL_UNK, POL_NEG, POL_POS = 0, 1, 2
SIM_FLAGS: tuple[str, ...] = ("<unk>", "measured", "simulated")
MONO = {
    "C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956,
    "P": 30.97376163, "S": 31.97207100, "F": 18.99840322, "Cl": 34.96885268,
    "Br": 78.9183371, "I": 126.904473,
}
MASSES = np.asarray([MONO[e] for e in T.ELEMENTS], np.float64)
N_COUNTS = 28
N_MACCS = 167


@dataclass
class Spectrum:
    mz: np.ndarray
    it: np.ndarray
    prec: float
    adduct: int = 0
    pol: int = POL_UNK
    ce: int = 0
    instrument: int = 0
    source: int = 0
    sim: int = 0

    @staticmethod
    def empty() -> "Spectrum":
        return Spectrum(np.zeros(0, np.float32), np.zeros(0, np.float32), 0.0)


def top_peaks(mz: np.ndarray, it: np.ndarray, prec: float, k: int = MAX_PEAKS) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    keep = (mz > 0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    if prec > 0:
        keep &= mz < prec - PREC_MARGIN_DA
    mz, it = mz[keep], it[keep]
    if len(mz) > k:
        o = np.argsort(-it, kind="stable")[:k]
        mz, it = mz[o], it[o]
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if len(it):
        it = it / it.max()
    return mz.astype(np.float32), it.astype(np.float32)


def merge_views(specs: Sequence[Spectrum], k: int = MAX_PEAKS, tol_da: float = 0.01) -> Spectrum:
    specs = [s for s in specs if len(s.mz)]
    if not specs:
        return Spectrum.empty()
    if len(specs) == 1:
        return specs[0]
    mz = np.concatenate([s.mz for s in specs]).astype(np.float64)
    it = np.concatenate([s.it for s in specs]).astype(np.float64)
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    out_mz, out_it = [mz[0]], [it[0]]
    for m, i in zip(mz[1:], it[1:]):
        if m - out_mz[-1] <= tol_da:
            if i > out_it[-1]:
                out_mz[-1], out_it[-1] = m, i
        else:
            out_mz.append(m)
            out_it.append(i)
    s0 = specs[0]
    pm, pi = top_peaks(np.asarray(out_mz), np.asarray(out_it), s0.prec, k)
    return Spectrum(pm, pi, s0.prec, s0.adduct, s0.pol, 12 if s0.ce else 0, s0.instrument, s0.source, s0.sim)


def peaks_per_view(n_views: int, budget: int = PEAK_BUDGET) -> int:
    return int(min(MAX_PEAKS, max(MIN_PEAKS_PER_VIEW, budget // max(1, int(n_views)))))


def neutral_mass(counts: Sequence[int]) -> float:
    return float(np.dot(np.asarray(counts, np.float64), MASSES))


def featurize(spec: Spectrum, f_target: Sequence[int]) -> dict[str, Any]:
    ft = np.asarray(f_target, np.int64)
    mz = np.asarray(spec.mz, np.float32)[:MAX_PEAKS]
    it = np.asarray(spec.it, np.float32)[:MAX_PEAKS]
    rank = np.zeros(len(it), np.int64)
    if len(it):
        rank[np.argsort(-it, kind="stable")] = np.arange(len(it))
    return {
        "f_target": np.clip(ft, 0, MAX_COUNT),
        "scalars": np.asarray([T.rdbe(ft) / 10.0, neutral_mass(ft) / 500.0, float(ft.sum()) / 100.0], np.float32),
        "mz": mz,
        "it": it,
        "rank": rank,
        "prec": np.float32(spec.prec),
        "meta": np.asarray([spec.adduct, spec.pol, spec.ce, spec.instrument, spec.source, spec.sim], np.int64),
        "present": bool(len(mz) > 0),
    }


def featurize_multi(specs: Sequence[Spectrum], f_target: Sequence[int], max_views: int = MAX_VIEWS) -> dict[str, Any]:
    views = [s for s in specs if len(s.mz)][:max_views]
    k = peaks_per_view(len(views))
    mzs, its, ranks, pv, pp, vmeta, vprec = [], [], [], [], [], [], []
    for v, s in enumerate(views):
        mz, it = (
            top_peaks(s.mz, s.it, s.prec, k)
            if len(s.mz) > k
            else (np.asarray(s.mz, np.float32), np.asarray(s.it, np.float32))
        )
        r = np.zeros(len(it), np.int64)
        r[np.argsort(-it, kind="stable")] = np.arange(len(it))
        mzs.append(mz)
        its.append(it)
        ranks.append(r)
        pv.append(np.full(len(mz), v, np.int64))
        pp.append(np.full(len(mz), s.prec, np.float32))
        vmeta.append([s.adduct, s.pol, s.ce, s.instrument, s.source, s.sim])
        vprec.append(s.prec)
    first = views[0] if views else Spectrum.empty()
    ex = featurize(first, f_target)
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    ex.update(
        mz=cat(mzs, np.float32),
        it=cat(its, np.float32),
        rank=cat(ranks, np.int64),
        pview=cat(pv, np.int64),
        pprec=cat(pp, np.float32),
        vmeta=np.asarray(vmeta, np.int64).reshape(-1, 6),
        vprec=np.asarray(vprec, np.float32),
        present=bool(views),
    )
    return ex


def collate(examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    import torch

    B = len(examples)
    npk = max(1, max(len(e["mz"]) for e in examples))

    def pad(key: str, L: int, dtype, fill: int = 0) -> np.ndarray:
        out = np.full((B, L), fill, dtype)
        for i, e in enumerate(examples):
            v = e[key]
            out[i, : len(v)] = v
        return out

    b: dict[str, Any] = {
        "f_target": torch.from_numpy(np.stack([e["f_target"] for e in examples]).astype(np.int64)),
        "scalars": torch.from_numpy(np.stack([e["scalars"] for e in examples]).astype(np.float32)),
        "mz": torch.from_numpy(pad("mz", npk, np.float32)),
        "it": torch.from_numpy(pad("it", npk, np.float32)),
        "rank": torch.from_numpy(pad("rank", npk, np.int64)),
        "peak_mask": torch.from_numpy(np.stack([np.arange(npk) < len(e["mz"]) for e in examples])),
        "prec": torch.tensor([float(e["prec"]) for e in examples], dtype=torch.float32),
        "meta": torch.from_numpy(np.stack([e["meta"] for e in examples]).astype(np.int64)),
        "present": torch.tensor([bool(e["present"]) for e in examples]),
    }
    if all("vmeta" in e for e in examples):
        nv = max(1, max(len(e["vmeta"]) for e in examples))
        vmeta = np.zeros((B, nv, 6), np.int64)
        vprec = np.zeros((B, nv), np.float32)
        for i, e in enumerate(examples):
            vmeta[i, : len(e["vmeta"])] = e["vmeta"]
            vprec[i, : len(e["vprec"])] = e["vprec"]
        b.update(
            pview=torch.from_numpy(pad("pview", npk, np.int64)),
            pprec=torch.from_numpy(pad("pprec", npk, np.float32)),
            vmeta=torch.from_numpy(vmeta),
            vprec=torch.from_numpy(vprec),
            vmask=torch.from_numpy(np.stack([np.arange(nv) < len(e["vmeta"]) for e in examples])),
        )
    return b


class EvalPack:
    def __init__(self, d: Path):
        self.dir = Path(d)
        self.rows = pd.read_parquet(self.dir / "rows.parquet")
        self.queries = pd.read_parquet(self.dir / "queries.parquet")
        z = np.load(self.dir / "spectra.npz", allow_pickle=False)
        self.mz, self.it, self.off, self.meta, self.prec = z["mz"], z["it"], z["off"], z["meta"], z["prec"]

    def spectrum(self, sid: int) -> Spectrum:
        if sid < 0:
            return Spectrum.empty()
        a, b = int(self.off[sid]), int(self.off[sid + 1])
        ad, pol, ce, ins, src, sim = (int(x) for x in self.meta[sid])
        return Spectrum(self.mz[a:b], self.it[a:b], float(self.prec[sid]), ad, pol, ce, ins, src, sim)

    def query_views(self, row) -> list[Spectrum]:
        ids = [int(row.best_spec)] + [int(s) for s in list(row.spec_ids) if int(s) != int(row.best_spec)]
        return [sp for sp in (self.spectrum(i) for i in ids if i >= 0) if len(sp.mz)]

    def query_spectrum(self, row, views: str = "best") -> Spectrum:
        best = self.spectrum(int(row.best_spec))
        if views == "best" or best.prec == 0:
            return best
        others = [
            self.spectrum(int(s))
            for s in list(row.spec_ids)
            if int(s) != int(row.best_spec)
            and int(self.meta[int(s)][1]) == best.pol
            and int(self.meta[int(s)][0]) == best.adduct
            and int(self.meta[int(s)][5]) == best.sim
        ]
        return merge_views([best] + others)


def query_tasks(pack: EvalPack, qid: int, rows_by_q: dict, formulas: int, views: str):
    """Return (spectra, unique_formulas, per_regime_formula_ranks)."""
    per_regime: dict[str, list[tuple[str, int]]] = {}
    uniq: list[str] = []
    spec: Any = [] if views == "all" else Spectrum.empty()
    for r in rows_by_q.get(qid, []):
        spec = pack.query_views(r) if views == "all" else pack.query_spectrum(r, views)
        fl = [f for f in list(r.blind_formulas)[:formulas] if T.parse_formula(f) is not None]
        per_regime[r.regime] = [(f, i + 1) for i, f in enumerate(fl)]
        for f in fl:
            if f not in uniq:
                uniq.append(f)
    return spec, uniq, per_regime
