"""Standalone molecule-grouped sampler and raw-peak collate prototype (no model code).

Eight real and eight simulated molecules receive paired draws of V, giving EXACT
50:50 real/sim view counts in every microbatch. Molecules are distinct across all
16 groups. Short view pools use explicit replacement; this is reported, not
mislabelled as additional acquisitions. Hard-negative short slates are padded
with -1 plus a false mask, never with leaked or different-formula molecules.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pyarrow.parquet as pq

ADDUCTS=("[M+H]+","[M+Na]+","[M+K]+","[M+NH4]+","[M-H2O+H]+","[M-2H2O+H]+",
         "[M-H]-","[M+CH2O2-H]-","[M+Cl]-","[M-H2O-H]-")
ADDUCT_IDS={a:i for i,a in enumerate(ADDUCTS)}

V_PROBS = np.array([0.20, 0.35, 0.30, 0.15], dtype=np.float64)


@dataclass
class PeakStore:
    mol: np.ndarray
    mz: np.ndarray
    inten: np.ndarray
    offsets: np.ndarray
    adduct: np.ndarray
    styled: bool = False
    precursor: np.ndarray | None = None
    ce: np.ndarray | None = None
    stepped: np.ndarray | None = None

    @classmethod
    def load(cls, path, *, sodium_only=False):
        table = pq.read_table(path, filters=[("adduct", "==", "[M+Na]+")] if sodium_only else None,
                              use_threads=False).combine_chunks()
        arrays = []
        for col in ("mz", "inten"):
            a = table[col].chunk(0)
            arrays.append((a.values.to_numpy(zero_copy_only=False), a.offsets.to_numpy()))
        assert np.array_equal(arrays[0][1], arrays[1][1])
        styled = (table.schema.metadata or {}).get(b"already_styled") == b"true"
        if sodium_only and not styled:
            raise ValueError("T25 must carry already_styled=true")
        return cls(table["mol_idx"].to_numpy(), arrays[0][0], arrays[1][0], arrays[0][1],
                   np.array(table["adduct"].to_pylist()), styled, table["precursor_mz"].to_numpy(),
                   table["ce_ev"].to_numpy(), table["is_stepped_ce"].to_numpy())


def row_index(mol):
    order = np.argsort(mol, kind="stable")
    unique, starts = np.unique(mol[order], return_index=True)
    return {int(k): order[a:b] for k, a, b in zip(unique, starts, np.r_[starts[1:], len(order)])}


class MultiViewBatchSampler:
    def __init__(self, real, sim, t25, hard_negatives, valid_molecules, *, k=4, seed=20261206):
        if k not in (4, 8):
            raise ValueError("K must be 4 or 8")
        if len(t25.mol) and (not t25.styled or set(t25.adduct)!={"[M+Na]+"}):
            raise ValueError("T25 source must be Na-only and already styled")
        self.valid_molecules=frozenset(valid_molecules)
        self.stores = [real, sim, t25]
        self.indices = [row_index(x.mol) for x in self.stores]
        self.real_ids = np.array(sorted(set(self.indices[0]) & set(valid_molecules)))
        self.sim_ids = np.array(sorted(set(self.indices[1]) & set(valid_molecules)))
        if len(self.real_ids) < 16 or len(self.sim_ids) < 16:
            raise ValueError("need enough distinct real/sim molecules")
        self.hard = hard_negatives
        self.k = k
        self.rng = np.random.default_rng(seed)

    def sample(self):
        rng = self.rng
        real_ids = rng.choice(self.real_ids, 8, replace=False)
        sim_ids = []
        used = set(real_ids)
        while len(sim_ids) < 8:
            mid = int(rng.choice(self.sim_ids))
            if mid not in used:
                sim_ids.append(mid)
                used.add(mid)
        counts = rng.choice(np.arange(1, 5), size=8, p=V_PROBS)
        # Pair count draws across source groups: exact 50:50, still marginal P(V).
        n_sim = int(counts.sum())
        t25_budget = n_sim // 10
        groups = []
        for source, mids in [(0, real_ids), (1, sim_ids)]:
            for i, mid in enumerate(mids):
                mid, v = int(mid), int(counts[i])
                rows = self.indices[source][mid]
                selected = rng.choice(rows, v, replace=len(rows) < v)
                views = [(source, int(r)) for r in selected]
                if source == 1 and t25_budget > 0 and mid in self.indices[2]:
                    views[-1] = (2, int(rng.choice(self.indices[2][mid])))
                    t25_budget -= 1
                negative_ids = self.hard.sample_for_mol(mid, self.k, rng)
                if len(set(negative_ids))!=len(negative_ids) or any(x==mid or x not in self.valid_molecules for x in negative_ids):
                    raise ValueError("negative slate violates verified molecule allowlist")
                groups.append({"mol_idx": mid, "views": views, "negatives": negative_ids,
                               "small_slate": len(negative_ids) < self.k,
                               "repeated_views": len(views)-len(set(views))})
        rng.shuffle(groups)
        return groups


def collate_multiview(groups, stores, k, *, max_peaks=64):
    """Collate raw spectra to contiguous arrays; graph/token feature work is separate.

    Already-styled rows never request PG-01. PG-02 denotes assignment dropout,
    and preserves every measured mass/intensity in these raw arrays.
    """
    if len({g["mol_idx"] for g in groups}) != len(groups):
        raise ValueError("microbatch contains duplicate molecule groups")
    n = sum(len(g["views"]) for g in groups)
    mz = np.zeros((n, max_peaks), np.float32)
    inten = np.zeros_like(mz)
    mask = np.zeros((n, max_peaks), bool)
    molecule = np.empty(n, np.int32)
    group_id = np.empty(n, np.int32)
    source_id = np.empty(n, np.int8)
    needs_pg01 = np.zeros(n, bool)
    adduct_id=np.full(n,-1,np.int8)
    precursor=np.zeros(n,np.float32)
    ce=np.full(n,-1,np.float32)
    stepped=np.zeros(n,bool)
    negatives = np.full((len(groups), k), -1, np.int32)
    negative_mask = np.zeros_like(negatives, bool)
    offsets = [0]
    j = 0
    for gi, g in enumerate(groups):
        ns = g["negatives"]
        negatives[gi, :len(ns)] = ns
        negative_mask[gi, :len(ns)] = True
        for source, row in g["views"]:
            store = stores[source]
            lo, hi = int(store.offsets[row]), int(store.offsets[row+1])
            m, it = store.mz[lo:hi], store.inten[lo:hi]
            ok = np.isfinite(m) & np.isfinite(it) & (m > 0) & (it > 0)
            m, it = m[ok], it[ok]
            if len(m) > max_peaks:
                keep = np.argpartition(it, -max_peaks)[-max_peaks:]
                m, it = m[keep], it[keep]
            order = np.argsort(m)
            p = len(m)
            mz[j, :p] = m[order]
            if p:
                inten[j, :p] = it[order] / it.max()
            mask[j, :p] = True
            molecule[j], group_id[j], source_id[j] = g["mol_idx"], gi, source
            needs_pg01[j] = source != 0 and not store.styled
            adduct_id[j]=ADDUCT_IDS.get(str(store.adduct[row]),-1)
            if store.precursor is not None:
                precursor[j]=store.precursor[row]
            if store.ce is not None:
                ce[j]=store.ce[row]
            if store.stepped is not None:
                stepped[j]=store.stepped[row]
            j += 1
        offsets.append(j)
    return {"mz": mz, "inten": inten, "peak_mask": mask, "mol_idx": molecule,
            "group_id": group_id, "source_id": source_id, "needs_pg01": needs_pg01,
            "adduct_id":adduct_id,"precursor_mz":precursor,"ce_ev":ce,"is_stepped_ce":stepped,
            "group_offsets": np.array(offsets, np.int32), "negative_mol_idx": negatives,
            "negative_mask": negative_mask}
