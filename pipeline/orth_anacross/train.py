"""AnaCross trainer: anchor-free slates + measured close-isomer pairs + twin swap + donor-null calibration + blind twin.

Each step holds `--batch-slates` slates (K in [4, 8], padded to 8) and `--batch-pairs` measured pairs (two entries per
pair, K = 2). The loss, on the comparative logit z = real - blind (zero-meaned per slate):

  L = CE_slate(z) + w_pair * CE_pair(z) + lambda_twin * softplus(margin - T)
      + lambda_null * mean(z_donor^2) + lambda_blind * (KL(uniform || softmax(blind)) + 0.1 * mean(blind^2))

  - twin swap T = z(A|s_A) + z(B|s_B) - z(A|s_B) - z(B|s_A) over the measured pairs;
  - donor-null calibration: every slate is scored a second time under a donor query spectrum q_donor (a training
    answer spectrum of the same polarity, a different formula and |neutral mass difference| <= 15 Da, the P1 donor
    rule; any-mass same-polarity different-formula when no such spectrum exists), z_donor = real(q_donor) -
    blind(q_donor), and mean(z_donor^2) over the valid members is penalized: a candidate's score must not rise with
    any spectrum merely because its relatives are dense or well measured (the coverage bias of F7-AnalogueDiff);
  - the blind penalty keeps the spectrum-free pathway uninformative.

Cross-slate relative masking (`xset`): a relative whose identity (ik14 or key) equals that of ANY member of the slate is
dropped before the first M = 8 relatives are kept (the evaluation rule, where every member of the molecule's set is
excluded). Slates whose answer has only enveda-180 spectra are capped at 25% of the slates of every batch, acyclic
pairs at 25% of the pairs. Each conditioning field (adduct, polarity, collision energy) of the query is replaced by its
unknown index with probability 0.1 (`COND_DROP_P`); the relative's spectrum is still chosen by the true polarity.

Exact resume: the batch of step t is a pure function of (seed, t) (counter-based numpy generator). Checkpoints hold
weights, optimizer, scheduler, the step and the torch RNG states; every checkpoint gets a `<ckpt>.record.json` that
`pipeline/model_health.py` checks. Telemetry lines match `pipeline/colab_job.py:parse_training_step_timings`; the
trainer projects compute units at step 100 of each segment and every 250 steps after and exits (code 3) above
1.25 x --max-cu-budget.

    .venv/bin/python -I -u pipeline/orth_anacross/train.py --pack build/orth_anacross/pack_anacross --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

from pipeline.colab_job import project_cu_from_step_timings  # noqa: E402
from pipeline.orth_anacross import common as C  # noqa: E402
from pipeline.orth_anacross.model import AnaCross, AnaCrossConfig, health_record, snapshot  # noqa: E402

ACYCLIC_CAP = 0.25
E180_CAP = 0.25
COND_DROP_P = 0.10
DONOR_MAX_DMASS = 15.0
CU_ABORT_FACTOR = 1.25
EXIT_CU_ABORT = 3
EXIT_WALL = 4
CKPT_FORMAT = "orth_anacross_ckpt/v1"
K_SLATE = 8


def log(msg: str) -> None:
    print(msg, flush=True)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        z = np.load(fh, allow_pickle=False)
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- stores


class Stores:
    """The arrays `make_batch` collates from: `q` query spectra, `rspec` relative spectra, `rel` relatives (mass,
    elements, identity hashes, visible spectrum count, enveda-180-only flag, representative positive / negative spectrum
    ids into `rspec`), `cand` candidates (canonical key, mass, elements, identity hashes, stored relative ids [N, S] into
    `rel` (-1 none) and their Tanimotos [N, S, 4])."""

    def __init__(self, q: dict[str, np.ndarray], rspec: dict[str, np.ndarray], rel: dict[str, np.ndarray],
                 cand: dict[str, np.ndarray]) -> None:
        self.q, self.rspec, self.rel, self.cand = q, rspec, rel, cand


class PackData(Stores):
    """The pack (allow_pickle=False everywhere). No RDKit at training time."""

    def __init__(self, pack_dir: str | Path) -> None:
        self.dir = Path(pack_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        an = _load_npz(self.dir / "anacross.npz")
        self.formulas = an.pop("formula_table").astype(str)
        spec = _load_npz(self.dir / "spectra.npz")
        rspec = _load_npz(self.dir / "rel_spectra.npz")
        rel = {"mass": an["rel_mass"], "elem": an["rel_elem"], "idh": an["rel_idh"], "nspec": an["rel_nspec"],
               "e180": an["rel_e180"], "sp_pos": an["rel_sp_pos"], "sp_neg": an["rel_sp_neg"]}
        cand = {"key": an["mol_key"], "mass": an["mol_mass"], "elem": an["mol_elem"], "idh": an["mol_idh"],
                "rel_idx": an["rel_idx"], "rel_T": an["rel_T"]}
        super().__init__(spec, rspec, rel, cand)
        self.mol_split = an["mol_split"]
        self.mol_formula = an["mol_formula"]
        self.sl = _load_npz(self.dir / "slates.npz")
        self.pr = _load_npz(self.dir / "pairs.npz")
        self.spec = spec
        ss = self.sl["slate_split"]
        self.slates = {0: np.flatnonzero(ss == 0), 1: np.flatnonzero(ss == 1)}
        ans = self.sl["slate_members"][self.sl["slate_ptr"][:-1] + self.sl["slate_answer_pos"].astype(np.int64)]
        self.slate_answer = ans.astype(np.int64)
        p, idx, e = self.sl["ans_spec_ptr"], self.sl["ans_spec_idx"], spec["is_e180"]
        n_non = np.add.reduceat(np.r_[(~e[idx]).astype(np.int64), 0], p[:-1]) * (np.diff(p) > 0)
        only = n_non[ans] == 0
        self.slates_by_e180 = {sp: {True: self.slates[sp][only[self.slates[sp]]],
                                    False: self.slates[sp][~only[self.slates[sp]]]} for sp in (0, 1)}
        ps = self.pr["pair_split"]
        self.pair_uids: dict[int, dict[bool, list[np.ndarray]]] = {}
        for split in (0, 1):
            out: dict[bool, list[np.ndarray]] = {False: [], True: []}
            rows = np.flatnonzero(ps == split)
            uids = self.pr["pair_uid"][rows]
            order = np.argsort(uids, kind="stable")
            rows, uids = rows[order], uids[order]
            if len(rows):
                cuts = np.flatnonzero(np.r_[True, uids[1:] != uids[:-1], True])
                for a, b in zip(cuts[:-1], cuts[1:]):
                    grp = rows[a:b]
                    out[bool(self.pr["pair_acyclic"][grp[0]])].append(grp)
            self.pair_uids[split] = out
        # donor pools: answer spectra of each split by polarity, sorted by the answer's neutral mass
        self.donor_pool: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for split in (0, 1):
            mols = np.unique(self.slate_answer[self.slates[split]])
            sids, sm, sf, spol = [], [], [], []
            for m in mols:
                s = self.answer_spectra(int(m), non_e180=True)
                sids.append(s)
                sm.append(np.full(len(s), self.cand["mass"][m]))
                sf.append(np.full(len(s), self.mol_formula[m]))
            sids = np.concatenate(sids) if sids else np.zeros(0, np.int64)
            sm = np.concatenate(sm) if sm else np.zeros(0)
            sf = np.concatenate(sf) if sf else np.zeros(0, np.int64)
            spol = self.q["polarity"][sids] if len(sids) else np.zeros(0, np.int64)
            for pol in (0, 1, 2):
                k = (spol == pol) & np.isfinite(sm)
                o = np.argsort(sm[k], kind="stable")
                self.donor_pool[(split, pol)] = (sids[k][o].astype(np.int64), sm[k][o], sf[k][o].astype(np.int64))

    def slate(self, i: int) -> tuple[np.ndarray, int]:
        p = self.sl["slate_ptr"]
        return self.sl["slate_members"][p[i]:p[i + 1]].astype(np.int64), int(self.sl["slate_answer_pos"][i])

    def answer_spectra(self, mol: int, non_e180: bool = False) -> np.ndarray:
        p = self.sl["ans_spec_ptr"]
        out = self.sl["ans_spec_idx"][p[mol]:p[mol + 1]]
        if non_e180:
            keep = out[~self.spec["is_e180"][out]]
            out = keep if len(keep) else out
        return out

    def donor(self, rng: np.random.Generator, split: int, qid: int, mol: int) -> int:
        """A donor spectrum for query spectrum qid of answer molecule mol: same polarity, different formula, |dM| <= 15
        Da (else any mass); -1 when the pool has none."""
        pol = int(self.q["polarity"][qid])
        sids, sm, sf = self.donor_pool[(split, pol)]
        if not len(sids):
            return -1
        m, f = float(self.cand["mass"][mol]), int(self.mol_formula[mol])
        lo, hi = np.searchsorted(sm, [m - DONOR_MAX_DMASS, m + DONOR_MAX_DMASS])
        for a, b in ((lo, hi), (0, len(sids))):
            if b <= a:
                continue
            for _ in range(8):
                j = int(rng.integers(a, b))
                if sf[j] != f:
                    return int(sids[j])
        return -1


# ----------------------------------------------------------------------------- collate


def canonical_order(key: np.ndarray, cands: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(candidates in canonical order, pos) with pos[i] = canonical position of input candidate i: by the
    structure-only key, then the index."""
    cs = np.asarray(cands, np.int64)
    o = np.lexsort((cs, key[cs]))
    pos = np.empty(len(cs), np.int64)
    pos[o] = np.arange(len(cs))
    return cs[o], pos


def candidate_relatives(st: Stores, cs: np.ndarray, pol: int, *, m_rel: int = C.M_REL, xset: bool = True
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(relative ids [K, m_rel] (-1 none), relative spectrum ids [K, m_rel] into st.rspec (-1 none), edit features
    [K, m_rel, N_EDIT], dM [K, m_rel]) of the candidates `cs` of one slate under a query of polarity `pol` (1 pos, 2 neg,
    0 unknown: positive first). `xset`: a relative whose identity equals that of any slate member is dropped. Relatives
    without a spectrum are dropped; the first m_rel left are kept (best Tanimoto first)."""
    cd, rl = st.cand, st.rel
    K = len(cs)
    if not len(rl["mass"]):  # an empty relative store (e.g. every relative hidden): no candidate has a relative
        none = np.full((K, m_rel), -1, np.int64)
        return none, none.copy(), np.zeros((K, m_rel, C.N_EDIT), np.float32), np.zeros((K, m_rel), np.float32)
    ri = cd["rel_idx"][cs].astype(np.int64)  # [K, S]
    valid = ri >= 0
    rsafe = np.maximum(ri, 0)
    if xset:
        members = np.unique(cd["idh"][cs].ravel())
        valid &= ~np.isin(rl["idh"][rsafe], members).any(-1)
    first, second = (rl["sp_neg"], rl["sp_pos"]) if pol == 2 else (rl["sp_pos"], rl["sp_neg"])
    sp = np.where(first[rsafe] >= 0, first[rsafe], second[rsafe]).astype(np.int64)
    valid &= sp >= 0
    order = np.argsort(~valid, axis=1, kind="stable")[:, :m_rel]  # valid slots first, original (Tanimoto) order kept
    take = np.take_along_axis(valid, order, 1)
    rid = np.where(take, np.take_along_axis(ri, order, 1), -1)
    sid = np.where(take, np.take_along_axis(sp, order, 1), -1)
    T = np.take_along_axis(cd["rel_T"][cs].astype(np.float32), order[..., None], 1)
    if order.shape[1] < m_rel:  # fewer stored than m_rel
        padn = m_rel - order.shape[1]
        rid = np.pad(rid, ((0, 0), (0, padn)), constant_values=-1)
        sid = np.pad(sid, ((0, 0), (0, padn)), constant_values=-1)
        take = np.pad(take, ((0, 0), (0, padn)))
        T = np.pad(T, ((0, 0), (0, padn), (0, 0)))
    r0 = np.maximum(rid, 0)
    cm = np.repeat(cd["mass"][cs][:, None], m_rel, 1)
    ce = np.repeat(cd["elem"][cs][:, None, :], m_rel, 1)
    edit = C.edit_features(T, cm, ce, rl["mass"][r0], rl["elem"][r0], rl["nspec"][r0], rl["e180"][r0], take)
    dm = np.where(take, cm - rl["mass"][r0], 0.0).astype(np.float32)
    assert K == rid.shape[0]
    return rid, sid, edit, dm


def _spec_block(s: Mapping[str, np.ndarray], ids: Sequence[int], max_peaks: int, drop: np.ndarray | None = None,
                no_peaks: bool = False) -> dict[str, np.ndarray]:
    n = len(ids)
    ids = np.asarray(ids, np.int64)
    if len(s["peak_ptr"]) <= 1:  # an empty store: every entry is a peakless, unknown-conditioning spectrum
        zf, zi = np.zeros(n, np.float32), np.zeros(n, np.int64)
        return {"mz": np.zeros((n, 1), np.float32), "int": np.zeros((n, 1), np.float32), "mask": np.zeros((n, 1), bool),
                "prec": zf, "adduct": zi, "pol": zi.copy(), "ce_kind": zi.copy(), "ce_val": zf.copy(),
                "ce_known": np.zeros(n, bool)}
    ok = ids >= 0
    i0 = np.maximum(ids, 0)
    lens = np.where(ok & (not no_peaks), np.minimum(s["peak_ptr"][i0 + 1] - s["peak_ptr"][i0], max_peaks), 0)
    P = max(1, int(lens.max()) if n else 1)
    mz = np.zeros((n, P), np.float32)
    it = np.zeros((n, P), np.float32)
    mask = np.arange(P)[None, :] < lens[:, None]
    tot = int(lens.sum())
    if tot:
        starts = s["peak_ptr"][i0].astype(np.int64)
        off = np.repeat(np.cumsum(lens) - lens, lens)
        col = np.arange(tot) - off
        src = np.repeat(starts, lens) + col
        row = np.repeat(np.arange(n), lens)
        mz[row, col] = s["peak_mz"][src]
        it[row, col] = s["peak_int"][src].astype(np.float32)
    out = {"mz": mz, "int": it, "mask": mask,
           "prec": np.where(ok, s["prec_mz"][i0], 0.0).astype(np.float32),
           "adduct": np.where(ok, s["adduct"][i0], 0).astype(np.int64),
           "pol": np.where(ok, s["polarity"][i0], 0).astype(np.int64),
           "ce_kind": np.where(ok, s["ce_kind"][i0], 0).astype(np.int64),
           "ce_val": np.where(ok, s["ce_val"][i0], 0.0).astype(np.float32),
           "ce_known": np.where(ok, s["ce_known"][i0], False).astype(bool)}
    if drop is not None:
        drop = np.asarray(drop, bool)
        out["adduct"][drop[:, 0]] = 0
        out["pol"][drop[:, 1]] = 0
        out["ce_kind"][drop[:, 2]] = 0
        out["ce_val"][drop[:, 2]] = 0.0
        out["ce_known"][drop[:, 2]] = False
    return out


def make_batch(st: Stores, entries: Sequence[tuple[int, Sequence[int]]], *, k_pad: int | None = None,
               cond_drop: np.ndarray | None = None, no_peaks: bool = False, donors: Sequence[int] | None = None,
               xset: bool = True, m_rel: int = C.M_REL) -> dict[str, torch.Tensor]:
    """Collate entries (query spectrum id, candidate ids) into model tensors (CPU). Candidates are put in canonical
    order (`pos` [B, K] maps input positions to canonical ones). `cond_drop` [B, 3] (adduct, polarity, collision energy)
    replaces those query fields by their unknown index. `no_peaks` removes every query peak (the spectrum-blind
    control). `donors` [B] adds the donor spectra under the prefix "d" (-1: no donor)."""
    B = len(entries)
    canon, poss = [], []
    for _, cs in entries:
        c, p = canonical_order(st.cand["key"], cs)
        canon.append(c)
        poss.append(p)
    K = int(k_pad or max(len(c) for c in canon))
    if any(len(c) > K for c in canon):
        raise ValueError("slate larger than k_pad")
    M = m_rel
    cand_mask = np.zeros((B, K), bool)
    pos = np.full((B, K), -1, np.int64)
    sid_all = np.full((B, K, M), -1, np.int64)
    edit = np.zeros((B, K, M, C.N_EDIT), np.float32)
    dm = np.zeros((B, K, M), np.float32)
    for b, ((qi, _), c) in enumerate(zip(entries, canon)):
        k = len(c)
        cand_mask[b, :k] = True
        pos[b, :k] = poss[b]
        pol = int(st.q["polarity"][qi]) if qi >= 0 else 0
        _, sid, e, d = candidate_relatives(st, c, pol, m_rel=M, xset=xset)
        sid_all[b, :k], edit[b, :k], dm[b, :k] = sid, e, d
    pair_mask = sid_all >= 0
    uniq, inv = np.unique(sid_all[pair_mask], return_inverse=True)
    pair_u = np.full((B, K, M), -1, np.int64)
    pair_u[pair_mask] = inv
    q = _spec_block(st.q, [e[0] for e in entries], C.MAX_Q_PEAKS, cond_drop, no_peaks)
    r = _spec_block(st.rspec, uniq if len(uniq) else [-1], C.MAX_R_PEAKS)
    T = torch.as_tensor
    out = {f"q_{k}": T(v) for k, v in q.items()}
    out.update({f"r_{k}": T(v) for k, v in r.items()})
    if donors is not None:
        d = _spec_block(st.q, list(donors), C.MAX_Q_PEAKS, cond_drop, no_peaks)
        out.update({f"d_{k}": T(v) for k, v in d.items()})
        out["d_valid"] = T(np.asarray(donors, np.int64) >= 0)
    out.update({"cand_mask": T(cand_mask), "pos": T(pos), "pair_u": T(pair_u), "pair_mask": T(pair_mask),
                "pair_edit": T(edit), "pair_dm": T(dm)})
    return out


def to_device(b: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    nb = device.type == "cuda"
    return {k: (v.to(device, non_blocking=nb) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}


def input_order(z: torch.Tensor, pos: torch.Tensor, b: int, n: int) -> np.ndarray:
    """Scores of entry b in the caller's candidate order."""
    return z[b, pos[b, :n].to(z.device)].detach().float().cpu().numpy()


# ----------------------------------------------------------------------------- sampler (counter-based)


class Sampler:
    """The batch of step t is drawn from numpy's generator seeded with (seed, split, t): no state to carry."""

    def __init__(self, data: PackData, *, seed: int, n_slates: int, n_pairs: int, split: int = 0,
                 acyclic_cap: float = ACYCLIC_CAP, e180_cap: float = E180_CAP, cond_drop_p: float = COND_DROP_P,
                 donors: bool = True) -> None:
        self.data, self.seed, self.split = data, int(seed), int(split)
        self.n_slates, self.n_pairs = int(n_slates), int(n_pairs)
        self.acyclic_cap, self.e180_cap, self.cond_drop_p = acyclic_cap, e180_cap, cond_drop_p
        self.with_donors = donors
        by = data.slates_by_e180[split]
        self.p_e180 = len(by[True]) / max(1, len(by[True]) + len(by[False]))
        ac = data.pair_uids[split]
        self.p_acyclic = len(ac[True]) / max(1, len(ac[True]) + len(ac[False]))

    def draw(self, step: int) -> dict[str, Any]:
        rng = np.random.default_rng([self.seed, self.split, int(step)])
        d = self.data
        by = d.slates_by_e180[self.split]
        n_e = 0
        if self.n_slates and len(by[True]):
            n_e = min(int(rng.binomial(self.n_slates, self.p_e180)), int(math.floor(self.e180_cap * self.n_slates)))
            if not len(by[False]):
                n_e = int(math.floor(self.e180_cap * self.n_slates))
        n_non = self.n_slates - n_e if len(by[False]) else 0
        chosen = [(int(i), False) for i in (rng.choice(by[True], n_e) if n_e else [])]
        chosen += [(int(i), True) for i in (rng.choice(by[False], n_non) if n_non else [])]
        s_ent, s_tgt, s_don = [], [], []
        for i, non_e in chosen:
            mem, ap = d.slate(i)
            perm = rng.permutation(len(mem))
            mem = mem[perm]
            ap = int(np.flatnonzero(perm == ap)[0])
            specs = d.answer_spectra(int(mem[ap]), non_e180=non_e)
            qi = int(rng.choice(specs))
            s_ent.append((qi, [int(x) for x in mem]))
            s_tgt.append(ap)
            s_don.append(d.donor(rng, self.split, qi, int(mem[ap])) if self.with_donors else -1)
        groups = d.pair_uids[self.split]
        picks: list[tuple[bool, int]] = []
        if self.n_pairs and (groups[True] or groups[False]):
            n_ac = min(int(rng.binomial(self.n_pairs, self.p_acyclic)), int(math.floor(self.acyclic_cap * self.n_pairs)),
                       len(groups[True]))
            if not groups[False]:
                n_ac = min(int(math.floor(self.acyclic_cap * self.n_pairs)), len(groups[True]))
            picks += [(True, int(g)) for g in rng.integers(0, len(groups[True]), n_ac)] if n_ac else []
            if groups[False]:
                picks += [(False, int(g)) for g in rng.integers(0, len(groups[False]), self.n_pairs - n_ac)]
        p_ent, p_tgt, pairs = [], [], []
        for acy, g in picks:
            rows = groups[acy][g]
            r = int(rows[rng.integers(0, len(rows))])
            a, b = int(d.pr["pair_mol_a"][r]), int(d.pr["pair_mol_b"][r])
            cands = [a, b] if rng.random() < 0.5 else [b, a]
            ea = len(p_ent)
            p_ent.append((int(d.pr["pair_spec_a"][r]), cands))
            p_tgt.append(cands.index(a))
            p_ent.append((int(d.pr["pair_spec_b"][r]), cands))
            p_tgt.append(cands.index(b))
            pairs.append((ea, ea + 1, cands.index(a), cands.index(b), acy))
        e180 = d.spec["is_e180"]
        return {"slate_entries": s_ent, "slate_targets": s_tgt, "slate_donors": s_don, "pair_entries": p_ent,
                "pair_targets": p_tgt, "pairs": pairs, "n_acyclic": sum(1 for p in pairs if p[4]), "n_e180_only_slates": n_e,
                "n_e180_slate_spectra": int(sum(bool(e180[si]) for si, _ in s_ent)),
                "n_e180_pair_spectra": int(sum(bool(e180[si]) for si, _ in p_ent)),
                "drop_s": rng.random((len(s_ent), 3)) < self.cond_drop_p,
                "drop_p": rng.random((len(p_ent), 3)) < self.cond_drop_p}


def collate_step(data: PackData, d: Mapping[str, Any], step: int) -> dict[str, Any]:
    out: dict[str, Any] = {"step": int(step), "n_acyclic": d["n_acyclic"], "n_e180": d["n_e180_slate_spectra"],
                           "n_e180_pairs": d["n_e180_pair_spectra"], "n_slates": len(d["slate_entries"])}
    if d["slate_entries"]:
        bs = make_batch(data, d["slate_entries"], k_pad=K_SLATE, cond_drop=d["drop_s"], donors=d["slate_donors"])
        out["bs"] = bs
        out["ts"] = torch.as_tensor([int(bs["pos"][i, t]) for i, t in enumerate(d["slate_targets"])])
    if d["pair_entries"]:
        bp = make_batch(data, d["pair_entries"], k_pad=2, cond_drop=d["drop_p"])
        out["bp"] = bp
        out["tp"] = torch.as_tensor([int(bp["pos"][i, t]) for i, t in enumerate(d["pair_targets"])])
        out["pairs"] = torch.as_tensor([[ea, eb, int(bp["pos"][ea, ia]), int(bp["pos"][eb, ib])]
                                        for ea, eb, ia, ib, _ in d["pairs"]], dtype=torch.long)
    return out


class StepDataset(torch.utils.data.Dataset):
    """Map-style dataset over step numbers: item t = the collated slate and pair batches of step t."""

    def __init__(self, data: PackData, sampler: Sampler) -> None:
        self.data, self.sampler = data, sampler

    def __len__(self) -> int:
        return 1 << 40

    def __getitem__(self, step: int) -> dict[str, Any]:
        return collate_step(self.data, self.sampler.draw(int(step)), int(step))


def _worker_init(_: int) -> None:
    torch.set_num_threads(1)


# ----------------------------------------------------------------------------- losses


def kl_uniform(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(uniform || softmax(logits)) per row, over valid candidates."""
    lp = torch.log_softmax(logits.float().masked_fill(~mask, float("-inf")), -1)
    k = mask.float().sum(-1)
    lp = torch.where(mask, lp, torch.zeros_like(lp))
    return -torch.log(k) - lp.sum(-1) / k


def blind_penalty(blind: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    b = torch.where(mask, blind.float(), torch.zeros_like(blind, dtype=torch.float32))
    sq = (b ** 2).sum() / mask.float().sum().clamp(min=1.0)
    return kl_uniform(blind, mask).mean() + 0.1 * sq


def masked_sq_mean(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    zz = torch.where(mask, z.float(), torch.zeros_like(z, dtype=torch.float32))
    return (zz ** 2).sum() / mask.float().sum().clamp(min=1.0)


def twin_T(z: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    ea, eb, ia, ib = pairs.unbind(1)
    return z[ea, ia] + z[eb, ib] - z[eb, ia] - z[ea, ib]


def step_losses(model: AnaCross, item: Mapping[str, Any], *, twin_margin: float, lambda_twin: float, lambda_blind: float,
                lambda_null: float, w_pair: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    parts: dict[str, torch.Tensor] = {}
    loss: Any = 0.0
    if "bs" in item:
        bs = item["bs"]
        donors = "d_mz" in bs
        o = model(bs, queries=("q", "d") if donors else ("q",))
        oq = o["q"] if donors else o
        parts["slate"] = Fn.cross_entropy(oq["z"], item["ts"])
        parts["blind_s"] = blind_penalty(oq["blind"], bs["cand_mask"])
        cm = bs["cand_mask"]
        parts["z_own_sq"] = masked_sq_mean(oq["z"], cm & bs["q_mask"].any(1)[:, None]).detach()
        loss = loss + parts["slate"] + lambda_blind * parts["blind_s"]
        if donors:
            dmask = cm & bs["d_valid"][:, None] & bs["d_mask"].any(1)[:, None]
            parts["null"] = masked_sq_mean(o["d"]["z"], dmask)
            loss = loss + lambda_null * parts["null"]
    if "bp" in item:
        o = model(item["bp"])
        parts["pair"] = Fn.cross_entropy(o["z"], item["tp"])
        T = twin_T(o["z"], item["pairs"])
        parts["twin"] = Fn.softplus(twin_margin - T).mean()
        parts["blind_p"] = blind_penalty(o["blind"], item["bp"]["cand_mask"])
        parts["T"] = T.detach().mean()
        loss = loss + w_pair * parts["pair"] + lambda_twin * parts["twin"] + lambda_blind * parts["blind_p"]
    if not isinstance(loss, torch.Tensor):
        raise ValueError("empty step")
    out = {k: float(v.detach()) for k, v in parts.items()}
    out["loss"] = float(loss.detach())
    return loss, out


@torch.no_grad()
def evaluate_val(model: AnaCross, data: PackData, device: torch.device, *, n_slates: int = 512, n_pairs: int = 512,
                 batch: int = 32, amp: Any = None, seed: int = 0) -> dict[str, float]:
    """Deterministic val readings on z: slate NLL (and log K), pair NLL, twin-swap T mean and share T > 0, blind KL,
    mean z^2 under the own spectrum and under a donor spectrum (the donor-null reading)."""
    was = model.training
    model.eval()
    amp = amp or torch.autocast("cpu", enabled=False)
    rng = np.random.default_rng([seed, 1, 999])
    sl_ids = data.slates[1][:n_slates]
    nll_s, logk, kls, zo, zd, nd = [], [], [], [], [], []
    for i in range(0, len(sl_ids), batch):
        ents, tg, dons = [], [], []
        for j in sl_ids[i:i + batch]:
            mem, ap = data.slate(int(j))
            qi = int(data.answer_spectra(int(mem[ap]), non_e180=True)[0])
            ents.append((qi, [int(x) for x in mem]))
            dons.append(data.donor(rng, 1, qi, int(mem[ap])))
            tg.append(ap)
            logk.append(math.log(len(mem)))
        b = to_device(make_batch(data, ents, k_pad=K_SLATE, donors=dons), device)
        t = torch.as_tensor([int(b["pos"][r, x]) for r, x in enumerate(tg)], device=device)
        with amp:
            o = model(b, queries=("q", "d"))
        nll_s += Fn.cross_entropy(o["q"]["z"].float(), t, reduction="none").tolist()
        kls += kl_uniform(o["q"]["blind"].float(), b["cand_mask"]).tolist()
        cm = b["cand_mask"]
        zo.append(float(masked_sq_mean(o["q"]["z"], cm & b["q_mask"].any(1)[:, None])))
        dm = cm & b["d_valid"][:, None] & b["d_mask"].any(1)[:, None]
        zd.append(float(masked_sq_mean(o["d"]["z"], dm)))
        nd.append(float(dm.float().sum()))
    groups = data.pair_uids[1][False] + data.pair_uids[1][True]
    groups = groups[:n_pairs]
    nll_p, Ts = [], []
    for i in range(0, len(groups), max(1, batch // 2)):
        ents, tg, prs = [], [], []
        for g in groups[i:i + max(1, batch // 2)]:
            r = int(g[0])
            a, bm = int(data.pr["pair_mol_a"][r]), int(data.pr["pair_mol_b"][r])
            ea = len(ents)
            ents += [(int(data.pr["pair_spec_a"][r]), [a, bm]), (int(data.pr["pair_spec_b"][r]), [a, bm])]
            tg += [0, 1]
            prs.append((ea, ea + 1, 0, 1))
        b = to_device(make_batch(data, ents, k_pad=2), device)
        pos = b["pos"]
        t = torch.as_tensor([int(pos[r, x]) for r, x in enumerate(tg)], device=device)
        pr = torch.as_tensor([[ea, eb, int(pos[ea, ia]), int(pos[eb, ib])] for ea, eb, ia, ib in prs], device=device)
        with amp:
            o = model(b)
        nll_p += Fn.cross_entropy(o["z"].float(), t, reduction="none").tolist()
        Ts += twin_T(o["z"].float(), pr).tolist()
    model.train(was)
    f = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    w = np.asarray(nd)
    return {"val_slate_nll": f(nll_s), "val_slate_log_k": f(logk), "val_pair_nll": f(nll_p), "val_twin_T_mean": f(Ts),
            "val_twin_frac_pos": f([t > 0 for t in Ts]), "val_blind_kl": f(kls), "val_z_own_sq": f(zo),
            "val_z_donor_sq": float(np.sum(np.asarray(zd) * w) / max(w.sum(), 1.0)), "n_slates": len(nll_s),
            "n_pairs": len(Ts)}


# ----------------------------------------------------------------------------- checkpointing


def lr_lambda_factory(warmup: int, total: int, floor: float = 0.1):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def rng_state() -> dict[str, Any]:
    st: dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def _cpu_byte_tensor(x: Any) -> torch.Tensor:
    return torch.as_tensor(x).detach().to(device="cpu", dtype=torch.uint8).contiguous()


def set_rng_state(st: Mapping[str, Any]) -> None:
    torch.set_rng_state(_cpu_byte_tensor(st["torch_cpu"]))
    if "torch_cuda" in st and torch.cuda.is_available():
        cu = [_cpu_byte_tensor(x) for x in st["torch_cuda"]]
        if len(cu) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cu)
        elif cu:
            torch.cuda.set_rng_state(cu[0])


def save_checkpoint(path: Path, *, model: AnaCross, opt: torch.optim.Optimizer, sched: Any, step: int, seed: int,
                    args: Mapping[str, Any], init: Mapping[str, torch.Tensor],
                    extra_record: Mapping[str, Any] | None = None) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": int(step),
          "rng": rng_state(), "sampler_state": json.dumps({"seed": int(seed), "step": int(step)}),
          "config": model.cfg.to_dict(), "args": json.dumps(dict(args), default=str), "format": CKPT_FORMAT}
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, path)
    rec = health_record(model, init, step=int(step), checkpoint=path.name, trained_on="pack_anacross train split",
                        **(dict(extra_record) if extra_record else {}))
    Path(str(path) + ".record.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def load_checkpoint(path: Path, map_location: Any = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def gpu_key(device: torch.device, override: str | None) -> str:
    if override:
        return override.upper()
    if device.type == "cuda":
        n = torch.cuda.get_device_name(device).upper()
        for k in ("H100", "A100", "L4", "T4"):
            if k in n:
                return k
    return "CPU"


# ----------------------------------------------------------------------------- the loop


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-slates", type=int, default=48)
    ap.add_argument("--batch-pairs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--twin-margin", type=float, default=1.0)
    ap.add_argument("--lambda-twin", type=float, default=0.5)
    ap.add_argument("--lambda-blind", type=float, default=1.0)
    ap.add_argument("--lambda-null", type=float, default=0.5)
    ap.add_argument("--w-pair", type=float, default=1.0)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--cross-layers", type=int, default=2)
    ap.add_argument("--slate-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=6, help="DataLoader worker processes (0 = main process)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gpu-name", default=None, help="override the GPU key used for CU projection (tests)")
    ap.add_argument("--max-cu-budget", type=float, default=20.0)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0, help="save and exit (code 4) after this many seconds")
    ap.add_argument("--resume", default="auto", help="'auto' (out/last.pt if present), 'none', or a checkpoint path")
    ap.add_argument("--val-slates", type=int, default=1024)
    ap.add_argument("--val-pairs", type=int, default=1024)
    return ap


def model_config(args: argparse.Namespace) -> AnaCrossConfig:
    return AnaCrossConfig(d=args.d, n_heads=args.n_heads, enc_layers=args.enc_layers, cross_layers=args.cross_layers,
                          slate_layers=args.slate_layers, dropout=args.dropout)


def train(args: argparse.Namespace) -> int:
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    gkey = gpu_key(device, args.gpu_name)
    torch.manual_seed(args.seed)
    data = PackData(args.pack)
    model = AnaCross(model_config(args)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(args.warmup, args.max_steps))
    sampler = Sampler(data, seed=args.seed, n_slates=args.batch_slates, n_pairs=args.batch_pairs)
    init_path = out / "init_snapshot.pt"
    resume = None
    if args.resume == "auto" and (out / "last.pt").exists():
        resume = out / "last.pt"
    elif args.resume not in ("auto", "none"):
        resume = Path(args.resume)
    step = 0
    if resume is not None:
        ck = load_checkpoint(resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        set_rng_state(ck["rng"])
        step = int(ck["step"])
        st = json.loads(ck["sampler_state"])
        if int(st["seed"]) != int(args.seed):
            raise ValueError(f"resume seed {st['seed']} != --seed {args.seed}")
        if not init_path.is_file():
            raise FileNotFoundError(f"resume needs {init_path} (the run's initial weights, for model-health movement)")
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        log(f"resuming from {resume.name} global_step={step}")
    else:
        init = snapshot(model)
        torch.save(init, init_path)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"device={device} gpu_key={gkey} params={n_params} train_slates={len(data.slates[0])} "
        f"train_pair_groups={sum(len(v) for v in data.pair_uids[0].values())} workers={args.workers} "
        f"use_instrument_token={model.cfg.use_instrument_token} lambda_null={args.lambda_null}")
    use_amp = device.type == "cuda"
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else torch.autocast("cpu", enabled=False)
    seg_start, seg_t0 = step, time.time()
    seg_lines = [f"step {step}/{args.max_steps} loss=nan elapsed=0.0s"]
    log(seg_lines[0])
    cu_checks: list[dict[str, Any]] = []
    acc: dict[str, list[float]] = {}
    caps = {"max_e180_slate_share": 0.0, "max_acyclic_pair_share": 0.0, "e180_pair_spectra": 0,
            "donor_coverage_min": 1.0}
    null_trace: list[dict[str, float]] = []
    ck_args = vars(args)
    model.train()

    def checkpoint_now(tag: str, extra: Mapping[str, Any] | None = None) -> None:
        p = out / f"ckpt_step{step}.pt"
        rec = save_checkpoint(p, model=model, opt=opt, sched=sched, step=step, seed=args.seed, args=ck_args, init=init,
                              extra_record={"tag": tag, "cu_checks": cu_checks, "batch_caps": caps,
                                            "null_trace": null_trace[-50:], **(dict(extra) if extra else {})})
        torch.save(torch.load(p, map_location="cpu", weights_only=True), out / "last.pt")
        Path(str(out / "last.pt") + ".record.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
        log(f"saved checkpoint {p.name} ({tag})")

    ds = StepDataset(data, sampler)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=None, sampler=range(step, args.max_steps), num_workers=args.workers,
        prefetch_factor=4 if args.workers else None, worker_init_fn=_worker_init if args.workers else None,
        generator=torch.Generator().manual_seed(args.seed), pin_memory=use_amp)
    rc = 0
    for item in loader:
        assert int(item["step"]) == step, (item["step"], step)
        if "bs" in item:
            item["bs"] = to_device(item["bs"], device)
            item["ts"] = item["ts"].to(device)
            caps["max_e180_slate_share"] = max(caps["max_e180_slate_share"], item["n_e180"] / max(1, len(item["ts"])))
            caps["donor_coverage_min"] = min(caps["donor_coverage_min"], float(item["bs"]["d_valid"].float().mean()))
        if "bp" in item:
            item["bp"] = to_device(item["bp"], device)
            item["tp"] = item["tp"].to(device)
            item["pairs"] = item["pairs"].to(device)
            caps["max_acyclic_pair_share"] = max(caps["max_acyclic_pair_share"],
                                                 item["n_acyclic"] / max(1, len(item["pairs"])))
            caps["e180_pair_spectra"] += int(item["n_e180_pairs"])
        with amp:
            loss, parts = step_losses(model, item, twin_margin=args.twin_margin, lambda_twin=args.lambda_twin,
                                      lambda_blind=args.lambda_blind, lambda_null=args.lambda_null, w_pair=args.w_pair)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        sched.step()
        step += 1
        for k, v in parts.items():
            acc.setdefault(k, []).append(v)
        if step % args.log_every == 0 or step == args.max_steps:
            el = time.time() - seg_t0
            sps = el / max(1, step - seg_start)
            m = {k: float(np.nanmean(v)) if len(v) else float("nan") for k, v in acc.items()}
            g = lambda k: m.get(k, float("nan"))  # noqa: E731
            null_trace.append({"step": step, "null": g("null"), "z_own_sq": g("z_own_sq")})
            line = (f"step {step}/{args.max_steps} loss={g('loss'):.4f} {sps:.3f}s/step elapsed={el:.1f}s "
                    f"lr={sched.get_last_lr()[0]:.2e} slate={g('slate'):.4f} pair={g('pair'):.4f} twin={g('twin'):.4f} "
                    f"null={g('null'):.5f} zown2={g('z_own_sq'):.4f} blind={g('blind_s'):.5f} T={g('T'):.3f} "
                    f"tau={float(model.tau.detach()):.3f} acyclic={item['n_acyclic']} e180={item['n_e180']}")
            seg_lines.append(line)
            log(line)
            acc = {}
        k_seg = step - seg_start
        if k_seg == 100 or (k_seg > 100 and (k_seg - 100) % 250 == 0):
            proj = project_cu_from_step_timings("\n".join(seg_lines), total_steps=args.max_steps, gpu=gkey)
            if proj is not None:
                proj["at_step"] = step
                cu_checks.append(proj)
                log(f"CU projection at {step}: total={proj['projected_total_cu']} remaining={proj['projected_remaining_cu']} "
                    f"budget={args.max_cu_budget} gpu={gkey}")
                if proj["projected_total_cu"] > CU_ABORT_FACTOR * args.max_cu_budget:
                    checkpoint_now("cu_abort", {"cu_abort": proj})
                    log(f"CU_ABORT projected {proj['projected_total_cu']} > {CU_ABORT_FACTOR} x {args.max_cu_budget}")
                    rc = EXIT_CU_ABORT
                    break
        if args.eval_every and (step % args.eval_every == 0 or step == args.max_steps):
            v = evaluate_val(model, data, device, n_slates=args.val_slates, n_pairs=args.val_pairs, amp=amp, seed=args.seed)
            log("VAL @" + str(step) + " " + " ".join(f"{k}={v[k]:.4f}" if isinstance(v[k], float) else f"{k}={v[k]}" for k in v))
            with open(out / "val_log.jsonl", "a") as fh:
                fh.write(json.dumps({"at": step, **v}) + "\n")
        if step % args.ckpt_every == 0 or step == args.max_steps:
            checkpoint_now("periodic" if step < args.max_steps else "final")
        if args.max_wall_seconds and time.time() - t_start > args.max_wall_seconds and step < args.max_steps:
            checkpoint_now("wall_limit")
            log(f"WALL_LIMIT after {time.time() - t_start:.0f}s; resumable")
            rc = EXIT_WALL
            break
    del loader
    if rc == 0:
        log(f"DONE {step}/{args.max_steps} in {time.time() - t_start:.1f}s")
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    return train(build_argparser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
