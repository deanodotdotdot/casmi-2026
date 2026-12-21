"""Do the small peaks that the cleaning drops hold structure information that the kept peaks do not? (19 November 2026)

The page: pipeline/results/isomer_rank/small_peaks_learned.md. One model (binned peak masses and precursor-minus-peak
masses into an embedding bag, two hidden layers, 2,048 Morgan bits out) is trained three times on enveda-180's raw
timsTOF spectra, differing only in its input: (a) the kept peaks, (b) the kept and the small peaks as two channels,
(c) the small peaks alone. The small peaks are the merged peaks at or below precursor + 2 Da that clean.peaks drops
by its floor (0.1 % of the base peak) or its cap (300 peaks). Validation molecules are whole formula groups that no
model saw. Commands, in order (each writes under build/small_peaks_learned/ of this checkout):

  extract        the raw rows of enveda-180 and enveda-np-examples, split into kept and small peaks (6 processes)
  split          the leave-out list, the formula-group split (train / dev / validation), the Morgan bits
  train ARM      one arm (a, b or c); torch threads from --threads
  predict ARM    one arm's logits per (molecule, adduct family) of the validation (or --side dev) molecules;
                 --empty: every peak left out (with arm c: the reading (p), adduct, energy and precursor alone)
  isomers        the isomer test on enveda-180's own isomers, every reading present
  fusion         the late-fusion check z(a) + w (z(c) - z(p)): w chosen on the dev molecules, read on validation
  index-isomers  the isomer test on the isomer index's candidates for a seeded sample of validation molecules
  report         the tables of the page, into small_peaks_learned.json
  step2-prepare  (asked for although step 1 failed) the query spectra of Enveda natural products and TIMS Bench plant
                 standards, the arms' logits per molecule, every shortlisted candidate's terms (t_a, t_c, t_p, t_f)
  step2-read     the terms alone and added to the vendor set with cross-validated weights; small_peaks_learned_step2.json

data/ is untrusted: it is read with pyarrow only. Run with .venv/bin/python -I.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline import paths  # noqa: E402

MAIN = paths.main_checkout() or ROOT
TRAIN = MAIN / "data" / "competition" / "train.parquet"
TEST = MAIN / "data" / "competition" / "test.parquet"
OUT = paths.OUT / "small_peaks_learned"
LIBS = ("enveda-180", "enveda-np-examples")
NBITS = 2048
SEED = 20261119


# ---------------------------------------------------------------------------------------------------------- extract

def split_peaks(mz, it, prec):
    """clean.peaks.clean_peaks's steps, keeping what it drops below the precursor: (kept mz, kept rel, small mz, small
    rel), rel = intensity / the base peak of the merged peaks at or below precursor + 2 Da. None when nothing is left."""
    from clean.peaks import PARAMS, merge_close
    mz = np.asarray(mz, float)
    it = np.asarray(it, float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if prec is not None and np.isfinite(prec):
        keep = mz <= prec + PARAMS["above_precursor_da"]
        mz, it = mz[keep], it[keep]
    mz, it = merge_close(mz, it, PARAMS["merge_ppm"])
    if len(mz) == 0:
        return None
    base = it.max()
    lo = it < PARAMS["floor"] * base
    km, ki = mz[~lo], it[~lo]
    sm, si = mz[lo], it[lo]
    if len(km) > PARAMS["cap"]:
        top = np.zeros(len(km), bool)
        top[np.argsort(-ki, kind="stable")[: PARAMS["cap"]]] = True
        sm, si = np.concatenate([sm, km[~top]]), np.concatenate([si, ki[~top]])
        km, ki = km[top], ki[top]
        o = np.argsort(sm, kind="stable")
        sm, si = sm[o], si[o]
    return km, ki / base, sm, si / base


def extract_group(g: int) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from clean.peaks import clean_peaks
    p = pq.ParquetFile(TRAIN)
    lib = p.read_row_group(g, columns=["ingest_lib"]).column(0)
    mask = pc.is_in(lib, value_set=__import__("pyarrow").array(LIBS))
    rows = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
    cols = ["ingest_lib", "inchikey14", "molecular_formula", "normalized_smiles", "adduct", "precursor_mz",
            "base_peak_intensity", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    t = p.read_row_group(g, columns=cols).take(rows).to_pandas()
    mz_parts, rel_parts, small_parts, recs = [], [], [], []
    checked = mismatched = 0
    for i, r in enumerate(t.itertuples(index=False)):
        s = split_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        energy = ",".join(f"{x:g}" for x in r.collision_energy_ev) if r.collision_energy_ev is not None else ""
        rec = dict(rg=g, row_in_rg=int(rows[i]), lib=r.ingest_lib, inchikey14=r.inchikey14, formula=r.molecular_formula,
                   smiles=r.normalized_smiles, adduct=r.adduct, precursor_mz=float(r.precursor_mz),
                   base_peak_intensity=float(r.base_peak_intensity) if r.base_peak_intensity is not None else np.nan,
                   energy=energy, n_kept=0, n_small=0, small_share=np.nan)
        if s is not None:
            km, kr, sm, sr = s
            if i % 50 == 0:  # the kept peaks are clean_peaks's output, peak for peak
                c = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                checked += 1
                if c is None or len(c[0]) != len(km) or not (np.allclose(c[0], km) and np.allclose(c[1], kr / kr.max())):
                    mismatched += 1
            rec.update(n_kept=len(km), n_small=len(sm), small_share=float(sr.sum() / (kr.sum() + sr.sum())))
            mz_parts += [km.astype(np.float32), sm.astype(np.float32)]
            rel_parts += [kr.astype(np.float32), sr.astype(np.float32)]
            small_parts += [np.zeros(len(km), np.int8), np.ones(len(sm), np.int8)]
        recs.append(rec)
    d = OUT / "parts"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"mz_{g:02d}.npy", np.concatenate(mz_parts) if mz_parts else np.zeros(0, np.float32))
    np.save(d / f"rel_{g:02d}.npy", np.concatenate(rel_parts) if rel_parts else np.zeros(0, np.float32))
    np.save(d / f"small_{g:02d}.npy", np.concatenate(small_parts) if small_parts else np.zeros(0, np.int8))
    pd.DataFrame(recs).to_parquet(d / f"meta_{g:02d}.parquet")
    return dict(group=g, spectra=len(recs), checked=checked, mismatched=mismatched)


def cmd_extract(args):
    import pyarrow.parquet as pq
    from multiprocessing import Pool
    n = pq.ParquetFile(TRAIN).metadata.num_row_groups
    t0 = time.time()
    with Pool(args.processes) as pool:
        res = []
        for r in pool.imap_unordered(extract_group, range(n)):
            res.append(r)
            print(r, f"{time.time() - t0:.0f}s", flush=True)
    d = OUT / "parts"
    metas, mzs, rels, smalls = [], [], [], []
    for g in range(n):
        m = pd.read_parquet(d / f"meta_{g:02d}.parquet")
        metas.append(m)
        mzs.append(np.load(d / f"mz_{g:02d}.npy"))
        rels.append(np.load(d / f"rel_{g:02d}.npy"))
        smalls.append(np.load(d / f"small_{g:02d}.npy"))
    meta = pd.concat(metas, ignore_index=True)
    n_peaks = (meta.n_kept + meta.n_small).to_numpy()
    meta["start"] = np.concatenate([[0], np.cumsum(n_peaks)[:-1]])
    meta.to_parquet(OUT / "spectra.parquet")
    np.save(OUT / "peak_mz.npy", np.concatenate(mzs))
    np.save(OUT / "peak_rel.npy", np.concatenate(rels))
    np.save(OUT / "peak_small.npy", np.concatenate(smalls))
    for g in range(n):
        for k in ("mz", "rel", "small"):
            (d / f"{k}_{g:02d}.npy").unlink()
        (d / f"meta_{g:02d}.parquet").unlink()
    d.rmdir()
    rec = dict(spectra=len(meta), peaks=int(n_peaks.sum()), checked_against_clean_peaks=sum(r["checked"] for r in res),
               mismatched=sum(r["mismatched"] for r in res), seconds=round(time.time() - t0),
               by_lib=meta.lib.value_counts().to_dict())
    (OUT / "extract.json").write_text(json.dumps(rec, indent=1))
    print(rec)


# ---------------------------------------------------------------------------------------------------------- split

def family(adduct: str) -> str:
    return adduct if adduct in ("[M+H]+", "[M-H]-") else "other"


def evaluation_keys() -> set[str]:
    from pipeline.evaluation import catalog
    keys = set()
    for ds in catalog.index()["datasets"]:
        a = catalog.answers(ds)
        for c in ("plain_ik14", "metric_key"):
            keys |= set(a[c].dropna().astype(str))
    return keys


def heldout_keys() -> set[str]:
    from pipeline.evaluation.identity import load_protected
    return set(load_protected(ROOT / "legacy-pipeline" / "benchmark" / "frozen")["keys"])


def placeholder_test_keys(meta: pd.DataFrame) -> tuple[set[str], int]:
    """The placeholder test file's 1,213 rows are copies of enveda-180 rows: matched by adduct, precursor m/z and base
    peak intensity (each to its stored value)."""
    import pyarrow.parquet as pq
    t = pq.read_table(TEST, columns=["adduct", "precursor_mz", "base_peak_intensity"]).to_pandas()
    e = meta[meta.lib == "enveda-180"][["inchikey14", "adduct", "precursor_mz", "base_peak_intensity"]]
    keys = e.drop_duplicates(["adduct", "precursor_mz", "base_peak_intensity"])
    m = t.merge(keys, on=["adduct", "precursor_mz", "base_peak_intensity"], how="left")   # one row per test row
    hit = t.merge(e, on=["adduct", "precursor_mz", "base_peak_intensity"], how="inner")
    return set(hit.inchikey14), int(m.inchikey14.isna().sum())


def bits_of(smiles_list):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)
    out = np.zeros((len(smiles_list), NBITS // 8), np.uint8)
    ok = np.zeros(len(smiles_list), bool)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
        ok[i] = True
    return out, ok


def parallel_bits(smiles, processes=6):
    from multiprocessing import Pool
    chunks = [smiles[i:i + 5000] for i in range(0, len(smiles), 5000)]
    with Pool(processes) as pool:
        res = pool.map(bits_of, chunks)
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def cmd_split(args):
    meta = pd.read_parquet(OUT / "spectra.parquet")
    e = meta[meta.lib == "enveda-180"]
    ev, ho = evaluation_keys(), heldout_keys()
    tk, unmatched = placeholder_test_keys(meta)
    mols = e.drop_duplicates("inchikey14")[["inchikey14", "formula", "smiles"]].reset_index(drop=True)
    leave = dict(evaluation=sorted(ev & set(mols.inchikey14)), heldout=sorted(ho & set(mols.inchikey14)),
                 placeholder_test=sorted(tk))
    out_keys = set().union(*map(set, leave.values()))
    mols = mols[~mols.inchikey14.isin(out_keys)].reset_index(drop=True)
    size = mols.groupby("formula").inchikey14.transform("size")

    def side(f):  # whole formula groups on one side, by a hash of the formula
        h = int(hashlib.sha1(f"{SEED}:{f}".encode()).hexdigest()[:8], 16) / 2 ** 32
        return "validation" if h < 0.10 else ("dev" if h < 0.15 else "train")
    mols["side"] = [side(f) if n >= 2 else "train" for f, n in zip(mols.formula, size)]
    t0 = time.time()
    fp, ok = parallel_bits(list(mols.smiles), args.processes)
    mols["fp_ok"] = ok
    mols["mol"] = np.arange(len(mols))
    mols.to_parquet(OUT / "molecules.parquet")
    np.save(OUT / "molecule_bits.npy", fp)
    rec = dict(molecules=len(mols), by_side=mols.side.value_counts().to_dict(),
               formulas_by_side=mols.groupby("side").formula.nunique().to_dict(), fingerprint_failed=int((~ok).sum()),
               left_out={k: len(v) for k, v in leave.items()}, left_out_total=len(out_keys & set(e.inchikey14)),
               placeholder_test_rows_unmatched=unmatched, evaluation_keys=len(ev), heldout_keys=len(ho),
               fingerprint=f"Morgan radius 2, {NBITS} bits, chirality off (rdFingerprintGenerator)",
               seconds_bits=round(time.time() - t0))
    (OUT / "split.json").write_text(json.dumps(rec, indent=1))
    (OUT / "left_out.json").write_text(json.dumps(leave, indent=0))
    print(rec)


# ---------------------------------------------------------------------------------------------------------- features

FINE, COARSE = 0.01, 1.0
MZ_MAX = 1500.0
N_FINE = int(MZ_MAX / FINE) + 300          # m/z or loss (shifted by 2 Da) at 0.01 Da
N_COARSE = int(MZ_MAX / COARSE) + 4
BLOCK = 2 * (N_FINE + N_COARSE)            # one channel: fine and coarse m/z, fine and coarse loss
ADDUCTS = ["[M+H]+", "[2M+Na]+", "[M-H]-", "[2M+H]+", "[2M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+Cl]-",
           "[M+K]+"]
ENERGIES = ["20", "40", "60", "20,40,60"]
N_META = (len(ADDUCTS) + 1) + (len(ENERGIES) + 1) + 160   # adduct, energy, precursor m/z in 10 Da bins


def arm_channels(arm: str) -> tuple[bool, bool]:
    return {"a": (True, False), "b": (True, True), "c": (False, True)}[arm]


class Features:
    """Token indices and weights of a batch of spectra, computed from the peak arrays (memory-mapped)."""

    def __init__(self, arm: str, empty: bool = False, src: Path = OUT):
        self.kept, self.small = arm_channels(arm)
        self.empty = empty            # every peak left out, the layout kept: the arm's reading from its other inputs alone
        self.mz = np.load(src / "peak_mz.npy", mmap_mode="r")
        self.rel = np.load(src / "peak_rel.npy", mmap_mode="r")
        self.flag = np.load(src / "peak_small.npy", mmap_mode="r")
        n_ch = int(self.kept) + int(self.small)
        self.n_tokens = n_ch * BLOCK + N_META

    def batch(self, starts, lens, prec, adduct_i, energy_i):
        total = int(lens.sum())
        b = len(lens)
        seg = np.repeat(np.arange(b), lens)
        idx = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens) + np.repeat(starts, lens)
        mz = np.asarray(self.mz[idx], np.float64)
        rel = np.asarray(self.rel[idx], np.float64)
        sm = np.asarray(self.flag[idx]).astype(bool)
        use = ((sm & self.small) | (~sm & self.kept)) & (not self.empty)
        mz, rel, sm, seg = mz[use], rel[use], sm[use], seg[use]
        loss = np.repeat(prec, lens)[use] - mz + 2.0
        w = np.where(sm, np.sqrt(rel / 1e-3), np.sqrt(rel))
        ch = np.where(sm & self.kept, 1, 0)        # arm b: the small peaks are the second block; arm c: the first
        # L2-normalise each spectrum's channel, so that a channel's scale does not depend on its number of peaks
        key = seg * 2 + ch
        ss = np.bincount(key, weights=w * w, minlength=2 * b)
        w = w / np.sqrt(np.maximum(ss[key], 1e-12))
        base = ch * BLOCK
        f_mz = np.clip((mz / FINE).astype(np.int64), 0, N_FINE - 1)
        c_mz = np.clip((mz / COARSE).astype(np.int64), 0, N_COARSE - 1)
        f_lo = np.clip((loss / FINE).astype(np.int64), 0, N_FINE - 1)
        c_lo = np.clip((loss / COARSE).astype(np.int64), 0, N_COARSE - 1)
        toks = np.stack([base + f_mz, base + N_FINE + c_mz, base + N_FINE + N_COARSE + f_lo,
                         base + 2 * N_FINE + N_COARSE + c_lo], 1).ravel()
        wts = np.repeat(w, 4) * 0.5
        segs = np.repeat(seg, 4)
        m0 = (int(self.kept) + int(self.small)) * BLOCK
        meta_t = np.stack([m0 + adduct_i, m0 + len(ADDUCTS) + 1 + energy_i,
                           m0 + len(ADDUCTS) + len(ENERGIES) + 2 + np.clip((prec / 10).astype(np.int64), 0, 159)], 1).ravel()
        toks = np.concatenate([toks, meta_t])
        wts = np.concatenate([wts, np.ones(3 * b)])
        segs = np.concatenate([segs, np.repeat(np.arange(b), 3)])
        o = np.argsort(segs, kind="stable")
        offsets = np.concatenate([[0], np.cumsum(np.bincount(segs, minlength=b))[:-1]])
        return toks[o], wts[o].astype(np.float32), offsets


def spectra_table(sides=("train", "dev", "validation")) -> pd.DataFrame:
    meta = pd.read_parquet(OUT / "spectra.parquet", columns=[
        "rg", "row_in_rg", "lib", "inchikey14", "formula", "adduct", "precursor_mz", "base_peak_intensity", "energy",
        "n_kept", "n_small", "small_share", "start"])
    mols = pd.read_parquet(OUT / "molecules.parquet")
    s = meta[(meta.lib == "enveda-180") & (meta.n_kept > 0)].merge(
        mols[["inchikey14", "mol", "side", "fp_ok"]], on="inchikey14")
    s = s[s.fp_ok & s.side.isin(sides)].reset_index(drop=True)
    s["adduct_i"] = [ADDUCTS.index(a) if a in ADDUCTS else len(ADDUCTS) for a in s.adduct]
    s["energy_i"] = [ENERGIES.index(x) if x in ENERGIES else len(ENERGIES) for x in s.energy]
    s["family"] = s.adduct.map(family)
    return s


# ---------------------------------------------------------------------------------------------------------- model

def make_model(n_tokens: int, dim: int = 256, hidden: int = 512):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bag = nn.EmbeddingBag(n_tokens, dim, mode="sum", sparse=True)
            nn.init.normal_(self.bag.weight, std=0.02)
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(hidden, NBITS))

        def forward(self, toks, offsets, wts):
            return self.head(self.bag(toks, offsets, per_sample_weights=wts))
    torch.manual_seed(SEED)
    return Net()


def run_batches(feat, s, order, bs, fn):
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        r = s.iloc[j]
        toks, wts, offs = feat.batch(r.start.to_numpy(), (r.n_kept + r.n_small).to_numpy(), r.precursor_mz.to_numpy(),
                                     r.adduct_i.to_numpy(), r.energy_i.to_numpy())
        fn(j, toks, wts, offs)


def cmd_train(args):
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    import torch
    torch.set_num_threads(args.threads)
    arm = args.arm
    feat = Features(arm)
    s = spectra_table(("train", "dev"))
    if args.max_spectra:
        tr_idx = np.flatnonzero(s.side == "train")
        rng = np.random.default_rng(SEED)
        keep = rng.choice(tr_idx, min(args.max_spectra, len(tr_idx)), replace=False)
        s = pd.concat([s.iloc[np.sort(keep)], s[s.side == "dev"]], ignore_index=True)
    s = s[["start", "n_kept", "n_small", "precursor_mz", "adduct_i", "energy_i", "mol", "side"]].copy()
    s["side"] = s.side.astype("category")
    packed = np.load(OUT / "molecule_bits.npy")   # unpacked per batch: the float matrix would be 1.5 GB

    class Y:
        def __getitem__(self, m):
            return torch.from_numpy(np.unpackbits(packed[m], axis=1).astype(np.float32))
    y_all = Y()
    tr = np.flatnonzero(s.side == "train")
    dv = np.flatnonzero(s.side == "dev")
    mol = s.mol.to_numpy()
    model = make_model(feat.n_tokens)
    sparse_p = [model.bag.weight]
    dense_p = [p for n, p in model.named_parameters() if not n.startswith("bag.")]
    opt_s = torch.optim.SparseAdam(sparse_p, lr=args.lr)
    opt_d = torch.optim.Adam(dense_p, lr=args.lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    out = OUT / f"arm_{arm}"
    out.mkdir(parents=True, exist_ok=True)
    log = []
    best = (np.inf, -1)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        order = tr[rng.permutation(len(tr))]
        tot = [0.0, 0]

        def step(j, toks, wts, offs):
            logits = model(torch.from_numpy(toks), torch.from_numpy(offs), torch.from_numpy(wts))
            loss = lossf(logits, y_all[mol[j]])
            opt_s.zero_grad(); opt_d.zero_grad()
            loss.backward()
            opt_s.step(); opt_d.step()
            tot[0] += float(loss) * len(j); tot[1] += len(j)
        run_batches(feat, s, order, args.batch, step)
        model.eval()
        dl = [0.0, 0]
        with torch.no_grad():
            def dstep(j, toks, wts, offs):
                logits = model(torch.from_numpy(toks), torch.from_numpy(offs), torch.from_numpy(wts))
                dl[0] += float(lossf(logits, y_all[mol[j]])) * len(j); dl[1] += len(j)
            run_batches(feat, s, dv, 2048, dstep)
        rec = dict(epoch=ep + 1, train_bce=tot[0] / tot[1], dev_bce=dl[0] / dl[1], seconds=round(time.time() - t0))
        log.append(rec)
        print(arm, rec, flush=True)
        if rec["dev_bce"] < best[0]:
            best = (rec["dev_bce"], ep + 1)
            torch.save(model.state_dict(), out / "model.pt")
        elif ep + 1 - best[1] >= args.patience:
            break
    (out / "train.json").write_text(json.dumps(dict(arm=arm, best_epoch=best[1], best_dev_bce=best[0], log=log,
                                                    train_spectra=len(tr), dev_spectra=len(dv), n_tokens=feat.n_tokens,
                                                    args=vars(args)), indent=1))


def load_model(arm, empty=False, src=OUT):
    import torch
    feat = Features(arm, empty, src)
    model = make_model(feat.n_tokens)
    model.load_state_dict(torch.load(OUT / f"arm_{arm}" / "model.pt", weights_only=True))
    model.eval()
    return feat, model


def predict_logits(arm, s, threads, empty=False, src=OUT):
    import torch
    torch.set_num_threads(threads)
    feat, model = load_model(arm, empty, src)
    out = np.zeros((len(s), NBITS), np.float32)
    with torch.no_grad():
        def f(j, toks, wts, offs):
            out[j] = model(torch.from_numpy(toks), torch.from_numpy(offs), torch.from_numpy(wts)).numpy()
        run_batches(feat, s, np.arange(len(s)), 2048, f)
    return out


def cmd_predict(args):
    side = args.side
    s = spectra_table((side,))
    s.to_parquet(OUT / f"{side}_spectra.parquet")
    lg = predict_logits(args.arm, s, args.threads, args.empty)
    units, z = unit_logits(s, lg)   # kept per (molecule, adduct family) only: the spectra's logits would be 0.4 GB an arm
    units.to_parquet(OUT / f"{side}_units.parquet")
    name = f"{side}_logits_empty.npy" if args.empty else f"{side}_logits.npy"
    np.save(OUT / f"arm_{args.arm}" / name, z.astype(np.float16))


def isomer_ranks(units: pd.DataFrame, z: np.ndarray, cands, bits) -> tuple[np.ndarray, np.ndarray]:
    first, rr = np.zeros(len(units)), np.zeros(len(units))
    for i, (m, f) in enumerate(zip(units.mol, units.formula)):
        c = cands[f]
        first[i], rr[i], _ = rank_one(bits[c].astype(np.float32) @ z[i], int(np.searchsorted(c, m)))
    return first, rr


FUSION_GRID = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def cmd_fusion(args):
    """The late fusion z(a) + w (z(c) - z(p)): w chosen on the dev molecules, read once on the validation molecules."""
    mols = pd.read_parquet(OUT / "molecules.parquet")
    bits = np.unpackbits(np.load(OUT / "molecule_bits.npy"), axis=1)
    cands = mols.groupby("formula").mol.apply(lambda x: np.sort(x.to_numpy()))
    load = lambda arm, side, empty=False: np.load(OUT / f"arm_{arm}" / f"{side}_logits{'_empty' if empty else ''}.npy").astype(np.float32)
    du = pd.read_parquet(OUT / "dev_units.parquet")
    za, zc, zp = load("a", "dev"), load("c", "dev"), load("c", "dev", True)
    grid = []
    for w in FUSION_GRID:
        f, r = isomer_ranks(du, za + w * (zc - zp), cands, bits)
        grid.append(dict(w=w, first=float(f.mean()), mrr=float(r.mean()),
                         first_mh=float(f[du.family == "[M+H]+"].mean())))
        print(grid[-1], flush=True)
    best = max(grid, key=lambda g: (g["first"], -g["w"]))
    vu = pd.read_parquet(OUT / "validation_units.parquet")
    za, zc, zp = load("a", "validation"), load("c", "validation"), load("c", "validation", True)
    fa, ra = isomer_ranks(vu, za, cands, bits)
    ff, rf = isomer_ranks(vu, za + best["w"] * (zc - zp), cands, bits)
    vu.assign(first_f=ff, rr_f=rf).to_parquet(OUT / "fusion_units.parquet")
    rows = []
    for fam, m in [("[M+H]+", vu.family == "[M+H]+"), ("[M-H]-", vu.family == "[M-H]-"), ("other", vu.family == "other"),
                   ("all families", np.ones(len(vu), bool))]:
        m = np.asarray(m)
        cl = vu.mol.to_numpy()[m] if fam == "all families" else None
        row = dict(family=fam, units=int(m.sum()), first_a=float(fa[m].mean()), first_fused=float(ff[m].mean()),
                   mrr_a=float(ra[m].mean()), mrr_fused=float(rf[m].mean()))
        for k, x, y in (("first", ff, fa), ("mrr", rf, ra)):
            d = (x - y)[m]
            lo, hi = boot(d, cl)
            row[f"{k} fused-a"], row[f"{k} lo"], row[f"{k} hi"] = float(d.mean()), lo, hi
        rows.append(row)
        print(row, flush=True)
    (OUT / "fusion.json").write_text(json.dumps(dict(dev_grid=grid, chosen_w=best["w"], validation=rows,
                                                      dev_units=len(du)), indent=1))


# ---------------------------------------------------------------------------------------------------------- isomer test

ARMS = ("a", "b", "c")
# the readings: each arm, and "p", arm (c)'s model with every peak left out (adduct, energy and precursor alone): the
# fingerprint prior that any arm can read without a peak, the baseline for "is (c) above chance"
READINGS = {"a": ("a", "validation_logits.npy"), "b": ("b", "validation_logits.npy"), "c": ("c", "validation_logits.npy"),
            "p": ("c", "validation_logits_empty.npy")}


def readings() -> list[str]:
    return [r for r, (arm, f) in READINGS.items() if (OUT / f"arm_{arm}" / f).exists()]


def unit_logits(s: pd.DataFrame, lg: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """One unit per (molecule, adduct family): its spectra's logits averaged."""
    key = s.mol.astype(np.int64) * 3 + s.family.map({"[M+H]+": 0, "[M-H]-": 1, "other": 2}).astype(np.int64)
    codes, inv = np.unique(key.to_numpy(), return_inverse=True)
    z = np.zeros((len(codes), lg.shape[1]), np.float64)
    np.add.at(z, inv, lg.astype(np.float64))
    n = np.bincount(inv)
    z /= n[:, None]
    g = s.assign(unit=inv).groupby("unit")
    units = pd.DataFrame(dict(mol=g.mol.first(), family=g.family.first(), formula=g.formula.first(),
                              base=g.base_peak_intensity.median(), n_spectra=n, n_kept=g.n_kept.median(),
                              n_small=g.n_small.median(), small_share=g.small_share.median()))
    return units.reset_index(drop=True), z.astype(np.float32)


def rank_one(sc: np.ndarray, t: int) -> tuple[float, float, int]:
    """(first-place share, reciprocal rank, rank) of position t, ties broken at random (expected values)."""
    g = int((sc > sc[t]).sum())
    k = int((sc == sc[t]).sum())       # itself included
    rr = float(np.mean(1.0 / (g + 1 + np.arange(k))))
    return (1.0 / k if g == 0 else 0.0), rr, g + 1 + (k - 1) / 2


def tanimoto(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    inter = (pred & true).sum(1)
    union = (pred | true).sum(1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def cmd_isomers(args):
    s = pd.read_parquet(OUT / "validation_spectra.parquet")
    mols = pd.read_parquet(OUT / "molecules.parquet")
    bits = np.unpackbits(np.load(OUT / "molecule_bits.npy"), axis=1)
    cands = mols.groupby("formula").mol.apply(lambda x: np.sort(x.to_numpy()))
    rows = None
    units = pd.read_parquet(OUT / "validation_units.parquet")
    for arm in readings():
        z = np.load(OUT / f"arm_{READINGS[arm][0]}" / READINGS[arm][1]).astype(np.float32)
        if rows is None:
            rows = units.copy()
            rows["n_candidates"] = [len(cands[f]) for f in units.formula]
        tan = tanimoto(z > 0, bits[units.mol.to_numpy()].astype(bool))
        first, rr, rank = [], [], []
        for i, (m, f) in enumerate(zip(units.mol, units.formula)):
            c = cands[f]
            sc = bits[c].astype(np.float32) @ z[i]
            a, b, r = rank_one(sc, int(np.searchsorted(c, m)))
            first.append(a); rr.append(b); rank.append(r)
        rows[f"tanimoto_{arm}"] = tan
        rows[f"first_{arm}"] = first
        rows[f"rr_{arm}"] = rr
        rows[f"rank_{arm}"] = rank
        print(arm, rows.groupby("family")[[f"first_{arm}", f"rr_{arm}", f"tanimoto_{arm}"]].mean().round(3).to_dict(), flush=True)
    rows.to_parquet(OUT / "isomer_test.parquet")


def cmd_index_isomers(args):
    """The harder reading: each sampled validation unit's candidates are every key the isomer index files under its
    formula (the pipeline's own candidates of that formula), the answer added when the index lacks it."""
    from pipeline.formula.rules import pack_keys, parse_formula
    from pipeline.formula_to_isomer import INDEX_DIR
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.formula_to_isomer.structures import competition_key
    s = pd.read_parquet(OUT / "validation_spectra.parquet")
    mols = pd.read_parquet(OUT / "molecules.parquet")
    bits = np.unpackbits(np.load(OUT / "molecule_bits.npy"), axis=1)
    ix = Index(INDEX_DIR)
    zs = {}
    units = None
    arms = readings()
    units = pd.read_parquet(OUT / "validation_units.parquet")
    for arm in arms:
        zs[arm] = np.load(OUT / f"arm_{READINGS[arm][0]}" / READINGS[arm][1]).astype(np.float32)
    if (OUT / "fusion.json").exists() and {"a", "c", "p"} <= set(arms):   # the late fusion, w as chosen on the dev molecules
        w = json.loads((OUT / "fusion.json").read_text())["chosen_w"]
        zs["f"] = zs["a"] + w * (zs["c"] - zs["p"])
        arms = arms + ["f"]
    rng = np.random.default_rng(SEED)
    pick = []
    for fam, k in (("[M+H]+", args.n), ("[M-H]-", args.n // 2)):
        idx = np.flatnonzero(units.family == fam)
        pick += list(rng.choice(idx, min(k, len(idx)), replace=False))
    out = []
    skipped = dict(too_many=0, no_formula=0)
    for u in pick:
        m = int(units.mol[u]); f = units.formula[u]
        cnt = parse_formula(f)
        if cnt is None:
            skipped["no_formula"] += 1; continue
        t = ix.entries(pack_keys(cnt[None])[0])
        if t.num_rows > args.max_candidates:
            skipped["too_many"] += 1; continue
        d = pd.DataFrame(dict(key=t.column("key").to_pylist(), smiles=t.column("smiles").to_pylist())).drop_duplicates("key")
        ans = competition_key(mols.smiles[m])
        out.append(dict(unit=u, mol=m, family=units.family[u], formula=f, answer_key=ans, keys=d.key.to_numpy(),
                        smiles=d.smiles.to_numpy(), answer_in_index=bool(ans in set(d.key))))
    allsmi = np.concatenate([o["smiles"] for o in out])
    t0 = time.time()
    fp, ok = parallel_bits(list(allsmi), args.processes)
    print("fingerprints", len(allsmi), f"{time.time() - t0:.0f}s", flush=True)
    fp = np.unpackbits(fp, axis=1)
    res = []
    pos = 0
    for o in out:
        n = len(o["keys"])
        B = fp[pos:pos + n][ok[pos:pos + n]]
        keys = o["keys"][ok[pos:pos + n]]
        pos += n
        if o["answer_in_index"]:
            t = int(np.flatnonzero(keys == o["answer_key"])[0])
        else:
            B = np.vstack([B, bits[o["mol"]][None]]); t = len(B) - 1
        row = dict(unit=o["unit"], mol=o["mol"], family=o["family"], formula=o["formula"], n_candidates=len(B),
                   answer_in_index=o["answer_in_index"], base=float(units.base[o["unit"]]))
        Bf = B.astype(np.float32)
        for arm in arms:
            a, b, r = rank_one(Bf @ zs[arm][o["unit"]], t)
            row[f"first_{arm}"], row[f"rr_{arm}"], row[f"rank_{arm}"] = a, b, r
        res.append(row)
    r = pd.DataFrame(res)
    r.to_parquet(OUT / "index_isomer_test.parquet")
    (OUT / "index_isomer_test.json").write_text(json.dumps(dict(sampled=len(pick), read=len(r), skipped=skipped,
                                                                 max_candidates=args.max_candidates), indent=1))
    print(skipped, r.groupby("family")[[f"first_{a}" for a in arms] + [f"rr_{a}" for a in arms]].mean().round(4))


# ---------------------------------------------------------------------------------------------------------- report

def boot(diff: np.ndarray, cluster: np.ndarray | None = None, n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    if cluster is None:
        idx = rng.integers(0, len(diff), (n, len(diff)))
        m = diff[idx].mean(1)
    else:
        codes, inv = np.unique(cluster, return_inverse=True)
        sums = np.bincount(inv, weights=diff); cnts = np.bincount(inv)
        idx = rng.integers(0, len(codes), (n, len(codes)))
        m = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(r: pd.DataFrame, by: str | None, label: str) -> list[dict]:
    out = []
    groups = [("all families", r)] if by is None else list(r.groupby(by, observed=True, sort=False))
    for g, d in groups:
        row = {label: g, "units": len(d), "molecules": d.mol.nunique(), "candidates (median)": float(d.n_candidates.median()),
               "chance first": float((1 / d.n_candidates).mean())}
        for arm in list(READINGS) + ["f"]:
            if f"first_{arm}" not in d:
                continue
            if f"tanimoto_{arm}" in d:
                row[f"tanimoto {arm}"] = float(d[f"tanimoto_{arm}"].mean())
            row[f"first {arm}"] = float(d[f"first_{arm}"].mean())
            row[f"MRR {arm}"] = float(d[f"rr_{arm}"].mean())
        cl = d.mol.to_numpy() if by is None else None
        for x, y in (("b", "a"), ("c", "a")):
            for k, col in (("first", "first"), ("MRR", "rr")):
                diff = (d[f"{col}_{x}"] - d[f"{col}_{y}"]).to_numpy()
                lo, hi = boot(diff, cl)
                row[f"{k} {x}-{y}"] = float(diff.mean()); row[f"{k} {x}-{y} lo"] = lo; row[f"{k} {x}-{y} hi"] = hi
        if "first_f" in d:
            for k, col in (("first", "first"), ("MRR", "rr")):
                diff = (d[f"{col}_f"] - d[f"{col}_a"]).to_numpy()
                lo, hi = boot(diff, cl)
                row[f"{k} f-a"] = float(diff.mean()); row[f"{k} f-a lo"] = lo; row[f"{k} f-a hi"] = hi
        lo, hi = boot((d.first_b - d.first_a).to_numpy(), d.formula.to_numpy())   # a stricter interval: formula groups
        row["first b-a lo (formula groups)"], row["first b-a hi (formula groups)"] = lo, hi
        c_lo, c_hi = boot((d.first_c - 1 / d.n_candidates).to_numpy(), cl)
        row["first c - chance lo"], row["first c - chance hi"] = c_lo, c_hi
        if "first_p" in d:
            for k, col in (("first", "first"), ("MRR", "rr")):
                diff = (d[f"{col}_c"] - d[f"{col}_p"]).to_numpy()
                lo, hi = boot(diff, cl)
                row[f"{k} c-p"] = float(diff.mean()); row[f"{k} c-p lo"] = lo; row[f"{k} c-p hi"] = hi
        out.append(row)
    return out


def cmd_report(args):
    r = pd.read_parquet(OUT / "isomer_test.parquet")
    if (OUT / "fusion_units.parquet").exists():
        fu = pd.read_parquet(OUT / "fusion_units.parquet")
        assert (fu.mol.to_numpy() == r.mol.to_numpy()).all() and (fu.family.to_numpy() == r.family.to_numpy()).all()
        r["first_f"], r["rr_f"] = fu.first_f.to_numpy(), fu.rr_f.to_numpy()
        res_fusion = json.loads((OUT / "fusion.json").read_text())
    else:
        res_fusion = None
    order = {"[M+H]+": 0, "[M-H]-": 1, "other": 2}
    r = r.sort_values("family", key=lambda x: x.map(order))
    res = dict(by_family=table(r, "family", "family"), pooled=table(r, None, "pooled"), fusion=res_fusion)
    r["third"] = r.groupby("family").base.transform(lambda x: pd.qcut(x, 3, labels=["weak", "middle", "strong"]))
    thirds = []
    for fam, d in r.groupby("family", sort=False):
        for row in table(d, "third", "third"):
            row["family"] = fam
            row["base peak (median)"] = float(d[d.third == row["third"]].base.median())
            thirds.append(row)
    res["by_third"] = thirds
    # where the kept peaks miss
    miss = r[r.first_a < 1]
    res["kept_miss"] = dict(units=len(miss), first_b=float(miss.first_b.mean()), first_c=float(miss.first_c.mean()),
                            chance=float((1 / miss.n_candidates).mean()))
    p = OUT / "index_isomer_test.parquet"
    if p.exists():
        q = pd.read_parquet(p).sort_values("family", key=lambda x: x.map(order))
        res["index"] = table(q, "family", "family") + table(q, None, "pooled")
        res["index_record"] = json.loads((OUT / "index_isomer_test.json").read_text())
        res["index_answer_in_index"] = float(q.answer_in_index.mean())
    res["training"] = {arm: {k: v for k, v in json.loads((OUT / f"arm_{arm}" / "train.json").read_text()).items()
                             if k != "args"} for arm in ARMS}
    res["split"] = json.loads((OUT / "split.json").read_text())
    res["extract"] = json.loads((OUT / "extract.json").read_text())
    Path(args.out).write_text(json.dumps(res, indent=1))
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    for name in ("by_family", "pooled", "by_third", "index"):
        if name in res:
            print(name)
            print(pd.DataFrame(res[name]).map(fmt).T.to_string())
    print(res["kept_miss"])


# ---------------------------------------------------------------------------------------------------------- step 2
# Asked for by the user on 19 November 2026 (21:00 CET) although step 1 failed. The rule below was committed before
# the reading. The vendor set's runs and the harness of the reranking are those of the branch exp-small-peaks
# (pipeline/results/isomer_rank/scripts/small_peaks.py, copied: query_file, promoted_twins, the Rerank class, boot).

RUNS = MAIN / "build" / "evaluation_runs"     # main's runs of the vendor set (18 November 2026), read-only
VIEW = "up_to_3_spectra"
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
VENDOR_COL = VENDOR.replace("-", "_")
DEV = ("enveda_natural_products", "timsbench_plant_standards")
CUT = 25
S2 = OUT / "step2"
GRID = np.array([0.0] + [s * x for x in (0.125, 0.25, 0.5, 1, 2, 4, 8) for s in (1, -1)])
FUSION_W = 1.0   # the fusion's weight as chosen on the dev molecules (fusion.json); not chosen again
STEP2_TERMS = {"t_a": "(a) kept peaks", "t_c": "(c) small peaks", "t_f": "fused: (a) + 1 x ((c) - (p))"}
STEP2_RULE = (
    "Written before the step 2 reading (19 November 2026, 21:20 CET), on the user's request although step 1 failed. "
    "The models are the three already trained; nothing is trained again, and the fusion weight stays 1, as chosen on the dev "
    "molecules. Each molecule of Enveda natural products and TIMS Bench plant standards in folds 0 to 4 gets the mean of its "
    "query spectra's logits (every spectrum of the up_to_3_spectra query file, its raw peaks split into kept and small as in "
    "step 1) from arm (a), arm (c) and arm (c) with no peak (p). Each shortlisted candidate of the vendor set's library-off run "
    "(the rows with GLACIER's term) gets the log-likelihood of its Morgan bits under the predicted probabilities, which up to "
    "a constant per molecule is the sum of the logits over its set bits: t_a, t_c, and the fused t_f = t_a + (t_c - t_p). "
    "Point 3: the answer's place by each term alone among the shortlisted candidates of its formula, beside the vendor set's "
    "own terms. Point 4: each term centred on the mean of the shortlisted candidates of its formula (0 beyond the shortlist), "
    "divided by its standard deviation over the development rows, added to the vendor set's score with free weights, every "
    "other weight fixed: (a) alone, (c) alone, the fused term alone (one weight each), and (a) and (c) together (two "
    "weights). The weights are chosen on the grid 0, +-1/8, +-1/4, +-1/2, +-1, +-2, +-4, +-8 (for two terms, every pair) by "
    "the library-off MRR@25 of the molecules of both datasets in four of the folds 0 to 4 (ties to the smaller sum of |w|), "
    "and read on the fifth. The reading: the paired difference in MRR@25 against the vendor set on Enveda natural products "
    "(168 molecules), board-like (twins hidden: formula-only's library hits first, then the order) and library off, with a "
    "95 % bootstrap interval over molecules (2,000 resamples), and the paired difference of '(a) and (c)' against "
    "'(a) alone'. Point 5: the same split by the largest number of small peaks in a query spectrum of the molecule (under "
    "20, 20 to 99, 100 or more) and by thirds of its strongest base peak. The pass mark (the task's): the small peaks earn a "
    "term only if '(a) and (c)' gains +0.010 or more board-like on Enveda natural products with its interval above 0, and "
    "more than '(a) alone' gains (the paired difference of the two above 0). Whatever the result, no stage option is built "
    "and CASMI is not read.")


def query_file(ds: str) -> Path:
    return Path(json.loads((RUNS / ds / VIEW / "reading.json").read_text())["query_file"])


def per_molecule(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(RUNS / ds / VIEW / "per_molecule.parquet")
    d["fold"] = d.fold.astype(str)
    return d


def molecules_of(ds: str) -> list:
    d = per_molecule(ds)
    return sorted(d.index[d.fold.isin(["0", "1", "2", "3", "4"])])


def ranked_path(ds: str) -> Path:
    return RUNS / ds / VIEW / f"isomer_rank_{VENDOR_COL}_nolib" / "ranked.parquet"


def step2_overlap() -> dict:
    """How many molecules of the two datasets were among the models' molecules (training, dev or validation), by the
    plain InChIKey block and by the competition key of the enveda-180 molecules of the answers' formulas."""
    from pipeline.evaluation import catalog
    from pipeline.formula_to_isomer.structures import competition_key
    mols = pd.read_parquet(OUT / "molecules.parquet")
    left = json.loads((OUT / "left_out.json").read_text())["evaluation"]
    out = {"left_out_evaluation_molecules": {}}
    for ds in catalog.index()["datasets"]:
        a = catalog.answers(ds)
        hit = sorted(set(left) & (set(a.plain_ik14.dropna()) | set(a.metric_key.dropna())))
        if hit:
            out["left_out_evaluation_molecules"][ds] = hit
    for ds in DEV:
        a = catalog.answers(ds)
        plain = set(a.plain_ik14.dropna()) | set(a.metric_key.dropna())
        same_formula = mols[mols.formula.isin(set(a.formula.dropna()))]
        ckeys = {competition_key(s) for s in same_formula.smiles}
        out[ds] = {"answers": int(a.case_id.nunique()),
                   "in_models_molecules_by_plain_key": int(mols.inchikey14.isin(plain).sum()),
                   "enveda180_molecules_of_the_answers_formulas": int(len(same_formula)),
                   "in_models_molecules_by_competition_key": int(len(ckeys & set(a.metric_key.dropna()))),
                   "by_side_of_those_formulas": same_formula.side.value_counts().to_dict()}
    return out


def cmd_step2_prepare(args):
    """The query spectra split into kept and small peaks, the three readings' logits per molecule, and every shortlisted
    candidate's terms."""
    import pyarrow.parquet as pq
    from pipeline.evaluation import catalog
    S2.mkdir(parents=True, exist_ok=True)
    rec = {"overlap": step2_overlap()}
    print(rec, flush=True)
    raw = pd.read_parquet(OUT / "spectra.parquet", columns=["lib", "precursor_mz", "base_peak_intensity", "adduct", "n_kept", "n_small"])
    raw = raw[raw.lib == "enveda-np-examples"].drop(columns="lib")
    for ds in DEV:
        d = S2 / ds
        d.mkdir(parents=True, exist_ok=True)
        mols = set(molecules_of(ds))
        t = pq.read_table(query_file(ds), columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                                                   "precursor_mz", "base_peak_intensity", "adduct", "collision_energy_ev"]).to_pandas()
        t = t[t.molecule_id.isin(mols)].reset_index(drop=True)
        mzs, rels, flags, recs = [], [], [], []
        for r in t.itertuples():
            s = split_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if s is None:
                continue
            km, kr, sm, sr = s
            mzs += [km.astype(np.float32), sm.astype(np.float32)]
            rels += [kr.astype(np.float32), sr.astype(np.float32)]
            flags += [np.zeros(len(km), np.int8), np.ones(len(sm), np.int8)]
            e = ",".join(f"{x:g}" for x in r.collision_energy_ev) if r.collision_energy_ev is not None else ""
            recs.append(dict(molecule_id=r.molecule_id, spectrum_id=r.spectrum_id, adduct=r.adduct, energy=e,
                             precursor_mz=float(r.precursor_mz), base_peak_intensity=float(r.base_peak_intensity),
                             n_kept=len(km), n_small=len(sm)))
        q = pd.DataFrame(recs)
        q["start"] = np.r_[0, np.cumsum((q.n_kept + q.n_small).to_numpy())[:-1]]
        q["adduct_i"] = [ADDUCTS.index(a) if a in ADDUCTS else len(ADDUCTS) for a in q.adduct]
        q["energy_i"] = [ENERGIES.index(x) if x in ENERGIES else len(ENERGIES) for x in q.energy]
        np.save(d / "peak_mz.npy", np.concatenate(mzs))
        np.save(d / "peak_rel.npy", np.concatenate(rels))
        np.save(d / "peak_small.npy", np.concatenate(flags))
        q.to_parquet(d / "queries.parquet")
        # the raw rows: Enveda natural products' query spectra are enveda-np-examples rows of the training file
        if ds == "enveda_natural_products":
            m = q.merge(raw.drop_duplicates(["precursor_mz", "base_peak_intensity", "adduct"]),
                        on=["precursor_mz", "base_peak_intensity", "adduct"], how="left", suffixes=("", "_raw"))
            rec[f"{ds}_raw_rows"] = {"query_spectra": len(q), "matched": int(m.n_kept_raw.notna().sum()),
                                     "same_kept_and_small_counts": int(((m.n_kept == m.n_kept_raw) & (m.n_small == m.n_small_raw)).sum())}
            print(rec[f"{ds}_raw_rows"], flush=True)
        z = {}
        for name, arm, empty in (("a", "a", False), ("c", "c", False), ("p", "c", True)):
            lg = predict_logits(arm, q, args.threads, empty, src=d)
            z[name] = pd.DataFrame(lg).groupby(q.molecule_id.to_numpy()).mean()
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = pq.read_table(ranked_path(ds), columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "spectral",
                                                    "simulated", "fragment", "analogue"]).to_pandas()
        r = r[r.molecule_id.isin(mols) & r.simulated.notna()].reset_index(drop=True)    # the shortlisted rows
        r["answer"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
        distinct = sorted(r.smiles.unique())
        fp, ok = parallel_bits(distinct, args.processes)
        B = dict(zip(distinct, np.unpackbits(fp, axis=1).astype(np.float32)))
        Y = np.stack([B[s] for s in r.smiles])
        for name in ("a", "c", "p"):
            Z = z[name].reindex(r.molecule_id.to_numpy()).to_numpy(np.float32)
            r[f"t_{name}"] = np.einsum("ij,ij->i", Y, Z)
        r["t_f"] = r.t_a + FUSION_W * (r.t_c - r.t_p)
        r.drop(columns=["smiles"]).to_parquet(S2 / f"terms_{ds}.parquet")
        rec[ds] = {"query_spectra": len(q), "molecules": int(q.molecule_id.nunique()), "shortlisted_rows": len(r),
                   "structures": len(distinct), "fingerprint_failed": int((~ok).sum()),
                   "median_small_per_spectrum": float(q.n_small.median()),
                   "answers_shortlisted": int(r.groupby("molecule_id").answer.any().sum())}
        print(ds, rec[ds], flush=True)
    (S2 / "prepare.json").write_text(json.dumps(rec, indent=1))


def promoted_twins(ds: str) -> dict:
    import pyarrow.parquet as pq
    r = pq.read_table(RUNS / ds / VIEW / "isomer_rank_formula_only_twins" / "ranked.parquet",
                      columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


class Rerank:
    """One dataset's vendor-set run held in arrays, so that score + sum of w * term can be ordered fast per molecule."""

    def __init__(self, ds: str, cols: list):
        import pyarrow.parquet as pq
        from pipeline.evaluation import catalog
        mols = molecules_of(ds)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = pq.read_table(ranked_path(ds), columns=["molecule_id", "rank", "key", "formula_key", "formula_rank", "score"]).to_pandas()
        r = r[r.molecule_id.isin(set(mols))]
        tt = pd.read_parquet(S2 / f"terms_{ds}.parquet", columns=["molecule_id", "key"] + cols)
        r = r.merge(tt, on=["molecule_id", "key"], how="left")
        prom = promoted_twins(ds)
        self.mols, self.items = [], []
        for m, g in r.groupby("molecule_id", sort=True):
            g = g.sort_values("rank")
            ans = np.array([k in acc.get(m, ()) for k in g.key])
            p = prom.get(m, [])
            pa = [i for i, k in enumerate(p) if k in acc.get(m, ())]
            fk = g.formula_key.to_numpy()
            terms = {}
            for c in cols:
                v = g[c].to_numpy(np.float64)
                t = np.zeros(len(g))
                for k in np.unique(fk):
                    i = np.flatnonzero((fk == k) & np.isfinite(v))
                    if len(i):
                        t[i] = v[i] - v[i].mean()
                terms[c] = t
            self.mols.append(m)
            self.items.append(dict(score=g.score.to_numpy(np.float64), frank=g.formula_rank.to_numpy(), rank=g["rank"].to_numpy(),
                                   ans=ans, n_prom=len(p), prom_answer=(pa[0] + 1) if pa else None,
                                   in_p=np.array([k in set(p) for k in g.key]), terms=terms))
        missing = sorted(set(mols) - set(self.mols))
        if missing:
            raise RuntimeError(f"{ds}: {len(missing)} molecules without a ranked row")

    def places(self, ws: dict) -> tuple[np.ndarray, np.ndarray]:
        """(library-off place, board-like place) per molecule under score + sum of w * term (terms already scaled)."""
        off, board = [], []
        for it in self.items:
            s = it["score"].copy()
            for c, w in ws.items():
                if w != 0:
                    s = s + w * it["terms"][c]
            o = np.lexsort((it["rank"], it["frank"], -s))
            a = np.flatnonzero(it["ans"][o])
            off.append(a[0] + 1.0 if len(a) else np.inf)
            if it["prom_answer"] is not None:
                board.append(float(it["prom_answer"]))
            else:
                keep = o[~it["in_p"][o]]
                b = np.flatnonzero(it["ans"][keep])
                board.append(it["n_prom"] + b[0] + 1.0 if len(b) else np.inf)
        return np.array(off), np.array(board)


def rr25(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(p <= CUT, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def boot2(diff: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    if len(d) == 0:
        return {"molecules": 0}
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return {"diff": round(float(d.mean()), 4), "lo": round(float(np.quantile(bs, 0.025)), 4),
            "hi": round(float(np.quantile(bs, 0.975)), 4), "molecules": int(len(d)), "better": int((d > 0).sum()),
            "worse": int((d < 0).sum())}


def alone_places(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per molecule whose answer is shortlisted with a rival of its formula: the answer's place among the shortlisted
    candidates of its formula by `col` alone (ties shared), the expected share first, and the number of candidates."""
    rows = []
    for m, g in t.groupby("molecule_id", sort=True):
        a = g[g.answer]
        if a.empty:
            continue
        g = g[g.formula_key == a.formula_key.iloc[0]]
        if len(g) < 2:
            continue
        v = g[col].to_numpy(np.float64)
        va = v[g.answer.to_numpy()][0]
        v = np.where(np.isfinite(v), v, -np.inf)
        better, tied = int((v > va).sum()), int((v == va).sum()) - 1
        rows.append(dict(molecule_id=m, place=1 + better + tied / 2, first=(1.0 / (1 + tied)) if better == 0 else 0.0, n=len(g)))
    return pd.DataFrame(rows).set_index("molecule_id")


def step2_strata() -> dict:
    """Enveda natural products' molecules by the largest number of small peaks in one query spectrum and by thirds of
    the strongest base peak of their query spectra."""
    q = pd.read_parquet(S2 / "enveda_natural_products" / "queries.parquet")
    g = q.groupby("molecule_id").agg(n_small=("n_small", "max"), base=("base_peak_intensity", "max"))
    out = {"all": list(g.index)}
    for lab, m in (("under 20 small peaks", g.n_small < 20), ("20 to 99 small peaks", (g.n_small >= 20) & (g.n_small < 100)),
                   ("100 or more small peaks", g.n_small >= 100)):
        out[lab] = list(g.index[m])
    th = pd.qcut(g.base.rank(method="first"), 3, labels=["weak third", "middle third", "strong third"])
    for lab in ("weak third", "middle third", "strong third"):
        out[lab] = list(g.index[th == lab])
    out["_base"] = {str(k): v for k, v in g.base.groupby(th, observed=True).agg(["min", "median", "max"]).to_dict("index").items()}
    out["_small"] = {k: float(g.n_small.reindex(v).median()) for k, v in out.items() if not k.startswith("_")}
    return out


def cmd_step2_read(args):
    cols = list(STEP2_TERMS)
    rer = {ds: Rerank(ds, cols) for ds in DEV}
    rec = {"rule": STEP2_RULE, "reproduced": {}}
    for ds, R in rer.items():   # the harness reproduces the vendor set's places
        pm = per_molecule(ds)
        off, board = R.places({})
        ref_off = pm[f"place_{VENDOR_COL}_nolib"].reindex(R.mols).fillna(np.inf).to_numpy()
        ref_b = pm[f"place_{VENDOR_COL}_twins"].reindex(R.mols).fillna(np.inf).to_numpy()
        ref_off = np.where(ref_off > 100, np.inf, ref_off)
        ref_b = np.where(ref_b > 100 + np.array([it["n_prom"] for it in R.items]), np.inf, ref_b)
        rec["reproduced"][ds] = {"molecules": len(off), "library_off_differ": int((off != ref_off).sum()),
                                 "board_like_differ": int((board != ref_b).sum()),
                                 "mrr_library_off": round(float(rr25(off).mean()), 4), "mrr_board_like": round(float(rr25(board).mean()), 4)}
        print(ds, rec["reproduced"][ds], flush=True)
    # scale: the standard deviation of the centred term over the development rows of both datasets
    scale = {c: float(np.std(np.concatenate([it["terms"][c] for R in rer.values() for it in R.items]))) for c in cols}
    for R in rer.values():
        for it in R.items:
            for c in cols:
                it["terms"][c] = it["terms"][c] / scale[c]
    rec["scale_sd"] = scale
    folds = {ds: per_molecule(ds).fold.reindex(R.mols).to_numpy() for ds, R in rer.items()}
    st = step2_strata()
    rec["strata"] = {"base_peak_of_thirds": st["_base"], "median_largest_small_count": st["_small"],
                     "molecules": {k: len(v) for k, v in st.items() if not k.startswith("_")}}
    # point 3: each term alone
    rec["alone"] = {}
    t = pd.read_parquet(S2 / "terms_enveda_natural_products.parquet")
    t = t[t.molecule_id.isin(set(molecules_of("enveda_natural_products")))]
    for col in ["score", "spectral", "simulated", "fragment", "analogue"] + cols:
        p = alone_places(t, col)
        rec["alone"][col] = {}
        for k, ms in st.items():
            if k.startswith("_"):
                continue
            x = p.loc[p.index.intersection(ms)]
            rec["alone"][col][k] = {"molecules": len(x), "median_place": float(x.place.median()), "share_first": round(float(x["first"].mean()), 4),
                                    "chance_median_place": float(((x.n + 1) / 2).median()), "chance_share_first": round(float((1 / x.n).mean()), 4)}
    # point 4: cross-validated weights
    readings = {"(a) alone": ["t_a"], "(c) alone": ["t_c"], "fused alone": ["t_f"], "(a) and (c)": ["t_a", "t_c"]}
    base = {ds: tuple(rr25(x) for x in R.places({})) for ds, R in rer.items()}
    cv = {}
    rec["cv"] = {}
    for name, cs in readings.items():
        combos = [(w,) for w in GRID] if len(cs) == 1 else [(x, y) for x in GRID for y in GRID]
        tab = {ds: [R.places(dict(zip(cs, ws))) for ws in combos] for ds, R in rer.items()}
        off = {ds: np.array([rr25(o) for o, _ in tab[ds]]) for ds in rer}
        brd = {ds: np.array([rr25(b) for _, b in tab[ds]]) for ds in rer}
        cv_off = {ds: np.zeros(len(R.mols)) for ds, R in rer.items()}
        cv_b = {ds: np.zeros(len(R.mols)) for ds, R in rer.items()}
        chosen = {}
        cost = np.array([sum(abs(w) for w in ws) for ws in combos])
        for f in "01234":
            train = sum(off[ds][:, folds[ds] != f].sum(axis=1) for ds in rer) / sum(int((folds[ds] != f).sum()) for ds in rer)
            best = np.flatnonzero(train >= train.max() - 1e-12)
            j = int(best[np.argmin(cost[best])])
            chosen[f] = [float(w) for w in combos[j]]
            for ds in rer:
                h = folds[ds] == f
                cv_off[ds][h] = off[ds][j, h]
                cv_b[ds][h] = brd[ds][j, h]
        cv[name] = (cv_off, cv_b)
        r = {"terms": cs, "weights_by_held_out_fold_sd_units": chosen}
        for ds in rer:
            r[ds] = {"board_like": boot2(cv_b[ds] - base[ds][1]), "library_off": boot2(cv_off[ds] - base[ds][0]),
                     "vendor_board_like": round(float(base[ds][1].mean()), 4), "vendor_library_off": round(float(base[ds][0].mean()), 4)}
        e = "enveda_natural_products"
        R = rer[e]
        r["enveda_strata_board_like"] = {k: boot2((cv_b[e] - base[e][1])[np.isin(R.mols, ms)]) for k, ms in st.items() if not k.startswith("_")}
        r["enveda_strata_library_off"] = {k: boot2((cv_off[e] - base[e][0])[np.isin(R.mols, ms)]) for k, ms in st.items() if not k.startswith("_")}
        rec["cv"][name] = r
        print(name, chosen, r[e]["board_like"], r[e]["library_off"], flush=True)
    e = "enveda_natural_products"
    R = rer[e]
    d_b = cv["(a) and (c)"][1][e] - cv["(a) alone"][1][e]
    d_o = cv["(a) and (c)"][0][e] - cv["(a) alone"][0][e]
    rec["(a) and (c) minus (a) alone"] = {
        "board_like": boot2(d_b), "library_off": boot2(d_o),
        "strata_board_like": {k: boot2(d_b[np.isin(R.mols, ms)]) for k, ms in st.items() if not k.startswith("_")},
        "timsbench_board_like": boot2(cv["(a) and (c)"][1]["timsbench_plant_standards"] - cv["(a) alone"][1]["timsbench_plant_standards"])}
    ac = rec["cv"]["(a) and (c)"][e]["board_like"]
    rec["pass"] = bool(ac["diff"] >= 0.010 and ac["lo"] > 0 and rec["(a) and (c) minus (a) alone"]["board_like"]["diff"] > 0)
    print("(a) and (c) minus (a) alone", rec["(a) and (c) minus (a) alone"]["board_like"], "pass", rec["pass"], flush=True)
    rec["prepare"] = json.loads((S2 / "prepare.json").read_text())
    (ROOT / "pipeline/results/isomer_rank/small_peaks_learned_step2.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract"); p.add_argument("--processes", type=int, default=6)
    p = sub.add_parser("split"); p.add_argument("--processes", type=int, default=6)
    p = sub.add_parser("train"); p.add_argument("arm", choices=["a", "b", "c"])
    p.add_argument("--threads", type=int, default=2); p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=1); p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--max-spectra", type=int, default=0)
    p = sub.add_parser("predict"); p.add_argument("arm", choices=["a", "b", "c"]); p.add_argument("--threads", type=int, default=2)
    p.add_argument("--empty", action="store_true", help="every peak left out: the arm's reading from adduct, energy and precursor alone")
    p.add_argument("--side", default="validation", choices=["validation", "dev"])
    sub.add_parser("fusion")
    sub.add_parser("isomers")
    p = sub.add_parser("index-isomers"); p.add_argument("--n", type=int, default=300)
    p.add_argument("--max-candidates", type=int, default=20000); p.add_argument("--processes", type=int, default=6)
    p = sub.add_parser("report"); p.add_argument("--out", default=str(ROOT / "pipeline/results/isomer_rank/small_peaks_learned.json"))
    p = sub.add_parser("step2-prepare"); p.add_argument("--threads", type=int, default=6); p.add_argument("--processes", type=int, default=6)
    sub.add_parser("step2-read")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"extract": cmd_extract, "split": cmd_split, "train": cmd_train, "predict": cmd_predict, "isomers": cmd_isomers,
     "index-isomers": cmd_index_isomers, "report": cmd_report, "fusion": cmd_fusion, "step2-prepare": cmd_step2_prepare,
     "step2-read": cmd_step2_read}[a.cmd](a)
