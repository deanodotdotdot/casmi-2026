"""MIST as a candidate scorer (rankers/README.md; results/rankers/mist/README.md): a spectrum-to-fingerprint model
independent of our contrastive ranker, the coleygroup/MIST 2026 release's checkpoint (Goldman et al., Nature Machine
Intelligence 5, 965-979, 2023; Zenodo 23303289, MIT), inference only. The model and the featurization are vendored in
model.py and featurize.py (LICENSE.txt).

MIST reads a spectrum as subformulae of a precursor formula, so it has no formula-free mode: the CLS token is the
precursor formula and every fragment token is a subformula of it. Per molecule the scorer therefore predicts once per
distinct candidate formula among its candidates (S4's first 100): each usable spectrum is featurized under that formula,
the spectra go through the model as one batch (fixed width, padding masked with -inf), and the predicted bit
probabilities are averaged over the spectra. Each candidate is scored against the prediction made under its own
formula, with its fingerprint computed as MIST was trained (RDKit Morgan, radius 2, 4,096 bits, no chirality, from the
candidate's SMILES).

The scorer takes MoleculeInput.rows as given (cleaned by the pipeline, predict/scorers' contract) and does not clean them
again; featurize.process_peaks is MIST's own input transform (upstream's merge_ms_spectrum), the same on every path.

Usable spectra: positive mode, an adduct of ADDUCTS, at least one peak after the precursor filter. The release's
checkpoints were trained on [M+H]+ and [M+Na]+ only; the other positive test adducts are read through those two
(ADDUCTS: [M+NH4]+, [M-H2O+H]+ and [M-2H2O+H]+ as protonated subformulae of M, [M+K]+ as a sodium-like adduct whose
fragments keep the potassium), and [M+K]+ spectra are used only when a molecule has no other usable spectrum
(FALLBACK: alone they carry little and they diluted the other spectra; rankers/mist/select.py, results/rankers/mist/
README.md "The adducts"); negative-mode spectra are excluded (MIST has no negative ion). A molecule with no usable
spectrum gets NaN in every column but mist_nspec (0); a candidate whose SMILES does not parse or holds an element
outside MIST's vocabulary gets NaN.

Columns (p: the averaged prediction under the candidate's formula; b: the candidate's bits):
  mist_cos       cosine(p, b)
  mist_ll        the Bernoulli log-likelihood of b under p, per bit (p clipped to [1e-6, 1 - 1e-6])
  mist_tani      Tanimoto of (p >= the checkpoint's validation-calibrated threshold) and b
  mist_rank      rank of mist_cos among the molecule's candidates (1 = highest; ties share the mean rank)
  mist_gap       the molecule's highest mist_cos minus this one
  mist_z         z-score of mist_cos among the molecule's candidates (0 when they all tie)
  mist_frank     rank of mist_cos among the candidates of the same formula
  mist_fz        z-score of mist_cos among the candidates of the same formula (0 for a lone formula)
  mist_explained the share of the spectra's transformed intensity that subformulae of the formula explain (mean)
  mist_nspec     the number of usable spectra (the same for every candidate)
None of them depends on the order of the keys. The per-candidate values are cached per (molecule spectra, SMILES) for the run.

Reproducibility: every forward pass is one (molecule, formula) batch with the spectra in a canonical order, so the
benchmark's tables (rankers/score.py) and the prediction path (benchmark/baselines.py, the kernel) compute identical
values at a given torch thread count (Context.processes).
"""
from __future__ import annotations
from predict.paths import input_path


import hashlib
import json
import time
from pathlib import Path

import numpy as np

from predict.scorers import Context, MoleculeInput, Scorer, find_input
from predict.scorers.mist import featurize as F

CHECKPOINT = "mist_msg_aug"  # the choice, results/rankers/mist/README.md ("The checkpoint")
LOCAL = input_path("build/rankers/mist/downloads/zenodo_23303289")
# test adduct -> (the ion its peaks are assigned as, the ion token the model reads); the trained tokens are [M+H]+ and [M+Na]+
ADDUCTS = {
    "[M+H]+": ("[M+H]+", "[M+H]+"),
    "[M+Na]+": ("[M+Na]+", "[M+Na]+"),
    "[M+NH4]+": ("[M+H]+", "[M+H]+"),
    "[M-H2O+H]+": ("[M+H]+", "[M+H]+"),
    "[M-2H2O+H]+": ("[M+H]+", "[M+H]+"),
    "[M+K]+": ("[M+K]+", "[M+Na]+"),
}
FALLBACK = frozenset({"[M+K]+"})  # used only when no other adduct's spectrum is usable
EPS = 1e-6


class MistScorer(Scorer):
    name = "mist"
    columns = ("mist_cos", "mist_ll", "mist_tani", "mist_rank", "mist_gap", "mist_z", "mist_frank", "mist_fz", "mist_explained", "mist_nspec")
    version = "2"

    def __init__(self, checkpoint: str = CHECKPOINT, adducts: dict | None = None, fallback=FALLBACK):
        self.checkpoint = checkpoint
        self.adducts = dict(ADDUCTS if adducts is None else adducts)
        self.fallback = frozenset(fallback)
        self.model = None
        self.threshold = None
        self.threads = None
        self.mol_cache: dict[str, tuple | None] = {}  # SMILES -> (formula, on-bit indices) or None
        self.cand_cache: dict[tuple, tuple] = {}  # (spectra key, SMILES) -> (formula, cos, ll, tani, explained)
        self.timing = {"model_s": 0.0, "featurize_s": 0.0, "forward_batches": 0, "forward_spectra": 0}

    def prepare(self, ctx: Context) -> None:
        import torch
        threads = max(1, int(ctx.processes))
        if self.threads != threads:
            torch.set_num_threads(threads)
            self.threads = threads
        if self.model is not None:
            return
        from predict.scorers.mist import model as M
        path = find_input(f"{self.checkpoint}.ckpt", local=LOCAL / f"{self.checkpoint}.ckpt")
        if path is None:
            raise FileNotFoundError(f"MIST checkpoint {self.checkpoint}.ckpt: not under {LOCAL} nor in an input dataset")
        t = time.time()
        self.model, meta = M.load(path)
        self.threshold = float(json.loads((Path(__file__).with_name("thresholds.json")).read_text())[self.checkpoint])
        ctx.log(f"mist: {self.checkpoint} (step {meta['step']}) from {path} in {time.time() - t:.1f} s; threshold {self.threshold}; {threads} torch threads")

    # --- per candidate -------------------------------------------------------------------------------------------------
    def candidate(self, smiles: str):
        if smiles not in self.mol_cache:
            formula = F.smiles_formula(smiles)
            bits = F.fingerprint(smiles) if formula is not None else None
            self.mol_cache[smiles] = None if bits is None or F.heavy_formula_space(formula) is None else (formula, np.flatnonzero(bits).astype(np.int32))
        return self.mol_cache[smiles]

    # --- per molecule ----------------------------------------------------------------------------------------------------
    def spectra(self, rows) -> list[tuple]:
        """The usable spectra of a molecule as (content key, processed peaks, assign ion, token ion), in a canonical order."""
        out = []
        if rows is None or len(rows) == 0:
            return out
        for r in rows.itertuples(index=False):
            adduct = str(getattr(r, "adduct", ""))
            mode = str(getattr(r, "ionization_mode", "positive")).lower()
            if adduct not in self.adducts or mode.startswith("neg"):
                continue
            mz = np.asarray(r.ms2_mzs, np.float64)
            inten = np.asarray(r.ms2_normalized_intensities, np.float64)
            prec = float(r.precursor_mz)
            if len(mz) == 0 or not np.isfinite(prec):
                continue
            peaks = F.process_peaks(mz, inten, prec)
            if len(peaks) == 0:
                continue
            h = hashlib.sha1()
            h.update(adduct.encode())
            h.update(np.float64(prec).tobytes())
            h.update(peaks.tobytes())
            out.append((h.hexdigest(), peaks) + self.adducts[adduct] + (adduct in self.fallback,))
        if not all(s[4] for s in out):  # the fallback adducts only when nothing else is usable
            out = [s for s in out if not s[4]]
        out.sort(key=lambda s: s[0])
        return [s[:4] for s in out]

    def predict(self, spectra: list[tuple], formula: str):
        """The prediction under `formula`, averaged over the spectra: (p, |p|, sum log(1-p), logit(p), p >= threshold,
        the mean explained share). One forward pass, the spectra as one batch in their canonical order."""
        import torch
        t0 = time.time()
        rows = [F.tokens(peaks, formula, assign_ion, token_ion) for _, peaks, assign_ion, token_ion in spectra]
        t1 = time.time()
        batch = {"form_vec": torch.from_numpy(np.stack([r[0] for r in rows])), "ion_vec": torch.from_numpy(np.stack([r[1] for r in rows])),
                 "intens": torch.from_numpy(np.stack([r[2] for r in rows])), "types": torch.from_numpy(np.stack([r[3] for r in rows])),
                 "num_peaks": torch.tensor([r[4] for r in rows], dtype=torch.int64)}
        with torch.inference_mode():
            probs = self.model(batch).numpy().astype(np.float64)
        p = probs.mean(axis=0)
        pc = np.clip(p, EPS, 1 - EPS)
        self.timing["featurize_s"] += t1 - t0
        self.timing["model_s"] += time.time() - t1
        self.timing["forward_batches"] += 1
        self.timing["forward_spectra"] += len(rows)
        return p, float(np.linalg.norm(p)), float(np.log1p(-pc).sum()), np.log(pc) - np.log1p(-pc), p >= self.threshold, float(np.mean([r[5] for r in rows]))

    def raw(self, spectra: list[tuple], skey: str, smiles: str, preds: dict):
        """(formula, cos, ll, tani, explained) of one candidate, cached per (spectra, SMILES); `preds` holds this
        molecule's predictions by formula."""
        k = (skey, smiles)
        if k not in self.cand_cache:
            c = self.candidate(smiles)
            if c is None:
                self.cand_cache[k] = None
            else:
                formula, on = c
                if formula not in preds:
                    preds[formula] = self.predict(spectra, formula)
                p, norm, s0, logit, ton, explained = preds[formula]
                n_on = len(on)
                cos = float(p[on].sum()) / (norm * np.sqrt(n_on)) if n_on and norm > 0 else np.nan
                ll = (s0 + float(logit[on].sum())) / 4096.0
                inter = int(ton[on].sum())
                union = int(ton.sum()) + n_on - inter
                self.cand_cache[k] = (formula, cos, ll, inter / union if union else np.nan, explained)
        return self.cand_cache[k]

    def score_molecule(self, m: MoleculeInput) -> np.ndarray:
        n = len(m.keys)
        out = np.full((n, len(self.columns)), np.nan)
        if n == 0:
            return out
        spectra = self.spectra(m.rows)
        out[:, 9] = len(spectra)
        if not spectra:
            return out
        skey = hashlib.sha1("|".join(s[0] for s in spectra).encode()).hexdigest()
        formulas = np.array([""] * n, dtype=object)
        preds: dict = {}
        for i, smi in enumerate(m.smiles):
            r = self.raw(spectra, skey, smi, preds)
            if r is None:
                continue
            formulas[i] = r[0]
            out[i, 0], out[i, 1], out[i, 2], out[i, 8] = r[1], r[2], r[3], r[4]
        cos = out[:, 0]
        ok = ~np.isnan(cos)
        if ok.any():
            v = cos[ok]
            out[ok, 3] = _ranks(v)
            out[ok, 4] = v.max() - v
            sd = v.std()
            out[ok, 5] = (v - v.mean()) / sd if sd > 0 else 0.0
            idx = np.flatnonzero(ok)
            for f in set(formulas[ok]):
                g = idx[formulas[idx] == f]
                gv = cos[g]
                out[g, 6] = _ranks(gv)
                gsd = gv.std()
                out[g, 7] = (gv - gv.mean()) / gsd if gsd > 0 else 0.0
        return out

    def score(self, molecules: list[MoleculeInput], ctx: Context) -> dict[str, np.ndarray]:
        return {m.molecule_id: self.score_molecule(m) for m in molecules}


def _ranks(v: np.ndarray) -> np.ndarray:
    """1-based ranks, highest first, ties sharing their mean rank (independent of the order of `v`)."""
    order = np.argsort(-v, kind="stable")
    r = np.empty(len(v), np.float64)
    r[order] = np.arange(1, len(v) + 1)
    _, inv = np.unique(-v, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    counts = np.bincount(inv)
    return sums[inv] / counts[inv]


SCORER = MistScorer()
