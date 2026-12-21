"""The failure study, part `spectrum`, question 1's mechanism: does the ranker read a poorly read adduct's spectrum
better when its condition input says another adduct? A diagnostic of the input, not a fix: nothing here is read by
the pipeline, and no weight is chosen from it.

For the shortlisted candidates of one dataset's capture (spectrum_capture.py), each of the three checkpoints embeds
every query spectrum under four inputs, with the pipeline's own code (contrastive.cosines):

  as_read      the spectrum and its adduct as the stage reads them (checked against the cosine caches)
  unknown      the adduct token `unknown` (the vocabulary's id for an adduct it does not know); peaks and precursor kept
  protonated   the token of the mode's protonated or deprotonated molecule ([M+H]+ for a positive spectrum, [M-H]- for a
               negative one); peaks and precursor kept
  intact       for [M+NH4]+, the formate adduct and [M+Cl]-: the spectrum as the intact molecule's ion ([M+H]+, [M-H]-),
               its precursor moved to that ion's m/z and the peaks above it (plus 0.5 Da) dropped; every other spectrum
               as read

Writes build/failure_study/spectrum/<dataset>_token_pairs.parquet: per (shortlisted row, spectrum, input) the cosine of
each checkpoint and their mean.

  OMP_NUM_THREADS=4 .venv/bin/python -I pipeline/results/failure_study/scripts/spectrum_adduct_token.py DATASET [THREADS]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clean.adducts import ADDUCTS  # noqa: E402
from pipeline.isomer_rank import RANKER_DIR, contrastive, simulated  # noqa: E402
from pipeline.isomer_rank import combiner, score  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from spectrum_capture import OUT, SAVED, SET, spectra_path  # noqa: E402

VARIANTS = ("as_read", "unknown", "protonated", "intact")
INTACT = {"[M+NH4]+": "[M+H]+", "[M+CH2O2-H]-": "[M-H]-", "[M+Cl]-": "[M-H]-"}


def variant(spec: dict, name: str) -> dict:
    s = {k: (list(v) if isinstance(v, list) else v) for k, v in spec.items()}
    if name == "as_read":
        return s
    if name == "unknown":
        s["adduct"] = ["unknown"] * len(spec["adduct"])
        return s
    if name == "protonated":
        s["adduct"] = ["[M+H]+" if ADDUCTS[a][0] > 0 else "[M-H]-" for a in spec["adduct"]]
        return s
    off = spec["off"]
    mzs, its, prec, add = [], [], [], []
    for i, a in enumerate(spec["adduct"]):
        mz, it = spec["mz"][off[i]:off[i + 1]], spec["it"][off[i]:off[i + 1]]
        p = float(spec["precursor"][i])
        if a in INTACT:
            p = p - simulated.ION_LOSS[a]
            keep = mz <= p + 0.5
            mz, it = mz[keep], it[keep]
            a = INTACT[a]
        mzs.append(mz); its.append(it); prec.append(p); add.append(a)
    lens = np.array([len(x) for x in mzs], np.int64)
    s.update({"off": np.r_[0, np.cumsum(lens)].astype(np.int64), "mz": np.concatenate(mzs), "it": np.concatenate(its), "precursor": prec, "adduct": add})
    return s


def concat(specs: list[dict], n_mol: int) -> dict:
    out = {"mol": np.concatenate([s["mol"] + v * n_mol for v, s in enumerate(specs)])}
    lens = np.concatenate([np.diff(s["off"]) for s in specs])
    out["off"] = np.r_[0, np.cumsum(lens)].astype(np.int64)
    out["mz"] = np.concatenate([s["mz"] for s in specs])
    out["it"] = np.concatenate([s["it"] for s in specs])
    for k in ("adduct", "precursor", "instrument", "energies"):
        out[k] = sum((list(s[k]) for s in specs), [])
    return out


def main():
    ds = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()
    rec = json.loads((SAVED[ds] / "record.json").read_text())
    cap = pd.read_parquet(OUT / f"{ds}_all.parquet", columns=["molecule_id", "key", "shortlisted"])
    cap["row"] = np.arange(len(cap))
    sm = pd.read_parquet(OUT / f"{ds}_smiles.parquet")
    short = cap[cap.shortlisted].merge(sm, on=["molecule_id", "key"], how="left").reset_index(drop=True)
    molecules = sorted(cap.molecule_id.unique())
    code = {m: i for i, m in enumerate(molecules)}
    n_mol = len(molecules)
    spec = read_spectra(spectra_path(rec), molecules, ranker_columns=True)
    specs = [variant(spec, v) for v in VARIANTS]
    allspec = concat(specs, n_mol)
    smiles_codes, sm_index = np.unique(short.smiles.to_numpy(str), return_inverse=True)
    mol0 = short.molecule_id.map(code).to_numpy(np.int64)
    V = len(VARIANTS)
    mol = np.concatenate([mol0 + v * n_mol for v in range(V)])
    keyc = np.concatenate([sm_index] * V).astype(np.int64)
    order = np.argsort(mol, kind="stable")
    mol_s, keyc_s = mol[order], keyc[order]
    setting = combiner.configure(SET, molecules, score.Q, log=lambda s: None).ranker
    files, shas = setting["ranker_files"], setting["ranker_sha256s"]
    res = {}
    for name, sha in zip(files, shas):
        r = contrastive.Ranker(RANKER_DIR / name, threads=threads, expected_sha256=sha, log=lambda s: print(f"[{ds}] {s}", flush=True))
        out = contrastive.cosines(r, mol_s, keyc_s, lambda c: smiles_codes[c].tolist(), allspec, V * n_mol, pairs=True, processes=2,
                                  log=lambda s: print(f"[{ds}] {s}", flush=True))
        res[Path(name).stem] = (out["pair_cosine"], out["pair_offsets"])
        print(f"[{ds}] {name} done ({time.time() - t0:.0f} s)", flush=True)
        del r
    # per (row, spectrum, variant)
    per = np.bincount(allspec["mol"], minlength=V * n_mol)
    rows = []
    inv = np.empty(len(order), np.int64)
    inv[order] = np.arange(len(order))
    for v, vn in enumerate(VARIANTS):
        for i in range(len(short)):
            j = inv[v * len(short) + i]
            m = mol_s[j]
            for pos in range(per[m]):
                rows.append((int(short.row[i]), short.molecule_id[i], pos, vn, *(float(res[n][0][res[n][1][j] + pos]) for n in res)))
    t = pd.DataFrame(rows, columns=["row", "molecule_id", "position", "variant", *("cos_" + n for n in res)])
    t["cos_mean"] = t[["cos_" + n for n in res]].mean(axis=1)
    t.to_parquet(OUT / f"{ds}_token_pairs.parquet", index=False)
    # the check: as read, the caches' pair cosines (spectrum_per_spectrum.py's pairs file)
    p = pd.read_parquet(OUT / f"{ds}_pairs.parquet")
    a = t[t.variant == "as_read"].merge(p, on=["row", "position"], suffixes=("", "_cache"))
    print(f"[{ds}] CHECK as read against the caches: {len(a)} pairs, max |diff| "
          f"{max(float(np.nanmax(np.abs(a['cos_' + n] - a['cos_' + n + '_cache']))) for n in res):.2e}; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
