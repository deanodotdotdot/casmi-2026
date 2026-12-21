"""Which benchmark molecules the synthetic-augmented MSG checkpoint (mist_msg_aug) may have seen through its GLACIER
spectra, and the leakage-clean list of that checkpoint (results/rankers/mist/README.md, "Leakage").

  .venv/bin/python -I rankers/mist/synthetic_exposure.py --head <first bytes of msg_synthetic.tar.gz> [--processes 4]

The release's synthetic MSG cache (msg_synthetic.tar.gz, 12 GB, "the refined-4M molecular collection") stores no
structure identifiers, only each spectrum's target fingerprint (Morgan radius 2, 4,096 bits, no chirality, packed). A
model trained on it saw a molecule exactly when it saw that molecule's fingerprint as a target, so exposure is read on
fingerprints. The whole archive is beyond the download budget; the candidate superset is MassSpecGym's
MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv (Hugging Face roman-bushuiev/MassSpecGym, sha256-checked),
and the check that the synthetic molecules come from it reads the archive's first parts (the first --head bytes,
decompressed as far as they go): the share of their distinct fingerprints found among the 4M list's fingerprints. The list
holds 3,922,527 SMILES, and the archive's 78,450,500 rows plus the 40 it dropped are exactly 20 per molecule of that
count; about 5 % of the synthetic fingerprints are not those of the list's SMILES as written (the release's
"refined" molecules: charged and explicit-hydrogen SMILES are under-represented among the matches, so the refinement
touches protonation and hydrogens), so exposure is read on identity as well as on fingerprints.

A benchmark molecule (both tiers' answers) counts as exposed when its fingerprint is one of the 4M list's, or its
InChIKey first block or metric key is the InChIKey first block of a 4M SMILES (the first block is blind to protonation
and to InChI's mobile-hydrogen tautomers). The clean list
of mist_msg_aug is the MSG folds' clean list (rankers/mist/leakage.py) minus the exposed molecules, minus the molecules
whose fingerprint equals a fingerprint of the MSG train or val structures (the real folds read on fingerprints as
well, for the same conservative footing).

Outputs: build/rankers/mist/leakage/fp_4M.npy and ik14_4M.npy (the 4M list's fingerprint hashes and InChIKey first
blocks, caches), clean_msg_aug.txt and
clean_msg_fp.txt (the MSG folds' clean list with the fingerprint criterion added); results/rankers/mist/leakage.json
gains the section "synthetic_msg".
"""
from __future__ import annotations

import os
import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LEAK = ROOT / "build" / "rankers" / "mist" / "leakage"
DOWN = ROOT / "build" / "rankers" / "mist" / "downloads"
TSV = DOWN / "massspecgym_4M" / "MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv"
RESULTS = ROOT / "results" / "rankers" / "mist" / "leakage.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fp_hash_packed(packed: np.ndarray) -> np.ndarray:
    """uint64 hashes of packed 512-byte fingerprints (rows)."""
    return np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little") for r in packed], np.uint64)


def fp_hashes(smiles: list[str]) -> np.ndarray:
    """The hash of each SMILES' packed fingerprint as MIST's caches store it (featurize.fingerprint, packed with
    little bit order); 0 when the SMILES does not parse."""
    from predict.scorers.mist.featurize import fingerprint
    out = np.zeros(len(smiles), np.uint64)
    for i, s in enumerate(smiles):
        b = fingerprint(s)
        if b is not None:
            out[i] = fp_hash_packed(np.packbits(b, bitorder="little")[None, :])[0]
    return out


def inchikey14(smiles: list[str]) -> np.ndarray:
    """The standard InChIKey's first block of each SMILES ('' when RDKit cannot parse it or make the key)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        try:
            out.append(Chem.MolToInchiKey(m)[:14] if m is not None else "")
        except Exception:  # noqa: BLE001
            out.append("")
    return np.array(out, dtype="U14")


def chunked(fn, smiles: list[str], processes: int, chunk: int = 20000) -> np.ndarray:
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with get_context("spawn").Pool(processes) as pool:
        res = []
        for i, r in enumerate(pool.imap(fn, parts)):
            res.append(r)
            if i % 20 == 0:
                log(f"{fn.__name__}: {min((i + 1) * chunk, len(smiles)):,}/{len(smiles):,}")
    return np.concatenate(res)


def head_fingerprints(path: Path) -> tuple[np.ndarray, int]:
    """Distinct fingerprint hashes of the complete fingerprints.npy members in the first bytes of the archive."""
    raw = path.read_bytes()
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    data = d.decompress(raw)  # as far as the bytes go
    hashes, parts = [], 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as tar:
            for m in tar:
                if not m.name.endswith("/fingerprints.npy"):
                    continue
                f = tar.extractfile(m)
                buf = f.read() if f is not None else b""
                if len(buf) < m.size:
                    break
                arr = np.load(io.BytesIO(buf), allow_pickle=False)
                hashes.append(np.unique(fp_hash_packed(np.unique(arr, axis=0))))
                parts += 1
    except (tarfile.ReadError, EOFError, gzip.BadGzipFile):
        pass
    return (np.unique(np.concatenate(hashes)) if hashes else np.zeros(0, np.uint64)), parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--head", required=True, help="the first bytes of msg_synthetic.tar.gz (a range download)")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    smi = None
    cache, ikcache = LEAK / "fp_4M.npy", LEAK / "ik14_4M.npy"
    if cache.exists():
        h4 = np.load(cache, allow_pickle=False)
    else:
        smi = pd.read_csv(TSV, sep="\t", usecols=["smiles"], dtype=str)["smiles"].tolist()
        log(f"4M list: {len(smi):,} SMILES")
        h4 = chunked(fp_hashes, smi, a.processes)
        np.save(cache, h4, allow_pickle=False)
    if ikcache.exists():
        ik4 = np.load(ikcache, allow_pickle=False)
    else:
        smi = smi or pd.read_csv(TSV, sep="\t", usecols=["smiles"], dtype=str)["smiles"].tolist()
        ik4 = chunked(inchikey14, smi, a.processes)
        np.save(ikcache, ik4, allow_pickle=False)
    k4 = set(ik4.tolist()) - {""}
    log(f"4M list: {len(k4):,} distinct InChIKey first blocks")
    s4 = set(h4[h4 != 0].tolist())
    log(f"4M list: {len(s4):,} distinct fingerprints")
    head, parts = head_fingerprints(Path(a.head))
    found = np.isin(head, np.fromiter(s4, np.uint64, len(s4)))
    log(f"synthetic head: {parts} complete parts, {len(head):,} distinct fingerprints, {found.mean():.4f} in the 4M list")
    # real folds on fingerprints
    data = DOWN / "extracted" / "data"
    labels = pd.read_csv(data / "msg_all" / "labels.tsv", sep="\t", dtype=str)
    split = pd.read_csv(data / "msg_all" / "splits" / "split.tsv", sep="\t", dtype=str)
    seen_smiles = sorted(set(labels.loc[labels["spec"].isin(set(split.loc[split["split"].isin(["train", "val"]), "name"])), "smiles"]))
    real = set(fp_hashes(seen_smiles).tolist()) - {0}
    clean_msg = {line.strip() for line in (LEAK / "clean_msg.txt").read_text().splitlines() if line.strip() and not line.startswith("#")}
    doc = {"method": " ".join(__doc__.split("\n\n")[1:3]).replace("\n", " "), "fourM_smiles": int(len(h4)), "fourM_distinct_fingerprints": len(s4),
           "fourM_distinct_inchikey14": len(k4),
           "synthetic_head": {"bytes": Path(a.head).stat().st_size, "complete_parts": parts, "distinct_fingerprints": int(len(head)),
                              "share_in_4M_list": round(float(found.mean()), 4) if len(head) else None},
           "tiers": {}}
    clean_aug, clean_fp = [], []
    for t in (1, 2):
        b = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{t}_answers.parquet", columns=["molecule_id", "smiles", "molecule_key", "inchikey14"])
        h = fp_hashes(b["smiles"].tolist())
        by_fp = np.array([x in s4 for x in h.tolist()])
        by_key = (b["inchikey14"].isin(k4) | b["molecule_key"].isin(k4)).to_numpy()
        in4m = by_fp | by_key
        inreal = np.array([x in real for x in h.tolist()])
        keyclean = b["molecule_id"].astype(str).isin(clean_msg).to_numpy()
        fpclean = keyclean & ~inreal
        augclean = fpclean & ~in4m
        doc["tiers"][f"tier{t}"] = {"molecules": len(b), "in_4M_list": int(in4m.sum()), "in_4M_by_fingerprint": int(by_fp.sum()),
                                    "in_4M_by_key_only": int((by_key & ~by_fp).sum()), "fingerprint_in_msg_train_val": int(inreal.sum()),
                                    "clean_msg_folds_keys": int(keyclean.sum()), "clean_msg_folds_keys_and_fingerprints": int(fpclean.sum()),
                                    "clean_msg_aug": int(augclean.sum())}
        clean_fp += sorted(b.loc[fpclean, "molecule_id"].astype(str))
        clean_aug += sorted(b.loc[augclean, "molecule_id"].astype(str))
        log(f"tier {t}: " + json.dumps(doc["tiers"][f"tier{t}"]))
    (LEAK / "clean_msg_fp.txt").write_text("# MSG folds' clean list (keys) minus fingerprint matches to MSG train/val; rankers/mist/synthetic_exposure.py\n"
                                           + "\n".join(clean_fp) + "\n")
    (LEAK / "clean_msg_aug.txt").write_text("# mist_msg_aug: clean_msg_fp minus fingerprint matches to the MassSpecGym 4M list; rankers/mist/synthetic_exposure.py\n"
                                            + "\n".join(clean_aug) + "\n")
    full = json.loads(RESULTS.read_text())
    full["synthetic_msg"] = doc
    RESULTS.write_text(json.dumps(full, indent=1, default=str) + "\n")
    log(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
