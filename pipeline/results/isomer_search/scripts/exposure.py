"""Step 0 of the enumerate-and-score experiment (pipeline/docs/enumerate-and-score.md, sections 9.3 and 11): which
evaluation molecules each of the three models saw in training, counted before any search output exists. It reads
identities and training lists only: no ranked list, place or reading.

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/isomer_search/scripts/exposure.py \\
      --evaluation /home/dean/mass-spec/build/evaluation --mist-data data/mist_2026 \\
      --fourm data/massspecgym_4m/MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv \\
      --out build/isomer_search/exposure --record pipeline/results/isomer_search/exposure.json

What it reads (data/ is untrusted: tarballs are read member by member, by exact name, into memory and never extracted;
.npy members with allow_pickle=False; nothing is imported or unpickled from it):
  - the evaluation build (pipeline/evaluation/catalog.py, --evaluation): per dataset the primary-denominator cases of
    population.parquet (identity and exposure columns only), answers.parquet (every accepted answer SMILES) and
    manifests/identity_exclusion.parquet (every key of each case's identity group); the deduplicated combined
    population.
  - MIST msg_aug's real lineage (--mist-data): msg_all.tar.gz, members data/msg_all/labels.tsv and
    data/msg_all/splits/split.tsv; msg_compact.tar.gz, the train and val parts' names, structure_ids and fingerprints
    (the check that the compact training rows are the split file's train and val rows).
  - MIST msg_aug's synthetic lineage (--fourm): MassSpecGym's 4M list, column smiles.
  - the ranker's simulated training molecules (--simulated, --library, --exclude-keys): the molecule table the trainer
    read (simulated_v1_molecules.parquet), less the cleaned table's molecules and the benchmark keys and their aliases,
    exactly as the trainer admitted them (pipeline/results/simulated_finetune/trainer_change.patch,
    simulated_molecules); the count is checked against the sim67 run's record.
  - for one cross-check only: the case_id, dataset and trained_on columns of
    pipeline/results/evaluation/pipeline_readings/per_molecule.csv.

The flags, per case of every dataset's primary denominator (kept apart, never merged into one):
  mist_real_seen         a key of the case's identity group is the metric key or the plain InChIKey first block of a
                         SMILES of MIST's real train or val spectra, the labels' InChIKey first block of such a
                         spectrum, or a compact train/val structure id; or the fingerprint of an accepted answer
                         SMILES is the fingerprint of such a SMILES or a compact train/val target fingerprint.
  mist_synthetic_seen    the same against the 4M list: its SMILES' plain first blocks and metric keys, and their
                         fingerprints. Metric keys are computed for the list's SMILES whose heavy-atom composition is
                         that of an accepted answer of these cases: stereo removal and tautomer canonicalization keep
                         the heavy atoms, so no other SMILES can have an answer's metric key (all 3.9 M would take
                         about 70 minutes on this box).
  mist_seen              mist_real_seen or mist_synthetic_seen. mist_unknown: not seen, and no accepted answer SMILES
                         parses (no fingerprint can be read); unknown is not clean.
  ranker_measured_seen   ranker_trained_on (the standard page's trained_on: in_cleaned_reference and in neither legacy
                         tier) or ranker_measured_alias_seen: a key of the case's identity group is the molecule key of a
                         molecule whose measured spectra the ranker trained or was validated on, the cleaned table's
                         molecule keys less the benchmark keys (exclude_keys.txt; the trainer's molecule_split), as
                         MIST's flags read every key of the group. (Review of 15 November 2026: the flag was trained_on
                         alone, which reads the answer's metric key only.)
  ranker_simulated_seen  a key of the case's identity group is the competition key (the metric key; and the table's own
                         molecule key) or the plain InChIKey first block of a structure the ranker (sim67) trained on as a
                         simulated spectrum: the 815,245 admitted structures, not the 831,511 of GLACIER's store. Metric
                         keys are computed under the same composition rule as above.
  ranker_seen            either. ranker_unknown: not seen and a population flag of trained_on is null.
  glacier_seen           in_massspecgym_any_split (any MassSpecGym split). glacier_unknown: that flag is null.
  unseen_mist, unseen_ranker, unseen_glacier: not seen and not unknown. unseen_all_three: all three.
Fingerprints are MIST's targets: rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096), chirality off, on
Chem.MolFromSmiles(smiles); the 0/1 bits packed with np.packbits(bitorder="little") and hashed with blake2b
(digest_size=8), as the archive's audit did (legacy-pipeline/rankers/mist/synthetic_exposure.py).

Outputs: <out>/exposure.parquet (one row per case: case_id, dataset, component_id, fold and every flag); the caches of
the three structure lists' identities (<out>/<list>_{fp,ik14,comp,metric,metric_done}.npy and <list>.json, keyed by the
source's SHA-256 and RDKit's version); and the record (--record): inputs with their SHA-256, the rules, the counts per
dataset, on folds 0 to 4, and on the pooled natural-product development population, with the registered consequence.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation.organizer_identity import IDENTITY_VERSION, canonicalize_smiles_to_ik14, check_rdkit, composition_string  # noqa: E402

DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress", "casmi2022_transfer", "casmi2017")
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
NP_DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
FOLDS = ("0", "1", "2", "3", "4")
POOLED_MIN = 100  # section 9.3: below it the criteria are read on the full population, generalization inconclusive
SEEN_SPLITS = ("train", "val")
LABELS, SPLIT = "data/msg_all/labels.tsv", "data/msg_all/splits/split.tsv"
COMPACT = {sp: {f: f"data/compact/msg/{sp}/part_00000/{f}.npy" for f in ("names", "structure_ids", "fingerprints")} for sp in SEEN_SPLITS}
FP_SPEC = ("rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096), chirality off, on Chem.MolFromSmiles; 0/1 bits "
           "packed with np.packbits(bitorder='little'); blake2b digest_size=8 read as a little-endian uint64; 0 = no parse")
CACHE_VERSION = "1"
POP_COLUMNS = ["case_id", "dataset_id", "component_id", "fold", "in_primary_denominator", "in_cleaned_reference", "in_legacy_tier1",
               "in_legacy_tier2", "in_massspecgym_any_split", "in_massspecgym_train", "in_massspecgym_val"]
ARCHIVE = {"mist_real": {"train_spectra": 194119, "val_spectra": 19429, "seen_smiles": 28432, "distinct_metric_keys": 25903},
           "fourm": {"smiles": 3922527, "distinct_fingerprints": 3679600, "distinct_plain_first_blocks": 3922522},
           "source": "legacy-pipeline/results/rankers/mist/leakage.json (sets.msg, synthetic_msg)"}

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - T0:6.0f}s] {msg}", flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def blake8(b: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little")


def fp_hash(bits: np.ndarray) -> int:
    """The hash of a 4,096-bit fingerprint as MIST's caches store it (packed with little bit order)."""
    return blake8(np.packbits(np.asarray(bits, np.uint8), bitorder="little").tobytes())


def composition_of(mol) -> str:
    """organizer_identity.heavy_atom_composition on an already parsed molecule, in its stored form ('C:25;O:9')."""
    counts = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return composition_string(tuple(sorted(counts.items())))


# ------------------------------------------------------------------------------------------------ workers (spawn)
_GEN = None


def _worker_init() -> None:
    check_rdkit()  # the metric pins RDKit; also silences its log


def _basic(smiles: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(fingerprint hash, plain InChIKey first block, heavy-atom composition hash) per SMILES; 0 / b'' when it does
    not parse."""
    global _GEN
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    if _GEN is None:
        _GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    n = len(smiles)
    fp, ik, comp = np.zeros(n, np.uint64), np.zeros(n, "S14"), np.zeros(n, np.uint64)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if mol is None:
            continue
        fp[i] = fp_hash(_GEN.GetFingerprintAsNumPy(mol))
        comp[i] = blake8(composition_of(mol).encode())
        try:
            ik[i] = Chem.MolToInchiKey(mol)[:14].encode()
        except Exception:  # noqa: BLE001 - RDKit raises on a few exotic structures: no plain key
            pass
    return fp, ik, comp


def _metric(task: tuple) -> tuple[np.ndarray, np.ndarray]:
    pos, smiles = task
    return pos, np.array([(canonicalize_smiles_to_ik14(s) or "").encode() for s in smiles], "S14")


def basic_identities(smiles: list, pool, label: str, chunk: int = 5000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    out = []
    for i, r in enumerate(pool.imap(_basic, parts)):
        out.append(r)
        if i % 100 == 99:
            log(f"  {label}: fingerprints and plain keys {min((i + 1) * chunk, len(smiles)):,}/{len(smiles):,}")
    if not out:
        return np.zeros(0, np.uint64), np.zeros(0, "S14"), np.zeros(0, np.uint64)
    return tuple(np.concatenate([r[j] for r in out]) for j in range(3))


def metric_identities(smiles: list, pos: np.ndarray, pool, label: str, chunk: int = 250) -> np.ndarray:
    """Metric keys of smiles[pos] (the competition's canonicalize_smiles_to_ik14), b'' where it fails."""
    out = np.zeros(len(pos), "S14")
    where = {int(p): i for i, p in enumerate(pos)}
    tasks = [(pos[i:i + chunk], [smiles[p] for p in pos[i:i + chunk]]) for i in range(0, len(pos), chunk)]
    done = 0
    for j, (p, keys) in enumerate(pool.imap_unordered(_metric, tasks)):
        out[[where[int(x)] for x in p]] = keys
        done += len(p)
        if j % 400 == 399:
            log(f"  {label}: metric keys {done:,}/{len(pos):,}")
    return out


def identities(name: str, source_sha: str, load_smiles, out: Path, pool, metric_compositions: np.ndarray | None) -> tuple[dict, dict]:
    """A structure list's identities, through a cache under `out` keyed by the source's SHA-256: fingerprint hashes,
    plain first blocks, composition hashes and metric keys (computed for every parsed SMILES when
    metric_compositions is None, else for those whose composition hash is listed; metric_done marks them)."""
    import rdkit
    meta = {"source_sha256": source_sha, "rdkit": rdkit.__version__, "identity": IDENTITY_VERSION, "fingerprint": FP_SPEC, "cache_version": CACHE_VERSION}
    paths = {k: out / f"{name}_{k}.npy" for k in ("fp", "ik14", "comp", "metric", "metric_done")}
    mpath = out / f"{name}.json"
    smiles, dirty, stats = None, False, {"cache": "reused"}
    old = json.loads(mpath.read_text()) if mpath.exists() else None
    if old is not None and {k: old.get(k) for k in meta} == meta and all(p.exists() for p in paths.values()):
        arr = {k: np.load(p, allow_pickle=False) for k, p in paths.items()}
        log(f"{name}: identities of {len(arr['fp']):,} SMILES from the cache")
    else:
        smiles = load_smiles()
        log(f"{name}: fingerprints, plain keys and compositions of {len(smiles):,} SMILES")
        fp, ik, comp = basic_identities(smiles, pool, name)
        arr = {"fp": fp, "ik14": ik, "comp": comp, "metric": np.zeros(len(fp), "S14"), "metric_done": np.zeros(len(fp), bool)}
        dirty, stats["cache"] = True, "computed"
    need = ~arr["metric_done"] & (arr["comp"] != 0)
    if metric_compositions is not None:
        need &= np.isin(arr["comp"], metric_compositions)
    pos = np.flatnonzero(need)
    if len(pos):
        smiles = smiles if smiles is not None else load_smiles()
        if len(smiles) != len(arr["fp"]):
            raise RuntimeError(f"{name}: the source holds {len(smiles):,} SMILES, the cache {len(arr['fp']):,}")
        t = time.time()
        log(f"{name}: metric keys of {len(pos):,} SMILES")
        arr["metric"][pos] = metric_identities(smiles, pos, pool, name)
        arr["metric_done"][pos] = True
        stats["metric_seconds_this_run"] = round(time.time() - t, 1)
        dirty = True
    stats["metric_computed_this_run"] = int(len(pos))
    if dirty:
        out.mkdir(parents=True, exist_ok=True)
        for k, p in paths.items():
            np.save(p, arr[k], allow_pickle=False)
        mpath.write_text(json.dumps({**meta, "rows": int(len(arr["fp"])), "metric_computed": int(arr["metric_done"].sum())}, indent=1) + "\n")
    if metric_compositions is not None:  # every row the rule needs has its key
        miss = np.isin(arr["comp"], metric_compositions) & (arr["comp"] != 0) & ~arr["metric_done"]
        if miss.any():
            raise RuntimeError(f"{name}: {int(miss.sum())} rows lack the metric key the rule needs")
    return arr, stats


def keyset(*arrays) -> np.ndarray:
    a = np.unique(np.concatenate([np.asarray(x, "S14") for x in arrays]))
    return a[a != b""]


def fpset(*arrays) -> np.ndarray:
    a = np.unique(np.concatenate([np.asarray(x, np.uint64) for x in arrays]))
    return a[a != 0]


# ------------------------------------------------------------------------------------------------ inputs
def tar_members(path: Path, names: set) -> dict:
    """The named regular-file members of a .tar.gz, read into memory in one streaming pass; nothing is extracted, and
    only these exact names are read, so no member path reaches the file system. A name present twice is refused."""
    got = {}
    with tarfile.open(path, mode="r|gz") as tar:
        for m in tar:
            if m.name not in names:
                continue
            if m.name in got:
                raise ValueError(f"{path}: member {m.name} occurs twice")
            if not m.isfile():
                raise ValueError(f"{path}: member {m.name} is not a regular file")
            got[m.name] = tar.extractfile(m).read()
    missing = names - got.keys()
    if missing:
        raise ValueError(f"{path}: missing members {sorted(missing)}")
    return got


def mist_real(mist: Path, out: Path, pool, compact: bool) -> tuple[dict, dict]:
    """The keys and fingerprints of MIST msg_aug's real train and val structures, with the compact-cache check."""
    tar_all = mist / "msg_all.tar.gz"
    tar_sha = sha256(tar_all)
    files = tar_members(tar_all, {LABELS, SPLIT})
    labels = pd.read_csv(io.BytesIO(files[LABELS]), sep="\t", dtype=str, keep_default_na=False, na_values=[])
    split = pd.read_csv(io.BytesIO(files[SPLIT]), sep="\t", dtype=str, keep_default_na=False, na_values=[])
    if list(split.columns) != ["name", "split"]:
        raise ValueError(f"{SPLIT}: unexpected columns {list(split.columns)}")
    if labels["spec"].duplicated().any() or split["name"].duplicated().any():
        raise ValueError("duplicate spectrum names in MIST's labels or split")
    seen_names = set(split.loc[split["split"].isin(SEEN_SPLITS), "name"])
    rows = labels[labels["spec"].isin(seen_names)]
    missing = seen_names - set(rows["spec"])
    if missing:
        raise ValueError(f"{len(missing)} train/val spectra without labels, e.g. {sorted(missing)[:3]}")
    smiles = sorted(set(rows["smiles"]) - {""})
    arr, stats = identities("mist_real", tar_sha, lambda: smiles, out, pool, None)
    pos = {s: i for i, s in enumerate(smiles)}
    label_ik = rows["inchikey"].str.slice(0, 14).to_numpy()
    keys = [arr["metric"], arr["ik14"], label_ik]
    fps = [arr["fp"]]
    rec = {"tarball": str(tar_all), "split_counts": {k: int(v) for k, v in split["split"].value_counts().items()},
           "seen_spectra": int(len(rows)), "seen_rows_without_smiles": int((rows["smiles"] == "").sum()), "seen_smiles": len(smiles),
           "unparsed_smiles": int((arr["fp"] == 0).sum()),
           "metric_keys_failed": int((arr["metric_done"] & (arr["metric"] == b"") & (arr["fp"] != 0)).sum()),
           "distinct_metric_keys": int(len(keyset(arr["metric"]))), "distinct_plain_first_blocks": int(len(keyset(arr["ik14"]))),
           "distinct_label_first_blocks": int(len(keyset(label_ik))), "distinct_fingerprints": int(len(fpset(arr["fp"]))),
           "identity_cache": stats}
    if compact:
        tar_c = mist / "msg_compact.tar.gz"
        want = {p for sp in SEEN_SPLITS for p in COMPACT[sp].values()}
        cf = tar_members(tar_c, want)
        smi_of = dict(zip(rows["spec"], rows["smiles"]))
        check = {}
        for sp in SEEN_SPLITS:
            names = np.load(io.BytesIO(cf[COMPACT[sp]["names"]]), allow_pickle=False).astype(str)
            sids = np.load(io.BytesIO(cf[COMPACT[sp]["structure_ids"]]), allow_pickle=False).astype(str)
            fpc = np.load(io.BytesIO(cf[COMPACT[sp]["fingerprints"]]), allow_pickle=False)
            if fpc.dtype != np.uint8 or fpc.ndim != 2 or fpc.shape[1] != 512 or not len(names) == len(sids) == len(fpc):
                raise ValueError(f"compact {sp}: unexpected arrays {names.shape} {sids.shape} {fpc.dtype} {fpc.shape}")
            specs = np.array([n.split("_collision")[0] for n in names])
            split_rows = set(split.loc[split["split"] == sp, "name"])
            hashes = np.array([blake8(r.tobytes()) for r in fpc], np.uint64)
            mine = np.array([arr["fp"][pos[smi_of[s]]] if smi_of.get(s) in pos else 0 for s in specs], np.uint64)
            check[sp] = {"compact_rows": int(len(names)), "compact_spectra": int(len(set(specs))), "split_rows": len(split_rows),
                         "compact_subset_of_split": bool(set(specs) <= split_rows), "compact_equals_split": bool(set(specs) == split_rows),
                         "target_fingerprint_equals_label_smiles_fingerprint": int((hashes == mine).sum()),
                         "target_fingerprint_differs": int((hashes != mine).sum()),
                         "structure_ids_outside_label_first_blocks": int((~np.isin(sids.astype("S14"), keyset(label_ik))).sum())}
            if not check[sp]["compact_subset_of_split"]:
                raise ValueError(f"compact {sp}: rows outside the split file's {sp} rows")
            keys.append(sids)  # the caches' own connectivity identifiers too (the archive's conservative footing)
            fps.append(hashes)  # and the training targets themselves
        rec["compact_check"] = {"tarball": str(tar_c), **check}
    return {"keys": keyset(*keys), "fps": fpset(*fps), "real_smiles_fps": fpset(arr["fp"])}, rec


def fourm_loader(path: Path):
    def load():
        s = pd.read_csv(path, sep="\t", usecols=["smiles"], dtype=str, na_filter=False)["smiles"].tolist()
        log(f"4M list: {len(s):,} SMILES read")
        return s
    return load


def simulated_admitted(sim_table: Path, library: Path, exclude: Path) -> tuple[pd.DataFrame, dict]:
    """The structures sim67 trained on as simulated spectra: the trainer's simulated_molecules() rule
    (trainer_change.patch): the table's molecules that are not a cleaned-table molecule, not a benchmark key
    (exclude_keys.txt) and not one of their pool aliases (exclude_alias_keys.txt beside it), in the table's order."""
    import pyarrow.parquet as pq
    t = pq.read_table(sim_table, columns=["molecule_key", "smiles"]).to_pandas()
    if t["molecule_key"].duplicated().any():
        raise ValueError(f"{sim_table}: a molecule key occurs twice")
    lib = set(pq.read_table(library, columns=["molecule_key"]).column("molecule_key").to_pylist())
    alias = exclude.with_name("exclude_alias_keys.txt")
    banned = {x.strip() for x in exclude.read_text().splitlines() if x.strip()} | {x.strip() for x in alias.read_text().splitlines() if x.strip()}
    in_lib, in_ban = t["molecule_key"].isin(lib), t["molecule_key"].isin(banned)
    kept = t[~in_lib & ~in_ban].reset_index(drop=True)
    return kept, {"table_molecules": int(len(t)), "library_molecules": int(in_lib.sum()), "benchmark_keys_or_aliases": int(in_ban.sum()),
                  "molecules": int(len(kept)), "alias_file": str(alias)}


def cases(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """(population: the primary-denominator cases, answers: their accepted SMILES, keys: their identity-group keys)
    and the files read with their hashes."""
    pops, ans, keys, files = [], [], [], {}
    for ds in DATASETS:
        e = catalog.entry(ds, root)
        ie_path = Path(e["dir"]) / "manifests" / "identity_exclusion.parquet"
        files[ds] = {"definition_hash": e["definition_hash"], **{Path(p).name if Path(p).parent.name != "manifests" else "manifests/" + Path(p).name: sha256(p)
                                                                 for p in (e["population"], e["answers"], ie_path)}}
        p = pd.read_parquet(e["population"], columns=POP_COLUMNS)
        if p["in_primary_denominator"].isna().any():
            raise ValueError(f"{ds}: null in_primary_denominator")
        p = p[p["in_primary_denominator"].astype(bool)].copy()
        if (p["dataset_id"] != ds).any() or p["case_id"].duplicated().any():
            raise ValueError(f"{ds}: unexpected population rows")
        a = pd.read_parquet(e["answers"], columns=["case_id", "answer_smiles", "metric_key", "plain_ik14", "composition"])
        k = pd.read_parquet(ie_path, columns=["case_id", "key", "key_kind"])
        pops.append(p)
        ans.append(a[a["case_id"].isin(set(p["case_id"]))].assign(dataset=ds))
        keys.append(k[k["case_id"].isin(set(p["case_id"]))])
    pop = pd.concat(pops, ignore_index=True).rename(columns={"dataset_id": "dataset"})
    if pop["case_id"].duplicated().any():
        raise ValueError("a case id occurs in two datasets")
    return pop, pd.concat(ans, ignore_index=True), pd.concat(keys, ignore_index=True), files


# ------------------------------------------------------------------------------------------------ counts
def measured_keys(library: Path, exclude: Path) -> tuple[np.ndarray, dict]:
    """The molecule keys whose measured spectra the ranker trained or was validated on: the cleaned table's molecule keys
    less the benchmark keys (exclude_keys.txt), the archived trainer's molecule_split (legacy: ranker/data.py); their
    number must be sim67's training and validation molecules (its record)."""
    import pyarrow.parquet as pq
    lib = {k for k in pq.read_table(library, columns=["molecule_key"]).column("molecule_key").to_pylist() if isinstance(k, str) and k}
    banned = {x.strip() for x in exclude.read_text().splitlines() if x.strip()}
    keys = sorted(lib - banned)
    sim67 = json.loads((ROOT / "pipeline" / "results" / "simulated_finetune" / "sim67.json").read_text())["data"]
    want = int(sim67["simulated"]["library_train_molecules"]) + int(sim67["val_molecules"])
    if len(keys) != want:
        raise RuntimeError(f"the cleaned table less the benchmark keys holds {len(keys):,} molecules, sim67 trained and validated on {want:,}")
    return np.array(keys, "S14"), {"rule": "the cleaned table's molecule keys less exclude_keys.txt", "cleaned_table_molecules": len(lib),
                                   "benchmark_keys": len(banned), "molecules": len(keys), "sim67_training_and_validation_molecules": want}


def tally(f: pd.DataFrame) -> dict:
    c = lambda m: int(np.asarray(m, bool).sum())  # noqa: E731
    return {"molecules": int(len(f)),
            "mist_real_seen": c(f.mist_real_seen), "mist_synthetic_seen": c(f.mist_synthetic_seen), "mist_seen": c(f.mist_seen),
            "mist_unknown": c(f.mist_unknown),
            "ranker_measured_seen": c(f.ranker_measured_seen), "ranker_simulated_seen": c(f.ranker_simulated_seen), "ranker_seen": c(f.ranker_seen),
            "ranker_unknown": c(f.ranker_unknown),
            "glacier_seen": c(f.glacier_seen), "glacier_unknown": c(f.glacier_unknown),
            "unseen_mist": c(f.unseen_mist), "unseen_ranker": c(f.unseen_ranker), "unseen_glacier": c(f.unseen_glacier),
            "unseen_mist_and_ranker": c(f.unseen_mist & f.unseen_ranker), "unseen_all_three": c(f.unseen_all_three),
            "detail": {"ranker_trained_on": c(f.ranker_trained_on), "ranker_measured_seen_only_by_alias": c(f.ranker_measured_alias_seen & ~f.ranker_trained_on),
                       "ranker_simulated_seen_only_by_plain_first_block": c(f.ranker_simulated_plain_only),
                       "mist_real_seen_by_key": c(f.mist_real_seen_by_key), "mist_real_seen_only_by_fingerprint": c(f.mist_real_seen_by_fingerprint & ~f.mist_real_seen_by_key),
                       "mist_synthetic_seen_by_plain_first_block": c(f.mist_synthetic_seen_by_plain_key),
                       "mist_synthetic_seen_only_by_metric_key": c(f.mist_synthetic_seen_by_metric_key & ~f.mist_synthetic_seen_by_plain_key),
                       "mist_synthetic_seen_only_by_fingerprint": c(f.mist_synthetic_seen_by_fingerprint & ~f.mist_synthetic_seen_by_plain_key & ~f.mist_synthetic_seen_by_metric_key),
                       "mist_synthetic_seen_not_real": c(f.mist_synthetic_seen & ~f.mist_real_seen),
                       "mist_answer_unparsed": c(f.mist_answer_unparsed),
                       "ranker_simulated_seen_not_measured": c(f.ranker_simulated_seen & ~f.ranker_measured_seen),
                       "ranker_simulated_plain_first_block_only": c(f.ranker_simulated_plain_only)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--evaluation", required=True, help="the evaluation build root (holds index.json)")
    ap.add_argument("--mist-data", required=True, help="the directory of msg_all.tar.gz and msg_compact.tar.gz")
    ap.add_argument("--fourm", required=True, help="MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv")
    ap.add_argument("--out", default=str(ROOT / "build" / "isomer_search" / "exposure"),
                    help="the payload and cache directory (default: build/isomer_search/exposure of the checkout that holds this script; the shared "
                         "inputs are read from the main checkout's build/)")
    ap.add_argument("--record", required=True, help="the JSON record to write")
    ap.add_argument("--simulated", help="the simulated molecule table sim67 read (default: <build>/simulated_finetune/simulated_v1_molecules.parquet, "
                                        "<build> the directory that holds --evaluation)")
    ap.add_argument("--library", help="the cleaned table (default: <build>/clean/combined.parquet)")
    ap.add_argument("--exclude-keys", default=str(ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt"),
                    help="the trainer's benchmark keys; exclude_alias_keys.txt beside it holds their aliases")
    ap.add_argument("--per-molecule", default=str(ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"),
                    help="read for its case_id, dataset and trained_on columns only, to cross-check trained_on")
    ap.add_argument("--no-compact", action="store_true", help="skip the compact-cache check")
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    check_rdkit()
    import rdkit
    root, out, mist, fourm = Path(a.evaluation).resolve(), Path(a.out).resolve(), Path(a.mist_data).resolve(), Path(a.fourm).resolve()
    build = root.parent
    sim_table = Path(a.simulated).resolve() if a.simulated else build / "simulated_finetune" / "simulated_v1_molecules.parquet"
    library = Path(a.library).resolve() if a.library else build / "clean" / "combined.parquet"
    exclude = Path(a.exclude_keys).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stages = {}

    # --- the evaluation cases
    t = time.time()
    ix = catalog.index(root)
    pop, ans, keys, case_files = cases(root)
    log(f"evaluation build {ix['current']}: {len(pop):,} primary-denominator cases, {len(ans):,} accepted answers, {len(keys):,} identity keys")
    if not keys["key"].str.len().eq(14).all():
        raise ValueError("an identity key is not a 14-character first block")
    answer_keys = pd.concat([ans[["case_id", "metric_key"]].rename(columns={"metric_key": "key"}), ans[["case_id", "plain_ik14"]].rename(columns={"plain_ik14": "key"})])
    answer_keys = answer_keys[answer_keys["key"].notna() & (answer_keys["key"] != "")]
    known = set(zip(keys["case_id"], keys["key"]))
    answer_keys_outside = int(sum((c, k) not in known for c, k in zip(answer_keys["case_id"], answer_keys["key"])))
    ck = pd.concat([keys[["case_id", "key"]], answer_keys]).drop_duplicates().reset_index(drop=True)  # the group's keys (answers' keys are among them)
    ck_arr = np.array(ck["key"].tolist(), "S14")
    _worker_init()
    afp, _, acomp = _basic(ans["answer_smiles"].tolist())
    ans = ans.assign(fp=afp)
    stored_comp = np.array([blake8(c.encode()) if isinstance(c, str) else 0 for c in ans["composition"]], np.uint64)
    comp_mismatch = int(((acomp != stored_comp) & (acomp != 0) & (stored_comp != 0)).sum())
    compositions = np.unique(np.concatenate([acomp[acomp != 0], stored_comp[stored_comp != 0]]))
    log(f"answers: {int((afp != 0).sum()):,} of {len(afp):,} parse; {len(compositions):,} heavy-atom compositions; "
        f"{comp_mismatch} differ from the stored composition; {answer_keys_outside} answer keys outside the identity manifests")
    stages["evaluation_cases_s"] = round(time.time() - t, 1)

    with get_context("spawn").Pool(a.processes, initializer=_worker_init) as pool:
        # --- MIST: real train and val structures
        t = time.time()
        real, real_rec = mist_real(mist, out, pool, not a.no_compact)
        log(f"MIST real: {real_rec['seen_spectra']:,} train/val spectra, {real_rec['seen_smiles']:,} SMILES, {len(real['keys']):,} keys, {len(real['fps']):,} fingerprints")
        stages["mist_real_s"] = round(time.time() - t, 1)

        # --- MIST: the 4M list (synthetic lineage)
        t = time.time()
        fourm_sha = sha256(fourm)
        f4, f4_stats = identities("fourm", fourm_sha, fourm_loader(fourm), out, pool, compositions)
        f4_plain, f4_metric, f4_fp = keyset(f4["ik14"]), keyset(f4["metric"]), fpset(f4["fp"])
        fourm_rec = {"path": str(fourm), "smiles": int(len(f4["fp"])), "unparsed": int((f4["fp"] == 0).sum()),
                     "plain_first_block_failed": int(((f4["ik14"] == b"") & (f4["fp"] != 0)).sum()),
                     "distinct_fingerprints": int(len(f4_fp)), "distinct_plain_first_blocks": int(len(f4_plain)),
                     "metric_keys_rule": "computed for the SMILES whose heavy-atom composition is that of an accepted answer of these cases",
                     "metric_keys_computed": int(f4["metric_done"].sum()), "metric_keys_failed": int((f4["metric_done"] & (f4["metric"] == b"")).sum()),
                     "distinct_metric_keys": int(len(f4_metric)),
                     "metric_key_differs_from_plain_first_block": int((f4["metric_done"] & (f4["metric"] != b"") & (f4["metric"] != f4["ik14"])).sum()),
                     "identity_cache": f4_stats}
        log(f"4M list: {fourm_rec['distinct_fingerprints']:,} distinct fingerprints, {fourm_rec['distinct_plain_first_blocks']:,} plain first blocks, "
            f"{fourm_rec['metric_keys_computed']:,} metric keys computed")
        stages["fourm_s"] = round(time.time() - t, 1)

        # --- the ranker's simulated training structures
        t = time.time()
        sim, sim_counts = simulated_admitted(sim_table, library, exclude)
        sim_sha = sha256(sim_table)
        s_arr, s_stats = identities("ranker_simulated", sim_sha + "|" + str(len(sim)), lambda: sim["smiles"].tolist(), out, pool, compositions)
        sim_keys = keyset(np.array(sim["molecule_key"].tolist(), "S14"), s_arr["metric"])
        sim_plain = keyset(s_arr["ik14"])
        sim67 = json.loads((ROOT / "pipeline" / "results" / "simulated_finetune" / "sim67.json").read_text())["data"]["simulated"]
        store = json.loads((ROOT / "pipeline" / "results" / "glacier" / "structures.json").read_text())
        sim_rec = {"table": str(sim_table), "table_sha256": sim_sha,
                   "table_sha256_recorded": json.loads((ROOT / "pipeline" / "results" / "simulated_finetune" / "training_table.json").read_text())["files"]["simulated_v1_molecules.parquet"]["sha256"],
                   **sim_counts, "sim67_record": {k: sim67[k] for k in ("table_molecules", "library_molecules", "benchmark_keys_or_aliases", "listed_exclusions", "without_fingerprint", "molecules")},
                   "matches_sim67_record": all(sim_counts[k] == sim67[k] for k in ("table_molecules", "library_molecules", "benchmark_keys_or_aliases", "molecules")),
                   "glacier_store_structures": store["selected"],
                   "why_this_list": ("sim67's record (pipeline/results/simulated_finetune/sim67.json, data.simulated) distinguishes the lists: the trainer read the "
                                     "815,502 molecules of the training table (the store's 831,511 less 154 not simulated and 15,855 net charged) and admitted "
                                     "815,245 of them, leaving out 131 cleaned-table molecules and 126 benchmark keys or aliases. The admission is reproduced "
                                     "here from the same table and exclusion files, and its counts are checked against that record."),
                   "unparsed": int((s_arr["fp"] == 0).sum()), "metric_keys_computed": int(s_arr["metric_done"].sum()),
                   "metric_key_differs_from_table_key": int((s_arr["metric_done"] & (s_arr["metric"] != b"") & (s_arr["metric"] != np.array(sim["molecule_key"].tolist(), "S14"))).sum()),
                   "identity_cache": s_stats}
        if not sim_rec["matches_sim67_record"] or sim_sha != sim_rec["table_sha256_recorded"]:
            raise RuntimeError(f"the admitted simulated list does not reproduce sim67's record: {sim_counts} vs {sim_rec['sim67_record']}")
        log(f"ranker simulated: {len(sim):,} admitted structures (table {sim_counts['table_molecules']:,}), {len(sim_keys):,} keys")
        stages["ranker_simulated_s"] = round(time.time() - t, 1)

    # --- per case
    t = time.time()
    measured, measured_rec = measured_keys(library, exclude)
    hits = pd.DataFrame({"case_id": ck["case_id"], "real": np.isin(ck_arr, real["keys"]), "fourm_plain": np.isin(ck_arr, f4_plain),
                         "fourm_metric": np.isin(ck_arr, f4_metric), "sim": np.isin(ck_arr, sim_keys), "sim_plain": np.isin(ck_arr, sim_plain),
                         "measured": np.isin(ck_arr, measured)})
    by_key = hits.groupby("case_id")[["real", "fourm_plain", "fourm_metric", "sim", "sim_plain", "measured"]].any()
    ah = pd.DataFrame({"case_id": ans["case_id"], "parsed": ans["fp"] != 0, "real_fp": (ans["fp"] != 0) & np.isin(ans["fp"].to_numpy(np.uint64), real["fps"]),
                       "fourm_fp": (ans["fp"] != 0) & np.isin(ans["fp"].to_numpy(np.uint64), f4_fp)})
    by_ans = ah.groupby("case_id")[["parsed", "real_fp", "fourm_fp"]].any()
    f = pop.set_index("case_id").join(by_key).join(by_ans)
    no_keys, no_answers = int(f["real"].isna().sum()), int(f["parsed"].isna().sum())
    for c in ("real", "fourm_plain", "fourm_metric", "sim", "sim_plain", "measured", "parsed", "real_fp", "fourm_fp"):
        f[c] = f[c].astype("boolean").fillna(False).astype(bool)
    f["mist_real_seen_by_key"], f["mist_real_seen_by_fingerprint"] = f["real"], f["real_fp"]
    f["mist_real_seen"] = f["real"] | f["real_fp"]
    f["mist_synthetic_seen_by_plain_key"], f["mist_synthetic_seen_by_metric_key"], f["mist_synthetic_seen_by_fingerprint"] = f["fourm_plain"], f["fourm_metric"], f["fourm_fp"]
    f["mist_synthetic_seen"] = f["fourm_plain"] | f["fourm_metric"] | f["fourm_fp"]
    f["mist_seen"] = f["mist_real_seen"] | f["mist_synthetic_seen"]
    f["mist_answer_unparsed"] = ~f["parsed"]
    f["mist_unknown"] = f["mist_answer_unparsed"] & ~f["mist_seen"]
    tr = f[["in_cleaned_reference", "in_legacy_tier1", "in_legacy_tier2"]]
    measured_null = tr.isna().any(axis=1)
    f["ranker_trained_on"] = (tr["in_cleaned_reference"].astype("boolean") & ~tr["in_legacy_tier1"].astype("boolean")
                              & ~tr["in_legacy_tier2"].astype("boolean")).fillna(False).astype(bool)
    f["ranker_measured_alias_seen"] = f["measured"]
    f["ranker_measured_seen"] = f["ranker_trained_on"] | f["ranker_measured_alias_seen"]
    f["ranker_simulated_plain_only"] = f["sim_plain"] & ~f["sim"]
    f["ranker_simulated_seen"] = f["sim"] | f["sim_plain"]
    f["ranker_seen"] = f["ranker_measured_seen"] | f["ranker_simulated_seen"]
    f["ranker_unknown"] = measured_null & ~f["ranker_seen"]
    g = f["in_massspecgym_any_split"]
    f["glacier_unknown"] = g.isna()
    f["glacier_seen"] = g.astype("boolean").fillna(False).astype(bool)
    f["unseen_mist"] = ~f["mist_seen"] & ~f["mist_unknown"]
    f["unseen_ranker"] = ~f["ranker_seen"] & ~f["ranker_unknown"]
    f["unseen_glacier"] = ~f["glacier_seen"] & ~f["glacier_unknown"]
    f["unseen_all_three"] = f["unseen_mist"] & f["unseen_ranker"] & f["unseen_glacier"]
    flag_cols = ["mist_real_seen", "mist_real_seen_by_key", "mist_real_seen_by_fingerprint", "mist_synthetic_seen", "mist_synthetic_seen_by_plain_key",
                 "mist_synthetic_seen_by_metric_key", "mist_synthetic_seen_by_fingerprint", "mist_seen", "mist_answer_unparsed", "mist_unknown",
                 "ranker_trained_on", "ranker_measured_alias_seen", "ranker_measured_seen", "ranker_simulated_plain_only", "ranker_simulated_seen",
                 "ranker_seen", "ranker_unknown", "glacier_seen", "glacier_unknown",
                 "unseen_mist", "unseen_ranker", "unseen_glacier", "unseen_all_three"]
    payload = f.reset_index()[["case_id", "dataset", "component_id", "fold", *flag_cols]]
    payload.to_parquet(out / "exposure.parquet", index=False)
    log(f"wrote {out / 'exposure.parquet'} ({len(payload):,} cases)")

    # --- counts
    counts = {ds: tally(f[f["dataset"] == ds]) for ds in DATASETS}
    folds = {ds: tally(f[(f["dataset"] == ds) & f["fold"].isin(FOLDS)]) for ds in DATASETS}
    comb = catalog.combined(root)
    pooled = comb[comb["primary_dataset"].isin(NP_DEV) & comb["fold"].isin(FOLDS)]
    if pooled["component_id"].duplicated().any():
        raise ValueError("a component occurs twice in the combined population")
    absent = sorted(set(pooled["primary_case_id"]) - set(f.index))
    if absent:
        raise ValueError(f"{len(absent)} primary cases of the pooled population have no flags, e.g. {absent[:3]}")
    prim = f.loc[pooled["primary_case_id"]]
    members = pooled.assign(case_id=pooled["case_ids"].str.split(";")).explode("case_id")
    flagged = members["case_id"].isin(set(f.index))
    every = members[flagged].assign(u=lambda d: f.loc[d["case_id"], "unseen_all_three"].to_numpy()).groupby("component_id")["u"].all()
    n_unseen = int(prim["unseen_all_three"].sum())
    consequence = (f"{n_unseen} of the {len(pooled):,} pooled natural-product development molecules are unseen by all three models, fewer than "
                   f"{POOLED_MIN}: the criteria of section 10.3 will be read on the full population, and the generalization claim is declared "
                   "inconclusive in advance." if n_unseen < POOLED_MIN else
                   f"{n_unseen} of the {len(pooled):,} pooled natural-product development molecules are unseen by all three models, at least "
                   f"{POOLED_MIN}: the criteria of section 10.3 are read on them; the loss H is read and reported on both populations.")
    pooled_rec = {"rule": ("the evaluation build's deduplicated combined population (one row per identity group, component_id) whose primary dataset is "
                           "Enveda natural products, TIMS Bench plant standards or Public natural products, in folds 0 to 4; each molecule is read "
                           "by its designated primary case"),
                  "molecules": int(len(pooled)), "by_primary_dataset": {ds: int((pooled["primary_dataset"] == ds).sum()) for ds in NP_DEV},
                  "counts": tally(prim), "unseen_all_three": n_unseen,
                  "unseen_all_three_by_primary_dataset": {ds: int(prim.loc[(prim["dataset"] == ds).to_numpy(), "unseen_all_three"].sum()) for ds in NP_DEV},
                  "unseen_all_three_every_case_of_the_group": int(every.sum()),
                  "member_cases_outside_the_primary_denominators": int((~flagged).sum()),
                  "threshold": POOLED_MIN, "registered_consequence": consequence}
    log(consequence)

    # --- cross-checks
    msg_trainval = (f["in_massspecgym_train"].astype("boolean") | f["in_massspecgym_val"].astype("boolean")).fillna(False).astype(bool)
    pm = pd.read_csv(a.per_molecule, usecols=["case_id", "dataset", "trained_on"]).drop_duplicates()
    if pm["case_id"].duplicated().any():
        raise ValueError(f"{a.per_molecule}: trained_on differs between views of one case")
    pmj = f[["ranker_trained_on"]].join(pm.set_index("case_id")["trained_on"], how="inner")
    cross = {"answer_keys_outside_identity_manifests": answer_keys_outside, "cases_without_identity_keys": no_keys, "cases_without_answers": no_answers,
             "answer_compositions_differing_from_stored": comp_mismatch,
             "trained_on_per_molecule_csv": {"cases_compared": int(len(pmj)), "agree": int((pmj["ranker_trained_on"] == pmj["trained_on"].astype(bool)).sum())},
             "in_massspecgym_train_or_val_not_mist_real_seen": int((msg_trainval & ~f["mist_real_seen"]).sum()),
             "mist_real_seen_not_in_massspecgym_train_or_val": int((f["mist_real_seen"] & ~msg_trainval).sum()),
             "mist_real_seen_not_in_massspecgym_any_split": int((f["mist_real_seen"] & ~f["glacier_seen"]).sum())}
    stages["counts_s"] = round(time.time() - t, 1)

    # --- the record
    ins = {"msg_all.tar.gz": mist / "msg_all.tar.gz", "fourm_tsv": fourm, "simulated_molecules": sim_table, "cleaned_table": library,
           "exclude_keys": exclude, "exclude_alias_keys": exclude.with_name("exclude_alias_keys.txt"), "per_molecule_csv": Path(a.per_molecule).resolve(),
           "evaluation_index": root / "index.json", "combined_population": catalog.combined_path(root),
           "sim67_record": ROOT / "pipeline" / "results" / "simulated_finetune" / "sim67.json",
           "training_table_record": ROOT / "pipeline" / "results" / "simulated_finetune" / "training_table.json",
           "glacier_structures_record": ROOT / "pipeline" / "results" / "glacier" / "structures.json"}
    if not a.no_compact:
        ins["msg_compact.tar.gz"] = mist / "msg_compact.tar.gz"
    known_sha = {"fourm_tsv": fourm_sha, "simulated_molecules": sim_sha}
    inputs = {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": known_sha.get(k) or sha256(p)} for k, p in ins.items()}
    rules = {
        "population": "every case of each dataset's primary denominator (population.parquet, in_primary_denominator); the keys of a case are every key of its identity group (manifests/identity_exclusion.parquet) and its accepted answers' metric and plain keys; its SMILES are its accepted answer SMILES (answers.parquet)",
        "mist_real_seen": "a key of the case is the metric key (canonicalize_smiles_to_ik14) or the plain InChIKey first block of a SMILES of MIST msg_aug's real train or val spectra (msg_all labels.tsv rows whose spec is a train or val row of splits/split.tsv), the labels' InChIKey first block of such a row, or a compact train/val structure id; or the fingerprint of an accepted answer SMILES equals the fingerprint of such a SMILES or a compact train/val target fingerprint",
        "mist_synthetic_seen": "a key of the case is the plain InChIKey first block or the metric key of a SMILES of MassSpecGym's 4M list (the molecules of msg_aug's synthetic spectra), or the fingerprint of an accepted answer SMILES equals the fingerprint of a 4M SMILES. Metric keys of the 4M list are computed for the SMILES whose heavy-atom composition is that of an accepted answer: stereo removal and tautomer canonicalization keep the heavy atoms, so no other SMILES can carry an answer's metric key",
        "mist_seen": "mist_real_seen or mist_synthetic_seen",
        "mist_unknown": "not mist_seen, and no accepted answer SMILES parses (no fingerprint can be compared); unknown is not clean",
        "ranker_trained_on": "the standard page's trained_on: in_cleaned_reference and not in_legacy_tier1 and not in_legacy_tier2 (population.parquet); it reads the answers' metric keys only",
        "ranker_measured_alias_seen": "a key of the case is the molecule key of a molecule whose measured spectra the ranker trained or was validated on: the cleaned table's molecule keys less the benchmark keys (exclude_keys.txt), the trainer's molecule_split (their number is checked against sim67's record: training and validation molecules)",
        "ranker_measured_seen": "ranker_trained_on or ranker_measured_alias_seen: every key of the identity group is read, as for MIST (the review of 15 November 2026; the flag was ranker_trained_on alone before)",
        "ranker_simulated_seen": "a key of the case is the competition key (the metric key, computed under the composition rule above, or the table's own molecule_key) or the plain InChIKey first block of one of the 815,245 structures sim67 trained on as simulated spectra (the plain first blocks counted since the review of 15 November 2026: ranker_simulated_plain_only)",
        "ranker_seen": "ranker_measured_seen or ranker_simulated_seen; ranker_unknown: not seen and a trained_on population flag is null",
        "glacier_seen": "in_massspecgym_any_split (population.parquet; GLACIER's checkpoint was trained on MassSpecGym, every split counts); glacier_unknown: that flag is null",
        "unseen": "unseen_X is not X_seen and not X_unknown; unseen_all_three is unseen by MIST, the ranker and GLACIER together (unseen_mist_and_ranker is given beside it)",
        "fingerprint": FP_SPEC,
    }
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    rec = {"what": "Step 0 of the enumerate-and-score experiment: the evaluation molecules MIST msg_aug, the ranker sim67 and GLACIER saw in training (pipeline/docs/enumerate-and-score.md, section 9.3)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": commit,
           "script": {"path": "pipeline/results/isomer_search/scripts/exposure.py", "sha256": sha256(Path(__file__))},
           "command": " ".join(["/home/dean/mass-spec/.venv/bin/python", "-I", "pipeline/results/isomer_search/scripts/exposure.py", *sys.argv[1:]]),
           "outcomes_read": "none: identities and training lists only (per_molecule.csv is read for case_id, dataset and trained_on)",
           "environment": {"python": platform.python_version(), "rdkit": rdkit.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                           "identity": IDENTITY_VERSION, "processes": a.processes, "start_method": "spawn"},
           "inputs": inputs,
           "evaluation_build": {"current": ix["current"], "updated_utc": ix["updated_utc"], "global_dir": ix["global_dir"], "datasets": case_files},
           "payload": str(out / "exposure.parquet"),
           "rules": rules,
           "lists": {"mist_real": {**real_rec, "keys": int(len(real["keys"])), "fingerprints": int(len(real["fps"])),
                                   "compact_target_fingerprints_outside_smiles_fingerprints": int((~np.isin(real["fps"], real["real_smiles_fps"])).sum())},
                     "mist_synthetic_fourm": fourm_rec, "ranker_simulated": sim_rec, "ranker_measured": measured_rec, "archive_for_comparison": ARCHIVE},
           "counts_by_dataset": {NAMES[ds]: counts[ds] for ds in DATASETS},
           "counts_by_dataset_folds_0_to_4": {NAMES[ds]: folds[ds] for ds in DATASETS},
           "pooled_natural_product_development": pooled_rec,
           "cross_checks": cross,
           "seconds": {**stages, "total": round(time.time() - T0, 1)}}
    Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    Path(a.record).write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {a.record}")
    hdr = f"{'dataset':28s} {'mol':>6s} {'MISTr':>6s} {'MISTs':>6s} {'MIST':>6s} {'unk':>4s} {'Rmeas':>6s} {'Rsim':>6s} {'R':>6s} {'GLAC':>6s} {'!MIST':>6s} {'!R':>6s} {'!G':>6s} {'!all':>6s}"
    for title, table in (("all folds", counts), ("folds 0 to 4", folds)):
        print(f"\n{title}\n{hdr}")
        for ds in DATASETS:
            c = table[ds]
            print(f"{NAMES[ds]:28s} {c['molecules']:6d} {c['mist_real_seen']:6d} {c['mist_synthetic_seen']:6d} {c['mist_seen']:6d} {c['mist_unknown']:4d} "
                  f"{c['ranker_measured_seen']:6d} {c['ranker_simulated_seen']:6d} {c['ranker_seen']:6d} {c['glacier_seen']:6d} {c['unseen_mist']:6d} "
                  f"{c['unseen_ranker']:6d} {c['unseen_glacier']:6d} {c['unseen_all_three']:6d}")
    print(f"\npooled natural-product development: {pooled_rec['molecules']:,} molecules, unseen by all three {n_unseen} "
          f"(every case of the group: {pooled_rec['unseen_all_three_every_case_of_the_group']})")


if __name__ == "__main__":
    main()
