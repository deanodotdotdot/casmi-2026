"""Fixed-sample CPU execution benchmark; no fit or ranking/evaluation reading."""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import pyarrow.parquet as pq
import torch
from pipeline.glacier import timstof as GT
from pipeline.paths import INPUTS, OUT

ap = argparse.ArgumentParser()
ap.add_argument("--threads", nargs="+", type=int, choices=range(1, 13), default=[1, 2, 4, 6])
ap.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
args = ap.parse_args()

shard = sorted((OUT / "w15_ma0d_seed_parent/shift_simulations").glob("part-*.parquet"))[0]
rows = pq.read_table(shard).to_pylist()
smiles = list(dict.fromkeys(r["smiles"] for r in rows if r["polarity"] == "pos"))[:64]
model = GT.load_checkpoint(INPUTS / "glacier/s3_arm3_v2.pt", device="cpu")
result = {}
for threads in args.threads:
    torch.set_num_threads(threads)
    start = time.perf_counter()
    spectra = GT.simulate_timstof(model, smiles, [35.] * len(smiles), adduct="[M+H]+",
        instrument="timsTOF", batch_size=32, device="cpu")
    result[str(threads)] = dict(seconds=time.perf_counter()-start, molecules=len(smiles),
        nonempty=sum(bool(len(s.mz)) for s in spectra))
receipt = dict(settings=result, casmi_files_read=0, sealed_1_3_read=False, external_check_read=False)
args.out.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt))
