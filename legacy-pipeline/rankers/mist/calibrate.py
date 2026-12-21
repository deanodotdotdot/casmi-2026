"""The bit threshold of each MIST checkpoint, calibrated on its own validation fold as upstream does, and a sanity
reading of the vendored model on the release's test fold (results/rankers/mist/README.md, "The model").

  .venv/bin/python -I rankers/mist/calibrate.py [--threads 4]

For each checkpoint of build/rankers/mist/downloads/zenodo_23303289, the vendored model (predict/scorers/mist/model.py)
predicts the release's compact val and test caches (MSG for the msg checkpoints, CANOPUS for the canopus ones;
features exactly as released). The threshold is upstream's calibrate_threshold (src/mist/metrics.py): the one scalar
that makes the predicted on-bit total equal the validation targets' on-bit total. The test reading is upstream's
spectrum-level Tanimoto of the thresholded prediction against the target bits, plus the mean cosine. The thresholds
go to predict/scorers/mist/thresholds.json (shipped in code.zip, read by the scorer's Tanimoto column); everything to
results/rankers/mist/calibration.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402

DOWNLOADS = ROOT / "build" / "rankers" / "mist" / "downloads"
CHECKPOINTS = ("mist_msg_noaug", "mist_msg_aug", "mist_canopus_noaug", "mist_canopus_aug")


def calibrate_threshold(probabilities: np.ndarray, targets: np.ndarray) -> float:
    """Upstream's calibrate_threshold (coleygroup/MIST src/mist/metrics.py, MIT): match the total on-bit count."""
    flat = probabilities.reshape(-1)
    desired_on = int(np.asarray(targets, dtype=np.uint64).sum())
    boundary = flat.size - desired_on
    part = np.partition(flat, (boundary - 1, boundary))
    largest_off, smallest_on = float(part[boundary - 1]), float(part[boundary])
    return (largest_off + smallest_on) / 2.0 if smallest_on > largest_off else smallest_on


def predict_cache(model, cache: Path, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    import torch
    p = cache / "part_00000"
    a = {k: np.load(p / f"{k}.npy", allow_pickle=False) for k in ("form_vec", "ion_vec", "intens", "peak_type", "lengths")}
    targets = np.unpackbits(np.load(p / "fingerprints.npy", allow_pickle=False), axis=-1, count=4096, bitorder="little")
    out = np.empty((len(a["lengths"]), 4096), np.float32)
    with torch.inference_mode():
        for i in range(0, len(out), batch):
            s = slice(i, i + batch)
            out[s] = model({"form_vec": torch.from_numpy(a["form_vec"][s].astype(np.float32)), "ion_vec": torch.from_numpy(a["ion_vec"][s].astype(np.int64)),
                            "intens": torch.from_numpy(a["intens"][s].astype(np.float32)), "types": torch.from_numpy(a["peak_type"][s].astype(np.int64)),
                            "num_peaks": torch.from_numpy(a["lengths"][s].astype(np.int64))}).numpy()
    return out, targets


def main() -> None:
    import torch
    from predict.scorers.mist import model as M
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINTS))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out_json = ROOT / "results" / "rankers" / "mist" / "calibration.json"
    thr_json = ROOT / "predict" / "scorers" / "mist" / "thresholds.json"
    doc = json.loads(out_json.read_text()) if out_json.exists() else {}
    thresholds = json.loads(thr_json.read_text()) if thr_json.exists() else {}
    for name in a.checkpoints:
        t0 = time.time()
        model, meta = M.load(DOWNLOADS / "zenodo_23303289" / f"{name}.ckpt")
        ds = "msg" if "_msg_" in name else "canopus"
        cache = DOWNLOADS / "extracted" / "data" / "compact" / ds
        pv, tv = predict_cache(model, cache / "val")
        thr = calibrate_threshold(pv, tv)
        pt, tt = predict_cache(model, cache / "test")
        bits = pt >= thr
        inter = np.logical_and(bits, tt.astype(bool)).sum(1)
        union = np.logical_or(bits, tt.astype(bool)).sum(1)
        tani = inter / np.maximum(union, 1)
        cos = (pt * tt).sum(1) / np.maximum(np.linalg.norm(pt, axis=1) * np.linalg.norm(tt, axis=1), 1e-12)
        doc[name] = {"dataset": ds, "step": int(meta["step"]), "val_spectra": len(pv), "test_spectra": len(pt), "threshold": round(thr, 6),
                     "test_mean_tanimoto": round(float(tani.mean()), 4), "test_mean_cosine": round(float(cos.mean()), 4),
                     "test_predicted_on_bits_mean": round(float(bits.sum(1).mean()), 2), "test_true_on_bits_mean": round(float(tt.sum(1).mean()), 2),
                     "seconds": round(time.time() - t0, 1)}
        thresholds[name] = round(thr, 6)
        print(name, doc[name], flush=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=1) + "\n")
    thr_json.write_text(json.dumps(thresholds, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
