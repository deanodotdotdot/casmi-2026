"""The checks of the vendored MIST code (results/rankers/mist/README.md, "The model"), written to
results/rankers/mist/checks.json.

  # once, in a throwaway venv with h5py (the project has no h5py): the release's raw spectra of the test rows checked
  scratch/bin/python -I rankers/mist/checks.py dump --data build/rankers/mist/downloads/extracted/data --out <dump.json>
  .venv/bin/python -I rankers/mist/checks.py run --dump <dump.json> [--upstream build/rankers/mist/downloads/mist_repo/src]

`run` reads, for the msg_noaug and msg_aug checkpoints:
  1. the vendored model against upstream's (coleygroup/MIST at 48e339b, src/mist/models, read before running) on 256
     rows of the release's MSG test cache, both loaded from the same weights: the largest absolute difference;
  2. batched (padded to 11 tokens, the padding masked) against single (each row alone, unpadded): the largest absolute
     difference (the batched-inference mask bug of the original MIST would show here);
and, without a model, 3. the featurization (predict/scorers/mist/featurize.py) of the release's raw test spectra (the
CANOPUS test fold merged over energies, the first 3,000 MSG test rows per energy) against the release's compact test
rows: token count, ion and intensity agreement, and the formula tokens compared in order and as a set (ties between
equal intensities may order or cut differently); 4. per checkpoint, the norm of the first layer's input weights for
each adduct token (an adduct never trained keeps its initial weights or decays to 0); 5. the coverage of the score
tables: molecules without a usable spectrum (mist_nspec 0) and the NaN share of mist_cos per table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402

DOWN = ROOT / "build" / "rankers" / "mist" / "downloads"
OUT = ROOT / "results" / "rankers" / "mist" / "checks.json"


def dump(data: Path, out: Path) -> None:
    import h5py
    res = {}
    for ds, n in (("canopus", 819), ("msg", 3000)):
        names = np.load(data / "compact" / ds / "test" / "part_00000" / "names.npy", allow_pickle=False).astype(str)[:n]
        f = h5py.File(data / f"{ds}_all" / "spec_files.hdf5", "r")
        rows = []
        for nm in names:
            v = f[nm.split("_collision")[0] + ".ms"][()]
            v = v[0] if isinstance(v, np.ndarray) else v
            rows.append({"name": nm, "ms": v.decode() if isinstance(v, bytes) else v})
        res[ds] = rows
    out.write_text(json.dumps(res))


def parse_ms(text: str):
    meta, peaks, cur = {}, {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith((">", "#")):
            f = line[1:].split(maxsplit=1)
            if f and f[0] == "collision":
                cur = f[1].replace(" eV", "") if len(f) > 1 else None
                peaks.setdefault(cur, [])
                continue
            if len(f) == 2:
                meta[f[0].lower()] = f[1]
            continue
        mz, it = map(float, line.split()[:2])
        peaks.setdefault(cur, []).append((mz, it))
    return meta, peaks


def featurization(dump_path: Path) -> dict:
    from predict.scorers.mist import featurize as F
    d = json.loads(dump_path.read_text())
    out = {}
    for ds in ("canopus", "msg"):
        p = DOWN / "extracted" / "data" / "compact" / ds / "test" / "part_00000"
        arr = {k: np.load(p / f"{k}.npy", allow_pickle=False) for k in ("form_vec", "ion_vec", "intens", "lengths")}
        idx = {n: i for i, n in enumerate(np.load(p / "names.npy", allow_pickle=False).astype(str))}
        c = {"rows": 0, "same_length": 0, "same_ions": 0, "same_intensities": 0, "same_formulas_in_order": 0, "same_tokens_as_set": 0}
        for r in d[ds]:
            i = idx[r["name"]]
            meta, peaks = parse_ms(r["ms"])
            if ds == "msg":
                en = r["name"].split("_collision ")[1]
                allp = peaks.get(en) or [x for v in peaks.values() for x in v]
            else:
                allp = [x for v in peaks.values() for x in v]
            a = np.asarray(allp, np.float64)
            form, ions, ints, _, n, _ = F.tokens(F.process_peaks(a[:, 0], a[:, 1], float(meta["parentmass"])), meta["formula"], meta["ionization"])
            c["rows"] += 1
            if n != int(arr["lengths"][i]):
                continue
            c["same_length"] += 1
            theirs_f, theirs_i = arr["form_vec"][i, :n].astype(np.float32), arr["intens"][i, :n].astype(np.float32)
            c["same_ions"] += bool(np.array_equal(ions[:n], arr["ion_vec"][i, :n].astype(np.int64)))
            c["same_intensities"] += bool(np.array_equal(np.sort(ints[:n]), np.sort(theirs_i)))
            c["same_formulas_in_order"] += bool(np.array_equal(form[:n], theirs_f))
            ours = sorted(map(tuple, np.column_stack([form[:n], ints[:n, None]]).tolist()))
            c["same_tokens_as_set"] += ours == sorted(map(tuple, np.column_stack([theirs_f, theirs_i[:, None]]).tolist()))
        out[ds] = c
    return out


def models(upstream: Path, rows: int = 256) -> dict:
    import torch
    from predict.scorers.mist import model as M
    torch.set_num_threads(4)
    p = DOWN / "extracted" / "data" / "compact" / "msg" / "test" / "part_00000"
    a = {k: np.load(p / f"{k}.npy", allow_pickle=False) for k in ("form_vec", "ion_vec", "intens", "peak_type", "lengths")}
    ix = np.linspace(0, len(a["lengths"]) - 1, rows).astype(int)

    def batch(sel, width=None):
        w = width or a["form_vec"].shape[1]
        return {"form_vec": torch.from_numpy(a["form_vec"][sel, :w].astype(np.float32)), "ion_vec": torch.from_numpy(a["ion_vec"][sel, :w].astype(np.int64)),
                "intens": torch.from_numpy(a["intens"][sel, :w].astype(np.float32)), "types": torch.from_numpy(a["peak_type"][sel, :w].astype(np.int64)),
                "num_peaks": torch.from_numpy(a["lengths"][sel].astype(np.int64)), "instruments": torch.zeros(len(sel), dtype=torch.int64)}
    sys.path.insert(0, str(upstream))
    from mist.models.scaled_mist import ScaledMIST  # upstream, read before running
    out = {}
    for name in ("mist_msg_noaug", "mist_msg_aug"):
        path = DOWN / "zenodo_23303289" / f"{name}.ckpt"
        ours, _ = M.load(path)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        up = ScaledMIST(**ck["config"]["model"])
        up.load_state_dict(ck["ema_model"], strict=True)
        up.eval()
        with torch.inference_mode():
            p_ours = ours(batch(ix)).numpy()
            p_up = up(batch(ix))[0].numpy()
            single = np.vstack([ours(batch([i], int(a["lengths"][i]))).numpy() for i in ix])
        out[name] = {"rows": rows, "vendored_vs_upstream_max_abs": float(np.abs(p_ours - p_up).max()),
                     "batched_vs_single_max_abs": float(np.abs(p_ours - single).max())}
    return out


def adduct_weights() -> dict:
    import torch
    from predict.scorers.mist.featurize import ION_LST
    out = {}
    for name in ("mist_msg_noaug", "mist_msg_aug", "mist_canopus_noaug", "mist_canopus_aug"):
        w = torch.load(DOWN / "zenodo_23303289" / f"{name}.ckpt", map_location="cpu", weights_only=True)["ema_model"]["encoder.intermediate_layer.input_layer.weight"]
        base = 162 * 2 + 4  # formula and difference embeddings, then the four peak types, then the adduct one-hot
        out[name] = {ion: round(float(w[:, base + i].norm()), 3) for i, ion in enumerate(ION_LST)}
    return out


def coverage() -> dict:
    import pandas as pd
    out = {}
    for t in ("t1", "t1_retier", "t2"):
        df = pd.read_parquet(ROOT / "build" / "rankers" / "mist" / f"scores_{t}.parquet", columns=["molecule_id", "mist_cos", "mist_nspec"])
        per = df.groupby("molecule_id")["mist_nspec"].first()
        out[t] = {"molecules": int(len(per)), "without_usable_spectrum": int((per == 0).sum()), "usable_spectra_mean": round(float(per.mean()), 2),
                  "mist_cos_nan_share": round(float(df["mist_cos"].isna().mean()), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("dump", "run"))
    ap.add_argument("--data", default=str(DOWN / "extracted" / "data"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--upstream", default=str(DOWN / "mist_repo" / "src"))
    a = ap.parse_args()
    if a.what == "dump":
        dump(Path(a.data), Path(a.out))
        return
    doc = {"models": models(Path(a.upstream)), "featurization": featurization(Path(a.dump)), "adduct_input_weight_norms": adduct_weights(),
           "coverage": coverage()}
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
