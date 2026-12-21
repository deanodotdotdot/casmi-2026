"""The DreaMS facts and the step-0 equivalence, measured on the real checkpoint and real library spectra:

  .venv/bin/python -I ranker/check_backbone.py [--n 1000] -> results/ranker/backbone_check.json

Reads the checkpoint's arguments (width, depth, heads, Fourier layout), counts parameters, and compares the
modified spectrum encoder at step 0 (zero-initialised tables and Fourier columns) with the unmodified backbone on
`n` library spectra below 1,000 Da: the additive condition path (the default, `model.DEFAULT_CONDITION_MODE`) and
the Fourier extension are exact, and the script fails if the default mode is not; the attended condition tokens
(adduct and energy; the instrument token is off), kept as an experiment, are not (ranker/README.md, "Deviations from
the plan"; docs/rankers/class2_ranker.md, the 28 October 2026 amendments to decision 3). It also measures, on the first
`n_bf16` of those spectra under CPU bfloat16 autocast, how far the default encoder's precursor embedding drifts from
the fp32 one along the precision path it uses (the m/z front end in float32, the transformer under autocast) and
along the unfixed path (everything under autocast, including the Fourier matmul 2π·m/z @ b). ranker/README.md quotes
this file.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from ranker import DREAMS_CHECKPOINT, LIBRARY, RESULTS  # noqa: E402
from ranker.backbone import parameter_count, pretrained_backbone  # noqa: E402
from ranker.data import LIBRARY_COLUMNS, SpectrumStore  # noqa: E402
from ranker.model import DEFAULT_CONDITION_MODE, SpectrumEncoder, apply_regime  # noqa: E402

STEP0_CHECKS = (("fourier_extension_and_additive_conditions", (2000.0, 4000.0), "additive"), ("additive_conditions_only", (), "additive"),
                ("fourier_extension_and_condition_tokens", (2000.0, 4000.0), "tokens"))
DEFAULT_CHECK = "fourier_extension_and_additive_conditions"  # the encoder as built by default: both additions, additive conditions


def unfixed_forward(backbone, spec: torch.Tensor) -> torch.Tensor:
    """The backbone's forward as it was before the review's fix: the whole front end under the surrounding autocast."""
    fourier = backbone.ff_fourier(backbone.fourier_enc(spec[..., [0]]))
    peaks = backbone.ff_peak(spec / backbone.mz_scale.to(spec.dtype))
    x = torch.cat([peaks, fourier], dim=-1)
    return backbone.encode(x, backbone.padding_mask(spec), fourier.sum(-1) if backbone.graphormer else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n-bf16", type=int, default=200, help="spectra for the bfloat16 autocast check (CPU bf16 is about ten times slower than fp32)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    backbone, bb_args = pretrained_backbone(DREAMS_CHECKPOINT)
    backbone.eval()
    b = backbone.fourier_enc.b.detach()[0]
    facts = {"checkpoint": str(DREAMS_CHECKPOINT), "lightning_version": bb_args.get("lightning_version"), "global_step": bb_args.get("global_step"),
             "d_model": backbone.d_model, "d_peak": bb_args["d_peak"], "d_fourier": bb_args["d_fourier"], "n_layers": backbone.n_layers, "n_heads": backbone.n_heads,
             "parameters": parameter_count(backbone), "parameters_trainable": parameter_count(backbone, True),
             "parameters_with_pretraining_heads": parameter_count(backbone) + 20000 * 1024 + 20000 + 2048,
             "fourier_strategy": bb_args["fourier_strategy"], "fourier_trainable": bb_args["fourier_trainable"], "fourier_n_frequencies": int(b.numel()),
             "fourier_periods_first": [float(1 / x) for x in b[:3]], "fourier_periods_at_split": [float(1 / x) for x in b[4997:5001]],
             "fourier_periods_last": [float(1 / x) for x in b[-2:]], "fourier_features": backbone.fourier_enc.num_features(),
             "ff_fourier_depth": bb_args["ff_fourier_depth"], "ff_fourier_hidden": bb_args["ff_fourier_d"], "ff_peak_depth": bb_args["ff_peak_depth"],
             "max_mz": backbone.max_mz, "pretraining_max_peaks": bb_args.get("max_peaks_n"), "precursor_intensity": bb_args.get("prec_intens"),
             "graphormer_mz_diffs": bb_args["graphormer_mz_diffs"], "graphormer_parametrized": bb_args["graphormer_parametrized"],
             "no_transformer_bias": bb_args["no_transformer_bias"], "pre_norm": bb_args["pre_norm"], "scnorm": bb_args["scnorm"],
             "dropout": bb_args["dropout"], "att_dropout": bb_args["att_dropout"], "mask_semantics": "padding rows (m/z 0) are masked as queries, not as keys"}
    # spectra: a random sample of the first row group, precursor below 1,000 Da
    f = pq.ParquetFile(LIBRARY)
    t = f.read_row_group(0, columns=LIBRARY_COLUMNS)
    rng = np.random.default_rng(args.seed)
    prec = t.column("precursor_mz").to_numpy()
    rows = rng.choice(np.flatnonzero(prec < 1000.0), args.n, replace=False)
    sub = t.take(rows)
    keys = sub.column("molecule_key").to_pylist()
    store = SpectrumStore.from_arrow(sub, {k: i for i, k in enumerate(dict.fromkeys(keys))})
    batches = [store.batch(np.arange(i, min(i + 50, store.n))) for i in range(0, store.n, 50)]
    with torch.no_grad():
        ref = torch.cat([torch.nn.functional.normalize(backbone(bt.spec)[:, 0], dim=-1) for bt in batches])
        checks = {}
        for name, periods, mode in STEP0_CHECKS:
            enc = SpectrumEncoder(backbone, periods, mode).eval()
            out = torch.cat([enc(bt) for bt in batches])
            cos = (out * ref).sum(-1)
            checks[name] = {"condition_mode": mode, "fourier_periods": list(periods), "max_abs_diff": float((out - ref).abs().max()), "cosine_min": float(cos.min()),
                            "cosine_mean": float(cos.mean()), "cosine_median": float(cos.median()), "exact": bool(torch.equal(out, ref))}
    assert checks[DEFAULT_CHECK]["condition_mode"] == DEFAULT_CONDITION_MODE
    checks["default"] = {"condition_mode": DEFAULT_CONDITION_MODE, "check": DEFAULT_CHECK, "exact": checks[DEFAULT_CHECK]["exact"],
                         "max_abs_diff": checks[DEFAULT_CHECK]["max_abs_diff"]}
    if not checks["default"]["exact"]:
        raise RuntimeError(f"the default condition mode {DEFAULT_CONDITION_MODE!r} is not exact at step 0: {checks[DEFAULT_CHECK]}")
    # bfloat16 autocast against fp32, on the default encoder's precision path and on the unfixed one
    enc = SpectrumEncoder(backbone, (2000.0, 4000.0), DEFAULT_CONDITION_MODE).eval()
    few = [bt for bt in batches][: max(1, args.n_bf16 // 50)]
    with torch.no_grad():
        ref = torch.cat([enc(bt) for bt in few])
        ref_bb = torch.cat([torch.nn.functional.normalize(backbone(bt.spec)[:, 0], dim=-1) for bt in few])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            fixed = torch.cat([enc(bt) for bt in few])
            unfixed = torch.cat([torch.nn.functional.normalize(unfixed_forward(backbone, bt.spec)[:, 0].float(), dim=-1) for bt in few])
    bf16 = {"n_spectra": int(ref.shape[0]), "device": "cpu", "condition_mode": DEFAULT_CONDITION_MODE,
            "front_end_fp32_transformer_bf16": {"cosine_mean": float((fixed * ref).sum(-1).mean()), "cosine_min": float((fixed * ref).sum(-1).min())},
            "everything_bf16_unfixed": {"cosine_mean": float((unfixed * ref_bb).sum(-1).mean()), "cosine_min": float((unfixed * ref_bb).sum(-1).min())}}
    regimes = {r: apply_regime(SpectrumEncoder(backbone, (2000.0, 4000.0), DEFAULT_CONDITION_MODE), r) for r in ("frozen", "lower_frozen", "all")}
    out = {"facts": facts, "n_spectra": int(store.n), "step0": checks, "bf16_autocast": bf16, "regimes": regimes, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "backbone_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
