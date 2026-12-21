#!/usr/bin/env python3
"""Build a single-file `weights_only=True` FIORA-timsTOF v2 ensemble bundle (`fiora_timstof_ensemble_v1`).

Packs the audited inference (`ema_state_dict`) weights of two or more `FIORA-timsTOF v2`
checkpoints into one plain-tensor/primitive `.pt` file loadable with `torch.load(..., weights_only=True)`.
Because individual training checkpoints store both `state_dict` and `ema_state_dict` (~122 MiB),
a 2-member inference bundle storing only `ema_state_dict` per member is also ~122 MiB (zero net
bundle size growth, zero lossy compression, exact `float32` parity).

Default invocation builds the Wave 25A `50/50` ensemble (`w18b` + `w25a_stage2_ep3`) into the
worktree's `build/w25a_timstof_np_fwd_finetune/fiora_w18b_w25a_ens50.pt` and writes a JSON
provenance manifest to `pipeline/results/w25a_timstof_np_fwd_finetune/fiora_ens50_bundle_manifest.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from pipeline.fiora_timstof.model import FioraTimsTOFConfig, FioraTimsTOFModel  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

ENSEMBLE_FORMAT = "fiora_timstof_ensemble_v1"
ENSEMBLE_SCHEMA_VERSION = "fiora_timstof_ensemble/v1"
VALID_COMBINE_MODES: tuple[str, ...] = ("raw_mean",)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_fiora_ensemble_bundle(
    member_paths: Sequence[str | Path],
    out_path: str | Path,
    *,
    member_names: Sequence[str] | None = None,
    weights: Sequence[float] | None = None,
    combine: str = "raw_mean",
    use_ema: bool = True,
    manifest_out: str | Path | None = None,
) -> dict[str, Any]:
    """Pack multiple `FIORA-timsTOF v2` checkpoints into a single `weights_only=True` bundle."""
    paths = [Path(p) for p in member_paths]
    if len(paths) < 2:
        raise ValueError(f"Ensemble requires >= 2 members, got {len(paths)}")
    if combine not in VALID_COMBINE_MODES:
        raise ValueError(f"combine must be one of {VALID_COMBINE_MODES}, got {combine!r}")

    if weights is None:
        raw_w = [1.0 / len(paths)] * len(paths)
    else:
        raw_w = [float(x) for x in weights]
    if len(raw_w) != len(paths):
        raise ValueError(f"len(weights)={len(raw_w)} != len(members)={len(paths)}")
    if any((not (x >= 0.0)) for x in raw_w) or sum(raw_w) <= 0.0:
        raise ValueError(f"Member weights must be finite, >= 0, and have positive sum, got {raw_w}")
    w_sum = sum(raw_w)
    norm_w = [x / w_sum for x in raw_w]

    names = [str(n) for n in member_names] if member_names is not None else [p.stem for p in paths]
    if len(names) != len(paths):
        raise ValueError(f"len(member_names)={len(names)} != len(members)={len(paths)}")

    members_payload: list[dict[str, Any]] = []
    member_shas: list[str] = []
    member_meta_summary: list[dict[str, Any]] = []
    max_frags = 0

    for p, nm, w in zip(paths, names, norm_w):
        if not p.is_file():
            raise FileNotFoundError(f"Member checkpoint not found: {p}")
        sha = _sha256(p)
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and ckpt.get("format") == ENSEMBLE_FORMAT:
            raise ValueError(f"Refusing to nest ensemble inside ensemble: {p}")
        if not isinstance(ckpt, dict) or "config" not in ckpt:
            raise ValueError(f"Invalid single FIORA checkpoint: {p}")

        cfg_dict = dict(ckpt["config"])
        cfg = FioraTimsTOFConfig(**cfg_dict)
        sd_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "state_dict"
        raw_sd = ckpt[sd_key]

        # Validate strict state_dict compatibility & tensor finiteness
        probe = FioraTimsTOFModel(cfg)
        probe.load_state_dict(raw_sd, strict=True)
        del probe

        clean_sd: dict[str, torch.Tensor] = {}
        n_params = 0
        for k, v in raw_sd.items():
            t = v.detach().cpu().contiguous()
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite parameter {k!r} in {p}")
            clean_sd[str(k)] = t
            n_params += int(t.numel())

        max_frags = max(max_frags, int(cfg.max_frags))
        member_shas.append(sha)
        members_payload.append({
            "name": nm,
            "config": cfg_dict,
            "state_dict": clean_sd,
            "source_sha256": sha,
            "source_filename": p.name,
            "source_state_key": sd_key,
            "n_params": n_params,
        })
        member_meta_summary.append({
            "name": nm,
            "source_path": str(p),
            "source_size_bytes": int(p.stat().st_size),
            "source_sha256": sha,
            "source_state_key": sd_key,
            "weight": w,
            "n_params": n_params,
            "max_frags": int(cfg.max_frags),
            "epoch": (ckpt.get("meta") or {}).get("epoch"),
            "global_step": (ckpt.get("meta") or {}).get("global_step"),
        })

    built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload: dict[str, Any] = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "combine": str(combine),
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "member_names": list(names),
        "member_sha256s": list(member_shas),
        "members": members_payload,
        "meta": {
            "builder": "pipeline/fiora_timstof/build_fiora_ens50_bundle.py",
            "built_utc": built_utc,
            "n_members": len(members_payload),
            "combine": str(combine),
            "weights": list(norm_w),
            "member_names": list(names),
            "member_sha256s": list(member_shas),
        },
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(out)

    # Roundtrip verification with weights_only=True + bit-exact tensor equality!
    reloaded = torch.load(out, map_location="cpu", weights_only=True)
    assert reloaded.get("format") == ENSEMBLE_FORMAT
    assert reloaded.get("combine") == combine
    assert len(reloaded.get("members") or ()) == len(members_payload)
    for i, (orig_m, rel_m) in enumerate(zip(members_payload, reloaded["members"])):
        assert orig_m["name"] == rel_m["name"]
        assert set(orig_m["state_dict"].keys()) == set(rel_m["state_dict"].keys())
        for k, t0 in orig_m["state_dict"].items():
            if not torch.equal(t0, rel_m["state_dict"][k]):
                raise AssertionError(f"Roundtrip tensor mismatch at member {i} key {k!r}")

    out_sha = _sha256(out)
    out_bytes = int(out.stat().st_size)
    manifest = {
        "schema_version": "w25a_fiora_ens50_bundle_manifest/v1",
        "built_utc": built_utc,
        "format": ENSEMBLE_FORMAT,
        "combine": str(combine),
        "weights": list(norm_w),
        "max_frags": int(max_frags),
        "bundle_path": str(out),
        "bundle_filename": out.name,
        "bundle_size_bytes": out_bytes,
        "bundle_sha256": out_sha,
        "weights_only_roundtrip_verified": True,
        "bit_exact_member_tensors_verified": True,
        "members": member_meta_summary,
    }
    if manifest_out is not None:
        mp = Path(manifest_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build weights_only=True FIORA-timsTOF v2 ensemble bundle.")
    ap.add_argument(
        "--members",
        nargs="+",
        default=[
            str(INPUTS / "w18b_c2a_fiora_ik14_v2" / "fiora_timstof_best.pt"),
            str(OUT / "w25a_timstof_np_fwd_finetune" / "colab_out_stage2" / "fiora_timstof_np_best.pt"),
        ],
    )
    ap.add_argument(
        "--names",
        nargs="+",
        default=["w18b_fiora_v2_ema", "w25a_stage2_ep3_ema"],
    )
    ap.add_argument("--weights", nargs="+", type=float, default=[0.5, 0.5])
    ap.add_argument("--combine", choices=VALID_COMBINE_MODES, default="raw_mean")
    ap.add_argument(
        "--out",
        default=str(OUT / "w25a_timstof_np_fwd_finetune" / "fiora_w18b_w25a_ens50.pt"),
    )
    ap.add_argument(
        "--manifest-out",
        default=str(ROOT / "pipeline" / "results" / "w25a_timstof_np_fwd_finetune" / "fiora_ens50_bundle_manifest.json"),
    )
    args = ap.parse_args(argv)
    m = build_fiora_ensemble_bundle(
        args.members,
        args.out,
        member_names=args.names,
        weights=args.weights,
        combine=args.combine,
        use_ema=True,
        manifest_out=args.manifest_out,
    )
    print(
        f"Built {m['bundle_path']} ({m['bundle_size_bytes']:,} bytes, sha256={m['bundle_sha256']}) "
        f"[format={m['format']}, combine={m['combine']}, weights={m['weights']}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
