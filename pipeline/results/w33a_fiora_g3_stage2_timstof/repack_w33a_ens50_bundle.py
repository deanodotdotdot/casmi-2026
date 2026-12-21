#!/usr/bin/env python3
"""Repack Wave 33A `fiora_g3_s15_s2_ens50.pt` with `"default_metric": "entropy"` (`weights_only=True`).

Reads the Colab-built lossless 50/50 bundle (`colab_out/s2b/fiora_g3_s15_s2_ens50.pt`,
pinned SHA-256 `870afd1dc0b2e1d0d6809af1538239bf499e200838e7f8d65f95589660e7f55c`), attaches
`"default_metric": "entropy"` at the top level and in `meta`, writes atomically to
`build/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt`, verifies exact `torch.equal`
round-trip across every parameter tensor of both members under `weights_only=True`, confirms
merged `fiora_g3_s15_best.pt` is completely untouched, and writes the updated manifest JSON.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.fiora_g3.infer import ENSEMBLE_FORMAT, ENSEMBLE_SCHEMA_VERSION

RES_DIR = Path(__file__).resolve().parent
WORK_BUILD = ROOT / "build" / "w33a_fiora_g3_stage2_timstof"
SRC_BUNDLE = WORK_BUILD / "colab_out" / "s2b" / "fiora_g3_s15_s2_ens50.pt"
DST_BUNDLE = WORK_BUILD / "fiora_g3_s15_s2_ens50.pt"
MANIFEST_OUT = RES_DIR / "fiora_g3_s15_s2_ens50_manifest.json"
MAIN_S15_CKPT = Path("/home/dean/mass-spec/build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt")

EXPECTED_SRC_BUNDLE_SHA256 = "870afd1dc0b2e1d0d6809af1538239bf499e200838e7f8d65f95589660e7f55c"
EXPECTED_S15_SHA256 = "3c03c33b875a753face7bec225bed2402079c66ed0b6dfebddd7450eb407ae85"
EXPECTED_S2B_SHA256 = "5043481a2656b0f803051d8a856c66b7028145a579d65d06a5b3b44c85293edc"
DEFAULT_METRIC = "entropy"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not SRC_BUNDLE.is_file():
        raise FileNotFoundError(f"Source bundle not found: {SRC_BUNDLE}")
    src_sha = _sha256_file(SRC_BUNDLE)
    if src_sha != EXPECTED_SRC_BUNDLE_SHA256:
        raise ValueError(f"Source bundle SHA-256 mismatch: got {src_sha}, expected {EXPECTED_SRC_BUNDLE_SHA256}")

    # Confirm merged s15 checkpoint is completely untouched
    s15_untouched_sha = None
    if MAIN_S15_CKPT.is_file():
        s15_untouched_sha = _sha256_file(MAIN_S15_CKPT)
        if s15_untouched_sha != EXPECTED_S15_SHA256:
            raise ValueError(f"Merged s15 checkpoint SHA-256 mismatch: {s15_untouched_sha}")

    orig: dict[str, Any] = torch.load(SRC_BUNDLE, map_location="cpu", weights_only=True)
    assert orig.get("format") == ENSEMBLE_FORMAT, f"Unexpected format: {orig.get('format')}"
    assert orig.get("combine") == "raw_mean", f"Unexpected combine: {orig.get('combine')}"
    assert orig.get("weights") == [0.5, 0.5], f"Unexpected weights: {orig.get('weights')}"
    assert orig.get("member_sha256s") == [EXPECTED_S15_SHA256, EXPECTED_S2B_SHA256], (
        f"Unexpected member SHA-256s: {orig.get('member_sha256s')}"
    )

    repacked_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = dict(orig)
    payload["default_metric"] = DEFAULT_METRIC
    meta = dict(orig.get("meta") or {})
    meta["default_metric"] = DEFAULT_METRIC
    meta["repacked_utc"] = repacked_utc
    meta["repacked_from_bundle_sha256"] = src_sha
    meta["repack_script"] = "pipeline/results/w33a_fiora_g3_stage2_timstof/repack_w33a_ens50_bundle.py"
    payload["meta"] = meta

    DST_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    tmp = DST_BUNDLE.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, DST_BUNDLE)

    # Bit-exact `weights_only=True` round-trip verification across EVERY parameter tensor
    reloaded: dict[str, Any] = torch.load(DST_BUNDLE, map_location="cpu", weights_only=True)
    assert reloaded.get("format") == ENSEMBLE_FORMAT
    assert reloaded.get("combine") == "raw_mean"
    assert reloaded.get("default_metric") == DEFAULT_METRIC
    assert reloaded.get("weights") == [0.5, 0.5]
    assert len(reloaded.get("members", [])) == 2
    n_tensors_checked = 0
    n_elems_checked = 0
    for m_orig, m_rel in zip(orig["members"], reloaded["members"]):
        assert m_orig["name"] == m_rel["name"]
        assert m_orig["config"] == m_rel["config"]
        assert set(m_orig["state_dict"].keys()) == set(m_rel["state_dict"].keys())
        for k, t_orig in m_orig["state_dict"].items():
            t_rel = m_rel["state_dict"][k]
            assert torch.equal(t_orig, t_rel), f"Bit-exact mismatch on {m_orig['name']}:{k}"
            n_tensors_checked += 1
            n_elems_checked += int(t_rel.numel())

    dst_size = int(DST_BUNDLE.stat().st_size)
    dst_sha = _sha256_file(DST_BUNDLE)

    prev_manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8")) if MANIFEST_OUT.is_file() else {}
    manifest = {
        "format": ENSEMBLE_FORMAT,
        "schema_version": ENSEMBLE_SCHEMA_VERSION,
        "built_utc": prev_manifest.get("built_utc"),
        "repacked_utc": repacked_utc,
        "bundle_relpath": "build/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt",
        "bundle_size_bytes": dst_size,
        "bundle_sha256": dst_sha,
        "source_colab_bundle_size_bytes": int(SRC_BUNDLE.stat().st_size),
        "source_colab_bundle_sha256": src_sha,
        "combine": "raw_mean",
        "default_metric": DEFAULT_METRIC,
        "weights": [0.5, 0.5],
        "max_frags": int(reloaded["max_frags"]),
        "max_spd": int(reloaded["max_spd"]),
        "weights_only_roundtrip_exact": True,
        "n_tensors_verified_torch_equal": n_tensors_checked,
        "n_elements_verified_torch_equal": n_elems_checked,
        "merged_s15_untouched_sha256": s15_untouched_sha,
        "members": prev_manifest.get("members", []),
    }
    tmp_m = MANIFEST_OUT.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_m, MANIFEST_OUT)

    print(
        json.dumps(
            {
                "bundle_path": str(DST_BUNDLE),
                "bundle_size_bytes": dst_size,
                "bundle_sha256": dst_sha,
                "default_metric": DEFAULT_METRIC,
                "n_tensors_verified_torch_equal": n_tensors_checked,
                "n_elements_verified_torch_equal": n_elems_checked,
                "merged_s15_untouched_sha256": s15_untouched_sha,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
