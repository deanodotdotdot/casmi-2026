"""Self-contained NVIDIA L4 CUDA parity & throughput benchmark generating `benchmark_tier1_gpu_l4.json`.

Supports three modes:
  1. `--dry-run`: local 0.0 CU CPU sanity check of imports, guards, and small scoring path.
  2. `--prepare-inputs`: reproducibly prepares `dev04_5k_tier1_feats.npz` (exact 5,000 unique
     non-CASMI `dev04_cube/base_candidates.parquet` SMILES with embedded SHA-256 provenance) and
     `ens4_struct_encoders.pt` + `ens4_struct_encoders.provenance.json` from the 4 production
     `ens4` checkpoints in `RANKER_DIR`.
  3. Default CUDA benchmark mode (on approved Colab L4 session via `flock` + fresh subprocess):
     - Enforces exact `n == 5000` inputs and `ENS4_RANKER_FILES` checkpoint identity + SHA-256 provenance.
     - Enforces exact tiled candidate counts (`10,000` and `100,000`, `len(lens_n) == n_cand`).
     - Verifies strict `bit_exact=True` CUDA (`allow_tf32=False`, `use_deterministic_algorithms(True)`,
       `CUBLAS_WORKSPACE_CONFIG=:4096:8`): `0.0` exact diff vs eager CUDA `ens4` AND `0.0` exact diff
       vs production NumPy FP64 BLAS `SubformulaRankerScorer` `h1_bce`!
     - Benchmarks fast modes (`fp16`, `tf32`, `bf16`, `fp32`) against CPU FP32/FP64 reference (`<= 1e-3`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline import fast_chem  # noqa: E402
from pipeline.isomer_rank.contrastive import weighted_mean  # noqa: E402
from pipeline.isomer_rank.fingerprint import Sparse  # noqa: E402
from pipeline.isomer_rank.model import FingerprintEncoder  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.fp_targets import unpack_bits_5286  # noqa: E402
from pipeline.tier1_fast import (  # noqa: E402
    ENS4_RANKER_FILES,
    Tier1FastScorer,
    default_ens4_paths,
    select_union_75_25,
)

EXPECTED_N_PARITY = 5000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over sorted parameter names, shapes, dtypes, and raw tensor bytes."""
    h = hashlib.sha256()
    for name in sorted(sd):
        t = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _validate_sha256_hex(val: object, label: str) -> str:
    if not isinstance(val, str) or len(val) != 64:
        raise ValueError(f"{label} must be a 64-char hex SHA-256, got {val!r}")
    if any(c not in "0123456789abcdef" for c in val) or set(val) == {"0"}:
        raise ValueError(f"{label} is invalid or all-zeros: {val!r}")
    return val


def _metrics(n: int, elapsed_s: float) -> dict[str, float]:
    e = max(elapsed_s, 1e-9)
    return {
        "n": int(n),
        "elapsed_s": round(e, 4),
        "mols_per_sec": round(n / e, 1),
        "ms_per_mol": round(1000.0 * e / max(n, 1), 5),
    }


def _prepare_inputs(feats_npz: Path, weights_pt: Path, provenance_json: Path, *, skip_weights_rewrite: bool = False) -> None:
    """Reproducibly prepare exact 5,000-row dev04 features and 4-ranker structure weights + SHA-256 provenance."""
    import pyarrow.parquet as pq

    base_pq = INPUTS / "dev04_cube" / "base_candidates.parquet"
    if not base_pq.is_file():
        raise FileNotFoundError(f"Missing dev04_cube parquet: {base_pq}")
    t = pq.read_table(base_pq, columns=["dataset", "smiles"])
    dev_smis: list[str] = []
    seen: set[str] = set()
    for ds, smi in zip(t["dataset"].to_pylist(), t["smiles"].to_pylist()):
        if "casmi" in str(ds).lower():
            continue
        if smi and smi not in seen:
            seen.add(smi)
            dev_smis.append(smi)
        if len(dev_smis) >= EXPECTED_N_PARITY:
            break
    if len(dev_smis) != EXPECTED_N_PARITY:
        raise RuntimeError(f"Expected {EXPECTED_N_PARITY} dev04 SMILES, found {len(dev_smis)}")

    smiles_sha256 = hashlib.sha256("\n".join(dev_smis).encode("utf-8")).hexdigest()
    ft = fast_chem.batch_tier1_featurize(dev_smis, include_compkey=False, n_threads=4)
    lens, idx, cnt = ft["ens4"]
    fp_packed, fp_ok = ft["fp5286"]
    feats_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feats_npz,
        lens=lens,
        idx=idx,
        cnt=cnt,
        fp_packed=fp_packed,
        fp_ok=fp_ok,
        smiles_sha256=np.array(smiles_sha256),
        source_parquet=np.array("dev04_cube/base_candidates.parquet"),
    )

    ckpt_paths = default_ens4_paths()
    source_ckpts: list[dict[str, object]] = []
    sds = []
    expected_weight_shas: list[str] = []
    for p in ckpt_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing production ens4 checkpoint: {p}")
        ck_sha = _sha256_file(p)
        ck = torch.load(p, map_location="cpu", weights_only=True)
        sub = {
            k[len("structure_encoder.") :]: v
            for k, v in ck["state_dict"].items()
            if k.startswith("structure_encoder.")
        }
        w_sha = _state_dict_sha256(sub)
        expected_weight_shas.append(w_sha)
        source_ckpts.append(
            {"name": p.name, "size_bytes": int(p.stat().st_size), "sha256": ck_sha, "weight_sha256": w_sha}
        )
        if not (skip_weights_rewrite and weights_pt.is_file()):
            sds.append({"name": p.name, "source_sha256": ck_sha, "weight_sha256": w_sha, "state_dict": sub})

    weights_pt.parent.mkdir(parents=True, exist_ok=True)
    if skip_weights_rewrite and weights_pt.is_file():
        # Verify retained weights cryptographically match the real production checkpoints!
        existing = torch.load(weights_pt, map_location="cpu", weights_only=True)
        if not isinstance(existing, list) or len(existing) != len(ckpt_paths):
            raise ValueError(f"Retained {weights_pt} has invalid length {len(existing) if isinstance(existing, list) else type(existing)}")
        for item, exp_p, exp_w_sha in zip(existing, ckpt_paths, expected_weight_shas):
            if str(item.get("name")) != exp_p.name:
                raise ValueError(f"Retained {weights_pt} checkpoint name mismatch: {item.get('name')!r} != {exp_p.name!r}")
            got_w_sha = _state_dict_sha256(item["state_dict"])
            if got_w_sha != exp_w_sha:
                raise ValueError(
                    f"Retained {weights_pt} tensor digest mismatch for {exp_p.name}: {got_w_sha} != {exp_w_sha}"
                )
    else:
        torch.save(sds, weights_pt)

    prov = {
        "schema": "tier1_gpu_bench_provenance/v1",
        "n_smiles": EXPECTED_N_PARITY,
        "source_parquet": "dev04_cube/base_candidates.parquet",
        "source_parquet_sha256": _sha256_file(base_pq),
        "smiles_sha256": smiles_sha256,
        "feats_npz_sha256": _sha256_file(feats_npz),
        "weights_pt_sha256": _sha256_file(weights_pt),
        "source_checkpoints": source_ckpts,
    }
    provenance_json.parent.mkdir(parents=True, exist_ok=True)
    provenance_json.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"PREPARED_INPUTS {json.dumps(prov, indent=2)}")


def _validate_provenance(
    feats_npz: Path,
    weights_pt: Path,
    provenance_json: Path,
) -> tuple[dict[str, object], list[str]]:
    """Fail-closed validation of required provenance sidecar and input/weight SHA-256 digests."""
    if not provenance_json.is_file():
        raise FileNotFoundError(
            f"Required provenance sidecar not found: {provenance_json}. "
            "Generate it with `bench_tier1_gpu.py --prepare-inputs`."
        )
    prov_in = json.loads(provenance_json.read_text())
    feats_sha = _sha256_file(feats_npz)
    weights_sha = _sha256_file(weights_pt)

    exp_feats_sha = _validate_sha256_hex(prov_in.get("feats_npz_sha256"), "provenance.feats_npz_sha256")
    exp_weights_sha = _validate_sha256_hex(prov_in.get("weights_pt_sha256"), "provenance.weights_pt_sha256")
    _validate_sha256_hex(prov_in.get("smiles_sha256"), "provenance.smiles_sha256")
    _validate_sha256_hex(prov_in.get("source_parquet_sha256"), "provenance.source_parquet_sha256")

    if exp_feats_sha != feats_sha:
        raise ValueError(f"feats_npz SHA-256 mismatch: {feats_sha} != {exp_feats_sha}")
    if exp_weights_sha != weights_sha:
        raise ValueError(f"weights_pt SHA-256 mismatch: {weights_sha} != {exp_weights_sha}")

    src_ckpts = prov_in.get("source_checkpoints")
    if not isinstance(src_ckpts, list) or len(src_ckpts) != len(ENS4_RANKER_FILES):
        raise ValueError(f"provenance.source_checkpoints must list all {len(ENS4_RANKER_FILES)} ens4 checkpoints")

    expected_weight_shas: list[str] = []
    for item, exp_name in zip(src_ckpts, ENS4_RANKER_FILES):
        if not isinstance(item, dict) or str(item.get("name")) != exp_name:
            raise ValueError(f"provenance checkpoint name mismatch: {item!r} vs {exp_name!r}")
        _validate_sha256_hex(item.get("sha256"), f"provenance.source_checkpoints[{exp_name}].sha256")
        w_sha = _validate_sha256_hex(item.get("weight_sha256"), f"provenance.source_checkpoints[{exp_name}].weight_sha256")
        expected_weight_shas.append(w_sha)

    provenance: dict[str, object] = {
        "feats_npz": str(feats_npz),
        "weights_pt": str(weights_pt),
        **prov_in,
    }
    return provenance, expected_weight_shas


def _load_encoders(
    weights_pt: Path,
    device: str,
    *,
    expected_weight_shas: list[str],
) -> tuple[list[FingerprintEncoder], list[str]]:
    raw_sds = torch.load(weights_pt, map_location="cpu", weights_only=True)
    if not isinstance(raw_sds, list) or len(raw_sds) != len(ENS4_RANKER_FILES):
        raise ValueError(f"Expected {len(ENS4_RANKER_FILES)} encoders in {weights_pt}, got {len(raw_sds)}")
    if len(expected_weight_shas) != len(ENS4_RANKER_FILES):
        raise ValueError("expected_weight_shas must have one SHA-256 per ens4 checkpoint")
    names = [str(item["name"]) for item in raw_sds]
    if tuple(names) != ENS4_RANKER_FILES:
        raise ValueError(f"Checkpoint identity mismatch in {weights_pt}: {names} != {list(ENS4_RANKER_FILES)}")
    out: list[FingerprintEncoder] = []
    for item, exp_w_sha in zip(raw_sds, expected_weight_shas):
        if "source_sha256" in item:
            _validate_sha256_hex(item["source_sha256"], f"{item['name']}.source_sha256")
        got_w_sha = _state_dict_sha256(item["state_dict"])
        if got_w_sha != exp_w_sha:
            raise ValueError(
                f"Tensor digest mismatch in {weights_pt} for {item['name']}: {got_w_sha} != {exp_w_sha}"
            )
        enc = FingerprintEncoder(in_dim=4096, hidden=2048, out_dim=1024)
        enc.load_state_dict(item["state_dict"], strict=True)
        enc.to(device).eval()
        out.append(enc)
    return out, names


def _run_eager_cuda_reference(
    encs_gpu: list[FingerprintEncoder],
    sp_obj: Sparse,
    fp_p: np.ndarray,
    ok_arr: np.ndarray,
    q_vecs: list[np.ndarray],
    w_add: np.ndarray,
    h1_logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference eager CUDA `ens4` (`contrastive.Ranker(device='cuda')`) + production NumPy FP64 BLAS `h1_bce`."""
    n_c = len(sp_obj)
    bs = 4096
    parts = []
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
        for k, enc in enumerate(encs_gpu):
            emb_out = np.empty((n_c, 1024), dtype=np.float32)
            for s0 in range(0, n_c, bs):
                s1 = min(s0 + bs, n_c)
                x = torch.from_numpy(sp_obj.dense(s0, s1)).to("cuda")
                emb_out[s0:s1] = enc(x).cpu().numpy()
            emb_out = emb_out.astype(np.float16).astype(np.float32)
            if not sp_obj.ok.all():
                emb_out[~sp_obj.ok] = np.nan
            sims_k = q_vecs[k] @ emb_out.T
            parts.append(weighted_mean(sims_k, w_add, capped=False))
        ens4_e = np.mean(np.stack(parts, axis=0), axis=0)

    # Production SubformulaRankerScorer uses NumPy FP64 BLAS regardless of device
    h1_e = np.full(n_c, np.nan, dtype=np.float64)
    ok_idx = np.flatnonzero(ok_arr)
    if len(ok_idx):
        y = unpack_bits_5286(fp_p[ok_idx]).astype(np.float64)
        h1_e[ok_idx] = y @ h1_logits
    return ens4_e, h1_e


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tier-1 NVIDIA L4 GPU parity & throughput benchmark")
    ap.add_argument("--dry-run", action="store_true", help="Validate imports, guards, and small CPU path without CUDA")
    ap.add_argument("--prepare-inputs", action="store_true", help="Prepare 5k dev04 features, weights, and provenance JSON")
    ap.add_argument("--skip-weights-rewrite", action="store_true", help="Keep existing weights .pt when preparing provenance")
    ap.add_argument("--feats-npz", type=Path, default=Path("/content/perf_tier1/dev04_5k_tier1_feats.npz"))
    ap.add_argument("--weights-pt", type=Path, default=Path("/content/shared_models/ens4_struct_encoders.pt"))
    ap.add_argument("--provenance-json", type=Path, default=Path("/content/perf_tier1/tier1_gpu_provenance.json"))
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parent / "benchmark_tier1_gpu_l4.json",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.prepare_inputs:
        _prepare_inputs(
            args.feats_npz,
            args.weights_pt,
            args.provenance_json,
            skip_weights_rewrite=args.skip_weights_rewrite,
        )
        return

    if args.dry_run:
        torch.manual_seed(0)
        encs = [FingerprintEncoder(in_dim=4096, hidden=64, out_dim=32).eval() for _ in range(4)]
        scorer = Tier1FastScorer(structure_encoders=encs, device="cpu", bit_exact=False, struct_batch_size=32)
        rng = np.random.default_rng(0)
        q_vecs = [rng.standard_normal((2, 32)).astype(np.float32) for _ in range(4)]
        h1_logits = rng.standard_normal(5286).astype(np.float64)
        res = scorer.score_smiles(["CCO", "c1ccccc1O", "CC(=O)OC"], q_vecs, h1_logits, top_k=2)
        assert len(res["ens4"]) == 3 and len(res["h1_bce"]) == 3
        print(
            "DRY_RUN_OK",
            json.dumps(
                {
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", "unset"),
                    "fast_chem_tier1_native": bool(fast_chem.has_tier1_native()),
                }
            ),
        )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bench_tier1_gpu.py (pass --dry-run for CPU validation).")

    ws = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "").strip()
    if ws not in (":4096:8", ":16:8"):
        raise RuntimeError(f"Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching bench_tier1_gpu.py (got {ws!r})")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[L4 Bench] GPU={gpu_name}, torch={torch.__version__}, CUBLAS_WORKSPACE_CONFIG={ws}")

    # Fail-closed cryptographic verification of provenance sidecar, inputs, and tensor digests
    provenance, expected_weight_shas = _validate_provenance(args.feats_npz, args.weights_pt, args.provenance_json)
    encs_gpu, ckpt_names = _load_encoders(args.weights_pt, "cuda", expected_weight_shas=expected_weight_shas)
    encs_cpu, _ = _load_encoders(args.weights_pt, "cpu", expected_weight_shas=expected_weight_shas)
    provenance["checkpoint_names"] = ckpt_names

    d = np.load(args.feats_npz)
    lens, idx, cnt = d["lens"], d["idx"], d["cnt"]
    fp_packed, fp_ok = d["fp_packed"], d["fp_ok"]
    n_5k = int(len(lens))
    if n_5k != EXPECTED_N_PARITY:
        raise ValueError(f"Expected exactly {EXPECTED_N_PARITY} parity rows in {args.feats_npz}, got {n_5k}")
    if "smiles_sha256" in d:
        provenance["smiles_sha256"] = str(d["smiles_sha256"].item())
    sp_5k = Sparse(lens, idx, cnt)

    rng = np.random.default_rng(2026)
    q_vecs = []
    for _ in range(4):
        v = rng.standard_normal((3, 1024)).astype(np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        q_vecs.append(v)
    w_add = np.array([1.0, 0.4, 0.2], dtype=np.float32)
    h1_logits = rng.standard_normal(5286).astype(np.float64)

    # 1. CPU FP32/FP64 strict reference on 5,000 real dev04 molecules
    scorer_cpu_exact = Tier1FastScorer(structure_encoders=encs_cpu, device="cpu", bit_exact=True)
    ens4_cpu_ref = scorer_cpu_exact.score_ens4_from_sparse(lens, idx, cnt, q_vecs, adduct_weights=w_add)
    h1_cpu_ref = scorer_cpu_exact.score_h1_from_packed(fp_packed, fp_ok, h1_logits)
    u200_cpu = set(select_union_75_25(ens4_cpu_ref, h1_cpu_ref, top_k=200)["selected"].tolist())

    # 2. Strict bit_exact=True CUDA parity vs eager CUDA ens4 & production NumPy FP64 BLAS H1
    scorer_cuda_exact = Tier1FastScorer(structure_encoders=encs_gpu, device="cuda", bit_exact=True)
    ens4_eager_ref, h1_prod_ref = _run_eager_cuda_reference(
        encs_gpu, sp_5k, fp_packed, fp_ok, q_vecs, w_add, h1_logits
    )
    ens4_exact = scorer_cuda_exact.score_ens4_from_sparse(lens, idx, cnt, q_vecs, adduct_weights=w_add)
    h1_exact = scorer_cuda_exact.score_h1_from_packed(fp_packed, fp_ok, h1_logits)

    exact_ens4_diff = float(np.max(np.abs(ens4_exact - ens4_eager_ref)))
    exact_h1_diff = float(np.max(np.abs(h1_exact - h1_prod_ref)))
    exact_h1_vs_cpu = float(np.max(np.abs(h1_exact - h1_cpu_ref)))
    assert exact_ens4_diff == 0.0 and np.array_equal(ens4_exact, ens4_eager_ref)
    assert exact_h1_diff == 0.0 and np.array_equal(h1_exact, h1_prod_ref)
    assert exact_h1_vs_cpu == 0.0 and np.array_equal(h1_exact, h1_cpu_ref)

    parity_modes: dict[str, dict[str, object]] = {
        "strict_exact_fp32": {
            "ens4_vs_eager_cuda_max_abs_diff": exact_ens4_diff,
            "ens4_vs_eager_cuda_array_equal": True,
            "h1_vs_prod_blas_max_abs_diff": exact_h1_diff,
            "h1_vs_prod_blas_array_equal": True,
            "ens4_vs_cpu_max_abs_diff": float(np.max(np.abs(ens4_exact - ens4_cpu_ref))),
            "h1_vs_cpu_max_abs_diff": exact_h1_vs_cpu,
            "union_top200_overlap": len(
                u200_cpu & set(select_union_75_25(ens4_exact, h1_exact, top_k=200)["selected"].tolist())
            ),
        }
    }

    # 3. Fast CUDA modes (fp16, tf32, bf16, fp32) parity against CPU reference on 5,000 real dev04 molecules
    torch.use_deterministic_algorithms(False)
    fast_scorers: dict[str, Tier1FastScorer] = {}
    for prec in ("fp16", "tf32", "bf16", "fp32"):
        sc = Tier1FastScorer(
            structure_encoders=encs_gpu,
            device="cuda",
            bit_exact=False,
            cuda_precision=prec,
            struct_batch_size=4096,
        )
        fast_scorers[prec] = sc
        e_p = sc.score_ens4_from_sparse(lens, idx, cnt, q_vecs, adduct_weights=w_add)
        h_p = sc.score_h1_from_packed(fp_packed, fp_ok, h1_logits)
        e_diff = float(np.max(np.abs(e_p - ens4_cpu_ref)))
        h_diff = float(np.max(np.abs(h_p - h1_cpu_ref)))
        u_ov = len(u200_cpu & set(select_union_75_25(e_p, h_p, top_k=200)["selected"].tolist()))
        parity_modes[f"fast_{prec}"] = {
            "ens4_vs_cpu_max_abs_diff": e_diff,
            "h1_vs_cpu_max_abs_diff": h_diff,
            "within_1e3": bool(e_diff <= 1e-3 and h_diff <= 1e-3),
            "union_top200_overlap": u_ov,
        }
        print(
            f"[L4 Parity 5k dev04 | fast_{prec}] ens4_diff={e_diff:.3e}, h1_diff={h_diff:.3e}, "
            f"within_1e3={e_diff <= 1e-3 and h_diff <= 1e-3}, top200_overlap={u_ov}/200"
        )

    assert parity_modes["fast_fp16"]["within_1e3"], "fast_fp16 exceeded 1e-3 tolerance!"
    assert parity_modes["fast_tf32"]["within_1e3"], "fast_tf32 exceeded 1e-3 tolerance!"

    # 4. Throughput benchmark on NVIDIA L4 (exact 10,000 and 100,000 candidates)
    throughput: dict[str, object] = {}
    for n_cand in (10_000, 100_000):
        if n_cand % n_5k != 0:
            raise ValueError(f"n_cand ({n_cand}) must be an exact multiple of n_5k ({n_5k})")
        rep = n_cand // n_5k
        lens_n = np.tile(lens, rep)
        idx_n = np.tile(idx, rep)
        cnt_n = np.tile(cnt, rep)
        fp_n = np.tile(fp_packed, (rep, 1))
        ok_n = np.tile(fp_ok, rep)
        assert len(lens_n) == n_cand and len(fp_n) == n_cand
        sp_n = Sparse(lens_n, idx_n, cnt_n)

        # Warmup
        _ = fast_scorers["fp16"].score_ens4_from_sparse(
            lens[:64], idx[: int(lens[:64].sum())], cnt[: int(lens[:64].sum())], q_vecs, adduct_weights=w_add
        )
        _ = fast_scorers["fp16"].score_h1_from_packed(fp_packed[:64], fp_ok[:64], h1_logits)
        torch.cuda.synchronize()

        # Eager CUDA FP32 + production NumPy FP64 BLAS H1 baseline
        t0 = time.perf_counter()
        _e_ea, _h_ea = _run_eager_cuda_reference(encs_gpu, sp_n, fp_n, ok_n, q_vecs, w_add, h1_logits)
        torch.cuda.synchronize()
        t_eager = time.perf_counter() - t0

        bucket: dict[str, object] = {
            "eager_cuda_fp32_combined": _metrics(n_cand, t_eager),
        }

        for prec in ("fp16", "tf32", "bf16", "fp32"):
            sc = fast_scorers[prec]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e_fa = sc.score_ens4_from_sparse(lens_n, idx_n, cnt_n, q_vecs, adduct_weights=w_add)
            torch.cuda.synchronize()
            t_ens4 = time.perf_counter() - t0

            t0 = time.perf_counter()
            h_fa = sc.score_h1_from_packed(fp_n, ok_n, h1_logits)
            torch.cuda.synchronize()
            t_h1 = time.perf_counter() - t0

            t0 = time.perf_counter()
            _u = select_union_75_25(e_fa, h_fa, top_k=200)
            t_union = time.perf_counter() - t0

            t_comb = t_ens4 + t_h1 + t_union
            bucket[f"fast_{prec}"] = {
                "ens4": _metrics(n_cand, t_ens4),
                "h1_bce_gpu_fp32": _metrics(n_cand, t_h1),
                "union_75_25_top200": _metrics(n_cand, t_union),
                "combined": _metrics(n_cand, t_comb),
                "speedup_vs_eager_cuda": round(t_eager / max(t_comb, 1e-9), 2),
            }
            print(
                f"[L4 {n_cand:,} | fast_{prec}] ens4={bucket[f'fast_{prec}']['ens4']['mols_per_sec']:,.0f}/s | "
                f"H1={bucket[f'fast_{prec}']['h1_bce_gpu_fp32']['mols_per_sec']:,.0f}/s | "
                f"Combined={bucket[f'fast_{prec}']['combined']['mols_per_sec']:,.0f}/s "
                f"({bucket[f'fast_{prec}']['speedup_vs_eager_cuda']}x vs eager)"
            )

        throughput[f"n_{n_cand}"] = bucket

    report = {
        "script": "pipeline/results/w16_perf_tier1_cpp/bench_tier1_gpu.py",
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cublas_workspace_config": ws,
        "n_parity_dev04": n_5k,
        "provenance": provenance,
        "parity_5000_dev04": parity_modes,
        "throughput": throughput,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {args.out_json}")

    del fast_scorers, scorer_cuda_exact, scorer_cpu_exact, encs_gpu, encs_cpu
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
