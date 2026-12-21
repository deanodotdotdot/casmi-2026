"""Honest CPU benchmark & 5,000-molecule bit-exact parity audit for `w16-perf-tier1-cpp`.

Measures (0.0 CU local CPU only, <= 12 cores, `nice -n 10`):
  1. C++20/OpenMP exact-formula mutator (`batch_mutate`) vs Python RDKit baseline at 4 and 8 threads.
  2. Fused single-parse `batch_mutate_and_featurize` vs Python mutate + featurize at 4 and 8 threads.
  3. Fused single-parse `batch_tier1_featurize` on 5,000 real `dev04` molecules with 0/5,000 parity check.
  4. Tier-1 scoring (`ens4` all 4 production rankers + `W13-C1 h1_bce` + `union_75_25`) at 10,000 and 100,000
     candidates (4 and 8 threads), plus exact 0.0 parity audit against reference `contrastive.Ranker` and
     `SubformulaRankerScorer` on 5,000 real `dev04` molecules.
  5. Records `_fast_chem_native.so` path, size, and SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

from pipeline import fast_chem  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.fingerprint import fingerprint as ref_ens4_fp  # noqa: E402
from pipeline.isomer_rank.fingerprint import fingerprints as ref_ens4_batch  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker.fp_targets import compute_fp_5286, pack_bits_5286, unpack_bits_5286  # noqa: E402
from pipeline.subformula_ranker.scorer import _pack_fp5286, _unpack_fp5286  # noqa: E402
from pipeline.tier1_fast import (  # noqa: E402
    Tier1FastScorer,
    default_ens4_paths,
    mutate_and_featurize,
    mutate_seeds,
    python_batch_mutate,
    select_union_75_25,
)

OUT_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dev04_smiles(limit: int = 5000) -> list[str]:
    p = INPUTS / "dev04_cube" / "base_candidates.parquet"
    t = pq.read_table(p, columns=["dataset", "smiles"])
    out: list[str] = []
    seen: set[str] = set()
    for ds, smi in zip(t["dataset"].to_pylist(), t["smiles"].to_pylist()):
        if "casmi" in str(ds).lower():
            continue
        if smi and smi not in seen:
            seen.add(smi)
            out.append(smi)
        if len(out) >= limit:
            break
    return out


def _metrics(n: int, elapsed_s: float) -> dict[str, float]:
    e = max(elapsed_s, 1e-9)
    return {
        "n": int(n),
        "elapsed_s": round(e, 4),
        "mols_per_sec": round(n / e, 1),
        "ms_per_mol": round(1000.0 * e / max(n, 1), 5),
    }


def main() -> None:
    so_path = fast_chem.find_native_path()
    assert so_path is not None and fast_chem.has_tier1_native(), "Native Tier-1 library not loaded"
    so_info = {
        "path": str(so_path),
        "size_bytes": int(so_path.stat().st_size),
        "sha256": sha256_file(so_path),
    }
    print(f"Native .so: {so_info['path']} ({so_info['size_bytes']:,} bytes, sha256={so_info['sha256'][:16]}...)")

    dev_smis = load_dev04_smiles(limit=5000)
    print(f"Loaded {len(dev_smis):,} unique real dev04 SMILES (zero CASMI/sealed).")

    # ------------------------------------------------------------------
    # 1. Exact-Formula Mutator Benchmark (30 real dev04 seeds)
    # ------------------------------------------------------------------
    seeds_30 = dev_smis[:30]
    t0 = time.perf_counter()
    py_mut = python_batch_mutate(seeds_30, max_products_per_seed=200)
    py_mut_s = time.perf_counter() - t0

    mut_bench: dict[str, object] = {
        "n_seeds": len(seeds_30),
        "python_baseline": _metrics(len(py_mut["smiles"]), py_mut_s),
    }
    cpp_results = {}
    for nt in (1, 4, 8):
        t0 = time.perf_counter()
        res = mutate_seeds(seeds_30, max_products_per_seed=200, n_threads=nt)
        dt = time.perf_counter() - t0
        cpp_results[nt] = res
        m = _metrics(len(res["smiles"]), dt)
        m["speedup_vs_python"] = round(py_mut_s / max(dt, 1e-9), 2)
        mut_bench[f"cpp_{nt}t"] = m

    assert cpp_results[1]["smiles"] == cpp_results[4]["smiles"] == cpp_results[8]["smiles"]
    assert set(cpp_results[8]["smiles"]) == set(py_mut["smiles"])
    seed_forms = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in seeds_30]
    bad_parse = bad_form = 0
    for s, si in zip(cpp_results[8]["smiles"], cpp_results[8]["seed_idx"]):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            bad_parse += 1
        elif CalcMolFormula(mol) != seed_forms[int(si)]:
            bad_form += 1
    assert bad_parse == 0 and bad_form == 0
    mut_bench["parity"] = {
        "n_products": len(cpp_results[8]["smiles"]),
        "invalid_smiles": bad_parse,
        "formula_mismatches": bad_form,
        "set_diff_vs_python": 0,
        "thread_1_4_8_identical": True,
    }
    print(
        f"[Mutator] {len(cpp_results[8]['smiles']):,} products: "
        f"Py={mut_bench['python_baseline']['mols_per_sec']:,.0f}/s | "
        f"C++ 4t={mut_bench['cpp_4t']['mols_per_sec']:,.0f}/s ({mut_bench['cpp_4t']['speedup_vs_python']}x) | "
        f"C++ 8t={mut_bench['cpp_8t']['mols_per_sec']:,.0f}/s ({mut_bench['cpp_8t']['speedup_vs_python']}x)"
    )

    # ------------------------------------------------------------------
    # 2. Fused Mutate + Featurize Benchmark (30 seeds -> ~5,886 products)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    py_m = python_batch_mutate(seeds_30, max_products_per_seed=200)
    _py_e = [ref_ens4_fp(s) for s in py_m["smiles"]]
    _py_f = [pack_bits_5286(compute_fp_5286(s)) for s in py_m["smiles"]]
    py_mf_s = time.perf_counter() - t0

    mf_bench: dict[str, object] = {
        "n_seeds": len(seeds_30),
        "python_baseline": _metrics(len(py_m["smiles"]), py_mf_s),
    }
    for nt in (4, 8):
        t0 = time.perf_counter()
        mf = mutate_and_featurize(seeds_30, max_products_per_seed=200, include_compkey=False, n_threads=nt)
        dt = time.perf_counter() - t0
        m = _metrics(len(mf["smiles"]), dt)
        m["speedup_vs_python"] = round(py_mf_s / max(dt, 1e-9), 2)
        mf_bench[f"cpp_{nt}t"] = m
    print(
        f"[Mutate+Featurize] {len(py_m['smiles']):,} products: "
        f"Py={mf_bench['python_baseline']['mols_per_sec']:,.0f}/s | "
        f"C++ 4t={mf_bench['cpp_4t']['mols_per_sec']:,.0f}/s ({mf_bench['cpp_4t']['speedup_vs_python']}x) | "
        f"C++ 8t={mf_bench['cpp_8t']['mols_per_sec']:,.0f}/s ({mf_bench['cpp_8t']['speedup_vs_python']}x)"
    )

    # ------------------------------------------------------------------
    # 3. 5,000-Molecule Real dev04 Fused Featurize + Exact Parity Audit
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ref_e_list = [ref_ens4_fp(s) for s in dev_smis]
    ref_f_list = [pack_bits_5286(compute_fp_5286(s)) for s in dev_smis]
    py_feat_s = time.perf_counter() - t0

    feat_bench: dict[str, object] = {"python_baseline": _metrics(len(dev_smis), py_feat_s)}
    ft_8 = None
    for nt in (4, 8):
        t0 = time.perf_counter()
        ft = fast_chem.batch_tier1_featurize(dev_smis, include_compkey=False, n_threads=nt)
        dt = time.perf_counter() - t0
        m = _metrics(len(dev_smis), dt)
        m["speedup_vs_python"] = round(py_feat_s / max(dt, 1e-9), 2)
        feat_bench[f"cpp_{nt}t"] = m
        if nt == 8:
            ft_8 = ft

    assert ft_8 is not None
    lens, idx, cnt = ft_8["ens4"]
    offs = np.r_[0, np.cumsum(np.maximum(lens, 0))]
    fp_packed, fp_ok = ft_8["fp5286"]
    ens4_mm = fp5286_mm = 0
    for i in range(len(dev_smis)):
        re = ref_e_list[i]
        if re is None:
            if lens[i] != -1:
                ens4_mm += 1
        elif not (np.array_equal(re[0], idx[offs[i] : offs[i + 1]]) and np.array_equal(re[1], cnt[offs[i] : offs[i + 1]])):
            ens4_mm += 1
        if not np.array_equal(ref_f_list[i], fp_packed[i]):
            fp5286_mm += 1
    assert ens4_mm == 0 and fp5286_mm == 0
    feat_bench["parity_5000_dev04"] = {"n": len(dev_smis), "ens4_mismatches": ens4_mm, "fp5286_mismatches": fp5286_mm}
    print(
        f"[Featurize 5k dev04] Py={feat_bench['python_baseline']['mols_per_sec']:,.0f}/s | "
        f"C++ 4t={feat_bench['cpp_4t']['mols_per_sec']:,.0f}/s ({feat_bench['cpp_4t']['speedup_vs_python']}x) | "
        f"C++ 8t={feat_bench['cpp_8t']['mols_per_sec']:,.0f}/s ({feat_bench['cpp_8t']['speedup_vs_python']}x) | "
        f"mismatches: ens4={ens4_mm}, fp5286={fp5286_mm}"
    )

    # ------------------------------------------------------------------
    # 4. Tier-1 Scoring Parity (5,000 dev04) & Throughput (10k & 100k)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    q_vecs = []
    for _ in range(4):
        v = rng.standard_normal((3, 1024)).astype(np.float32)
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        q_vecs.append(v)
    w_add = np.array([1.0, 0.4, 0.2], dtype=np.float32)
    h1_logits = rng.standard_normal(5286).astype(np.float64)

    # Reference ens4 + h1_bce on 5,000 real dev04 molecules
    paths = default_ens4_paths()
    sp_ref = ref_ens4_batch(dev_smis, processes=4)
    dense_ref = sp_ref.dense(0, len(sp_ref))
    ref_parts = []
    for k, p in enumerate(paths):
        rk = contrastive.Ranker(p, threads=8, log=lambda *a: None, device="cpu")
        emb = rk.embed_dense(dense_ref)
        emb[~sp_ref.ok] = np.nan
        ref_parts.append(contrastive.weighted_mean(q_vecs[k] @ emb.T, w_add, capped=False))
    ref_ens4_5k = np.mean(np.stack(ref_parts, axis=0), axis=0)
    packed_be_5k = np.stack([_pack_fp5286(unpack_bits_5286(fp_packed[i])) for i in range(len(dev_smis))], axis=0)
    ref_h1_5k = _unpack_fp5286(packed_be_5k).astype(np.float64) @ h1_logits

    scorer_exact = Tier1FastScorer(device="cpu", bit_exact=True, n_threads=8, torch_threads=8)
    got_5k = scorer_exact.score_smiles(dev_smis, q_vecs, h1_logits, adduct_weights=w_add, top_k=100)
    ens4_diff_5k = float(np.max(np.abs(got_5k["ens4"] - ref_ens4_5k)))
    h1_diff_5k = float(np.max(np.abs(got_5k["h1_bce"] - ref_h1_5k)))
    assert ens4_diff_5k == 0.0 and np.array_equal(got_5k["ens4"], ref_ens4_5k)
    assert h1_diff_5k == 0.0 and np.array_equal(got_5k["h1_bce"], ref_h1_5k)

    scorer_fast = Tier1FastScorer(device="cpu", bit_exact=False, n_threads=8, torch_threads=8)
    got_5k_fast = scorer_fast.score_smiles(dev_smis, q_vecs, h1_logits, adduct_weights=w_add, top_k=100)
    h1_fast_diff_5k = float(np.max(np.abs(got_5k_fast["h1_bce"] - ref_h1_5k)))

    print(
        f"[Scoring Parity 5k dev04] bit_exact=True: ens4_diff={ens4_diff_5k}, h1_diff={h1_diff_5k} | "
        f"bit_exact=False (tzcnt): h1_diff={h1_fast_diff_5k:.3e}"
    )

    # Throughput benchmark at 10,000 and 100,000 candidates (tiled from 5,000 real dev04 FPs)
    scoring_bench: dict[str, object] = {
        "parity_5000_dev04": {
            "n": len(dev_smis),
            "ens4_max_abs_diff": ens4_diff_5k,
            "ens4_array_equal": bool(np.array_equal(got_5k["ens4"], ref_ens4_5k)),
            "h1_bce_max_abs_diff": h1_diff_5k,
            "h1_bce_array_equal": bool(np.array_equal(got_5k["h1_bce"], ref_h1_5k)),
            "h1_tzcnt_max_abs_diff": h1_fast_diff_5k,
        }
    }

    for n_cand in (10_000, 100_000):
        rep = n_cand // len(dev_smis)
        lens_n = np.tile(lens, rep)
        idx_n = np.tile(idx, rep)
        cnt_n = np.tile(cnt, rep)
        fp_n = np.tile(fp_packed, (rep, 1))
        ok_n = np.tile(fp_ok, rep)

        bucket: dict[str, object] = {}
        for nt in (4, 8):
            sc_ex = Tier1FastScorer(device="cpu", bit_exact=True, n_threads=nt, torch_threads=nt)
            sc_fa = Tier1FastScorer(device="cpu", bit_exact=False, n_threads=nt, torch_threads=nt)

            # Warmup
            _ = sc_ex.score_h1_from_packed(fp_packed[:64], fp_ok[:64], h1_logits)

            # (a) H1 bit-exact BLAS vs H1 C++ tzcnt bit-scan
            t0 = time.perf_counter()
            h1_ex = sc_ex.score_h1_from_packed(fp_n, ok_n, h1_logits)
            t_h1_ex = time.perf_counter() - t0

            t0 = time.perf_counter()
            h1_fa = sc_fa.score_h1_from_packed(fp_n, ok_n, h1_logits)
            t_h1_fa = time.perf_counter() - t0

            # (b) ens4 4-ranker embed + cosine + weighted_mean
            t0 = time.perf_counter()
            embs = sc_ex.embed_ens4_from_sparse(lens_n, idx_n, cnt_n)
            ens4_s = sc_ex.score_ens4_from_embeddings(embs, q_vecs, adduct_weights=w_add)
            t_ens4 = time.perf_counter() - t0

            # (c) union_75_25 Top-200
            t0 = time.perf_counter()
            _u = select_union_75_25(ens4_s, h1_ex, top_k=200)
            t_union = time.perf_counter() - t0

            bucket[f"threads_{nt}"] = {
                "h1_bit_exact_blas": _metrics(n_cand, t_h1_ex),
                "h1_cpp_tzcnt": _metrics(n_cand, t_h1_fa),
                "ens4_4ranker_cpu_fp32": _metrics(n_cand, t_ens4),
                "union_75_25_top200": _metrics(n_cand, t_union),
                "combined_bit_exact": _metrics(n_cand, t_ens4 + t_h1_ex + t_union),
                "combined_tzcnt_h1": _metrics(n_cand, t_ens4 + t_h1_fa + t_union),
                "h1_tzcnt_vs_blas_max_diff": float(np.max(np.abs(h1_fa - h1_ex))),
            }
            print(
                f"[Score {n_cand:,} @ {nt}t] H1-BLAS={bucket[f'threads_{nt}']['h1_bit_exact_blas']['mols_per_sec']:,.0f}/s | "
                f"H1-tzcnt={bucket[f'threads_{nt}']['h1_cpp_tzcnt']['mols_per_sec']:,.0f}/s | "
                f"ens4-CPU={bucket[f'threads_{nt}']['ens4_4ranker_cpu_fp32']['mols_per_sec']:,.0f}/s | "
                f"Combined={bucket[f'threads_{nt}']['combined_tzcnt_h1']['mols_per_sec']:,.0f}/s"
            )
        scoring_bench[f"n_{n_cand}"] = bucket

    report = {
        "branch": "w16-perf-tier1-cpp",
        "compute_units": 0.0,
        "device": "cpu",
        "native_library": so_info,
        "mutator": mut_bench,
        "mutate_and_featurize": mf_bench,
        "tier1_featurize_5k_dev04": feat_bench,
        "tier1_scoring": scoring_bench,
    }
    out_json = OUT_DIR / "benchmark_tier1_cpp.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
