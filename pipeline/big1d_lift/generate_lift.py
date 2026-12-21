"""Pure-neural batched diverse sampling CLI for Big 1D v3 `best_val_lift` (zero RDKit on GPU).

Writes raw SMILES spellings, draw maps, and logp/logq/ntok atomically per chunk to `<out>/chunks/c<i>_raw.parquet`
and `<out>/timing.json`. RDKit canonicalization, competition_key merging, paired scoring, and Round-0 seed export
run locally in `score_lift.py`, keeping Colab GPU time 100% pure neural sampling.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.big1d_lift import common as C  # noqa: E402
from pipeline.big1d_lift import features as FT  # noqa: E402
from pipeline.big1d_lift import model as M  # noqa: E402
from pipeline.big1d_lift import sampler as S  # noqa: E402
from pipeline.big1d_lift import tokenizer as T  # noqa: E402

SCHEMA = "w16_o6_big1d_lift_generate_raw/v1"
CHUNK_MARGIN = 1.25


def ordered_queries(rows_by_q: dict[int, list], order_seed: int, priority: list[int] | None = None) -> list[int]:
    qids = sorted(rows_by_q)
    qids = [int(x) for x in np.random.default_rng(order_seed).permutation(qids)]
    if not priority:
        return qids
    known = set(qids)
    first: list[int] = []
    seen: set[int] = set()
    for q in priority:
        q = int(q)
        if q in known and q not in seen:
            first.append(q)
            seen.add(q)
    return first + [q for q in qids if q not in seen]


def resolve_stages(spec: list[dict[str, Any]], qids: list[int], priority: list[int] | None) -> list[dict[str, Any]]:
    if not isinstance(spec, list) or not spec:
        raise ValueError("stages must be a non-empty list")
    out, names = [], set()
    prio = {int(q) for q in (priority or [])}
    for st in spec:
        name, arms, qs = st.get("name"), st.get("arms"), st.get("queries", "all")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"stage names must be unique non-empty strings: {name!r}")
        if not isinstance(arms, list) or not arms or len(set(arms)) != len(arms):
            raise ValueError(f"stage {name!r}: arms must be a non-empty list without duplicates")
        for a in arms:
            S.parse_arm(a)
        if qs == "all":
            ids = list(qids)
        elif qs == "priority":
            ids = [q for q in qids if q in prio]
        elif qs == "rest":
            ids = [q for q in qids if q not in prio]
        elif isinstance(qs, list):
            want = {int(q) for q in qs}
            ids = [q for q in qids if q in want]
        else:
            raise ValueError(f"stage {name!r}: queries must be 'all', 'priority', 'rest', or a list of ids")
        clash = sorted({a for prev in out for a in arms if a in prev["arms"] and set(ids) & set(prev["query_ids"])})
        if clash:
            raise ValueError(f"stage {name!r} repeats (query, arm) pairs of an earlier stage: arms {clash}")
        names.add(name)
        out.append({"name": name, "arms": list(arms), "queries": qs if isinstance(qs, str) else "list", "query_ids": ids})
    return out


def next_chunk_fits(elapsed: float, chunk_seconds: list[float], budget: float, margin: float = CHUNK_MARGIN) -> bool:
    if not budget:
        return True
    return elapsed + margin * (max(chunk_seconds) if chunk_seconds else 0.0) <= budget


def _replace_atomic(path: Path, write_fn) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write_fn(tmp)
    os.replace(tmp, path)


def pack_info(eval_pack: Path) -> dict[str, Any]:
    man_p = Path(eval_pack) / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8")) if man_p.is_file() else {}
    return {
        "eval_pack": str(eval_pack),
        "eval_pack_formula_order": man.get("formula_order", "legacy"),
        "eval_pack_rows_sha256": C.sha256_file(Path(eval_pack) / "rows.parquet"),
        "eval_pack_contains_answers": bool(man.get("contains_answers", False)),
    }


def payloads_to_raw_frame(payloads: list[dict[str, Any]], n: int) -> pd.DataFrame:
    rows = []
    for p in payloads:
        qid, formula, arm = p["key"]
        ds = np.asarray(p["draw_spell"], np.int32)
        rows.append(
            {
                "query_id": int(qid),
                "formula": str(formula),
                "arm": str(arm),
                "n_draws": int(n),
                "n_dead": int((ds < 0).sum()),
                "n_spellings": int(len(p["spellings"])),
                "spellings": list(p["spellings"]),
                "draw_spell": ds.tolist(),
                "spell_logp": np.asarray(p["logp"], np.float32).tolist(),
                "spell_logq": np.asarray(p["logq"], np.float32).tolist(),
                "spell_ntok": np.asarray(p["ntok"], np.int16).tolist(),
            }
        )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.time()
    guard = C.RemoteReadGuard()
    ckpt_p = guard.check(args.ckpt)
    pack_p = guard.check(args.eval_pack)
    if args.priority_file:
        guard.check(args.priority_file)
    if args.stages:
        guard.check(args.stages)

    pinfo = pack_info(pack_p)
    if pinfo["eval_pack_contains_answers"]:
        raise PermissionError("Refusing to sample an eval pack that contains answers")

    dev = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    )
    if dev.type == "cpu" and args.torch_threads:
        torch.set_num_threads(min(int(args.torch_threads), C.MAX_CPU_WORKERS))

    model, vocab, ck = M.load_checkpoint(ckpt_p, device=dev)
    multiview = bool(model.cfg.use_multiview)
    views = "all" if multiview else "best"
    pack = FT.EvalPack(pack_p)
    rows_by_q: dict[int, list] = {}
    for r in pack.rows.itertuples(index=False):
        rows_by_q.setdefault(int(r.query_id), []).append(r)

    priority = json.loads(Path(args.priority_file).read_text(encoding="utf-8")) if args.priority_file else None
    if priority is not None and not (isinstance(priority, list) and all(isinstance(x, int) for x in priority)):
        raise ValueError("--priority-file must hold a JSON list of integer query ids")

    qids = ordered_queries(rows_by_q, args.order_seed, priority)
    if args.query_ids:
        want = [int(x) for x in args.query_ids.split(",") if x.strip()]
        qids = [q for q in want if q in rows_by_q]
    if args.limit:
        qids = qids[: int(args.limit)]

    stages_spec = (
        json.loads(Path(args.stages).read_text(encoding="utf-8"))
        if args.stages
        else [{"name": "main", "arms": [a for a in args.arms.split(",") if a], "queries": "all"}]
    )
    stages = resolve_stages(stages_spec, qids, priority)
    arm_names: list[str] = []
    for st in stages:
        arm_names += [a for a in st["arms"] if a not in arm_names]
    arms = {a: S.parse_arm(a) for a in arm_names}
    work = [(st["name"], q, st["arms"]) for st in stages for q in st["query_ids"]]

    amp_dtype = (
        None
        if dev.type != "cuda"
        else (torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16)
    )
    out = Path(args.out)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    cs = M.constraint_tensors(vocab, dev)

    state: dict[str, Any] = {
        "chunks": [],
        "query_ids": [],
        "query_arms": {},
        "stage_query_ids": {st["name"]: [] for st in stages},
        "n_rows": 0,
        "n_draws": {a: 0 for a in arm_names},
        "n_dead": {a: 0 for a in arm_names},
        "n_spellings": {a: 0 for a in arm_names},
        "nonfinite_logp": 0,
    }
    arm_seconds = {a: 0.0 for a in arm_names}
    encode_seconds = {"normal": 0.0, "blind": 0.0}
    chunk_seconds: list[float] = []
    stopped_early = False
    peak_mem = 0
    ckpt_sha = C.sha256_file(ckpt_p)

    def timing(complete: bool) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "complete": complete,
            "rdkit_on_gpu": False,
            "n_queries": len(state["query_ids"]),
            "query_ids": list(state["query_ids"]),
            "query_arms": {str(k): v for k, v in state["query_arms"].items()},
            "stage_query_ids": {k: list(v) for k, v in state["stage_query_ids"].items()},
            "chunks": list(state["chunks"]),
            "n_queries_planned": len(qids),
            "n_work_items_planned": len(work),
            "stopped_early": stopped_early,
            "arms": arm_names,
            "stages": [{k: v for k, v in st.items() if k != "query_ids"} | {"n_queries": len(st["query_ids"])} for st in stages],
            "n": int(args.n),
            "formulas": int(args.formulas),
            "max_len": int(args.max_len),
            "rows_per_group": int(args.rows_per_group),
            "queries_per_chunk": int(args.queries_per_chunk),
            "seed": int(args.seed),
            "order_seed": int(args.order_seed),
            "priority_file": str(args.priority_file or ""),
            "n_priority": len(priority or []),
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "amp": str(amp_dtype),
            "views": views,
            "multiview": multiview,
            "n_params": sum(p.numel() for p in model.parameters()),
            "ckpt": str(ckpt_p),
            "ckpt_sha256": ckpt_sha,
            "ckpt_step": int(ck["step"]),
            **pinfo,
            "arm_seconds": {a: round(v, 2) for a, v in arm_seconds.items()},
            "encode_seconds": {k: round(v, 2) for k, v in encode_seconds.items()},
            "chunk_seconds": [round(x, 2) for x in chunk_seconds],
            "peak_cuda_mem_gb": round(peak_mem / 1024**3, 2),
            "time_budget_s": float(args.time_budget_s),
            "n_rows": state["n_rows"],
            "n_draws": state["n_draws"],
            "n_dead": state["n_dead"],
            "n_spellings": state["n_spellings"],
            "nonfinite_logp": state["nonfinite_logp"],
            "read_guard": guard.summary(),
            "casmi_files_read": guard.casmi_files_read,
            "seconds": round(time.time() - t_all, 2),
        }

    chunk = max(1, int(args.queries_per_chunk))
    for ci, c0 in enumerate(range(0, len(work), chunk)):
        if not next_chunk_fits(time.time() - t_all, chunk_seconds, float(args.time_budget_s)):
            stopped_early = True
            print(f"time budget: stopping after {len(state['chunks'])} chunks", flush=True)
            break
        t0 = time.time()
        items = work[c0 : c0 + chunk]
        tasks = []
        for _stage, qid, q_arms in items:
            spec, uniq, _ = FT.query_tasks(pack, qid, rows_by_q, int(args.formulas), views)
            for f in uniq:
                ex = (
                    FT.featurize_multi(spec, T.parse_formula(f), max_views=model.cfg.max_views)
                    if multiview
                    else FT.featurize(spec, T.parse_formula(f))
                )
                tasks.append((qid, f, ex, q_arms))
        payloads: list[dict[str, Any]] = []
        G = max(1, int(args.rows_per_group))
        for s in range(0, len(tasks), G):
            part = tasks[s : s + G]
            b = {k: v.to(dev) for k, v in FT.collate([t[2] for t in part]).items()}
            enc_cache: dict[bool, dict[str, Any]] = {}
            for a in arm_names:
                arm = arms[a]
                sub = [i for i, t in enumerate(part) if a in t[3]]
                if not sub:
                    continue
                te = time.time()
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    if arm.spectrum_blind not in enc_cache:
                        enc_cache[arm.spectrum_blind] = S.encode_rows(model, b, spectrum_blind=arm.spectrum_blind)
                        if dev.type == "cuda":
                            torch.cuda.synchronize()
                        encode_seconds["blind" if arm.spectrum_blind else "normal"] += time.time() - te
                    enc = enc_cache[arm.spectrum_blind]
                    if len(sub) != len(part):
                        idx = torch.as_tensor(sub, device=dev)
                        enc = {
                            **enc,
                            "mem": enc["mem"].index_select(0, idx),
                            "amask": enc["amask"].index_select(0, idx),
                            "mem_kv": [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in enc["mem_kv"]],
                            "f_target": enc["f_target"].index_select(0, idx),
                        }
                    ts = time.time()
                    seeds = [S.row_seed(int(args.seed), part[i][0], part[i][1], arm.spectrum_blind) for i in sub]
                    smp = S.sample_rows(model, enc, vocab, arm, int(args.n), seeds, max_len=int(args.max_len), cs=cs)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                    peak_mem = max(peak_mem, torch.cuda.max_memory_allocated())
                arm_seconds[a] += time.time() - ts
                payloads += S.row_payloads(smp, vocab, [(part[i][0], part[i][1], a) for i in sub], [part[i][1] for i in sub])

        raw_df = payloads_to_raw_frame(payloads, int(args.n))
        for a in arm_names:
            sub_df = raw_df[raw_df["arm"] == a]
            state["n_draws"][a] += int(sub_df["n_draws"].sum()) if len(sub_df) else 0
            state["n_dead"][a] += int(sub_df["n_dead"].sum()) if len(sub_df) else 0
            state["n_spellings"][a] += int(sub_df["n_spellings"].sum()) if len(sub_df) else 0
        state["nonfinite_logp"] += int(
            sum(int((~np.isfinite(np.asarray(x, np.float64))).sum()) for x in raw_df["spell_logp"])
        )
        _replace_atomic(out / "chunks" / f"c{ci:05d}_raw.parquet", lambda p: raw_df.to_parquet(p, index=False, compression="zstd"))
        state["chunks"].append(ci)
        for stage, q, q_arms in items:
            if q not in state["query_arms"]:
                state["query_ids"].append(int(q))
                state["query_arms"][int(q)] = []
            state["query_arms"][int(q)] += [a for a in q_arms if a not in state["query_arms"][int(q)]]
            state["stage_query_ids"][stage].append(int(q))
        state["n_rows"] += int(len(raw_df))
        chunk_seconds.append(time.time() - t0)
        _replace_atomic(out / "timing.json", lambda p: p.write_text(json.dumps(timing(False), indent=2) + "\n", encoding="utf-8"))
        print(
            f"chunk {ci} [{items[0][0]}] items {c0 + len(items)}/{len(work)} queries {len(state['query_ids'])} "
            f"chunk={chunk_seconds[-1]:.1f}s elapsed={time.time() - t_all:.1f}s "
            + " ".join(f"{a}={arm_seconds[a]:.1f}s" for a in arm_names),
            flush=True,
        )

    final = timing(complete=True)
    _replace_atomic(out / "timing.json", lambda p: p.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8"))
    print(
        "GEN_DONE "
        + json.dumps({k: v for k, v in final.items() if k not in ("query_ids", "query_arms", "chunks", "chunk_seconds")}),
        flush=True,
    )
    return final


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-neural diverse sampling for Big 1D v3 best_val_lift (zero RDKit on GPU).")
    ap.add_argument("--ckpt", type=Path, default=C.CKPT_SLIM_DEFAULT)
    ap.add_argument("--eval-pack", type=Path, default=C.EVAL_PACK_DEFAULT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--formulas", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=S.DEFAULT_MAX_LEN)
    ap.add_argument("--arms", type=str, default="t1.0,blind_t1.0")
    ap.add_argument("--stages", type=Path, default=None)
    ap.add_argument("--priority-file", type=Path, default=None)
    ap.add_argument("--query-ids", type=str, default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rows-per-group", type=int, default=4)
    ap.add_argument("--queries-per-chunk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--order-seed", type=int, default=C.ORDER_SEED)
    ap.add_argument("--time-budget-s", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--torch-threads", type=int, default=4)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
