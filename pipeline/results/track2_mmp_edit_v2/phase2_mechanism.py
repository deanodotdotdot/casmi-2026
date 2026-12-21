"""Phase 2 of Idea #19, the mechanism: why answers enter and leave the first 25 places in Condition B.

Reads only what `phase2_driver.py run` wrote: the ranked dirs of the baseline (`live_v1_reachv2`) and of the k = 8
variant (`live_mmpv2_v1_reachv2`) in `build/track2_mmp_edit_v2/phase2/eval/variants/`, and the v2 keys of the MMP
slot files in `build/track2_mmp_edit_v2/phase2_cache/`. For each molecule of folds 0-4 whose answer enters or
leaves the first 25 places in Condition B, it records whether the answer row is a v2 row, a generated row of the
`live` pool, or a known candidate, and whether a v2 row took one of the generated places of that molecule.
Writes `phase2_mechanism.json` here. CPU only; no CASMI file is read.

Run: `.venv/bin/python -I pipeline/results/track2_mmp_edit_v2/phase2_mechanism.py`
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.paths import OUT

RES = Path(__file__).resolve().parent
P2 = OUT / "track2_mmp_edit_v2" / "phase2"
CACHE = OUT / "track2_mmp_edit_v2" / "phase2_cache"
BASE, VAR = "live_v1_reachv2", "live_mmpv2_v1_reachv2"
DEV04 = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
CUT = 25


def _ranked(name: str, mode: str) -> pd.DataFrame:
    parts = []
    for ds in DEV04:
        p = P2 / "eval" / "variants" / name / "cond_b" / mode / ds / "ranked.parquet"
        if p.is_file():
            parts.append(pd.read_parquet(p).assign(dataset=ds))
    df = pd.concat(parts, ignore_index=True)
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["key"] = df["key"].astype(str)
    return df[df["rank"] <= CUT]


def main() -> int:
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(list(DEV04), base=base)
    is_np = dict(zip(molecules["molecule_id"].astype(str), molecules["dataset"].astype(str) != "gnps_timstof_stress"))
    out: dict[str, Any] = {"what": __doc__.splitlines()[0], "cut": CUT, "modes": {}}
    for mode in ("noref", "twins"):
        v2b: dict[str, set[str]] = {}
        for ds in DEV04:
            g = json.loads((CACHE / f"{ds}_{mode}_mmp_live_v2_gen_v1.json").read_text(encoding="utf-8"))
            for m, rows in g["mB"].items():
                ks = {str(r["key"]) for r in rows if "v2_pf_rank" in r}
                if ks:
                    v2b[str(m)] = ks
        rb, rv = _ranked(BASE, mode), _ranked(VAR, mode)
        per = pd.read_csv(P2 / f"per_molecule_k8_{mode}.csv")
        per["molecule_id"] = per["molecule_id"].astype(str)
        top = lambda x: np.isfinite(x) & (x <= CUT)  # noqa: E731
        enter = per[top(per["plB_variant"]) & ~top(per["plB_base"])]["molecule_id"].tolist()
        leave = per[~top(per["plB_variant"]) & top(per["plB_base"])]["molecule_id"].tolist()
        gb = {m: g for m, g in rb.groupby("molecule_id")}
        gv = {m: g for m, g in rv.groupby("molecule_id")}

        def kind(g: pd.DataFrame | None, mid: str) -> str:
            if g is None:
                return "none"
            a = g[g["key"].isin(truth.get(mid, set()))]
            if a.empty:
                return "not in the first 25"
            r = a.iloc[0]
            if r["key"] in v2b.get(mid, set()):
                return "v2 row"
            return "live generated row" if bool(r["is_generated"]) else "known candidate"

        def v2_took_place(mid: str) -> bool:
            g = gv.get(mid)
            return g is not None and bool((g["is_generated"].astype(bool) & g["key"].isin(v2b.get(mid, set()))).any())

        res: dict[str, Any] = {}
        for tag, mids in (("enter", enter), ("leave", leave)):
            rows = []
            for m in mids:
                rows.append({"molecule_id": m, "np": bool(is_np.get(m, False)),
                             "answer_row_variant": kind(gv.get(m), m), "answer_row_baseline": kind(gb.get(m), m),
                             "v2_row_admitted_in_variant": v2_took_place(m), "has_v2_rows": m in v2b})
            res[tag] = {
                "n": len(rows), "n_np": sum(r["np"] for r in rows),
                "by_answer_row_np": dict(collections.Counter(r["answer_row_variant" if tag == "enter" else "answer_row_baseline"] for r in rows if r["np"])),
                "np_with_v2_row_admitted": sum(r["np"] and r["v2_row_admitted_in_variant"] for r in rows),
                "np_without_any_v2_row": sum(r["np"] and not r["has_v2_rows"] for r in rows),
                "rows": rows,
            }
        out["modes"][mode] = res
        print(mode, {t: {k: v for k, v in d.items() if k != "rows"} for t, d in res.items()})
    (RES / "phase2_mechanism.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
