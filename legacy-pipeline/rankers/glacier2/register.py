"""Register an adopted glacier2 variant (results/rankers/glacier2/README.md): predict/merge_params.json gains
merge_rerank_<label>, a copy of S1's variant (merge_rerank_combined3_regroup_top300: its settings, kaggle block, top 300,
keep 350 and scorer_extra) with the model rerank_model_<label>.json (exported by rankers/stack.py --top 300) and that
export's scorers. Key order kept; every other variant untouched; an existing variant of that name is refused.

  .venv/bin/python -I rankers/glacier2/register.py --label combined3_regroup_top300_glacier2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
S1 = "merge_rerank_combined3_regroup_top300"
# what the submission string says first, per label (the review of 3 November 2026): an adopted variant that must not be submitted
# Preserve the registered text exactly; its handoff now lives at docs/handoff/session_handoff_2026-11-03.md.
NOT_A_CANDIDATE = {
    "combined3_regroup_top300_glacier2": (
        "NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/glacier2/README.md). Registered only because its "
        "pre-registered stacked-test rule adopted it, by a noise-sized margin: expected board +0.0040 [+0.0001, +0.0083] at "
        "p2B 0.2, about a seventh of the board's 0.03 noise floor, all of it on dev molecules whose spectra glacier2 reads "
        "exactly as glacier does; tier 2's out-of-fold class 2 falls -0.0123 [-0.0246, +0.0000]; its [M+K]+ column runs the "
        "[M+K]+ adduct conditioning the checkpoint never trained (AUC 0.57 alone). The finals stay S1 and combined3 "
        "(docs/session_handoff_2026-11-03.md)."),
}


def register(label: str, base: str = S1) -> dict:
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    name = f"merge_rerank_{label}"
    if name in params["variants"]:
        raise SystemExit(f"{name} is registered already")
    model = ROOT / "predict" / f"rerank_model_{label}.json"
    if not model.exists():
        raise SystemExit(f"{model} is missing: export it with rankers/stack.py --top 300 --label {label} --export")
    meta = json.loads(model.read_text()).get("meta", {})
    cfg = json.loads(json.dumps(params["variants"][base]))
    if meta.get("top") != cfg["rerank"].get("top"):
        raise SystemExit(f"{model} was trained at top {meta.get('top')}, not {cfg['rerank'].get('top')}")
    what = (f"{cfg['submission']}; with glacier2 (GLACIER at a fixed 35 eV for the negative spectra, as the [M+H]+ simulation "
            f"moved by -2 protons, and for [M+K]+), scorers {', '.join(meta['scorers'])}")
    cfg["submission"] = f"{NOT_A_CANDIDATE[label]} What it is: {what}" if label in NOT_A_CANDIDATE else what
    cfg["rerank"] = {**cfg["rerank"], "model": model.name, "extra": list(meta["scorers"])}
    params["variants"][name] = cfg
    path.write_text(json.dumps(params, indent=2) + "\n")
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    print(json.dumps(register(a.label), indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
