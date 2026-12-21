"""Compute exact paired bootstrap diffs of `wave_d_s4_t1a_v2_t1c` vs `wave_d_s4_t1a_v2`
and verify additive stacking (`t1a_v2 + t1c` vs `t1a_v2` alone and `t1c` alone) on `dev04_cube`.
Strictly dev folds 0–4 only (zero CASMI files read).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import batch_delta_net as BDN
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library


def main() -> None:
    cdir = DC.resolve_cube_dir(None)
    manifest_raw = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    need_chans = sorted(set(J.needed_channels_for_spec(spec)))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)
    base_pm = J._load_frozen_baseline(cdir, manifest_raw, "wave_d_s4_t1a")
    assert base_pm is not None

    pm_v2 = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=J.LIB_MODES,
        hook=apply_t1a_v2_library, cube_dir=cdir,
    )
    pm_t1c = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=J.LIB_MODES,
        hook=BDN.cube_hook_recommended, cube_dir=cdir,
    )
    pm_stacked = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=J.LIB_MODES,
        hook=apply_t1a_v2_t1c, cube_dir=cdir,
    )

    cmp_vs_v2 = J.compare_per_molecule(molecules, pm_v2, pm_stacked, tier="dev04", modes=J.LIB_MODES, n_boot=10_000)
    verdict_vs_v2, reasons_vs_v2 = J.decide_verdict(cmp_vs_v2, tier="dev04")

    cmp_v2_vs_t1a = J.compare_per_molecule(molecules, base_pm, pm_v2, tier="dev04", modes=J.LIB_MODES, n_boot=10_000)
    cmp_t1c_vs_t1a = J.compare_per_molecule(molecules, base_pm, pm_t1c, tier="dev04", modes=J.LIB_MODES, n_boot=10_000)
    cmp_stk_vs_t1a = J.compare_per_molecule(molecules, base_pm, pm_stacked, tier="dev04", modes=J.LIB_MODES, n_boot=10_000)

    key_slices = [
        "np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench", "public_np_0_4",
        "gnps_0_4", "dev_0_4", "np_cho", "np_chno", "np_both_polarities", "dev_pubchem_only",
    ]
    additivity: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("noref", "twins", "nolib"):
        additivity[mode] = {}
        for sl in key_slices:
            if sl not in cmp_stk_vs_t1a[mode]:
                continue
            d_v2 = float(cmp_v2_vs_t1a[mode][sl]["diff"])
            d_1c = float(cmp_t1c_vs_t1a[mode][sl]["diff"])
            d_stk = float(cmp_stk_vs_t1a[mode][sl]["diff"])
            d_inc = float(cmp_vs_v2[mode][sl]["diff"])
            additivity[mode][sl] = {
                "t1a_v2_vs_t1a": round(d_v2, 6),
                "t1c_vs_t1a": round(d_1c, 6),
                "stacked_vs_t1a": round(d_stk, 6),
                "stacked_vs_t1a_v2": round(d_inc, 6),
                "interaction_delta": round(d_stk - (d_v2 + d_1c), 6),
            }

    out = {
        "schema_version": "stacked_vs_t1a_v2/v1",
        "baseline": "wave_d_s4_t1a_v2",
        "variant": "wave_d_s4_t1a_v2_t1c",
        "verdict_vs_t1a_v2": verdict_vs_v2,
        "reasons_vs_t1a_v2": list(reasons_vs_v2),
        "modes_vs_t1a_v2": cmp_vs_v2,
        "additivity": additivity,
    }
    out_p = Path(__file__).resolve().parent / "judge_cube_vs_t1a_v2.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    print(f"Verdict vs wave_d_s4_t1a_v2: {verdict_vs_v2} ({reasons_vs_v2})")
    for mode in ("noref", "twins", "nolib"):
        print(f"\n=== {mode} (stacked vs t1a_v2 | interaction) ===")
        for sl, row in additivity[mode].items():
            ci = cmp_vs_v2[mode][sl]
            lo, hi = ci["ci95"]
            print(
                f"  {sl:20s}  t1a_v2={row['t1a_v2_vs_t1a']:+.4f}  t1c={row['t1c_vs_t1a']:+.4f}  "
                f"stacked={row['stacked_vs_t1a']:+.4f}  inc={row['stacked_vs_t1a_v2']:+.4f} "
                f"[{lo:+.4f}, {hi:+.4f}] (+{ci['better']}/-{ci['worse']})  "
                f"inter={row['interaction_delta']:+.4f}"
            )


if __name__ == "__main__":
    main()
