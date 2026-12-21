# Wave 36A Deliverable C — Zero-Bloat Multi-Forward Production Wiring Spec (`extra_forward_spec/v1`)

## 1. Design Goal & `pipeline/config.py < 1,000` Line Invariant
`pipeline/config.py` is currently **`995` lines** (strict hard ceiling `< 1,000`). Adding individual CLI/config options per new forward simulator (`RingExo-416`, `SubDAG-512`, per-adduct weights, metrics, neutral-loss flags, and `mass_vnp` `C1` weights) would immediately break `< 1,000` lines and couple `stage.py`/`fusion.py` to every future model.

Instead, we add **exactly ONE declarative JSON option** (`extra_forward_spec`) modeled directly on the proven `c3_placer_config` and `dreams_ana_config` precedent:

| File | Exact Diff Footprint | Details |
| --- | --- | --- |
| `pipeline/config.py` | **`+2` lines (`995 -> 997 < 1,000`)** | 1 `OptionSpec("extra_forward_spec", ...)` line + 1 cross-option guard (`extra_forward_spec` requires `spectral_combiner_v2`) + inline dataclass field on line 552 (`+0` lines). Default `None` (strict bit-exact `0.0` OFF invariance!). |
| `pipeline/isomer_rank/stage.py` | **`0` lines** | Untouched. |
| `pipeline/isomer_rank/fusion.py` | **`~15–20` lines** | Single call to `pipeline.extra_forward.runner.score_shortlist_extra_forward(...)` + `blend_extra_forward(...)` supporting **BOTH `"target": "glacier_slot"` (RECOMMENDED DEFAULT — blends inside `ch_vals["glacier"]` right after `fiora_v2`, preserving `100.00%` of `FLARE v1+v2` stereo-sensitive weights & `ens4`!) AND `"target": "combiner_v2"`** (`0` extra `config.py` lines; pre-extra-forward `cv2_pre_fg3_sp_short` preserved identically for `mass_vnp` DB anchors!). |
| `pipeline/extra_forward/runner.py` | **New self-contained module (~250 lines)** | Loads JSON spec, resolves local/Kaggle checkpoint paths, verifies optional pinned SHA-256s, runs shared `1x` stereo-free CPU featurization per chemistry family, dispatches multi-GPU `cuda:0..N-1` (T4-safe FP32 / Ampere BF16), and applies exact variance-locked per-molecule multi-channel `combiner_v2` blending (`stdR == 1.0`, `max_abs_std_ratio_err < 1e-10`, `0%` prior shrinkage, `weight >= 0`). |
| `pipeline/deploy/kaggle_upload.py` | **`~20` lines** | `extra_forward_bundle_files(pcfg)`: parses `extra_forward_spec` JSON, fails closed if the JSON or any referenced `.pt` checkpoint is missing (or SHA-256 mismatches), and appends `[f"{spec_path}:{spec_path.name}", *(f"{ckpt}:{ckpt.name}" for ckpt in unique_ckpts)]` to the ranker dataset (`+1` line in `notebook_source` ranker-attach check). |
| `pipeline/deploy/notebook.py` | **`+1` line** | `EXTRA_FORWARD_SPEC = None` constant (automatically resolved via `kaggle_filename=True, notebook_copy_tag="extra_forward_spec"`). |

## 2. Declarative JSON Schema (`extra_forward_spec/v1`)
```json
{
  "schema_version": "extra_forward_spec/v1",
  "name": "w36a_mega_forward_v1",
  "target": "glacier_slot",
  "strict_cv2_std_lock": false,
  "null_ce_policy": "merge204060",
  "max_spectra": 16,
  "variance_lock": {
    "std_ratio": 1.0,
    "prior_shrinkage_pct": 0.0,
    "enforce_non_negative_weights": true
  },
  "models": [
    {
      "id": "fiora_g3_s2_ens50",
      "family": "fiora_g3",
      "checkpoint": "$INPUTS/w33a_fiora_g3_stage2_timstof/fiora_g3_s15_s2_ens50.pt",
      "sha256": "c063ba2c2d7a1894c7d68750a9c8770f04fb18399cbbbb009b6cf392548e7af6",
      "metric": "entropy",
      "batch_size": 64
    },
    {
      "id": "ringexo_v4_s15",
      "family": "ringexo_v4",
      "checkpoint": "$INPUTS/w31a_ringexo_fwd_v4/ringexo_v4_s15_best.pt",
      "sha256": "<pinned-sha256-on-merge>",
      "metric": "nl_hybrid",
      "batch_size": 64
    },
    {
      "id": "subdag_v5_s15",
      "family": "subdag_v5",
      "checkpoint": "$INPUTS/w35a_subdag_fwd_v5/subdag_v5_best.pt",
      "sha256": "<pinned-sha256-on-merge>",
      "metric": "entropy",
      "batch_size": 64
    }
  ],
  "adduct_routing": {
    "mode": "blind_query_scan_adducts",
    "rules": [
      {
        "when": "has_na_k",
        "weights": {"ringexo_v4_s15": 0.16, "subdag_v5_s15": 0.0}
      },
      {
        "when": "has_formate",
        "weights": {"fiora_g3_s2_ens50": 0.18, "ringexo_v4_s15": 0.0}
      },
      {
        "when": "other_non_nak",
        "weights": {"fiora_g3_s2_ens50": 0.16, "ringexo_v4_s15": 0.10}
      }
    ]
  },
  "mass_vnp_c1_channels": {
    "enabled": false,
    "weights": {}
  }
}
```

## 3. Strict Safety, Resolution & Parity Contracts
1. **Zero-Leakage Blind Routing:** Every routing predicate (`has_na_k`, `has_formate`, `has_cl`, `non_nak`, `other_non_nak`, `all`) inspects **ONLY** the query spectrum's `adduct` column — zero candidate or ground-truth information ever enters routing.
2. **Exact Variance Lock (`stdR == 1.0`, `0%` prior shrinkage):** For every molecule `m`, active channels with positive rule weight `w_k > 0` and `>= 2` finite non-constant shortlist scores combine as `comb = (1 - sum(w_k)) * z(cv2) + sum(w_k * z(s_k))` (hard assert `all(w_k >= 0)` and `sum(w_k) < 1.0`), then rescale to the exact original `(mean(cv2), std(cv2))` (`assert abs(std(new)/std(cv2) - 1.0) < 1e-10`). Molecules with zero active channels remain bit-exact unchanged.
3. **Checkpoint Resolution on Local & Kaggle:** Each model's `checkpoint` resolves via: (a) `$INPUTS` expansion when local, (b) `spec_path.parent / Path(ckpt).name` when staged alongside the spec, or (c) Kaggle `/kaggle/input/*/<basename>` lookup. Every `.pt` loads strictly with `torch.load(..., map_location=..., weights_only=True)`.
4. **Shared Featurization & Lazy Molecule Filtering:** Only molecules where a model has `w_k > 0` are featurized/scored by that model! Within each chemistry family (e.g., 2-member `fiora_g3_ensemble_v1`), stereo-free CPU graph featurization runs **exactly once (`1x`)** before multi-GPU sharding (`cuda:0..N-1`).
5. **T4-Safe Precision (CRITICAL PyTorch 2.x Fix!):** NEVER call bare `torch.cuda.is_bf16_supported()` (which defaults to `including_emulation=True` in PyTorch 2.x and returns `True` on Turing Tesla T4!). Always check **`torch.cuda.get_device_capability(dev)[0] >= 8`** (Ampere/Ada+) so Kaggle `2x T4` (`sm_75`) strictly runs true native FP32 (`r = 1.000000` vs CPU FP32!) while Ampere/Ada (`L4`/`A100`) uses native BF16!
6. **Class-3 Placement Pairing (`sufmax2` Retired):** Per live Kaggle `59833652 (0.499)` vs `59833178 (0.501)`, ALL Day-4 opt-in profiles pair strictly with **`KEEP1 r2r3_t30_k25`** (`v2_u2_c1_r2r3_t30_k25`), never `sufmax2`.

## 4. Kaggle `2x T4` 400-Molecule Runtime & Disk Budget Verification (`< 6.0 hr` Hard Cap!)
Anchored directly on **live Kaggle `2x T4` measurements** from `SUBMISSIONS.md` (`59833178` & `59833652`, 10-mol live smokes + 400-mol full runs):

| Pipeline Component | Measured `2x T4` (`10` mols) | Projected `400` mols (`2x T4`) | Ranker Dataset Disk |
| --- | --- | --- | --- |
| Existing `0.508` base (`ens4 + FLARE + GLACIER v2 + W13-C1 + AnaCross + FIORA v2 + deep_reach + mass_vnp U3_B2_bio`) | `~440 s` | `~175 min` (`2.92 hr`, observed `~135–165 min`) | `3.66 GB` |
| `FIORA-G3 s15` (`1` model, `non_nak` ~75% mols) | **`16.5 s`** (measured!) | `~11 min` | `211 MB` |
| Upgrade to `FIORA-G3 Stage-2 ens50` (`2` EMA models, `1x` shared featurization, `non_nak`) | `~24 s` (`1.45x` measured CPU ratio) | `~16 min` (`+5 min` vs `s15`) | `211 MB` (`+0 MB` net!) |
| Add `RingExo-416` (`30.5M`, `1.87 ms/mol` feat, `all` or `has_na_k + non_nak_no_fa`) | `~20–24 s` | `~14–16 min` | `~234 MB` |
| Add `SubDAG-512` (when ready, ~30M, `1x` shared feat) | `~22–26 s` | `~15–17 min` | `~240 MB` |
| **Total 5-Model Mega-Forward Stack (`GLACIER v2 + FIORA v2 + FIORA-G3 ens50 + RingExo-416 + SubDAG-512` + `mass_vnp U3_B2_bio`)** | **`~510 s`** | **`~210–225 min` (`~3.5–3.8 hr`, `> 2.2 hr` margin under `6.0 hr` / `9.0 hr` limit!)** | **`~4.35 GB` (`< 20 GB` limit)** |

Even if `mass_vnp` Stage-2 `C1` also scores top-25 virtual candidates (`~10,000` virtual pairs across 400 mols, only ~25% of DB shortlist size!) with `FIORA-G3 + RingExo + SubDAG`, that adds at most **`+10–12 min`** total (`~3.7–4.0 hr` total, still **`> 2.0 hr` under `6.0 hr`**!).
