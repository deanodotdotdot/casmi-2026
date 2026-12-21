# Wave 14 Colab Static Training Packs — Private Kaggle Upload Receipt

User-approved upload of both immutable static training packs to private Kaggle datasets for fast Wave 15 Colab GPU pulls via `pipeline.colab_client.pull_static_pack_remote(...)`.

## Safety & Audit Summary

- **Colab CU spent:** `0.0`
- **CASMI files read:** `0` (`casmi_files_read == 0`)
- **`sealed_1_3` files read:** `0`
- **Held-out overlaps:** `0` across all 6 Parquet tables checked against `load_protected()` (`488` IDs / `579` keys)
- **Main checkout `build/` untouched:** staged via hardlinks under the worktree's `build/kaggle_static_packs_staging/`
- **Privacy verified:** `isPrivate: true` in both `dataset-metadata.json` payloads, created without `--public`, and confirmed `is_private == True` via Kaggle's live `GetDataset` API (`kagglesdk`) after creation

## Uploaded Private Kaggle Datasets

| Pack | Kaggle Dataset (`kaggle_dataset`) | Kaggle ID | Version | Status | `is_private` | Files | Total Size |
|---|---|---:|---:|---|---|---:|---:|
| `w13_unified_timstof_pack` | `deanodotdotdot/mass-spec-w13-unified-timstof-pack` | `14071957` | `1` | `ready` | `true` | `10` | `2,210,486,631` B (`2.059` GB) |
| `w14_t25_iceberg_alkali_pack` | `deanodotdotdot/mass-spec-w14-t25-iceberg-alkali-pack` | `14071921` | `1` | `ready` | `true` | `4` | `122,259,591` B (`116.6` MB) |

> **Note on W13 title length:** Kaggle enforces a 6–50 character dataset title limit. The staged `dataset-metadata.json` for `mass-spec-w13-unified-timstof-pack` used `"Mass Spec W13 Unified timsTOF Pack (Private)"` (44 chars) instead of the 53-char default title.

## Fast Colab Pull Usage (Wave 15)

Load `expected_sha256` directly from `static_packs_upload_receipt.json`:

```python
import json
from pathlib import Path
from pipeline.colab_client import pull_static_pack_remote

receipt = json.loads(Path("pipeline/results/w14_colab_static_packs/static_packs_upload_receipt.json").read_text())
pack = receipt["packs"]["w13_unified_timstof_pack"]
pull_static_pack_remote(
    session=session_name,
    remote_dir="/content/w13_unified_timstof_pack",
    config=cfg_path,
    kaggle_dataset=pack["kaggle_dataset"],
    expected_sha256=pack["expected_sha256"],
    local_pack_dir=pack["source_dir"],
)
```

Full 64-character SHA-256 digests and exact file sizes for all 14 files are recorded in `static_packs_upload_receipt.json`.
