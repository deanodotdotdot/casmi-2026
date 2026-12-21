"""Official `judge.py cube --tier dev04 --hook ...` hooks for W9-D (Ideas #49 and #50).

All hooks strictly enforce zero CASMI reads and run on top of `wave_d_s4_t1a_v2_t1c`.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import score
from pipeline.paths import INPUTS, OUT
from pipeline.results.track1_w9d_analogue_prior.common import AN_WEIGHT, make_t1a_v2_t1c_judge_hook
from pipeline.results.track1_w9d_analogue_prior.exp49a_e180_mask import compute_ana_from_found

# 1. Exact `wave_d_s4_t1a_v2_t1c` baseline hook
hook_t1a_v2_t1c = make_t1a_v2_t1c_judge_hook()

# 2. Idea #49c unweighted cutoff hooks
hook_49c_cut077 = make_t1a_v2_t1c_judge_hook(library_cutoff=0.77)
hook_49c_cut079 = make_t1a_v2_t1c_judge_hook(library_cutoff=0.79)

# 3. Idea #50a patent_w0.0 hook (`pop = log1p(pmid_count)`, lambda=0.0143)
_PATENT_CACHE: dict[str, np.ndarray] = {}


def _patent_w0_delta(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    if ds not in _PATENT_CACHE:
        sub = ctx["candidates"]
        keys = sub["key"].astype(str).to_numpy()
        uniq = list(dict.fromkeys(keys.tolist()))
        idx_dir = INPUTS / "formula_to_isomer" / "index"
        with pa.memory_map(str(idx_dir / "index.arrow"), "r") as src:
            t = pa.ipc.open_file(src).read_all()
            k_arr = t.column("key").combine_chunks()
            m = pc.is_in(k_arr, value_set=pa.array(uniq, pa.string())).to_numpy(zero_copy_only=False)
            rows = np.flatnonzero(m)
            df = t.select(["key", "patent_count"]).take(pa.array(rows, pa.int64())).to_pandas()
        df = df.drop_duplicates("key", keep="first").set_index("key")
        pat = df.reindex(keys)["patent_count"].fillna(0).to_numpy(dtype=np.float64)
        _PATENT_CACHE[ds] = -0.0143 * np.log1p(np.maximum(pat, 0.0))
    return _PATENT_CACHE[ds]


hook_50a_patent_w0 = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_patent_w0_delta)

# 4. Idea #49a e180_exclude hook (uses cached `exp49a_analogues.pkl` from `exp49a_e180_mask.py`)
_ANA49A_CACHE: dict[str, np.ndarray] = {}
_ANA49A_STATE: dict[str, Any] = {}


def _e180_exclude_delta(ds: str, ctx: Mapping[str, Any]) -> np.ndarray:
    if ds not in _ANA49A_CACHE:
        if "found" not in _ANA49A_STATE:
            cache_path = OUT / "w9d" / "exp49a_analogues.pkl"
            with cache_path.open("rb") as fh:
                _ANA49A_STATE["found"] = pickle.load(fh)["e180_exclude"]
            _ANA49A_STATE["structures"] = A.Structures(INPUTS / "isomer_rank" / "analogue" / "structures.parquet")
        sub = ctx["candidates"]
        mols = list(ctx["mols"])
        mol_arr = np.asarray(ctx["mol_arr"], dtype=np.int64)
        sl_smiles = sub.loc[sub["in_shortlist"], "smiles"].astype(str).unique().tolist()
        fp_cache = {s: A.fingerprint(s) for s in sl_smiles}
        ana_new = compute_ana_from_found(
            sub, mols, mol_arr, _ANA49A_STATE["found"][ds], _ANA49A_STATE["structures"], fp_cache
        )
        raw_ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        _ANA49A_CACHE[ds] = AN_WEIGHT * (ana_new - raw_ana)
    return _ANA49A_CACHE[ds]


hook_49a_e180_exclude = make_t1a_v2_t1c_judge_hook(tot_delta_fn=_e180_exclude_delta)
