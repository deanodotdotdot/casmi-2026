"""The class-2 candidate ranker (Ranker-v2 fast L4 trainer): a spectrum encoder initialised from DreaMS and a
structure encoder trained into one space with a contrastive loss, so that a molecule's spectra rank the structures of
its 5 ppm / exact-formula pool window.

Modules: data (training pairs, splits, sampling, spectrum and condition preprocessing, multi-polarity simulated
loading), structures (Morgan count fingerprints, cached sparse), negatives (pool-window & exact-formula isomers,
curriculum sampler), dreams_layers (the DreaMS layer code with optional fused SDPA preserving exact query-mask
semantics), backbone (the checkpoint reader and the DreaMS backbone), model (condition tokens, the extended Fourier
range, sparse non-pad front end, freezing regimes, structure encoders, pair module), loss (symmetric InfoNCE), train
(presets E0..E6, fast L4 training loop, validation, run records), embed, score, check_backbone.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    import sys as _sys

    _repo = Path(__file__).resolve().parents[4]
    if (_repo / "pipeline" / "paths.py").is_file() and str(_repo) not in _sys.path:
        _sys.path.insert(0, str(_repo))
    from pipeline.paths import INPUTS as _INPUTS, OUT as _OUT

    _MAIN = _INPUTS.parent
    BUILD = _OUT / "ranker_v2"
    RESULTS = BUILD / "results"
    CHECKPOINTS = BUILD / "checkpoints"
    FINGERPRINTS = BUILD / "fingerprints"
    LIBRARY = _INPUTS / "clean" / "combined.parquet"
    POOL = _INPUTS / "pool" / "pool.parquet"
    BENCHMARK_BUILD = _INPUTS / "benchmark"
    EXCLUDE_KEYS = _MAIN / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt"
    DREAMS_CHECKPOINT = _MAIN / "data" / "dreams" / "ssl_model.ckpt"
except Exception:
    BUILD = ROOT / "build" / "ranker"
    RESULTS = ROOT / "results" / "ranker"
    CHECKPOINTS = BUILD / "checkpoints"
    FINGERPRINTS = BUILD / "fingerprints"
    LIBRARY = ROOT / "build" / "clean" / "combined.parquet"
    POOL = ROOT / "build" / "pool" / "pool.parquet"
    BENCHMARK_BUILD = ROOT / "build" / "benchmark"
    EXCLUDE_KEYS = ROOT / "benchmark" / "frozen" / "exclude_keys.txt"
    DREAMS_CHECKPOINT = ROOT / "data" / "dreams" / "ssl_model.ckpt"
