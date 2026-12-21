"""The class-2 candidate ranker: a spectrum encoder initialised from DreaMS and a structure encoder trained into one
space with a contrastive loss, so that a molecule's spectra rank the structures of its 5 ppm pool window. The design
decisions are in docs/rankers/class2_ranker.md, the plan in docs/rankers/class2_ranker_plan.md, the usage in ranker/README.md.

Modules: data (training pairs, splits, sampling, spectrum and condition preprocessing), structures (Morgan count
fingerprints, cached sparse), negatives (pool-window isomers, the curriculum sampler), dreams_layers (the DreaMS
layer code, vendored verbatim under its MIT licence), backbone (the checkpoint reader and the DreaMS backbone),
model (condition tokens, the extended Fourier range, freezing regimes, the structure encoders, the pair module),
loss (symmetric InfoNCE), train (presets E0..E4, the loop, validation, run records), embed (batch embedding),
score (the benchmark's class-2 condition), check_backbone (the DreaMS facts and the step-0 equivalence measured on
the real checkpoint), modal_app (the Modal app; written, never deployed from here).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "ranker"
RESULTS = ROOT / "results" / "ranker"
CHECKPOINTS = BUILD / "checkpoints"
FINGERPRINTS = BUILD / "fingerprints"
LIBRARY = ROOT / "build" / "clean" / "combined.parquet"
POOL = ROOT / "build" / "pool" / "pool.parquet"
BENCHMARK_BUILD = ROOT / "build" / "benchmark"
EXCLUDE_KEYS = ROOT / "benchmark" / "frozen" / "exclude_keys.txt"
DREAMS_CHECKPOINT = ROOT / "data" / "dreams" / "ssl_model.ckpt"
