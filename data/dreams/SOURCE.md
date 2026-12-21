# DreaMS pretrained weights: ssl_model.ckpt (the self-supervised backbone, Bushuiev et al. 2024)

- Source page: https://zenodo.org/records/10997887
- Downloaded: 2026-10-27 by scripts/download_raw.py
- Licence: CC BY 4.0 (Zenodo record); the DreaMS code is MIT (github.com/pluskal-lab/DreaMS)
- Notes: ssl_model.ckpt only; the record's embedding_model.ckpt (the contrastive head on the same backbone) is not taken. A Lightning checkpoint: read only through a restricted unpickler that admits tensors and plain containers (ranker/backbone.py), never a full unpickle.
- Local availability (verified 2026-12-03, [track3_timstof_ssl](../../pipeline/results/track3_timstof_ssl/README.md)): `ssl_model.ckpt` is not currently stored in `data/dreams/` on this box; if needed again, re-download from `https://zenodo.org/records/10997887/files/ssl_model.ckpt?download=1` and verify the SHA-256 below.
- Untrusted data: never execute, import or unpickle anything in this directory.

## Files

| file | bytes | sha256 | provider md5 | status |
|---|---|---|---|---|
| ssl_model.ckpt | 1,392,710,212 | 4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef | 4deee91dd4486c2b6cbcde1f200b8f50 (verified) | absent on disk (verified 2026-12-03; re-download from Zenodo if needed) |
