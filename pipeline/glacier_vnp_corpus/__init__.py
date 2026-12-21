"""Track Y2: a leak-free corpus of 1-step biosynthetic derivatives of COCONUT natural products, simulated by GLACIER v2.

Modules (see README.md in this folder):
  common      paths, constants, the output schema, Morgan-2048 fingerprints and an exact max-Tanimoto kernel
  leakage     the ban sets (standard 15,330-key list, protected keys, MA-0B identities) and the evaluation molecules
  derivatives parent selection and 1-step derivative enumeration (curated reactions + mined COCONUT 1-cut MMPs)
  build       the CPU build: enumerate, deduplicate by child IK14, filter leaks, select, write the structure table
  audit       the independent leak audit of a finished structure table (recomputes everything from SMILES)
  simulate    the GPU simulator: [M+H]+ and [M-H]- at 20/40/60 eV plus the stepped merge, resumable chunks
  launch      the sharded Colab launcher (smoke and full modes, CU watchdog, guaranteed `colab stop`)
  merge       merges simulated chunks into Parquet shards with a SHA-256 manifest and an integrity audit
"""
