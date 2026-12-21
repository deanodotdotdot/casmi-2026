"""Track Y4 seed-edit candidate generator: condition-blind same-formula edits of the in-database shortlist (Method C of
Track Y3), ranked by lossless ens4, emitted as Big 1C plug-in rows (source `editor`). CPU only.

Modules: `edits` (C1/C2/C4 edits of one seed), `generator` (pool assembly, ranking, lazy competition-key filter),
`ens4` (production cosines and the known-scale `ranker_z`), `plugin` (Big 1C rows and loader), `live` (one query end to
end, for the live runtime), `placer_schema` (a byte-identical copy of Big 1C's `c3_placer/schema.py`).
"""
