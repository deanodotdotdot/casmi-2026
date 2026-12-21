"""The scorer of the mass -> formula stage's formulas (pipeline/formula_rank/README.md): each formula a query's windows
allow, scored by how well its possible fragments explain the query's peaks.

Modules: spectra (a molecule's usable spectra as the scorer reads them) and score (the spectra's evidence on the
enumerated formulas, by peak decomposition). The package imports pipeline.formula (the element tables and the element
order of the stage's table) and clean.adducts, and nothing from the legacy pipeline. Nothing here is wired into
serving.
"""
