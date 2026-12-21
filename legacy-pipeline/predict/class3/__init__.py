"""Candidates for molecules in no database ("class 3", results/rankers/class3/README.md): structures made by editing the
structures of the molecule's library analogues, scored with evidence that needs no pool row, and inserted into the final
list at fixed slots after the pool's leader.

  edits.json   the edit table (rankers/class3/build_edits.py writes it): biotransformations in both directions, each a
               formula change with the reaction SMARTS of its sites
  generate.py  the generator: per relative, the edits (and pairs of edits) whose mass change matches the query's mass
               minus the relative's, applied at every site; products sanitised, stereochemistry stripped, deduplicated
               by canonical SMILES, then by the scorer's metric key; the pool rows among them dropped
  channel.py   the candidates' features, the channel's model (a JSON tree export read with numpy, predict.rerank.TreeModel)
               and the insertion rule, run by predict.rerank.Reranker.lists when a variant's rerank block has `class3`
"""
