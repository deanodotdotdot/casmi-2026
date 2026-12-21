"""The pool builders on tiny synthetic files in PubChem's layouts: the PubChem join and its filters, one row per
InChIKey block, and the tier-A readers."""
import gzip
import json

import pyarrow.parquet as pq
import pytest

from pool import build, pubchem, sources


def gz(path, text):
    with gzip.open(path, "wt") as f:
        f.write(text)


@pytest.fixture
def extras(tmp_path, monkeypatch):
    d = tmp_path / "pubchem_extras"; d.mkdir()
    # CID 1 ok; 2 below the mass range; 3 contains a metal; 4 is a salt (parent 1); 5 is a two-fragment SMILES; 6 lacks a SMILES; 7 shares 1's block
    gz(d / "CID-Mass.gz", "1\tC8H10N4O2\t194.0804\t194.19\n2\tC2H6O\t46.0419\t46.07\n3\tC12H9NaO3\t224.0449\t224.19\n4\tC8H11ClN4O2\t230.0571\t230.65\n"
                          "5\tC4H8O2\t200.0\t200.0\n6\tC9H12\t180.0\t180.0\n7\tC8H10N4O2\t194.0804\t194.19\n")
    gz(d / "CID-Parent.gz", "1\t1\n4\t1\n")
    gz(d / "CID-InChI-Key.gz", "1\tInChI=1S/x\tRYYVLZVUVIJVGH-UHFFFAOYSA-N\n2\tInChI=1S/y\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N\n3\tInChI=1S/z\tAAAAAAAAAAAAAA-UHFFFAOYSA-N\n"
                              "4\tInChI=1S/w\tBBBBBBBBBBBBBB-UHFFFAOYSA-N\n5\tInChI=1S/v\tCCCCCCCCCCCCCC-UHFFFAOYSA-N\n6\tInChI=1S/u\tDDDDDDDDDDDDDD-UHFFFAOYSA-N\n"
                              "7\tInChI=1S/t\tRYYVLZVUVIJVGH-ABCDEFGHIJ-N\n")
    gz(d / "CID-SMILES.gz", "1\tCn1cnc2c1c(=O)n(C)c(=O)n2C\n2\tCCO\n3\tO=C(O)c1ccc(cc1)c1ccccc1O.[Na]\n4\tCn1cnc2c1c(=O)n(C)c(=O)n2C.Cl\n5\tCC(=O)O.CC\n7\tCn1cnc2c1c(=O)n(C)c(=O)n2C\n")
    gz(d / "CID-PMID.gz", "1\t100\t1\n1\t101\t1\n7\t102\t1\n7\t103\t1\n7\t104\t1\n")
    monkeypatch.setattr(pubchem, "EXTRAS", d)
    monkeypatch.setattr(pubchem, "OUT", tmp_path / "pubchem.parquet")
    monkeypatch.setattr(pubchem, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(pubchem, "BUILD", tmp_path)
    return tmp_path


def test_pubchem_join_and_filters(extras):
    pubchem.main()
    t = pq.read_table(extras / "pubchem.parquet").to_pandas()
    assert sorted(t.cid) == [1, 7]  # 2 mass, 3 metal, 4 salt, 5 two fragments, 6 no SMILES
    assert set(t.inchikey14) == {"RYYVLZVUVIJVGH"} and t.set_index("cid").pmid_count.to_dict() == {1: 2, 7: 3}
    counts = json.loads((extras / "results" / "pubchem_counts.json").read_text())
    assert counts["pubchem_cids"] == 7 and counts["in_mass_range"] == 6 and counts["organic"] == 5 and counts["parent_compound"] == 4
    assert counts["with_smiles"] == 3 and counts["single_fragment"] == 2 and counts["rows_written"] == 2 and counts["distinct_inchikey14"] == 1
    assert pubchem.organic("C6H12O6") and pubchem.organic("C5H14NO+") and not pubchem.organic("H2O") and not pubchem.organic("C6H5FeO") and not pubchem.organic(None)


def test_first_per_block(extras):
    pubchem.main()
    one = build.first_per_block(pq.read_table(extras / "pubchem.parquet"))
    assert one.num_rows == 1 and one.column("cid")[0].as_py() == 7  # the more cited stereoisomer wins


def test_source_readers(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "DATA", tmp_path)
    (tmp_path / "pubchem_links").mkdir(); (tmp_path / "norman_susdat").mkdir(); (tmp_path / "chebi").mkdir(); (tmp_path / "pubchemlite").mkdir(); (tmp_path / "pubchem_extras").mkdir()
    gz(tmp_path / "pubchem_links" / "taxonomy2cid.tsv.gz", "TaxonomyID\tCID\tData Source\tSource Compound\tSource Compound ID\tSource Taxonomy\tSource Taxonomy ID\n"
                                                              "22\t10\tLOTUS\tx\tQ1\tShewanella\tQ2\n33\t10\tNPASS\ty\tN1\tBacillus\tN2\n22\t11\tLOTUS\tz\tQ3\tShewanella\tQ2\n")
    gz(tmp_path / "pubchem_links" / "pathway2cid.tsv.gz", "Pathway ID\tCID\n1\t10\n1\t12\n")
    (tmp_path / "norman_susdat" / "SusDat_InChIKeys_20250603.txt").write_text("RYYVLZVUVIJVGH-UHFFFAOYSA-N\nLFQSCWFLJHTTHZ-UHFFFAOYSA-N\n")
    gz(tmp_path / "chebi" / "structures.tsv.gz", "id\tcompound_id\tstatus_id\tmolfile\tsmiles\tstandard_inchi\tstandard_inchi_key\tdimension\tdefault_structure\n"
                                                   '1\t100\t3\t"\n  mol\n  line 2\n"\tCCO\tInChI=1S/x\tLFQSCWFLJHTTHZ-UHFFFAOYSA-N\t2D\ttrue\n'
                                                   '2\t101\t3\t"\n  mol\n"\tC\tInChI=1S/y\tnull\t2D\ttrue\n')
    (tmp_path / "pubchemlite" / "PubChemLite_exposomics_20260925.csv").write_text(
        '"Identifier","FirstBlock","PubMed_Count","Patent_Count","SMILES","InChIKey","MonoisotopicMass","AgroChemInfo","BioPathway","DrugMedicInfo","FoodRelated","PharmacoInfo","SafetyInfo","ToxicityInfo","KnownUse","DisorderDisease","Identification","NORMANSLE"\n'
        '10,"RYYVLZVUVIJVGH",11,199,"C","RYYVLZVUVIJVGH-UHFFFAOYSA-N",194.08,0,1,0,0,2,0,0,0,0,0,0\n')
    gz(tmp_path / "pubchem_extras" / "CID-Identifiers.tsv.gz", "CID\tID\tType\n10\tHMDB0001847\tHMDB ID\n12\tC07481\tKEGG ID\n13\tX\tCAS\n")
    monkeypatch.setattr(sources, "EXPECTED_BYTES", {k: (tmp_path / k).stat().st_size for k in sources.EXPECTED_BYTES})
    assert sources.taxonomy_links() == {10: 2, 11: 1}
    assert sources.pathway_cids() == {10, 12}
    assert sources.norman_blocks() == {"RYYVLZVUVIJVGH", "LFQSCWFLJHTTHZ"}
    assert sources.chebi_blocks() == {"LFQSCWFLJHTTHZ"}
    lite = sources.pubchemlite()
    assert lite[10]["block"] == "RYYVLZVUVIJVGH" and lite[10]["pubmed"] == 11 and lite[10]["patent"] == 199 and lite[10]["flags"]["PharmacoInfo"] == 2
    assert sources.identifier_types() == {"HMDB ID": 1, "KEGG ID": 1, "CAS": 1}
    assert sources.identifier_cids() == {"hmdb": {10}, "kegg": {12}}


def test_build_end_to_end(tmp_path, monkeypatch):
    """The pool build on a hand-made base pool, library and PubChem table, with the memberships stubbed."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    # base pool (COCONUT + library, scorer keys): B1 in COCONUT and PubChem, B2 library-only
    pd.DataFrame({"molecule_key": ["BBBBBBBBBBBBB1", "BBBBBBBBBBBBB2", "TTTTTTTTTTTTT1"], "inchikey14": ["BBBBBBBBBBBBB1", "BBBBBBBBBBBBB2", "TTTTTTTTTTTTT2"],
                  "smiles": ["CCO", "CCN", "CC=O"], "exact_mass": [300.0, 310.0, 305.0],
                  "in_coconut": [True, False, True], "source": ["coconut", "library", "coconut"]}).to_parquet(tmp_path / "base.parquet")  # T1: tautomer key differs from the plain block T2
    pq.write_table(pa.table({"molecule_key": ["BBBBBBBBBBBBB2"]}), tmp_path / "combined.parquet")
    # PubChem: P1 duplicates base B1 (two CIDs, the cited one wins), P2 new with an organism link, P3 new with nothing
    pq.write_table(pa.table({"cid": [10, 11, 20, 30, 40], "inchikey14": ["BBBBBBBBBBBBB1", "BBBBBBBBBBBBB1", "PPPPPPPPPPPPP2", "PPPPPPPPPPPPP3", "TTTTTTTTTTTTT2"],
                             "smiles": ["CCO", "C[CH2]O", "CCCC", "CCCCC", "C=CO"], "formula": ["C2H6O"] * 2 + ["C4H10", "C5H12", "C2H4O"],
                             "mass": [300.0, 300.0, 320.0, 290.0, 305.0], "pmid_count": [5, 1, 0, 0, 9]}), tmp_path / "pubchem.parquet")  # 40: PubChem knows T1 by its plain block
    monkeypatch.setattr(build, "BASE_POOL", tmp_path / "base.parquet"); monkeypatch.setattr(build, "LIBRARY", tmp_path / "combined.parquet")
    monkeypatch.setattr(build, "PUBCHEM", tmp_path / "pubchem.parquet"); monkeypatch.setattr(build, "OUT", tmp_path / "pool.parquet")
    monkeypatch.setattr(build, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(build.S, "taxonomy_links", lambda: {20: 3, 11: 1}); monkeypatch.setattr(build.S, "pathway_cids", lambda: set())  # 11: the less cited stereoisomer of B1 carries the link
    monkeypatch.setattr(build.S, "pubchemlite", lambda: {10: {"block": "BBBBBBBBBBBBB1", "pubmed": 7, "patent": 2, "flags": {}}})
    monkeypatch.setattr(build.S, "norman_blocks", lambda: set()); monkeypatch.setattr(build.S, "chebi_blocks", lambda: {"BBBBBBBBBBBBB2"})
    monkeypatch.setattr(build.S, "identifier_cids", lambda: {"hmdb": {30}})
    build.main()
    pool = pd.read_parquet(tmp_path / "pool.parquet").set_index("molecule_key")
    assert list(pool.index) == ["PPPPPPPPPPPPP3", "BBBBBBBBBBBBB1", "TTTTTTTTTTTTT1", "BBBBBBBBBBBBB2", "PPPPPPPPPPPPP2"]  # sorted by mass, one row per molecule
    t1 = pool.loc["TTTTTTTTTTTTT1"]
    assert t1.cid == 40 and t1.pmid_count == 9 and "TTTTTTTTTTTTT2" not in pool.index  # matched through the plain block, not duplicated
    b1 = pool.loc["BBBBBBBBBBBBB1"]
    assert b1.smiles == "CCO" and b1.in_coconut and not b1.in_library and b1.in_pubchemlite and b1.cid == 10 and b1.pmid_count == 5 and b1.patent_count == 2 and b1.tier == "A"
    assert b1.in_taxonomy and b1.n_taxa == 1  # the link on CID 11 counts for the skeleton, while CID 10 stays the representative
    b2 = pool.loc["BBBBBBBBBBBBB2"]
    assert b2.in_library and b2.in_chebi and b2.cid == -1 and b2.tier == "A"
    p2, p3 = pool.loc["PPPPPPPPPPPPP2"], pool.loc["PPPPPPPPPPPPP3"]
    assert p2.in_taxonomy and p2.n_taxa == 3 and p2.tier == "A" and p3.hmdb and p3.tier == "A"
    assert not p2.in_coconut and not p2.in_library
    counts = json.loads((tmp_path / "results" / "build_counts.json").read_text())
    assert counts["rows"] == 5 and counts["pubchem_blocks"] == 4 and counts["pubchem_blocks_already_in_base"] == 2 and counts["tier_A"] == 5
