"""Source-census parsing and selective archive recovery checks; no network or production data."""
import io
import zipfile

import pytest

from scripts.audit_proposed_datasets import counts, msp_metadata
from scripts import download_raw


def test_msp_metadata_keeps_comments_and_distinct_records():
    source = io.StringIO('Name: A\nComments: "SMILES=CCO"\nComments: note\nNum Peaks: 2\n10 1\n20 2\n\nName: B\nNum Peaks: 1\n30 3\n')
    rows = list(msp_metadata(source))
    assert rows == [{"NAME": "A", "COMMENTS": '"SMILES=CCO" | note'}, {"NAME": "B"}]
    with pytest.raises(ValueError, match="truncated"):
        list(msp_metadata(io.StringIO("Name: A\nNum Peaks: 2\n10 1\n")))


def test_overlap_counts_union_instead_of_adding_intersections():
    result = counts({"a", "b", "c", "d"}, {"competition_train": {"a", "b"},
                                           "cleaned_reference": {"a", "b"}, "massspecgym_any_split": {"b", "c"}})
    assert result["molecules"] == 4
    assert result["absent_train_reference_msg"] == 1


def test_selective_zip_fetch_and_unsupported_ranges(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("plant.pq", b"unmodified plant bytes")
        z.writestr("unrelated.bin", b"x" * 100_000)
    payload = archive.getvalue()

    def respond(request, timeout):
        begin, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        response = io.BytesIO(payload[begin:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {begin}-{end}/{len(payload)}"}
        return response

    monkeypatch.setattr(download_raw.urllib.request, "urlopen", respond)
    dest = tmp_path / "plant.pq"
    assert download_raw.fetch_zip_member("https://example.org/archive.zip", "plant.pq", dest)
    assert dest.read_bytes() == b"unmodified plant bytes"
    assert list(tmp_path.iterdir()) == [dest]

    def ignores_range(request, timeout):
        response = io.BytesIO(payload)
        response.status = 200
        return response

    monkeypatch.setattr(download_raw.urllib.request, "urlopen", ignores_range)
    assert not download_raw.fetch_zip_member("https://example.org/archive.zip", "plant.pq", tmp_path / "failed.pq")
    assert not (tmp_path / "failed.pq").exists()
