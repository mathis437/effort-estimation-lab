import numpy as np

from effortlab import data

ARFF = """@relation t
@attribute S numeric
@attribute E numeric
@attribute H numeric
@data
10,100,90
20,250,300
0,50,40
30,?,10
?,10,10
40,400,380
"""


def test_load_filters_missing_and_non_positive(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE", tmp_path)
    (tmp_path / "t.arff").write_text(ARFF)
    monkeypatch.setitem(data.DATASETS, "t", ("t.arff", "S", "E", "u", "u", "H"))
    df = data.load("t")
    assert list(df.columns) == ["size", "effort", "human"]
    assert df["size"].tolist() == [10, 20, 40]


def test_sha256_of_a_file(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc")
    assert data.sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_fetch_rejects_a_wrong_checksum(tmp_path, monkeypatch):
    import json
    import io
    import urllib.request
    (tmp_path / "data").mkdir()
    meta = {"base_url": "http://example.invalid/", "files": {"a.arff": "0" * 64}}
    (tmp_path / "data" / "UPSTREAM.json").write_text(json.dumps(meta))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "UPSTREAM", tmp_path / "data" / "UPSTREAM.json")
    monkeypatch.setattr(data, "CACHE", tmp_path / "cache")

    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: R(b"not the file"))
    try:
        data.fetch()
        assert False, "should have refused"
    except SystemExit as e:
        assert "Checksum mismatch" in str(e)
    assert not (tmp_path / "cache" / "a.arff").exists()
