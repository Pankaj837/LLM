"""scripts/dedup_text.py: exact dedup (across files), broken-encoding and short-document filters, .gz in and out."""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dedup_text as dd  # noqa: E402
import dedup_parquet  # noqa: E402,F401

A = "Let x be a real number. Then x squared is never negative."


def test_dedup_filters_and_reports(tmp_path):
    f1, f2 = tmp_path / "a.txt", tmp_path / "b.txt.gz"
    f1.write_text("\n".join([A, "  " + A.upper() + "  ", "short", "bad ���� text " * 5,
                             "A different long enough document about mitochondria and ATP.", ""]), encoding="utf-8")
    with gzip.open(f2, "wt", encoding="utf-8") as f:
        f.write(A + "\nAnother unique document that is long enough to keep around.\n")
    out = tmp_path / "out"
    assert dd.main([str(f1), str(f2), "--out", str(out), "--min-chars", "20"]) == 0
    rep = json.loads((out / "dedup_report.json").read_text())
    assert rep["files"]["a.txt"] == {"in": 5, "kept": 2, "duplicate": 1, "broken": 1, "short": 1}
    assert rep["files"]["b.txt.gz"] == {"in": 2, "kept": 1, "duplicate": 1, "broken": 0, "short": 0}   # A seen in a.txt
    assert (out / "a.txt").read_text(encoding="utf-8").splitlines() == [A, "A different long enough document about mitochondria and ATP."]
    with gzip.open(out / "b.txt.gz", "rt", encoding="utf-8") as f:
        assert f.read().splitlines() == ["Another unique document that is long enough to keep around."]


def test_dedup_parquet_across_shards_text_and_v4(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import dedup_parquet as dp
    pq.write_table(pa.table({"doc_id": ["1", "2"], "text": [A, "Second distinct document here."]}), tmp_path / "s1.parquet")
    pq.write_table(pa.table({"doc_id": ["3", "4"], "text": ["  " + A.upper(), "Third distinct document."]}), tmp_path / "s2.parquet")
    r = dp.clean_shards([str(tmp_path / "s1.parquet"), str(tmp_path / "s2.parquet")], str(tmp_path / "o"))
    assert r["total"] == {"in": 4, "kept": 3, "duplicate": 1}
    assert pq.read_table(tmp_path / "o" / "s2.parquet").column("doc_id").to_pylist() == ["4"]
    props = [json.dumps({"code_content": "x = 1", "sha256": "aa"}), json.dumps({"code_content": "y = 2", "sha256": "aa"}),
             json.dumps({"code_content": "z = 3", "sha256": "bb"})]
    pq.write_table(pa.table({"description": ["d"] * 3, "properties": props}), tmp_path / "v4.parquet")
    r2 = dp.clean_shards([str(tmp_path / "v4.parquet")], str(tmp_path / "o4"), key_mode="sha256")
    assert r2["total"] == {"in": 3, "kept": 2, "duplicate": 1}


def test_blank_line_records_keep_multiline_documents_whole(tmp_path):
    f = tmp_path / "qa.txt"
    f.write_text("Question: What is 2 plus 2?\nAnswer: 4\n\nQuestion: What is 3 plus 3?\nAnswer: 6\n\n"
                 "Question: what is 2 plus 2?\nANSWER: 4\n\nQuestion: What is 5 plus 5?\nAnswer: 10\n", encoding="utf-8")
    out = tmp_path / "o"
    assert dd.main([str(f), "--records", "blank", "--min-chars", "0", "--out", str(out)]) == 0
    assert json.loads((out / "dedup_report.json").read_text())["total"] == {"in": 4, "kept": 3, "duplicate": 1, "broken": 0, "short": 0}
    assert (out / "qa.txt").read_text(encoding="utf-8") == (
        "Question: What is 2 plus 2?\nAnswer: 4\n\nQuestion: What is 3 plus 3?\nAnswer: 6\n\n"
        "Question: What is 5 plus 5?\nAnswer: 10\n\n")


def test_dedup_parquet_expect_files_catches_incomplete_downloads(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pytest
    import dedup_parquet as dp
    pq.write_table(pa.table({"text": ["one document", "another document"]}), tmp_path / "a.parquet")
    with pytest.raises(SystemExit):
        dp.main([str(tmp_path / "*.parquet"), "--out", str(tmp_path / "o"), "--expect-files", "63"])
    assert dp.main([str(tmp_path / "*.parquet"), "--out", str(tmp_path / "o"), "--expect-files", "1"]) == 0


def test_same_named_inputs_in_different_folders_do_not_overwrite_each_other(tmp_path):
    (tmp_path / "math").mkdir(); (tmp_path / "physics").mkdir()
    one, two = "A first document that is long enough to be kept.", "A second, different document that is also kept."
    (tmp_path / "math" / "corpus.txt").write_text(one + "\n", encoding="utf-8")
    (tmp_path / "physics" / "corpus.txt").write_text(two + "\n", encoding="utf-8")
    out = tmp_path / "out"
    rep = dd.clean_files([str(tmp_path / "math" / "corpus.txt"), str(tmp_path / "physics" / "corpus.txt")], str(out))
    kept = sorted(line for f in out.glob("corpus-*.txt") for line in f.read_text(encoding="utf-8").splitlines())
    assert kept == sorted([one, two]) and rep["total"]["kept"] == 2 and len(rep["files"]) == 2


def test_refuses_to_write_over_its_own_input(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text(A + "\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        dd.clean_files([str(f)], str(tmp_path))
    assert f.read_text(encoding="utf-8") == A + "\n"
