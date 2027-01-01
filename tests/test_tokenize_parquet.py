"""scripts/tokenize_parquet.py: Parquet shards -> valid TOK1 bins, per-domain counts, dedup, split, merge."""
import sys
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tokenize_parquet as tp  # noqa: E402
from llm.bpe_trainer import train_bpe, write_tok  # noqa: E402
from llm.data import read_header, read_tokens  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402

DOCS = [
    ("a1", "code", "def f(x): return x * 2  # doubles the input"),
    ("a2", "math", "Let $x$ be real. Then $x^2 \\ge 0$ for every real number."),
    ("a3", "math", "Let $x$ be real. Then $x^2 \\ge 0$ for every real number."),
    ("a4", "bio", "The mitochondria produce ATP through oxidative phosphorylation."),
]


@pytest.fixture
def setup(tmp_path):
    vocab = tmp_path / "v.tok"
    write_tok(train_bpe([d[2] for d in DOCS] * 20, 300), str(vocab))
    shard = tmp_path / "s0.parquet"
    pq.write_table(pa.table({"doc_id": [d[0] for d in DOCS], "domain": [d[1] for d in DOCS],
                             "text": [d[2] for d in DOCS], "char_count": [len(d[2]) for d in DOCS]}), shard)
    return tmp_path, vocab, shard


def _job(shard, out, vocab, val_frac=0.0, dedup=True, min_chars=0, count_only=False):
    return (str(shard), str(out), str(vocab), val_frac, dedup, min_chars, count_only, True)


def test_tokenizes_valid_bin_dedups_and_round_trips(setup):
    tmp, vocab, shard = setup
    st = tp.process_file(_job(shard, tmp / "o", vocab))
    assert st["docs"] == 3 and st["dup_dropped"] == 1
    tok = BPETokenizer.from_file(str(vocab))
    kept = [DOCS[0][2], DOCS[1][2], DOCS[3][2]]
    expected = sum(len(tok.encode(t, allowed_special=set())) + 1 for t in kept)
    h = read_header(str(tmp / "o" / "s0.train.bin"))
    assert h.total_tokens == expected == st["train_tokens"] and h.eos_id == tok.eos_id and h.vocab_size == tok.n_vocab
    _, arr = read_tokens(str(tmp / "o" / "s0.train.bin"), mmap=False)
    first = arr[: int(np.argmax(arr == tok.eos_id))].tolist()
    assert tok.decode(first) == DOCS[0][2]
    assert set(st["per_domain"]) == {"code", "math", "bio"} and st["per_domain"]["math"]["docs"] == 1


def test_val_split_by_document_is_total_and_deterministic(setup):
    tmp, vocab, shard = setup
    all_val = tp.process_file(_job(shard, tmp / "v1", vocab, val_frac=1.0, dedup=False))
    assert all_val["train_tokens"] == 0 and all_val["val_tokens"] > 0
    none_val = tp.process_file(_job(shard, tmp / "v0", vocab, val_frac=0.0, dedup=False))
    assert none_val["val_tokens"] == 0 and none_val["train_tokens"] == all_val["val_tokens"]
    again = tp.process_file(_job(shard, tmp / "v2", vocab, val_frac=0.5, dedup=False))
    again2 = tp.process_file(_job(shard, tmp / "v3", vocab, val_frac=0.5, dedup=False))
    assert again["val_tokens"] == again2["val_tokens"]
    assert again["train_tokens"] + again["val_tokens"] == none_val["train_tokens"]


def test_count_only_reads_char_count_without_a_vocab(setup):
    tmp, _, shard = setup
    st = tp.process_file(_job(shard, tmp / "c", None, dedup=False, count_only=True))
    assert st["chars"] == sum(len(d[2]) for d in DOCS) and st["docs"] == 4
    assert st["per_domain"]["math"]["chars"] == 2 * len(DOCS[1][2])


def test_min_chars_filter_and_missing_text_column(setup):
    tmp, vocab, shard = setup
    st = tp.process_file(_job(shard, tmp / "m", vocab, dedup=False, min_chars=60))
    assert st["short_dropped"] >= 1
    bad = tmp / "bad.parquet"
    pq.write_table(pa.table({"name": ["x"]}), bad)
    with pytest.raises(ValueError, match="no 'text' column"):
        tp.process_file(_job(bad, tmp / "b", vocab))


def test_v4_schema_without_text_column(setup):
    import json as _json
    tmp, vocab, _ = setup
    props = [_json.dumps({"code_content": DOCS[0][2]}), _json.dumps({"question": "What is 2+2?", "answer": "4"}),
             _json.dumps({"other": 1}), "not json"]
    shard = tmp / "v4.parquet"
    pq.write_table(pa.table({"entity_id": ["e1", "e2", "e3", "e4"], "domain": ["code", "qa", "x", "y"],
                             "description": ["d1", "d2", "fallback body", "bad props body"], "properties": props}), shard)
    assert tp.v4_text("d", props[0]) == DOCS[0][2]
    assert tp.v4_text("d", props[1]) == "Question: What is 2+2?\n\nAnswer: 4"
    assert tp.v4_text("fallback", props[2]) == "fallback" and tp.v4_text("bad", props[3]) == "bad"
    cad = _json.dumps({"cadquery_code": "import cadquery as cq", "step_file_snippet": "ISO-10303-21;", "qa_pairs": "[Q]"})
    assert tp.v4_text("A part", cad) == "A part\n\nimport cadquery as cq\n\nISO-10303-21;\n\n[Q]"
    cnt = tp.process_file(_job(shard, tmp / "c4", None, dedup=False, count_only=True))
    assert cnt["docs"] == 4 and cnt["chars"] == len(DOCS[0][2]) + len("Question: What is 2+2?\n\nAnswer: 4") + len("fallback body") + len("bad props body")
    st = tp.process_file(_job(shard, tmp / "o4", vocab, dedup=False))
    tok = BPETokenizer.from_file(str(vocab))
    texts = [DOCS[0][2], "Question: What is 2+2?\n\nAnswer: 4", "fallback body", "bad props body"]
    assert st["train_tokens"] + st["val_tokens"] == sum(len(tok.encode(t, allowed_special=set())) + 1 for t in texts)


def test_v4_text_rule_covers_every_field_family():
    import json as J
    v = tp.v4_text
    # 1. code and documentation
    assert v("one line", J.dumps({"doc_content": "  Full manual page.  "})) == "Full manual page."
    # 2. Q&A: options and explanation kept, boilerplate explanation dropped
    qa = J.dumps({"question": "Pick one", "answer": "B", "options": ["a1", "b2"], "explanation": "Because b2."})
    assert v("d", qa) == "Question: Pick one\n\nOptions:\n- a1\n- b2\n\nAnswer: B\n\nExplanation: Because b2."
    assert v("d", J.dumps({"question": "Q", "answer": "A", "options": [], "explanation": "Source origin: orca_math"})) == "Question: Q\n\nAnswer: A"
    assert v("d", J.dumps({"question": "Q", "answer": "A", "options": J.dumps(["x", "y"])})) == "Question: Q\n\nOptions:\n- x\n- y\n\nAnswer: A"
    # 3a. DeepCAD instruction pair
    assert v("d", J.dumps({"objective_prompt": "Make a cube", "sketch_extrude_completion": "sketch(); extrude()"})) == \
        "Objective: Make a cube\n\nCompletion:\nsketch(); extrude()"
    # 3b. STEP snippet without CadQuery code is kept; structured QA pairs (list of dicts, either key style) are kept
    assert v("A part", J.dumps({"step_file_snippet": "ISO-10303-21;"})) == "A part\n\nISO-10303-21;"
    pairs = J.dumps({"cadquery_code": "x = 1", "qa_pairs": [{"question": "How many faces?", "answer": "6"}, {"q": "Edges?", "a": "12"}]})
    assert v("A part", pairs) == "A part\n\nx = 1\n\nQ: How many faces?\nA: 6\n\nQ: Edges?\nA: 12"
    # 4. nothing usable -> description; properties may already be a dict
    assert v("only desc", J.dumps({"stars": 3})) == "only desc" and v("d", {"code_content": "x"}) == "x"


def test_row_group_splitting_gives_identical_merged_tokens(setup):
    tmp, vocab, _ = setup
    texts = [f"document number {i} about mitochondria and ATP and the number {i * 7}" for i in range(300)]
    big = tmp / "big.parquet"
    pq.write_table(pa.table({"doc_id": [f"d{i}" for i in range(300)], "domain": ["bio"] * 300, "text": texts}), big,
                   row_group_size=50)
    assert pq.ParquetFile(big).metadata.num_row_groups == 6
    base = ["--vocab", str(vocab), "--workers", "2", "--val-frac", "0"]
    assert tp.main([str(big), "--out", str(tmp / "whole"), "--chunk-mb", "100000", *base]) == 0
    import json
    m_whole = json.loads((tmp / "whole" / "manifest.json").read_text())
    assert m_whole["jobs"] == 1
    # force one job per row group by shrinking the chunk target below one row group's size
    assert tp.main([str(big), "--out", str(tmp / "tiny"), "--chunk-mb", "0.0001", *base]) == 0
    m_tiny = json.loads((tmp / "tiny" / "manifest.json").read_text())
    assert m_tiny["jobs"] == 6 and m_tiny["train_tokens"] == m_whole["train_tokens"]
    assert (tmp / "tiny" / "train.bin").read_bytes() == (tmp / "whole" / "train.bin").read_bytes()   # same order, same bytes


def test_inputs_with_the_same_file_name_do_not_overwrite_each_other(setup):
    tmp, vocab, _ = setup
    for sub, text in (("a", "alpha document about cells"), ("b", "beta document about stars")):
        (tmp / sub).mkdir()
        pq.write_table(pa.table({"doc_id": ["1"], "domain": [sub], "text": [text]}), tmp / sub / "part-0.parquet")
    assert tp.main([str(tmp / "a" / "*.parquet"), str(tmp / "b" / "*.parquet"), "--out", str(tmp / "o"),
                    "--vocab", str(vocab), "--workers", "1", "--val-frac", "0"]) == 0
    import json
    m = json.loads((tmp / "o" / "manifest.json").read_text())
    assert m["jobs"] == 2 and set(m["per_domain"]) == {"a", "b"} and m["docs"] == 2


def test_lone_surrogates_in_json_properties_do_not_crash_tokenization(setup):
    tmp, vocab, _ = setup
    import json as _json
    props = r'{"code_content": "x = \ud800 1  # broken escape in the source file"}'
    assert _json.loads(props)["code_content"].count("\ud800") == 1
    shard = tmp / "sur.parquet"
    pq.write_table(pa.table({"entity_id": ["e"], "domain": ["code"], "description": ["d"], "properties": [props]}), shard)
    st = tp.process_file(_job(shard, tmp / "o", vocab, dedup=False))
    assert st["docs"] == 1 and st["train_tokens"] > 0
    assert tp.clean_text("a\ud800b") == "a\ufffdb" and tp.clean_text("fine") == "fine"


def test_merge_bins_writes_a_valid_file(setup):
    tmp, vocab, shard = setup
    tp.process_file(_job(shard, tmp / "a", vocab, dedup=False))
    p = str(tmp / "a" / "s0.train.bin")
    n = tp.merge_bins([p, p], str(tmp / "merged.bin"), 300, 299, 0)
    h = read_header(str(tmp / "merged.bin"))
    assert n == h.total_tokens == 2 * read_header(p).total_tokens


def test_main_end_to_end_manifest(setup):
    tmp, vocab, shard = setup
    assert tp.main([str(shard), "--out", str(tmp / "e"), "--vocab", str(vocab), "--workers", "1", "--val-frac", "0"]) == 0
    import json
    man = json.loads((tmp / "e" / "manifest.json").read_text())
    assert man["tokenizer_sha256"] == BPETokenizer.file_sha256(str(vocab))
    assert read_header(str(tmp / "e" / "train.bin")).total_tokens == man["train_tokens"]


def test_rerun_after_delete_shards_keeps_the_merged_files(setup):
    tmp, vocab, shard = setup
    out = tmp / "ds"
    args = [str(shard), "--out", str(out), "--vocab", str(vocab), "--workers", "1", "--val-frac", "0.5", "--delete-shards"]
    assert tp.main(args) == 0
    first = {s: (out / f"{s}.bin").read_bytes() for s in ("train", "val")}
    assert not (out / "s0.train.bin").exists()
    assert tp.main(args) == 0                     # the same command again: shards are rebuilt, nothing is lost
    assert {s: (out / f"{s}.bin").read_bytes() for s in ("train", "val")} == first


def test_a_failed_merge_leaves_the_existing_output_alone(setup):
    tmp, vocab, shard = setup
    st = tp.process_file(_job(shard, tmp / "m", vocab))
    out = tmp / "m" / "merged.bin"
    assert tp.merge_bins([str(tmp / "m" / "s0.train.bin")], str(out), 300, 299, 0) == st["train_tokens"]
    before = out.read_bytes()
    with pytest.raises(FileNotFoundError):
        tp.merge_bins([str(tmp / "m" / "missing.train.bin")], str(out), 300, 299, 0)
    assert out.read_bytes() == before and not Path(str(out) + ".tmp").exists()


def test_copies_with_different_ids_stay_on_one_side(tmp_path, setup):
    _, vocab, _ = setup
    text = "The same paragraph reached the corpus twice under different identifiers, from two sources."
    shard = tmp_path / "copies.parquet"
    pq.write_table(pa.table({"doc_id": [f"id{i}" for i in range(40)], "domain": ["bio"] * 40, "text": [text] * 40,
                             "char_count": [len(text)] * 40}), shard)
    st = tp.process_file(_job(shard, tmp_path / "cp", vocab, val_frac=0.5, dedup=False))
    assert 0 in (st["train_tokens"], st["val_tokens"])  # all 40 copies on the same side
