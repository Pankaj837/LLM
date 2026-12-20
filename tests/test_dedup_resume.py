"""scripts/tokenize_text.py --dedup when a build is interrupted, resumed or run again with a changed input."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tokenize_text as tt  # noqa: E402
from llm.bpe_trainer import train_bpe, write_tok  # noqa: E402
from llm.data import read_tokens  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402

LINES = [
    "Let x be a real number. Then x squared is never negative.",
    "The mitochondria produce ATP through oxidative phosphorylation.",
    "def add(a, b): return a + b  # adds two numbers",
]


class _InProcess:
    """Stands in for the process pool: the pool itself is covered by test_tokenize_text.py and takes seconds to start."""

    def __init__(self, max_workers, initializer, initargs):
        initializer(*initargs)

    def submit(self, fn, batch):
        value = fn(batch)
        return type("Done", (), {"result": lambda self: value})()

    def shutdown(self):
        pass


@pytest.fixture
def vocab(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "ProcessPoolExecutor", _InProcess)
    p = tmp_path / "v.tok"
    write_tok(train_bpe(LINES * 30, 300), str(p))
    return p


def _expected(vocab, texts):
    tok = BPETokenizer.from_file(str(vocab))
    return [i for t in texts for i in tok.encode(t, allowed_special=set()) + [tok.eos_id]]


def _run(tmp_path, inputs, vocab, *extra):
    out = tmp_path / "out"
    assert tt.main([*inputs, "--out", str(out), "--vocab", str(vocab), "--workers", "2", "--val-frac", "0", *extra]) == 0
    return out


def _tokens(out, which="train"):
    return read_tokens(str(out / f"{which}.bin"), mmap=False)[1].tolist()


def test_dedup_remembers_finished_inputs_when_a_build_is_resumed(tmp_path, vocab):
    (tmp_path / "a.txt").write_text(LINES[0] + "\n" + LINES[1] + "\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text(LINES[0] + "\n" + LINES[2] + "\n", encoding="utf-8")
    a, b = f"x={tmp_path / 'a.txt'}", f"y={tmp_path / 'b.txt'}"
    out = _run(tmp_path, [a], vocab, "--dedup")                             # the build stopped after its first input
    stamp = (out / "x.a.train.bin").stat().st_mtime_ns
    _run(tmp_path, [a, b], vocab, "--dedup")
    assert (out / "x.a.train.bin").stat().st_mtime_ns == stamp               # not computed again
    assert _tokens(out) == _expected(vocab, LINES)                           # LINES[0] once, as in an uninterrupted run
    assert json.loads((out / "manifest.json").read_text())["dup_dropped"] == 1


def test_dedup_recomputes_later_inputs_when_an_earlier_one_changes(tmp_path, vocab):
    (tmp_path / "a.txt").write_text(LINES[0] + "\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text(LINES[0] + "\n" + LINES[2] + "\n", encoding="utf-8")
    ins = [f"x={tmp_path / 'a.txt'}", f"y={tmp_path / 'b.txt'}"]
    out = _run(tmp_path, ins, vocab, "--dedup")
    (tmp_path / "a.txt").write_text(LINES[1] + " It changed.\n", encoding="utf-8")
    _run(tmp_path, ins, vocab, "--dedup")                                   # LINES[0] is now only in b: it must come back
    assert _tokens(out) == _expected(vocab, [LINES[1] + " It changed.", LINES[0], LINES[2]])
