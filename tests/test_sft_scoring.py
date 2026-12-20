"""What counts as a right answer (scripts/sft_verify.py) and what the base model is when SFT is compared with it (scripts/sft_generate.py)."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sft_generate  # noqa: E402
import sft_verify  # noqa: E402
from llm import sft  # noqa: E402
from llm.bpe_trainer import train_bpe, write_tok  # noqa: E402
from llm.checkpoint import save_checkpoint  # noqa: E402
from llm.model import TransformerModel  # noqa: E402
from helpers import small_lm_config  # noqa: E402
from llm.tokenizer import BPETokenizer  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>"]
MARKERS = SPECIALS[2:]


@pytest.mark.parametrize("response, answer", [
    ("The metal is gold.", "gold"),
    ("It is **Iron**.", "iron"),
    ("The metal is not iron, it is gold.", "gold"),
    ("The answer is not gold but iron.", "iron"),
    ("It isn\u2019t copper; it is iron", "iron"),
    ("It does not rust because gold is noble.", "gold"),
    ("It could be gold. The answer is iron.", "iron"),
    ("Answer:\n\nnoble   gas", "Noble gas"),
    ("The answer is St. Louis.", "St. Louis"),
    ("Iron. Iron is not a noble metal.", "iron"),
    ("The answer is f'(x) = 6x^2 + 4x", "6x^2 + 4x"),
    ("The answer is f'(x) = 6x.", "6x"),
    ("The products are CO2 + H2O", "H2O"),
])
def test_a_given_answer_counts(response, answer):
    assert sft_verify.answer_matches(response, answer)


@pytest.mark.parametrize("response, answer", [
    ("The metal is not iron, it is gold.", "iron"),
    ("It isn\u2019t iron.", "iron"),
    ("It is not made of iron.", "iron"),
    ("Gold rather than iron.", "iron"),
    ("Iron is wrong.", "iron"),
    ("Iron is not the correct answer.", "iron"),
    ("The environment matters.", "iron"),                      # inside another word
    ("It could be iron. The answer is gold.", "iron"),        # the text commits to something else
    ("The answer is gold. Iron would rust.", "iron"),
    ("The answer is f'(x) = 6x^2 + 4x", "6x"),               # only a part of the formula
    ("The answer is f'(x) = 6x^2 + 4x", "4x"),
    ("The answer is f'(x) = 6x^2 + 4x", "6x^2 + 4"),
    ("The answer is f'(x) = 6x^2 - 4x", "6x^2"),
    ("The answer is", "iron"),
    ("", "iron"),
])
def test_mentioning_the_answer_is_not_giving_it(response, answer):
    assert not sft_verify.answer_matches(response, answer)


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("vocab") / "chat.tok")
    text = ["the user asks and the assistant answers for the system"] * 20
    write_tok(train_bpe(text, 300, min_count=1, reserved_specials=len(SPECIALS)), p, specials=SPECIALS)
    return p


def _marker_rows(monkeypatch, tmp_path, vocab, *extra):
    """Run the comparison on a base and a fine-tuned checkpoint with the SAME weights; return what each model used for the role markers."""
    tok = BPETokenizer.from_file(vocab)
    torch.manual_seed(0)
    model = TransformerModel(small_lm_config(vocab_size=tok.n_vocab))
    sha = BPETokenizer.file_sha256(vocab)
    save_checkpoint(str(tmp_path / "base.pt"), model, model.config, step=1, vocab_sha256=sha)
    save_checkpoint(str(tmp_path / "tuned.pt"), model, model.config, step=1, vocab_sha256=sha, extra={"sft": {"mode": "full"}})
    (tmp_path / "p.jsonl").write_text(json.dumps({"prompt": "name a metal", "response": "iron", "answer": "iron"}) + "\n", encoding="utf-8")
    rows = [tok.special_to_id[m] for m in MARKERS]
    used = []

    def fake_generate(model, pids, **kw):
        used.append(model.tok_embeddings.weight.detach()[rows].clone())
        return [], True

    monkeypatch.setattr(sft_generate, "generate_ids", fake_generate)
    out = str(tmp_path / "cmp")
    assert sft_generate.main(["--ckpt", f"base={tmp_path / 'base.pt'}", f"tuned={tmp_path / 'tuned.pt'}", "--vocab", vocab, "--prompts",
                              str(tmp_path / "p.jsonl"), "--out", out, "--device", "cpu", "--dtype", "fp32", *extra]) == 0
    stored = model.tok_embeddings.weight.detach()[rows].clone()
    sft.init_marker_embeddings(model, tok)
    report = json.loads(Path(out + ".json").read_text(encoding="utf-8"))
    return used, stored, model.tok_embeddings.weight.detach()[rows], report, Path(out + ".md").read_text(encoding="utf-8")


def test_the_base_model_gets_the_markers_sft_starts_from_and_a_tuned_one_keeps_its_own(monkeypatch, tmp_path, vocab):
    (base, tuned), stored, started, report, md = _marker_rows(monkeypatch, tmp_path, vocab)
    assert not torch.allclose(stored, started)
    assert torch.allclose(base, started)
    assert torch.equal(tuned, stored)
    assert [r["role_markers"] for r in report["runs"]] == ["started from word embeddings", "as stored"]
    assert "base: started from word embeddings; tuned: as stored" in md


def test_markers_stored_uses_every_file_as_it_is(monkeypatch, tmp_path, vocab):
    (base, tuned), stored, _, report, _ = _marker_rows(monkeypatch, tmp_path, vocab, "--markers", "stored")
    assert torch.equal(base, stored) and torch.equal(tuned, stored)
    assert report["settings"]["markers"] == "stored"
