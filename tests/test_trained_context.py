"""The checkpoint records the length the model was really trained on, and older checkpoints keep working.

The 1p5b / 2b presets accept 4,096 tokens but every 1.5B command trains at 2,048. Dynamic NTK and YaRN start from
``trained_context_len``, so it has to be the second number.
"""
import warnings

import numpy as np
import pytest
import torch
from helpers import small_lm_config

from llm import data
from llm.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from llm.model import TransformerModel
from llm.rope import RotaryEmbedding
from llm.train import TrainConfig, train

VOCAB = 64


def _bin(tmp_path, name, seed):
    p = str(tmp_path / name)
    data.write_bin(p, np.random.RandomState(seed).randint(1, VOCAB, 4000), vocab_size=VOCAB, eos_id=VOCAB - 1)
    return p


def _cfg(tmp_path, **kw):
    base = dict(train_bin=_bin(tmp_path, "train.bin", 0), val_bin=_bin(tmp_path, "val.bin", 1), out_dir=str(tmp_path / "run"),
                preset="tiny", seq_len=32, batch_size=4, max_steps=2, warmup_steps=1, eval_interval=2, eval_batches=1,
                save_interval=1000, log_interval=1, device="cpu", dtype="fp32")
    base.update(kw)
    return TrainConfig(**base)


def _last(tmp_path):
    return str(tmp_path / "run" / "ckpt_last.pt")


def _as_written_before(path):
    """The same checkpoint as the old trainer wrote it: the preset's window (512) as the trained length."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    raw["config"]["yarn_original_max_position"] = 512
    torch.save(raw, path)


def test_a_fresh_run_records_its_sequence_length(tmp_path):
    train(_cfg(tmp_path))
    cfg = read_checkpoint(_last(tmp_path))[1]
    assert cfg.trained_context_len == 32
    assert cfg.max_position_embeddings == 512          # the accepted window is unchanged


def test_dynamic_ntk_starts_at_the_recorded_length():
    cfg = small_lm_config(use_dynamic_ntk=True, max_position_embeddings=256, yarn_original_max_position=32)
    plain = RotaryEmbedding(small_lm_config(max_position_embeddings=256, yarn_original_max_position=32))
    rope = RotaryEmbedding(cfg)

    def sin(module, n):
        return module.get_cos_sin(torch.arange(8).unsqueeze(0), torch.float32, context_len=n)[1]
    same = [torch.allclose(sin(rope, n), sin(plain, n)) for n in (32, 64)]
    assert same == [True, False]


def test_a_checkpoint_of_the_old_trainer_still_resumes(tmp_path, capsys):
    train(_cfg(tmp_path))
    _as_written_before(_last(tmp_path))
    train(_cfg(tmp_path, max_steps=4, resume="auto"))
    _, cfg, meta, _ = read_checkpoint(_last(tmp_path))
    assert meta["step"] == 4
    assert cfg.trained_context_len == 512              # what is stored is kept, not guessed
    assert "kept 512" in capsys.readouterr().out


@pytest.mark.parametrize("first,second,expected", [(32, 64, 64), (64, 32, 64)])
def test_the_longest_sequence_length_of_a_run_is_kept(tmp_path, first, second, expected):
    train(_cfg(tmp_path, seq_len=first))
    train(_cfg(tmp_path, seq_len=second, max_steps=4, resume="auto"))
    assert read_checkpoint(_last(tmp_path))[1].trained_context_len == expected


def test_an_explicit_value_is_not_overwritten(tmp_path):
    train(_cfg(tmp_path, model_overrides={"yarn_original_max_position": 100}))
    assert read_checkpoint(_last(tmp_path))[1].trained_context_len == 100


def test_loading_still_refuses_a_different_length_when_the_model_uses_it(tmp_path):
    path = str(tmp_path / "m.pt")
    kw = dict(use_dynamic_ntk=True, max_position_embeddings=256)
    stored = small_lm_config(yarn_original_max_position=64, **kw)
    save_checkpoint(path, TransformerModel(stored), stored)
    with pytest.raises(ValueError, match="yarn_original_max_position"):
        load_checkpoint(path, TransformerModel(small_lm_config(yarn_original_max_position=32, **kw)))


def test_loading_still_refuses_other_differences(tmp_path):
    path = str(tmp_path / "m.pt")
    stored = small_lm_config(yarn_original_max_position=64)
    save_checkpoint(path, TransformerModel(stored), stored)
    with pytest.raises(ValueError, match="rms_norm_eps") as err:
        load_checkpoint(path, TransformerModel(small_lm_config(yarn_original_max_position=32, rms_norm_eps=1e-5)))
    assert "yarn_original_max_position" not in str(err.value)


def test_generation_warns_beyond_the_trained_length_only():
    model = TransformerModel(small_lm_config(max_position_embeddings=256, yarn_original_max_position=16)).eval()
    ids = torch.ones(1, 10, dtype=torch.long)
    with pytest.warns(UserWarning, match="16 tokens the model was trained on"):
        model.generate(ids, max_new_tokens=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.generate(ids, max_new_tokens=6)
