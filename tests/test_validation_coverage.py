"""The validation loss logged during training covers the whole validation file, and is only compared with itself."""
import numpy as np
import pytest
import torch

from llm import data
from llm.checkpoint import load_checkpoint, read_checkpoint
from llm.model import TransformerModel
from llm.train import evaluate, train
from test_train import VOCAB, _cfg


def test_capped_validation_is_spread_over_the_whole_file(tmp_path):
    """A validation file joins the domains one after another: a capped validation must not read the first ones only."""
    p = str(tmp_path / "joined.bin")
    data.write_bin(p, np.repeat(np.arange(1, 6), 800), vocab_size=VOCAB, eos_id=VOCAB - 1)
    out = train(_cfg(tmp_path, val_bin=p, seq_len=16, batch_size=2, eval_batches=5, max_steps=2, eval_interval=1))
    model = TransformerModel(out["model_config"]).eval()
    load_checkpoint(out["checkpoint"], model)
    every_domain = {}
    for spread in (False, True):
        seen = []
        hook = model.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        loss = evaluate(model, data.TokenDataset(p, 16), 2, 5, torch.device("cpu"), None, spread=spread)["val_loss"]
        hook.remove()
        every_domain[spread] = (set(torch.cat(seen).unique().tolist()), loss)
    assert every_domain[False][0] == {1} and every_domain[True][0] == {1, 2, 3, 4, 5}
    logged = out["history"][-1]["val_loss"]                                     # the trainer reports the spread one
    assert logged == pytest.approx(every_domain[True][1]) and logged != pytest.approx(every_domain[False][1])


def test_resume_with_other_validation_windows_does_not_compare_the_losses(tmp_path, capsys):
    out = str(tmp_path / "run")
    first = train(_cfg(tmp_path, out_dir=out, max_steps=40, stop_step=20, eval_interval=10))
    old = read_checkpoint(str(tmp_path / "run" / "ckpt_best.pt"))[2]
    assert old["extra"]["val_eval"]["windows"] == 32
    # a best value no model can reach: only a fresh start of the comparison can write ckpt_best.pt again
    raw = torch.load(first["checkpoint"], weights_only=True)
    raw["meta"]["extra"]["best_val"] = 1e-9
    torch.save(raw, first["checkpoint"])
    train(_cfg(tmp_path, out_dir=out, max_steps=40, eval_interval=10, eval_batches=7, resume=first["checkpoint"]))
    assert "not comparable" in capsys.readouterr().out
    kept = read_checkpoint(str(tmp_path / "run" / "ckpt_best_before_step_00000020.pt"))[2]
    assert (kept["step"], kept["val_loss"]) == (old["step"], old["val_loss"])
    new = read_checkpoint(str(tmp_path / "run" / "ckpt_best.pt"))[2]
    assert new["step"] > 20 and new["extra"]["val_eval"]["windows"] == 56
