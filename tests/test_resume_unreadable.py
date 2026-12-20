"""``--resume auto`` must never destroy a checkpoint it could not read: the file may be healthy and the drive only briefly unavailable."""
import os
import shutil

import pytest

import llm.checkpoint as C
from llm.checkpoint import find_latest_checkpoint, read_checkpoint
from llm.train import train

from test_train import _cfg


def _bytes(path):
    with open(path, "rb") as f:
        return f.read()


def _fail_to_read(monkeypatch, *names):
    """Reading these files (all files if none is named) fails as on a drive that is not ready."""
    real = C.verify_checkpoint

    def verify(path, **kw):
        if not names or os.path.basename(path) in names:
            raise OSError("drive not ready")
        return real(path, **kw)

    monkeypatch.setattr(C, "verify_checkpoint", verify)


def test_resume_auto_stops_when_checkpoints_exist_but_none_can_be_read(tmp_path, monkeypatch):
    out = str(tmp_path / "r")
    train(_cfg(tmp_path, out_dir=out, max_steps=12, eval_interval=1000, save_interval=6))
    files = {n: _bytes(os.path.join(out, n)) for n in os.listdir(out)}
    assert {"ckpt_last.pt", "ckpt_best.pt", "ckpt_step_00000006.pt"} <= set(files)
    with monkeypatch.context() as m:
        _fail_to_read(m)
        with pytest.warns(UserWarning, match="skipping unusable"), pytest.raises(RuntimeError, match="none can be used") as e:
            train(_cfg(tmp_path, out_dir=out, max_steps=4, eval_interval=1000, resume="auto"))
    assert "ckpt_last.pt" in str(e.value) and "drive not ready" in str(e.value)
    assert {n: _bytes(os.path.join(out, n)) for n in os.listdir(out)} == files      # nothing was touched
    assert read_checkpoint(find_latest_checkpoint(out))[2]["step"] == 12              # the next try works


def test_resuming_from_a_backup_keeps_the_newer_file_that_could_not_be_read(tmp_path, monkeypatch):
    out = str(tmp_path / "r")
    train(_cfg(tmp_path, out_dir=out, max_steps=12, eval_interval=1000, save_interval=6))
    newest = _bytes(os.path.join(out, "ckpt_last.pt"))
    with monkeypatch.context() as m:
        _fail_to_read(m, "ckpt_last.pt")
        with pytest.warns(UserWarning, match="skipping unusable"):
            r = train(_cfg(tmp_path, out_dir=out, max_steps=10, eval_interval=1000, save_interval=2, resume="auto"))
    assert r["step"] == 10 and read_checkpoint(os.path.join(out, "ckpt_last.pt"))[2]["step"] == 10
    assert _bytes(os.path.join(out, "ckpt_last_unread_00000006.pt")) == newest        # step 12, byte for byte


def test_a_folder_without_checkpoints_still_starts_fresh(tmp_path):
    assert find_latest_checkpoint(str(tmp_path)) is None
    shutil.rmtree(tmp_path / "never_created", ignore_errors=True)
    assert find_latest_checkpoint(str(tmp_path / "never_created")) is None
