"""Reference language-model trainer (next-token prediction on ``.bin`` token files).

    python -m llm.train --train-bin data/train.bin --val-bin data/val.bin --vocab data/vocab.tok \
        --out runs/base --preset base --max-steps 20000 --batch-size 32 --seq-len 512

Design choices (kept deliberately conventional so results are comparable across runs):
  * AdamW(betas=(0.9, 0.95)), weight decay only on >=2-D tensors (not on norm weights).
  * Linear warmup, then cosine decay to ``min_lr_ratio * lr``.
  * Global-norm gradient clipping (1.0); gradient accumulation for large effective batches.
  * bf16 autocast on CUDA when supported (parameters and optimizer state stay fp32).
  * Batches are a pure function of (seed, step, micro-step), so a resumed run reproduces
    the uninterrupted run exactly.
  * Checkpoints carry config, step, losses and the vocabulary hash (see ``checkpoint.py``).
Training fails fast on a non-finite loss.

Reliability (what makes a long or pre-emptible run safe):
  * ``ckpt_last.pt`` is written every ``--save-interval`` steps, after every evaluation, on the final step and on a
    graceful stop; it always carries the latest validation loss. Writes are atomic (temp file, then rename).
  * The previous ``ckpt_last.pt`` is kept as ``ckpt_step_<step>.pt`` (rolling backups; ``--keep-backups`` newest kept).
  * ``--resume auto`` continues from the newest checkpoint in ``--out`` that opens cleanly (corrupt or truncated files are
    skipped); with none present it starts fresh. The best validation loss so far is restored, so a resumed run cannot
    overwrite ``ckpt_best.pt`` with a worse model. If validation now uses other windows (another file, batch size or number of
    batches), the old value is not comparable: the old best file is renamed and the best is tracked afresh.
  * Ctrl-C, SIGTERM (and SIGBREAK on Windows) or a file named ``STOP`` in ``--out`` finish the current step, write
    ``ckpt_last.pt`` and exit; a hard kill loses at most ``--save-interval`` steps.

Multi-GPU: launch with ``torchrun --nproc_per_node=N -m llm.train ...`` (DistributedDataParallel, one process per
GPU). ``--batch-size`` is PER RANK; every rank draws different batches, gradients are averaged, only rank 0 logs,
evaluates and writes checkpoints. A world-size-N run with accumulation 1 matches a single process with accumulation N.
"""
from __future__ import annotations

import argparse
import contextlib
import platform
import signal
import subprocess
import sys
from datetime import timedelta
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .checkpoint import find_latest_checkpoint, load_checkpoint, prune_backups, read_checkpoint, save_checkpoint
from .data import MixtureDataset, TokenDataset
from .model import TransformerModel
from .model_config import ModelConfig
from .tokenizer import BPETokenizer

PRESETS: Dict[str, Dict[str, Any]] = {
    "base": {},   # ModelConfig() defaults: 51.5M parameters
    "small": dict(hidden_dim=256, num_query_heads=8, num_kv_heads=2, head_dim=32, intermediate_dim=704,
                  num_layers=6, max_position_embeddings=512, yarn_original_max_position=512),   # ~6M params
    "tiny": dict(hidden_dim=128, num_query_heads=4, num_kv_heads=2, head_dim=32, intermediate_dim=352,
                 num_layers=4, max_position_embeddings=512, yarn_original_max_position=512),
    # Budget-sized models (vocab 32000, 2K context): what a few hundred rupees of H100 time can train compute-optimally
    "100m": dict(hidden_dim=768, num_query_heads=12, num_kv_heads=4, head_dim=64, intermediate_dim=2048,
                 num_layers=12, max_position_embeddings=2048, yarn_original_max_position=2048),    # 100.1M
    "300m": dict(hidden_dim=1024, num_query_heads=16, num_kv_heads=4, head_dim=64, intermediate_dim=2816,
                 num_layers=24, max_position_embeddings=2048, yarn_original_max_position=2048),    # 303.4M
    # Scale-up targets (llm update.pdf): 32 layers, d=2048, 16 query / 4 KV heads, 32K vocab, 4K context
    # (YaRN extends it later). 4K is the window the model accepts; the length it is TRAINED at is --seq-len, and the trainer
    # records that in the checkpoint. Parameter counts with tied embeddings and vocab 32000:
    "1p5b": dict(hidden_dim=2048, num_query_heads=16, num_kv_heads=4, head_dim=128, intermediate_dim=5632,
                 num_layers=32, max_position_embeddings=4096, yarn_original_max_position=4096),   # 1.509B
    "2b": dict(hidden_dim=2048, num_query_heads=16, num_kv_heads=4, head_dim=128, intermediate_dim=8192,
               num_layers=32, max_position_embeddings=4096, yarn_original_max_position=4096),     # 2.012B
}


@dataclass
class TrainConfig:
    train_bin: str = ""
    train_mix: Optional[List[str]] = None  # ["path.bin=weight", ...]: weighted domains instead of one train_bin
    val_bin: Optional[str] = None
    vocab: Optional[str] = None            # .tok file; only its hash is recorded
    out_dir: str = "runs/default"
    preset: str = "base"
    seq_len: int = 256
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 1000
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    save_interval: int = 500
    save_on_eval: bool = True              # also write ckpt_last.pt after every evaluation
    keep_backups: int = 2                  # rolling ckpt_step_<step>.pt backups of earlier ckpt_last.pt to keep (0 = none)
    log_interval: int = 10
    seed: int = 0
    device: str = "auto"
    dtype: str = "auto"                    # auto | fp32 | bf16
    resume: Optional[str] = None           # checkpoint path, or "auto" = newest valid checkpoint in out_dir (fresh start if none)
    stop_step: Optional[int] = None        # exit early (e.g. time-limited job) WITHOUT changing the LR schedule
    model_overrides: Dict[str, Any] = field(default_factory=dict)


def run_info() -> Dict[str, Any]:
    """What produced a run: code commit, library versions, hardware. Written next to the metrics so any result can be reproduced."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=10).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", here], cwd=here, capture_output=True, text=True, timeout=10).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty, "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "host": platform.node(), "platform": platform.platform()}


def parse_mix(items: List[str]) -> List[Any]:
    """["a.bin=0.4", "b.bin=0.1"] -> [("a.bin", 0.4), ("b.bin", 0.1)] (the weight follows the LAST '=')."""
    out = []
    for it in items:
        path, sep, w = it.rpartition("=")
        if not sep or not path:
            raise ValueError(f"--train-mix expects PATH=WEIGHT, got {it!r}")
        out.append((path, float(w)))
    return out


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate for optimizer step ``step`` (0-based)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.lr * cfg.min_lr_ratio
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


def resolve_device(name: str) -> torch.device:
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def resolve_dtype(name: str, device: torch.device) -> Optional[torch.dtype]:
    if name == "fp32":
        return None
    if name == "bf16" or (name == "auto" and device.type == "cuda" and torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return None


def loss_fn(model: TransformerModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))


@torch.no_grad()
def evaluate(model: TransformerModel, ds: TokenDataset, batch_size: int, max_batches: int,
             device: torch.device, amp_dtype: Optional[torch.dtype], spread: bool = False) -> Dict[str, float]:
    """Mean next-token cross-entropy over deterministic non-overlapping windows, and perplexity.

    When ``max_batches`` is less than the whole file, the first windows are used, or with ``spread=True`` windows at even
    distances over the file. Training uses ``spread``: its validation file joins several domains one after another, and the
    first windows would cover the first domains only.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for x, y in ds.sequential_batches(batch_size, max_batches, device, spread=spread):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            total += loss_fn(model, x, y).item() * x.numel()
        count += x.numel()
    model.train(was_training)
    loss = total / max(count, 1)
    return {"val_loss": loss, "val_ppl": math.exp(min(loss, 50.0))}


def train(cfg: TrainConfig) -> Dict[str, Any]:
    """Run training; returns ``{"history": [...], "final": {...}, "checkpoint": path}``."""
    if cfg.preset not in PRESETS:
        raise ValueError(f"unknown preset {cfg.preset!r}; choose from {sorted(PRESETS)}")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0")) if world > 1 else 0
    main_rank = rank == 0
    if world > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        use_cuda = cfg.device in ("auto", "cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
        # long timeout: rank 0 alone writes multi-GB checkpoints / runs evaluation while the others wait at the next collective
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", timeout=timedelta(minutes=60))
    else:
        device = resolve_device(cfg.device)
    try:
        return _train(cfg, device, amp_dtype=resolve_dtype(cfg.dtype, device), world=world, rank=rank, main_rank=main_rank)
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def _train(cfg: TrainConfig, device: torch.device, amp_dtype: Optional[torch.dtype], world: int, rank: int,
           main_rank: bool) -> Dict[str, Any]:
    if main_rank:
        os.makedirs(cfg.out_dir, exist_ok=True)
    if world > 1:
        dist.barrier()

    train_ds = MixtureDataset(parse_mix(cfg.train_mix), cfg.seq_len) if cfg.train_mix else TokenDataset(cfg.train_bin, cfg.seq_len)
    model_cfg = ModelConfig(**{**PRESETS[cfg.preset], "vocab_size": train_ds.header.vocab_size, **cfg.model_overrides})
    if cfg.seq_len > model_cfg.max_position_embeddings:
        raise ValueError(f"seq_len {cfg.seq_len} exceeds max_position_embeddings {model_cfg.max_position_embeddings}")
    record_context = model_cfg.rope_mode == "rope" and "yarn_original_max_position" not in cfg.model_overrides
    if record_context:          # Dynamic NTK / YaRN later start from the length the model really saw, not from the preset's window
        model_cfg.yarn_original_max_position = cfg.seq_len
    val_ds = TokenDataset(cfg.val_bin, cfg.seq_len, model_cfg.vocab_size) if cfg.val_bin else None
    vocab_sha = BPETokenizer.file_sha256(cfg.vocab) if cfg.vocab else None

    torch.manual_seed(cfg.seed)
    model = TransformerModel(model_cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    # What the validation loss is measured on. Losses measured on different windows must not be compared.
    val_eval = None
    if val_ds is not None:
        total = val_ds.n_windows()
        val_eval = {"file_tokens": val_ds.header.total_tokens, "seq_len": cfg.seq_len,
                    "windows": min(total, cfg.batch_size * cfg.eval_batches), "windows_in_file": total, "spread": True}
    start_step = 0
    best_val = float("inf")
    last_val: Optional[float] = None
    resume_path = cfg.resume
    if resume_path == "auto":
        resume_path = find_latest_checkpoint(cfg.out_dir)
        if main_rank:
            print("[train] --resume auto: " + (f"continuing from {resume_path}" if resume_path
                                              else "no checkpoint in out_dir, starting fresh"), flush=True)
    if resume_path:
        info = load_checkpoint(resume_path, model, expected_vocab_sha256=vocab_sha)
        stored_context = info.get("trained_context_len")
        if record_context and stored_context and stored_context > cfg.seq_len:
            model_cfg.yarn_original_max_position = stored_context       # earlier steps may have used longer sequences
            if main_rank:
                print(f"[train] the checkpoint records a trained context of {stored_context} tokens, this run uses {cfg.seq_len}: kept "
                      f"{stored_context}. Checkpoints written before 20 Dec 2026 recorded the preset's window instead.", flush=True)
        _, _, _, raw = read_checkpoint(resume_path)
        if "optimizer" not in raw:
            raise ValueError("resume checkpoint has no optimizer state")
        optimizer.load_state_dict(raw["optimizer"])
        start_step = int(info["step"])
        extra = info.get("extra") or {}
        if extra.get("best_val") is not None:
            best_val = float(extra["best_val"])
        last_val = info.get("val_loss")
        if val_eval is not None and best_val < float("inf") and extra.get("val_eval") != val_eval:
            if main_rank:
                best_path = os.path.join(cfg.out_dir, "ckpt_best.pt")
                kept = os.path.join(cfg.out_dir, f"ckpt_best_before_step_{start_step:08d}.pt")
                moved = os.path.exists(best_path)
                if moved:
                    os.replace(best_path, kept)
                print(f"[train] validation is measured on different windows than before: the old best loss {best_val:.4f} is not "
                      "comparable, so the best checkpoint is tracked afresh" + (f" (old one kept as {kept})" if moved else ""), flush=True)
            best_val = float("inf")
    model.train()
    # every rank holds the full model; DDP averages gradients (identical start: same seed / same checkpoint)
    fwd_model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else model

    n_params = sum(p.numel() for p in model.parameters())
    if main_rank:
        print(f"[train] device={device} world={world} amp={amp_dtype} params={n_params/1e6:.2f}M vocab={model_cfg.vocab_size} "
              f"train_tokens={train_ds.header.total_tokens:,} steps {start_step}->{cfg.max_steps}", flush=True)
        tokens_per_step = cfg.batch_size * cfg.grad_accum * cfg.seq_len * world
        planned = tokens_per_step * (min(cfg.max_steps, cfg.stop_step or cfg.max_steps) - start_step)
        print(f"[train] {tokens_per_step:,} tokens per optimizer step, {planned:,} tokens planned "
              f"({planned / max(train_ds.header.total_tokens, 1):.2f} passes over the data)", flush=True)
        if val_eval is not None:
            print(f"[train] each validation uses {val_eval['windows']:,} of {val_eval['windows_in_file']:,} windows, spread evenly "
                  "over the file", flush=True)
        if isinstance(train_ds, MixtureDataset):
            for path, ep in zip(train_ds.paths, train_ds.epochs(planned)):
                print(f"[train]   {os.path.basename(path)}: {ep:.2f} epochs" + ("  <-- repeated more than 4x" if ep > 4 else ""), flush=True)
        with open(os.path.join(cfg.out_dir, "train_config.json"), "w", encoding="utf-8") as f:
            json.dump({"train": asdict(cfg), "model": model_cfg.to_dict(), "world_size": world, "run_info": run_info()}, f, indent=2)

    metrics_path = os.path.join(cfg.out_dir, "metrics.jsonl")
    history: List[Dict[str, Any]] = []
    last_loss: Optional[float] = None
    t0, tokens_seen = time.time(), 0
    gen = torch.Generator()

    saved_last_step: Optional[int] = start_step if resume_path and os.path.basename(resume_path) == "ckpt_last.pt" else None
    last_val_step: Optional[int] = None
    # auto-resume skipped ckpt_last.pt because it could not be read; it may still be healthy and is newer than what we resumed from
    skipped_last = cfg.resume == "auto" and resume_path is not None and os.path.basename(resume_path) != "ckpt_last.pt"

    def checkpoint(name: str, step: int, val: Optional[float]) -> str:
        """Write ``name`` atomically. For ``ckpt_last.pt`` the file it replaces becomes a rolling ``ckpt_step_<step>.pt`` backup."""
        nonlocal saved_last_step
        path = os.path.join(cfg.out_dir, name)
        if not main_rank:
            return path
        extra = {"seed": cfg.seed, "preset": cfg.preset, "best_val": None if best_val == float("inf") else best_val,
                 "val_step": last_val_step, "val_eval": val_eval}
        if name != "ckpt_last.pt":
            save_checkpoint(path, model, model_cfg, step=step, train_loss=last_loss, val_loss=val,
                            vocab_sha256=vocab_sha, optimizer=optimizer, extra=extra)
            return path
        staged = path + ".new"
        save_checkpoint(staged, model, model_cfg, step=step, train_loss=last_loss, val_loss=val,
                        vocab_sha256=vocab_sha, optimizer=optimizer, extra=extra)
        if cfg.keep_backups > 0 and os.path.exists(path) and saved_last_step is not None and saved_last_step != step:
            os.replace(path, os.path.join(cfg.out_dir, f"ckpt_step_{saved_last_step:08d}.pt"))
        elif skipped_last and saved_last_step is None and os.path.exists(path):
            unread = os.path.join(cfg.out_dir, f"ckpt_last_unread_{start_step:08d}.pt")
            os.replace(path, unread)
            print(f"[train] the ckpt_last.pt that could not be read was kept as {unread}; delete it once it is not needed", flush=True)
        os.replace(staged, path)
        saved_last_step = step
        prune_backups(cfg.out_dir, cfg.keep_backups)
        return path

    stop_flag = {"requested": None}
    stop_file = os.path.join(cfg.out_dir, "STOP")
    old_handlers: Dict[Any, Any] = {}

    def _request_stop(signum, _frame):
        stop_flag["requested"] = f"signal {signum}"
        signal.signal(signum, old_handlers.get(signum, signal.SIG_DFL))     # a second signal acts normally (force quit)
        if main_rank:
            print(f"[train] signal {signum} received: finishing the current step, then saving ckpt_last.pt and exiting "
                  f"(send it again to quit at once)", flush=True)

    try:
        for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, sig_name):
                sig = getattr(signal, sig_name)
                old_handlers[sig] = signal.signal(sig, _request_stop)
    except ValueError:      # not the main thread (e.g. a test runner thread): no signal handling; the STOP file still works
        pass

    end_step = min(cfg.max_steps, cfg.stop_step) if cfg.stop_step is not None else cfg.max_steps
    done = start_step
    stopped_early = False
    try:
        for step in range(start_step, end_step):
            lr = lr_at(step, cfg)
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro in range(cfg.grad_accum):
                gen.manual_seed(cfg.seed * 1_000_003 + (step * cfg.grad_accum + micro) * world + rank)
                x, y = train_ds.get_batch(cfg.batch_size, gen, device)
                sync = world == 1 or micro == cfg.grad_accum - 1
                with (contextlib.nullcontext() if sync else fwd_model.no_sync()):
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss = loss_fn(fwd_model, x, y) / cfg.grad_accum
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
                    loss.backward()
                step_loss += loss.item()
                tokens_seen += x.numel() * world
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            optimizer.step()
            if world > 1:   # report the mean loss over ranks
                t = torch.tensor(step_loss, device=device)
                dist.all_reduce(t)
                step_loss = t.item() / world
            last_loss = step_loss

            done = step + 1
            record: Dict[str, Any] = {}
            if done % cfg.log_interval == 0 or done == end_step:
                record = {"step": done, "loss": step_loss, "lr": lr, "grad_norm": grad_norm,
                          "tokens_per_s": tokens_seen / max(time.time() - t0, 1e-9)}
                if device.type == "cuda":
                    record["peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
            if main_rank and val_ds is not None and (done % cfg.eval_interval == 0 or done == end_step):
                record.update({"step": done, **evaluate(model, val_ds, cfg.batch_size, cfg.eval_batches, device, amp_dtype, spread=True)})
                last_val, last_val_step = record["val_loss"], done
                if record["val_loss"] < best_val:
                    best_val = record["val_loss"]
                    checkpoint("ckpt_best.pt", done, best_val)
                if cfg.save_on_eval and done != end_step:
                    checkpoint("ckpt_last.pt", done, last_val)
            if record and main_rank:
                history.append(record)
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                print("[train] " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()), flush=True)
            if done % cfg.save_interval == 0 and done != end_step and saved_last_step != done:
                checkpoint("ckpt_last.pt", done, last_val)
            # graceful stop: any rank may have been signalled, so all agree on it before leaving the loop
            want_stop = float(stop_flag["requested"] is not None or (main_rank and os.path.exists(stop_file)))
            if world > 1:
                t = torch.tensor(want_stop, device=device)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                want_stop = t.item()
            if want_stop and done < end_step:
                if main_rank:
                    print(f"[train] stop requested ({stop_flag['requested'] or 'STOP file'}) at step {done}: saving ckpt_last.pt", flush=True)
                    if os.path.exists(stop_file):
                        os.remove(stop_file)
                stopped_early = True
                break

        final_path = checkpoint("ckpt_last.pt", done, last_val)
    finally:
        for sig, handler in old_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, TypeError):
                pass
    return {"history": history, "final": history[-1] if history else {}, "checkpoint": final_path, "model_config": model_cfg,
            "step": done, "stopped_early": stopped_early}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    ap.add_argument("--train-bin", default="", help="one TOK1 file; or use --train-mix")
    ap.add_argument("--train-mix", nargs="+", metavar="PATH=WEIGHT",
                    help="weighted training files, e.g. math.bin=0.3 code.bin=0.2 (weight = share of training tokens)")
    ap.add_argument("--val-bin")
    ap.add_argument("--vocab", help=".tok file (its sha256 is stored in checkpoints)")
    ap.add_argument("--out", dest="out_dir", default=defaults.out_dir)
    ap.add_argument("--preset", default=defaults.preset, choices=sorted(PRESETS))
    for name in ("seq_len", "batch_size", "grad_accum", "max_steps", "warmup_steps", "eval_interval", "eval_batches",
                 "save_interval", "keep_backups", "log_interval", "seed"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("lr", "min_lr_ratio", "weight_decay", "grad_clip"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "bf16"])
    ap.add_argument("--resume", help='checkpoint path, or "auto" for the newest valid checkpoint in --out (fresh start if there is none; an error if '
                                      'checkpoints exist but none can be read)')
    ap.add_argument("--no-save-on-eval", dest="save_on_eval", action="store_false",
                    help="do not write ckpt_last.pt after each evaluation")
    ap.add_argument("--stop-step", type=int, default=None, help="exit early without changing the LR schedule")
    args = ap.parse_args(argv)
    if not args.train_bin and not args.train_mix:
        ap.error("give --train-bin or --train-mix")
    train(TrainConfig(**{k: v for k, v in vars(args).items()}))


if __name__ == "__main__":
    main()
