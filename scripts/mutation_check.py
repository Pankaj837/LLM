"""Mutation check: deliberately break the code and confirm the test-suite notices.

    python scripts/mutation_check.py            # runs every mutant against its target tests (~2-4 min)

Each mutant is applied to a temporary COPY of the repository (the working tree is never modified).
A surviving mutant means a behaviour that nothing tests. ``EQUIVALENT`` mutants change the source but not the
behaviour (documented below) and are expected to survive.
"""
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# (description, file, old, new, tests that must fail)
MUTANTS = [
    ("YaRN logit multiplier inverted", "src/llm/rope.py",
     "return (0.1 * math.log(self.cfg.yarn_scale_factor) + 1.0) ** 2",
     "return 1.0 / (0.1 * math.log(self.cfg.yarn_scale_factor) + 1.0) ** 0.5", ["tests/test_c3_rope_yarn.py"]),
    ("YaRN ramp linear in wavelength again", "src/llm/rope.py",
     "ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0.0, 1.0)",
     "wl = 2 * math.pi / inv_freq; ramp = ((wl - length / cfg.yarn_beta) / (length / cfg.yarn_alpha - length / cfg.yarn_beta)).clamp(0.0, 1.0)",
     ["tests/test_c3_rope_yarn.py"]),
    ("YaRN scale factor ignored", "src/llm/rope.py",
     "return (inv_freq / cfg.yarn_scale_factor) * (1.0 - extrapolation) + inv_freq * extrapolation", "return inv_freq",
     ["tests/test_c3_rope_yarn.py"]),
    ("SFT grader ignores negation", "scripts/sft_verify.py",
     "if _NEGATED_BEFORE.search(clause) or _REJECTED_AFTER.match(after):", "if False:", ["tests/test_sft_scoring.py"]),
    ("SFT grader ignores what the answer sentence says", "scripts/sft_verify.py", "text = text[cues[-1].end():]", "pass",
     ["tests/test_sft_scoring.py"]),
    ("Base model compared with untrained role markers", "scripts/sft_generate.py",
     'init = a.markers == "auto" and not info["fine_tuned"]', "init = False", ["tests/test_sft_scoring.py"]),
    ("Fine-tuned role markers overwritten in the comparison", "scripts/sft_generate.py",
     'init = a.markers == "auto" and not info["fine_tuned"]', 'init = a.markers == "auto"', ["tests/test_sft_scoring.py"]),
    ("Resumed dedup forgets finished inputs", "scripts/tokenize_text.py",
     "seen.update(np.load(hashes_p).tolist())", "pass", ["tests/test_dedup_resume.py"]),
    ("Dedup result reused although an earlier input changed", "scripts/tokenize_text.py",
     '{"earlier": list(earlier)} if a.dedup else {}', "{}", ["tests/test_dedup_resume.py"]),
    ("Dynamic NTK wrong exponent", "src/llm/dynamic_ntk.py",
     "exponent = float(self.head_dim) / float(self.head_dim - 2)", "exponent = float(self.head_dim) / float(self.head_dim)",
     ["tests/test_dynamic_ntk.py"]),
    ("RopeCache key ignores theta", "src/llm/rope_cache.py",
     "key = (seq_len, head_dim, theta, None if inv_freq is None else freq_tag, device, dtype, duplicate)", "key = (seq_len,)",
     ["tests/test_dynamic_ntk.py"]),
    ("Dynamic NTK never activates in RotaryEmbedding", "src/llm/rope.py",
     "if self._ntk is not None and theta != self.cfg.theta_base:", "if False:", ["tests/test_dynamic_ntk.py"]),
    ("Model passes no shared cos/sin", "src/llm/model.py",
     "                rope_cos_sin=rope_cos_sin,\n            )\n", "                rope_cos_sin=None,\n            )\n", ["tests/test_dynamic_ntk.py"]),
    ("Planned context ignores KV-cache capacity", "src/llm/model.py",
     "context_len = kv_caches[0].max_seq_len if kv_caches is not None else seq_len", "context_len = seq_len",
     ["tests/test_dynamic_ntk.py"]),
    ("Uncached decode lets the context grow each step", "src/llm/model.py",
     "logits = self.forward(generated, use_causal_mask=True, rope_context_len=max_total_len)",
     "logits = self.forward(generated, use_causal_mask=True)", ["tests/test_dynamic_ntk.py"]),
    ("GQA groups tiled instead of interleaved", "src/llm/gqa.py",
     "return x.repeat_interleave(n_rep, dim=1)", "return x.repeat(1, n_rep, 1, 1)", ["tests/test_c4_gqa_kvcache.py"]),
    ("GQA causal mask leaks the future", "src/llm/gqa.py",
     "causal_mask = k_idx <= (total_seq_len - seq_len + q_idx)", "causal_mask = k_idx <= (total_seq_len - seq_len + q_idx + 1)",
     ["tests/test_c4_gqa_kvcache.py", "tests/legacy/test_gqa.py"]),
    ("Finished rows keep generating", "src/llm/model.py",
     "finished.unsqueeze(-1), torch.full_like(next_token, eos_token_id), next_token",
     "torch.zeros_like(finished).unsqueeze(-1), torch.full_like(next_token, eos_token_id), next_token", ["tests/test_c6_generation.py"]),
    ("(B,T) attention mask not normalised", "src/llm/model.py",
     "if attention_mask is not None and attention_mask.dim() == 2:", "if False:", ["tests/test_c11_integration.py"]),
    ("Weights initialised at N(0,1)", "src/llm/model.py",
     "nn.init.normal_(module.weight, mean=0.0, std=0.02)\n\n    def forward", "nn.init.normal_(module.weight, mean=0.0, std=1.0)\n\n    def forward",
     ["tests/test_c1_config_blocks.py", "tests/test_train.py"]),
    ("Reward pooling reads the wrong token", "src/llm/reward/reward_model.py",
     "last_idx = lengths - 1 ", "last_idx = lengths - 2 ", ["tests/test_c9_reward_model.py"]),
    ("Checkpoint config check removed", "src/llm/checkpoint.py",
     "if cfg is not None and model_cfg is not None and cfg != model_cfg:", "if False:", ["tests/test_checkpoint.py"]),
    ("Checkpoint metadata not weights_only-safe", "src/llm/checkpoint.py",
     '"torch_version": str(torch.__version__)', '"torch_version": torch.__version__', ["tests/test_checkpoint.py"]),
    ("Bin header 32 bytes", "src/llm/data.py", 'HEADER_FMT = "<IIIIQIQ"', 'HEADER_FMT = "<IIIIQI"', ["tests/test_data_bin.py"]),
    ("Special-token injection via documents", "src/llm/data.py",
     "out.extend(tokenizer.encode(d, allowed_special=set()))", "out.extend(tokenizer.encode(d))", ["tests/test_e2e.py"]),
    ("Near-duplicate filter sampling by position", "src/llm/data.py",
     "return {h for h in hs if h % self.stride == 0}", "return set(list(hs)[::self.stride])", ["tests/test_e2e.py"]),
    ("Weight decay on norm weights", "src/llm/train.py",
     "no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]", "no_decay = []", ["tests/test_train.py"]),
    ("Resume ignores optimizer state", "src/llm/train.py",
     "optimizer.load_state_dict(raw[\"optimizer\"])", "pass", ["tests/test_train.py"]),
    ("Pipeline skips vocabulary-hash check", "src/llm/pipeline.py",
     "checkpoint_path, strict=True, expected_vocab_sha256=BPETokenizer.file_sha256(vocab_path)", "checkpoint_path, strict=True",
     ["tests/test_e2e.py"]),
    ("Prompt EOS injection allowed", "src/llm/pipeline.py",
     "self.tokenizer.encode(prompt, allowed_special=set())", "self.tokenizer.encode(prompt)", ["tests/test_c7_c8_checkpoint_pipeline.py"]),
    ("BPE trainer picks the least frequent pair", "src/llm/bpe_trainer.py",
     (
     '    def key(pair: Tuple[int, int], c: int):\n'
     '        return (-c, vocab[pair[0]], vocab[pair[1]], pair)\n'
     '\n'
     '    blocked_cache: Dict[Tuple[int, int], bool] = {}\n'
     '\n'
     '    def blocked(pair: Tuple[int, int]) -> bool:\n'
     '        if not split_digits:\n'
     '            return False\n'
     '        b = blocked_cache.get(pair)\n'
     '        if b is None:\n'
     '            b = blocked_cache[pair] = bool(_ADJACENT_DIGITS.search(vocab[pair[0]] + vocab[pair[1]]))\n'
     '        return b\n'
     '\n'
     '    heap = [key(p, c) for p, c in pair_count.items() if c >= min_count and not blocked(p)]\n'
     '    heapq.heapify(heap)\n'
     '\n'
     '    while len(vocab) < target and heap:\n'
     '        negc, _, _, pair = heapq.heappop(heap)\n'
     '        c = pair_count.get(pair, 0)\n'
     '        if c != -negc:                                          # stale entry'),
     (
     '    def key(pair: Tuple[int, int], c: int):\n'
     '        return (c, vocab[pair[0]], vocab[pair[1]], pair)   # ascending: least frequent first\n'
     '\n'
     '    blocked_cache: Dict[Tuple[int, int], bool] = {}\n'
     '\n'
     '    def blocked(pair: Tuple[int, int]) -> bool:\n'
     '        if not split_digits:\n'
     '            return False\n'
     '        b = blocked_cache.get(pair)\n'
     '        if b is None:\n'
     '            b = blocked_cache[pair] = bool(_ADJACENT_DIGITS.search(vocab[pair[0]] + vocab[pair[1]]))\n'
     '        return b\n'
     '\n'
     '    heap = [key(p, c) for p, c in pair_count.items() if c >= min_count and not blocked(p)]\n'
     '    heapq.heapify(heap)\n'
     '\n'
     '    while len(vocab) < target and heap:\n'
     '        poppedc, _, _, pair = heapq.heappop(heap)\n'
     '        c = pair_count.get(pair, 0)\n'
     '        if c != poppedc:                                          # stale entry'),
     ["tests/test_bpe_trainer.py"]),
    # --- checkpoint reliability (added 5 Nov 2026) ---
    ("Final ckpt_last.pt written without the validation loss", "src/llm/train.py",
     'final_path = checkpoint("ckpt_last.pt", done, last_val)', 'final_path = checkpoint("ckpt_last.pt", done, None)',
     ["tests/test_checkpoint_reliability.py"]),
    ("Resume forgets the best validation loss", "src/llm/train.py",
     'best_val = float(extra["best_val"])', "pass", ["tests/test_checkpoint_reliability.py"]),
    ("STOP file / signal never stops the run", "src/llm/train.py",
     'want_stop = float(stop_flag["requested"] is not None or (main_rank and os.path.exists(stop_file)))', "want_stop = 0.0",
     ["tests/test_checkpoint_reliability.py"]),
    ("Trained context length not recorded", "src/llm/train.py",
     "        model_cfg.yarn_original_max_position = cfg.seq_len", "        pass", ["tests/test_trained_context.py"]),
    ("Resume forgets the longer trained context", "src/llm/train.py",
     "            model_cfg.yarn_original_max_position = stored_context", "            pass", ["tests/test_trained_context.py"]),
    ("Trained length ignored on load even when NTK uses it", "src/llm/checkpoint.py",
     '        if cfg.rope_mode == model_cfg.rope_mode == "rope":', "        if True:", ["tests/test_trained_context.py"]),
    ("Composite-wall check ignores the conductivities", "scripts/synth_physai.py",
     "k = np.repeat(np.array(ks, float), nper)", "k = np.ones(nper * len(ks))", ["tests/test_synth_physai.py"]),
    ("Carbon steel back in skin-depth problems", "scripts/synth_physai.py",
     ' and s[0] != "carbon steel"', "", ["tests/test_synth_physai.py"]),
    ("Rolling backups never pruned", "src/llm/train.py",
     "        prune_backups(cfg.out_dir, cfg.keep_backups)", "        pass", ["tests/test_checkpoint_reliability.py"]),
    ("--resume auto starts over when no checkpoint can be read", "src/llm/checkpoint.py",
     "    if failed:", "    if False:", ["tests/test_resume_unreadable.py"]),
    ("--resume auto overwrites an unread newest checkpoint", "src/llm/train.py",
     "            os.replace(path, unread)", "            pass", ["tests/test_resume_unreadable.py"]),
    ("--resume auto accepts a corrupt checkpoint", "src/llm/checkpoint.py",
     "            verify_checkpoint(path, need_optimizer=True)\n        except Exception as exc:",
     "            pass\n        except Exception as exc:", ["tests/test_checkpoint_reliability.py"]),
    ("Signal handlers not restored when training raises", "src/llm/train.py",
     "    finally:\n        for sig, handler in old_handlers.items():",
     "    except ZeroDivisionError:\n        for sig, handler in old_handlers.items():",
     ["tests/test_checkpoint_reliability.py"]),
    # --- validation coverage and option order (added 20 Dec 2026) ---
    ("Capped validation reads only the start of the file", "src/llm/train.py",
     "cfg.eval_batches, device, amp_dtype, spread=True)", "cfg.eval_batches, device, amp_dtype)", ["tests/test_validation_coverage.py"]),
    ("Resume compares validation losses of different windows", "src/llm/train.py",
     'extra.get("val_eval") != val_eval', "False", ["tests/test_validation_coverage.py"]),
    ("Option-order test compares letters, not options", "scripts/analyze_checkpoint.py",
     "same_option += a == 3 - b", "same_option += a == b", ["tests/test_analyze_checkpoint.py"]),
]

# Source changes that do not change behaviour (kept for the record; expected to survive):
EQUIVALENT = [
    "DynamicNTK threshold '<=' -> '<': at L == L_orig the scale is exactly 1, so theta = base either way",
    "Cached decode step drops rope_context_len: the default is the KV-cache capacity, which equals the value passed",
]


def main() -> int:
    survivors = []
    for name, rel, old, new, tests in MUTANTS:
        tmp = tempfile.mkdtemp(prefix="mut_")
        dst = os.path.join(tmp, "repo")
        shutil.copytree(REPO, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "runs", "data", "*.pt", ".git"))
        path = os.path.join(dst, rel)
        src = open(path, encoding="utf-8", newline="").read()
        if old not in src:
            print(f"[BAD PATTERN] {name}")
            survivors.append(name + " (pattern not found: update this script)")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        open(path, "w", encoding="utf-8", newline="").write(src.replace(old, new, 1))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", *tests, "-x", "-q", "-o", "addopts=", "-p", "no:cacheprovider"],
                               cwd=dst, capture_output=True, text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                               timeout=90)  # a mutant that hangs (e.g. breaks a heap/loop invariant) must not stall the whole check
        except subprocess.TimeoutExpired:
            print(f"[TIMEOUT ] {name:52s} mutant did not finish in 90s -- fix the mutant or the code", flush=True)
            survivors.append(name + " (timed out; not a clean kill)")
            shutil.rmtree(tmp, ignore_errors=True)
            continue
        killed = r.returncode != 0
        first = next((ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))), "")
        print(f"[{'KILLED  ' if killed else 'SURVIVED'}] {name:52s} {first[:80]}", flush=True)
        if not killed:
            survivors.append(name)
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nmutants: {len(MUTANTS)}  killed: {len(MUTANTS) - len(survivors)}  survived: {len(survivors)}")
    for s in survivors:
        print("  SURVIVOR:", s)
    print("documented equivalent mutants (expected to survive):")
    for e in EQUIVALENT:
        print("  -", e)
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
