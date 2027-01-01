# Changelog

## Unreleased
### Fixed (1 Jan 2027, evaluation and data split)
- **The benchmark's "above chance" ignored a length bias.** acc_norm divides by each option's length, and always choosing the longest option scores 27.6% of the multiple-choice questions against the model's 28.7%. `scripts/eval_science.py` now reports that baseline and raw acc per question type, and counts a group as above chance only if its interval is above both chance and the longest option. Corrections in `docs/A100_RUN_RESULT_2026-11-01.md` and `docs/EVAL_REPRODUCTION_2026-11-04.md`.
- **`scripts/tokenize_parquet.py` split train and validation on `doc_id`,** so copies of a document with different ids could land on both sides. It now splits on the text hash (`RULE_VERSION` 5, so finished jobs are recomputed).
- `scripts/check_leakage.py` and the SFT decontamination could never match a window that contains a question's first word, because alone it has no leading space. They now hash only the tokens that are the same inside a document.
- Reward model: text such as `<|endoftext|>` inside the data became a control token; it is now ordinary text.
- SFT forgetting check: it read only the start of merged domain files; it now spreads its windows over the file, as training does.
- CI mutation job installs scipy, so the synthetic-physics tests no longer skip there.
- New tests for each, and for three checks that no test reached: attention uses the YaRN temperature, SFT validation divides by response tokens only, and the LoRA scale is alpha / r.

### Fixed (26 Dec 2026, docs)
- Math, Engineering and Chemistry-v2 checkpoint READMEs and F-32: the training-time validation check read the first 20 batches of `val.bin` in file order (163,840 tokens; 327,680 for Chemistry-v2), not 20 random batches of a few thousand tokens, so its gap to `eval.json` comes from which text it reads, not from sampling noise. Chemistry-v2's internal 2.9615 is the best check (step 2,250); that run overfits after it and the delivered checkpoint is the last step.
- `docs/EVAL_REPRODUCTION_2026-11-04.md` and `scripts/compare_eval.py`: the reference JSON was removed in `049d728`; both now show how to restore it from history.
- `checkpoints/51m_model_run/README.md`: the validation loss has three small upticks, so "monotonically" was not exact.

### Fixed (25 Dec 2026)
- **Reward model swap test ran with dropout on.** `evaluate()` leaves the model in training mode, so `condition_swap_test` scored the pair with dropout active and the scores changed from run to run. It now scores in evaluation mode. Re-measured: the flip is unchanged for FiLM, concat and the ablated model, and the accuracy rows were never affected; `docs/REWARD_MODEL.md` shows the new scores.
- `scripts/tokenize_parquet.py --delete-shards`: running the same command again took the deleted shards as finished, then emptied `train.bin` before failing. A job now counts as finished only if its `.bin` files exist (also in `tokenize_text.py`), and `merge_bins` writes to a temporary file, so a failed merge never destroys the existing output.
- `scripts/dedup_text.py`: two inputs with the same file name in different folders wrote to the same output, and the first one's documents were lost. Clashing names now get a short path hash (as in `dedup_parquet.py`), and an output that would overwrite its own input is refused.
- `scripts/pubmed_to_parquet.py`: a `--limit-docs` quick check wrote the final file name, so a later full run reused the cut-down file. Quick checks now write `<name>.limit<N>.parquet`.
- `scripts/synth_physai.py --docs` wrote up to `workers - 1` extra documents; the total is now exact.
- `native/tokenizer`: when the token budget ran out inside a document, `compile_dataset_to_binary` wrote part of it without its EOS, and `scripts/check_bins.py` rejects such a file. It now stops on a whole document, as the Python tools do. No committed data or result is affected: the published `.bin` files were made by the Python scripts, and the CI run never reaches the budget. `native/README.md` now lists the changes made to the delivered C++ code.
- Tokenizer READMEs: 31,680 merges (ids 256-31,935), not 31,936. `sft.py` docstring: the "before" loss is measured after `init_markers`.
- Tests for each (two new C++ checks: 50/50).

### Fixed (20 Dec 2026)
- **Validation loss during training covered only the first domains.** `val_mix.bin` joins the domains, and `gpu_session.py` left the trainer at 20 batches from its start: 2 of 17 domains in the 100M A100 run, 2 of 20 in the 1.5B pilot (micro-batch 4). `gpu_session.py` now validates on the whole file; `llm.train --eval-batches` below the file size takes evenly spread windows. `val_mix.bin` is also rebuilt when the domains or `--val-cap` change. New losses are not comparable with the old ones, so a resumed run keeps the old `ckpt_best.pt` under another name and tracks the best afresh. `eval_domains.py` is unchanged.
- **The option-order check could not fail.** The benchmark's prompt leaves the options out, so reversing them never changes an answer (recorded: 400 of 400). It stays as a check of the scorer, labelled as such. New `option_order` in `analyze_checkpoint.py` lists the options in the prompt, reverses them, and reports how often the model keeps the same option and how often the same letter. Not run on a trained checkpoint yet.

### Added (17 Nov 2026)
- SFT: `src/llm/sft.py` (chat format with the tokenizer's real `<|system|>/<|user|>/<|assistant|>` markers, response-only loss, full and LoRA training, forgetting check, decoding with repetition controls), `scripts/sft_prepare.py` (checked train/val/test + manifest, decontamination against `evals/`), `scripts/sft_train.py`, `scripts/sft_generate.py` (base vs SFT on identical prompts), `scripts/sft_verify.py`, `scripts/sft_make_verified.py` (examples correct by construction), `scripts/sft_check_run.py` (run gate), role-marker embedding start (measured: markers never occur in pretraining), `tests/test_sft.py` (18 tests), `docs/team/share/ASSIGNMENT_TRACKER_2026-11-17.xlsx`, `docs/SFT_GUIDE_2026-11-17.md`. Not run on the 1.5B model yet.

### Fixed (20 Dec 2026, SFT scoring and dedup on resume)
- `scripts/sft_verify.py`: a text answer counted as correct when the word merely occurred ("The metal is not iron, it is gold" passed for "iron", `6x` passed inside `6x^2 + 4x`). It now needs a whole, non-negated occurrence in the answer sentence. Number answers are unchanged. The same check filters training data in `sft_prepare.py`, so a data set prepared earlier with text answers should be prepared again; text pass rates from before and after this change are not comparable.
- `scripts/sft_generate.py`: the pretraining checkpoint was compared with role markers it had never seen (random embeddings). It now gets the starting embeddings that `sft_train.py` uses; `--markers stored` restores the old behaviour. Base results from before and after are not comparable.
- `scripts/tokenize_text.py --dedup`: inputs finished before an interruption were forgotten on resume, so their duplicates in later inputs were kept. Finished `--dedup` results from before this change are computed again once; results without `--dedup` are still reused.
- `native/tokenizer`: `compile_dataset_to_binary` turned special-token text inside a document (e.g. `<|endoftext|>`) into a control token; it is now ordinary text, as in the Python tools.
- Tests: `tests/test_sft_scoring.py`, `tests/test_dedup_resume.py`, one C++ test, 6 mutants.

### Added (9 Nov 2026)
- `scripts/collect_domain10_openalex.py` (Domain 10 top-up from OpenAlex, CC BY / CC0 only, resumable, PDFs not stored), `configs/pilot_1b.json` (20-domain 1B pilot mix), `docs/team/PILOT_RUN_CHECKLIST_2026-11-09.md` (Gokul's command checklist), `docs/evidence/ravi_sciprog_sha256_2026-11-09.txt`; docs: sciprog verification, Ravi's licence reply checked, ledger owners of Domains 9 and 10.

### Added (11 Nov 2026, late night)
- `docs/evidence/pilot_bins_sha256_2026-11-11.txt` (sha256 of the final 40 pilot files, `sha256sum -c` format) and `pilot_bins_verification_2026-11-11.txt` (whole-file check of every file from the Drive; 15,049,562,800 training tokens). Checklist section C links the two new upload folders.

### Added (11 Nov 2026, night)
- `eng_reasoning` rebuilt from Prabanjan's original text (805.0M tokens, 259,525 documents, PASS; `docs/evidence/eng_reasoning_sha256_2026-11-11.txt`). `physai` version 2 = papers + permissively licensed GitHub code, 70.1M tokens, PASS (`physai_v2_sha256_2026-11-11.txt`, `physai_v2_code_manifest_2026-11-11.jsonl`). Checklist section C and `pilot_bins_manifest_2026-11-11.csv` updated.

### Added (11 Nov 2026)
- `docs/team/drive_audit_2026-11-11.txt` (header probe of every file of the shared Drive, whole-file `check_bins` and hashes for numsim / finance / astro / engineering_reasoning, Namit's report, mix statistics). `docs/team/PILOT_RUN_CHECKLIST_2026-11-09.md` section C rewritten: all 40 files, Drive folders, token counts, rename `engineering_reasoning` to `eng_reasoning`, new finance/astro files, final composition (all 20 domains, 1,000M, nothing renormalised). Progress report row. Findings: Engineering Reasoning bin on the Drive is the wrongly split build (13.5M documents, median 26 tokens); finance is mostly price rows; Ravi's per-source engineering split is proportional; SWE-bench overlap scan of the engineering bin (see evidence).

### Added (10 Nov 2026, early)
- `docs/evidence/numsim_sha256_2026-11-09.txt`: Domain 9 `numsim` bin from Swaraj's 4,368 CC BY / CC0 papers (39,897,904 tokens; train 39,135,773 / val 762,131; `check_bins` PASS). Checklist and progress report: pilot composition now 16 domains = 800M of 1,000M planned tokens.

### Added (9 Nov 2026, night)
- `docs/evidence/ravi_check_bins_table_2026-11-09.txt`; pilot final-composition section in `docs/team/PILOT_RUN_CHECKLIST_2026-11-09.md`; progress report rows.

### Added (9 Nov 2026, evening)
- `docs/DOMAIN10_SOURCE_AUDIT_2026-11-09.md` (Raju's source audit), `docs/evidence/physai_sha256_2026-11-09.txt` and `physai_manifest_2026-11-09.jsonl` (Domain 10 `physai` bin: 3,704 CC BY papers, 52,255,166 tokens: 2,199 first-query papers, 575 neighbouring-topic papers, 930 of Swaraj's); collector profile `D10_PROFILE=ext` for neighbouring topics; arXiv downloads are serial with 3 s spacing, text extraction in parallel, lone surrogates removed.

### Fixed (20 Dec 2026, trained context length and synthetic physics)
- Checkpoints record the sequence length the model was trained on. The `1p5b` / `2b` presets stored their 4,096-token window although every 1.5B command trains at 2,048, so Dynamic NTK and YaRN would have started from the wrong length. Presets, model shape and accepted window are unchanged. Existing checkpoints load and resume as before and keep the value they store (the trainer prints it); how to use them with a longer context: `docs/ARCHITECTURE.md`. Older code refuses to resume a new checkpoint whose recorded length differs from the preset.
- `generate()` warns when prompt plus new tokens exceed the trained length, also below the accepted window.
- `scripts/synth_physai.py`: real numerical solutions now check Reynolds number, pipe flow and composite wall; Dittus-Boelter is compared with the Gnielinski correlation and labelled "Cross-check"; carbon steel is no longer used for skin depth. Without scipy the script stops instead of silently leaving out five families (scipy is now in the `dev` extra). The same seed gives other documents than before; the Physics+AI v4 files are unchanged (`docs/evidence/pankaj_domains_licence_clean_2026-11-26.txt`).
- README status brought up to date. New tests: `tests/test_trained_context.py`, `tests/test_synth_physai.py`.

### Changed (5 Nov 2026, evening)
- Package renamed `llm-squad1` to `llm`; "Squad-1" removed from the README, docstrings and test header (the old folder name `LLM_Squad1_Final` was my own naming, not a project name).
- Added `docs/team/PILOT_1B_TOKEN_DIVISION_2026-11-05.md` (Raju's request: tokens per domain for the 1B pilot) and `docs/evidence/ravi_dedup_report_2026-11-05.json` (Ravi's report, checked against his bins).

### Fixed (20 Dec 2026, `--resume auto` and unreadable checkpoints)
- When checkpoints existed but none could be read, even for a moment (drive not ready, out of memory), `--resume auto` started from step 0 and overwrote `ckpt_last.pt`. It now stops with an error that names each file and the reason; running the same command again retries.
- When only `ckpt_last.pt` could not be read, the run continued from a backup and then overwrote it. The file is now kept as `ckpt_last_unread_<step>.pt`.
- Tests: `tests/test_resume_unreadable.py` (3), 2 mutants.

### Added (4 Nov 2026, checkpoint reliability; `docs/CHECKPOINT_RELIABILITY_2026-11-04.md`)
- `llm.train`: `ckpt_last.pt` is also written after every evaluation and on a graceful stop and always carries the latest validation loss; the replaced file is kept as rolling `ckpt_step_<step>.pt` backups (`--keep-backups`, default 2); `--resume auto` continues from the newest checkpoint that opens cleanly (corrupt files skipped, fresh start if none); Ctrl-C / SIGTERM / SIGBREAK / a `STOP` file in `--out` finish the step, save and exit.
- `llm.checkpoint`: `verify_checkpoint`, `list_resumable`, `find_latest_checkpoint`, `prune_backups`.
- `scripts/resume_demo.py`: stop-file, signal and hard-kill demonstrations with a bit-for-bit comparison of the final weights.
- Tests: `tests/test_checkpoint_reliability.py` (12).
- `find_latest_checkpoint` stops at the first good file (`ckpt_last.pt`, then backups by step) instead of opening every backup; signal handlers are restored in a `finally` so a failed run does not leave them replaced.

### Fixed
- A resumed run restarted its best validation loss at infinity and could overwrite `ckpt_best.pt` with a worse model; it now restores the best value from the checkpoint.

### Docs and housekeeping (5 Nov 2026)
- New: `docs/INDEX.md` (current versus history), `PILOT_PLAN`, `CHECKPOINT_RELIABILITY`, `EVAL_REPRODUCTION`, `DATA_CLEANING_REPORT`, `DATASET_CARDS`, `SWARAJ_COLLECTOR_REVIEW`, `AVINASH_DRIVE_CHECK` (all 2026-11-0x), decision D10 in `docs/DECISIONS.md`, `scripts/compare_eval.py`.
- Updated to the 5 Nov state: `README.md` status table and layout, `docs/team/PROGRESS_REPORT.md` (5 Nov section, open items by owner, risks), `docs/team/ASSIGNMENT_LEDGER.md` ("Since 25 Oct"), `docs/PREPILOT_TASKS_STATUS`, status notes in `checkpoints/README.md`, `team/TRAINING_PLAN_1p5B.md`, `HANDOFF_GPU.md`, `A100_RUN_RESULT` (baseline 26.9% on 3,544 questions replaces 24.5% on 2,337).
- `scripts/mutation_check.py`: the BPE mutant matched nothing since the 24 Oct digit-splitting change (reported as BAD PATTERN, run exits 1); pattern fixed; six mutants added for the reliability code; now 31/31 killed. `tests/results/*` refreshed (they dated from 27 Sep).
- Removed: four stray untracked test files in the repository root (identical copies stay in the parent folder).
- `docs/team/share/PRANA-G_Status_Update_2026-11-04.docx` replaced by the 5 Nov version.

## 0.1.0 — first consolidated release
Consolidates the delivered components (GQA integration, RoPE / Dynamic NTK / YaRN, tokenizer, conditional reward model)
into one package, after an independent component review. See `docs/REVIEW_FINDINGS.md` for every finding and
`docs/TEAM_INSIGHTS.md` for what was kept versus changed.

### Fixed (31 Oct 2026, found on the AIKosh A100 session)
- `scripts/gpu_session.py` preflight: the "GPU memory" check (>= 24 GB, needed only by the 1.5B smoke test) is no longer fatal when the smoke test is skipped (`--skip-smoke`, or `--smoke-preset` equal to `--preset`); a 20 GB MIG slice of an A100 can run the 100M session. "0 build manifests" is a warning (as the code always intended with `warn=not manifests`), a manifest with the wrong tokenizer hash is still a failure. Both were fatal in `all` and stopped the session before it began.
- `gpu_session.py` calibration time limit 600 s -> 2400 s: 30 steps of 262,144 tokens take about 540 s at 14.6k tokens/s (the slow end measured on the shared slice).
- Tests: `test_preflight_only_warns_when_there_are_no_build_manifests`, `test_a_20gb_gpu_slice_fails_preflight_only_when_the_1p5b_smoke_test_would_run` (both fail on the old script).

### Added
- `scripts/tokenize_parquet.py` (+ tests): streams Parquet shards into TOK1 `.bin` files with a frozen tokenizer in low memory, in parallel and resumable; `--count-only` gives per-domain token estimates from `char_count` in seconds. Also reads v4.0 entity-schema files (no `text` column): body taken from the `properties` JSON (`code_content`, else question+answer, else `description`) -- a proposed rule the data owners must confirm.
- 24 Oct audit of the whole scale-up pipeline (see `docs/team/PROGRESS_REPORT.md`, "Failures and corrections"):
  - `scripts/tokenize_text.py`: tokenizer for `.txt` / `.txt.gz` corpora (the 34 GB math corpus, Multi-step, Astronomy, Finance, chemistry text); streams gzip, parallel, resumable; Windows `\r\n` and invalid bytes handled.
  - `scripts/tokenize_parquet.py`: big files are split into row-group jobs so one file uses every core; unique job names (same-named inputs no longer overwrite each other); lone surrogates repaired instead of crashing; inputs recorded in the manifest.
  - `scripts/merge_bins.py`, `scripts/check_bins.py`: one token file per domain; header / size / id-range / EOS / vocabulary integrity gate.
  - `llm.data.MixtureDataset` and `llm.train --train-mix PATH=WEIGHT ...`: weighted domain mix with a per-file epoch report and warning; `llm.train` also gets a 60-minute collective timeout for DDP and atomic checkpoint writes.
  - `scripts/eval_domains.py`: wildcard pools a domain's several validation files.
  - `llm.bpe_trainer.train_bpe(split_digits=True)` / `scripts/train_vocab.py --split-digits`: no token with two adjacent digits; second tokenizer candidate `tokenizers/vocab32k_digits_v2/` (numbers digit by digit, ~5–6% more tokens). `scripts/verify_vocab.py` now samples deterministically per domain.
  - `v4_text` rule rebuilt from a field census of the real files (Q&A options/explanations, `doc_content`, DeepCAD, structured QA pairs).
  - CI installs `pyarrow` (the pipeline tests no longer skip) and runs the repo lint; `.tok` files are stored byte-exact.
- `tokenize_text.py --eot-domains` / `build_dataset.py` key `"eot": true`: documents separated by a line reading `<|endoftext|>`. Found on 28 Oct in the first 20 MB of the engineering reasoning corpus (problem + `<think>` trace + answer, with a blank line between almost every line): the blank-line rule gave 221,904 "documents" of 26 tokens on average (an end-of-text token after every paragraph, reasoning traces cut into pieces), the right rule gives 386 documents of 15,073 tokens; both pass `check_bins`.
- `tokenize_text.py --start-domains D --start-prefix P` / `build_dataset.py` key `"start": "P"`: every document begins with a header line starting with `P` (the header line is dropped). Found on 29 Oct in Ravi's raw ChemPile text (`chempile-code|config=...|license=mit`, `chempile-education|...`, `chempile-paper|...`): code documents contain many blank lines, so the line rule cut them into fragments (and the header lines became tiny duplicate documents). On the first 20 MB the rule gives 2,715 whole documents of 7,639 characters on average, no duplicates, none under 60 characters.
- `scripts/sample_outputs.py` (+ tests): real held-out inputs and outputs per domain, next-token top-1 accuracy, ten fixed probes with automatic pass/fail, and failure flags (repetition loop, empty, invalid UTF-8, copies the prompt); written as `.json` and `.md`. First H100 session analysed in `docs/team/FIRST_RUN_ANALYSIS_2026-10-27.md`.
- `scripts/gpu_session.py`: the 3-hour GPU session as one command (`preflight` / `bench` / `smoke` / `train` / `eval` / `report` / `all`). Preflight checks the GPU, the exact git tag, the frozen tokenizer hash (also in every build manifest), `check_bins`, disk and permissions before any GPU time is spent; the benchmark picks the micro-batch; the 1.5B smoke test (60 steps, save, resume to 80) stops the session on a failure; a 30-step calibration on the real mix sets `max_steps` from the measured tokens/s and the run is killed if it overruns its budget by 10%; an interrupted run resumes with the same plan; `session_report.md` is the post for the group. Rehearsed end to end on CPU with the real frozen tokenizer (`tests/test_gpu_session.py`).
- `merge_bins.py --cap-per-input N` and `val_mix.bin`: `llm.train --val-bin` takes ONE file, but the builder only writes per-domain validation files, and a plain concatenation would have validated on the first domain only (the evaluation reads the first 20 batches). The balanced file takes the same number of whole documents from every domain.
- `build_dataset.py` writes `build_manifest.json` next to the bins (tokenizer SHA-256, code commit, config and its hash, tokens, input sizes) and honours `weights_sum` so a partial config reports epochs against the whole mix; `tokenize_text.py --max-tokens` estimates what is already in flight and no longer overshoots by the pipeline depth (a real run overshot 8M to 17M tokens).
- `tokenize_text.py --marker-domains` (documents between `<|document|>` / `<|endofdocument|>` lines, as in the physics file) and `--spread K` (with `--max-tokens` on a plain-text file: K evenly spaced slices of whole documents instead of a prefix; Windows line endings handled); `build_dataset.py` keys `marker` and `spread`.
- `scripts/benchmark.py` (throughput, peak memory, MFU and rupees per 1B tokens of the real training step on synthetic tokens; survives OOM), `scripts/build_dataset.py` + `configs/run_100m.example.json` (config → capped tokenization per domain → merge → integrity check → printed `--train-mix`), `tokenize_parquet.py --sample-rg` (evenly spaced row groups), `tokenize_text.py --max-tokens`, `peak_mem_gb` in the training metrics, `docs/CAPABILITIES.md` (the official 15 capabilities and data coverage).
- Tokenizer candidates renamed `vocab32k_v2` / `vocab32k_digits_v2` and rebuilt with **64 special tokens** (`train_vocab.py --reserved-specials 64`): EOS moved from id 31,999 to 31,936; chat / tool-use markers and 55 reserved slots are reserved up front (see `tokenizers/README.md`). Nothing had been tokenized with the earlier drafts.
- `llm.train` writes `run_info` (git commit, dirty flag, torch/CUDA versions, GPU, host) into `train_config.json`; `tests/test_golden.py` pins the single-process training numbers produced before the scale-up work (bit-identical weights verified once on commit 9f05cd8).
- `tokenize_parquet.py` / `tokenize_text.py` store a fingerprint (vocabulary hash, settings, input size and time, rule version) with every finished job and reuse it only if identical; job outputs are written to temporary names and renamed on success; `dedup_parquet.py` writes 64 MB row groups and keeps same-named inputs apart.
- `scripts/dedup_text.py` and `scripts/dedup_parquet.py` (+ tests): exact de-duplication across files (line-per-document text, `.gz` supported; Parquet text or v4.0), broken-encoding and short-document filters, counts report. `--preset 100m` (100.1M) and `300m` (303.4M) for budget-sized runs.
- `tokenizers/vocab32k_v2/` (+ `scripts/train_vocab.py`, `scripts/verify_vocab.py`): 32,000-token candidate vocabulary trained on a balanced 218 MB sample of the delivered data; lossless round-trip and 3003/3003 C++ parity lines verified; `.tok` files are now stored byte-exact (`.gitattributes`).
- `llm.train`: `1p5b` (1.509B) and `2b` (2.012B) presets (32 layers, d=2048, 16 query / 4 KV heads, 4K context; parameter counts checked against an exact formula), and multi-GPU training with DistributedDataParallel (`torchrun --nproc_per_node=N -m llm.train ...`; `--batch-size` is per rank; a 2-process run is tested to match one process with accumulation 2). Not tested on CUDA/NCCL.
- `scripts/pubmed_to_parquet.py` (+ tests): PubMed baseline XML (.xml.gz, loose or inside a ZIP) -> Parquet with a `text` column (title + abstract, English, one document per citation), streamed and resumable.
- `llm/` package with relative imports (replaces flat, generically named modules).
- `llm/dynamic_ntk.py`, `llm/rope_cache.py`: the team's Dynamic NTK and RoPE cache, integrated into `RotaryEmbedding`.
- `llm/checkpoint.py`: self-describing checkpoints, vocabulary / config verification, untrained-weights warning.
- `llm/data.py`: `.bin` token files (tokenizer report format), `TokenDataset`, document split, `NearDuplicateFilter`.
- `llm/train.py`: reference trainer (bit-exact resume, `stop_step`, bf16 autocast on CUDA).
- `llm/bpe_trainer.py`: fast pure-Python BPE trainer writing the `.tok` format (tooling/tests only).
- `TransformerModel.forward(return_hidden=…, rope_context_len=…)`, `LMBackboneAdapter` for the reward model.
- Scripts: `prepare_biology.py`, `eval_bio.py`, `prepare_earth.py`, `eval_earth.py`, `make_scaffold_checkpoint.py`, `mutation_check.py`.
- Tests (component by component), the team's original tests kept in `tests/legacy`, GPU handoff tests, C++ parity test (skipped until provided).
- Real-data smoke tests on two independent datasets (biology, Earth & Environment) — see `docs/BIOLOGY_SMOKE_TEST.md` and `docs/EARTH_ENVIRONMENT_SMOKE_TEST.md`.

### Fixed
- YaRN frequency ramp and attention-logit multiplier (now per the paper).
- Dynamic NTK now follows the team's report (was a static factor active below the trained length).
- `RopeCache` returned stale tables for a different θ.
- No weight initialisation (initial loss 573 → ≈ ln V).
- Silent random-weight / byte-tokenizer fallbacks in the pipeline; lenient checkpoint loading.
- Control-token injection through prompts and documents.
- `generate()` edge cases (zero tokens, empty prompt, negative temperature, per-row EOS, context overrun).
- Host-device synchronisation in every attention layer at every decode step.
- Reward model could not attach to the LM ((B,T) mask crash, no hidden-state API).
- Two diverging tokenizer copies → one.
- Earth & Environment delivery used an incompatible `.bin` header (24-byte `GNRP` vs this repo's 36-byte `TOK1`); adapted in `prepare_earth.py` after independently re-verifying the delivery's own claims (finding F-29).
- Mutation check: a mutant that broke the BPE trainer's stale-cache-entry invariant caused an infinite loop instead of a clean test failure; fixed the mutant and added a 90s per-mutant timeout.
- `ModelConfig` validation uses exceptions instead of `assert`.

### Removed
- `ntk_scale_factor` (a static factor in no specification); `yarn.py` is a deprecated alias shim.
- The 206 MB `pretrain_model.pt` is **not** shipped (random weights); use `scripts/make_scaffold_checkpoint.py` or train one.
