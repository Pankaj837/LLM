# Chemistry 51M run — RESUBMISSION, fixes the issue in `../chem_base_51m/`

**Status: the tokenizer problem that blocked the original Chemistry submission is fixed. This resubmission
verifies cleanly. See `../chem_base_51m/README.md` for the original findings this replaces.**

## What changed from the original submission

| | Original (`../chem_base_51m/`) | This resubmission |
|---|---|---|
| Vocabulary format | WordPiece/BERT (`[UNK]`/`[SEP]`/`[CLS]`, 102/256 bytes) — **unusable** | Correct byte-level BPE, all 256 bytes, proper `SPECIALS` section — **works** |
| Tokenizer test | `KeyError: b' '` on every prompt | All 3 eval prompts encode/decode exactly |
| `report.pdf`'s 1200-item QA benchmark | Present, unexplained, implausible for this model | Not included this time — no unsupported claims |

## What checks out

- **Checkpoint strict-loads cleanly**: 0 missing / 0 unexpected keys, `base` preset, trained (not random init)
  (spectral test ratios 1.8–2.7× the random-matrix edge).
- **`vocab.tok` is now correct byte-level BPE** in this repo's exact format. Prompts tested: "The reaction
  between an acid and a base", "In organic chemistry, the Lewis structure", "The first law of thermodynamics
  states that" — all round-trip exactly.
- **Checkpoint's own recorded `vocab_sha256` matches the delivered `vocab.tok` exactly.**
- **`metrics.jsonl` is clean** (500 lines, steps in order, no NaN/Inf). Checkpoint's internal `train_loss`
  (1.1799) matches `metrics.jsonl`'s last line exactly; `val_loss` differs (2.9615 internal vs. 3.2979
  in the log's last check). The trainer of the time stored the *best* validation loss in `ckpt_last.pt`, and
  2.9615 is the logged value at step 2,250. After that step the validation loss rises at every check while the
  training loss keeps falling, so this run overfits after step 2,250, and the delivered step-5000 checkpoint is
  the last one, not the best. (Correction, 26 Dec 2026: this was earlier put down to sampling noise.)
- `eval.json`'s own val_loss (3.3964, over 449,002 held-out tokens) is close to the last logged check (3.2979),
  which read only the first 20 × 32 × 512 = 327,680 tokens of `val.bin`.

## Full held-out eval independently reproduced (2026-10-14)

Raw `train.bin`/`val.bin` arrived (via Ravikant). Independently re-ran the full evaluation from scratch —
not trusting the submitted `eval.json` — using this repo's own `evaluate()` over all 448,490 held-out windows:

| | Submitted `eval.json` | Independently recomputed here |
|---|---|---|
| Val loss | 3.396353 | **3.396351** |
| Perplexity | 29.86 | **29.85** |

Matches to 5 decimal places. The delivered `val.bin` also hashes identically to what the data pipeline's own
manifest declared (`sha256` cross-checked, no corruption/substitution). This is now verified at the same level
of rigor as the Physics checkpoint — not just plausible, independently reproduced.

## Not yet resolved from the original submission
The original `report.pdf`'s 1200-question QA benchmark claim was never explained, and the original `eval.json`
discrepancy (F-31 in `docs/REVIEW_FINDINGS.md`) stands as a separate open question about that first delivery.
This resubmission doesn't claim to answer those — it simply provides a working, verifiable vocabulary and
checkpoint. Worth confirming directly whether this is intended to supersede the original entirely.

## Hashes (large file not committed)
- `ckpt_last.pt`: `sha256:1b6e926944aa0555cec0b800d0ee20df98ed6b6fc8691193a1ffd74e317c4b3a` (618 MB)
- `vocab.tok` / checkpoint's recorded vocab_sha256: `543a07b8c07a28e70c3caf300c0d8bf89b5f68c1e70b8e9246f8c536cd53022d`
