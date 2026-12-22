# Documentation index (5 Nov 2026)

Which document to open, and which ones are history. A document marked *history* is kept because it records how a
decision was reached or what was true at the time; **do not take its numbers as current**. Where a later document
supersedes a number, the older document carries a note that says so.

**Evidence labels used in the dated documents.** *Run* = executed by the author on this machine. *Read* = taken from a
file or message the author opened. *Owner-reported* = a team member's statement, no output seen. *Estimate* = computed
from a measured number with the assumption stated. *Not done* = no evidence yet.

## 1. Current guides
| Document | What it is |
|---|---|
| `SFT_GUIDE_2026-11-17.md` | SFT code (`src/llm/sft.py`, `scripts/sft_*.py`): data preparation, full vs LoRA training, base-vs-SFT comparison; what is tested, what is not done |

## 2. Checks and reports (dated, final for their date)
| Document | What it shows |
|---|---|
| `A100_RUN_RESULT_2026-11-01.md` | The 100M run (step 8,250, validation loss 2.166 on maths and code only, see its correction), probes, per-domain loss |
| `CHECKPOINT_RELIABILITY_2026-11-04.md` | Task 4: what was wrong with checkpoints, the fix, tests, stop-and-resume demonstration |
| `EVAL_REPRODUCTION_2026-11-04.md` | Task 5: independent CPU re-run of Namit's evaluation, exact match |
| `DATA_CLEANING_REPORT_2026-11-05.md` | Task 1: inventory of the 20 bins with tokens, hashes, evidence and open defects; effect of Ravi's new bins on the 30B gap (not final) |
| `DATASET_CARDS_2026-11-05.md` | Task 2: cards for Engineering Reasoning, Domain 9 and Domain 10 |

## 3. Reference: how the code works and why
`ARCHITECTURE.md`, `COMPONENTS.md`, `DECISIONS.md`, `TEAM_INSIGHTS.md`, `REVIEW_FINDINGS.md`, `TESTING.md`,
`CPP_TOKENIZER_PARITY.md`, `REWARD_MODEL.md`, `HANDOFF_GPU.md` (how to run on a GPU), `HANDOFF_DATA_TEAM.md` (reward
model preference data), `CAPABILITIES.md` (the 15 capabilities), `A100_SESSION_RUNBOOK_2026-10-31.md` (the runbook used
for the A100 session).

## Team notes (not in the public repository)
`docs/team/` is listed in `.gitignore`, so its files stay on the team's own machines. It holds the progress report,
the assignment ledger, the pilot plans and checklists, the 1.5B training plan and budget, the GPU session cost reports,
the checks of individual members' deliveries, the Drive audit and the Word/Excel status updates (`team/share/`).
Public documents may still name a file in `team/`; ask a team member for it.

## 4. History (superseded, kept for the record)
| Document | Superseded by |
|---|---|
| `DATA_STATUS_2026-10-20.md` | the 30B data plan in the team notes |
| `BIOLOGY_SMOKE_TEST.md`, `EARTH_ENVIRONMENT_SMOKE_TEST.md` | still valid as the record of the 6.3M smoke runs (September); not a quality signal for the current model |

## Rules for new documents
Name `TOPIC_YYYY-MM-DD.md`; start with the evidence legend; state what was *not* checked; when a number replaces an
older one, edit the older document with a one-line pointer and add the entry to `CHANGELOG.md` (and to `team/PROGRESS_REPORT.md`).
Names of Drive folders, budgets, wallet amounts and who was assigned what belong in `team/`, not in the public documents.
