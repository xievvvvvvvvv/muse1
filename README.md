# Don't Trust "I'm Done" — a learning agent harness (v4 light-verification)

Entry for Google's *Agent Harness on Physical-Engineering's Last Exam* (Kaggle),
built as a learning project by an AI-course student. The goal was to understand
how an agent harness works by building one that can be explained line by line —
not to win.

## Idea

Don't trust the model when it says "I'm done." Let the harness verify
completion against verifiable facts, with as little protocol burden on the
model as possible.

- **A. Light verified completion** — the system prompt is the plain minimal
  one (no declaration protocol). Before accepting "done", the harness checks
  each deliverable extracted from the task text (input paths whitelisted out)
  with `test -s` plus per-extension content validation (output directories stated in the task are checked for existence and non-emptiness). Missing/invalid items
  are named back with executable repair feedback, capped at 2 rounds; after
  that it ends with an honest missing-items report. Near timeout the check is
  skipped to protect the summary. If no deliverable paths can be extracted,
  it degrades to baseline behavior.
- **B. Declaration protocol — tested and dropped.** Earlier versions required
  the model to declare `DELIVERABLE: /path` lines up front and locked that
  checklist. A Kaggle ablation (below) showed the declaration protocol, not
  verification, was what burdened a stronger model, so this version removes
  it. The checklist now comes only from the task text, so the model cannot
  edit it at submission time; the cost is that deliverables whose paths the
  task does not state cannot be checked.
- **C. Importance-aware compaction** — past a size threshold, system prompt,
  task text, and the last 12 messages are kept verbatim; middle turns become
  a rule-extracted structured summary (steps, values with units, files,
  rationale, open issues). Zero model calls, deterministic, testable.
  Note: the Kaggle ablation's verify-only mode did not run compaction;
  keeping it here for long tasks is an untested addition, disclosed as such.

## Honest disclosure

- **Learning route**: no Docker was installed, so the official 29-task dev set
  was **not run**. There are **no dev scores and no cost data**; none are invented.
- **Validation**: `test_harness.py` (29 tests) uses a fake session
  (in-memory filesystem) and a scripted fake model, plus one test that runs
  the generated check command in real bash; `smoke_test.py` runs `serve.py`
  end to end against a fake model/evaluator (not the official kit check).
  Real-model checks on Kaggle T4 with self-made simplified tasks:
  Qwen2.5-3B, three tasks, completeness 3/6 (`minimal`) vs 6/6 (A+B);
  Qwen2.5-7B, eight tasks, `minimal` 14/16, v1 A+B 9/16, v2 A+B+C 7/16;
  slimmed v3 re-run (two repeats) 24/32 vs `minimal` 29/32; and a v4 ablation
  (eight tasks, two repeats) separating verification from declaration:
  verification alone 31/32 complete, 29/32 valid, 3 repair rounds, against
  `minimal` 28/32 and v3 26/32 (25/32 valid, 14 repair rounds). CUDA
  out-of-memory messages during the v4 run leave individual rows uncertain;
  and a v5 check on official-style tasks (3 directory, 3 zip, 2 file; two
  repeats, 7B): this light-verification version 28/32 complete, 23/32 valid,
  12 repair rounds, 1170.7s, against v3 declaration 15/32, 12/32, 22 repair
  rounds, 6 start nudges, 2257.4s (directory 11/12 vs 4/12, zip 9/12 vs
  3/12, file 8/8 both; no OOM or downgrade). Known weaknesses: 10 directory
  false positives (parent directories added redundantly) and zip validation
  checks magic bytes only, so missing members go undetected.
  This measures file completeness on toy tasks, not answer correctness or
  dev-set score.
- **Code is original**: written after reading the official `minimal` sample;
  its code was not copied. `serve.py` is a self-written WebSocket entry
  implementing the documented wire format (official taskbridge code was not
  copied); local smoke success is not the official kit check.
- **No MCP**: `serve.py` does not implement MCP. Tasks carrying
  `mcp_servers` can only use bash and file read/write. This limitation is
  accepted and disclosed, not hidden.
- **`artifacts/` provenance**: this entry has no self-generated dev artifacts.
  Per the confirmed learning route, `artifacts/` at submission is the
  template's bundled suite, which does not match this harness; that mismatch
  is disclosed here and in the Writeup, with the reproducibility risk that
  carries.
- **Model**: `google-cloud/gemini-3.8-flash` (low-cost choice; the harness
  has never run on it, so this is a judgment call, not a measured one).

## Run the mock tests

```bash
python3 test_harness.py
```

## License

MIT (see LICENSE).
