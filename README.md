# Don't Trust "I'm Done" — a learning agent harness

Entry for Google's *Agent Harness on Physical-Engineering's Last Exam* (Kaggle),
built as a learning project by an AI-course student. The goal was to understand
how an agent harness works by building one that can be explained line by line —
not to win.

## Idea

Don't trust the model when it says "I'm done." Make it commit to a deliverable
list before starting, let the harness verify completion against verifiable
facts, and protect that commitment when context is compacted.

- **A. Verified completion** — before accepting "done", the harness checks each
  deliverable with `test -s` (exists and non-empty). Missing items are named
  back for repair, capped at 2 rounds; after that it ends with an honest
  missing-items report. Near timeout the check is skipped to protect the summary.
- **B. Declared, locked checklist** — the system prompt requires the first reply
  to state `PLAN:` lines and declare outputs as `DELIVERABLE: /absolute/path`.
  Only the first declaration counts and it is locked. No declaration falls back
  to regex extraction, then to baseline behavior — never worse than `minimal`.
  The prompt also carries an engineering checklist (units, magnitude checks).
- **C. Importance-aware compaction** — past a size threshold, system prompt,
  task text, the declaration, and the last 12 messages are kept verbatim;
  middle turns become a rule-extracted structured summary (steps, values with
  units, files, open issues). Zero model calls, deterministic, testable.

## Honest disclosure

- **Learning route**: no Docker was installed, so the official 29-task dev set
  was **not run**. There are **no dev scores and no cost data**; none are invented.
- **Validation**: `test_harness.py` (27 tests) uses a fake session
  (in-memory filesystem) and a scripted fake model, plus one test that runs
  the generated check command in real bash. On top of that, one small
  real-model check (Qwen2.5-3B-Instruct, 4-bit, Kaggle T4; three self-made
  simplified tasks, two deliverables each): deliverable completeness went
  from 3/6 (0.50) under `minimal` behavior to 6/6 (1.00) with A+B, total
  wall time 243.8s vs. 249.0s, zero repair rounds. A second check
  (Qwen2.5-7B-Instruct, eight tasks) went the other way: minimal 14/16
  files, v1 A+B 9/16, v2 A+B+C 7/16, repair rounds recovering nothing;
  v3 (slim prompt, start nudge, executable repair feedback) responded to
  that; re-run on the 7B (two repeats per cell) it reached 24/32 vs.
  minimal's 29/32 — better than v2, still below minimal. This measures
  file completeness on toy
  tasks, not answer correctness or dev-set score.
- **Code is original**: written after reading the official `minimal` sample;
  its code was not copied. The core is decoupled from model and container and
  plugs into real evaluation by swapping two interfaces (`model_call` → model
  API, `session` → taskbridge Session). `serve.py` is a self-written
  WebSocket entry implementing the documented wire format (official
  taskbridge code was not copied); it passed a local fake-model /
  fake-evaluator smoke test, which is not the official kit check.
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
