---
type: Capability
title: "Adaptive execution, telemetry and benchmarking"
description: "Records what each plan actually achieved, benchmarks a running engine, feeds measured speed back into predictions, and falls back to the next plan when a start is too slow or fails."
tags: [feature-spec]
x-fs-id: FS-007
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-005", "FS-006"]
x-fs-deprecates: []
x-fs-created: "2026-12-17"
---

# FS-007 Adaptive execution, telemetry and benchmarking

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

The estimator (FS-005) models speed from bandwidths and cannot know a machine's real expert cache hit rate, disk queueing or thermal limits. For out-of-core inference, the gap between modeled and real speed can be large, because NVMe speed under mixed load differs from a clean sequential read. RelayLM needs to measure real runs, correct its predictions with them, and move to a different plan when a start disappoints. Today there is no benchmark and no record of speed: `relaylm setup` starts a server and checks that it answers. Parent: FS-002.

## 2. Scope

### In scope

- A local telemetry log of benchmark results and start outcomes.
- A `relaylm bench` command against a running endpoint.
- A `PerformanceHistory` backed by that log, for FS-005's estimator.
- Fallback to the next-best plan when a start fails or the benchmark is far below the estimate.
- A replan that uses live free memory.

### Out of scope

- Continuous monitoring of a running server, and automatic restarts while users are mid-session.
- Sending telemetry off the machine.
- Per-request tracing of prompts or responses.

## 3. Requirements

- **FS-007.3.1** `record(event)` in `src/relaylm/ami/telemetry.py` appends one JSON line to `telemetry.jsonl` under the config directory with: a schema version, a timestamp, a hardware signature (the same key as the profiler's cache), model name, backend, policy, context length, measured decode tokens per second, time to first token in seconds, peak RAM and VRAM in GB when the backend can report them, and the outcome (`ok`, `failed_start` or `too_slow`). No prompt or response text is recorded.
- **FS-007.3.2** The log is capped at 10 MiB: when a write would exceed it, the file is renamed to `telemetry.jsonl.1`, replacing the previous copy, and a new file starts.
- **FS-007.3.3** `TelemetryHistory.lookup(arch, plan, topology)` returns the median measured decode speed of the last 5 `ok` events with the same hardware signature, model, backend, policy and context, and `None` when there are none. It satisfies the `history` argument of `estimate` and `plan_best` (FS-005.3.6).
- **FS-007.3.4** `relaylm bench [--url URL] [--tokens N]` sends a fixed prompt set at temperature 0 to an OpenAI-compatible URL (default: the local server's), asks for N tokens (default 128), measures time to first token and decode tokens per second from the streamed reply, prints both, and records an event. It sends no user data.
- **FS-007.3.5** After `relaylm fit --start`, the benchmark of FS-007.3.4 runs once. When the measured speed is under half the plan's `low` estimate, the event outcome is `too_slow`; when the server does not become healthy, it is `failed_start`.
- **FS-007.3.6** On `failed_start` or `too_slow`, RelayLM stops the engine it started, then replans excluding that `(backend, policy)` pair and tries the next best plan, up to 2 further attempts. When all attempts fail, it prints each attempt with its outcome and exits non-zero.
- **FS-007.3.7** Before every start, `fit --start` re-reads free RAM, free VRAM and free disk, and plans again with them, so a plan made while other programs held memory is not reused.
- **FS-007.3.8** Telemetry writes never block or fail a start: a write error is printed as one warning and ignored. `relaylm telemetry clear` deletes both log files.

## 4. Design

Files changed:

- `src/relaylm/ami/telemetry.py`: `record`, `TelemetryHistory`, rotation.
- `src/relaylm/ami/bench.py`: the benchmark prompts and the streaming timer.
- `src/relaylm/cli/app.py`: `bench`, `telemetry clear`, and the post-start benchmark and fallback loop in `fit --start`.
- `docs/guide.md`: a section on benchmarking and what is stored; `tests/unit/test_ami_telemetry.py`, `tests/unit/test_ami_bench.py`, `tests/unit/test_cli_fit_start.py`.

Peak memory comes from the backend's `stats()` when it has one; otherwise those two fields are `null`. `shortcut: the benchmark is one short run at start, not a continuous monitor; add a periodic probe if drift after hours matters.`

## 5. Security and reliability

The log holds hardware identifiers (CPU and GPU names) and speeds, and never prompts, replies, keys or paths. It stays on disk with mode 0600 and nothing sends it. The fixed benchmark prompts are in the source, not user files. The fallback loop stops only engines it started (FS-006.3.6), and each attempt is bounded by the start timeout, so a bad machine ends with a clear failure, not a loop.

## 6. Acceptance criteria

- **FS-007.6.1** Verifies FS-007.3.1, FS-007.3.2. `record` writes a line that parses as JSON with the listed keys and no text field; with the file at 10 MiB, the next write creates `telemetry.jsonl.1` and a small new `telemetry.jsonl`.
- **FS-007.6.2** Verifies FS-007.3.3. With six `ok` events at speeds 1, 2, 3, 4, 5, 6 for one plan, `lookup` returns 4 (the median of the last five); with events for a different policy only, it returns `None`; `failed_start` events are ignored.
- **FS-007.6.3** Verifies FS-007.3.4. Against a fake streaming server that emits 128 tokens over 4 seconds after 0.5 seconds, `relaylm bench` reports about 32 tok/s and 0.5 s to first token and records one event.
- **FS-007.6.4** Verifies FS-007.3.5. With a fake server running at 40% of the plan's `low` estimate, the recorded outcome is `too_slow`; with a server that never answers `/v1/models`, it is `failed_start`.
- **FS-007.6.5** Verifies FS-007.3.6. With the first two plans stubbed `too_slow` and `failed_start` and the third `ok`, `fit --start` ends with the third running and the first two engines stopped; with all three failing it exits non-zero and prints three attempts.
- **FS-007.6.6** Verifies FS-007.3.7. With free RAM stubbed lower on the second read than the first, the plan used for the start is the one made from the second read.
- **FS-007.6.7** Verifies FS-007.3.8. With the log directory read-only, `fit --start` still starts the engine and prints one warning; `telemetry clear` removes both files.

## 7. Decomposition and dependencies

None.

## 8. Open questions

None.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-17: created.
- 2026-12-17: approved.
- 2026-12-19: implemented.
