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
x-fs-deprecates: [FS-007.3.11, FS-007.3.12, FS-007.6.8, FS-007.6.9, FS-007.6.18]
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

- **FS-007.3.1** `record(event)` in `src/relaylm/ami/telemetry.py` appends one JSON line to `telemetry.jsonl` under the config directory with: a schema version, a timestamp, a hardware signature (the same key as the profiler's cache), model name, backend, policy, context length, measured decode tokens per second, time to first token in seconds, peak RAM and VRAM in GB when the backend can report them, how the tokens were counted (`token_source`, FS-007.3.9) and the generated token count (`completion_tokens`), and the outcome (`ok`, `failed_start` or `too_slow`). No prompt or response text is recorded. Lines written before `token_source` existed read as `stream_events`; the schema version stays 1 because the fields are additive.
  > Deprecated by [FS-007.3.14](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-20.
- **FS-007.3.2** The log is capped at 10 MiB: when a write would exceed it, the file is renamed to `telemetry.jsonl.1`, replacing the previous copy, and a new file starts.
- **FS-007.3.3** `TelemetryHistory.lookup(arch, plan, topology)` returns the median measured decode speed of the last 5 `ok` events with the same hardware signature, model, backend, policy and context, and `None` when there are none. It satisfies the `history` argument of `estimate` and `plan_best` (FS-005.3.6).
  > Deprecated by [FS-007.3.17](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-20.
- **FS-007.3.4** `relaylm bench [--url URL] [--tokens N]` sends a fixed prompt set at temperature 0 to an OpenAI-compatible URL (default: the local server's), asks for N tokens (default 128), measures time to first token and decode tokens per second from the streamed reply as defined in FS-007.3.9 to FS-007.3.12, prints both, and records an event. It sends no user data. Each figure is the median over the prompts; the event's `token_source` is the least exact source among them, and `completion_tokens` the median count.
- **FS-007.3.5** After `relaylm fit --start`, the benchmark of FS-007.3.4 runs once. When the measured speed is under half the plan's `low` estimate, the event outcome is `too_slow`; when the server does not become healthy, it is `failed_start`. A healthy server whose speed cannot be measured is neither: see FS-007.3.34.
- **FS-007.3.6** On `failed_start` or `too_slow`, RelayLM stops the engine it started, then replans excluding that `(backend, policy)` pair and tries the next best plan, up to 2 further attempts. When all attempts fail, it prints each attempt with its outcome and exits non-zero.
- **FS-007.3.7** Before every start, `fit --start` re-reads free RAM, free VRAM and free disk, and plans again with them, so a plan made while other programs held memory is not reused.
- **FS-007.3.8** Telemetry writes never block or fail a start: a write error is printed as one warning and ignored. `relaylm telemetry clear` deletes both log files.
- **FS-007.3.9** Token count. An SSE event is never assumed to hold one token: engines put several tokens in one event (speculative decoding, stream intervals) and proxies can split one token across events. The benchmark asks for `stream_options: {"include_usage": true}` and counts the generated tokens from, in order: the server's own decode timings (`timings.predicted_n` and `predicted_ms`, as llama.cpp sends them), then `usage.completion_tokens` from any chunk, then, when the server gives neither as a positive number, the count of events that carry generated text. The result's `token_source` is `server_timings`, `usage` or `stream_events`. Reasoning tokens count as generated tokens; they are part of `completion_tokens`. When no reasoning was streamed, `completion_tokens_details.reasoning_tokens` is subtracted: a server that thinks without streaming it (such as a cloud reasoning model behind the router) did that work before the timed window. A `usage` or `timings` value that is not an object is ignored.
- **FS-007.3.10** Time to first token runs from sending the request to the first event whose delta has non-empty `content`, `reasoning_content` or `reasoning`. Role-only and usage-only chunks do not end it. It includes network, queueing and prefill time.
- **FS-007.3.11** Decode speed is `predicted_n / predicted_ms × 1000` when the server gives its timings. Otherwise, with N tokens counted per FS-007.3.9 over m text-bearing events, it is `N × (m − 1) / m / (t_last − t_first)`, where t_first and t_last are when the first and last of those events arrived: the first event's tokens were generated before the window opened, and N / m estimates them. With one token per event this is `(m − 1) / (t_last − t_first)`.
  > Deprecated by [FS-007.3.29](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-22.
- **FS-007.3.12** A stream that ends without `data: [DONE]`, that is cut off mid-read, or that has fewer than two text-bearing events (or no time between them) fails the benchmark with a one-line error and no traceback, and no speed is recorded for it.
  > Deprecated by [FS-007.3.30](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-22.
- **FS-007.3.13** The `too_slow` check of FS-007.3.5 uses the measured speed whatever its `token_source`; when it is `stream_events`, the printed speed says `(estimated from N stream events)`. `TelemetryHistory.lookup` and the newest-speed lookup used for routing (FS-008.3.9) use only events with an exact source (`server_timings` or `usage`) when any match, and fall back to the others, including lines without `token_source`, only when none do. The `too_slow` part is superseded by FS-007.3.35: a `stream_events` speed no longer stops a start.
- **FS-007.3.14** `record(event)` writes the fields of FS-007.3.1 and, for a `fit --start` attempt, `predicted_tps` (the plan's `[low, high]` before calibration or measurement, `Estimate.modeled_tps`), `modeled_io_s` (`Estimate.io_s`), `active_params_b` and `estimator_version` (FS-005.3.17); when the backend reports them (FS-007.3.16), also `io_s_per_token` and `compute_s_per_token`. No prompt or response text is recorded. The schema version stays 1: the fields are additive, and a line without them is still read.
- **FS-007.3.15** `TelemetryHistory.calibration(plan, topology)` takes the last 5 `ok` events with the same hardware signature, backend (when the history has one), policy and `estimator_version`, of any model, and returns: `compute_s_per_b`, the median of `compute_s_per_token / active_params_b`; `io_scale`, the median of `io_s_per_token / modeled_io_s` over events with `modeled_io_s > 0`; and `ratio`, the median of `decode_tps` over the midpoint of `predicted_tps`, used only when neither of the other two is known; a median of 0 (no disk wait) is a known value. It returns `None` when no event matches.
  > Deprecated by [FS-007.3.18](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-20.
- **FS-007.3.16** `ColibriBackend.turn_profile()` reads Colibrì's `GET /profile` (per-turn `completion_tokens`, `expert_wait_s`, `expert_matmul_s`, `attention_s`, `lm_head_s`, and the counter `seq`) with a 5 s timeout. `fit --start` reads it before and after the benchmark and, over the turns the benchmark added, records `io_s_per_token` as the sum of `expert_wait_s` and `compute_s_per_token` as the sum of `expert_matmul_s + attention_s + lm_head_s`, each over the sum of `completion_tokens`. Any error, a missing field or no new turn leaves both fields out and never fails the start. `shortcut: a turn's figures include its prompt; the benchmark's prompts are short.`
- **FS-007.3.17** `TelemetryHistory(backend, version=None)` takes a backend name, now required, and optionally the backend's `version(policy)` (FS-007.3.20); no history pools backends. An event is usable when its outcome is `ok`, it has a numeric `decode_tps`, and its timestamp is at most 90 days old (`MAX_AGE_DAYS`); an older or unreadable timestamp is skipped, not deleted. `lookup(arch, plan, topology)` returns the median decode speed of the last 5 usable events with the same hardware signature, backend, model, policy and context; with the same `quant` as `arch.quant[0]` when the event records one; and, for `stream-experts`, a `cache_gb` within 25% of the plan's (`CACHE_TOLERANCE`) when the event records one. Version: when the history's version for the plan's policy is known, events of that version are used, events with no `backend_version` only when none of that version match, and events of another version never; when it is unknown, the version does not filter. Exact token counts win as in FS-007.3.13. It returns `None` when nothing matches.
- **FS-007.3.18** `TelemetryHistory.calibration(plan, topology)` computes the figures of FS-007.3.15 over the last 5 usable events (FS-007.3.17: age and version rules) with the same hardware signature, the history's backend, policy and `estimator_version`, of any model, quant, context and cache size. It returns `None` when no event matches.
- **FS-007.3.19** A `fit --start` event also records `backend_version` (FS-007.3.20, `null` when unknown), `quant` (`arch.quant[0]`) and `cache_gb` (the plan's RAM expert cache). The fields are additive and the schema version stays 1; a line without them is read as described in FS-007.3.17.
- **FS-007.3.20** Every backend has `version(policy) -> str | None`. A container backend returns the local ID (`<runtime> image inspect --format {{.Id}}`) of the image that policy runs: vLLM's image, or llama.cpp's CUDA image for `all-gpu` and its CPU image otherwise, inspected once per image by each backend object. Colibrì returns the version in the first line of `coli --version` (`colibri <version>`), with a 5 s timeout, read once by each backend object. The cloud backend returns `None`. A missing image or runtime, a failed call, or `unknown` gives `None`.
- **FS-007.3.21** `latest_speed(models, hardware, backend, policy, version=None)` (FS-008.3.9) applies the age and version rules of FS-007.3.17; `relaylm setup` passes its backend's version for its policy.
- **FS-007.3.22** The `too_slow` check of FS-007.3.5 compares with `full_context_tps` (FS-005.3.24) instead of `low` when the estimate has one: engine overhead, which is not modeled, keeps a small model on a GPU well under its empty-context range.
- **FS-007.3.23** The `ratio` of FS-007.3.18 leaves out a run under half the low bound of its `predicted_tps`: overhead limits such a run, and says nothing about other models. The run still gives its own model's measured speed.
- **FS-007.3.24** A start whose speed was unknown (FS-006.3.34) has no prediction to fall short of, so it is never `too_slow`: a benchmark that completes is recorded as `ok`, without `predicted_tps` and `modeled_io_s`, and gives the plan its measured speed from then on. When that speed is under `ami.min_tokens_per_s`, RelayLM still stops the engine, does not route to it, prints `Under the minimum at <n> tok/s (minimum <m>); stopping it.` and tries the next plan as in FS-007.3.6. The next `fit` then shows the model as measured and not useful, and does not start it again.
- **FS-007.3.25** The hardware signature starts with the version of the FS-003 probes. `lookup` (FS-007.3.17) and `latest_speed` (FS-007.3.21) compare signatures without it (`profiler.machine`): a new probe does not change what a run measured. `calibration` (FS-007.3.18) compares them whole, because its runs were predicted from the figures of the probe version they name.
- **FS-007.3.26** For `lookup`, a `too_slow` run is as usable as an `ok` one under every other rule of FS-007.3.17: it measured that model on that backend and policy, so `fit` shows its speed and ranks the plan by it (FS-005.3.34). The median of the last 5 outvotes one slow run among good ones. A plan whose only run was under the minimum is not useful and not started again, so a run slowed by a busy machine counts until it is 90 days old or `relaylm telemetry clear` removes the log (user decision). `calibration` and `latest_speed` still use `ok` runs only: what held one model back says nothing about others, and a stopped server is not the one being routed to. To keep a model from being recommended whatever its speed, see FS-005.3.32.
- **FS-007.3.27** `History.counted_events(arch, plan, topology)` says whether the speed `lookup` returns comes from events without an exact token source (FS-007.3.13), a line without `token_source` included. The estimate is then still `measured`, with `stream_events` added to `assumed`, and `fit` prints `(measured, counted from stream events)`.
- **FS-007.3.28** Definitions. *Time to first token*: request sent to first text-bearing event (FS-007.3.10); for a one-event reply this is the whole reply. *Generation duration*: `predicted_ms` when the server gives it, else the observed window `t_last − t_first`; RelayLM never estimates a duration. *Decode speed*: FS-007.3.29. *Request throughput*: generated tokens over the time from request sent to stream end; it includes prefill, so it is never used as a decode speed, and it is not recorded.
- **FS-007.3.29** (replaces FS-007.3.11) With server timings and `predicted_n ≥ 2`, decode speed is `(predicted_n − 1) / predicted_ms × 1000`: llama.cpp's clock starts at the first token. This is evaluated before any event-count check, so one text event is enough. With usage, it is `N × (1 − c_first / c_total) / (t_last − t_first)`, where c is the length of the generated text (reasoning included) in the first event and in all events. With neither, it is `(m − 1) / (t_last − t_first)` over m text events. The first event's tokens were generated before the window opened; its share of the text estimates them, since events may hold very different numbers of tokens.
- **FS-007.3.30** (replaces FS-007.3.12) A stream fails the benchmark when it ends without `[DONE]`, is cut off, contains an `error` object, or has no text. A complete reply without usable server timings is *unmeasurable* when it has fewer than two text events or a window under 0.1 s. Unmeasurable prompts are left out of the medians. When every prompt is unmeasurable, there is no speed and the error says so.
- **FS-007.3.31** Confidence: `server_timings` high, `usage` medium, `stream_events` or no recorded source low. High and medium are *reliable* and rank equally. A result takes the lowest confidence among its measured prompts. The timing source follows from the token source: the server's clock for `server_timings`, the arrival of events for the other two. Nothing more is recorded: the confidence is read from `token_source`.
- **FS-007.3.32** Metadata is used only when it is a finite positive number. Hidden reasoning tokens are subtracted only when they are an integer from 0 to `completion_tokens`. Anything else falls to the next source.
- **FS-007.3.33** `ratio` calibration uses reliable runs only. `io_scale` and `compute_s_per_b` come from the engine's own per-turn figures, so they use runs of any confidence.
- **FS-007.3.34** A healthy server whose reply is complete but unmeasurable keeps running. It is logged with outcome `unmeasured` and no speed, and routed without a speed.
- **FS-007.3.35** A low-confidence speed never stops a start, neither as `too_slow` nor as under `ami.min_tokens_per_s`. The run is logged `ok`, and the output says the speed is estimated and below what was expected. It replaces the use of `stream_events` speeds in FS-007.3.13's `too_slow` check.
- **FS-007.3.36** Existing records: the schema version stays 1 and old lines are read as they are; readers that do not know the outcome `unmeasured` skip it. An old `usage` line cannot be checked for a window under 0.1 s; it stops counting after 90 days or with `relaylm telemetry clear`.
- **FS-007.3.37** A low-confidence speed in the log sets no bar for a later run: the `too_slow` check (FS-007.3.22) compares with `trusted_tps` (FS-005.3.34), and with nothing when that is unknown: the run is then judged by `ami.min_tokens_per_s`, as in FS-007.3.24. How such a speed ranks plans is FS-005.3.34.
- **FS-007.3.38** Ctrl-C while `fit --start` starts or measures a server stops that server before the command ends. It is not registered yet (FS-010.3.5), so `relaylm stop` could not find it.

## 4. Design

Files changed:

- `src/relaylm/ami/telemetry.py`: `record`, `TelemetryHistory`, rotation.
- `src/relaylm/ami/bench.py`: the benchmark prompts and the streaming timer.
- `src/relaylm/ami/backends/colibri.py`: `turn_profile()` (FS-007.3.16).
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
- **FS-007.6.8** Verifies FS-007.3.9 to FS-007.3.11. Against a fake streaming server: the request carries `stream_options.include_usage`; 32 events holding 128 tokens by usage over 1 s give about 128 tok/s from `usage`, and about 32 tok/s from `stream_events` without usage; 64 events splitting 32 tokens over 2 s give about 16 tok/s, not 32; usage of 64 over 32 events wins, while usage of 0, a non-integer, or a `usage` that is not an object falls back to `stream_events`; usage of 96 with 64 unstreamed reasoning tokens counts 32, and the same usage with streamed reasoning counts 96; llama.cpp timings of 64 tokens in 500 ms give exactly 128 tok/s from `server_timings`; after a 0.5 s delay the time to first token is 0.45 to 0.8 s; a role-only first chunk does not end it, and reasoning deltas start it and count as tokens; the median of runs from three sources is labelled with the least exact.
  > Deprecated by [FS-007.6.26](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-22.
- **FS-007.6.9** Verifies FS-007.3.12. With no text events, one text event, no `[DONE]`, or a chunked body cut mid-chunk, `relaylm bench` exits 1 with `benchmark failed`, no traceback, and no telemetry line.
  > Deprecated by [FS-007.6.27](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-22.
- **FS-007.6.10** Verifies FS-007.3.1 and FS-007.3.13. An old line without `token_source` is used when it is the only match; after a `usage` event at 30 tok/s and a newer `stream_events` event at 12 tok/s, `lookup` and the newest-speed lookup return 30. `relaylm bench` against a server without usage prints `(estimated from 128 stream events)` and logs `token_source: stream_events` with `completion_tokens: 128`.
- **FS-007.6.11** Verifies FS-007.3.14. After a `fit --start` with a stub backend, the recorded line holds `predicted_tps`, `modeled_io_s`, `active_params_b` and `estimator_version`, and no text field.
- **FS-007.6.12** Verifies FS-007.3.15. With events of model A on one hardware key and policy, measured at twice the midpoint of their `predicted_tps`, `calibration` for model B gives `ratio` 2; with `io_s_per_token` and `compute_s_per_token` it gives `io_scale` and `compute_s_per_b` and no `ratio`; events of another `estimator_version` or hardware give `None`.
- **FS-007.6.13** Verifies FS-007.3.16. Against a fake `/profile` whose `seq` advances by 3 turns over the benchmark, the recorded per-token figures are the sums over those 3 turns; a `/profile` that fails or does not advance records neither field, and the start still succeeds.
- **FS-007.6.14** Verifies FS-007.3.17. With `ok` events for one model and policy of 40 tok/s from vLLM and 2 tok/s from Colibrì, Colibrì's history looks up 2 and vLLM's 40; calibration of each uses only its own events.
- **FS-007.6.15** Verifies FS-007.3.17, FS-007.3.18. An event of version A is not used by a history whose version is B, for lookup or calibration; an event with no version is used when it is the only match and loses to one of version B; with the version unknown, both are used.
- **FS-007.6.16** Verifies FS-007.3.17, FS-007.3.18. Events under another hardware signature give no lookup and no calibration.
- **FS-007.6.17** Verifies FS-007.3.17, FS-007.3.19. An event with the plan's quant, context and a cache 20% smaller is a `measured` match; another quant, another context or a cache 30% smaller is not, and the estimate falls back to `calibrated`; an event without `quant` or `cache_gb` matches on the other fields.
- **FS-007.6.18** Verifies FS-007.3.17. With no log, an unreadable line, only `failed_start` or `too_slow` events, or only a 91-day-old event, lookup and calibration return `None` and the estimate is `modeled`; a 30-day-old event is used; a `relaylm bench` line without backend never matches.
  > Deprecated by [FS-007.6.24](FS-007-adaptive-execution-telemetry-and-benchmarking.md) on 2026-12-22.
- **FS-007.6.19** Verifies FS-007.3.20, FS-007.3.21. With the runtime stubbed, the llama.cpp backend's version is the CUDA image's ID for `all-gpu` and the CPU image's otherwise, and `None` without the image; one backend asked twice inspects once; Colibrì's `colibri 1.4.2` gives `1.4.2` and `colibri unknown` gives `None`; `latest_speed` skips an event of another version.
- **FS-007.6.20** Verifies FS-007.3.22. A server at 31 tok/s with a `low` of 80 and a `full_context_tps` of 40 is `ok`.
- **FS-007.6.21** Verifies FS-007.3.23. A run at 31 tok/s predicted at 80 to 120 gives no calibration; adding one at 60 gives `ratio` 0.6.
- **FS-007.6.22** Verifies FS-007.3.24. With every bandwidth unknown and a minimum of 2: a start measured at 5 tok/s keeps running, is routed, and is logged `ok` without `predicted_tps`; one measured at 1.5 is stopped, is not routed, is logged `ok`, and the next plan is tried; the next `fit` shows 1.5 tok/s `measured`, and `fit --start` does not start that plan again.
- **FS-007.6.23** Verifies FS-007.3.25. A run logged under probe version `v1` gives its speed to `lookup` and `latest_speed` under `v2` and no calibration; under `v1` it calibrates; another CPU, GPU or disk still never matches; a line whose `hardware` is not text is skipped.
- **FS-007.6.24** Verifies FS-007.3.17, FS-007.3.26. With no log, an unreadable line, only `failed_start` events, or only a 91-day-old event, lookup and calibration return `None` and the estimate is `modeled`; a 30-day-old event is used; a `relaylm bench` line without backend never matches. With only a `too_slow` run at 0.5 tok/s, that model's estimate is `measured` at 0.5, another model's is `modeled` and `latest_speed` is `None`; after two `ok` runs at 6 it is 6. After `fit --start` stopped a plan as `too_slow` and ran the next, `fit` recommends the next.
- **FS-007.6.25** Verifies FS-007.3.27. A measured speed from `stream_events`, or from a line without a source, has `stream_events` in `assumed` and the longer label in `fit`; one from `usage` or `server_timings` has neither; one exact run beside it wins and drops the label.
- **FS-007.6.26** Verifies FS-007.3.9, FS-007.3.10, FS-007.3.28, FS-007.3.29, FS-007.3.31 and FS-007.3.32. Against a fake streaming server: the request carries `stream_options.include_usage`; one event with timings of 100 tokens in 2000 ms gives 49.5 tok/s from `server_timings`; timings of 64 tokens in 500 ms give exactly 126 tok/s whatever the events' rate, with or without usage; `predicted_n` of 1 falls to the next source; 32 events holding 128 tokens by usage over 1 s give about 128 tok/s from `usage`, and about 32 from `stream_events` without usage; 64 events splitting 32 tokens over 2 s give about 16; an event of 1 token then one of 99 a second later gives about 99, and one of 90 then ten of 1 over a second gives about 10; usage of 0, a non-integer, `Infinity` or a `usage` that is not an object falls back to `stream_events` without a traceback; usage of 96 with 64 unstreamed reasoning tokens counts 32, with streamed reasoning 96, and with a negative or oversized reasoning count 96; after a 0.5 s delay the time to first token is 0.45 to 0.8 s; a role-only first chunk does not end it, and reasoning deltas start it and count as tokens; the median of runs from three sources is labelled with the least exact.
- **FS-007.6.27** Verifies FS-007.3.30. With no text events, no `[DONE]`, a chunked body cut mid-chunk, an `error` event followed by `[DONE]`, one text event without timings (with or without usage), or 32 events delivered in one burst, `relaylm bench` exits 1 with `benchmark failed`, no traceback, and no telemetry line. When one prompt of three is unmeasurable, the result is the median of the other two.
- **FS-007.6.28** Verifies FS-007.3.33. A `stream_events` run, or one without a source, gives no `ratio` but still gives `io_scale` and `compute_s_per_b`; a `usage` or `server_timings` run gives a `ratio`.
- **FS-007.6.29** Verifies FS-007.3.34. After `fit --start` on a healthy server that sends its reply in one event without timings, the server keeps running, the outcome logged is `unmeasured` without a speed, and the router is built without one; a server whose reply is an `error` event is `failed_start` and is stopped.
- **FS-007.6.30** Verifies FS-007.3.35. A `stream_events` speed under half the expected one, or under the minimum for a plan of unknown speed, keeps the server running, is logged `ok`, and the output says the speed is only estimated; the same speeds from `usage` stop it.
- **FS-007.6.31** Verifies FS-007.3.37. With a logged `stream_events` speed of 100 tok/s for a plan modeled at 40, or not modeled, a start measured at 31 from `usage` keeps running and is logged `ok`; when not modeled, one measured at 0.1 is stopped as under the minimum.
- **FS-007.6.32** Verifies FS-007.3.38. A `KeyboardInterrupt` raised by the backend's `start`, or by the benchmark, stops the backend, and the command exits non-zero.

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
- 2026-12-20: amended: tokens are counted from server timings or usage, not stream events (FS-007.3.9 to FS-007.3.13); a cut-off stream fails the benchmark.
- 2026-12-20: FS-007.3.1 replaced by FS-007.3.14, and FS-007.3.15, FS-007.3.16 added: a measured run now corrects the estimate of other models on the same hardware, and Colibrì's per-turn timings split that correction into disk wait and compute.
- 2026-12-20: FS-007.3.3 replaced by FS-007.3.17 and FS-007.3.15 by FS-007.3.18, and FS-007.3.19 to FS-007.3.21 added: review found that `fit` looked up speeds from any backend, and that a run's engine version, quantization and RAM cache were not recorded, so an image update or a re-quantized model reused old speeds, which also never aged.
- 2026-12-22: FS-007.3.22 added with FS-005.3.24, so the higher `low` of small models does not stop them, and FS-007.3.23 added after a review, so those runs do not slow other models' estimates.
- 2026-12-22: FS-007.3.24 added with FS-005.3.25: a start of unknown speed is a measurement, not a missed prediction.
- 2026-12-22: FS-007.3.25 added: the hardware signature holds the probe version, so changing a probe discarded every measured speed.
- 2026-12-22: FS-007.3.26 added (FS-007.6.18 replaced by FS-007.6.24): `fit` kept recommending a plan at its modeled speed after `fit --start` had stopped it as too slow. User decision: its speed counts as measured, and a block list (FS-005.3.32) overrides it.
- 2026-12-22: FS-007.3.27 added: `fit` showed a speed counted from stream events as plain `measured`, though it is less exact than one from counted tokens.
- 2026-12-22: FS-007.3.28 to FS-007.3.36 added after a review (FS-007.3.11, FS-007.3.12, FS-007.6.8 and FS-007.6.9 replaced): a one-event reply with server timings was refused, llama.cpp's untimed first token was counted, a burst or an uneven stream gave a wrong speed labelled as exact, an error event passed as a complete reply, and a speed counted from events corrected other models. User decisions: a healthy server that cannot be timed keeps running, and a speed counted from events never stops a start.
- 2026-12-23: FS-007.3.37 added with FS-005.3.34: a speed counted from events could stop a later start that a token count showed to run as modeled.
- 2026-12-24: FS-007.3.38 added after an audit: Ctrl-C left the model running where `relaylm stop` could not find it.
