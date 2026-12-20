---
type: Capability
title: "AMI memory planner and performance estimator"
description: "Chooses where each part of a model lives (GPU, RAM, NVMe) under a named placement policy, predicts the decode speed, and reports the largest useful model for a machine with `relaylm fit`."
tags: [feature-spec]
x-fs-id: FS-005
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-003", "FS-004"]
x-fs-deprecates: []
x-fs-created: "2026-12-17"
---

# FS-005 AMI memory planner and performance estimator

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

Weight placement today is one decision: `select_model` in `src/relaylm/models/selector.py` accepts a model only if all of it fits in free VRAM (vLLM) or free RAM (llama.cpp), and `build_llamacpp_args` in `src/relaylm/container/vllm.py` sets how many layers go to the GPU. There is no notion of streaming parts of a model from disk, and no estimate of how fast a choice will run. With the topology (FS-003) and the architecture (FS-004), RelayLM can compare placements and predict their speed. This spec adds that, and the `relaylm fit` command that answers "what is the largest useful model I can run, and how fast?". Parent: FS-002.

## 2. Scope

### In scope

- A `Plan` type and named placement policies.
- A planner that picks the feasible policy with the best predicted speed.
- An estimator that predicts decode speed and load time as a range.
- A catalog of candidate models, including out-of-core MoE models.
- The `relaylm fit` command, and a hook for measured results (used by FS-007).

### Out of scope

- Starting any engine (FS-006).
- Changing which model `relaylm setup` picks. Setup keeps `select_model` until a later spec switches it.
- KV cache on NVMe. KV always lives in GPU or RAM.
- Predicting prompt-processing (prefill) speed. `fit` says so in its output.

## 3. Requirements

- **FS-005.3.1** A `Plan` in `src/relaylm/ami/planner.py` records, for the resident weights, the expert weights and the KV cache, the tier each lives in (`gpu`, `ram` or `nvme`) and its size in GB; also the policy name, the context length, the RAM expert-cache size, and the total GB used in each tier.
- **FS-005.3.2** Four policies exist, each a function `(ModelArchitecture, MemoryTopology, context) -> Plan | None` returning `None` when the plan does not fit: `all-gpu` (everything in VRAM), `gpu-layers` (the first N layers' weights in VRAM and the rest in RAM, N as large as fits), `ram-resident` (everything in RAM, no GPU use), and `stream-experts` (resident weights in RAM, or VRAM when they fit, experts on NVMe with a RAM cache of the remaining budget). `stream-experts` applies only to a MoE model.
- **FS-005.3.3** Every tier budget is the free memory times `SAFETY_MARGIN` from `src/relaylm/models/selector.py`; for NVMe it is the free disk. A plan never uses more than a tier's budget. `stream-experts` is `None` when the storage kind is `hdd`, `network` or `windows-mount`, or when its sequential read is `unknown`.
- **FS-005.3.4** `estimate(plan, arch, topology, history=None)` in `src/relaylm/ami/estimator.py` returns an `Estimate` with decode tokens per second as a `(low, high)` range, load time in seconds, and `basis` (`modeled` or `measured`). Modeled decode time per token is the sum, over tiers, of the bytes read from the tier per token divided by its bandwidth. For `stream-experts` the bytes read from NVMe per token are the active expert bytes times `1 - hit_rate`, with `hit_rate` 0 for `low` and 0.5 for `high`.
- **FS-005.3.5** `plan_best(arch, topology, context, history=None)` returns the `(Plan, Estimate)` with the highest `low` speed among the plans the policies return; a tie goes to the policy earlier in the order `all-gpu`, `gpu-layers`, `ram-resident`, `stream-experts`. It returns `None` when no policy returns a plan.
- **FS-005.3.6** `history` is an object with `lookup(arch, plan, topology) -> float | None`. When it returns a measured decode speed, the estimate uses it as `(value, value)` with `basis` `measured`. Without history, `history` is `None` and the result is modeled.
- **FS-005.3.7** The planner and the estimator are pure: they read no file, environment, network or process, and every input is an argument.
- **FS-005.3.8** A candidate is useful when its plan has at least `MIN_CONTEXT_TOKENS` of context (from `src/relaylm/models/selector.py`) and its `low` decode speed is at least `ami.min_tokens_per_s` from `config.yml` (default 2.0). The largest useful model is the useful candidate with the most total parameters; a tie goes to the faster.
- **FS-005.3.9** `relaylm fit [MODEL ...]` profiles the machine (FS-003), analyzes each named model, or the catalog when none is named (FS-004), and prints one row per candidate: model, policy, predicted decode range with its basis, load time, and the GB used in GPU, RAM and NVMe. It then prints `Largest useful model: <name>, <policy>, <low>-<high> tok/s` or, when there is none, `No model is useful on this machine (minimum <n> tok/s)`. It also prints that prompt processing is not estimated. It exits 0 in both cases.
- **FS-005.3.10** `relaylm fit --json` prints the same rows and result as one JSON document and nothing else. `--model-dir PATH` sets where the storage probe runs and where NVMe plans live; it defaults to the model directory in `config.yml`.
- **FS-005.3.11** The catalog in `src/relaylm/ami/catalog.py` holds the registry models plus out-of-core MoE entries, each with its architecture numbers, so `fit` with no model works offline.
- **FS-005.3.12** `relaylm setup` and `select_model` behave exactly as before this spec.

## 4. Design

Files changed:

- `src/relaylm/ami/planner.py` (`Plan`, the four policies, `plan_best`) and `src/relaylm/ami/estimator.py` (`Estimate`, `estimate`).
- `src/relaylm/ami/catalog.py`: candidate list. Registry models come from `REGISTRY` in `src/relaylm/models/registry.py` through `ModelArchitecture.from_spec`; the MoE entries are added by hand from the models Colibrì lists as supported, with their numbers taken from each model card.
- `src/relaylm/cli/app.py`: the `fit` command.
- `docs/guide.md`, `docs/config.md` (the `ami.min_tokens_per_s` row), and `tests/unit/test_ami_planner.py`, `tests/unit/test_ami_estimator.py`, `tests/unit/test_cli_fit.py`.

Bandwidths used: GPU tier from the GPU memory bandwidth, RAM tier from the measured RAM bandwidth, NVMe from the measured sequential read. A tier whose bandwidth is `unknown` makes any plan reading it infeasible, and `fit` lists the candidate as "not enough data". `shortcut: decode is modeled as memory-bound with no compute or overlap term, and 0 or 0.5 expert cache hit rates; replace the range with measured hit rates from FS-007 telemetry.`

## 5. Security and reliability

`fit` runs the disk probe in the model directory and removes its file (FS-003). The planner never returns a plan that exceeds a budget, so a wrong estimate costs speed, not an out-of-memory failure. Estimates are labelled as ranges and as modeled or measured; `fit` never prints one number as a promise.

## 6. Acceptance criteria

- **FS-005.6.1** Verifies FS-005.3.1, FS-005.3.2. For a stubbed 7B dense model and a stubbed 700B MoE model on a stubbed 8 GB GPU, 32 GB RAM, 1 TB NVMe topology: the dense model gets an `all-gpu` or `gpu-layers` plan; the MoE model gets only a `stream-experts` plan, with its experts on `nvme` and its resident weights on `ram`; a dense model larger than RAM and VRAM gets `None` from every policy.
- **FS-005.6.2** Verifies FS-005.3.3. For every plan returned in the tests, the GB used in each tier is at most the free memory times `SAFETY_MARGIN`. With storage kind `windows-mount`, `stream-experts` returns `None`.
- **FS-005.6.3** Verifies FS-005.3.4. For a plan reading 10 GB per token from a 50 GB/s tier, the modeled decode speed is 5 tok/s; for `stream-experts` with 2 GB of experts per token from a 5 GB/s NVMe, `low` is under `high`, and `low` matches the computation with no cache hits.
- **FS-005.6.4** Verifies FS-005.3.5. Given two policies whose plans have equal `low` speed, `plan_best` returns the one earlier in the policy order; given none, it returns `None`.
- **FS-005.6.5** Verifies FS-005.3.6. With a history stub that returns 3.2 for the plan, the estimate is `(3.2, 3.2)` with basis `measured`; with `None` it is `modeled`.
- **FS-005.6.6** Verifies FS-005.3.7. With `open`, `socket` and `subprocess` patched to raise, `plan_best` and `estimate` still return results.
- **FS-005.6.7** Verifies FS-005.3.8. With a catalog of the 7B dense model (40 tok/s), a 70B model at 1.5 tok/s and the 700B MoE at 2.4 tok/s, the largest useful model is the 700B MoE; with `ami.min_tokens_per_s: 5` it is the 7B.
- **FS-005.6.8** Verifies FS-005.3.9, FS-005.3.10. `relaylm fit` prints a row per candidate and the `Largest useful model:` line, and the not-estimated notice; with a topology where nothing is useful it prints `No model is useful` and exits 0; `--json` output parses as JSON and contains nothing else.
- **FS-005.6.9** Verifies FS-005.3.11. `relaylm fit` with no model and the network stubbed to fail lists the catalog.
- **FS-005.6.10** Verifies FS-005.3.12. The existing `tests/unit/test_model_selector.py` and `tests/unit/test_cli_setup.py` pass unchanged.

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
- 2026-12-20: FS-006.3.17 and FS-006.3.18 extend the `fit` output of FS-005.3.9 and FS-005.3.10 with the backend that runs each plan; the largest useful model now counts only plans a backend can run.
