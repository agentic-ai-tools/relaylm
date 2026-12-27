---
type: Capability
title: "Memory-aware out-of-core inference (AMI)"
description: "Lets RelayLM work out, from a machine's CPU, GPU, RAM and NVMe, the largest useful model it can run and how fast, then load it with a placement plan on an interchangeable inference engine such as Colibrì."
tags: [feature-spec]
x-fs-id: FS-002
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: ""
x-fs-depends-on: []
x-fs-deprecates: []
x-fs-created: "2026-12-17"
---

# FS-002 Memory-aware out-of-core inference (AMI)

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

Today `relaylm setup` picks a model by one rule: the largest registry entry whose weights and KV cache fit in free VRAM (vLLM) or free RAM (llama.cpp), see `select_model` and `pick_backend` in `src/relaylm/models/selector.py`. A model that does not fit is never considered, however much RAM and NVMe the machine has. Mixture-of-experts (MoE) models break that rule: a 700B-parameter MoE reads only a few percent of its weights per token, so an engine that keeps the always-used weights in RAM and streams the experts from NVMe can run it on a desktop, slowly but usably. Colibrì (`https://github.com/JustVugg/colibri`) is such an engine: a pure-C host program that serves OpenAI and Anthropic URLs, with a RAM cache, a pinned hot set and an optional VRAM tier.

This spec makes memory-aware, out-of-core inference a first-class capability. It adds the Adaptive Memory Interface (AMI): a layer that decides how a model is loaded and run on the hardware at hand, and does not run inference itself. It answers the question "given this machine's CPU, GPU, RAM, NVMe speed and free memory, what is the largest useful model I can run, and what speed should I expect?"

Target architecture, top to bottom:

- RelayLM API (OpenAI and Anthropic compatible).
- Intelligent model router: LiteLLM today, replaceable later; capability-based selection, policy, performance prediction and fallback.
- AMI: hardware profiler, model analyzer, memory planner, performance estimator.
- Execution backend abstraction: Colibrì, llama.cpp, vLLM, cloud backends.
- Shared telemetry and benchmarking.

This follows the project principle that setup is one command and sizes itself: users do not tune memory. No design repository exists for relaylm; this spec family is the design reference. The prompt calls the layer both "AMI" and "IAM"; this spec uses AMI.

## 2. Scope

### In scope

- A hardware memory topology (RAM bandwidth, GPU details, NVMe sequential and block reads, free disk) measured by a profiler (FS-003).
- Model architecture discovery from the model card and files: dense or MoE, parameters, experts, shared weights, KV cache, quantization (FS-004).
- Placement policies, a memory planner, a performance estimator and a `relaylm fit` command that reports the largest useful model and its expected speed (FS-005).
- An execution backend interface with adapters for vLLM, llama.cpp, cloud providers and Colibrì (FS-006).
- Telemetry, a benchmark command, measured results that correct the estimator, and fallback to the next plan (FS-007).
- Router tier selection from predicted speed, and a router input type that is not LiteLLM-specific (FS-008).

### Out of scope

- Writing an inference engine. AMI selects, configures and monitors engines.
- Replacing LiteLLM with another router. FS-008 only removes the coupling between router policy and LiteLLM's config format.
- Putting the KV cache on NVMe, speculative decoding, and multi-node inference.
- Planning a model across several GPUs: AMI plans for GPU 0 only (FS-005.3.35).
- Installing Colibrì from source for the user, and downloading Colibrì model files (see FS-006).
- Changes to Colibrì itself: spec in `colibri`.
- Native Windows (not WSL2) support for out-of-core streaming. This family targets Linux and WSL2; native Windows is in [FS-011](FS-011-native-windows-support.md).

## 3. Requirements

None. The requirements are in the child specs listed in section 7.

## 4. Design

New package `src/relaylm/ami/`, one module per AMI component, plus `src/relaylm/ami/backends/` for the engine adapters:

- `src/relaylm/ami/profiler.py` (FS-003), `src/relaylm/ami/analyzer.py` (FS-004).
- `src/relaylm/ami/planner.py`, `src/relaylm/ami/estimator.py` (FS-005).
- `src/relaylm/ami/backends/` (FS-006).
- `src/relaylm/ami/telemetry.py` (FS-007).
- Router and CLI changes: `src/relaylm/router/policy.py`, `src/relaylm/router/litellm.py` (FS-008) and `src/relaylm/cli/app.py` (`relaylm fit`, `relaylm bench`).

Data flow: profiler gives a `MemoryTopology`; analyzer gives a `ModelArchitecture`; planner turns both into a `Plan` (where each part of the model lives, which tier serves it); estimator turns a plan into a predicted speed range; a backend adapter turns the plan into a running server; telemetry records what happened and feeds measured speed back to the estimator; the router reads predicted speed to choose which prompt tiers stay local.

Existing behaviour is the baseline. Until a later spec changes it, `relaylm setup` keeps choosing models and backends exactly as it does now; AMI adds the `fit` and `bench` commands and the Colibrì path first.

## 5. Security and reliability

- Profiling writes a temporary file in the model directory and reads it back. It is deleted afterwards, and the profiler never writes anywhere else.
- Telemetry stays on the machine and contains no prompt or response text.
- A probe or an estimate that fails never stops `relaylm setup`: the value becomes "unknown" and the plan falls back to the conservative path.
- RelayLM stops only the engine processes it started.

## 6. Acceptance criteria

- **FS-002.6.1** Verifies FS-003.3.1, FS-004.3.1, FS-005.3.5. With a stubbed topology (32 GB RAM, 8 GB GPU, NVMe at 5 GB/s) two stubbed model cards, one dense 7B and one 700B MoE, and stub backends that run GPU plans and expert streaming, `relaylm fit` prints the MoE model as the largest useful model with the policy that streams experts, and the dense model with a GPU policy.
- **FS-002.6.2** Verifies FS-006.3.6, FS-006.3.10. A manual check: on a machine with Colibrì installed, `relaylm fit` names a Colibrì plan, the engine starts, and a chat request through the router's OpenAI URL is answered. Routing to Colibrì is specified in [FS-010](FS-010-router-reaches-started-endpoints.md) (FS-010.6.9).
- **FS-002.6.3** Verifies FS-007.3.3, FS-008.3.2. With a recorded benchmark result for the chosen plan, the router sends only the prompt tiers whose minimum speed the measured value reaches to the local model.

## 7. Decomposition and dependencies

Children, in build order:

- FS-003 AMI hardware profiler.
- FS-004 AMI model analyzer.
- FS-005 AMI memory planner and performance estimator. Needs FS-003 and FS-004.
- FS-006 Execution backend abstraction and Colibri backend. Needs FS-005.
- FS-007 Adaptive execution, telemetry and benchmarking. Needs FS-005 and FS-006.
- FS-008 Router consumes AMI predictions. Needs FS-005, FS-006 and FS-007.

FS-003 and FS-004 can be built in parallel. The rest follow in order.

## 8. Open questions

None.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-17: created.
- 2026-12-17: approved.
- 2026-12-19: implemented.
- 2026-12-20: FS-002.6.1 uses stub backends, since `fit` now counts only plans a backend can run (FS-006.3.17).
