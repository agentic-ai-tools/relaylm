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
x-fs-deprecates: [FS-005.3.4, FS-005.6.3]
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
  > Deprecated by [FS-005.3.13](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-20.
- **FS-005.3.4** `estimate(plan, arch, topology, history=None)` in `src/relaylm/ami/estimator.py` returns an `Estimate` with decode tokens per second as a `(low, high)` range, load time in seconds, and `basis` (`modeled` or `measured`). Modeled decode time per token is the sum, over tiers, of the bytes read from the tier per token divided by its bandwidth. For `stream-experts` the bytes read from NVMe per token are the active expert bytes times `1 - hit_rate`, with `hit_rate` 0 for `low` and 0.5 for `high`.
  > Deprecated by [FS-005.3.16](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-20.
- **FS-005.3.5** `plan_best(arch, topology, context, history=None)` returns the `(Plan, Estimate)` with the highest `low` speed among the plans the policies return; a tie goes to the policy earlier in the order `all-gpu`, `gpu-layers`, `ram-resident`, `stream-experts`. It returns `None` when no policy returns a plan.
- **FS-005.3.6** `history` is an object with `lookup(arch, plan, topology) -> float | None`. When it returns a measured decode speed, the estimate uses it as `(value, value)` with `basis` `measured`. Without history, `history` is `None` and the result is modeled.
- **FS-005.3.7** The planner and the estimator are pure: they read no file, environment, network or process, and every input is an argument.
- **FS-005.3.8** A candidate is useful when its plan has at least `MIN_CONTEXT_TOKENS` of context (from `src/relaylm/models/selector.py`) and its `low` decode speed is at least `ami.min_tokens_per_s` from `config.yml` (default 2.0). The largest useful model is the useful candidate with the most total parameters; a tie goes to the faster.
- **FS-005.3.9** `relaylm fit [MODEL ...]` profiles the machine (FS-003), analyzes each named model, or the catalog when none is named (FS-004), and prints one row per candidate: model, policy, predicted decode range with its basis, load time, and the GB used in GPU, RAM and NVMe. It then prints `Largest useful model: <name>, <policy>, <low>-<high> tok/s` or, when there is none, `No model is useful on this machine (minimum <n> tok/s)`. It also prints that prompt processing is not estimated. It exits 0 in both cases.
- **FS-005.3.10** `relaylm fit --json` prints the same rows and result as one JSON document and nothing else. `--model-dir PATH` sets where the storage probe runs and where NVMe plans live; it defaults to the model directory in `config.yml`.
- **FS-005.3.11** The catalog in `src/relaylm/ami/catalog.py` holds the registry models plus out-of-core MoE entries, each with its architecture numbers, so `fit` with no model works offline.
- **FS-005.3.12** `relaylm setup` and `select_model` behave exactly as before this spec.
- **FS-005.3.13** The GPU and RAM budgets are the free memory times `SAFETY_MARGIN` from `src/relaylm/models/selector.py`, and a plan never uses more than a tier's budget. The `nvme` tier has no free-space budget: it reports the expert weights read from the disk the model files are on, which take no new space when the files are there. `stream-experts` is `None` when the storage kind is `hdd`, `network` or `windows-mount`, or when its sequential read is `unknown`.
- **FS-005.3.14** `relaylm fit` plans each candidate on the topology of the disk its files are on, found with `local_artifact` (FS-006.3.11) over the roots of `--model-dir` or `ami.model_dir` and the Hugging Face caches. A candidate on another device than `model_dir` is profiled there (FS-003), once per device; a candidate not on disk is planned on `model_dir`'s disk, where it would be downloaded. Telemetry for a candidate uses the key of its disk, and `relaylm setup` looks up a logged speed under the key of the disk its model is on.
- **FS-005.3.15** Space a candidate needs is 0 GB when its files are on disk and its whole weights (`weights_gb`, resident and expert weights together) when they are not. It is judged per candidate, never summed across candidates, and the storage probe's temporary file is not counted. A candidate not on disk whose weights exceed the free space of `model_dir`'s disk gets a line `not on disk: download needs <N> GB, <M> GB free in <model_dir>` under its row; it still counts as fitting the hardware. In `--json` each row has `on_disk` and, when it is false, `download_gb` and `free_gb`.
- **FS-005.3.16** `estimate` models one token's decode time as three terms. `other` is the bytes read per token from the GPU and RAM tiers over their bandwidths, as in FS-005.3.4, plus the expert bytes that hit the RAM cache, over the RAM bandwidth. `io` is the streamed expert bytes per token that miss the cache, over `nvme_gbs`. `compute` is `active_params_b` times the measured compute seconds per billion parameters (FS-007.3.15), or 0 without one; it already holds the time of reading weights from memory, so it replaces `other` when larger and is never added to it. `nvme_gbs` is the 8-thread block read speed (FS-003.3.15) at the read size `arch.expert_read_bytes(3)` (FS-004.3.9), interpolated linearly in the logarithm of the block size between the measured sizes and taken from the nearest measured size outside them; with no measured block figure it is half the sequential read, and `assumed` names `block_read`. With `s = min(1, cache_gb / expert GB on NVMe)`: `low` uses hit rate 0, the cold cache of a fresh start that `fit --start` measures (FS-007.3.5), and no overlap, `1 / (max(other, compute) + io)`; `high` uses hit rate `max(s, min(0.95, 2 × s))` and perfect overlap of disk reads with the rest, `1 / max(other, compute, io)`, and `assumed` names `hit_rate_skew`. A plan that reads nothing from NVMe has `low == high == 1 / max(other, compute)`. `shortcut: the read size assumes Colibrì's GGUF link mode (an expert read as 3 slices); pass the backend's slice count when another layout runs.`
- **FS-005.3.17** `Estimate` adds `assumed`, a tuple naming each input that fell back to a default, `io_s`, the modeled `io` seconds per token of `low` before calibration, and `modeled_tps`, the `(low, high)` range before calibration or measurement. `basis` is `measured` (FS-005.3.6); `calibrated` when there is no measured speed and `history.calibration(plan, topology)` (FS-007.3.15) returns figures for this hardware: with `io_scale` and `compute_s_per_b`, `io` is multiplied by `io_scale` and `compute` uses `compute_s_per_b`; with only `ratio`, both bounds are multiplied by it; otherwise `modeled`. `ESTIMATOR_VERSION` in `src/relaylm/ami/estimator.py` is 4 (3 before FS-005.3.24, 2 before FS-005.3.20) and changes whenever the model of FS-005.3.16 changes.
- **FS-005.3.18** `relaylm fit` prints the basis (`modeled`, `calibrated` or `measured`) after each range, as before; `relaylm fit --json` adds `assumed` to each row.
- **FS-005.3.19** `relaylm fit` estimates each model's hardware-only plan (used for `Largest model this hardware fits` and for the rows of models no backend here can run) without history, so it is always `modeled`. Measured and calibrated speeds come only from a backend's own history (FS-006.3.16, FS-007.3.17).
- **FS-005.3.20** A memory bandwidth, published or probed (FS-003.3.17), is a peak a decode does not reach: `estimate` reads the GPU and RAM tiers, and cached experts from RAM, at `DECODE_EFFICIENCY = (0.6, 0.85)` of their figure, the first factor for `low` and the second for `high`. The same factors on every tier keep a published GPU figure comparable with a measured RAM one when plans are ranked (FS-005.3.5); a plan that reads nothing from NVMe therefore has `high / low = 0.85 / 0.6`, not the equal bounds of FS-005.3.16. `assumed` names `nominal_gpu_bandwidth` when a GPU tier is read at a nominal figure, `gpu_bandwidth` when at an `assumed` one (which also gets the factors), and `quant_bits` when the model's `bits_source` is `assumed` (FS-004.3.10).
- **FS-005.3.21** `relaylm fit` adds to the basis after a range the inputs it rests on: `size estimated` for `quant_bits`, `GPU bandwidth guessed` for `gpu_bandwidth`, and `GPU spec sheet` for `nominal_gpu_bandwidth`, for example `(modeled, GPU spec sheet)`. A measured basis shows none of them.
- **FS-005.3.22** `relaylm fit` accepts the names it prints: a catalog name of the form `<model> <quant>`, such as `unsloth/Qwen3-30B-A3B-GGUF Q4_K_M`, takes its numbers from the catalog, without the network. A file or folder of that name comes first.
- **FS-005.3.23** `relaylm fit` also shows `size estimated` for a model whose `approximate` is true (FS-004.3.1), and adds it in brackets to a row without a speed. `fit --json` gives each model `size_estimated`, true for `approximate` or `assumed` bits.
- **FS-005.3.24** The range of FS-005.3.16 is for an empty context, as the benchmark of FS-007.3.4 measures: the KV cache, which a token reads only as far as it is filled, is not in `other`. Usefulness, ranking and calibration use that range. `Estimate.full_context_tps` is `low` with the whole KV cache read as well, its read time added at the low efficiency and divided by a calibration `ratio` when there is one; it is `None` for a `measured` speed. `relaylm fit` prints it after the basis, `, <n> at full context`, and `fit --json` gives `full_context_tps`.

## 4. Design

Files changed:

- `src/relaylm/ami/planner.py` (`Plan`, the four policies, `plan_best`) and `src/relaylm/ami/estimator.py` (`Estimate`, `estimate`).
- `src/relaylm/ami/catalog.py`: candidate list. Registry models come from `REGISTRY` in `src/relaylm/models/registry.py` through `ModelArchitecture.from_spec`; the MoE entries are added by hand from the models Colibrì lists as supported, with their numbers taken from each model card.
- `src/relaylm/cli/app.py`: the `fit` command.
- `docs/guide.md`, `docs/config.md` (the `ami.min_tokens_per_s` row), and `tests/unit/test_ami_planner.py`, `tests/unit/test_ami_estimator.py`, `tests/unit/test_cli_fit.py`.

Bandwidths used: GPU tier from the GPU memory bandwidth, RAM tier from the measured RAM bandwidth, NVMe from the measured block read at the model's read size (FS-005.3.16), and the load time from the measured sequential read. A tier whose bandwidth is `unknown` makes any plan reading it infeasible, and `fit` lists the candidate as "not enough data". Expert cache hit rates and the overlap of disk reads with compute are bounded, not measured: the range runs from a cold cache without overlap to a warm cache under skewed routing with full overlap. Measured runs (FS-007.3.15) correct the disk and compute terms on the same hardware. Not modeled: queue depths other than 1 and 8, prefetch, expert locality across tokens, the page cache, and thermal limits; calibration absorbs them.

## 5. Security and reliability

`fit` runs the disk probe in the model directory and removes its file (FS-003). The planner never returns a plan that exceeds a budget, so a wrong estimate costs speed, not an out-of-memory failure. Estimates are labelled as ranges and as modeled or measured; `fit` never prints one number as a promise.

## 6. Acceptance criteria

- **FS-005.6.1** Verifies FS-005.3.1, FS-005.3.2. For a stubbed 7B dense model and a stubbed 700B MoE model on a stubbed 8 GB GPU, 32 GB RAM, 1 TB NVMe topology: the dense model gets an `all-gpu` or `gpu-layers` plan; the MoE model gets only a `stream-experts` plan, with its experts on `nvme` and its resident weights on `ram`; a dense model larger than RAM and VRAM gets `None` from every policy.
- **FS-005.6.2** Verifies FS-005.3.3. For every plan returned in the tests, the GB used in each tier is at most the free memory times `SAFETY_MARGIN`. With storage kind `windows-mount`, `stream-experts` returns `None`.
  > Deprecated by [FS-005.6.11](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-20.
- **FS-005.6.3** Verifies FS-005.3.4. For a plan reading 10 GB per token from a 50 GB/s tier, the modeled decode speed is 5 tok/s; for `stream-experts` with 2 GB of experts per token from a 5 GB/s NVMe, `low` is under `high`, and `low` matches the computation with no cache hits.
  > Deprecated by [FS-005.6.14](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-20.
- **FS-005.6.4** Verifies FS-005.3.5. Given two policies whose plans have equal `low` speed, `plan_best` returns the one earlier in the policy order; given none, it returns `None`.
- **FS-005.6.5** Verifies FS-005.3.6. With a history stub that returns 3.2 for the plan, the estimate is `(3.2, 3.2)` with basis `measured`; with `None` it is `modeled`.
- **FS-005.6.6** Verifies FS-005.3.7. With `open`, `socket` and `subprocess` patched to raise, `plan_best` and `estimate` still return results.
- **FS-005.6.7** Verifies FS-005.3.8. With a catalog of the 7B dense model (40 tok/s), a 70B model at 1.5 tok/s and the 700B MoE at 2.4 tok/s, the largest useful model is the 700B MoE; with `ami.min_tokens_per_s: 5` it is the 7B.
- **FS-005.6.8** Verifies FS-005.3.9, FS-005.3.10. `relaylm fit` prints a row per candidate and the `Largest useful model:` line, and the not-estimated notice; with a topology where nothing is useful it prints `No model is useful` and exits 0; `--json` output parses as JSON and contains nothing else.
- **FS-005.6.9** Verifies FS-005.3.11. `relaylm fit` with no model and the network stubbed to fail lists the catalog.
- **FS-005.6.10** Verifies FS-005.3.12. The existing `tests/unit/test_model_selector.py` and `tests/unit/test_cli_setup.py` pass unchanged.
- **FS-005.6.11** Verifies FS-005.3.13. For every plan returned in the tests, the GB used in the GPU and RAM tiers is at most the free memory times `SAFETY_MARGIN`; a 700B MoE on a disk with 10 GB free still gets a `stream-experts` plan; with storage kind `windows-mount`, `stream-experts` returns `None`.
- **FS-005.6.12** Verifies FS-005.3.14. A candidate whose files are on a device other than `model_dir`'s, of kind `windows-mount`, gets no `stream-experts` plan while `model_dir` is NVMe; two candidates on one other device profile it once.
- **FS-005.6.13** Verifies FS-005.3.15. A candidate on disk with less free space than its size has `on_disk` true and no download line; one not on disk with too little space has the line with both numbers and stays in the rows; two candidates not on disk each show the same free space.
- **FS-005.6.14** Verifies FS-005.3.16. For a `stream-experts` plan on a stubbed topology: the speeds match a hand computation of `low` and `high`; raising the 8-thread block read at the read size from 1 to 4 GB/s raises both bounds; a model with 0.3 MB reads on a disk whose 256 KiB block read is a fifth of its sequential read is slower than the same plan modeled from the sequential read; growing the cache from 0 to all the experts raises `high` and leaves `low`, and a full cache leaves no `io` term in `high`; `low <= high` for random topologies; a dense plan's estimate equals FS-005.3.4's; with no block figure the estimate is returned with `block_read` in `assumed`.
- **FS-005.6.15** Verifies FS-005.3.17, FS-005.3.18. A history stub with `lookup` `None` and `calibration` giving `ratio` 2 doubles both bounds, with basis `calibrated`; one giving `io_scale` 2 and a `compute_s_per_b` larger than the modeled memory reads slows both bounds and matches a hand computation, and one smaller than them changes nothing but the disk term; one giving nothing leaves basis `modeled`; `fit --json` rows hold `assumed`.
- **FS-005.6.16** Verifies FS-005.3.19. With a logged vLLM speed for a model whose only plan here no backend can run, its `fit` row shows basis `modeled`.
- **FS-005.6.17** Verifies FS-005.3.20. An `all-gpu` plan reading 10 GB a token on a nominal 1008 GB/s GPU gives 60.48 to 85.68 tok/s and names `nominal_gpu_bandwidth`; the same GPU `measured` gives the same range and names nothing; an `assumed` GPU names `gpu_bandwidth`; a model with `assumed` bits names `quant_bits`; on a nominal 288 GB/s GPU with 200 GB/s measured RAM, `plan_best` picks `all-gpu` for a 7B model.
- **FS-005.6.18** Verifies FS-005.3.21. A `fit` row for a GPU plan on a table GPU ends `(modeled, GPU spec sheet)`, and one for a model with assumed bits shows `size estimated`.
- **FS-005.6.19** Verifies FS-005.3.22. With the analyzer stubbed to fail, `relaylm fit "unsloth/Qwen3-30B-A3B-GGUF Q4_K_M"` and `relaylm fit "Qwen/Qwen3-8B Q4_K_M"` each print the row of that catalog entry.
- **FS-005.6.20** Verifies FS-005.3.23. For an `approximate` model, the row with a speed, the `does not fit` row and the `no backend can run it` row each show `size estimated`, and `size_estimated` is true in the JSON; it is false for an exact model.
- **FS-005.6.21** Verifies FS-005.3.24. For a 0.64 GB model with a 2 GB KV cache, the range matches the weights alone and `full_context_tps` the weights and the KV cache; the model is useful at a minimum between the two; a `ratio` of 2 doubles `full_context_tps`; the `fit` row and the JSON show it.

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
- 2026-12-20: FS-005.3.3 replaced by FS-005.3.13 (FS-005.6.2 by FS-005.6.11), and FS-005.3.14, FS-005.3.15 added: review found that the free disk was used as the NVMe budget, so a model already downloaded could lose its streaming plan while a missing one was checked against its experts only, and that the disk was measured where `model_dir` is, not where the model is.
- 2026-12-20: FS-005.3.4 replaced by FS-005.3.16 (FS-005.6.3 by FS-005.6.14), and FS-005.3.17, FS-005.3.18 added: review found that streamed experts were timed with the sequential read alone, although engines read them as blocks whose size the model sets, that cache hit rates were fixed whatever the cache held, and that compute and overlap were ignored.
- 2026-12-20: FS-005.3.19 added: the hardware-only plan used a history of every backend, so one engine's speed could show for a model another engine would run.
- 2026-12-20: FS-005.3.20 and FS-005.3.21 added: review found that a GPU's published peak bandwidth was used as its decode bandwidth (and, when only the GPU was discounted, that a measured RAM peak could outrank it), and that `fit` did not say when a range rested on a published figure, a guess or an assumed model size. The deprecation list now also names FS-005.3.4 and FS-005.6.3, replaced earlier.
- 2026-12-22: FS-005.3.22 added: `fit` looked up its own `<model> <quant>` names on Hugging Face and reported them as not found, although the guide and `CONTRIBUTING.md` pass one.
- 2026-12-22: FS-005.3.23 added after a review: nothing showed that a size was approximate, so a model with a missing part could be reported as fitting without a warning.
- 2026-12-22: FS-005.3.24 added: a Qwen3-0.6B estimated at 7.9-11.2 tok/s ran at 46-51, because every token was charged a full 16K KV cache while the benchmark uses short prompts, so a small model could be called not useful.
