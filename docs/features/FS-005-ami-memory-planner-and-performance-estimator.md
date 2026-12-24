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
x-fs-deprecates: [FS-005.3.4, FS-005.3.13, FS-005.6.3, FS-005.6.11]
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
- **FS-005.3.8** A candidate is useful when its plan has at least `MIN_CONTEXT_TOKENS` of context (from `src/relaylm/models/selector.py`) and its `low` decode speed is at least `ami.min_tokens_per_s` from `config.yml` (default 2.0). For a low-confidence speed that is its `trusted_tps` (FS-005.3.34), or the counted speed when nothing checks it. The largest useful model is the useful candidate with the most total parameters; a tie goes to the faster.
- **FS-005.3.9** `relaylm fit [MODEL ...]` profiles the machine (FS-003), analyzes each named model, or the catalog when none is named (FS-004), and prints one row per candidate: model, policy, predicted decode range with its basis, load time, and the GB used in GPU, RAM and NVMe. It then prints `Largest useful model: <name>, <policy>, <low>-<high> tok/s` or, when there is none, `No model is useful on this machine (minimum <n> tok/s)`. It also prints that prompt processing is not estimated. It exits 0 in both cases.
- **FS-005.3.10** `relaylm fit --json` prints the same rows and result as one JSON document and nothing else. `--model-dir PATH` sets where the storage probe runs and where NVMe plans live; it defaults to the model directory in `config.yml`.
- **FS-005.3.11** The catalog in `src/relaylm/ami/catalog.py` holds the registry models plus out-of-core MoE entries, each with its architecture numbers, so `fit` with no model works offline.
- **FS-005.3.12** `relaylm setup` and `select_model` behave exactly as before this spec.
- **FS-005.3.13** The GPU and RAM budgets are the free memory times `SAFETY_MARGIN` from `src/relaylm/models/selector.py`, and a plan never uses more than a tier's budget. The `nvme` tier has no free-space budget: it reports the expert weights read from the disk the model files are on, which take no new space when the files are there. `stream-experts` is `None` when the storage kind is `hdd`, `network` or `windows-mount`, or when its sequential read is `unknown`.
  > Deprecated by [FS-005.3.26](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-22.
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
- **FS-005.3.25** Four questions about a model are answered apart, each by one component, and no answer stands in for another. A speed that cannot be estimated never means that a model does not fit or that no backend runs it.
  - *Feasibility*: do its parts fit the free memory, on tiers that may hold them? The planner (`plan_policies`), from sizes and the storage kind only, never from a bandwidth.
  - *Executability*: can a backend here run one of the plans? Each backend's `can_run` and context limit (FS-006.3.15, FS-006.3.16).
  - *Performance*: how fast is a plan on a backend? `estimate`, from that backend's measured runs or the model of FS-005.3.16.
  - *Confidence*: what does that speed rest on? `Estimate.basis` and `Estimate.assumed` (FS-005.3.28).

  `relaylm fit` gives each candidate one status from the first three: `does_not_fit` (no policy returns a plan), `no_backend` (a plan exists and no backend can run any), `speed_unknown` (a backend can run a plan, and no plan a backend can run has an estimate) or `ok` (a backend can run a plan that has an estimate).
- **FS-005.3.26** The GPU and RAM budgets are the free memory times `SAFETY_MARGIN` from `src/relaylm/models/selector.py`, and a plan never uses more than a tier's budget. The `nvme` tier has no free-space budget: it reports the expert weights read from the disk the model files are on, which take no new space when the files are there. `stream-experts` is `None` when the storage kind is `hdd`, `network` or `windows-mount`. An `unknown` sequential read does not remove the plan: it leaves its speed unknown (FS-005.3.27) unless a run was measured.
- **FS-005.3.27** `estimate` returns `None` only when the speed is unknown: the history has no measured speed for the plan, and a bandwidth the model of FS-005.3.16 needs is `unknown`. A measured speed is used even when every bandwidth is unknown. `plan_best` ranks a plan with an estimate above any without one; when plans fit and none has an estimate, it returns `(plan, None)` with the first of them in policy order. As in FS-005.3.5, it returns `None` only when no policy returns a plan.
- **FS-005.3.28** `basis` says where a speed comes from, most reliable first. It never decides feasibility or executability.
  - `measured`: runs of this model by this backend that match exactly (FS-007.3.17). The only basis that needs no hardware figure.
  - `calibrated`: the model of FS-005.3.16 corrected by this backend's runs that match only in hardware, policy and versions (FS-007.3.18), such as another model or another cache size. A correction scales a modeled speed, so without the bandwidths it gives no speed.
  - `modeled`: hardware figures alone.
  - no estimate: unknown. It is reported as unknown, never as 0 and never as a guess.

  Within `calibrated` and `modeled`, each entry of `assumed` lowers the confidence. The probes of FS-003 and published figures are inputs, not speeds. A backend's benchmark after `fit --start` is a measured run; `relaylm bench` is not, since it cannot tell which backend or plan it reached. Ranking uses the `low` speed whatever the basis, except for a speed counted from stream events (FS-005.3.34): `low` is already the cautious end, and a measured speed replaces the range.
- **FS-005.3.29** `relaylm fit` prints a `speed_unknown` row with the backend, the policy, `speed unknown (not enough data)`, and the GB per tier, and a `no_backend` row as in FS-006.3.17 whether or not its speed is known. In `fit --json`:
  - every row has `status`: one of FS-005.3.25, or `error` for a name that could not be analyzed;
  - a `speed_unknown` row has `backend`, `policy`, `gpu_gb`, `ram_gb` and `nvme_gb` like an `ok` row, with `decode_tps`, `full_context_tps`, `basis` and `load_s` `null`, `assumed` empty and `useful` false. A `no_backend` row whose speed is unknown has the same nulls, a `null` `backend` and `backend_problems`;
  - `problem` is present exactly on the rows without a speed, as before: `does not fit`, `not enough data`, or the analyzer's message. A script that skips rows with `problem` never meets a `null` speed.
- **FS-005.3.30** The largest useful model needs a known speed, so a `speed_unknown` model is never it. The largest `speed_unknown` model whose context is at least `MIN_CONTEXT_TOKENS` is `largest_speed_unknown` in `fit --json` (`null` when there is none). `fit` names it, with its backend and policy, when no model is useful or when it has more parameters than the largest useful one: `Largest model of unknown speed: <name> on <backend>, <policy> (relaylm fit "<name>" --start measures it)`. With no useful model, `No model is known to be useful on this machine (minimum <n> tok/s)` replaces the line of FS-005.3.9 before it.
- **FS-005.3.31** `largest_fit` is never smaller than `largest_useful`: a model a backend runs usefully also fits the hardware, even when the hardware-only estimate (FS-005.3.19) is under the minimum. `fit` prints `Largest model this hardware fits` (FS-006.3.17) only when that model has more parameters than the largest useful one; when a backend runs it at an unknown speed, the reason in brackets is `(a backend here runs it only as <policy>, at an unknown speed)`.
- **FS-005.3.32** `ami.blocked_models` in `config.yml` is a list of model names, as `fit` prints them, compared without case. Two names of the same files are the same model: a registry model with and without its quantization, and any path to one local folder or file. `relaylm fit` does not analyze or plan a blocked model, from the catalog or named: its row says `blocked in config.yml (ami.blocked_models)`, with status `blocked` and that text as `problem` in `--json`, and it is never the largest useful, fitting or unknown-speed model, nor started. A value that is not a list of strings is refused with exit code 1; an empty one blocks nothing. `relaylm setup` does not read it (FS-005.3.12).
- **FS-005.3.33** When a disk's profile has no sequential read speed (a disk too full for the probe file, or not writable), `fit` reads the speed (FS-003.3.15, `storage_read_in_place`) from the first candidate on that disk whose folder holds a file that can tell (at least the probe size, not held in memory, FS-003.3.20), and uses it for that candidate and those after it. It times one file per disk: a disk too slow for the time limit has the speed of FS-003.3.19 and is not tried again for each model. `fit --start` profiles the model's own folder, which reads the same files, so `fit` no longer misses a speed that `--start` finds.
- **FS-005.3.34** Ranking policy. `rank(plan, estimate)` orders plans, within a backend and between backends (FS-006.3.16), and breaks the tie of FS-005.3.8, in three groups:
  1. a speed that can be trusted (`Estimate.trusted_tps`), higher first. For a `modeled`, `calibrated` or reliable `measured` estimate (FS-007.3.31) it is `low`. For a low-confidence one (`Estimate.low_confidence`: measured, but counted from stream events) it is the smaller of the measured speed and `unmeasured_tps`, the `low` that plan has without the run, calibration included;
  2. a low-confidence speed whose plan has no modeled speed to check it against, higher first;
  3. an unknown speed, in policy order (FS-005.3.27).

  Equal ranks go to the earlier policy, then to the earlier of `engines`; nothing else, such as the basis or the order of the log, decides. Why: one event can hold part of a token or many, so a count of events can be wrong by a factor in either direction, and too high a figure would win every comparison. Capped this way, such a run can lower a plan's rank but never raise it. A modeled speed is not taken as better than a measured one: a reliable run replaces the model whether it is faster or slower, and a low-confidence run below the model still counts. `basis`, `assumed` and `decode_tps` keep saying what was measured. Whether a plan fits is decided before, by the policies alone (FS-005.3.2).
- **FS-005.3.35** Limitation: one GPU. The planner and the estimator use the first GPU `nvidia-smi` lists (GPU 0): its free memory is the GPU budget and its bandwidth the GPU speed. Other GPUs are profiled (FS-003) and ignored, so on a machine with several, `fit` can report a model as not fitting, or place it partly in RAM, that an engine splitting it across GPUs could run. Their memory is never added up: a split needs an engine that shards the model, room on each GPU for its share, KV cache and overhead, and traffic between GPUs that the estimator does not model. `relaylm setup --team` does split a model with vLLM and does not use this planner. `shortcut: GPU 0 only; plan per GPU when a backend here can shard.`

## 4. Design

Files changed:

- `src/relaylm/ami/planner.py` (`Plan`, the four policies, `plan_best`) and `src/relaylm/ami/estimator.py` (`Estimate`, `estimate`).
- `src/relaylm/ami/catalog.py`: candidate list. Registry models come from `REGISTRY` in `src/relaylm/models/registry.py` through `ModelArchitecture.from_spec`; the MoE entries are added by hand from the models Colibrì lists as supported, with their numbers taken from each model card.
- `src/relaylm/cli/app.py`: the `fit` command.
- `docs/guide.md`, `docs/config.md` (the `ami.min_tokens_per_s` row), and `tests/unit/test_ami_planner.py`, `tests/unit/test_ami_estimator.py`, `tests/unit/test_cli_fit.py`.

Bandwidths used: GPU tier from the GPU memory bandwidth, RAM tier from the measured RAM bandwidth, NVMe from the measured block read at the model's read size (FS-005.3.16), and the load time from the measured sequential read. A tier whose bandwidth is `unknown` leaves the speed of any plan reading it unknown, not the plan infeasible (FS-005.3.27). Expert cache hit rates and the overlap of disk reads with compute are bounded, not measured: the range runs from a cold cache without overlap to a warm cache under skewed routing with full overlap. Measured runs (FS-007.3.15) correct the disk and compute terms on the same hardware. Not modeled: queue depths other than 1 and 8, prefetch, expert locality across tokens, the page cache, and thermal limits; calibration absorbs them.

Flow in `fit`, per candidate: `plan_best` without history gives feasibility and the hardware-only row; when any plan fits, `pick` (FS-006.3.33) gives the backend, its plan and its speed, if known. `pick` runs whether or not `plan_best` had an estimate. The planner and the estimator know no backend: a backend's measured runs reach `estimate` only as the `History` argument that `pick` passes.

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
  > Deprecated by [FS-005.6.23](FS-005-ami-memory-planner-and-performance-estimator.md) on 2026-12-22.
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
- **FS-005.6.22** Verifies FS-005.3.25, FS-005.3.27. With the RAM bandwidth unknown, a dense model that fits RAM only, and a logged run at 7.5 tok/s by a backend that can run `ram-resident`: `fit` shows 7.5 tok/s with basis `measured` on that backend, `status` is `ok`, and the model is the largest useful one.
- **FS-005.6.23** Verifies FS-005.3.26, FS-005.3.27. For every plan returned in the tests, the GB used in the GPU and RAM tiers is at most the free memory times `SAFETY_MARGIN`; a 700B MoE on a disk with 10 GB free still gets a `stream-experts` plan; so does one on a disk whose sequential read is `unknown`, with `estimate` `None` without history and `measured` with a matching run; with storage kind `windows-mount`, `stream-experts` returns `None`.
- **FS-005.6.24** Verifies FS-005.3.27. With the RAM bandwidth unknown and two plans that fit, `plan_best` returns the first in policy order with a `None` estimate; when only the later one has an estimate, it returns that one; for a model no policy fits, it returns `None`.
- **FS-005.6.25** Verifies FS-005.3.25, FS-005.3.29. One `fit --json` run over four stubbed models and a name that cannot be analyzed gives the statuses `does_not_fit`, `no_backend`, `speed_unknown`, `ok` and `error`; `problem` is on exactly the rows without a speed; the `speed_unknown` row has its backend, policy and tier sizes and `null` speeds; the text output says `speed unknown (not enough data)` for it.
- **FS-005.6.26** Verifies FS-005.3.29. A model that fits, whose speed is unknown and that no backend can run, is printed with `fits, but no backend can run it` and each backend's reason, and has `backend_problems` in the JSON.
- **FS-005.6.27** Verifies FS-005.3.30. With only a `speed_unknown` model, `fit` prints both lines and exits 0, `largest_useful` is `null` and `largest_speed_unknown` names it; with a smaller useful model beside it, the useful one is `largest_useful` and the other is named too; with a larger useful model, it is not printed; a `speed_unknown` model whose card allows under `MIN_CONTEXT_TOKENS` is not named.
- **FS-005.6.28** Verifies FS-005.3.31. With a 700B MoE modeled under the minimum and measured at 3 tok/s from `usage`, and a useful 7B, `largest_useful` and `largest_fit` both name the MoE and no `Largest model this hardware fits` line is printed.
- **FS-005.6.29** Verifies FS-005.3.28. With a bandwidth unknown and only a run of another model for the same backend and policy, the speed stays unknown.
- **FS-005.6.30** Verifies FS-005.3.32. With the largest useful model blocked in another case, `fit` names the next one as largest useful and largest fit and shows the blocked row in the text and JSON; named, also by another name for the same files, it stays blocked without being looked up, and `--start` exits 1; a string, a map or a list holding a number is refused; `null` and `[]` block nothing.
- **FS-005.6.31** Verifies FS-005.3.33. With the disk speed unknown and three models on the disk, the first without a file that can tell: the speed is timed once, from the second, and the streaming model after it has a speed; when that read is too slow, it is not repeated and the model is modeled as slow; a folder that cannot be read gives no speed and no error; with no model on the disk, nothing is read.
- **FS-005.6.32** Verifies FS-005.3.34. With a backend modeled at 76.8 tok/s on the GPU and another modeled at 8.6 in RAM, a `stream_events` run of 500 tok/s by the second does not make `pick` take it, in either engine order; the same speed from `usage` does. A `stream_events` run of 500 by the first keeps it ahead, shown as measured at 500; a `usage` run of 5 by it puts the second ahead. An event speed under the model ranks as itself; one above it ranks as the calibrated model. A 70B model counted at 30 tok/s and modeled at 0.5 is not useful at a minimum of 2, so a 7B one at 40 is the largest useful; with nothing to check the 30, the 70B is.
- **FS-005.6.33** Verifies FS-005.3.34. With no bandwidth known, a backend with only a run without a token source is picked over one with no run, and a backend with a reliable run of a lower speed is picked over it, in either engine order.
- **FS-005.6.34** Verifies FS-005.3.34. Three backends with the same speed from the same source, or with no run, give the first of `engines`, whatever the order of the log.
- **FS-005.6.35** Verifies FS-005.3.35. A second, larger GPU changes none of the plans.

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
- 2026-12-22: FS-005.3.13 replaced by FS-005.3.26 (FS-005.6.11 by FS-005.6.23), and FS-005.3.25, FS-005.3.27 to FS-005.3.31 added: an external review found that `fit` skips the backends, and so their measured speeds, when the hardware-only estimate is unknown. Checking it showed that an unknown disk speed also removed the streaming plan itself, so a Colibrì model that had been measured was reported as `does not fit`, and that a model measured faster than modeled gave a `largest_fit` smaller than `largest_useful`.
- 2026-12-22: FS-005.3.32 added with FS-007.3.26, on a user decision: a way to stop `fit` from recommending a model that does not run well on a machine, whatever its measured speed.
- 2026-12-22: FS-005.3.33 added: on a full disk `fit` looked for a file to time only in the model folder itself, while `fit --start` looked in the model's own folder, so the two could rank plans differently.
- 2026-12-23: FS-005.3.34 added after an external review: a speed counted from stream events, which can be far too high, ranked like an exact one, so it could make a backend win over one with a credible estimate, or a model count as useful (FS-005.3.8 amended).
- 2026-12-23: FS-005.3.35 added: the planner has always used GPU 0 only, which no spec or guide said.
