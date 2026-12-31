---
type: Capability
title: "Optimize for a use case"
description: "Adds relaylm optimize and a workload question on the first setup: the user names one of eleven workloads and an objective, and RelayLM shortlists built-in models and matching ones from known Hugging Face publishers by estimate, benchmarks a few configurations on this machine, runs the best one, and saves it as a profile that setup uses from then on."
tags: [feature-spec]
x-fs-id: FS-013
x-fs-status: approved
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: ""
x-fs-depends-on: ["FS-005", "FS-006", "FS-007", "FS-010", "FS-012"]
x-fs-deprecates: []
x-fs-created: "2026-12-29"
---

# FS-013 Optimize for a use case

Original prompt: [FS-013 prompt](prompts/FS-013.md).

## 1. Context

`relaylm setup` picks the largest model that fits and starts it with fixed engine settings. It does not ask what the model is for, and it does not measure whether other settings are better. `relaylm fit --start` measures, but only one short prompt set, and it varies the backend and the placement, not the engine's settings.

What the code does today, checked on 2026-12-29 against `main` at `9757380`:

| Part | Today |
|---|---|
| Quantization | One GGUF file per model in the registry, although the same repositories hold Q4_K_M to Q8_0 |
| GPU offload in llama.cpp | All layers (`-ngl 999`) or none. The planner has a `gpu-layers` policy, but no backend runs it |
| KV cache | Always q8_0 |
| Batch and microbatch | Never set |
| Benchmark | Prompts of about ten tokens, so its time to first token says nothing about a coding agent, whose first prompt is over 8,000 tokens |
| Coding models | None in the registry, so `qwen-coder` names nothing |
| AMD and Intel GPUs | Not detected; the CPU is used |

Measured the same day on an RTX 3060 Ti (8 GB, about 6 GB free), 64 GB RAM, Windows, llama.cpp `b13043`, one prompt per row:

| Model and settings | Prompt | Reading it | Decode | GPU memory |
|---|---|---|---|---|
| Qwen3-4B Q4_K_M, 16k context, as setup runs it | 6,937 tokens | 3,152 tok/s | 67.6 tok/s | 3.9 GB |
| The same again | 6,937 | 3,166 | 67.9 | 3.9 GB |
| `-ub 2048` | 6,937 | 3,206 | 67.6 | 4.1 GB |
| f16 KV cache | 6,937 | 3,235 | 73.8 | 4.7 GB |
| 24 of 36 layers on the GPU | 6,937 | 1,707 | 14.0 | 2.7 GB |
| Qwen3-30B-A3B Q4_K_M (18.6 GB), 32k context, placed by llama.cpp's `--fit` | 3,257 | 77; again, files cached: 82 | 24.8; 24.5 | not isolated |
| The same with `-ub 2048` | 3,257 | **552** | 23.4 | not isolated |

This shapes the design:

- **Which setting matters depends on where the model lives.** The microbatch size does nothing for a model that is wholly on the GPU, and makes reading a prompt about 7 times faster for one whose experts are in RAM. No fixed default is right for both.
- **A configuration costs 5 to 50 seconds to test** once its files are on disk. Downloads, not benchmarks, are the expensive part.
- **llama.cpp places a model that does not fit by itself.** `--fit` put a mixture-of-experts model of 18.6 GB on an 8 GB card, at a useful speed, so RelayLM does not need to search for a layer count.
- **Two equal runs differed by under 1%**, so a difference of 5% is real on an idle machine.

## 2. Scope

### In scope

- `relaylm optimize`, with `--model`, `--workload` and `--objective`.
- The choice of workload and objective on the first `relaylm setup`.
- Eleven workloads, each mapped to Hugging Face tags, and a live search for matching models of known publishers.
- Keeping `relaylm-auto` on this machine, for workloads with private data.
- vLLM and llama.cpp on one NVIDIA GPU, and llama.cpp on the CPU, wherever `setup` runs them: containers and Windows processes.
- Quantization, GPU offload, context window, KV cache type, batch and microbatch size, and the choice of engine.
- A saved profile that `relaylm setup` uses.
- More quantizations per registry model, and one coding model.

### Out of scope

- **AMD, Intel and Apple GPUs, unified memory, Vulkan and ROCm** (user decision). They need a spec of their own for detection and memory sizing. llama.cpp publishes `server-vulkan` and `server-rocm` images of the pinned build, so `optimize` can then treat them as one more engine.
- Measuring the quality of answers. Quality is ranked by model size and bits per weight (FS-013.3.9).
- Colibrì, which `fit --start` measures; team mode; `--native`; several GPUs.
- Models of publishers that are not on RelayLM's list (FS-013.3.40), and models without a GGUF file, unless they are in the registry.
- Checking that a model is fit for clinical, financial or any other professional use. A tag on Hugging Face is the uploader's own claim.
- Speculative decoding, thread counts, and tuning a server while it is in use.
- Running `optimize` by itself, for example after an update.

## 3. Requirements

### Command

- **FS-013.3.1** `relaylm optimize [--model NAME] [--workload W] [--objective O] [--yes]`. The objective defaults to `balanced`. The workload has no default (user decision): without it, the command asks as FS-013.3.45 describes, and with `--yes` or without a terminal it stops with exit code 2. No engine setting is an option: finding them is the command's job. Another value stops with exit code 2 and lists the valid ones.
- **FS-013.3.2** `--model` takes the name of a candidate (FS-013.3.3) or part of one. It is split at `/`, `-` and `_`, and every part must begin a part of the candidate's name, whatever the case: `qwen-coder` finds `Qwen/Qwen3-Coder-30B-A3B-Instruct`, and `qwen3-4b` does not find `Qwen3-14B`. With several matches, all are candidates. With none, the command stops with exit code 2 and lists the registry.
- **FS-013.3.3** Without `--model`, every registry model is a candidate (user decision), and so is every model that the search of FS-013.3.39 finds.
- **FS-013.3.4** The command stops with exit code 2, before it changes anything, in team mode and when no container runtime or Windows process mode is available.

### Workloads and objectives

- **FS-013.3.5** A workload fixes what is measured and what is good enough:

  | Workload | For | Context | Prompt / reply, in tokens | First token within | Decode at least |
  |---|---|---|---|---|---|
  | `coding` | Coding agents | 32,768, else 16,384 | 8,000 / 256 | 15 s | 20 tok/s |
  | `chat` | General conversation | 16,384 | 500 / 256 | 2 s | 10 tok/s |
  | `documents` | Questions about long texts | 32,768 | 24,000 / 512 | 60 s | 10 tok/s |
  | `evaluation` | Judging the output of other models | 16,384 | 4,000 / 256 | 10 s | 10 tok/s |
  | `red-teaming` | Authorized security and safety testing | 16,384 | 1,000 / 512 | 5 s | 10 tok/s |
  | `translation` | Translating text | 16,384 | 1,000 / 1,000 | 5 s | 15 tok/s |
  | `summarization` | Shortening long texts | 32,768 | 24,000 / 512 | 60 s | 10 tok/s |
  | `clinical` | Medical texts and questions | 32,768, else 16,384 | 8,000 / 512 | 30 s | 10 tok/s |
  | `financial` | Financial texts and questions | 32,768, else 16,384 | 8,000 / 512 | 30 s | 10 tok/s |
  | `research` | Scientific papers and questions | 32,768 | 24,000 / 1,000 | 60 s | 10 tok/s |
  | `education` | Teaching and exercises | 16,384 | 1,000 / 512 | 3 s | 10 tok/s |

  Where the table says "else 16,384", that context is used for a model only when it does not fit at 32,768, or misses the speed goal there by estimate. No workload goes below 16,384, the least that agents configured by RelayLM need (user decision). Only `coding` requires tool calls (FS-013.3.25).
- **FS-013.3.6** *Turn time* is the time to first token plus the reply's tokens over the decode speed. It is what the user waits for, and it is how configurations of one model are compared.
- **FS-013.3.7** An objective decides which configuration wins:

  | Objective | Winner |
  |---|---|
  | `balanced` | The highest quality that meets both goals of the workload |
  | `quality` | The same, with goals four times looser |
  | `speed` | The shortest turn time |

  Among configurations of equal quality, the shortest turn time wins.
- **FS-013.3.8** Models under 3B parameters (`AGENT_MIN_PARAMS_B`) are candidates only when no larger one fits or when `--model` names them. Otherwise `speed` would always pick the smallest model.
- **FS-013.3.9** Quality is ranked by total parameters, then by bits per weight. The parameters of a model made for the workload count 1.25 times, so it ranks above a general model of similar size, whatever the workload (user decision). A model is made for a workload when the search of FS-013.3.39 finds it there or the registry marks it. One that the registry marks ranks above all others, so a larger model that strangers tagged does not take its place (user decision); today that is Qwen3-Coder, for `coding`. No quantization under 4 bits is a candidate. The output calls this `ranked by size`, never a measured quality.
- **FS-013.3.10** When nothing meets the goals, the configuration with the shortest turn time wins, runs and is saved, and the output names the goal it misses and by how much (user decision).

### Choosing what to test

- **FS-013.3.11** Candidates come from FS-005's plans and estimates, at the workload's context, with the memory of the server that will be paused counted as free. A candidate that does not fit, or whose estimated decode speed is under the goal, is not tested. When that leaves none, the fitting candidate with the highest estimated speed is tested. One of unknown speed ranks below the others.
- **FS-013.3.12** The engine is the one `setup` would use (`pick_backend`). The other one is tested as well only when it can run the model and both its image and the model's files are already on disk. A model with GGUF files only, from the search or the registry (FS-013.3.36), runs on llama.cpp on every machine; its image then counts as a download.
- **FS-013.3.13** Of the remaining candidates, the one that the objective ranks first by estimate is tested first. The next is tested only when that one misses a goal or fails to start. For `speed`, candidates whose files are on disk are tested in any case, within the limits of FS-013.3.16; for the other objectives one ranked lower could not win any more.
- **FS-013.3.14** For llama.cpp, a candidate is tested in steps, and a step is kept only when it shortens the turn time by more than 5%:
  1. Setup's settings. A model that fits is wholly on the GPU; one that does not is placed by llama.cpp (`-ngl` left out, so that `--fit` applies).
  2. `-t 8`, when part of the model runs on the processor and it has more than 8 cores. In a virtual machine, which Docker Desktop and WSL2 are too, llama.cpp cannot see which cores are fast and starts a thread for each; they then wait for each other.
  3. `-ub 2048`, with the batch at its default of 2,048.
  4. f16 KV cache, when it fits by estimate.

  vLLM has one step, the arguments `setup` computes for the workload's context, because it sizes its KV cache and batches by itself.
- **FS-013.3.15** A configuration that does not start, or runs out of memory, is recorded as failed and the next one is tested. It never ends the command.
- **FS-013.3.16** One run tests at most 8 configurations and starts no new one after 15 minutes of testing, downloads not counted. When a limit ends the search, the output says so.

### Downloads

- **FS-013.3.17** Before anything is stopped or downloaded, the command prints what it will test, what it must download with sizes, and how long the local model will be away. It asks once; `--yes` answers. Answering no changes nothing.
- **FS-013.3.18** Only the candidate ranked first by estimate is downloaded (user decision). When it misses a goal, one more may be downloaded, after another question with its size, which `--yes` also answers. A run never downloads more than two. An engine image counts as a download.
- **FS-013.3.19** The first download finishes before the running server is stopped. A download that does not fit the disk is refused with the size and the free space.

### The running server

- **FS-013.3.20** The model server of `setup` is stopped for the tests, and so is one of `fit --start`, because both hold memory (user decision). The question of FS-013.3.17 says that agents get no local answers meanwhile and, when a cloud provider is configured, that `relaylm-auto` sends their prompts there. They are not held back (user decision), except when FS-013.3.43 keeps them on this machine: then they fail until the tests end, and the question says that instead.
- **FS-013.3.21** Test servers listen on `127.0.0.1` on a free port of their own and are not registered with the router. Agents' prompts would distort the measurement, and would be answered by a server that is about to stop.
- **FS-013.3.22** The winner then runs in place of setup's server, on its port, and the router is rebuilt with its context and measured decode speed, as FS-010 does. Agent configuration is refreshed as `setup` does.
- **FS-013.3.23** On any error, on Ctrl-C, and when no configuration works, the test server is stopped and the previous servers are started again with the arguments they had. The previous profile stays. If they do not start either, the command says so and names `relaylm setup`.

### Measuring

- **FS-013.3.24** The benchmark sends three prompts of the workload's length, built from text in the source. Each begins differently, so that no server answers from its prompt cache. No user data is sent. When the first token of a prompt takes over twice the workload's goal, or its reply comes at under half the speed goal, the prompts after it are not sent, and a request that ends at the limit of 5 minutes counts as too slow: a model in RAM can need minutes to read one long prompt, and the next step often makes it much faster. The figures are medians, measured as FS-007.3.9 and FS-007.3.28 to FS-007.3.32 define them. `relaylm bench` keeps its own prompts.
- **FS-013.3.25** The tool-call probe (`probe_tool_calls`) runs on every model tested. For `coding`, a configuration can win only when it succeeds. For the other workloads, FS-013.3.42 applies.
- **FS-013.3.26** Peak memory is the highest GPU memory in use during the test minus what was in use before the server started. Without a GPU, the estimate is shown and marked `estimated`.
- **FS-013.3.27** Confidence: `High` when tokens were counted exactly and the three decode speeds are within 10% of their median; `Medium` when counted exactly but further apart; `Low` when counted from stream events. A `Low` result never beats a better one of the same quality.
- **FS-013.3.28** Each test is recorded in the telemetry log with the workload and the settings that are not setup's, as optional fields. Lookups that predict a plan or a route use a line only when its settings are those of the plan in question. A line without settings has setup's defaults and stays valid.

### Result and profile

- **FS-013.3.29** The output lists the tested configurations with their figures, then the winner:

  ```text
  Model:      Qwen/Qwen3-Coder-30B-A3B-Instruct (30.5B)
  Hardware:   NVIDIA GeForce RTX 3060 Ti, 8 GB; 64 GB RAM
  Workload:   coding, balanced

  Recommended configuration
    Backend:           llama.cpp / CUDA
    Quantization:      Q4_K_M
    Context:           32,768
    GPU offload:       Partial (placed by llama.cpp)
    KV cache:          q8_0
    Batch / microbatch: 2,048 / 2,048
    Peak GPU memory:   6.1 GB
    First token:       14.5 s for 8,000 tokens (goal: 15 s)
    Generation speed:  23.4 tokens/sec (goal: 20)
    Confidence:        High

  Running now, and saved for future setups. Undo with: relaylm optimize --reset
  ```

  The figures are an illustration, not a measurement of this command.
- **FS-013.3.30** The winner is saved as `optimized` in `config.yml`: workload, objective, model, GGUF file with its repository's commit and SHA-256, backend, context, KV cache type, microbatch, threads, offload, the measured figures, the machine's key, the engine's version and the date. There is one profile; the next `optimize` replaces it. It is written only after the winner answers.
- **FS-013.3.31** `relaylm setup` without `--workload`, `--models`, `--backend`, `--max-model-len` or `--team` uses the profile, and says so in one line. Its server then has the signature of the running one, so it is reused and nothing restarts.
- **FS-013.3.32** `setup` picks as it does today, and says why, when the profile is of another machine or does not fit the free memory now, or when its model is from the registry and no longer there, or its file is neither on disk nor to be downloaded with the saved SHA-256. The profile stays saved. When only the engine's version differs, `setup` uses the profile and suggests running `optimize` again.
- **FS-013.3.33** `relaylm optimize --reset` removes the profile and changes nothing else. The next `setup` picks by itself again.
- **FS-013.3.34** Agents that worked with setup's server keep working after `optimize` with any workload, unless the user accepts a model without tool calls (FS-013.3.42): the winner has a context of at least 16,384 tokens, and the refreshed agent configuration states it.

### Registry

- **FS-013.3.35** A registry model lists its Q4_K_M, Q5_K_M, Q6_K and Q8_0 files, as far as its repository has them, with their sizes and SHA-256 (user decision). Other variants of 4 bits and more are left out: they are close in size to one of these. `setup` without a profile keeps using the file it uses today.
- **FS-013.3.36** `Qwen/Qwen3-Coder-30B-A3B-Instruct` and `Qwen/Qwen3-30B-A3B` are added, with the GGUF files that `unsloth` publishes, for llama.cpp only. `setup` never picks them by itself, and `fit` does not list them by itself, so the choices of both do not change. The first is marked as a coding model. The SHA-256 of each `unsloth` file is pinned in the registry, and a file that does not match is not loaded (user decision). If Qwen3-Coder fails the tool-call probe on the pinned llama.cpp, the pin moves to a build where it passes, and the registry's other GGUF models are tested again on that build (user decision). If no build passes, the user decides again.
- **FS-013.3.37** `gguf_gb` holds decimal GB, as its comment says. Until #77 all five values were GiB (Qwen3-4B is entered as 2.33, and its file has 2.50 GB), and `gguf_weights_gb` converts them again, so weights are taken 7% too small. llama.cpp's overhead of 0.6 GiB was measured against those sizes and hides most of the error for the files used today, but not for larger ones, so it is set again from the same measurements (0.3 GiB). This was fixed first, in a pull request of its own (user decision; #77), since choosing between quantizations rests on these sizes.

### Finding models on Hugging Face

- **FS-013.3.38** Each workload maps to tags on the Hub. The Hub's *tasks* cover only two of the workloads, so the others use tags that uploaders choose. One `filter` parameter takes both kinds.

  | Workload | Kind | Hub filter, any of |
  |---|---|---|
  | `coding` | Tag | `code`, `coder` |
  | `evaluation` | Tag | `evaluation`, `judge` |
  | `red-teaming` | Tag | `red-teaming`, `red-team`, `cybersecurity`, `security` |
  | `translation` | Task | `translation` |
  | `summarization` | Task | `summarization` |
  | `clinical` | Tag | `medical`, `clinical` |
  | `financial` | Tag | `finance`, `financial` |
  | `research` | Tag | `science`, `research` |
  | `education` | Tag | `education`, `math` |
  | `chat`, `documents` | None | No search: these are what general models are for |

- **FS-013.3.39** The command searches the Hub when it runs, for GGUF models with one of the workload's tags, by each publisher of FS-013.3.40 (user decision). The registry's models stay candidates. When the Hub cannot be reached within 20 seconds in all, or finds nothing, the command says so in one line and goes on with the registry. The search sends no token and nothing about the user or the machine, only the tags and the publishers.
- **FS-013.3.40** The list of publishers is in the source: `Qwen`, `google`, `tencent`, `ibm-granite`, `ggml-org`, `unsloth` and `bartowski`. It is the publisher of the files that counts. When the model was made by someone else, the question before the download names them (user decision).
- **FS-013.3.41** A model that the search finds is a candidate only when all of this holds, checked before any download:
  - It has a GGUF file of 4 bits or more, a chat template, and a context length of at least the workload's.
  - For `coding`, its chat template mentions tools. Without that, it could never win (FS-013.3.25).
  - The pinned llama.cpp knows its architecture, and the Hub's task for it, if set, is one that answers in text.
  - It is not a merge of several models, and it is open to download without a license step.
  - It is not marked as uncensored, by a word such as `uncensored`, `abliterated`, `heretic` or `decensored` in its name or tags. For `red-teaming` such models are candidates and are labeled `uncensored`; downloading one needs a confirmation of its own, which `--yes` does not give: with `--yes` they are left out (user decision).

  Its size and layout come from the file's header, which FS-005's analyzer already reads without downloading the file. The question of FS-013.3.17 names the publisher, the maker, the license and the tag that matched. The maker is given as the model that the page says it was made from (`made from Qwen/Qwen2-7B`), since a page may name either the original or the model it was trained from; a repackager's page without one says `maker not stated`. The download is fixed to the commit that was looked at, and the file's SHA-256 is compared with the one the Hub states before a server loads it.

### Agents and private data

- **FS-013.3.42** When the winner of a workload other than `coding` fails the tool-call probe and RelayLM has configured a coding agent, or finds one installed that the first `setup` will configure, the output says that the agent will not work with the local model, and asks before switching; `--yes` answers. On no, the best tested configuration that passed the probe wins, or else the old server comes back. Without an agent there is neither a question nor a warning, since not every user codes (user decision).
- **FS-013.3.43** For `clinical` and `financial`, the command asks whether prompts must stay on this machine. The default is yes, and `--yes` gives the default (user decision). `--local-only` and `--no-local-only`, on `optimize` and `setup`, answer it, and set or lift it with any workload. Without a cloud provider nothing is asked and it is set, so that a provider added later gets no prompts unnoticed.
- **FS-013.3.44** Local-only is saved in `config.yml`, and stays until `--no-local-only`, also after another workload is chosen and after `optimize --reset`; each `setup` and `optimize` prints that it is on. `relaylm-auto` then has only local models and no cloud fallback: a prompt that is too long, or that comes while no local server runs, gets an error that says why. A cloud model that an agent asks for by its own name still goes to the cloud, and the output says so. `setup` sizes the context as it does without a cloud provider.

### First setup

- **FS-013.3.45** The first `relaylm setup`, one with no model saved in `config.yml`, lists the workloads with their one-line descriptions and asks for one, then asks for the objective. No workload is preselected; Enter asks again (user decision). For the objective, Enter means `balanced`.
- **FS-013.3.46** `setup` takes `--workload` and `--objective`, which answer the questions, and on a later run choose again. Without `--workload`, nothing is asked and `setup` works as it does today with `--yes`, without a terminal, with `--models`, `--backend`, `--max-model-len` or `--team`, and on every later run. `--workload` together with one of those four options stops with exit code 2 and names `relaylm optimize --model`.
- **FS-013.3.47** After the choice, `setup` downloads the one model ranked first by estimate, and tests only the steps of FS-013.3.14 on it, at most three configurations (user decision). It never downloads a second model. The best of them runs and is saved as the profile. When it misses a goal, the output says which, and that `relaylm optimize` compares more models. When no step works, `setup` goes on as it does today without a profile, and says so; it does the same while servers of another install, or of another runtime, still hold the memory. A setup with a profile does not ask for a Hugging Face token, since nothing is left to download.

## 4. Design

- `src/relaylm/ami/optimize.py`: workloads, objectives, ranking and the search. Pure functions, except for one loop that is given `start`, `measure` and `stop`.
- `models/registry.py`: a tuple of further GGUF files per model, and a mark for coding models. A candidate is the `ModelSpec` with its `gguf` and `gguf_gb` replaced, so that sizing, download and arguments work unchanged.
- `container/vllm.py`: `VLLMOverrides` gets the KV cache type, the microbatch and the offload mode. They are `None` by default, as `team` is, so existing signatures stay the same and no server restarts after an update. Test servers use `VLLMManager` with another port, without the router's network alias.
- `ami/bench.py`: `run` takes the prompts as an argument.
- `ami/telemetry.py`: the optional fields, and the filter on settings in `TelemetryHistory` and `latest_speed`.
- `src/relaylm/ami/hub.py`: the workloads' tags, the publishers, the search and the checks of FS-013.3.41. Headers are read by `ami/analyzer.py`, and the architectures that the pinned llama.cpp knows are a list next to its pin.
- `router/litellm.py`: `build_litellm_config` leaves the cloud models out of `relaylm-auto` and its fallbacks when local-only is set.
- `cli/app.py`: the command, and in `_run_setup` the questions and the profile, which is read in one place.
- No new dependency.

`shortcut: two settings are tried one after the other, not every combination; search them together if they turn out to interact.`

`shortcut: the publishers are a fixed list in the source; make it configurable when users ask for others.`

`shortcut: the workloads' goals are fixed numbers chosen by judgment; make them configurable if users disagree with them.`

## 5. Security and rollback

- Downloads come over HTTPS from the registry's fixed repositories, or from the publishers of FS-013.3.40. `unsloth` is a new publisher whose files the engine parses, so the threat model gets a row for it in the pull request that adds the models. Each of its files has its SHA-256 pinned in the registry and checked before a server loads it (FS-013.3.36).
- The live search is a new trust boundary, so the threat model gets rows for it in the same pull request: a harmful file or model from a listed publisher, or from a maker whose model one of them repackaged, and a misleading tag. The controls are the list of publishers, the checks before the download, the confirmation that names the maker, and an engine that runs in a container where there is one. The SHA-256 from the Hub shows that the file arrived intact and is the one looked at. It does not show that the file is harmless.
- The search tells Hugging Face which kind of model is wanted, such as `medical`, from the user's address. It sends no prompts.
- `clinical` and `financial` print once that the model's answers are not checked and need a professional's review.
- Test servers have no key, so they listen on loopback only. In a container the published port is bound to `127.0.0.1`.
- While the local server is away, prompts for `relaylm-auto` go to the cloud provider (threat I-2, already accepted), unless local-only is set. The question before the start says which.
- The log and the profile hold model names, settings and speeds, never prompts or paths.
- Every wait has a limit: 15 minutes for a start, as in `setup`, and 5 minutes for each benchmark request.
- If the command is killed or the machine restarts during a test, the old server stays stopped. `relaylm setup` starts it again and removes a test server left behind.
- Rollback: `relaylm optimize --reset`, then `relaylm setup`. An older RelayLM ignores `optimized`. It also ignores local-only, so someone who goes back to one and needs prompts to stay here must remove the cloud provider; the guide says so.

## 6. Acceptance criteria

Automated, with stubs for servers, GPU and downloads:

- **FS-013.6.1** Verifies FS-013.3.1 to FS-013.3.4. The default objective; no workload asks, and stops with `--yes`; `qwen-coder`, `qwen3-4b`, several matches and none; each refusal leaves the running server alone.
- **FS-013.6.2** Verifies FS-013.3.5 to FS-013.3.10. With one table of measured results, each objective picks its winner; with none meeting the goals, the shortest turn wins and the missed goal is printed; a 0.6B model wins `speed` only when named or alone; a model made for the workload ranks above a general one of equal size and below one twice as large, and gets no preference for another workload.
- **FS-013.6.3** Verifies FS-013.3.11 to FS-013.3.13. On stubbed machines with 8 GB, with 24 GB and without a GPU, the candidates and their order; memory of the server to be paused counts as free; the other engine is tested only with its image and files on disk.
- **FS-013.6.4** Verifies FS-013.3.14 to FS-013.3.16. The arguments of each step; a gain of 4% is dropped and one of 6% kept; a failed start goes on to the next; the ninth configuration is not started.
- **FS-013.6.5** Verifies FS-013.3.17 to FS-013.3.19. Answering no stops and downloads nothing; the download ends before the server stops; a second download asks again; there is never a third; a full disk is refused.
- **FS-013.6.6** Verifies FS-013.3.20 to FS-013.3.23. The order of stop, tests, start and router build; a test server is on loopback, on another port, and not in `endpoints.json`; after an exception and after Ctrl-C at each stage the old server runs with its old arguments and the old profile is unchanged.
- **FS-013.6.7** Verifies FS-013.3.24 to FS-013.3.27. Against a fake streaming server: three prompts that differ from their first words; a failed tool-call probe excludes a configuration from `coding` only; each confidence level.
- **FS-013.6.8** Verifies FS-013.3.28. A test with an f16 cache does not change what `fit` predicts or the speed the router gets for setup's defaults; old lines still count.
- **FS-013.6.9** Verifies FS-013.3.29 to FS-013.3.34. `setup` after `optimize` reuses the server; each option that overrides the profile; each reason to ignore it; `--reset`; the winner of each workload has a context of at least 16,384, and the agent configuration states it.
- **FS-013.6.10** Verifies FS-013.3.35 to FS-013.3.37. `setup`'s choice on stubbed machines is the same as before the new entries; GGUF sizes match the files' sizes on Hugging Face; a file with another SHA-256 is refused; the signatures recorded in `test_windows.py` still hold.
- **FS-013.6.17** Verifies FS-013.3.38 to FS-013.3.41. Against recorded answers of the Hub: the filters of each workload; each reason to leave a model out; an uncensored model appears only for `red-teaming`, labeled, and never with `--yes`; the question names publisher, maker, license and tag; a file with another SHA-256 is refused; no token is sent; with the Hub down, slow or empty, the registry's models are used.
- **FS-013.6.18** Verifies FS-013.3.42 to FS-013.3.44. A winner without tool calls asks only when an agent is configured; the default, `--yes`, both options and no provider; the router configuration of `relaylm-auto` then names no cloud model, also as a fallback, before the tests start and after a later `setup`, another workload and `--reset`.
- **FS-013.6.19** Verifies FS-013.3.45 to FS-013.3.47. The questions on the first `setup` and on no later one; each option that skips them; the exit codes; one download and at most three configurations; the fallback when no step works.

By hand:

| Item | Case | Where |
|---|---|---|
| **FS-013.6.11** | `optimize --workload coding --yes` in process mode, then `setup --yes`: the server is reused, and an agent works through the router | This PC (RTX 3060 Ti) |
| **FS-013.6.12** | The same with Docker Desktop, from Windows and from WSL2 | This PC |
| **FS-013.6.13** | Ctrl-C during a test: the old server answers again | This PC |
| **FS-013.6.14** | No configuration tested by hand on this PC, one setting at a time, beats the winner's turn time by more than 10% | This PC |
| **FS-013.6.15** | `optimize` without a GPU | This PC, with the GPU hidden |
| **FS-013.6.16** | vLLM as the first engine | The 24 GB machine |
| **FS-013.6.20** | A first `setup` with `translation`, with an empty RelayLM configuration: a model is chosen, tuned and answers, and the time is noted | This PC |
| **FS-013.6.21** | The live search for all eleven workloads: the candidates make sense to a reader | This PC |

## 7. Decomposition and dependencies

Seven pull requests, each usable by itself:

1. The size fix (FS-013.3.37). Done in #77.
2. Registry: the further files and the two models (FS-013.3.35 and FS-013.3.36), with the threat model row, and a newer llama.cpp if Qwen3-Coder needs one.
3. Engine settings, benchmark prompts and telemetry fields (FS-013.3.24 to FS-013.3.28), with nothing that uses them in `setup`.
4. Local-only routing (FS-013.3.44) with its options on `setup`. It comes before the command, so that `clinical` and `financial` never exist without it.
5. `relaylm optimize` for all workloads with the registry's models, the profile in `setup`, the guide and the configuration reference.
6. The search on Hugging Face (FS-013.3.38 to FS-013.3.41), with its threat model rows.
7. The questions on the first `setup` (FS-013.3.45 to FS-013.3.47).

## 8. Open questions

None. User decisions of 2026-12-29:

- NVIDIA and CPU first; AMD and Vulkan get a spec of their own.
- Only the best candidate by estimate is downloaded, and another only when it misses a goal.
- The running server is paused after a question, the winner replaces it, and a failure brings the old one back.
- `--model` is optional.
- The goals of `coding` stay at 15 s and 20 tok/s.
- A coding model ranks above a general one of similar size for `coding` (since 2026-12-30: any model made for the workload). The factor of 1.25 is the spec's reading of "similar".
- When no configuration meets the goals, the fastest runs and is saved, and the output says so.
- `chat` uses 16,384 tokens, so that agents keep working.
- Prompts go to the cloud during the tests, and the question before the start says so.
- `unsloth` is accepted as a publisher, with pinned SHA-256.
- If Qwen3-Coder's tool calls fail, a newer llama.cpp is tried.
- The registry's sizes are fixed now, in a pull request of their own.

User decisions of 2026-12-30:

- The first `setup` asks for workload and objective. `optimize` stays a command of its own.
- Eight more workloads: `evaluation`, `red-teaming`, `translation`, `summarization`, `clinical`, `financial`, `research` and `education`, mapped to tasks or tags on Hugging Face.
- Models are searched live, among known publishers, next to the registry's.
- A known repackager is enough; the maker is named.
- The first `setup` picks a model by estimate and tunes only that one.
- No workload is preselected.
- A model without tool calls may win outside `coding`, after a warning when agents are configured.
- `clinical` and `financial` ask whether prompts stay on this machine, with yes as the default.
- `red-teaming` offers uncensored models too, labeled and confirmed one by one. Other workloads never do.
- The preference of 25% holds for every workload.

User decision of 2026-12-31: a model that RelayLM's own list marks for the workload goes before those found on Hugging Face. On the RTX 4090, `coding` had chosen Salience-1.5-Pro, a 35B model of a little-known maker, over Qwen3-Coder, for its size alone.

To confirm during the build:

- ~~How llama.cpp gets a file that RelayLM downloaded.~~ By its path (`-m`), so that the engine never downloads it again without the SHA-256 check.
- That the goals of FS-013.3.5 feel right in use. They are judgments, not measurements: try `coding` with OpenCode and Claude Code, and the others with real texts.
- ~~That Qwen3-Coder passes the tool-call probe on llama.cpp `b13043`.~~ It does (2026-12-30, Q4_K_M, RTX 3060 Ti): five of five probes, and a conversation that reads, edits and runs.
- ~~Which of the found models' architectures llama.cpp `b13043` knows.~~ The list from its source is next to the pin in `engines.py`; `hunyuan-dense` and `hy_v3` (Tencent) are in it.
- That a publisher and tag filter finds something useful. Tried on 2026-12-30: good for `coding`, `translation` and `clinical`; a few models for `evaluation`, `red-teaming`, `financial`, `research` and `education`, mostly repackaged by `bartowski`; none for `summarization`, which then uses the registry.
- ~~How `--fit` behaves inside a container.~~ As it does outside one (2026-12-31, RTX 4090, Docker): it filled 22.4 of 24 GB and left the rest in RAM. The number of threads was the problem there, see FS-013.3.14.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-29: created as a draft, with the first four decisions above.
- 2026-12-29: the other eight decisions; `chat` at 16,384 tokens, preference for coding models, and the size fix as a pull request of its own.
- 2026-12-30: the first `setup` asks for workload and objective; eight more workloads; the search on Hugging Face (FS-013.3.38 to FS-013.3.41); agents and private data (FS-013.3.42 to FS-013.3.44); no default workload.
- 2026-12-30: approved.
- 2026-12-30: FS-013.3.35 lists four quantizations per model instead of every file; `fit` keeps its list.
- 2026-12-31: checks by hand on the rented RTX 4090, Ubuntu 22.04 with Docker. FS-013.6.16 passes: `optimize --workload coding --model qwen3-14b` tested Qwen3-14B-AWQ on vLLM (84.6 tokens/s, first token 1.2 s for 8,000 tokens), and `setup` reused the server. Ctrl-C brought the same vLLM server back in under 30 s. `translation` chose Hy-MT3-30B-A3B Q8_0 (69.4 tokens/s), and `coding` over all models Salience-1.5-Pro Q8_0 (80.2 tokens/s, tool calls work); both are split between GPU and RAM. After `--reset`, `setup` went back to vLLM.
- 2026-12-31, from the test on a rented RTX 4090 (24 GB RAM, i7-14700K as a virtual machine with 26 cores): a 33 GB model split between GPU and RAM ran at 3 to 6 tokens/s with llama.cpp's 26 threads and at 52 to 61 with 8 or 13. One such test took the whole 15 minutes, and its result won. FS-013.3.14 therefore tries 8 threads, and FS-013.3.24 also stops early on a slow reply. For `coding`, the search had put a model without tool calls first; FS-013.3.41 now leaves those out before the download.
- 2026-12-30: FS-013.3.24 stops a benchmark early when the first token takes over twice the goal.
- 2026-12-30, from the build of the first `setup`: when it does not tune, and no token question afterwards (FS-013.3.47); `cloud setup` never asks for a workload.
- 2026-12-30, from the build of the search: how the maker is worded (FS-013.3.41).
- 2026-12-30, from the build: a model gets 16,384 tokens also when it is too slow at 32,768 (FS-013.3.5); registry models with GGUF files only run on llama.cpp on every machine (FS-013.3.12); files on disk are tested only when they can still win (FS-013.3.13).
