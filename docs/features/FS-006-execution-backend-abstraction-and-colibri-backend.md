---
type: Capability
title: "Execution backend abstraction and Colibri backend"
description: "Puts vLLM, llama.cpp, cloud providers and the Colibrì out-of-core engine behind one backend interface that AMI plans for, configures and monitors."
tags: [feature-spec]
x-fs-id: FS-006
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-005"]
x-fs-deprecates: []
x-fs-created: "2026-12-17"
---

# FS-006 Execution backend abstraction and Colibri backend

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

The earlier backend work is in `specs/011-backend-merge` and `specs/010-cpu-backend` (older specs outside the FS index); this spec builds on it and changes none of it. RelayLM starts vLLM and llama.cpp through `VLLMManager` in `src/relaylm/container/vllm.py` (containers, picked by `pick_backend`), and a systemd path in `src/relaylm/native.py`. Cloud providers are handled separately in `src/relaylm/providers/`. There is no common interface, so a new engine means new branches in `src/relaylm/cli/app.py`. AMI must "select, configure and monitor interchangeable engines" without implementing inference, so it needs that interface. Colibrì (`https://github.com/JustVugg/colibri`) is the first engine that needs it: it runs MoE models out of core, is a host program (`coli`, with `start-here.sh` and `coli status`, `coli stop`, `coli logs`), and serves an OpenAI URL (`/v1`) and an Anthropic URL. Parent: FS-002.

## 2. Scope

### In scope

- An `InferenceBackend` interface and a registry of backends.
- Adapters for vLLM, llama.cpp and cloud that wrap the existing code without changing what it produces.
- A Colibrì adapter that runs `coli` as a host process, with a tool-call probe.
- The `relaylm fit --start` path that starts the chosen plan on a backend.

### Out of scope

- Rewriting `VLLMManager` or the systemd path.
- Installing Colibrì from source, and downloading model files. RelayLM finds an installed `coli`, and otherwise prints the install command. It never runs Colibrì's installer. It finds model files already on disk (FS-006.3.11) and imports a GGUF with `coli import` (FS-006.3.13), but never downloads one.
- Making Colibrì the default backend in `relaylm setup`. A later spec decides that once the plan and estimate are trusted.
- Changes to Colibrì: spec in `colibri`.

## 3. Requirements

- **FS-006.3.1** `InferenceBackend` in `src/relaylm/ami/backends/base.py` has: `name`; `capabilities()` (supported policies, whether it can run a MoE model out of core, whether it supports tool calls, maximum context); `can_run(arch, plan)` returning `None` or a reason string; `configure(arch, plan)` returning a `LaunchSpec` (command or container arguments, environment, port); `start(launch)`, `health()`, `stop()` and `endpoint()` (the OpenAI base URL).
- **FS-006.3.2** `get_backend(name)` and `list_backends()` in `src/relaylm/ami/backends/__init__.py` return the registered backends `vllm`, `llamacpp`, `colibri` and `cloud`. An unknown name raises an error that lists the known names.
- **FS-006.3.3** The `vllm` and `llamacpp` adapters delegate to `VLLMManager` and `build_llamacpp_args`. For the same inputs as `relaylm setup`, the container arguments and the value of `compute_config_signature` are identical to those produced today, so running containers are not recreated.
- **FS-006.3.4** The `colibri` adapter finds `coli` from `ami.colibri.path` in `config.yml`, then `PATH`, then `~/colibri/c/coli`. Its `can_run` returns a reason when `coli` is missing, when the plan's policy is not `stream-experts` or `ram-resident`, or when the model is not one Colibrì can run from disk (FS-006.3.12).
- **FS-006.3.5** `ColibriBackend.configure` builds the `coli` command from the plan in one function, `colibri_args(plan, model_dir, port)`, covering the model directory, the RAM budget for resident weights and cache, whether the GPU tier is on, and the port, bound to `127.0.0.1`.
- **FS-006.3.6** `ColibriBackend.start` runs `coli` as a detached host process, records its process id in `colibri.pid` under the config directory, and waits up to 10 minutes for `health()` (a successful `GET /v1/models`), reporting the state of the log while it waits. `stop` ends only the process whose id is in that file and whose command line is `coli`.
- **FS-006.3.7** After a start, the adapter sends one chat request with a trivial tool definition to the `/v1` URL. `capabilities().tool_calls` is true only when the reply contains a tool call. A backend with `tool_calls` false is refused for agent use with the message `<backend> cannot make tool calls`.
- **FS-006.3.8** When no backend can run a plan, or `coli` is missing, the command prints the reason from `can_run` and, for a missing `coli`, the install command from the Colibrì README; it does not raise a traceback and it does not change the running router.
- **FS-006.3.9** Only modules under `src/relaylm/ami/backends/` start processes or containers; `src/relaylm/ami/planner.py`, `src/relaylm/ami/estimator.py`, `src/relaylm/ami/analyzer.py` and `src/relaylm/ami/profiler.py` do not import `subprocess` for engine control.
- **FS-006.3.10** `relaylm fit --start` plans, picks the backend with the best predicted speed among those whose `can_run` is `None` (a tie goes to the order `vllm`, `llamacpp`, `colibri`), starts it, and prints its OpenAI URL.
- **FS-006.3.11** A model's name (`ModelArchitecture.name`) identifies it for analysis, plans, telemetry and output; where its files are is resolved apart from that, by `local_artifact(model, roots)` in `src/relaylm/ami/artifacts.py`, which reads folders only (no network, no subprocess) and returns a path or `None`. Only backends that need files on disk use it: `vllm` and `llamacpp` keep passing Hub ids, since their servers download for themselves. The roots are, in order: `--model-dir` or `ami.model_dir` and its `hub` subfolder, `HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub` (where the containers download) and `~/.cache/huggingface/llama.cpp`. Resolution by input:
  - a local folder or file that exists: itself;
  - `org/repo`: in `models--org--repo/snapshots/`, the snapshot `refs/main` names, else the newest that has a `config.json`; when the snapshot has `model.safetensors.index.json`, every file it lists must be present;
  - `org/repo/file.gguf`: that file in such a snapshot;
  - `org/repo QUANT` (a catalog GGUF entry): the `.gguf` file whose name contains `QUANT` in such a snapshot, or llama.cpp's `org_repo_*QUANT*.gguf` in a root;
  - a split GGUF (`-00001-of-0000N.gguf`) resolves to its first part, and only when all N parts are present. An incomplete download resolves to `None`.
- **FS-006.3.12** Colibrì runs a model folder whose `config.json` `model_type` it lists, or a GGUF file. Its `can_run` resolves the model with FS-006.3.11 and returns a reason that names the model when: nothing is found (the reason lists the roots searched and the `hf download` command that would fetch it); the file found is neither a folder nor a `.gguf`; the folder has no `config.json` with a `model_type`; or the `model_type` is not one Colibrì `v2.4.0` runs (the reason names the type).
- **FS-006.3.13** For a GGUF, Colibrì uses a folder `coli import` already made, `<file>.colibri` next to the file or `colibri/<name>.colibri` under the config directory. With neither, `configure` runs `coli import <file> --out <config>/colibri/<name>.colibri` (arguments as a list, 10-minute timeout) and uses that folder. A failed or timed-out import removes its partial folder and raises an error carrying coli's last output line; `fit --start` reports it as a failed start and tries the next plan.
- **FS-006.3.14** `ColibriBackend.configure` raises the `can_run` reason when there is one, so it never builds a `coli` command for a model it cannot run.

## 4. Design

Files changed:

- `src/relaylm/ami/backends/base.py` (`InferenceBackend`, `Capabilities`, `LaunchSpec`), `src/relaylm/ami/backends/__init__.py` (registry).
- `src/relaylm/ami/backends/vllm.py`, `llamacpp.py`, `cloud.py`: thin adapters over `src/relaylm/container/vllm.py` and `src/relaylm/providers/manager.py`.
- `src/relaylm/ami/backends/colibri.py`: finder, `colibri_args`, process control, tool-call probe, GGUF import.
- `src/relaylm/ami/artifacts.py`: `local_artifact` and the search roots (FS-006.3.11).
- `src/relaylm/cli/app.py`: `fit --start`.
- `docs/guide.md`: a Colibrì section; `docs/config.md`: `ami.colibri.path`.
- `tests/unit/test_ami_backends.py`, `tests/unit/test_ami_colibri.py`, with a fake `coli` script and a fake `/v1` server.

Flow: `plan_best` -> for each backend `can_run` -> `configure` -> `start` -> `health` -> tool-call probe -> the endpoint is given to the router as the local target.

The exact `coli` flags are not fixed in this spec. They are taken from the Colibrì release pinned in `docs/guide.md` when `colibri_args` is written, and its test records them, so a Colibrì change that renames a flag fails a test, not a user's start. Colibrì is a host process on purpose: a container would cost NVMe throughput on Windows and WSL2, and Colibrì ships no image.

## 5. Security and reliability

`coli` is bound to `127.0.0.1` and RelayLM never exposes it beyond the machine, as `vllm_unit` in `src/relaylm/native.py` does for vLLM. The pid file is trusted only when the process command line still names `coli`, so a recycled pid is never killed. The adapter never builds a shell string: arguments are a list. A start that fails leaves no pid file and no process, and the previous local server keeps running. Memory pressure from a large cache is bounded by the plan's budgets (FS-005.3.3).

## 6. Acceptance criteria

- **FS-006.6.1** Verifies FS-006.3.1, FS-006.3.2. `list_backends()` returns the four names, each backend implements every member of the interface, and `get_backend("nope")` raises an error naming the four known names.
- **FS-006.6.2** Verifies FS-006.3.3. For a registry model, the `vllm` and `llamacpp` adapters' `configure` arguments equal `_tool_args` and `build_llamacpp_args(...).args`, and the signature equals the one `VLLMManager._signature` gives.
- **FS-006.6.3** Verifies FS-006.3.4. With `coli` on a stubbed `PATH`, the finder returns it; with `ami.colibri.path` set it wins over `PATH`; with neither, `can_run` returns a reason naming `coli`; a `gpu-layers` plan returns a reason naming the policy.
- **FS-006.6.4** Verifies FS-006.3.5. `colibri_args` for a `stream-experts` plan returns a list that binds `127.0.0.1`, carries the model directory and the plan's RAM budget, and contains no shell metacharacters from a model directory containing spaces.
- **FS-006.6.5** Verifies FS-006.3.6. With a fake `coli` that serves `/v1/models` after 2 seconds, `start` returns when it answers and `colibri.pid` holds its pid; `stop` ends it; with the pid file naming a process that is not `coli`, `stop` ends nothing.
- **FS-006.6.6** Verifies FS-006.3.7. A fake server that answers the tool request with a tool call gives `tool_calls` true; one that answers with plain text gives false and the refusal message.
- **FS-006.6.7** Verifies FS-006.3.8. With no `coli` and a plan that only Colibrì can run, `relaylm fit --start` exits non-zero with the reason and the install command, prints no traceback, and calls neither `run_container` nor `remove_container`.
- **FS-006.6.8** Verifies FS-006.3.9. A test parses the modules named in the requirement and finds no `subprocess` import used for engine control outside `src/relaylm/ami/backends/`.
- **FS-006.6.9** Verifies FS-006.3.10. With three stub backends that can run a plan, `fit --start` starts the one with the highest predicted `low` speed and prints its URL; on a tie it picks `vllm` first.
- **FS-006.6.10** Verifies FS-006.3.11. With a fake Hugging Face cache: `org/repo` resolves to the snapshot `refs/main` names; a snapshot missing a file its index lists resolves to `None`; `org/repo/file.gguf` and `org/repo Q4_K_M` resolve to the GGUF (a split one to part 1, `None` with a part missing); a llama.cpp cache file resolves; a local folder resolves to itself; an unknown model resolves to `None`.
- **FS-006.6.11** Verifies FS-006.3.11, FS-006.3.12. A Hub id cached as a supported snapshot passes `can_run`, and `configure` passes the snapshot folder to `--model`; a local folder behaves as before.
- **FS-006.6.12** Verifies FS-006.3.12. A model found nowhere gives a reason naming the roots and `hf download`; a folder of `model_type` `llama` gives a reason naming `llama`; a non-GGUF file gives a reason naming it.
- **FS-006.6.13** Verifies FS-006.3.13. For a local GGUF, `configure` runs a fake `coli import` once and passes the imported folder to `--model`; a second `configure` reuses it without importing.
- **FS-006.6.14** Verifies FS-006.3.13. A fake `coli import` that exits 1 makes `configure` raise an error carrying its last output line, leaves no import folder and no pid file, and `fit --start` goes on to the next plan.
- **FS-006.6.15** Verifies FS-006.3.14. `configure` for a model `can_run` refuses raises that reason.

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
- 2026-12-20: added model artifact resolution (FS-006.3.11 to FS-006.3.14) after a review found that Colibrì refused every Hub id, so `fit --start` could not start the out-of-core catalog models it recommends.
