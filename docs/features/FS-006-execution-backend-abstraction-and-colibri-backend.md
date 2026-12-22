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
  - `org/repo QUANT` (a catalog GGUF entry): the `.gguf` file whose name contains `QUANT` in such a snapshot, or llama.cpp's `org_repo_*QUANT*.gguf` in a root; for a registry model with a GGUF build, `org/repo` is the repo of its `gguf` file (`Qwen/Qwen3-8B Q4_K_M` looks in `Qwen/Qwen3-8B-GGUF`);
  - a split GGUF (`-00001-of-0000N.gguf`) resolves to its first part, and only when all N parts are present. An incomplete download resolves to `None`.
- **FS-006.3.12** Colibrì runs a model folder whose `config.json` `model_type` it lists, or a GGUF file. Its `can_run` resolves the model with FS-006.3.11 and returns a reason that names the model when: nothing is found (the reason lists the roots searched and the `hf download` command that would fetch it); the file found is neither a folder nor a `.gguf`; the folder has no `config.json` with a `model_type`; or the `model_type` is not one the installed Colibrì runs (FS-006.3.21; the reason names the type and the version).
- **FS-006.3.13** For a GGUF, Colibrì uses a folder `coli import` already made, `<file>.colibri` next to the file or `colibri/<name>.colibri` under the config directory. With neither, `configure` runs `coli import <file> --out <config>/colibri/<name>.colibri` (arguments as a list, 10-minute timeout) and uses that folder. A failed or timed-out import removes its partial folder and raises an error carrying coli's last output line; `fit --start` reports it as a failed start and tries the next plan.
- **FS-006.3.14** `ColibriBackend.configure` raises the `can_run` reason when there is one, so it never builds a `coli` command for a model it cannot run.
- **FS-006.3.15** A plan the planner returns fits the hardware (FS-005); it is executable only when a backend's `can_run` returns `None` for it. `can_run` answers four questions, each with its own reason: installed (`coli was not found ...`, `no container runtime (install Podman or Docker)`); available now (`podman is installed but not running (podman info failed)`, `Colibrì runs on Linux and WSL2, not native Windows`); supports the model (`vllm runs registry models only`, the FS-006.3.12 reasons); supports the policy (`<backend> does not run the <policy> policy`). The planner stays pure and backend-free (FS-005.3.7): it receives no backend descriptor.
- **FS-006.3.16** `pick(arch, topology, context, engines, tried=())` in `src/relaylm/ami/backends/__init__.py`, where `engines` is a sequence of `(backend, history)` with each backend's own telemetry history, returns the `(backend, plan, estimate)` with the highest `low` speed among the plans `can_run` accepts (a tie goes to the order of `engines`), and for each backend that can run none of the plans, the reasons joined. A plan whose context exceeds a backend's non-zero `capabilities().max_context` is refused with `at most <n> tokens of context`. `fit` and `fit --start` both use it, with one list of engines per command, in the order `vllm`, `llamacpp`, `colibri`.
- **FS-006.3.17** `relaylm fit` shows, for each candidate whose hardware plan exists, the plan and speed `pick` returns with the backend's name, or, when no backend can run it, the best hardware plan followed by `fits, but no backend can run it` and one indented line `<backend>: <reasons>` per backend. The largest useful model is chosen among executable rows only and printed as `Largest useful model: <name> on <backend>, <policy>, <low>-<high> tok/s`. When the largest model the hardware fits usefully is another model, `fit` also prints `Largest model this hardware fits: <name>, <policy> (see its row for why it cannot run here)`, or, when a backend runs that model only under the minimum speed, `(a backend here runs it only as <policy>, <low> tok/s, under the minimum)`. `fit` exits 0 in every case.
- **FS-006.3.18** In `relaylm fit --json` each row has `backend` (a name, or `null` when none can run it) and, when `backend` is `null` and the hardware fits, `backend_problems` (backend name to reasons). `useful` and `largest_useful` count executable rows only; `largest_fit` names the largest useful model by hardware alone, or `null`.
- **FS-006.3.19** `relaylm fit --start` starts the model `fit` names as largest useful, choosing its backend and plan with `pick` on a fresh read of the topology, so with the topology unchanged it starts the same backend and policy `fit` printed. When no model is executable, it prints `No backend can run <name>:` for the largest model the hardware fits (unless a backend runs that model, only too slowly), with each backend's reasons and, when `coli` was not found, the Colibrì install command, and exits 1 without a traceback.
- **FS-006.3.20** The `vllm` and `llamacpp` adapters refuse a model whose files are not in `~/.cache/huggingface` (the `hub` folder for vLLM, the `hub` or `llama.cpp` folder for llama.cpp's GGUF) when the free space there is under the model's size (`weights_gb`, or `gguf_gb` for llama.cpp), with the reason `<backend> must download <N> GB into ~/.cache/huggingface; <M> GB is free`. A model already there needs no space. Colibrì needs no space: it runs files already on disk (FS-006.3.12), and `coli import` keeps the weights in the GGUF.
- **FS-006.3.21** Colibrì version and support policy. The adapter reads the first line of `coli --version` once per backend object (5 s timeout), as FS-007.3.20 does, and parses it strictly as `colibri <x>.<y>.<z>` (an optional `v` and a suffix after the patch number are allowed). Colibrì has no command that lists the model types it runs, so `MODEL_TYPES` in `colibri.py` maps each tested release to the `model_type` values in its `c/family_registry.py`. The installed release uses the row of the newest tested release not newer than it. `can_run` checks the version after the platform, `coli` and policy checks, and before the model:
  - output that does not parse (empty, `unknown`, any other text) or a non-zero exit is refused with `could not read Colibrì's version from `coli --version` (got <output>)`;
  - a release older than `MIN_VERSION` (2.4.0, the oldest whose `coli serve` flags `colibri_args` follows) is refused with `Colibrì <v> is older than 2.4.0, the oldest RelayLM supports; update it`;
  - a release newer than every tested one is accepted with the newest row, and `fit --start` prints `Warning: Colibrì <v> is newer than <tested>, the newest release RelayLM has tested.` once per backend object.
  A missing `coli` keeps its own reason (FS-006.3.4); no version is read.
- **FS-006.3.22** Before it builds the `coli serve` command, `configure` runs `coli doctor --json --model <folder> --ram <R> --ctx <C> --gpu ...` (the plan's budgets, as `colibri_args` gives them; a list, 30 s timeout). When the report has `schema_version` 1 and its `model.family` check has status `fail`, `configure` raises `Colibrì's doctor refuses <model>: <summary>`, and `fit --start` reports a failed start and tries the next plan. Any other result (another status, another schema version, no such check, output that is not JSON, a timeout or an error) gives no verdict, and the FS-006.3.21 row decides alone. Only the `model.family` check counts: RelayLM's plan decides memory and placement. `fit` and `can_run` never run `coli doctor`, so `fit`'s listing costs one `coli --version` per backend object.
- **FS-006.3.23** Every refusal in FS-006.3.21 and FS-006.3.22 is a `can_run` reason or a `configure` error that names the version or model, so `fit` lists it under the backend and `fit --start` prints it without a traceback (FS-006.3.8, FS-006.3.19).
- **FS-006.3.24** When the doctor report's `engine.binary` check fails (the engine for the model's family is not built), `configure` runs `coli build --model <folder>` once, appends its output to `colibri.log`, and goes on to build the `coli serve` command. A failed or timed-out build (30 minutes) is a `configure` error naming the model, coli's last output line and the log, and the same backend does not try that model's build again. RelayLM never runs `coli setup`, which picks, downloads and serves a model of its own.
- **FS-006.3.25** `can_run` refuses a model folder whose `model_type` is one the qwen36 engine runs (`qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_5`, `qwen3_5_text`, `qwen3_moe`, `qwen3`, `flint`, `muse_spark`, `lfm3`, `lfm3_vl`) when that engine would refuse it at load (c/qwen36.c, v2.4.0): the folder has no `qwen36_meta.json` (written by Colibrì's converter) or `gguf.json` (written by `coli import`), and its `config.json` is an MLX checkpoint (a `quantization` object or `mlx_export`) or has no `layer_types` in the Qwen3.6 layout (`full_attention` every fourth layer, `linear_attention` between). The reason names the folder and says to pass a GGUF or convert the model.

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

The exact `coli` flags are not fixed in this spec. They are those of `MIN_VERSION` (FS-006.3.21), and `colibri_args`' test records them, so a Colibrì change that renames a flag fails a test, not a user's start. A newer, untested release that renames one fails its start, which `fit --start` reports before trying the next plan. Supporting a new Colibrì release means testing it and adding its row to `MODEL_TYPES`, and, when its flags change, raising `MIN_VERSION` or choosing the flags by version. Colibrì is a host process on purpose: a container would cost NVMe throughput on Windows and WSL2, and Colibrì ships no image.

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
- **FS-006.6.16** Verifies FS-006.3.15, FS-006.3.17, FS-006.3.18. With stub backends that refuse every plan, a model whose hardware plan exists is printed with `fits, but no backend can run it` and each backend's reason, is not the largest useful model, and is named by the `Largest model this hardware fits` line and by `largest_fit` in `--json`, where its `backend` is `null`.
- **FS-006.6.17** Verifies FS-006.3.16, FS-006.3.17. With a stub that runs only `all-gpu` and another that runs only `stream-experts`, each row shows the backend and plan `pick` chooses, including a MoE row whose best hardware plan is a policy neither backend's other plans match.
- **FS-006.6.18** Verifies FS-006.3.15. With `podman` on `PATH` and `podman info` failing, the `vllm` adapter's reason says Podman is installed but not running; with `sys.platform` `win32`, the `colibri` adapter's reason names Linux and WSL2.
- **FS-006.6.19** Verifies FS-006.3.15. Colibrì, with `coli` present and a supported local model folder, refuses a `gpu-layers` plan with a reason naming the policy.
- **FS-006.6.20** Verifies FS-006.3.16, FS-006.3.19. With stub backends, the backend and policy in `fit`'s `Largest useful model` line are the ones `fit --start` prints in its first `Starting ...` line.
- **FS-006.6.21** Verifies FS-006.3.16, FS-006.3.19. With every backend refusing, `fit` exits 0 and says no model is useful, and `fit --start` exits 1 with `No backend can run` and each backend's reason, without a traceback; a plan longer than a backend's `max_context` is refused with the context reason.
- **FS-006.6.22** Verifies FS-006.3.20. For a registry model not in a stubbed Hugging Face cache with free space under its size, `vllm` refuses with both numbers and `colibri` with its missing-files reason; with the model cached and the same free space, both accept it.
- **FS-006.6.23** Verifies FS-006.3.21, FS-006.3.23. With a fake `coli`: `colibri 2.4.0`, `colibri v2.4.0` and `colibri 2.4.1` run a supported folder; `colibri 2.3.1` is refused naming 2.3.1 and 2.4.0; `colibri unknown`, other text, no output and exit 1 are refused with `could not read Colibrì's version`; `configure` raises the same reason.
- **FS-006.6.24** Verifies FS-006.3.21. With no `coli`, the reason names `coli`, not the version, and `version()` is `None`.
- **FS-006.6.25** Verifies FS-006.3.21. On 2.4.0, folders of `qwen3_moe`, `deepseek_v4`, `glm` and `kimi_k3` pass; `llama` is refused, naming `'llama'` and 2.4.0.
- **FS-006.6.26** Verifies FS-006.3.21. With rows for 2.4.0 and 2.6.0 that differ by one type, that type is refused on 2.5.9 and runs on 2.6.0 and 3.0.0; only 3.0.0 gives the untested-version warning, once per backend object.
- **FS-006.6.27** Verifies FS-006.3.22. A doctor report whose `model.family` fails makes `configure` raise its summary, while `can_run` (no doctor) passes; the doctor is called with the plan's budgets; a pass, a skip, non-JSON, empty output, schema version 2 or an odd check list leave `configure` to build the command.
- **FS-006.6.28** Verifies FS-006.3.21. `fit --start` on a backend whose `version_warning()` returns a message prints `Warning: <message>` and starts.
- **FS-006.6.29** Verifies FS-006.3.24. With a fake `coli` whose doctor reports `engine.binary` failing, `configure` runs `coli build --model <folder>` once, its output lands in `colibri.log`, and a second `configure` after a passing report builds nothing. A build that exits non-zero makes `configure` raise coli's last line and the log path, and the next `configure` raises it again without building.
- **FS-006.6.30** Verifies FS-006.3.25. A `qwen3_moe` folder without `layer_types`, and a `qwen3` folder whose `layer_types` are all `full_attention`, are refused naming the folder and a GGUF; an MLX `qwen3_5_moe` folder is refused naming MLX; the same `qwen3_moe` folder with `qwen36_meta.json`, a `qwen3_5_moe` folder in the Qwen3.6 layout, an imported GGUF folder (`gguf.json`) and a `glm` folder are accepted.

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
- 2026-12-20: added backend-aware selection (FS-006.3.15 to FS-006.3.19) after a review found that `fit` ranked models on hardware alone, so it could recommend a plan no backend runs (`gpu-layers` has none) and `fit --start` then failed on it.
- 2026-12-20: added FS-006.3.20: review found that nothing checked the disk space vLLM and llama.cpp need to download a model.
- 2026-12-20: added Colibrì version detection and capability checks (FS-006.3.21 to FS-006.3.23) after a review found that the model-type list was pinned to v2.4.0 and that the installed version was never checked.
- 2026-12-21: added FS-006.3.24: following the guide's `./start-here.sh` ran `coli setup`, which asked the user to pick and download a model; RelayLM now builds the engine for the model it picked.
- 2026-12-21: added FS-006.3.25: a live check found that a raw Qwen3 Hugging Face folder passed every RelayLM check and `coli doctor`, then the engine refused it at load (`dn_vheads 0 / dn_kheads 0 must be positive`).
