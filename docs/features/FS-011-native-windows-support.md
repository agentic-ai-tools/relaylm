---
type: Capability
title: "Native Windows support"
description: "Runs RelayLM from Windows Python without WSL2, with NVIDIA CUDA: engines in Docker or Podman containers when one works, and llama.cpp and LiteLLM as Windows processes when none does. Adds a sandbox for agents, tests and evals that use them."
tags: [feature-spec]
x-fs-id: FS-011
x-fs-status: draft
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: ""
x-fs-depends-on: ["FS-003", "FS-006", "FS-010"]
x-fs-deprecates: []
x-fs-created: "2026-12-25"
---

# FS-011 Native Windows support

Original prompt: [FS-011 prompt](prompts/FS-011.md). FS-002 put native Windows out of its scope and left it to this spec.

## 1. Context

RelayLM supports Windows only inside a WSL2 distro. Run from Windows Python, it starts and most of it works, but it gives wrong answers. Checked on 2026-12-25 on Windows 11 with an i9-12900K, 64 GB RAM, an RTX 3060 Ti (8 GB, driver 617.42) and Docker Desktop 4.102:

| Area | Native Windows today |
|---|---|
| GPU detection | Works: `nvidia-smi` gives VRAM and compute capability. |
| RAM | Wrong: always 16.0 GB total and available, since `/proc/meminfo` and `sysctl` are missing. This machine has 64 GB. |
| CPU name | `Intel64 Family 6 Model 151 ...`, not the product name. |
| Disk kind | `storage_kind` fails (`os.major` does not exist), which reads as `unknown`. |
| Disk speed | Never measured on a machine whose free RAM holds the 1 GiB probe file: Python on Windows cannot drop the page cache. The cache matters: one file read at 6.9 GB/s through it and 1.5 GB/s around it. |
| Captured output | One byte that the ANSI code page lacks makes `subprocess.run(..., text=True)` return `None` as `stdout`. |
| Containers with CUDA | Work: `docker run --gpus all` sees the GPU in Docker Desktop. |
| Colibrì | Refused: `can_run` accepts Linux only. |
| Colibrì through the router | The gateway address of FS-010.3.4 cannot be bound on Windows. A container does reach a process on `127.0.0.1` through `host.docker.internal`. |
| Sharing Docker with WSL2 | RelayLM in Windows and in WSL2 see the same containers under the same labels, so each would replace the other's. |
| Unit tests | 1093 pass and 57 skip, among them all of `test_ami_colibri.py`. CI never runs them on native Windows. |

What the engines offer on Windows:

- **vLLM** has no official Windows build; its documentation says to use WSL. It needs a Linux container.
- **llama.cpp** publishes Windows x64 builds of the release RelayLM pins (`b13043`), for CPU, CUDA 12.4 and CUDA 13.5, with the CUDA runtime DLLs as separate archives.
- **LiteLLM** 1.108.9, the version RelayLM pins, installs and serves on Windows. With its output redirected it crashes on its own banner unless Python runs in UTF-8 mode.
- **Colibrì** v2.4.0 publishes Windows x64 archives, one of them with CUDA for cards of compute capability 8.0 and newer.

Programs that use these servers are the other half of the risk. A coding agent, a test that calls the Bedrock emulation of `relaylm cloud`, or an eval framework runs with everything the user can do: every file, every local service, the whole network and all memory. RelayLM has no way to limit that today.

Windows 11 has one since October 2026: Microsoft Execution Containers (MXC), MIT licensed. Its process container is enforced by Windows and needs no administrator. Version 1.3.0 was tested on this machine (build 26300.10251) as an ordinary user:

| Inside the container | Result |
|---|---|
| Files outside the project, `~/.claude/settings.json`, junctions and hard links out, Docker's pipe, WMI | Blocked, for child processes too |
| Direct internet, other services on the host's loopback | Blocked |
| 2 GB allocation under a 1 GB job limit | Blocked |
| Clipboard | Blocked |
| Killing the launcher | Ends the program inside |
| `git status`, PowerShell, `asyncio`, `multiprocessing`, `pytest` | Work |
| OpenCode's screen; Claude Code's screen, up to its call to `api.anthropic.com` | Work |
| Git Bash, and Git hooks written for `sh` | Fail with Git for Windows 2.56.1 |

Two results shaped the design. MXC's own proxy setting also blocks the container's own loopback, which stops OpenCode's screen, and opening host loopback opens every local service. A named pipe avoids both. And with only `.git/hooks` protected, a program can rename `.git` and make a new one whose hook runs outside at the next commit. Holding `.git` open stops the rename.

## 2. Scope

### In scope

- RelayLM on Windows 11 x64 from Windows Python 3.11 or newer, with every command it has on Linux except those listed below.
- NVIDIA CUDA for vLLM (container), llama.cpp (container or Windows process) and Colibrì (Windows process).
- **Container mode**: the model server and router run in Docker Desktop or Podman, as on Linux.
- **Process mode**: llama.cpp and LiteLLM run as Windows processes, with no container runtime.
- Correct hardware detection and disk measurement on Windows.
- Safe behaviour next to a RelayLM install in WSL2.
- A sandbox for any program that uses what RelayLM starts: coding agents, tests against the Bedrock emulation, eval frameworks. It limits files, network and memory.
- Tests and CI on native Windows, and the documentation.

### Out of scope

- `relaylm setup --team --native` on Windows. It installs vLLM, which has no Windows build. `--team` with containers is supported.
- vLLM as a Windows process, including community forks.
- Process mode on Linux or macOS.
- Windows on Arm, Windows 10, and AMD or Intel GPUs.
- Installing Docker, Podman or the NVIDIA driver.
- The sandbox on Linux, WSL2 and macOS, and sandboxing a program that was not started through RelayLM.
- Putting RelayLM's own servers of process mode in the sandbox. Whether CUDA works there is not tested.
- Docker Sandboxes and other virtual machines as a second sandbox.
- Starting servers again after a reboot. No mode does that on Linux either, apart from `--native`.
- The root-owned Hugging Face cache on rootful Docker: a Linux problem, fixed apart from this spec.

## 3. Requirements

### Hardware

- **FS-011.3.1** On Windows, `detect()` reads total and available RAM from `GlobalMemoryStatusEx`. The 16 GB fallback is used only when that call fails.
- **FS-011.3.2** On Windows, the CPU model is `ProcessorNameString` from the registry, trimmed, and falls back to today's value.
- **FS-011.3.3** On Windows, `storage_kind(model_dir)` returns, without administrator rights:
  - `network` for a remote drive or a UNC path, `\\wsl$` and `\\wsl.localhost` included;
  - `nvme` when the disk's bus type is NVMe;
  - `hdd` or `ssd` from whether the disk reports a seek penalty;
  - `unknown` when the disk does not say.
- **FS-011.3.4** On Windows, the storage probe (FS-003.3.15) and `storage_read_in_place` read with `FILE_FLAG_NO_BUFFERING`, through sector-aligned buffers, offsets and lengths. The page-cache rule that skips the probe no longer applies there. If the file cannot be opened that way, the figures are `unknown`, as today; a cached read is never reported as disk speed.
- **FS-011.3.5** `relaylm fit` plans a container engine within the memory its runtime gives containers (`runtime_limits`), as `setup` does. On this machine Docker Desktop gives 31 of 64 GB. An engine that runs as a Windows process is planned against the whole machine. A plan over a runtime's limit is refused with `<runtime> gives containers <N> GB of RAM; this plan needs <M> GB`.

### Choosing the mode

- **FS-011.3.6** `relaylm setup` on Windows picks the mode in this order, and prints the mode and why:
  1. `--runtime docker` or `podman` means container mode, and `--runtime none` means process mode.
  2. The mode saved by the last setup. When that is container mode and its runtime does not answer, setup stops with `<runtime> is not running: start it, or pass --runtime none to run without containers.` It never changes mode by itself.
  3. On a first setup, container mode when Podman or Docker works, else process mode.
- **FS-011.3.7** `--runtime none` is refused outside Windows (exit 2). `--team` in process mode is refused with `--team needs Docker or Podman on Windows`. `--team --native` keeps its error, which on Windows adds `use --team, which runs in containers`.
- **FS-011.3.8** In process mode the backend is always llama.cpp. On a GPU that `pick_backend` would give to vLLM, setup prints that vLLM needs a container runtime, and goes on with llama.cpp on CUDA.
- **FS-011.3.9** `config.yml` records process mode as `install: process`, with `container_runtime: null`. Every place that reads `install` or `container_runtime` handles it. Changing the mode stops this install's servers of the old mode, after the new mode's downloads have succeeded.

### Container mode

- **FS-011.3.10** Container arguments and `compute_config_signature` for the same inputs are the same on Windows as on Linux, apart from the host paths of mounts. Mounts accept a Windows path with a drive letter and with spaces.
- **FS-011.3.11** When a GPU container fails to start because the runtime cannot give it the GPU, the error says how to fix that runtime:
  - Podman: install the NVIDIA Container Toolkit in the Podman machine and generate its CDI specification, with the commands.
  - Docker Desktop: use the WSL2 engine and update the NVIDIA driver.

  RelayLM never falls back to the CPU silently.
- **FS-011.3.12** Every container RelayLM creates, on any system, carries the label `relaylm.owner`, an id made once and kept in `owner-id` in the config directory. The label is not part of the configuration signature, so running containers are not recreated.
- **FS-011.3.13** A managed container belongs to another install when its `relaylm.owner` differs from ours, or when it has no such label and mounts a host path outside this user's home. For such containers:
  - `setup` names each one that is running with its image and the path it mounts, and asks before it replaces them. A stopped one is in nobody's way and is left alone. `--yes` agrees. A refusal changes nothing and exits 1.
  - `fit --start`, `stop` and `providers add` never stop, replace or register them. When one holds a port they need, they say which. `fit --start` also refuses beside a foreign model server on another port, since the router would find both under one name.

### Process mode

- **FS-011.3.14** RelayLM downloads the pinned llama.cpp release for Windows x64 from the project's GitHub releases into `engines\llama.cpp\` in the config directory, in a folder per build and variant:

  | Machine | Variant |
  |---|---|
  | NVIDIA, driver 580 or newer and compute capability 7.5 or higher | CUDA 13.5 |
  | Any other NVIDIA GPU | CUDA 12.4 |
  | No NVIDIA GPU | CPU |

  A CUDA variant is two archives, the build and its CUDA runtime, so no CUDA toolkit is needed. The build number is that of `LLAMACPP_IMAGE`, so both modes run one version.
- **FS-011.3.15** Each archive's SHA-256 is fixed in RelayLM's source and checked before anything is extracted. An entry whose path leaves the target folder is refused. Extraction goes to a temporary folder that is renamed when complete. A failed download or check leaves no engine folder and leaves running servers alone.
- **FS-011.3.16** The router is LiteLLM at the version of `ROUTER_IMAGE`, in its own virtual environment under `engines\litellm\`. Nothing is installed into the Python that runs RelayLM.
- **FS-011.3.17** Both servers listen on `127.0.0.1` only: `build_llamacpp_args` takes the host and port, since its container value of `0.0.0.0` would reach the LAN here. The other llama.cpp arguments, the model choice and the context are those of container mode. Models are kept in the same `%USERPROFILE%\.cache\huggingface` folder. Links that a Linux container made there, which Windows cannot open, are removed before the start; the model itself is not downloaded again.
- **FS-011.3.18** With an NVIDIA GPU, llama.cpp runs on GPU 0 in `nvidia-smi` order (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`). It is started with `-dev CUDA0`, so without that device it ends at once, and setup reports a failed start with the log's last lines: a missing DLL must not turn into a slow CPU server. (The log of this build does not name the GPU.)
- **FS-011.3.19** LiteLLM starts with `PYTHONUTF8=1`. API keys, the master key and `HF_TOKEN` reach both servers through their environment, never on a command line or in a log.
- **FS-011.3.20** Both servers outlive the command and the terminal that started them, and open no window. Their output goes to `llamacpp.log` and `litellm.log` in the config directory, which start afresh at each start.
- **FS-011.3.21** A new setup reuses a running server whose saved configuration signature matches, and otherwise replaces it, as in container mode. The confirmation rule of `VLLMManager.reconcile` holds.
- **FS-011.3.22** `fit --start`, `stop`, `providers add`, `bench`, `autoconfig` and the router rebuilds of FS-010 work in process mode. `router_url` equals `host_url`, since the router runs on the host. `stop` without a backend also ends the servers `setup` started, since no container tool can.
- **FS-011.3.23** When Windows application control (Smart App Control, WDAC) blocks a server's program, the error says so and offers container mode. RelayLM never suggests turning the protection off.

### Processes on Windows

- **FS-011.3.24** A server process on Windows is ours when both its pid and its creation time match those recorded at the start. `InferenceEndpoint` gains `pid_started`, `None` on other systems, and pid files hold both values. This does the work of the `/proc/<pid>/cmdline` check of FS-006.3.6 and FS-010.3.7. A process that does not match is never stopped, and its record is dropped.
- **FS-011.3.25** Stopping a server on Windows ends its whole process tree. A server that cannot be ended stays registered and `stop` exits 1 (FS-010.3.10).
- **FS-011.3.26** Text captured from other programs is decoded as UTF-8 with replacement characters, on every system, and text files are read and written as UTF-8. Output from a container, `coli` or `nvidia-smi` never raises a decoding error or turns into `None`.

### Colibrì

- **FS-011.3.27** `ColibriBackend.can_run` accepts Windows. The reason elsewhere becomes `Colibrì runs on Linux, WSL2 and Windows only`.
- **FS-011.3.28** `find_coli` keeps its order (FS-006.3.4). On Windows, `ami.colibri.path` may also name the unpacked release folder, and a `coli.cmd` that is found stands for the `coli` script beside it. RelayLM runs that script with its own Python (`sys.executable`) and never through `coli.cmd`, because `cmd.exe` would interpret characters in model paths.
- **FS-011.3.29** On Windows, `relaylm setup` installs Colibrì as its last step, in both modes, but not with `--team`, and not in `cloud setup`. It downloads the newest release in `MODEL_TYPES` under the rules of FS-011.3.15 into `engines\colibri\`, with the CUDA archive over the plain one for a GPU of compute capability 8.0 or higher. When `find_coli` finds a Colibrì of the user's own, nothing is downloaded, and setup warns when RelayLM cannot use its version; the installed release comes last in its order. The download is announced before it starts and tried twice. A failure is a warning and setup still succeeds, since its servers do not need Colibrì. A missing `coli` prints that `relaylm setup` installs it.
- **FS-011.3.51** An installed release counts only once it runs. After unpacking, and again on each later `setup`, RelayLM checks the copy it installed, never the user's own: the launcher and the engines of the text models are there; `coli --version`, run as in FS-011.3.28, gives a version RelayLM supports; and `colibri.exe` starts, without a model and without the shell's other variables, which could name one. `setup` tells apart: not installed; unpacked but not working, with the reason and what to do; and working. For a new install it also says whether CUDA can be used, by loading `coli_cuda.dll` and starting the NVIDIA driver in a separate process. No usable GPU is not a failure. When files are missing, `coli_cuda.dll` of the CUDA release among them, the next `setup` installs the release again. The old folder is renamed aside first, so a server that runs from it costs no files, and a failed replacement puts it back; for any other fault it repeats the warning without a download. All of these leave setup successful.
- **FS-011.3.52** The GPU of now picks between the releases that `setup` installed, by one rule for `setup` and `find_coli`; which folders exist does not. A Colibrì of the user's own always goes first (FS-011.3.28), also when `ami.colibri.path` names one of these folders. Compute capability 8.0 or higher picks the CUDA release, or the plain one until `setup` has installed it. A lower one, or no working NVIDIA GPU (no `nvidia-smi`, or its exit code 6, 9 or 12), picks the plain one, never the CUDA one; when only that is there, `coli` counts as not found and the message names `relaylm setup`. When `nvidia-smi` gives no answer (a timeout, an old driver), the plain one is picked, or the CUDA one if it is alone, so that nothing is downloaded on a guess. The GPU is asked once per command. `setup` deletes neither release, so a card that comes back needs no download. `setup` and `fit --start` print which `coli` is used and why.
- **FS-011.3.53** `relaylm setup --no-colibri` skips FS-011.3.29 and FS-011.3.51 for that run and says so: no download, no check, no repair, and nothing deleted. It is not saved in `config.yml`, and does not change which `coli` is found (FS-011.3.52). Where `setup` never installs Colibrì (Linux, WSL2, `--team`), it is accepted and has no effect, so one script serves every platform.
- **FS-011.3.30** With a GPU of compute capability 8.0 or higher and no `coli_cuda.dll` beside `coli`, `fit` and `fit --start` print one note naming the CUDA archive of the installed release and the folder to unpack it into. For a release that `setup` installed, the note says to run `relaylm setup` instead. It is a note, not a refusal: the engine still runs on Vulkan or the CPU, and its speed is measured (FS-007).
- **FS-011.3.31** When the engine of a model's family is not built and the installed Colibrì is a release archive, which has no `Makefile`, `configure` refuses with a message naming the archive that has it, or, for the copy `setup` installed, saying to delete its folder and run `relaylm setup`. `coli build` runs only in a source checkout.
- **FS-011.3.32** On Windows Colibrì always binds `127.0.0.1`. Its `router_url` is:
  - in process mode, its `host_url`;
  - with a container router, `http://host.docker.internal:8001/v1` on Docker and `http://host.containers.internal:8001/v1` on Podman. RelayLM asks for `/v1/models` at that address from inside the router container first. If that fails, `router_url` is `None` and `fit --start` gives the reason, as in FS-010.3.4. Colibrì refuses `Host` headers it does not know, so it is started with `--allowed-host` and that one name.

### Sandbox

- **FS-011.3.37** `relaylm sandbox [options] -- <command>` runs any command in an MXC process container, with the current folder as its project. The terminal, the exit code and Ctrl-C work as without it, and the command's arguments arrive unchanged: `$VAR`, `%VAR%`, `~` and `*` are not expanded. `relaylm cloud run --sandbox` does the same for the `local` and `bedrock` targets. With `--target direct` it is refused, since that target needs the user's own AWS credentials.
- **FS-011.3.38** The sandbox never fails open. When Windows cannot enforce the policy (`wxc-exec --probe`), nothing is started, and the error names the Windows update that is needed. There is no option to go on without it. Outside Windows the command exits 2.
- **FS-011.3.39** On first use RelayLM downloads the MXC launcher at a pinned version, under the rules of FS-011.3.15, and prints once that MXC sends required diagnostic events to Microsoft that cannot be turned off.
- **FS-011.3.40** Files. The program may:
  - read and write the project folder, and a private home and temporary folder that RelayLM keeps for that project under `sandbox\` in the config directory;
  - read the folders on `PATH`, the command's own installation and the Python that it runs on;
  - use what `--read PATH` and `--write PATH` add.

  Nothing else in the user's profile is readable. A project folder or an added path is refused when it is a drive root, or holds the user's profile or RelayLM's config directory. A `PATH` folder like that is left out.
- **FS-011.3.41** In a Git project, `.git/hooks` and `.git/config` are read-only, and RelayLM holds the Git folder open so that it cannot be renamed or replaced. So are the other files that make Git run programs or look elsewhere for its settings (`commondir`, `config.worktree`, `modules`, `worktrees`), also while they do not exist. For a worktree this covers the shared Git folder. When the project had no Git folder and has one afterwards, RelayLM says so and advises checking its hooks before using it.
- **FS-011.3.42** Network. The container has no network access of its own, neither to the internet and the LAN nor to the host's loopback. Its own loopback works. The only way out is RelayLM's gate, which allows two things:
  - model calls to RelayLM's router, or to the endpoint of `cloud run`;
  - HTTPS to port 443 of the hosts in the allow list.
- **FS-011.3.43** The allow list is `sandbox.yml` in the config directory, which the program can neither read nor change. An entry is a host name, or `*.` and a domain. RelayLM creates the file on first use with every host RelayLM needs to work, each with a comment that says what for: the model downloads, the engine and package downloads, the container registries, and the API hosts of the supported cloud providers and of the providers set up. An existing file is never changed. A file that cannot be read stops the start.
- **FS-011.3.44** The gate refuses IP addresses, and names that resolve to a private, loopback or link-local address. It connects to the address that it checked. Each refused host is printed once when the program ends, with the file to add it to, and is written to `sandbox.log`.
- **FS-011.3.45** Model calls through the gate reach the model API paths only (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/models`, and those of the Bedrock emulation), never the router's administration. The gate adds the router's key. The program gets a placeholder. A call that asks for a URL to be fetched, such as an image link, is refused: the fetch would happen outside and go past the allow list.
- **FS-011.3.46** The program starts with a small environment: Windows' own variables, `PATH`, the private home, the proxy variables, and the addresses and placeholder keys of `cloud_env` and of the OpenAI and Anthropic SDKs. `--env NAME` passes on one more. AWS credentials, API keys and `HF_TOKEN` are not passed unless named.
- **FS-011.3.47** The program and all its children share a memory limit, half of the RAM that is available at the start unless `--memory` says otherwise, and a limit of 512 processes. They have no access to the clipboard and cannot send input to other windows. When RelayLM ends, however it ends, they end.
- **FS-011.3.48** When the command is OpenCode or Claude Code, RelayLM passes the agent's router settings as variables, with the code of `autoconfig`. It writes no file, since the program can change its home. It never copies the user's own agent settings or logins. For Claude Code it also turns the PowerShell tool on and updates off, and answers its first-run questions in the sandbox's home, except whether to trust the folder. `autoconfig` on Windows prints the sandbox command for each agent it configured. OpenCode's own screens get `--standalone`, since the fixed port of its shared service can be in use outside.
- **FS-011.3.49** When Git for Windows is older than 2.98.0, RelayLM prints one note: Git Bash and shell hooks do not work in the sandbox, and a commit in a project with such a hook fails.
- **FS-011.3.50** `taskkill` works in the sandbox. Windows' own is refused there, and in a console waits for a password, so OpenCode could not quit. `sandbox_relay.py` puts its own first on the program's `PATH`; it reaches only the container's processes.

### Everything else

- **FS-011.3.33** `relaylm cloud run` on Windows passes on the child's exit code, and leaves Ctrl-C to the child as on Linux.
- **FS-011.3.34** API keys go to Windows Credential Manager. If it refuses one, the plaintext fallback under `%USERPROFILE%` relies on the profile folder's access list, since `os.chmod` does not restrict readers on Windows. The existing warning is printed.
- **FS-011.3.35** On Linux, macOS and WSL2, behaviour is unchanged except for the owner label (FS-011.3.12, FS-011.3.13), UTF-8 decoding (FS-011.3.26) and the memory limit in `fit` (FS-011.3.5).
- **FS-011.3.36** CI runs the unit tests on native Windows as a required gate. A test is skipped on Windows only when it covers something that does not exist there, and each skipped behaviour that does exist has a Windows test.

## 4. Design

What runs where:

| Engine | Container mode | Process mode | CUDA |
|---|---|---|---|
| vLLM | container | not available | container |
| llama.cpp | container | Windows process | both |
| LiteLLM router | container | Windows process | not used |
| Colibrì | Windows process | Windows process | its own CUDA archive |

Files changed:

- `src/relaylm/platform.py`: the Windows calls, through `ctypes` and `winreg` from the standard library: RAM, CPU name, disk kind, process creation time, unbuffered file open. No new dependency.
- `src/relaylm/process.py` (new): start a detached process, tell whether it is ours, stop its tree. Colibrì and process mode share it; the POSIX code of `colibri.py` moves here unchanged.
- `src/relaylm/engines.py` (new): the pinned archives with their SHA-256, download, check and extraction, and the servers as processes. `ensure_venv` in `src/relaylm/native.py` learns the `Scripts\` layout and installs LiteLLM.
- `src/relaylm/sandbox.py` (new): the policy, the allow list and the launch. `src/relaylm/sandbox_gate.py` (new): the gate. `src/relaylm/sandbox_relay.py` (new): the part that runs inside, standard library only.
- `src/relaylm/cloud/run.py`: `--sandbox`, through the one place that starts the child.
- `src/relaylm/hardware/detector.py`, `src/relaylm/ami/profiler.py`: use the calls above.
- `src/relaylm/container/runtime.py`, `container/vllm.py`: the owner label, foreign containers, GPU start errors, UTF-8 decoding; `build_llamacpp_args` takes host and port.
- `src/relaylm/container/runtime.py` treats `none` as a third runtime, whose containers are processes, so `VLLMManager`, `LiteLLMManager` and their callers keep one code path for both modes.
- `src/relaylm/ami/backends/colibri.py`, `src/relaylm/ami/endpoints.py`: FS-011.3.24 and FS-011.3.27 to FS-011.3.32.
- `src/relaylm/cli/app.py`: the mode choice, `--runtime none`, the question about foreign containers.
- `.github/workflows/ci.yml`: a `tests-windows` job. `pyproject.toml`: the Windows classifier.
- Docs: `README.md`, `docs/guide.md` (a native Windows section, with WSL2 kept as an alternative), `docs/config.md`, `docs/threat-model.md`, `CONTRIBUTING.md`.

Choices:

- **Detached start.** `CREATE_NO_WINDOW` with a new process group, so that child processes open no console either. Some terminals end their children through a job object, so the start asks to break away from the job, and tries again without that when the job forbids it.
- **pid with creation time**, not the command line: Windows gives another process's command line only through WMI or undocumented calls, while the creation time needs one documented call and is unique for a pid.
- **How the sandbox reaches the router.** The gate is a thread in the RelayLM process that listens on a named pipe with a random name, for this user and app containers on this machine only. Each connection starts with a token made for that launch. Inside, the relay listens on a free port of the container's loopback, passes each connection to the pipe, and starts the program. One port serves the router and, for `CONNECT`, the allowed sites:

  ```text
  program -> 127.0.0.1:<port> (relay, inside) -> named pipe -> gate (outside) -> router, or an allowed host
  ```

  The port differs from the router's, since the container shares port numbers with the host. A program must take its address from the variables of FS-011.3.46: one with `127.0.0.1:4000` written into it does not reach the router.
- **Sites by name, not by address.** MXC filters by address range only, and these sites change addresses, so the gate checks names. It does not look inside TLS.
- **MXC launcher from the npm package** (43 MB) and not from the GitHub release (553 MB). Both hold the same `wxc-exec.exe`, compared by SHA-256, signed by Microsoft. RelayLM calls it with a JSON policy, since there is no Python SDK. Its `ui.disable` stays `false`: Git and PowerShell do not start otherwise.
- **The memory limit is a Windows job object** around the launcher, since MXC has no such setting.
- **Stopping Colibrì** still begins with `coli stop`, which lets the engine save its state on Windows too.
- **The Hugging Face cache stays a bind mount** in container mode, so both modes and Colibrì share one copy of each model. Reading a Windows folder from a container is slower than a Linux volume. The manual check FS-011.6.17 records the load time; a named volume is the fallback if it proves too slow.

## 5. Security and reliability

- **New trust boundaries**, to be added to [docs/threat-model.md](../threat-model.md) in the pull request that opens each:
  - Programs downloaded from llama.cpp's GitHub releases run as the user. The SHA-256 in the source covers a changed release asset. Raising the version means reviewing new hashes.
  - LiteLLM and its dependencies come from PyPI and run as the user, where the container isolated them. Only LiteLLM's own version is pinned; its dependencies resolve at install time, as with `--native` on Linux.
  - Through `host.docker.internal`, any container on the machine reaches a server on `127.0.0.1`, not only those on RelayLM's network. This widens I-1 and D-1 of the threat model. llama.cpp and Colibrì have no key.
  - Programs in the sandbox are untrusted, and the gate is where they meet RelayLM. Its parser, the token and the allow list are the controls to model.
  - The MXC launcher is a new downloaded program, covered like llama.cpp by its SHA-256.
- **What the sandbox does not stop:**
  - Some hosts of the first allow list accept uploads (GitHub, Hugging Face, PyPI, the providers' APIs). A misled program can send the project's code there, with an account of its own. Removing hosts from `sandbox.yml` is the control. The router needs none of them to be on the list, because it runs outside.
  - Everything in the project is readable, `.env` files included.
  - The project's own files can be changed, and some run later outside the sandbox: build scripts, test files, editor tasks. Review them as you would a stranger's pull request.
  - `relaylm-auto` can send prompts to a cloud provider and cost money, as it does today.
  - It can fill the disk. MXC and Windows job objects have no limit for that.
  - It shares the Windows kernel, so a kernel flaw breaks it. Microsoft's pages that were read describe containment and do not call it a security boundary.
- All servers of process mode listen on loopback, so Windows Firewall asks nothing and the LAN reaches nothing.
- RelayLM on Windows needs no administrator rights in either mode.
- Downloads have a connection timeout and a stall timeout, and are tried again with backoff. Every wait for a server has a limit and ends as ready or failed.
- **Rollback**: revert the change. On Windows, run `relaylm stop` first, since an older version does not know process mode's servers. The `engines\` folder can then be deleted. Older versions ignore the owner label. They reject the `pid_started` field and would read the registry as empty, so on Linux the field is written only when it is set.

## 6. Acceptance criteria

Automated, on the Windows CI job unless noted:

- **FS-011.6.1** Verifies FS-011.3.1, FS-011.3.2. On the runner, `detect()` gives the RAM that `Win32_ComputerSystem` reports, within 1 GB, and the CPU name of `Win32_Processor`. With `GlobalMemoryStatusEx` failing, it gives 16 GB.
- **FS-011.6.2** Verifies FS-011.3.3. Stubbed disk answers give each kind; a UNC path gives `network`; a failed call gives `unknown` and raises nothing.
- **FS-011.6.3** Verifies FS-011.3.4. On a file just written, and so in the page cache, the probe opens it unbuffered and gives a `measured` speed. When the unbuffered open fails, the speed is `unknown`.
- **FS-011.6.4** Verifies FS-011.3.5. With a runtime limit of 8 GB on a 64 GB machine, a 20 GB `ram-resident` plan is refused for the container backend with the reason, and accepted in process mode.
- **FS-011.6.5** Verifies FS-011.3.6 to FS-011.3.9. A table of cases (flag, saved mode, runtime working, installed but stopped, or absent) gives the mode or the error. A 24 GB GPU in process mode picks llama.cpp with the CUDA variant and prints the note.
- **FS-011.6.6** Verifies FS-011.3.10, FS-011.3.12. The signature for fixed inputs equals the one recorded before this spec. The run command has the owner label and a mount from `C:\Users\A B\.cache\huggingface`.
- **FS-011.6.7** Verifies FS-011.3.13. With a managed container mounted from `/home/someone/...`: `setup` answered no removes nothing and exits 1; `setup --yes` replaces it; `stop` and `fit --start` leave it alone. Runs on Linux too, with a differing owner label.
- **FS-011.6.8** Verifies FS-011.3.11. A Podman CDI error gives the toolkit commands, and no CPU container is started.
- **FS-011.6.9** Verifies FS-011.3.14, FS-011.3.15. Driver and compute capability pairs pick the variant. An archive with a wrong hash, and one with an entry `..\evil.dll`, leave no engine folder and leave a running server alone.
- **FS-011.6.10** Verifies FS-011.3.17 to FS-011.3.19. The process arguments bind `127.0.0.1` and hold no secret. A fake server whose log names no CUDA device counts as a failed start on a GPU machine.
- **FS-011.6.11** Verifies FS-011.3.20, FS-011.3.21, FS-011.3.24, FS-011.3.25. A fake server with a child process outlives the command that started it, is reused by a second setup, and is stopped together with its child. With another creation time recorded, `stop` ends nothing.
- **FS-011.6.12** Verifies FS-011.3.26. A program that prints bytes missing from the ANSI code page is read without an error. A test finds no captured-text call without an encoding in `src/`.
- **FS-011.6.13** Verifies FS-011.3.27 to FS-011.3.32. `test_ami_colibri.py` runs on Windows with a fake `coli`. A model path containing `&` and `%` arrives unchanged. The CUDA note appears only for compute capability 8.0 or higher with the DLL missing. A failed check from the router container gives `router_url` `None` and the reason.
- **FS-011.6.30** Verifies FS-011.3.29. `setup` on Windows installs the plain release, and the CUDA one as well for compute capability 8.0 or higher; it does so once, and not at all next to the user's own `coli`, with `--team`, in `cloud setup` or on Linux. A failed download leaves exit code 0 and a warning.
- **FS-011.6.31** Verifies FS-011.3.51, on every platform, with the programs replaced. A missing file, a launcher or engine that does not start, an unreadable version and one that is too old each give their reason, and setup still exits 0. No GPU, a missing CUDA DLL and a failing driver leave a valid install. The user's own `coli` is not changed.
- **FS-011.6.32** Verifies FS-011.3.52, on every platform, with the GPU replaced. A table of capabilities and installed releases gives the pick, and `setup` agrees with it. A card that changes between setups changes the pick, with one download per release and nothing deleted. `ami.colibri.path` and `PATH` go first for every GPU. The answers of `nvidia-smi` are told apart.
- **FS-011.6.33** Verifies FS-011.3.29, FS-011.3.51, FS-011.3.52 through the `relaylm setup` command (`test_colibri_installer.py`), with the network and the GPU replaced and, on Windows, with programs that really run. The pinned URLs, a wrong hash, a broken archive, a failed download, a second setup, a swapped card and the user's own copy each give the expected folder, message and exit code. In the end-to-end job of FS-011.6.15, `tests/e2e/check_colibri_install.py` compares what two setups said with what is on disk. A broken install fails the job; a download that did not work is a warning, so the job does not depend on it.
- **FS-011.6.34** Verifies FS-011.3.53. With the flag, nothing is downloaded, installed releases (a damaged one too) and the user's own copy are unchanged byte for byte, the rest of setup is done and exits 0, and `config.yml` does not mention it. The next setup without the flag installs again. On Linux and with `--team` nothing changes.
- **FS-011.6.14** Verifies FS-011.3.22, FS-011.3.33, FS-011.3.34, FS-011.3.36. The CI job is required, and each remaining Windows skip states what does not exist there.
- **FS-011.6.15** Verifies FS-011.3.14 to FS-011.3.22 end to end on the runner's CPU, with no container runtime: `relaylm setup --runtime none --models Qwen/Qwen3-0.6B --yes`, a chat through the router with model `local`, `relaylm setup --router none --yes`, and the router is gone.
- **FS-011.6.21** Verifies FS-011.3.23. A server start that fails with Windows' application control error gives the message that offers container mode, and no text about turning protection off.
- **FS-011.6.22** Verifies FS-011.3.35. The Linux and WSL2 CI jobs pass with no existing test changed, except those that check the owner label, the decoding arguments, the memory limit in `fit` and the Colibrì platform reason.
- **FS-011.6.23** Verifies FS-011.3.40, FS-011.3.41, FS-011.3.42, FS-011.3.47. In a real container, a test program and its child fail to: read a file beside the project and one in the profile, follow a junction out, change or replace a Git hook or `.git/config`, rename `.git`, open a listener on the host's loopback, connect to an internet address, read the clipboard, and allocate more than the limit. They succeed in: writing the project, `git commit` without a hook, and using their own loopback. Killing RelayLM ends both.
- **FS-011.6.24** Verifies FS-011.3.38, FS-011.3.39. With a probe that reports no support, or a launcher with a wrong hash, the command is never started and the exit code is not 0.
- **FS-011.6.25** Verifies FS-011.3.43, FS-011.3.44. The first run creates `sandbox.yml` with every host that RelayLM's source and pinned images name, checked against them by a test. A listed host connects. An unlisted one, an IP address, and a listed name that resolves to `127.0.0.1` or `192.168.0.1` are refused and named at the end. An edited file is left as it is.
- **FS-011.6.26** Verifies FS-011.3.45, FS-011.3.46. A chat with model `local` answers through the gate. `/key/generate` is refused. The environment and the files the program can read hold neither the router's key nor an AWS credential set outside. A pipe connection without the token is closed.
- **FS-011.6.27** Verifies FS-011.3.37. `relaylm cloud run --sandbox -- python call_bedrock.py` gets a Converse reply from a fake router, the child's exit code comes back, and `--target direct --sandbox` is refused.
- **FS-011.6.28** Verifies FS-011.3.48, FS-011.3.49. The agent gets its router settings and the user's own files are unchanged. The note appears for Git 2.56.1 and not for 2.98.0.

The sandbox tests need a Windows build that has MXC. If the CI runner's build lacks it, FS-011.6.23 and the container parts of the others move to the manual list, and the CI job says so.

Manual, on Windows 11 with an NVIDIA GPU, before release:

- **FS-011.6.16** Verifies FS-011.3.14, FS-011.3.18. In process mode with Docker stopped, `nvidia-smi` shows `llama-server.exe` using the GPU, and `relaylm bench` is within 10% of container mode for the same model and context.
- **FS-011.6.17** Verifies FS-011.3.10. In container mode, llama.cpp serves on Docker Desktop, and on Podman with its toolkit set up; the model load time is recorded for both modes. vLLM serves on a GPU of 24 GB or more.
- **FS-011.6.18** Verifies FS-011.3.30, FS-011.3.32. With Colibrì's CUDA archive installed, `relaylm fit <model> --start` runs it, `nvidia-smi` shows its engine on the GPU, and a chat through the container router with model `local` is answered by it.
- **FS-011.6.19** Verifies FS-011.3.13. With RelayLM running in WSL2 on the same Docker Desktop, a native `relaylm setup` names its containers and asks first.
- **FS-011.6.20** Verifies FS-011.3.20. After closing the terminal, in Windows Terminal and in VS Code, both servers still answer.
- **FS-011.6.29** Verifies FS-011.3.37, FS-011.3.48. In Windows Terminal, OpenCode and Claude Code each edit a file, run a command and answer through the router in the sandbox. An eval framework runs a small suite against model `local`.

## 7. Decomposition and dependencies

One spec, built as five pull requests, each useful alone:

1. **Correct on Windows**: hardware, disk, decoding, the owner label and foreign containers, and the CI job (FS-011.3.1 to 3.5, 3.10 to 3.13, 3.26, 3.33 to 3.36). After it, container mode is supported.
2. **Colibrì**: `process.py`, then FS-011.3.24, 3.25 and 3.27 to 3.32. Needs 1.
3. **Process mode**: FS-011.3.6 to 3.9 and 3.14 to 3.23. Needs 2 for `process.py`.
4. **Sandbox**: FS-011.3.37 to 3.49, with the threat model. Needs 1, and shares the download code with 3, whichever comes first.
5. **Documentation**: native Windows becomes the first choice in the guide, after the manual checks pass.

External: Docker Desktop or Podman for vLLM, an NVIDIA driver with CUDA support, and for the sandbox Windows 11 24H2 build 26100.9278, 25H2 build 26200.9278, 26H1 build 28000.2804 or 26H2 build 26300.9550, or newer.

## 8. Open questions

None. User decisions of 2026-12-25:

- Both modes: containers when a runtime works, Windows processes when none does.
- Team mode on Windows runs in containers only.
- Containers of another RelayLM install are detected, named and replaced only after the user agrees.
- Colibrì is found, not downloaded. RelayLM prints which files to get.
- The sandbox uses MXC.
- It takes any program that uses what RelayLM starts, not only coding agents: tests against the Bedrock emulation and eval frameworks as well.
- It reaches the router and the hosts of a configuration file, which starts with every host RelayLM needs to work.

To confirm during the build, since it was not tested for this spec:

- Podman on Windows: that a container reaches a process on `127.0.0.1` through `host.containers.internal`. If it does not, FS-011.3.32 reports Colibrì as unreachable there.
- The limits of the CUDA 13.5 variant in FS-011.3.14. NVIDIA documents driver 580 for CUDA 13; compute capability 7.5 is from general knowledge, not checked for this llama.cpp build.
- Whether Smart App Control allows llama.cpp's programs. It was off on the test machine.
- The first hosts of `sandbox.yml`. Checked so far: Hugging Face sends downloads to `us.aws.cdn.hf.co`, so the list needs `*.hf.co`, and GitHub to `release-assets.githubusercontent.com`. The hosts behind PyPI and the container registries are to be recorded from real downloads.
- Git for Windows 2.98.0. MXC's issue 1061 says its release candidate fixes Git Bash in the container; issue 1962, on shell hooks, is still open. Neither was tested with that version.
- The named pipe's access list. The test let in every local user as well; the build must work with this user and app containers only.

## 9. Deprecations

None. In behaviour, this spec replaces on Windows:

- FS-006.3.15's reason `Colibrì runs on Linux and WSL2 only`.
- The `/proc` checks of FS-006.3.6 and FS-010.3.7.
- The gateway address of FS-010.3.4.

Those items have a note that points here.

## 10. Changelog

- 2026-12-25: created as a draft, with the decisions above.
- 2026-12-25: added the sandbox (FS-011.3.37 to FS-011.3.49), at the user's request.
- 2026-12-26: while building the first pull request: only running foreign containers matter, and one model server at a time per container runtime (FS-011.3.13).
- 2026-12-26: while building process mode: `-dev CUDA0` in place of a check of the log (FS-011.3.18), and `stop` ends all servers (FS-011.3.22).
- 2026-12-26: while building the sandbox: more of the Git folder is locked (FS-011.3.41), model calls may not name a URL (FS-011.3.45), and agents get variables instead of files (FS-011.3.48).
- 2026-12-26: documentation written. Open: the manual checks FS-011.6.16 to 6.20 and 6.29, of which vLLM needs a GPU of 24 GB or more.
- 2026-12-28: manual checks on an RTX 3060 Ti. FS-011.6.16, 6.19, 6.20 and 6.23 pass: Qwen3-4B with a 32k context gives about 113 tok/s in both modes, and loads in 3 s in process mode against 61 s in Docker. A model downloaded in container mode could not be used in process mode; fixed (FS-011.3.17). In the sandbox, OpenCode's screen did not start next to an OpenCode service outside, and did not quit; fixed (FS-011.3.48, 3.50). FS-011.6.29 passes with OpenCode, Claude Code and Inspect AI. RelayLM expanded variables and wildcards in the arguments of the command it runs, so a private variable could reach the sandbox; fixed (FS-011.3.37).
- 2026-12-28: `relaylm setup` installs Colibrì on Windows, at the user's request (FS-011.3.29). Before, RelayLM only printed what to download.
- 2026-12-29: `setup` checks that the Colibrì it installed runs (FS-011.3.51), at the user's request.
- 2026-12-29: the GPU picks between the installed Colibrì releases (FS-011.3.52), at the user's request. Before, the CUDA one was used whenever it was there, also after its card was gone.
- 2026-12-29: added `setup --no-colibri` (FS-011.3.53), at the user's request.
