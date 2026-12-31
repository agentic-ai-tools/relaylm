# RelayLM User Guide

## Table of Contents

- [Hardware Requirements](#hardware-requirements)
- [Installation](#installation)
- [Container Runtime](#container-runtime)
- [Basic Setup](#basic-setup)
- [Provider Configuration](#provider-configuration)
- [Agent Configuration](#agent-configuration)
- [Sandbox (Windows)](#sandbox-windows)
- [Local Cloud Stack](#local-cloud-stack)
- [Configuration Management](#configuration-management)
- [Managing Secrets](#managing-secrets)
- [Troubleshooting](#troubleshooting)

---

## Hardware Requirements

### Minimum Requirements

| Component | Requirement |
|-----------|-------------|
| RAM | 8 GB (16 GB recommended for larger models) |
| CPU | 4 cores |
| Disk | 10 GB free for model storage |
| Container Runtime | Podman or Docker; optional on Windows |

### GPU Recommendations

A GPU is recommended but not required:

- **NVIDIA, 24 GB+ VRAM**: served by vLLM.
- **NVIDIA, under 24 GB**: served by llama.cpp with 4-bit GGUF models, which
  fits a bigger model in the same card than vLLM's fp16 weights would.
- **No NVIDIA GPU** (Intel/AMD graphics, most laptops): llama.cpp on the CPU.
  It works, but slowly — see [CPU-only machines](#cpu-only-machines).
- **AMD GPUs**: not used yet; such machines run on the CPU.

You do not need to pre-classify your hardware. At setup time RelayLM
measures **free** GPU memory (not just total), looks up architectural
numbers for each candidate model in its curated registry, and picks the
largest one that fits with a usable context window — see [Auto-Sizing](#auto-sizing).

### Checking Your System

```bash
# Check RAM (Linux)
grep MemTotal /proc/meminfo

# Check CPU cores
nproc

# Check NVIDIA GPU total and free memory
nvidia-smi --query-gpu=memory.total,memory.free --format=csv,noheader,nounits
```

On Windows, `relaylm setup` prints all of this. On WSL2, use the same Linux commands inside the distro. `nvidia-smi` works
when the Windows-side NVIDIA CUDA on WSL driver is installed.

---

## Installation

### Via uv (recommended)

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv tool install relaylm
```

uv gives RelayLM its own virtual environment and puts the `relaylm` command
on your PATH, so nothing is installed into your system Python. Upgrade with
`uv tool upgrade relaylm`. For the [local cloud stack](#local-cloud-stack)'s
`--target bedrock`, install the `cloud` extra:
`uv tool install 'relaylm[cloud]'`.

[pipx](https://pipx.pypa.io/) works the same way: `pipx install relaylm`.
Avoid a bare `pip install relaylm` into your system Python.

### From source

```bash
uv tool install git+https://github.com/agentic-ai-tools/relaylm.git
```

### Verify installation

```bash
relaylm --help
```

You should see the list of available commands, starting with `setup`, `fit`,
`bench` and `stop`.

### Windows

RelayLM runs natively on Windows 11, with CUDA on NVIDIA GPUs. In PowerShell,
[install uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```powershell
uv tool install relaylm
relaylm setup
```

For a GPU, install the current
[NVIDIA driver](https://www.nvidia.com/drivers); no CUDA toolkit is needed. Setup
also tries to install [Colibrì](#colibrì-on-windows), which is optional.

| You have | What runs |
|---|---|
| Docker Desktop or Podman, running | Containers, as on Linux. vLLM serves on GPUs with 24 GB of VRAM or more |
| Neither | llama.cpp and LiteLLM as [Windows processes](#without-containers-windows) |

`relaylm setup --team` needs Docker or Podman. If RelayLM also runs in WSL2 on the
same Docker Desktop, setup asks before it replaces those containers. To keep both,
give one of them [other ports](#custom-port).

To run agents, tests or evals with less of the PC in reach, see the
[Sandbox](#sandbox-windows).

### Windows (WSL2)

RelayLM also runs inside a WSL2 Linux distro on Windows 10 22H2+ or Windows 11.
Choose it when your projects live in the distro.

1. **Enable WSL2 and install Ubuntu** (Windows PowerShell, as administrator):

   ```powershell
   wsl --install -d Ubuntu
   ```

   Restart when prompted, then finish the Ubuntu first-run setup.

2. **Install a container runtime**:

   - *Recommended*: install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
     on Windows and enable WSL integration for your distro
     (Settings → Resources → WSL Integration).
   - *Alternative*: install Podman inside the distro: `sudo apt install podman`.

3. **Install RelayLM inside the distro**, with
   [uv](https://docs.astral.sh/uv/getting-started/installation/):

   ```bash
   uv tool install relaylm
   ```

4. **GPU passthrough (optional)**: install the
   [NVIDIA CUDA on WSL driver](https://developer.nvidia.com/cuda/wsl) **on the
   Windows host** — do not install the Linux NVIDIA driver inside the distro.
   Verify with `nvidia-smi` inside the distro.

5. **Performance**: clone repositories into the Linux filesystem
   (e.g. `~/code`), not under `/mnt/c/...` — cross-filesystem I/O is 5–10x
   slower.

---

## Container Runtime

RelayLM uses a container runtime (Podman or Docker) to run the model server
(vLLM or llama.cpp) and the prompt router.

### Installing Podman

**Linux (Ubuntu/Debian)**:

```bash
sudo apt update
sudo apt install podman
```

**Linux (Fedora)**:

```bash
sudo dnf install podman
```

**macOS**:

```bash
brew install podman
podman machine init
podman machine start
```

Containers run inside this VM, and RelayLM sizes the model for the VM's
memory, not the Mac's. The default VM has 2 GB, which is too small for any
model, so give it more, for example
`podman machine init --memory 8192 --cpus 4`. Docker Desktop's limit is on
its Resources settings page.

### Installing Docker

**Linux (Ubuntu/Debian)**:

```bash
sudo apt update
sudo apt install docker.io
sudo systemctl enable --now docker
```

**Linux (Fedora)**:

```bash
sudo dnf install docker
sudo systemctl enable --now docker
```

**macOS**: Download Docker Desktop from [docker.com](https://www.docker.com/products/docker-desktop/)

### Verify the Runtime

```bash
podman info
```

or

```bash
docker info
```

RelayLM auto-detects the available runtime. Podman is preferred when both are present.

---

## Basic Setup

### First Setup

```bash
relaylm setup
```

The first time, it asks what you will use the model for (coding, chat,
translation, medical texts and so on) and what matters most: `balanced`, `quality`
or `speed`. It then picks the model that ranks first for that on your hardware,
downloads it after your yes, tests up to three engine settings, keeps the best and
does the steps below. Expect some minutes on top of the download. If no setting
works, setup picks a model by itself, as with `--yes`.

Later runs ask nothing and keep that model. `relaylm setup --workload translation`
chooses again; `relaylm optimize` compares several models (see
[Optimize for What You Do](#optimize-for-what-you-do)).

### Default Setup

```bash
relaylm setup --yes
```

This runs in non-interactive mode and:

1. Detects your hardware (RAM, CPU, GPU)
2. Selects models appropriate for your system
3. Pulls the vLLM or llama.cpp image (see [Backends](#backends))
4. Starts the model server container with the selected model
5. Starts the prompt router (LiteLLM) in front of it
6. Saves configuration to `~/.config/relaylm/config.yml`
7. On Windows, tries to install Colibrì (see [Colibrì on Windows](#colibrì-on-windows))

After completion, your router is available at `http://127.0.0.1:4000/v1`
(or vLLM directly at `http://127.0.0.1:8000/v1` with `--router none`).

RelayLM does not start again by itself after a reboot or crash: run
`relaylm setup --yes` again. See
[After a Reboot or Crash](#after-a-reboot-or-crash).

### Colibrì on Windows

As its last step on native Windows, `relaylm setup` tries to install
[Colibrì](#colibrì), which `relaylm fit` uses for models larger than your memory.
Your model server and router don't need it: if the install fails, setup prints a
warning and still succeeds. `relaylm setup --team`, `relaylm cloud setup` and
RelayLM inside WSL2 don't install it.

If you have a Colibrì of your own, RelayLM uses that, downloads nothing and
doesn't change it (see [where it looks](#colibrì)). Otherwise the first NVIDIA
GPU, as `nvidia-smi` lists them, decides:

| `nvidia-smi` reports | Release | Download |
|---|---|---|
| Compute capability 8.0 or higher (RTX 30 series and newer) | CUDA | 111 MB |
| A lower one, or no working NVIDIA GPU | CPU/Vulkan | 23 MB |
| No clear answer | The one already installed (CPU/Vulkan if both are), else CPU/Vulkan | 23 MB at most |

The releases go into `~/.config/relaylm/engines/colibri`, in the folders
`2.4.0-cuda` and `2.4.0-cpu`. RelayLM checks their SHA-256, then starts Colibrì
once to see that it runs. An installed release is not yet a working GPU:

- **Installed** means that Colibrì starts. It needs no GPU for that.
- **`Colibrì can use the GPU`** means that its CUDA library and your NVIDIA driver
  loaded too. The CUDA release needs a driver that supports CUDA 12, but no CUDA
  toolkit. Without a working driver, setup prints
  `Colibrì runs without CUDA here:` and the reason. Setup checks this only when it
  installs a release, not on later runs.
- **Whether a model uses the GPU** is decided when `relaylm fit` plans it. While the
  model answers, `nvidia-smi` shows whether it does.

RelayLM plans GPU memory for NVIDIA cards only. With an AMD or Intel GPU, Colibrì
runs on the CPU. Vulkan on an older NVIDIA card is Colibrì's own feature, which
RelayLM doesn't test.

To leave Colibrì out, for example where its download is blocked or not approved,
add `--no-colibri`:

```powershell
relaylm setup --yes --no-colibri
```

Setup then downloads, checks and repairs no Colibrì, and says that it skipped it.
It still downloads the model and the servers that run it.
It applies to that run only, so add it each time you run `relaylm setup`, also after
a reboot. A Colibrì that is already there stays, and `relaylm fit` can still use it.

After you change the GPU, run `relaylm setup` again. It installs the release that
fits, if it isn't there yet, and keeps the other one.

To see which Colibrì is used, look for this line from `relaylm setup`, or from
`relaylm fit --start` when it starts a model on Colibrì:

```text
Using Colibrì at C:\Users\you\.config\relaylm\engines\colibri\2.4.0-cuda\coli: the GPU has compute capability 8.6.
```

If something goes wrong, see [Colibrì Doesn't Work on
Windows](#colibrì-doesnt-work-on-windows).

### Setup Options

```bash
relaylm setup [OPTIONS]
```

| Option | Description |
|--------|-------------|
| `--models TEXT` | Model to serve, as a Hugging Face id (overrides auto-detection). One model per setup |
| `--yes` / `--non-interactive` | Auto-accept all prompts |
| `--runtime TEXT` | Force container runtime: `podman` or `docker` (default: the last setup's, if it works, then Podman). `none`, on Windows only: run the servers as Windows processes, without containers |
| `--backend TEXT` | Model server for this run: `vllm` or `llamacpp`, whatever the GPU's size. Not remembered. See [Backends](#backends) |
| `--workload TEXT` | Choose and tune one model for this use, without the question. For the names, see [Optimize for What You Do](#optimize-for-what-you-do). Not with `--models`, `--backend`, `--max-model-len` or `--team` |
| `--objective TEXT` | With a workload: `balanced` (default), `quality` or `speed` |
| `--port INTEGER` | vLLM port (default: the last setup's, else 8000) |
| `--router TEXT` | Prompt router: `litellm` (default) or `none` |
| `--router-port INTEGER` | Prompt router port (default: the last setup's, else 4000) |
| `--max-model-len INTEGER` | *Advanced.* Override the auto-computed vLLM context length |
| `--max-num-seqs INTEGER` | *Advanced.* Override the default concurrent-sequence cap (1) |
| `--gpu-memory-util FLOAT` | *Advanced.* Override the auto-computed vLLM memory fraction |
| `--team` | Shared server: LiteLLM listens on the network and vLLM is sized for many users and all GPUs. See [Team Mode](#team-mode) |
| `--native` | With `--team`, on Linux: install vLLM and LiteLLM as systemd services instead of containers (run with `sudo`) |
| `--bind TEXT` | With `--team`: the address LiteLLM listens on (default: the last team setup's, else `0.0.0.0`). vLLM always stays on localhost |
| `--no-colibri` | On Windows: don't install Colibrì in this run. Not remembered, and without effect where setup never installs it. See [Colibrì on Windows](#colibrì-on-windows) |

The three "advanced" options are explained in
[Advanced Tuning](#advanced-tuning). Most users should not need them —
defaults are auto-computed from your hardware and the selected model.

#### Without containers (Windows)

On Windows, `relaylm setup` uses Podman or Docker when one works, and otherwise
runs llama.cpp and LiteLLM as Windows processes. It says which and why, and
later setups keep that choice. `--runtime none` and `--runtime docker` change
it; the servers of the old mode stop once the new downloads are complete.

- The first setup downloads llama.cpp (up to 770 MB with CUDA, 25 MB without)
  and installs LiteLLM, both into `~/.config/relaylm/engines`. RelayLM checks
  the SHA-256 of the llama.cpp archives. LiteLLM comes from PyPI, in its own
  virtual environment.
- vLLM and `--team` need containers. Without them llama.cpp serves on any GPU.
- Both servers listen on `127.0.0.1` only and write to `llamacpp.log` and
  `litellm.log` in `~/.config/relaylm`.
- If the GPU cannot be used, setup fails and says why. It never falls back to
  the CPU by itself.
- `relaylm stop` ends all servers in this mode, those `setup` started too.
  `relaylm setup --yes` starts them again, also after a reboot.

#### Containers of another install

RelayLM in WSL2 and RelayLM in Windows, or two users of one machine, can share
one Docker. Every container carries the id of the install that made it, kept in
`~/.config/relaylm/owner-id`. When another install's model server or router is
running, `relaylm setup` names it and asks before it replaces it; `--yes`
agrees. `fit --start`, `stop` and `providers add` never touch it, and say so
when it is in the way. Deleting `owner-id` makes your own containers look like
another install's.

#### Override Model Selection

```bash
relaylm setup --models "mistralai/Mistral-7B-Instruct-v0.3"
```

#### Force a Specific Runtime

```bash
relaylm setup --runtime docker
```

#### Custom Port

```bash
relaylm setup --port 8080
```

### Backends

RelayLM picks the model server from **total** VRAM on GPU 0:

| Hardware | Server | Image | Models |
|---|---|---|---|
| NVIDIA, 24 GB VRAM or more | vLLM | `vllm/vllm-openai` | fp16 or 4-bit AWQ (AWQ needs an Ampere or newer GPU), from the registry |
| NVIDIA, under 24 GB | llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda` | Qwen3 GGUF, all layers on GPU 0 |
| No NVIDIA GPU | llama.cpp | `ghcr.io/ggml-org/llama.cpp:server` | Qwen3 GGUF, on the CPU |

`relaylm setup --backend vllm` or `--backend llamacpp` overrides this for one
run; the next setup without it follows the table again. vLLM needs an NVIDIA
GPU and a container runtime, and on a small card it runs a smaller model than
llama.cpp does: 8 GB fits Qwen3-4B-AWQ when little else uses the GPU.

Each RelayLM release uses one tested version of these images, and of the
vLLM package that `--native` installs. After an upgrade that raises it, the
next `relaylm setup` downloads the new image and restarts the model server.

With llama.cpp, RelayLM uses the official Qwen3 GGUF builds from Hugging
Face (`Q8_0` for 0.6B/1.7B, `Q4_K_M` for 4B/8B/14B). It picks the largest
one whose file plus a 16,384-token KV cache fits in 90% of free VRAM — or,
without a GPU, 90% of *available* RAM. **Without a cloud provider** (or
with `--router none`), every prompt runs locally and agents need room to
edit code, so setup first looks for the largest model of 3B or more that
fits with a **32,768-token** context, and only then sizes for 16k. An 8 GB
card then gets Qwen3-4B at 32k instead of Qwen3-8B at 16k. Adding a cloud
provider and re-running setup switches back to the bigger model. The KV cache is stored in 8 bits,
which halves its size so a bigger model fits; long prompts run about 15%
slower than with a 16-bit cache. `--models` accepts
only those Qwen3 models on llama.cpp. `--gpu-memory-util` and
`--max-num-seqs` are vLLM-only.

| Free VRAM | Model |
|---|---|
| ~4.3–6.9 GB | Qwen3-4B |
| ~6.9–11.1 GB | Qwen3-8B |
| ~11.1 GB+ | Qwen3-14B |

An 8 GB card gets 8B when the desktop uses little VRAM (about 1.1 GB or
less), otherwise 4B: close other GPU apps before setup for the bigger model.
A 16 GB card gets 14B, and so does a 12 GB card when other apps use about 0.9 GB
or less. On an RTX 3060 Ti 8 GB, 8B writes about 70
tokens/s and reads a 14k-token agent prompt in about 7 s.

**Upgrading with a card under 24 GB:** re-running `relaylm setup` replaces
your vLLM container with llama.cpp (it asks first unless you pass `--yes`).
If your saved model has no GGUF build, a new model is picked.

**Re-running setup** counts the memory RelayLM's own model server holds as
free, so if a bigger model now fits (say you closed other GPU apps), setup
switches to it. Otherwise it keeps the running model.

#### CPU-only machines

Without a GPU, RelayLM also caps the model at one billion parameters per
logical CPU core (4 threads → at most 4B), because reading a prompt slows
down with model size.

Measured on a 2-core / 4-thread i7-7600U laptop with 14 GB RAM
(Qwen3-4B, `Q4_K_M`):

| | Speed |
|---|---|
| Reading the prompt | ~18 tokens/s |
| Writing the answer, short prompt | ~6 tokens/s |
| Writing the answer, 4k-token prompt | ~3 tokens/s |

A one-line question answers in a few seconds. A coding agent's first
request (10–16k tokens of system prompt and tools) takes **10–15 minutes**
before the first token. Later turns reuse the cached start of the prompt
and are much faster.

Use the local model for quick, short requests and keep a cloud provider
configured for the rest: the [prompt router](#prompt-routing) already
sends hard prompts to the cloud.

### Team Mode

Use team mode to run one shared vLLM + LiteLLM endpoint for a team on a
Linux GPU server in your data center:

```bash
relaylm setup --team --yes                # containers (Podman or Docker)
sudo relaylm setup --team --native --yes  # venvs + systemd, no containers
```

What changes compared with a developer setup:

- **Exposure.** LiteLLM listens on `--bind` (default `0.0.0.0`, port
  `--router-port`). vLLM has no authentication, so it stays on
  `127.0.0.1`. Everyone uses the one router API key that setup prints.
  Put a TLS reverse proxy in front if traffic leaves a trusted network.
- **GPUs.** The model is split across the largest power-of-two number of
  GPUs, up to 8 (`--tensor-parallel-size`). The registry includes
  `Qwen/Qwen3-32B` and its AWQ build for larger servers. A 32k context
  is required.
- **vLLM tuning.** vLLM takes 90% of each GPU, so the server should be
  dedicated to it. `--max-num-seqs` is set to the number of 8k-token
  requests the KV cache can hold (between 8 and 256). Team mode always
  uses vLLM, never llama.cpp, so it needs an NVIDIA GPU.
- **LiteLLM tuning.** It runs one worker per 4 CPU cores (up to 8) with
  a 600 s request timeout.
- **Agents.** Agent autoconfig is skipped on the server. Point each
  developer's agent at the printed endpoint and key.

`--native` installs into `/opt/relaylm/{vllm,litellm}` and writes
`/etc/relaylm/litellm.yml`, `/etc/relaylm/env` and
`/etc/relaylm/vllm.env` (mode 0600; the router's keys and the Hugging
Face token), and the `relaylm-vllm` and `relaylm-litellm` units. Services run
as the `relaylm` system user, with the model cache in
`/var/lib/relaylm/hf`. It needs the NVIDIA driver already installed.
The services start at boot and restart after a crash, so a reboot needs
nothing from you. Running setup again changes nothing unless the settings
changed or the last run failed. Logs:
`journalctl -u relaylm-vllm`. After `relaylm providers add`, run setup
again to apply the new key.

### Auto-Sizing

This section describes vLLM (GPUs with 24 GB or more). For llama.cpp, see
[Backends](#backends).

When you run `relaylm setup` without `--models` or a workload, RelayLM picks a model
that actually fits your hardware:

1. **Measures free VRAM** via `nvidia-smi` (not just total — what's
   currently available, after accounting for the desktop session,
   browsers, etc.).
2. **Looks up the curated model registry** at
   `src/relaylm/models/registry.py`. Each entry has real architectural
   numbers (parameter count, hidden size, layer count, dtype) used to
   estimate runtime memory.
3. **Picks the largest model** whose weights + activations + KV cache at
   a 16,384-token minimum context fit inside 90% of your free VRAM (a
   small safety margin covers measurement drift). Coding agents need that
   much: OpenCode's own prompt and tools are over 8,192 tokens. Only models
   vLLM can make tool calls with are picked, so Gemma 3 is skipped.
4. **Computes vLLM flags** from the resolved model + your VRAM:
   `--gpu-memory-utilization` scales with how much VRAM is actually
   free; `--max-model-len` is sized so the KV cache fits in the
   remaining budget (capped at 32,768 to avoid over-reservation).

Sample output on an 8 GB card with ~4.9 GB free:

```text
Detected hardware: HardwareProfile(ram=32.0GB, cpu=16 cores, nvidia=True,
  vram_total=[8.0], vram_free=[4.9])
Selected models: ['Qwen/Qwen3-0.6B']
  weights: 1.2 GB (0.6B params, fp16)
GPU budget: 4.64 GB (58% of 8.0 GB total, 4.9 GB free)
Runtime allocation: weights 1.2 GB + overhead 0.7 GB + KV cache up to 2.8 GB
Auto-tuned: --max-model-len 25839 --max-num-seqs 1 --gpu-memory-utilization 0.58
```

If no registered model fits, setup exits with a clean error and points
you at [Provider Configuration](#provider-configuration) so you can use
cloud inference instead.

If you pass `--models <hf-id>` for a model **not** in the registry,
RelayLM falls back to heuristic estimates (parameter count parsed from
the name, FP16 assumed) and prints a warning. Auto-sizing will still
work but may be conservative — `--max-model-len` lets you tune.

### What Can This Machine Run?

`relaylm fit` answers: given this machine's GPU, RAM, disk speed and free
memory, what is the largest useful model it can run, and how fast?

```bash
relaylm fit                      # the built-in catalog
relaylm fit Qwen/Qwen3-30B-A3B   # any Hub model, model folder or GGUF file
relaylm fit --json               # for scripts
```

It measures RAM and disk speed once (cached for 30 days), reads each model's
architecture, and tries four ways to place it: all on the GPU, some layers on
the GPU and the rest in RAM, all in RAM, and, for mixture-of-experts models,
the always-used weights in memory with the experts read from NVMe as needed.
Each row shows the best placement a backend on this machine can run (vLLM,
llama.cpp or Colibrì), that backend, a predicted decode speed range, and how
much GPU, RAM and disk it uses. "Useful" means at least 16k tokens of context
and at least `ami.min_tokens_per_s` (default 2) tokens per second at the start
of a conversation.

`fit` plans for one GPU, the first that `nvidia-smi` lists. On a machine with
several, it ignores the others and does not add up their memory, so a model that
needs more than one GPU shows as not fitting or as partly in RAM. To split a
model across GPUs with vLLM, use [Team Mode](#team-mode).

A model the hardware could hold but no backend here can run says
`fits, but no backend can run it`, with one line per backend saying why: not
installed, installed but not running, the model is not one it runs, or it does
not run that placement. The largest useful model counts only models a backend
can run. When a bigger model would fit, `fit` also names it as the largest
model the hardware fits, so you know what installing a backend or downloading
the model would get you. In `--json`, each row has `backend` (or `null`) and
`backend_problems`, and `largest_fit` names that bigger model.

A row that says `speed unknown (not enough data)` can run here, but RelayLM
could not measure the RAM, GPU or disk speed its estimate needs (a nearly full
disk, for example) and has no earlier run to go by. It never counts as the
largest useful model; `fit` names the largest such model on its own line when
no useful model is as big. In `--json`, each row's `status` is `ok`,
`speed_unknown`, `no_backend`, `does_not_fit`, `blocked` (see [Measured
speed](#measured-speed)) or `error`; rows without a speed also have `problem`,
and `largest_speed_unknown` names that model.

Disk speed is measured on the disk each model's files are on (found as
Colibrì finds them, see below), or on `ami.model_dir`'s disk for a model not
downloaded yet. A model already on disk needs no free space to stream from it.
A model not on disk whose download would not fit gets a line such as
`not on disk: download needs 410 GB, 300 GB free in ~/.cache/huggingface`;
each model is judged on its own. When the disk is too full for the 1 GiB speed
test file, the speed is read from the model's own file instead, without
writing anything.

The speeds are estimates from memory and disk bandwidth, shown as ranges and
labelled `modeled`. The range is for the start of a conversation, which is what
`fit --start` measures; `at full context` after it is the low end once all 16k
tokens are in use, much slower for a small model (`full_context_tps` in
`--json`). A measured speed shows no such figure. Experts streamed from disk are timed with the disk's speed
at the size the engine reads them in, not its sequential speed; the range runs
from a cold expert cache with no overlap of disk reads and compute (a fresh
start) to a warm one with full overlap. After `fit --start` has measured a model on
this machine, other models' ranges are corrected from that run and labelled
`calibrated`. `fit --json` lists under `assumed` what each estimate had to
guess, and the label names it. Memory bandwidths are peaks, so every range
reads GPU and RAM at 60-85% of them, as decode reaches. `GPU spec sheet` means
the GPU's published bandwidth was used, `GPU bandwidth
guessed` for a GPU not in RelayLM's table, and `size estimated` when the model's
size or the memory it needs is an estimate: its quantization is unknown and no
file size gives it (it is then sized at 16 bits), part of a split GGUF is
missing, or its files do not fully describe it. `fit --json` has this as
`size_estimated`.
Prompt processing speed is not estimated. Models streamed
from disk are slow (often under 1 token per second on a 5 GB/s NVMe drive);
streaming needs a local NVMe or SSD, not a network drive or a Windows drive
under `/mnt/c` in WSL2.

`relaylm fit --start` then starts the largest useful model on the backend and
placement `fit` printed for it (on a tie between backends, vLLM, then
llama.cpp, then Colibrì) and prints its OpenAI URL. When no model is known to be
useful but one can run at an unknown speed, it starts the largest of those and
measures it, which may download the model first. One that failed to start last
time gives way to the next; name it to try it again. When no backend can run any
model, it says why for each backend and exits with an error. With the LiteLLM
router, the model it starts becomes the router's `local` model, and the model
`relaylm setup` serves stays reachable under its own name (see [Routing to the
started model](#routing-to-the-started-model)). `--start` refuses to replace a
model server that runs with another config.

#### Colibrì

[Colibrì](https://github.com/JustVugg/colibri) runs large mixture-of-experts
models from disk with little RAM. RelayLM needs Colibrì 2.4.0 or newer and
runs `coli serve` as a host process on port 8001, with the RAM budget and
context from the plan. It listens on `127.0.0.1`, or, when the prompt router
runs in a container, on the gateway address of RelayLM's `relaylm` container
network, so the router can reach it. On Windows, `relaylm setup` installs
Colibrì; on Linux and in WSL2 you install it. RelayLM never downloads its models.

To install it on Linux or in WSL2, you need Python 3.10 or newer as the `python3` on your
`PATH`, and a C compiler. If your distro's Python is older, put a current
one in a virtual environment with [uv](https://docs.astral.sh/uv/):

```bash
sudo apt install build-essential   # make, gcc and OpenMP
uv python install 3.14
uv venv --python 3.14 ~/.venvs/colibri && source ~/.venvs/colibri/bin/activate
git clone https://github.com/JustVugg/colibri ~/colibri
~/colibri/c/coli --version         # 2.4.0 or newer
```

Don't run Colibrì's `./start-here.sh`: it runs `coli setup`, which asks you
to pick a model, downloads it and serves it on port 8000. RelayLM picks the
model. The first time `fit --start` runs a model family, RelayLM builds
Colibrì's engine for it with `coli build`, which takes a few minutes and
writes its output to `~/.config/relaylm/colibri.log`. That build runs on the
CPU only; to use the GPU, build Colibrì for CUDA yourself.

`coli` runs on the first `python3` on `PATH`, so activate that venv in the
shell where you run `relaylm fit` and `fit --start` too.

On Windows, `relaylm setup` installs it: see
[Colibrì on Windows](#colibrì-on-windows). There Colibrì always listens on
`127.0.0.1`, and a container router reaches it as `host.docker.internal`
(Podman: `host.containers.internal`). `fit --start` asks for its model list
from inside the router's container first, and says when that fails.

RelayLM uses the first `coli` it finds:

1. `ami.colibri.path` in `~/.config/relaylm/config.yml`
2. `coli` on `PATH`
3. `~/colibri/c/coli`, a clone in your home folder
4. On Windows, the release `relaylm setup` installed that fits the GPU

To name your own copy, set its path. On Windows this can also be the folder of
an unpacked release:

```yaml
ami:
  colibri:
    path: C:\colibri
```

If there is no `coli` at that path, RelayLM goes on to the next place without a
warning, so check the `Using Colibrì at` line that `fit --start` prints.

It runs on Linux, in WSL2 and on Windows, not on macOS. Keep its models on a local
NVMe or SSD drive, not a network drive or `/mnt/c` in WSL2: Colibrì reads
experts from disk on every token.

Colibrì runs model files already on your disk; RelayLM never downloads them.
`fit --start` finds them in this order:

- A folder or GGUF file you pass, such as `relaylm fit ~/colibri-models/qwen36-35b --start`.
  If you already ran `coli setup`, its model is in `~/colibri-models`. It
  also serves that model on port 8000, the port of RelayLM's model server, so
  stop it with `coli stop --port 8000` before you run `relaylm setup` or
  `fit --start`.
- A catalog GGUF entry, such as `"unsloth/Qwen3-30B-A3B-GGUF Q4_K_M"`, or a
  Hugging Face id, found in `ami.model_dir` (or `--model-dir`),
  `HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub` or
  `~/.cache/huggingface/llama.cpp`. Download one with
  `hf download unsloth/Qwen3-30B-A3B-GGUF --include "*Q4_K_M*"`. A download
  that has not finished is not used, see below. If it fails with `Permission denied`,
  see [Permission Denied in the Hugging Face
  Cache](#permission-denied-in-the-hugging-face-cache).

RelayLM uses a model only when all its weights are there: every file the
index or the shard names call for, every part of a split GGUF, and no
safetensors file shorter than its header says. A folder with only a
`config.json` is not a model. When something is missing, `fit` names it. Run
the same `hf download` command again to resume a download; for your own
folder, restore the file or pass another copy.

Prefer a GGUF. Colibrì's engine for Qwen3 and Qwen3.5 models (and Flint,
Muse Spark and LFM3) doesn't read most of them as published on Hugging
Face, only Qwen3.6-style checkpoints, so `fit` says when a downloaded
folder needs a GGUF or Colibrì's converter instead.

A GGUF needs a Colibrì folder made by `coli import`. RelayLM uses
`model.colibri` next to the file when you made one (for a split GGUF, the name
without `-00001-of-0000N`), and otherwise runs
`coli import` itself the first time, into `~/.config/relaylm/colibri/`. The
weights stay in the GGUF. If the import fails, `fit` shows coli's error and
tries the next plan.

Colibrì 2.4.0 runs model families such as Qwen3, Qwen3.5, Qwen4, GLM,
DeepSeek V4, Kimi, Mistral Large 4 and MiMo. `fit` reads the version from
`coli --version` and the model's `config.json`, and says when Colibrì cannot
run the model, when the installed Colibrì is too old, or where it looked when
it found no copy. A Colibrì newer than any RelayLM has tested is used with a
warning. Before it starts, `fit --start` asks `coli doctor` whether Colibrì
knows the model's family, and tries the next plan when it does not.

After it starts, RelayLM sends one request with a tool to check that the model
can make tool calls; if it cannot, `fit` warns that coding agents cannot use
it. Qwen3-30B-A3B is one that cannot: Colibrì 2.4.0 asks it for tool calls in
Qwen3.6's format, not its own, and returns the call as plain text
([Colibrì issue 3654](https://github.com/JustVugg/colibri/issues/3654)). Chat works.
The server's output goes to `~/.config/relaylm/colibri.log`.

Colibrì keeps running after `fit` ends. Stop it, and take it out of the
router, with:

```bash
relaylm stop colibri
```

#### Routing to the started model

RelayLM keeps a list of the model servers it started in
`~/.config/relaylm/endpoints.json`. Each time it builds the router (`setup`,
`providers add`, `fit --start`, `stop`), it checks that each server still
answers with its model, drops the ones that do not, and says so. The server
started last is the router's `local` model, which `relaylm-auto` also uses;
the others are reachable by their model name, for example
`"model": "Qwen/Qwen3-14B"`.

- If the local server dies between two commands, `relaylm-auto` sends prompts
  to your cloud provider; `local` returns an error and never leaves the machine.
- `relaylm stop [colibri|vllm|llamacpp]` stops the servers `fit --start`
  started (all of them without an argument), also ones the router does not
  use, and rebuilds the router. If a server cannot be stopped, it says so,
  exits 1 and finds that server again next time. The
  server `relaylm setup` runs keeps running; run `relaylm setup` again to make
  it the `local` model again.
- With `--team --native`, `fit --start` and `stop` print the
  `sudo relaylm setup --team --native --yes` command that applies the change.
- When the router runs in a container but this host cannot listen on the
  `relaylm` network's gateway (as can happen with rootless Podman, whose
  networks live in their own namespace), Colibrì still starts on `127.0.0.1:8001` and `fit`
  says the router cannot reach it. Use the OpenAI URL that `fit --start`
  prints to use it directly.

Colibrì has no API key. On the gateway address, other containers and programs
on this machine can reach it, but other machines cannot. On Windows that goes
for every container of Docker or Podman, whatever its network.

#### Measured speed

After `fit --start` starts a model, RelayLM measures it with three fixed
prompts (none of your data) and keeps the median. If the model runs at under
half the slowest predicted speed, or never becomes ready, RelayLM stops it and
tries the next best backend and policy, up to three starts in all. A model
whose speed was unknown is stopped only when it runs under
`ami.min_tokens_per_s`. Either way `fit` shows the measured speed from then
on, and ranks the model by it. RelayLM reads free memory again before each
start.

If the machine was busy during that run, the low speed still counts, for 90
days. `relaylm telemetry clear` deletes all measured speeds, so the next
`fit --start` measures again.

To stop `fit` from recommending a model that does not run well on your machine,
whatever its speed, block it in `~/.config/relaylm/config.yml` by the name `fit`
prints, or by its path:

```yaml
ami:
  blocked_models:
    - unsloth/Qwen3-30B-A3B-GGUF Q4_K_M
```

`fit` then lists it as blocked and never starts it, even when you name it.
Remove the line to allow it again. `relaylm setup` does not read this list.

Measure any running OpenAI-compatible server yourself:

```bash
relaylm bench                                  # the local server
relaylm bench --url http://host:8000/v1 --tokens 256
```

Tokens are counted from the server's own figures (its token usage, or
llama.cpp's timings), because one streamed chunk can hold several tokens or
part of one. A server that reports neither is measured by counting chunks, and
the speed is shown as `(estimated from N stream events)`. Such a speed never
makes `fit --start` stop a server, does not correct the estimates of other
models, and does not replace a more exact speed already logged for the model.
It can move a model or backend down when `fit` ranks them, but not up: `fit`
shows the speed but ranks it no higher than its own estimate, and uses the
lower of the two to decide whether the model is fast enough.

A reply that arrives all at once can only be timed by the server's own timings.
Without them `relaylm bench` fails, and `fit --start` says the speed could not
be measured, keeps the server running, and routes to it by its size instead.

Each result goes to `~/.config/relaylm/telemetry.jsonl` (readable only by
you, never sent anywhere): the hardware, model, backend, policy, context,
time to first token, tokens per second, the speed `fit` predicted, Colibrì's
disk-wait and compute time per token, and whether the start worked. It never
holds prompts, replies, keys or paths (a local model is logged by its folder
name). `fit` uses these speeds in place of its
estimate and marks them `(measured)`, or `(measured, counted from stream
events)` when the server gave no token count. A speed counts only for the backend that
measured it, the same engine version (the local image, or `coli --version`),
quantization and context, and for 90 days; older runs stay in the file but no
longer predict anything. With the LiteLLM router, the model `fit --start`
started becomes its `local` model (see [Routing to the started
model](#routing-to-the-started-model)), and the measured speed decides which
tiers stay local (see [Local Tiers](config.md#local-tiers)). The log keeps one 10 MiB backup;
`relaylm telemetry clear` deletes both files.

### Optimize for What You Do

`relaylm setup` picks a model by its size. `relaylm optimize` measures: you say
what the model is for, and it tests a few models and settings on this machine,
runs the best one, and saves it.

```bash
relaylm optimize                                  # asks what it is for
relaylm optimize --workload coding                # for coding agents
relaylm optimize --workload coding --model qwen-coder
relaylm optimize --workload chat --objective speed
relaylm optimize --reset                          # forget the saved configuration
```

| Workload | For | First token within | Tokens per second |
|---|---|---|---|
| `coding` | Coding agents; needs tool calls | 15 s for 8,000 tokens | 20 |
| `chat` | General conversation | 2 s for 500 | 10 |
| `documents` | Questions about long texts | 60 s for 24,000 | 10 |
| `evaluation` | Judging the output of other models | 10 s for 4,000 | 10 |
| `red-teaming` | Authorized security and safety testing | 5 s for 1,000 | 10 |
| `translation` | Translating text | 5 s for 1,000 | 15 |
| `summarization` | Shortening long texts | 60 s for 24,000 | 10 |
| `clinical` | Medical texts and questions | 30 s for 8,000 | 10 |
| `financial` | Financial texts and questions | 30 s for 8,000 | 10 |
| `research` | Scientific papers and questions | 60 s for 24,000 | 10 |
| `education` | Teaching and exercises | 3 s for 1,000 | 10 |

`--objective` says what "best" means: `balanced` (the default) is the best model
that reaches both goals, `quality` the same with goals four times looser, and
`speed` the shortest wait. Models are ranked by size and precision; RelayLM does
not measure how good the answers are. When nothing reaches the goals, the fastest
configuration runs, and the output says what it misses.

**What happens to your server.** RelayLM first lists what it will test and
download, and asks. The download finishes before anything stops. Then the local
model is away for some minutes; meanwhile `relaylm-auto` uses your cloud provider,
unless [local only](#local-only) is on. If anything fails, or you press Ctrl-C,
the server you had is started again. If the computer restarts during a test, run
`relaylm setup`.

**Downloads.** Only the most promising model is downloaded, after your yes. When
it misses a goal, RelayLM asks before it downloads one more. Each file is
checked against its SHA-256 before it is loaded.

**Models from Hugging Face.** Besides the models RelayLM knows, `optimize` looks
on Hugging Face for ones made for your workload (not for `chat` and `documents`),
among the files of `Qwen`, `google`, `tencent`, `ibm-granite`, `ggml-org`,
`unsloth` and `bartowski`. The list shows the model it was made from, as its page says, who published
the files, and its license, which you should read before you use it for work. The tags
come from the uploaders; nobody checked that a model is good at what they say.
For `coding`, Qwen3-Coder from RelayLM's own list goes before them where it runs well.
The search sends only the tags and those names, without your token. Without a
connection, `optimize` goes on with the models it knows. Models whose safeguards
were removed are offered only for `red-teaming`, marked `uncensored`, and each needs
your own yes: `--yes` leaves them out.

**Afterwards** `relaylm setup` keeps the configuration. It picks by itself again
when you pass `--models`, `--backend`, `--max-model-len` or `--team`, and when
the saved model does not fit the free memory; it then says why.

`clinical` and `financial` ask whether prompts must stay on this machine (default
yes). Nobody checked these models for professional use: have a professional review
the answers. Not available in team mode; Colibrì models are not tested.

### Advanced Tuning

You should not normally need these flags. If auto-sizing failed (rare —
report it) or you have a specific workload in mind, you can override:

| Flag | When to reach for it | Example |
|------|---------------------|---------|
| `--max-model-len` | You want longer context than auto-tuning picked (e.g. for long-document tasks) and you have VRAM headroom | `relaylm setup --max-model-len 32768` |
| `--max-num-seqs` | Multiple agents will hit the router concurrently and you want higher throughput | `relaylm setup --max-num-seqs 4` |
| `--gpu-memory-util` | You've freed up VRAM since the last setup and want vLLM to grab more | `relaylm setup --gpu-memory-util 0.92` |

Changing any of these tuning flags recreates the running container
(RelayLM detects the configuration drift and stops + restarts vLLM with
the new flags).

### Behind a Proxy

Where the internet is reached only through a proxy, set the standard
variables before running RelayLM:

```bash
export HTTPS_PROXY=http://proxy.corp.example:3128
export HTTP_PROXY=http://proxy.corp.example:3128
export NO_PROXY=.corp.example     # internal hosts, such as a team server
```

RelayLM honours them everywhere it reaches the internet:

- **Its own calls**, such as the Hugging Face access check and the Bedrock
  forwarding of `cloud run --target bedrock`, go through the proxy.
- **The model and router containers** get the variables, so model downloads
  and calls to cloud providers go through the proxy. The router still
  reaches the model container directly.
- **Native team services** (`--native`) get them in their environment files.

Calls to RelayLM's own parts never go through the proxy: RelayLM adds
`localhost`, `127.0.0.1` and `::1` to `NO_PROXY`, for itself and for the app
under `relaylm cloud run`, whose SDK must reach the local proxy directly.
`relaylm cloud env` prints that `NO_PROXY` too. Setting or changing a proxy
replaces the running containers on the next `relaylm setup`.

Two things RelayLM doesn't configure:

- **Image pulls** use the container runtime's own proxy settings. Podman
  reads these variables. Docker Desktop has a proxy page in its settings;
  Docker Engine on Linux needs `HTTP_PROXY` and `HTTPS_PROXY` in a systemd
  drop-in for `docker.service`.
- **A proxy that inspects TLS** needs your company's CA certificate trusted
  by Python and inside the containers; RelayLM doesn't install it.

With `--native`, `sudo` drops the proxy variables unless you keep them:

```bash
sudo --preserve-env=HTTPS_PROXY,HTTP_PROXY,NO_PROXY relaylm setup --team --native --yes
```

A later run without them keeps the proxy saved in `/etc/relaylm/env` and
`/etc/relaylm/vllm.env`; edit those files to remove it.

### Hugging Face Token (optional)

vLLM downloads model weights from the Hugging Face Hub. Anonymous downloads
are rate-limited; setting a token enables faster, rate-limit-free downloads
and access to gated models (e.g. some Llama and Mistral releases).

1. **Create a Hugging Face account** at
   [https://huggingface.co/join](https://huggingface.co/join).
2. **Generate an access token**: open
   [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens),
   click "Create new token", choose the **Read** role (sufficient for
   downloads), give it a name (e.g. `relaylm`), and copy the value — it
   starts with `hf_`.
3. **Set the `HF_TOKEN` environment variable** in the shell where you'll
   run `relaylm setup`:

   - **Linux / macOS / WSL2** (bash or zsh):

     ```bash
     export HF_TOKEN=hf_xxx...
     # Persist across shells:
     echo 'export HF_TOKEN=hf_xxx...' >> ~/.bashrc
     ```

   - **Windows PowerShell**:

     ```powershell
     $env:HF_TOKEN = "hf_xxx..."
     # Persist (new shells only):
     setx HF_TOKEN "hf_xxx..."
     ```

   For RelayLM in WSL2, set the variable **inside the distro**: PowerShell's
   variables do not reach it unless `WSLENV` is configured.

4. **Run `relaylm setup`** — the token is forwarded to the model server
   automatically. If you omit `--yes`, you will be prompted interactively
   if the env var is not set.

**Gated models**: for models behind a license agreement (e.g.
`meta-llama/...`), visit the model's page on Hugging Face and accept the
license while signed in. The token alone is not enough.
Before starting vLLM, `relaylm setup` checks that your token can download
the model. Auto-selection skips gated models you can't access and picks the
next one that fits. An explicit `--models` choice stops with the steps to
get access.

**Security**: tokens grant read access to your Hugging Face account; treat
them like passwords. The token is exposed in the container's environment
(visible via `docker inspect`), so use a dedicated read-only token rather
than your account's full-access one. Revoke at
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
if it leaks.

---

## Provider Configuration

RelayLM supports external AI providers as fallback or primary inference sources. You can configure Anthropic and OpenAI.

### Adding a Provider

RelayLM prompts for the key without showing it, which keeps it out of your
shell history:

```bash
relaylm providers add anthropic
Enter anthropic API key:
```

Or for OpenAI: `relaylm providers add openai`.

### Custom API Base URL

```bash
relaylm providers add openai --base-url https://custom.example.com/v1
```

### Skip Confirmation

`--yes` doesn't prompt, so pass the key with `--key`, from a secrets tool
rather than typed:

```bash
relaylm providers add anthropic --key "$ANTHROPIC_API_KEY" --yes
```

### Choose the Cloud Model

Complex prompts go to `claude-sonnet-5-5` (Anthropic) or `gpt-5.6-sol`
(OpenAI) by default. Pick another with `--model`:

```bash
relaylm providers add anthropic --model claude-opus-5-5
```

Adding a provider updates a running router automatically.

### Listing Providers

```bash
relaylm providers list
```

Example output:

```text
anthropic: enabled=True, key set
openai: enabled=True, no key
```

### Removing a Provider

```bash
relaylm providers remove openai
```

This deletes the provider's key and settings. A running router stops sending
prompts to it right away. If the credential manager won't delete the key, the
command says so and changes nothing.

### Prompt Routing

`relaylm setup` starts a [LiteLLM](https://docs.litellm.ai/docs/proxy/auto_routing)
proxy in front of the local model server. It scores each prompt with a local heuristic (no
extra model call) and picks a tier. Which tiers stay local depends on what
the local model can handle; the rest go to the first cloud provider in
`fallback.order` (everything stays local without one):

| Local model | Stays local | Goes to the cloud |
|-------------|-------------|-------------------|
| GPU, 30B or more | Simple, medium, complex | Reasoning |
| GPU, 14B to under 30B | Simple, medium | Complex, reasoning |
| CPU only, or GPU under 14B | Simple | Medium, complex, reasoning |

Setup prints the split it chose. To pick the tiers yourself, see
[Local Tiers](config.md#local-tiers).

Prompts that contain a "complex" keyword (such as `refactor`, `migrate`,
`root cause`, `race condition`) always go to the cloud provider. You can
change the list in `config.yml`; see
[Routing Keywords](config.md#routing-keywords).

**Long prompts go to the cloud too.** Whatever the tier, a prompt too long
for the local model's context window goes to the cloud providers, in
`fallback.order`. "Too long" means more than the context minus 4,096
tokens kept for the reply, minus 10% because the router counts tokens
differently from the model: about 11k tokens at a 16k context. Below an
8k context, half of it is kept for the reply instead. A coding
agent's session therefore starts locally and moves to the cloud as it
grows.

#### Local only

`relaylm setup --local-only` keeps every prompt of `relaylm-auto` on this
machine, for work with private data. No tier and no fallback then uses the
cloud: a prompt that is too long, or that comes while the local model is down,
gets an error instead. Each setup prints that it is on, and it stays on until
`relaylm setup --no-local-only`.

- It covers `relaylm-auto`. An agent that asks for `anthropic` or `openai` by
  name still sends its prompts there.
- RelayLM 0.7 and older do not know the setting. Before you go back to one of
  them, remove the provider with `relaylm providers remove`.

The router serves these model names:

- `relaylm-auto`: automatic routing (use this in your agent)
- `local`: always the local model. A prompt too long for it gets a
  context-length error; it never goes to the cloud.
- `anthropic` / `openai`: always that provider

To see where a request went, read the response header
`x-litellm-model-api-base`: `http://relaylm-vllm:8000/v1` is setup's model
server, and an address on port 8001 is Colibrì.

It speaks both the OpenAI API (`/v1/chat/completions`) and the Anthropic API
(`/v1/messages`). To run without a router, use `relaylm setup --router none`;
this removes the router container, and the router from the config files of
OpenCode and Claude Code. Point your agent at vLLM yourself.

The router needs an API key, because it spends your cloud credits and other
users on the same machine can reach `127.0.0.1`. `relaylm setup` creates the
key once, stores it in your keychain (service `relaylm-router`), and prints
it. Give it to your agent as its API key.

---

## Agent Configuration

RelayLM detects supported coding agents, records them in its own config and, when the LiteLLM router is set up, points them at it. `relaylm setup` runs this for you at the end.

### Autoconfig

```bash
relaylm autoconfig
```

This scans for Claude Code (`~/.claude/settings.json` or `claude` on PATH) and OpenCode (`~/.config/opencode/opencode.json` or `opencode.jsonc`, or `opencode` on PATH), creates a timestamped backup of `~/.config/relaylm/config.yml`, and writes an `agents.<name>` entry for each detected agent. The summary shows what was detected, what was written, and where the backup lives.

With the LiteLLM router configured, autoconfig also writes the agents' own config files. It backs up each file to `~/.config/relaylm/backups/` before changing it and keeps every other setting:

- **OpenCode** (automatic): adds a `relaylm` provider with models `relaylm-auto` and `local` to `~/.config/opencode/opencode.json` (or `opencode.jsonc`; `%USERPROFILE%\.config\opencode\` on Windows). Each model gets its real context window as its limit, so OpenCode compacts the conversation before it overflows: `local` gets the local model's; `relaylm-auto` gets the smallest window among your cloud models (it sends long prompts there), or the local one without a cloud provider. Session titles use `local` (`small_model`). Unless you have picked other models, the default becomes `relaylm/relaylm-auto` with a cloud provider and `relaylm/local` without; `--set-default` forces `relaylm/relaylm-auto`. If the file contains comments, RelayLM leaves it alone and prints the block to paste, because rewriting would delete the comments. A file it cannot write is named in the summary, and the other agents are still set up.
- **Claude Code** (opt-in): `relaylm autoconfig --claude-code` sets the router's `env` keys in `~/.claude/settings.json`. After that, every Claude Code session goes through the router, so Claude Code stops working while the router is down. Once opted in, later runs of `relaylm setup` or `relaylm autoconfig` keep the address up to date. `relaylm setup --router none` removes these keys again.

If no supported agents are detected, the command lists Claude Code and OpenCode as the currently supported tools and exits without changing anything.

### Pointing your agent at the local router

Step-by-step guides: [OpenCode](setup-opencode.md) and
[Claude Code with Anthropic](setup-claude-code.md).

To wire an agent by hand instead, point it at the router endpoint printed by `relaylm setup` (default `http://127.0.0.1:4000/v1`, or `http://127.0.0.1:8000/v1` with `--router none`). Use model `relaylm-auto` with the router, or the served model id without it:

- **Claude Code** — in `~/.claude/settings.json`, set `env.ANTHROPIC_BASE_URL` to the router URL without `/v1` (default `http://127.0.0.1:4000`), `env.ANTHROPIC_AUTH_TOKEN` to the router API key printed by `relaylm setup`, and `env.ANTHROPIC_MODEL` to `relaylm-auto`.
- **OpenCode** — in `~/.config/opencode/opencode.json`, add an OpenAI-compatible provider (`"npm": "@ai-sdk/openai-compatible"`) with `options.baseURL` set to the router URL and `options.apiKey` set to the router API key, list the served model under its `models`, and set `model` to `<provider>/<model-id>`.

### Dry run

```bash
relaylm autoconfig --dry-run
```

Reports what would change without writing.

### Revert

```bash
relaylm autoconfig revert
```

Undoes what autoconfig wrote, and nothing else. In `~/.config/relaylm/config.yml` the `agents` section goes back to how the first autoconfig found it; providers and other settings added since are kept. In each agent config file, the settings RelayLM wrote go back to their earlier values (or are removed); your own edits since then are kept.

---

## Sandbox (Windows)

`relaylm sandbox` runs any program on native Windows with little of your PC in
reach: a coding agent, a test suite, or an eval framework.

```powershell
cd C:\code\my-project
relaylm sandbox -- opencode
relaylm sandbox -- python run_evals.py
relaylm cloud run --sandbox -- pytest -q
```

It needs Windows 11 24H2 or later with the updates of August 2026. On an older
Windows nothing is started. The first run downloads Microsoft's MXC launcher
(41 MB), which sends required diagnostic events to Microsoft.

| The program can | It cannot |
|---|---|
| Read and change the current folder | Read the rest of your user profile |
| Read the folders on `PATH` | Change Git hooks or `.git/config` |
| Call your models through RelayLM's router | Use the router's admin API, or see its key |
| Reach the hosts in `sandbox.yml` by HTTPS | Reach other hosts, your LAN, or other servers on this PC |
| Use half of the free RAM and 512 processes | Read the clipboard, or keep running after RelayLM ends |

| Option | Description |
|---|---|
| `--read PATH` | Another file or folder it may read (repeatable) |
| `--write PATH` | Another file or folder it may change (repeatable) |
| `--env NAME` | Pass on a variable of your shell (repeatable). Keys, `HF_TOKEN` and AWS credentials are not passed otherwise |
| `--memory GB` | Memory for all its processes together |

**Allowed hosts.** `~/.config/relaylm/sandbox.yml` is made on the first run and
lists the hosts RelayLM itself needs. Edit it to add or remove some; RelayLM never
changes it again. Refused hosts are named when the program ends, and in
`sandbox.log`. Some hosts in the list, such as `github.com`, accept uploads, so
remove those your program does not need. A program that ignores the standard proxy
variables has no network.

**Models.** The OpenAI, Anthropic and Bedrock SDKs, OpenCode and Claude Code are
pointed at the router by variables. A program with `127.0.0.1:4000` written into it
does not reach it. The agents start without your own settings, logins, plugins and
memory: the sandbox keeps those out of reach, and has a home of its own for each
project. A model call may not name a URL to fetch, such as an image link:
send the content itself.

**What it does not protect.** The program can read everything in the project, `.env`
files included, and can change files that you run later, such as build scripts.
Review its changes as you would a stranger's pull request. Git repositories inside
the project's folders are not locked. The sandbox shares the Windows kernel.

**Known limits.**

- Git Bash and shell hooks do not start before Git for Windows 2.98.0.
- `python` from the Microsoft Store does not start; use another Python.
- PowerShell prints "InitializeDefaultDrives ... failed" each time it starts. The
  command still runs, but a small model can take this for a failure.
- `taskkill` is RelayLM's own there, since Windows' does not work. It has `/PID`,
  `/IM`, `/T` and `/F`, and always ends by force.
- A tool installed in a folder that is not on `PATH`, such as one from
  `uv tool install`, needs `--read` for that folder.
- Networks where the internet needs a corporate proxy are not supported yet.

## Local Cloud Stack

Use this when you build an app that calls Amazon Bedrock. The local model
answers the app's Bedrock calls during development and tests, so you can
iterate on prompts without AWS cost or an AWS session. Then you run the same
tests against the real Bedrock before you ship. Production never uses
RelayLM, and nothing about RelayLM goes into your app's code or repo.

### What is answered locally

| API | Client | Local answer |
| --- | --- | --- |
| Bedrock Converse | boto3/botocore `bedrock-runtime` `converse`, other AWS SDKs | Text, tool use, structured output |
| Mantle Messages | Anthropic SDK `AnthropicBedrockMantle` | Yes |
| Mantle OpenAI-compatible | OpenAI SDK | Yes, with `--openai` |

Every Bedrock model id goes to the one local model, often a small one (for
example Qwen3-4B) that may not follow a complex JSON schema or length limit
that the real Bedrock models follow. Use `local` to check that the plumbing
and prompts work, and `--target bedrock` to check the model's behaviour: a
failure on `local` where the model broke your app's schema says little about
Bedrock. Streaming
(`ConverseStream`), `InvokeModel`, agents and knowledge bases are not served,
and images and documents are rejected; each fails with a clear "not
supported by the RelayLM local stack" error rather than a wrong answer.
Settings the local model can safely ignore, such as guardrail ids and cache
points, are ignored and logged.

### Setup

```bash
relaylm cloud setup
```

This starts the local model and the router like `relaylm setup`, on the
ports you set up before, but leaves your coding agents' config alone. If
RelayLM is already running, it uses that and starts nothing. On a
[team server](#team-mode) that is stopped, it refuses rather than turn the
server into a single-user setup: restart it with `relaylm setup --team`.
For `--target bedrock`, also install the cloud extra:
`uv tool install --reinstall 'relaylm[cloud]'`.

**On a team that shares a RelayLM server**, point the stack at it instead of
running a model on your machine:

```bash
relaylm cloud setup --server http://gpu01:4000/v1
```

Use the URL and key that `relaylm setup --team` printed. RelayLM checks that
the server answers and accepts the key, keeps the key in your keychain, and
from then on `cloud run` and `cloud serve` send the local target's calls to
that server. The proxy still listens only on your machine. Run
`relaylm cloud setup` without `--server` to switch back to a local model.

### Run your tests on a target

Wrap the command that runs your tests:

```bash
relaylm cloud run --target local -- pytest -q
relaylm cloud run --target bedrock -- pytest -q
relaylm cloud run --target direct -- pytest -q
```

- **`local`** (default): the local model answers. No AWS credentials needed:
  when botocore could find none, RelayLM sets placeholder
  `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, plus `AWS_REGION` if no
  region is set. That covers no keys, no default profile, and a profile in
  use (`AWS_DEFAULT_PROFILE`, then `AWS_PROFILE`, else the default) whose SSO
  login has expired and can't be refreshed. RelayLM decides this from the cached login in `~/.aws/sso/cache`,
  without logging in or making a network call. Your app's other AWS clients
  get the placeholders too, but those had no credentials to lose. With working
  credentials (environment keys, a profile with keys, a role or a
  credential process, or an SSO login that is live or can refresh), RelayLM
  sets none.
- **`bedrock`**: each call is forwarded to AWS, re-signed with your own
  session (`AWS_BEARER_TOKEN_BEDROCK` if set, otherwise your profile or SSO
  login). If your session has expired, the app gets Bedrock's own error;
  RelayLM never falls back to the local model.
- **`direct`**: RelayLM is out of the path and removes any of its settings
  from the environment, so the run is exactly what production sees. Use it as
  the last check before shipping.

RelayLM sets the SDKs' standard endpoint variables
(`AWS_ENDPOINT_URL_BEDROCK_RUNTIME`, `ANTHROPIC_BEDROCK_MANTLE_BASE_URL`, and
`OPENAI_BASE_URL` with `--openai`) for that one process only. Your app's other
AWS calls (S3, DynamoDB) keep your credentials and endpoints. Your app must not set these endpoints
itself; a client built without an explicit endpoint reads them already.

Add `--openai` when the app uses Bedrock's OpenAI-compatible API. Add
`--capture` to keep prompt and reply text in the log.

### IDE test panels

For a test runner that `cloud run` can't wrap, serve the stack in the
foreground and load its variables into the shell the tests run in:

```bash
relaylm cloud serve --target local      # leave running
eval "$(relaylm cloud env)"             # bash, in the test shell
relaylm cloud env | Invoke-Expression   # PowerShell
```

`relaylm cloud env --unset` prints the lines that remove them again. Never
paste these lines into a committed file.

### The leak guard

```bash
relaylm cloud check
```

It scans the files git tracks (every file outside git) for RelayLM
endpoints, placeholder keys and markers, prints `file:line: reason` for each,
and exits 1 if it finds any. Real Bedrock endpoints are not flagged. Add it to
pre-commit:

```yaml
- repo: local
  hooks:
    - id: relaylm-cloud-check
      name: relaylm cloud check
      entry: relaylm cloud check
      language: system
      pass_filenames: false
```

or run it as a CI step. A setting that slips through anyway fails loudly: the
placeholder keys are accepted by no cloud.

### Call log and cost

Every call through `local` or `bedrock` is logged to
`~/.config/relaylm/cloud/calls.jsonl`: requested and served model, tokens,
latency, stop reason, ignored settings, and whether a structured-output
reply failed to parse as JSON (`bad_json`). RelayLM doesn't check the reply
against the schema: valid JSON that breaks it is for your app's own checks to
catch. `cloud run` prints a one-line summary when the command ends, naming
the model that served the run; if the command fails before any model call,
the summary says so with its exit code. Ctrl-C goes to your command, and
`cloud run` waits for it to clean up.

```bash
relaylm cloud log                  # summary of the last run, per model
relaylm cloud log --calls          # every call too
relaylm cloud log --run all        # all runs
relaylm cloud log --prices prices.yml
```

`--prices` adds the estimated Bedrock cost avoided (`local`) or spent
(`bedrock`). RelayLM ships no price table, because prices change; write your
own, in USD per 1,000 tokens:

```yaml
anthropic.claude-sonnet-5-5:
  input: 0.003
  output: 0.015
```

A model with no price shows `unknown`, never zero.

### Let a coding agent wire up a project

```bash
relaylm cloud instructions                    # print them
relaylm cloud instructions --write AGENTS.md  # or CLAUDE.md
```

These are step-by-step instructions for Claude Code, OpenCode or another
agent. The agent lists the project's model calls and marks which are
supported, makes sure each endpoint comes from the environment, adds
`relaylm cloud check` to pre-commit, documents the three targets, and proves
the setup with one local call. `--write` adds them as one marked section and
replaces that section on later runs; the file still passes `cloud check`.

---

## Configuration Management

### View Configuration

```bash
relaylm config show
```

This prints your current configuration. API keys are never stored in it.

### Configuration File Location

```bash
relaylm config path
```

Example output:

```text
/home/you/.config/relaylm/config.yml
```

### Backups

RelayLM automatically creates timestamped backups before modifying the configuration. Backups are stored in:

```text
~/.config/relaylm/backups/config-{timestamp}.yml
```

### Listing Backups

```bash
relaylm config restore --list
```

### Restoring a Backup

```bash
relaylm config restore 20260509T172321
```

---

See the [Configuration Reference](config.md) for a complete description of all configuration file fields.

---

## Managing Secrets

Coding agents run commands and read files as you. Anything your user account
can read, an agent can read too, and it may end up in a prompt sent to a
model or in a file the agent writes. These practices keep RelayLM's keys,
and your others, out of reach.

### Where RelayLM keeps secrets

| Secret | Where |
| --- | --- |
| Cloud provider keys (`relaylm providers add`) | The system credential manager |
| Router API key (service `relaylm-router`) | The credential manager, and the agent config files that `autoconfig` writes, because the agent sends it |
| Shared team server key (`cloud setup --server`) | The credential manager (service `relaylm-team-server`) |
| Hugging Face token | `HF_TOKEN` in your environment; with `--native`, `/etc/relaylm/vllm.env` (root only) |
| Native team services' keys | `/etc/relaylm/env` (root only) |

The credential manager is macOS Keychain, Windows Credential Manager, or a
Secret Service keyring on Linux (GNOME Keyring or KWallet). When none works,
as on most headless Linux machines and in WSL2, RelayLM keeps the keys in
owner-only files under `~/.config/relaylm/secrets/`. It then prints a
yellow warning listing those files after `setup`, `cloud setup`,
`providers add`, `autoconfig` and `info`. Once a credential manager works,
the next of those commands moves the keys into it and deletes the files.

A credential manager keeps keys out of plain files, backups, `grep` and
accidental commits. It doesn't stop a program that runs as you from asking
for a key: an unlocked Linux keyring answers without a prompt. Limit what
your agents may run as well.

### Best practices

- **Use a credential manager.** On a headless Linux machine or in WSL2, set
  up a Secret Service keyring. If you can't, keep the agent away from
  `~/.config/relaylm/secrets/` (see the next item).
- **Deny your agents access to secret files.** In Claude Code, add deny
  rules to `.claude/settings.json` or `~/.claude/settings.json`:

  ```json
  {
    "permissions": {
      "deny": [
        "Read(~/.config/relaylm/secrets/**)",
        "Read(~/.aws/**)",
        "Read(./.env)",
        "Read(./.env.*)"
      ]
    }
  }
  ```

  These rules cover Claude Code's file tools. Shell commands such as `cat`
  need its sandbox, or an approval prompt for each command. Other agents
  have similar permission settings.
- **Don't type keys on the command line.** `relaylm providers add anthropic`
  without `--key` prompts for the key, which keeps it out of your shell
  history. RelayLM warns when a key is typed with `--key`. If that happened,
  delete the history entry and rotate the key.
- **Keep keys out of your environment and shell profile** where you can.
  Every process you start inherits them, agents included. Prefer the
  credential manager, or a secrets tool that injects a key into one command.
- **Keep keys out of projects.** Don't commit `.env` files with real keys,
  and add a secret scanner (for example gitleaks) to pre-commit.
  `relaylm cloud check` finds only RelayLM's own settings, not secrets.
- **Prefer short-lived credentials.** Use AWS SSO rather than long-lived
  access keys. The local cloud stack's `local` target needs no AWS
  credentials at all.
- **Limit what a leaked key can do.** Give each machine its own provider
  key, set a spending limit on it, and rotate it: run
  `relaylm providers add` again with the new key.
- **On a team, keep cloud keys on the server.** With
  [team mode](#team-mode), provider keys stay on the shared server, and
  developers hold only the router key.

---

## Troubleshooting

### After a Reboot or Crash

**Symptom**: after a restart, your agent or `relaylm cloud run` can't reach
the router (`Connection refused`, or "router is not answering").

**Cause**: RelayLM's servers don't restart by themselves. They stay
stopped after a reboot, a crash, or a container runtime restart.

**Solution**: make sure the container runtime is running (on Windows, start
Docker Desktop, if you use it), then run setup again:

```bash
relaylm setup --yes          # developer machine
relaylm cloud setup --yes    # if you use only the local cloud stack
relaylm setup --team --yes   # team server installed with containers
```

Setup starts new servers with your saved settings (ports, container
runtime and, with `--team`, the listen address):

- **Model files**: they are cached in `~/.cache/huggingface`, so nothing is
  downloaded again.
- **Router API key**: it is kept in your keychain, so your agents keep
  working with the key they have.
- **Agent config**: it isn't changed.

Until setup runs, agents pointed at the router fail, so start it before you
start your agent. More GPU memory is often free after a reboot, so setup may
switch to a bigger model that now fits. If it does, the first start includes
that model's download.

A team server installed with `--native` needs nothing: its systemd services
start at boot and restart after a crash.

A model that `relaylm fit --start` started, such as Colibrì, doesn't restart
either. Setup notices it no longer answers, says so, and routes without it;
run `relaylm fit --start` again to bring it back.

### Permission Denied in the Hugging Face Cache

**Error**: `hf download` fails with `Permission denied` under
`~/.cache/huggingface`.

**Cause**: before this was fixed, RelayLM's model containers ran as root. With
Docker Engine on Linux, and with any Docker used from WSL2, Docker Desktop
included, the folder and the models they downloaded then belonged to root.

**Solution**: run `relaylm setup`. It gives the folder back to your user,
without `sudo`, and starts the model server as your user. Without RelayLM's
containers, do it yourself:

```bash
sudo chown -R "$USER": ~/.cache/huggingface
```

### Container Runtime Not Found

**Error**: `No container runtime found (install Podman or Docker)`

**Solution**: Install Podman or Docker (see [Container Runtime](#container-runtime) above) and ensure it's running.

```bash
# Verify runtime is running
podman info
```

### GPU Not Detected

**Error**: No GPU detected when one is installed.

**NVIDIA**:

```bash
# Verify NVIDIA drivers are installed
nvidia-smi
```

If `nvidia-smi` is not found, install NVIDIA drivers and the CUDA toolkit.

**Error**: `could not select device driver` or `unresolvable CDI devices` on
Linux. The driver works, but containers cannot use the GPU yet. Install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
run the commands that `setup` shows, then run `relaylm setup` again.

### Colibrì Doesn't Work on Windows

**Symptom**: `relaylm setup` warns about Colibrì, or `relaylm fit` says
`coli was not found` or doesn't use your GPU. The rest of RelayLM works
without it.

**Solution**: run `relaylm setup --yes` again. It tries a failed download again,
replaces a release with missing files, and checks one that is already there. If
the message stays:

| Message | What to do |
|---|---|
| `Colibrì was not installed: Downloading ... failed` | Check the connection, and your [proxy](#behind-a-proxy) if you have one |
| `... (its SHA-256 differs)` | Nothing was installed. Try again; if it stays, something changes the download, such as a proxy |
| `... is older than 2.4.0` | Your own Colibrì is too old. Update it, or remove it and run setup again |
| `... is missing from ...` | Antivirus software may have removed the file. Allow that folder, then run setup again |
| `Windows application control does not allow ...` | A policy blocks Colibrì. Ask whoever manages the PC |
| `coli --version failed`, or `... did not run` | Stop Colibrì with `relaylm stop colibri`, delete the folder that the message names, and run setup again |
| `Colibrì runs without CUDA here: ...` | Colibrì works, on the CPU. For the GPU, install the current [NVIDIA driver](https://www.nvidia.com/drivers), then check the GPU as below |
| `coli was not found` | Run `relaylm setup`. After a change of GPU, the installed release may be the one that doesn't fit |

What RelayLM knows about the GPU (`compute_cap` must be 8.0 or higher for CUDA):

```powershell
nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
```

Which releases are installed, and whether one starts (use the folder you have):

```powershell
dir ~\.config\relaylm\engines\colibri
uv run --no-project python "$HOME\.config\relaylm\engines\colibri\2.4.0-cpu\coli" --version
```

If the wrong Colibrì is used, one that comes first in [the order](#colibrì) is
in the way: check `ami.colibri.path` with `relaylm config show`, and `PATH` with
`Get-Command coli`.

If a model doesn't start on Colibrì, read `~/.config/relaylm/colibri.log`.
`relaylm fit --start` then tries the next plan by itself.

### API Key Errors

**Error**: Authentication errors when using provider fallback.

**Solution**: Verify your API key is stored:

```bash
relaylm providers list
```

If a provider shows "no key", re-add it:

```bash
relaylm providers add anthropic
```

### Port Already in Use

**Error**: `address already in use` or similar port conflict.

**Solution**: Specify a different port:

```bash
relaylm setup --port 8080
```

### vLLM Container Fails to Start

**Error**: `Failed to start vLLM container` or container exits immediately.

**Possible causes**:

- Insufficient disk space for model download
- Container runtime permission issues
- Port already bound by a previous container

**Solutions**:

- Free up disk space
- Run setup with `--runtime podman` or `--runtime docker` explicitly
- Remove any stranded container holding port 8000:
  `docker ps --filter "publish=8000"` then `docker rm -f <id>`

### Container exits with "No available memory for the cache blocks"

This means vLLM loaded the model but had no room left for the KV cache.
First, make sure you're on the current version (auto-sizing computes
both flags from your hardware now). If it still happens:

- Free up VRAM (close GPU-heavy apps on the host) and re-run.
- Try `relaylm setup --max-model-len 16384` to shrink the KV cache (coding
  agents need at least that much).

### Setup Exits with "No local model fits"

**Error**: `No local model fits your available VRAM (X GB free of Y GB
total).`

**Cause**: Your free VRAM is below the minimum any registered model
needs at a usable context length.

**Solutions**:

- Free up VRAM on the host (close other GPU-using apps) and re-run.
- Configure a cloud provider so requests are proxied to Anthropic or
  OpenAI: `relaylm providers add anthropic`.
- If you know your card can handle a specific model, pass it explicitly:
  `relaylm setup --models someone/Foo-7B` (heuristic sizing applies).
