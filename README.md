<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/python-3.11+-blue?style=flat&logo=python&logoColor=white&labelColor=333">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11+-blue?style=flat&logo=python&logoColor=white&labelColor=333">
</picture>

![MIT License](https://img.shields.io/badge/license-MIT-green?style=flat)
[![Ruff](https://img.shields.io/badge/code_style-ruff-000000?style=flat)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-blue?style=flat)](https://github.com/python/mypy)

# RelayLM

**Local AI routing infrastructure — one command to bootstrap your environment.**

RelayLM auto-detects your hardware (RAM, CPU, GPU), selects appropriate models from Hugging Face, starts an inference server via Podman or Docker, or as a Windows process (vLLM on GPUs with 24 GB of VRAM or more, llama.cpp otherwise, including laptops with no GPU at all), and configures cloud provider fallback and coding agents — all with a single command.

## Prerequisites

- **Python 3.11** or later
- **Podman** or **Docker** (container runtime). Optional on Windows
- **Windows users**: RelayLM runs natively, with CUDA — see [Windows](docs/guide.md#windows). WSL2 works too.
- *(Optional)* Set `HF_TOKEN` for faster, rate-limit-free model downloads — see [Hugging Face Token](docs/guide.md#hugging-face-token-optional).

## Install

RelayLM is a command-line tool. Install it with
[uv](https://docs.astral.sh/uv/getting-started/installation/), which gives it
its own virtual environment instead of your system Python:

```bash
uv tool install relaylm
```

Add the `cloud` extra for the [local cloud stack](docs/guide.md#local-cloud-stack)'s
`--target bedrock`: `uv tool install 'relaylm[cloud]'`. Upgrade with
`uv tool upgrade relaylm`.

Or from source:

```bash
uv tool install git+https://github.com/agentic-ai-tools/relaylm.git
```

Or run straight from a local checkout, without installing:

```bash
git clone https://github.com/agentic-ai-tools/relaylm.git
cd relaylm
uv run relaylm setup
```

`uv run` creates a project-local `.venv` with the dependencies on first use and
runs your working copy, so code edits take effect on the next run.

## Quick Start

```bash
relaylm setup --yes
```

The first `relaylm setup` asks what you will use the model for, then picks, downloads
and tunes one for that (see [First Setup](docs/guide.md#first-setup)). With `--yes`
it asks nothing and picks a general model.

This will:

1. Detect your hardware (RAM, CPU cores, GPU)
2. Select models appropriate for your system
3. Pull and start a vLLM or llama.cpp container with the selected model
4. Start a prompt router (LiteLLM) in front of it
5. Save configuration to `~/.config/relaylm/config.yml`
6. On Windows, try to install [Colibrì](docs/guide.md#colibrì-on-windows), for
   [models larger than your memory](#models-larger-than-your-memory). It is
   optional: if that fails, setup warns and the rest still works

After setup, your router is available at `http://127.0.0.1:4000/v1`. Send
model `relaylm-auto`: simple prompts go to the local model, complex ones to
your cloud provider (see [Prompt Routing](docs/guide.md#prompt-routing)).
Pass `--router none` to skip the router and use the model server directly on port 8000.

On first run, RelayLM prints which model it selected and the memory
breakdown it computed — see [Backends](docs/guide.md#backends) and
[Auto-Sizing](docs/guide.md#auto-sizing).

RelayLM doesn't start again by itself after a reboot or crash. Run
`relaylm setup --yes` again: it reuses your settings, downloaded models and
router key (see [After a Reboot or Crash](docs/guide.md#after-a-reboot-or-crash)).

## Models Larger Than Your Memory

[Colibrì](https://github.com/JustVugg/colibri) runs large mixture-of-experts
models by reading their experts from disk, so they need far less RAM than their
size. `relaylm fit` plans for it next to vLLM and llama.cpp:

```bash
# The largest useful model here, and how fast
relaylm fit
# Colibrì runs models already on disk (this one is about 19 GB)
uvx --from huggingface_hub hf download unsloth/Qwen3-30B-A3B-GGUF --include "*Q4_K_M*"
# Start it on the fastest engine
relaylm fit "unsloth/Qwen3-30B-A3B-GGUF Q4_K_M" --start
# When Colibrì runs it, stop it with
relaylm stop colibri
```

- **Windows**: `relaylm setup` installs the Colibrì release that fits your GPU,
  or uses your own copy. See [Colibrì on Windows](docs/guide.md#colibrì-on-windows).
- **Linux and WSL2**: [install it yourself](docs/guide.md#colibrì). It doesn't
  run on macOS.
- `fit --start` measures the real speed and tries the next plan when a start
  fails or is too slow.
- The prompt router sends `relaylm-auto`'s local prompts to the started model,
  so chat works without new settings.
- Coding agents also need tool calls, and not every model can make them on
  Colibrì: the one above cannot. `fit --start` checks, and warns when an agent
  can't use the model. `relaylm stop colibri` goes back to setup's model.

Streaming from disk is slow, often under 1 token per second for the largest
models, so keep them on a local NVMe or SSD drive.

## Next Steps

- [User Guide](docs/guide.md) — Detailed installation and configuration instructions
- [OpenCode setup](docs/setup-opencode.md) — OpenCode with free cloud models
- [Claude Code setup](docs/setup-claude-code.md) — Claude Code with the Anthropic API
- [Provider Configuration](docs/guide.md#provider-configuration) — Add Anthropic or OpenAI as cloud fallback
- [Agent Setup](docs/guide.md#agent-configuration) — Auto-configure Claude Code and OpenCode
- [Colibrì](docs/guide.md#colibrì) — Which models it runs, where RelayLM looks for them, and how to install it on Linux
- [Local Cloud Stack](docs/guide.md#local-cloud-stack) — Answer an app's Bedrock calls with the local model in development and tests
- [Sandbox](docs/guide.md#sandbox-windows) — Run agents, tests and evals on Windows with little of the PC in reach
- [Contributing](CONTRIBUTING.md) — Development workflow and how to contribute

## Commands

| Command | Description |
|---------|-------------|
| `relaylm setup` | Bootstrap the local AI routing environment |
| `relaylm fit` | The largest useful model this machine can run, and how fast; `--start` starts it |
| `relaylm optimize` | Test a few local models and settings for what you do, run the best one and save it |
| `relaylm stop [backend]` | Stop the servers `fit --start` started, and route without them. Without containers, stop all |
| `relaylm sandbox -- <cmd>` | Run a program with little of the PC in reach (Windows) |
| `relaylm bench` | Measure time to first token and decode speed of a running server |
| `relaylm telemetry clear` | Delete the log of measured speeds |
| `relaylm info` | Print version, package location, git SHA and platform |
| `relaylm providers add` | Configure an external AI provider |
| `relaylm providers list` | List configured providers |
| `relaylm providers remove` | Remove a provider and its key |
| `relaylm autoconfig` | Detect coding agents and record them in RelayLM's config |
| `relaylm autoconfig revert` | Undo what autoconfig wrote, keeping your later edits |
| `relaylm config show` | Print current configuration |
| `relaylm config path` | Print configuration file path |
| `relaylm config restore` | Restore configuration from a backup |
| `relaylm cloud setup` | Start the local model for the local cloud stack, leaving agents alone |
| `relaylm cloud run --target local\|bedrock\|direct -- <cmd>` | Run a command with its Bedrock calls answered locally, forwarded to AWS, or untouched |
| `relaylm cloud serve` / `relaylm cloud env` | Serve the stack for an IDE test panel, and print its shell variables |
| `relaylm cloud check` | Fail when a RelayLM setting is in a tracked file (pre-commit, CI) |
| `relaylm cloud log` | Summarize logged calls, with optional estimated Bedrock cost |
| `relaylm cloud instructions` | Print, or `--write` to a file, setup steps for a coding agent |

## License

MIT — see [LICENSE](LICENSE) for details.
