# Contributing to RelayLM

Thank you for your interest in contributing to RelayLM! This guide will help you get started.

## Development Setup

1. **Clone the repository**:

   ```bash
   git clone https://github.com/agentic-ai-tools/relaylm.git
   cd relaylm
   ```

2. **Create a virtual environment**:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install in development mode**:

   ```bash
   pip install -e ".[dev]"
   ```

4. **Verify the setup**:

   ```bash
   relaylm --help
   ```

### Developing on Windows

The `uv`, `pytest`, `ruff` and `mypy` commands below work in PowerShell and in Git
Bash. Install Git for Windows. Tests that need POSIX are skipped, and the sandbox's
container tests run only on a Windows that has MXC, so say in the pull request
whether they ran.

### Developing on Windows (WSL2)

Use a WSL2 Ubuntu (or compatible) distro. Clone the repo into the Linux
filesystem (`~/code/relaylm`) — not under `/mnt/c/...` — to avoid slow
cross-filesystem I/O. From there the `uv`, `pytest`, `ruff`, and `mypy`
commands below work exactly as on Linux. See
[Running on Windows (WSL2)](docs/guide.md#windows-wsl2) for prerequisite
setup.

If you use the same checkout from both WSL and Windows (for example a clone
under `/mnt/c/...`), give WSL its own virtualenv. Otherwise each side's
`uv run` tries to rebuild the other's `.venv`, and Windows fails with
`failed to remove file ...\.venv\lib64: Access is denied`. Add this to your
WSL `~/.bashrc`:

```bash
export UV_PROJECT_ENVIRONMENT=.venv-linux
```

WSL then uses `.venv-linux` and Windows keeps `.venv`. If you already hit
the error, remove the broken venv from WSL with `rm -rf .venv`, or from
Windows with `cmd /c rmdir .venv\lib64`.

### Tools for running RelayLM itself

The unit tests need none of these. To try a change for real, install what
the code you changed uses:

| Tool | Needed for | Check |
|------|-----------|-------|
| Podman or Docker | `relaylm setup`, the router, the e2e tests | `podman info` or `docker info` |
| NVIDIA driver (and, in WSL2, the Windows CUDA on WSL driver) | vLLM, GPU llama.cpp, GPU numbers in `fit` | `nvidia-smi` |
| Colibrì 2.4.0 or newer, Python 3.10+, `make` and `gcc` | `fit` plans on Colibrì, `fit --start` on it, `relaylm stop colibri` | `~/colibri/c/coli --version` |
| OpenCode | the e2e routing tests | `opencode --version` |
| A cloud provider key | tiers that go to the cloud | `relaylm providers list` |

### Colibrì

[Colibrì](https://github.com/JustVugg/colibri) is the out-of-core engine
behind `relaylm fit`'s disk-streaming plans. On native Windows `relaylm setup`
installs it. On Linux or in WSL2, install it yourself:

Colibrì needs Python 3.10 or newer, because `coli` runs the first `python3`
on `PATH` and many distros ship an older one, and a C compiler, because
RelayLM builds Colibrì's engine. Install a current Python with
[uv](https://docs.astral.sh/uv/) and make it that `python3` with a virtual
environment, instead of changing the system Python:

```bash
sudo apt install build-essential   # make, gcc and OpenMP
uv python install 3.14
uv venv --python 3.14 ~/.venvs/colibri
source ~/.venvs/colibri/bin/activate
python3 --version                  # 3.14
```

Then clone Colibrì from the same shell:

```bash
git clone https://github.com/JustVugg/colibri ~/colibri
~/colibri/c/coli --version         # 2.4.0 or newer
```

Don't run `./start-here.sh`: it runs `coli setup`, which asks you to pick a
model, downloads it and serves it on port 8000, and RelayLM is the one that
picks the model. The first `relaylm fit --start` of a model family runs
`coli build --model <folder>` (a CPU build, a few minutes; output in
`~/.config/relaylm/colibri.log`). Before your first try, check the build on
its own with `~/colibri/c/coli build` (the GLM engine).

RelayLM runs `coli` directly, so activate the venv in every shell where you
run `relaylm fit` or `relaylm fit --start`.

RelayLM finds `coli` at `ami.colibri.path` in `config.yml`, then on `PATH`,
then at `~/colibri/c/coli`. It also needs a model already on disk, on a
local NVMe or SSD drive (not a network drive or `/mnt/c` in WSL2), for
preferably a GGUF, for example
`hf download unsloth/Qwen3-30B-A3B-GGUF --include "*Q4_K_M*"`: Colibrì's
engine refuses most Qwen3 models as Hugging Face publishes them, and
`relaylm fit` says so. If you ran `coli setup` anyway, it
serves on port 8000, RelayLM's model server port: run `coli stop --port 8000`
before `relaylm setup`.

Check that RelayLM sees it:

```bash
relaylm fit "unsloth/Qwen3-30B-A3B-GGUF Q4_K_M"   # a colibri row, or why not
```

The unit tests never run the real `coli`: `tests/unit/test_ami_colibri.py`
puts a fake `coli` script on `PATH`. `tests/unit/test_colibri_installer.py` runs
`relaylm setup` against made-up release archives; it needs no internet and no GPU,
and on Windows it starts real programs. The Windows end-to-end job in CI installs
the real release and checks it with `tests/e2e/check_colibri_install.py`. See
[Colibrì](docs/guide.md#colibrì) in the user guide for how RelayLM runs it.

## Running Tests

```bash
# Run the full test suite
pytest

# Run with coverage
pytest --cov=relaylm

# Run specific test file
pytest tests/unit/test_model_selector.py

# End-to-end routing through a real router container (needs Docker and OpenCode)
RELAYLM_E2E=1 pytest tests/e2e
```

Tests never touch your real `~/.config/relaylm` or keychain:
`tests/conftest.py` gives them a temporary home folder.

## Linting and Type Checking

```bash
# Lint check
ruff check src/ tests/

# Auto-fix lint issues
ruff check --fix src/ tests/

# Format check
ruff format --check src/ tests/

# Auto-format
ruff format src/ tests/

# Type check
mypy src/
```

## Verifying a Change

### The CI gates

Run what CI runs before you push:

```bash
ruff check src/ tests/ && ruff format --check src/ tests/   # Gate: Lint
mypy src/                                                   # type check
pytest                                                      # Gate: Tests
uvx semgrep --config=.semgrep/semgrep.yml src/              # Gate: Security
pip install pymarkdownlnt codespell                         # Gate: Docs
pymarkdownlnt --config .pymarkdownlnt.yml scan README.md docs/ CONTRIBUTING.md CODE_OF_CONDUCT.md
codespell --skip=".git,.venv,specs,__pycache__,docs/features/prompts" README.md docs/ CONTRIBUTING.md CODE_OF_CONDUCT.md
python scripts/check_docs_sync.py README.md docs/guide.md docs/config.md
```

`check_docs_sync.py` fails when the docs name a command or flag that
`relaylm --help` doesn't have; run it on Linux or in WSL2. On Windows, also
run `pytest` in WSL2: CI runs the suite there too, and the POSIX-only tests
are skipped on native Windows.

### By hand

Tests replace containers, GPUs and Colibrì with stubs. For a change to how
RelayLM starts or routes a model, also try it on a machine that has them:

| You changed | Check by hand |
|-------------|---------------|
| Setup, model sizing, containers | `relaylm setup --yes` picks the model you expect and prints the router URL; `relaylm bench` measures it |
| Router config or tiers | The `curl` checks in [the OpenCode guide](docs/setup-opencode.md#4-check-the-router-routes-correctly) send simple prompts to `local` and complex ones to the cloud |
| `fit` estimates | `relaylm fit --json` on your machine; compare with `relaylm fit --start`'s measured speed |
| Colibrì, `fit --start`, `stop` | `relaylm fit <a Colibrì model> --start` prints a URL; a chat request to the router with model `local` is answered by Colibrì (its `x-litellm-model-api-base` header is on port 8001); `relaylm stop colibri` stops it and the router goes back to setup's model |
| Agent autoconfig | `relaylm autoconfig --dry-run`, then `relaylm autoconfig revert` leaves your files as they were |

Back up `~/.config/relaylm` first if you depend on it: these commands
change it, and `fit --start` and `stop` rebuild your running router.

Feature specs in [docs/features](docs/features/index.md) list each
feature's acceptance criteria; a test names the criterion it covers in a
comment, such as `# FS-010.6.5`. A change to a feature updates its spec,
and adds a line to the spec's changelog.

## Adding a Model to the Registry

The curated model catalog at `src/relaylm/models/registry.py` drives
auto-sizing — RelayLM uses each entry's architectural numbers to compute
the right vLLM memory flags for the user's hardware.

To add a new model:

1. **Find the upstream `config.json`** on the model's Hugging Face page
   (e.g.
   [Qwen3-1.7B/config.json](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)).
2. **Read these fields**:
   - `hidden_size` → `hidden_size`
   - `num_hidden_layers` → `num_layers`
   - Parameter count → `params_b` (usually in the model name; check the
     model card if uncertain).
   - Default dtype → `dtype` (`fp16` for most chat models; `bf16` for
     some Llama/Qwen variants).
   - For a GGUF build: the sizes, SHA-256 and commit of its Q4_K_M, Q5_K_M,
     Q6_K and Q8_0 files → `gguf_files` and `gguf_commit`, from
     `https://huggingface.co/api/models/<repo>/tree/main`.
3. **Append a `ModelSpec(...)`** to the `REGISTRY` tuple. Ordering
   doesn't matter for correctness, but keep entries grouped by family
   for readability.
4. **Add a smoke test** in `tests/unit/test_model_registry.py` (the
   `TestRegistryEntries` class already validates that every entry has
   realistic numbers — a new entry will be covered automatically).
5. **Run `pytest tests/unit/test_model_registry.py -v`** to confirm.

The heuristic fallback (`heuristic_spec`) handles unknown models for
users, but adding an entry to the registry gives accurate sizing — well
worth it for any model you expect users to run regularly.

## Coding Standards

- **PEP 8**: Follow Python's style guide
- **Type hints**: Required for all public APIs
- **TDD**: Test-First Development
  - Tests MUST be written before implementation code
  - Tests MUST fail initially (Red phase)
  - Tests MUST pass after implementation (Green phase)
- **Dependencies**: Declare explicitly in `pyproject.toml` with version constraints

## Pull Request Process

1. Create a feature branch from `main`:

   ```bash
   git checkout -b my-feature-branch
   ```

2. Make your changes with granular, atomic commits

3. Run the CI gates before submitting (see
   [Verifying a Change](#verifying-a-change)).

4. Push your branch and open a pull request

5. In your PR description, include:
   - What the change does
   - Why it's needed
   - Test evidence (output showing Red before implementation, Green after for TDD)

6. Your PR will be reviewed by maintainers. Address any feedback and update as needed.

Give your PR a title that describes the change for users: merged PR titles
become the release notes.

## Releasing

1. On a `release/vX.Y.Z` branch, set `version` in `pyproject.toml` and merge
   it into `main` through a PR.
2. Run the **Release** workflow on `main` (Actions → Release → Run workflow).
   It runs the gates, publishes to PyPI, then tags `vX.Y.Z` and creates the
   GitHub Release. Its notes list the PRs merged since the previous release.
3. Before running it, fix any vague titles among those PRs: the notes use them
   as they are.

## Questions?

Open an issue on GitHub or reach out to the maintainers.
