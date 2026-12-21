---
type: Capability
title: "Capability-based router tiers"
description: "Lets relaylm-auto decide which prompt complexity tiers stay local from what the local model can handle (its size and whether it runs on a GPU), so machines with no or a weak GPU send more prompts to the cloud."
tags: [feature-spec]
x-fs-id: FS-001
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: ""
x-fs-depends-on: []
x-fs-deprecates: []
x-fs-created: "2026-12-11"
---

# FS-001 Capability-based router tiers

Original prompt: [FS-001 prompt](prompts/FS-001.md).

## 1. Context

`relaylm setup` starts a LiteLLM complexity router behind the `relaylm-auto` model. `build_litellm_config` in `src/relaylm/router/litellm.py` always sends the `SIMPLE` and `MEDIUM` tiers to the local model, and only `COMPLEX` and `REASONING` to the first cloud provider. That split fits a GPU running a 14B+ model. Setup also runs on machines with no GPU, or a small one: there `select_model` picks a small GGUF model that llama.cpp runs on the CPU (`pick_backend` and `_select_gguf` in `src/relaylm/models/selector.py`). On those machines a `MEDIUM` prompt with an agent's long system prompt can take minutes locally, even though a cloud provider is set up and would answer in seconds.

Setup already knows the facts needed to fix this: the chosen model's `params_b` (from `ModelSpec` in `src/relaylm/models/registry.py`, or `heuristic_spec` for an unknown name) and whether it runs on a GPU. This spec makes the tier split come from those facts. That fits the project's principle that setup is one command and sizes itself, so users never have to tune it.

No design repository exists for relaylm. This spec is the design reference.

## 2. Scope

### In scope

- A capability level computed from the local model's parameter count and device (GPU or CPU).
- Mapping each capability level to the set of complexity tiers served locally. The other tiers go to the first cloud provider.
- An optional `routing.local_tiers` override in `config.yml`.
- Pointing the complex-keyword rule at the lowest tier that goes to the cloud.
- Feeding the device into router config on both paths that build it: `relaylm setup` and the router refresh after a provider is added.
- One setup line that shows the tier split, plus updates to the docs.

### Out of scope

- A measured throughput probe (tokens/s) as the capability signal. Deferred to a later spec.
- Changing the LiteLLM complexity scorer, its tier names, or the default keyword list.
- Choosing which cloud provider serves the cloud tiers. It stays the first one in `fallback.order`.
- The context-window overflow from `local-auto` to the cloud. It is unchanged.
- The planned Rust router. It reads the same `routing.*` policy when it ships.

## 3. Requirements

- **FS-001.3.1** `local_tiers(params_b, on_gpu)` in `src/relaylm/router/policy.py` returns the tiers served locally: `["SIMPLE", "MEDIUM", "COMPLEX"]` when `on_gpu` and `params_b >= 30`, `["SIMPLE", "MEDIUM"]` when `on_gpu` and `14 <= params_b < 30`, and `["SIMPLE"]` in every other case (CPU, or under 14B on a GPU). `REASONING` is never local unless the user overrides it. "On a GPU" means the whole model runs on it: `select_model` already sizes both backends against VRAM when a GPU is present, so a small GPU means a small model and the `["SIMPLE"]` split.
- **FS-001.3.2** When `routing.local_tiers` is set in `config.yml`, it replaces the automatic result. It must be a list whose items are each one of `SIMPLE`, `MEDIUM`, `COMPLEX` or `REASONING`, matched case-insensitively. `[]` sends every tier to the cloud. Any other value raises `ValueError` with a message that names `routing.local_tiers`.
- **FS-001.3.3** When at least one cloud provider has a usable key, `build_litellm_config` routes each tier in the local set to the local target (`local-auto` when a context window is known, otherwise `local`; see `specs/012-context-routing/plan.md`, whose overflow behaviour is unchanged), and every other tier to the first cloud provider.
- **FS-001.3.4** When no cloud provider has a usable key, every tier routes to the local model, whatever the capability level or override.
- **FS-001.3.5** The complex-keyword rule (`keyword_tier_rules`) targets the lowest tier, in the order `SIMPLE`, `MEDIUM`, `COMPLEX`, `REASONING`, that routes to the cloud. If no tier routes to the cloud, the router config has no keyword rule.
- **FS-001.3.6** `complexity_router_default_model` is the target of the `SIMPLE` tier, including when an override leaves `SIMPLE` out and that target is the cloud provider.
- **FS-001.3.7** `on_gpu` is true when the backend is vLLM, or when it is llama.cpp and the hardware profile reports an NVIDIA GPU. Both `relaylm setup` and the router refresh after `relaylm providers add` pass it to `router_inputs`. The refresh gets it from `relaylm.hardware.detect()`, because it has no hardware profile of its own.
- **FS-001.3.8** Whenever `_start_router` succeeds (new or reused container) and at least one cloud provider has a usable key, it prints one line `Routing: <local tiers> local; <cloud tiers> -> <first provider>`, built from the tier map in the generated LiteLLM config, with tiers in `TIERS` order and an empty half (with its `; `) left out. Example: `Routing: SIMPLE local; MEDIUM, COMPLEX, REASONING -> anthropic`. With no provider that has a usable key (as in FS-001.3.4) it prints nothing.
- **FS-001.3.9** On a GPU with a model of 14B or more, but under 30B, and with no override, the generated router config equals the config the current code generates, so these users' router containers keep their config signature and are not recreated.
- **FS-001.3.10** An invalid `routing.local_tiers` stops `relaylm setup` before it starts or changes any container, and stops the provider-add refresh before it removes the running router.

## 4. Design

Files changed:

- `src/relaylm/router/policy.py`: add `TIERS = ("SIMPLE", "MEDIUM", "COMPLEX", "REASONING")`, the thresholds `STRONG_LOCAL_PARAMS_B = 14.0` and `LARGE_LOCAL_PARAMS_B = 30.0`, `local_tiers(params_b, on_gpu)`, and `resolve_local_tiers(config, params_b, on_gpu)`, which applies the override and validates it like `complex_keywords` does.
- `src/relaylm/router/litellm.py`: `build_litellm_config` takes `local_tiers: list[str]` in place of its fixed `SIMPLE`/`MEDIUM` mapping. `router_inputs` takes `on_gpu: bool`, gets `params_b` from `resolve_specs([local_model])` (which falls back to `heuristic_spec`), and calls `resolve_local_tiers`. `routing_line(litellm_config)` builds the FS-001.3.8 line from the `relaylm-auto` entry's `complexity_router_config.tiers`, so `router_inputs` keeps its `(cfg, env)` return type.
- `src/relaylm/cli/app.py`: `_start_router` takes `on_gpu` and prints the routing line. Setup calls `resolve_local_tiers(load_config(), 0, False)` once, before starting any container, and the provider-add refresh does the same before `.remove()`, purely to validate the override early. The setup call site computes `on_gpu` from `backend` and `hardware`. The provider-add refresh calls `detect()`. The native (systemd) team path passes `on_gpu=True`, because it always runs vLLM.
- `tests/unit/test_litellm_router.py`: tests for the acceptance criteria below.
- `docs/config.md`: a `routing.local_tiers` row and the automatic table.
- `docs/guide.md`: the prompt-routing section describes the capability levels.
- `docs/setup-claude-code.md`, `docs/setup-opencode.md`: the troubleshooting row "Complex prompt stays local" mentions `routing.local_tiers`.

Data flow: setup picks the backend and model -> `on_gpu`, `params_b` -> `resolve_local_tiers` -> `build_litellm_config` tier map -> `litellm.yml` -> the config signature decides whether the container is reused.

Config, new optional key:

```yaml
routing:
  local_tiers: [SIMPLE]   # unset = automatic from model size and device
```

The thresholds fall between registry sizes, so every registry model lands in exactly one level. The 14B line keeps today's `SIMPLE` + `MEDIUM` split for the 14.8B models, which that split was tuned on. The 30B line gives `COMPLEX` only to the 32.8B models. They are module constants, not config, and can be tuned again once real routing data is available.

## 5. Security and reliability

- No new secrets or network calls. The routing line printed at setup shows provider names only, never keys.
- More traffic goes to the cloud on weak machines, which costs money. That is the intent, and the routing line makes it visible. Users can pin `routing.local_tiers` to keep prompts local.
- A bad `routing.local_tiers` value fails with a clear `ValueError` before any container changes (FS-001.3.10).
- Behaviour change: GPU users with a model under 14B (for example the 4B or 8B on 8 GB cards) now send `MEDIUM` to the cloud when a provider is set up. That is the point of this spec. They can pin `routing.local_tiers: [SIMPLE, MEDIUM]` to keep the old split.
- If `nvidia-smi` is missing or fails during a provider refresh, `detect()` reports no GPU. The router then falls back to the cautious `["SIMPLE"]` split, which costs more but never makes prompts slower.

## 6. Acceptance criteria

- **FS-001.6.1** Verifies FS-001.3.1. `local_tiers(32.8, True)` returns `["SIMPLE","MEDIUM","COMPLEX"]`, `local_tiers(14.8, True)` returns `["SIMPLE","MEDIUM"]`, `local_tiers(8.2, True)` and `local_tiers(32.8, False)` each return `["SIMPLE"]`, and no result contains `REASONING`.
- **FS-001.6.2** Verifies FS-001.3.2. `resolve_local_tiers` with `routing.local_tiers: ["simple", "Reasoning"]` returns `["SIMPLE","REASONING"]` whatever the size and device, with `[]` returns `[]`, and with `["FAST"]` or `"SIMPLE"` raises `ValueError` matching `routing.local_tiers`.
- **FS-001.6.3** Verifies FS-001.3.3, FS-001.3.6. With one cloud provider, a known context window and `local_tiers=["SIMPLE"]`, the `relaylm-auto` tiers are `SIMPLE: local-auto` and `MEDIUM`, `COMPLEX`, `REASONING` mapped to the provider. `complexity_router_default_model` is `local-auto`.
- **FS-001.6.9** Verifies FS-001.3.6. With one cloud provider and `local_tiers=["COMPLEX"]`, `complexity_router_default_model` is the provider's name.
- **FS-001.6.4** Verifies FS-001.3.4. With no usable provider and `local_tiers=[]`, every tier maps to `local` and there is no `keyword_tier_rules`.
- **FS-001.6.5** Verifies FS-001.3.5. With one cloud provider and keywords, `local_tiers=["SIMPLE"]` gives a keyword rule with tier `MEDIUM`, `["SIMPLE","MEDIUM","COMPLEX"]` gives tier `REASONING`, and all four tiers local gives no keyword rule.
- **FS-001.6.6** Verifies FS-001.3.7. `router_inputs` called with `on_gpu=False` for `Qwen/Qwen3-14B-AWQ` produces the `["SIMPLE"]` split. The provider-add refresh, with `detect()` patched to return a profile without a GPU, passes `on_gpu=False` to `router_inputs`.
- **FS-001.6.7** Verifies FS-001.3.8. `_start_router` with one provider, `anthropic`, and the `["SIMPLE"]` split prints `Routing: SIMPLE local; MEDIUM, COMPLEX, REASONING -> anthropic`. It prints the same line when the container is reused. With `local_tiers=[]` it prints `Routing: SIMPLE, MEDIUM, COMPLEX, REASONING -> anthropic`, and with no provider it prints no `Routing:` line.
- **FS-001.6.8** Verifies FS-001.3.9. For a 14.8B model on a GPU with no override, `yaml.safe_dump(build_litellm_config(...), sort_keys=True)` is byte-identical to a fixture captured from the code before this change.
- **FS-001.6.10** Verifies FS-001.3.10. With `routing.local_tiers: "SIMPLE"`, `relaylm setup` exits non-zero without calling `run_container`, and the provider-add refresh exits non-zero without calling `LiteLLMManager.remove`.

## 7. Decomposition and dependencies

None.

## 8. Open questions

None.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-11: created.
- 2026-12-11: implemented.
- 2026-12-11: FS-001.3.7 names the `providers` command group; FS-001.3.8 requires a usable key, matching FS-001.3.4.
- 2026-12-20: the FS-001.6.8 fixture gains `router_settings.fallbacks` (`local-auto` to the cloud on any error), added by FS-010.3.9; the rest of the fixture is unchanged.
