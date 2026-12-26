---
type: Capability
title: "Router reaches every endpoint RelayLM starts"
description: "Registers each model server RelayLM starts (setup's container, or a fit --start engine such as Colibrì) as an inference endpoint, so the prompt router reaches it, drops it when it dies, and forgets it when it is stopped."
tags: [feature-spec]
x-fs-id: FS-010
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-006", "FS-007", "FS-008"]
x-fs-deprecates: []
x-fs-created: "2026-12-20"
---

# FS-010 Router reaches every endpoint RelayLM starts

Original prompt: [FS-002 prompt](prompts/FS-002.md). Follows the review finding of 2026-12-20 ("Colibrì is not registered with the router").

## 1. Context

`relaylm fit --start` can start a model on Colibrì, a host process on port 8001, but the prompt router never reaches it. A review of 2026-12-20 confirmed this and found more blockers behind it:

- Only `ContainerBackend` sets `served_model`, so `_route_by_speed` in `src/relaylm/cli/app.py` always takes its "router still serves X" branch for Colibrì. FS-008.3.6 made that deliberate and postponed routing to another engine to this spec.
- `build_litellm_config` routes one model, `config.models[0]`, at `http://relaylm-vllm:8000/v1`. That is a container-network alias. The router container cannot reach a host process bound to `127.0.0.1`.
- `router_inputs` reads the context window from the vLLM container's arguments (`running_context`), and guesses parameters by name (`resolve_specs`). Both are wrong for a Colibrì model.
- Nothing records a running endpoint once the command exits, stops it from RelayLM, or notices that it died.

As a result, FS-002.6.2 (a chat through the router answered by Colibrì) is unmet. Parent: FS-002.

## 2. Scope

### In scope

- A router-neutral record of a running model server (`InferenceEndpoint`) and a registry of them.
- Backends that describe what they serve after `start`.
- A router config built from the registry: the most recently started endpoint is the local model, and the others stay reachable by name.
- A Colibrì bind address that the router container can reach and that is not on a LAN interface.
- Health checks at each router rebuild, reuse after a RelayLM restart, and a `relaylm stop` command.

### Out of scope

- More than one Colibrì server at a time: the port is fixed at 8001, and there is one pid file.
- A RelayLM daemon or background health monitor. Health is checked when a command runs; between commands, LiteLLM handles failures.
- Replacing LiteLLM.
- Stopping the server `relaylm setup` runs. Setup manages that server.

## 3. Requirements

- **FS-010.3.1** `InferenceEndpoint`, a frozen dataclass in `src/relaylm/ami/endpoints.py`, describes a running server. Its fields:
  - `backend`: the backend name.
  - `model`: the name RelayLM knows the model by.
  - `model_id`: the first id the server lists at `GET /v1/models`.
  - `host_url`: the OpenAI URL as this machine reaches it.
  - `router_url`: the OpenAI URL as the router reaches it, or `None` when it cannot.
  - `context`: the context window in tokens, or `None`.
  - `params_b`: total parameters in billions, or `None`.
  - `started_at`: a Unix time.
  - `pid`: a host process id, or `None`.
  - `container_id`: a container that `fit --start` created, or `None`.
  - `runtime`: the program running that container (`podman` or `docker`), or `None`.

  The module imports no backend and no router.
- **FS-010.3.2** The registry is `endpoints.json` in the config directory, a JSON list of endpoints holding at most one per `host_url`. `register` replaces the record with the same `host_url`. `unregister` removes records. Every write goes to a temporary file in the same folder and is then renamed over the old file. An unreadable or malformed file reads as an empty registry.
- **FS-010.3.3** After a successful `start`, `served()` returns that backend's `InferenceEndpoint`. Before `start` and after `stop`, it returns `None`. When the router cannot reach the server (FS-010.3.4), its `router_url` is `None`. It replaces the `served_model` attribute.
  - `model_id` is read from `/v1/models`; if that read fails, it falls back to `model`.
  - `ContainerBackend`: `router_url` is `http://relaylm-vllm:8000/v1`, and `container_id` is set only for a container it created.
  - `ColibriBackend`: `pid` is the process it started, and `context` and `params_b` come from the plan and the analyzed model.
- **FS-010.3.4** Colibrì's bind address (on native Windows: [FS-011.3.32](FS-011-native-windows-support.md)):
  - When the router is a container (`router.type: litellm` and `install` is not `native`), `coli serve` binds the gateway address of the `relaylm` container network, and `router_url` uses that address. The address is used only when `<runtime> network inspect` reports it and this host can bind a socket to it. A LAN address is never used.
  - With a native router, it binds `127.0.0.1`, and `router_url` equals `host_url`.
  - With no router, it binds `127.0.0.1`, and `router_url` is `None`: a router set up later runs in a container, which cannot reach that address.
  - When the container router has no usable gateway, Colibrì still starts on `127.0.0.1`, as before this spec. Its `router_url` is `None`, `unroutable` holds the reason, and `fit --start` prints `The router cannot reach it: <reason>.`
- **FS-010.3.5** After `relaylm fit --start` keeps a server running (FS-007), its endpoint is registered, whatever the router, and before anything else that can fail, so that `relaylm stop` finds it. When the router is LiteLLM and `router_url` is set:
  - Container router: the router is rebuilt with the measured speed, the way FS-008.3.6 refreshes it, and `routing.local_tiers` is validated before the running router is removed.
  - Native router: it prints the `sudo relaylm setup --team --native --yes` advice instead.

  This replaces FS-008.3.6's rule that only the router's own model is refreshed. A start that fails or is too slow registers nothing.
- **FS-010.3.6** `relaylm setup` registers the endpoint of the server it runs before it builds the router, with `container_id` set to `None`. For a native install, `router_url` is `http://127.0.0.1:<port>/v1`.
- **FS-010.3.7** Each router build (by setup, `providers add`, `fit --start` or `stop`) takes the live endpoints. The output names each dropped record as `Dropped <model> on <backend>: it no longer answers.` On native Windows: [FS-011.3.24](FS-011-native-windows-support.md).
  - A stored record is live when its `host_url` answers `/v1/models` with its `model_id`, and, when it has a `pid`, that process is still `coli serve` (FS-006.3.6).
  - Records that are not live are removed from the registry.
  - A live record with no `router_url` stays registered and is left out of the router config.
  - The record being registered by this command counts as live without a check, since the native server may not be up yet.
  - When the registry holds no record for setup's server (an install from before this spec), setup's model from `config.models[0]` is used, as before, with `started_at` 0.
- **FS-010.3.8** The router config built from the live endpoints:
  - The endpoint with the latest `started_at` is the primary. `local`, and `local-auto` where it exists, point at it as `hosted_vllm/<model_id>` at its `router_url`.
  - The primary's `context` and `params_b` replace `running_context` and `resolve_specs`. `resolve_specs(model)` is used only when `params_b` is `None`.
  - Every other endpoint gets an entry named by its `model`, unless a reserved name or a cloud provider already uses that name.
  - `cloud_models` lists only cloud provider entries.
  - With an endpoint list of one record from setup, the generated config equals the one generated before this spec, apart from the fallbacks of FS-010.3.9.
- **FS-010.3.9** When `local-auto` exists (a known context and a cloud provider), `router_settings.fallbacks` sends it to the cloud providers on any error, as well as on a too-long context, so `relaylm-auto` survives a dead local server. `local` has no fallback and never leaves the machine.
- **FS-010.3.10** `relaylm stop [BACKEND]` handles the registered endpoints of `BACKEND`, or all of them with no argument; an unknown `BACKEND` is an error (exit 2):
  - A Colibrì endpoint is stopped through `ColibriBackend.stop` (only the pid in `colibri.pid` whose command line is `coli serve`).
  - An endpoint with a `container_id` has that container stopped and removed.
  - Setup's endpoint (no `container_id`) is left running, and the output says so.

  The container is stopped with the record's `runtime`; a record without one uses `container_runtime` from the config, then `docker`. When a server cannot be stopped, the output says why, its record stays, and the command exits 1 after handling the others.

  Stopped endpoints are unregistered. When the router used one of them, a container router is then rebuilt; a native router gets the setup advice. With nothing registered, the command prints `Nothing that relaylm fit --start started is running.` and exits 0.
- **FS-010.3.11** A measured speed (FS-008.3.9) belongs to the endpoint it was measured on. The router saves `router.local_tok_s_for`, that endpoint's `host_url`, with `router.local_tok_s`. A rebuild with no newly started endpoint (`providers add`, `stop`, a rebuild that drops a dead endpoint) reuses the saved speed only when the primary is that endpoint, or, when `local_tok_s_for` is unset (a config from before this spec), when the primary is setup's; otherwise it passes `None`.
- **FS-010.3.12** A router build by `providers add`, `fit --start` or `stop` updates the coding agents' config only when the config has an `agents` section: `relaylm cloud setup` (FR-001) and a team server set up none.

## 4. Design

Files changed:

- `src/relaylm/ami/endpoints.py` (new): `InferenceEndpoint`, `load`, `register`, `unregister`, `live`, `primary`, and `served_id(url)`. It sits outside `ami/backends` so the router can import it without importing a backend.
- `src/relaylm/ami/backends/base.py`: `served()` on the protocol. `cloud.py` returns `None`.
- `src/relaylm/ami/backends/vllm.py` and `colibri.py`: `served()`. In `colibri.py`, also `bind_host(config)` and `is_ours(pid)`.
- `src/relaylm/container/runtime.py`: `network_gateway(runtime, name)`.
- `src/relaylm/router/litellm.py`: `router_inputs` gains `params_b` and `others`, and keeps its other arguments, so the primary endpoint's fields fill them. `build_litellm_config` gains `others` and the fallbacks. `cloud_models` recognises local entries by their `hosted_vllm/` model.
- `src/relaylm/cli/app.py`: `_router_endpoints`, `_router_args`, `_setup_endpoint`, the register step of `fit --start` (`_route_started`, which replaces `_route_by_speed`), and `relaylm stop`.
- Docs: `docs/guide.md` (Colibrì through the router, `relaylm stop`), FS-008 (FS-008.3.6 superseded in part), FS-002.6.2.

Flow:

1. The backend runs `start`, then the readiness check (`health`, then `served_id`).
2. `served()` returns the endpoint.
3. `endpoints.register` stores it.
4. `_router_endpoints` keeps the live records, plus setup's fallback.
5. `router_inputs` builds the config.
6. `LiteLLMManager.reconcile` applies it.

The router reads only `InferenceEndpoint` values, never a backend.

## 5. Security and reliability

- Colibrì has no authentication. On a container router it binds only the gateway of RelayLM's own container network: a bridge address on this host, not a LAN interface. The address is checked by binding a socket to it before use. Any container on that network, and any local process, can reach it. [docs/threat-model.md](../threat-model.md) records that (I-1, D-1, AI-2).
- The registry holds no secrets. A forged record could point the router at another URL on this machine; the file sits in the user's config directory with the user's permissions, like `config.yml`.
- A dead endpoint is dropped at the next build, and `relaylm-auto` falls back to the cloud between builds. `local` returns an error instead of sending a prompt off the machine.
- Rollback: revert the change. `endpoints.json` is ignored by older versions. `relaylm setup` then rebuilds the router from `models[0]`.

## 6. Acceptance criteria

- **FS-010.6.1** Verifies FS-010.3.3, FS-010.3.5, FS-010.3.8. With a fake Colibrì at 6 tok/s and a container router, `fit --start` registers a Colibrì endpoint. The router config's `local` points at its `router_url` with `hosted_vllm/<model_id>`, and its context and parameters choose the tiers.
- **FS-010.6.2** Verifies FS-010.3.5. When Colibrì fails to start or is too slow, nothing is registered and the router is not rebuilt. With no router, with a router that cannot reach the server, and with a bad `routing.*` setting, the running server is registered.
- **FS-010.6.3** Verifies FS-010.3.7, FS-010.3.9. A registered endpoint that no longer answers is removed at the next build and named in the output. `local-auto` has a cloud fallback; `local` has none.
- **FS-010.6.4** Verifies FS-010.3.8. A vLLM endpoint on 8000 and a Colibrì endpoint on 8001 serving different models both appear. `local` points at the most recently started one, and the other is reachable by its model name. `cloud_models` lists only the cloud provider.
- **FS-010.6.5** Verifies FS-010.3.10. `relaylm stop colibri` stops Colibrì, unregisters it and rebuilds the router without it. Setup's endpoint is left running and stays registered. A container that cannot be removed stays registered and the command exits 1. An unknown backend name exits 2.
- **FS-010.6.6** Verifies FS-010.3.7. With a record whose pid is still `coli serve` and that answers with its model id, a later build keeps it and starts no process. When the pid belongs to another program, the record is dropped.
- **FS-010.6.7** Verifies FS-010.3.4. With a container router and a gateway this host can bind, `colibri_args` binds the gateway and `router_url` uses it. With no gateway, it binds `127.0.0.1` and `fit --start` says the router cannot reach it.
- **FS-010.6.8** Verifies FS-010.3.2, FS-010.3.8. Registering the same `host_url` twice keeps one record. A malformed file reads as empty. With only setup's endpoint, the config equals the FS-001.6.8 fixture.
- **FS-010.6.9** Verifies FS-002.6.2. A manual check on WSL2 with Colibrì installed: after `relaylm setup` and `relaylm fit <colibri model> --start`, a chat request to the router's OpenAI URL with model `local` is answered by Colibrì.
- **FS-010.6.10** Verifies FS-010.3.11. After `fit --start` measured Colibrì, the config saves Colibrì's `host_url` with its speed. Once Colibrì is stopped or has died, the rebuilt router routes setup's model with no speed; setup's own speed, saved with its URL or with no URL, is still reused.
- **FS-010.6.11** Verifies FS-010.3.12. A rebuild runs autoconfig with an `agents` section, and not without one.

## 7. Decomposition and dependencies

None.

## 8. Open questions

None. User decisions of 2026-12-20:

- Colibrì binds the container bridge's gateway.
- The most recently started endpoint is primary.
- A new `relaylm stop [backend]` command.
- A new spec rather than amending FS-006 or FS-008.

## 9. Deprecations

None. FS-008.3.6's "only the router's own model" rule is replaced in behaviour by FS-010.3.5; FS-008.3.6's validation-before-removal still holds.

## 10. Changelog

- 2026-12-20: created and approved (decisions above).
- 2026-12-20: implemented. FS-010.6.9 (manual, on WSL2 with Colibrì) is not yet run.
- 2026-12-21: added FS-010.3.11 and FS-010.6.10. `stop`, or a rebuild that dropped a dead endpoint, had routed setup's model with the gone server's measured speed.
- 2026-12-23: every kept server is registered, `router_url` can be `None`, and records hold their `runtime` (FS-010.3.1, 3.3 to 3.5, 3.7, 3.10). `stop` had missed servers the router did not use, and had reported a failed stop as done.
- 2026-12-24: FS-010.3.12 added after an audit: after `cloud setup`, `providers add` changed OpenCode's default model.
- 2026-12-24: `stop` refuses an unknown backend name (FS-010.3.10); a typo had read as "nothing is running".
