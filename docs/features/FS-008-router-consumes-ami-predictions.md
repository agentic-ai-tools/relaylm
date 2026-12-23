---
type: Capability
title: "Router consumes AMI predictions"
description: "Lets the prompt router decide which complexity tiers stay local from the local model's size and its predicted or measured speed, so a large out-of-core model serves the tiers it is fast enough for."
tags: [feature-spec]
x-fs-id: FS-008
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-005", "FS-006", "FS-007"]
x-fs-deprecates: [FS-008.3.4, FS-008.3.5, FS-008.6.4, FS-008.6.5, FS-008.3.8, FS-008.6.8]
x-fs-created: "2026-12-17"
---

# FS-008 Router consumes AMI predictions

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

FS-001 splits prompt tiers between the local model and the cloud by two facts: the model's parameter count and whether it runs on a GPU (`local_tiers(params_b, on_gpu)` in `src/relaylm/router/policy.py`). That rule is wrong for out-of-core inference: a 700B MoE running from NVMe is large and not on a GPU, so FS-001 would keep only the `SIMPLE` tier local, though the model could answer harder prompts well, only slowly. A speed-aware rule needs the predicted or measured speed, which AMI now has. The routing policy in `src/relaylm/router/policy.py` is already router-neutral, with `build_litellm_config` in `src/relaylm/router/litellm.py` the only LiteLLM-specific translation, so the new input fits that split and keeps a later router swap open. Parent: FS-002.

## 2. Scope

### In scope

- A tier rule that takes model size and speed.
- Passing predicted or measured speed into `router_inputs`.
- Refreshing the router after `relaylm fit --start` has a measured speed.
- A setup line showing the speed the routing is based on.

### Out of scope

- Replacing LiteLLM, or writing a second router adapter.
- Changing the LiteLLM complexity scorer, tier names or keyword rule.
- Changing what `relaylm setup` does when it has no AMI prediction (FS-001 behaviour).

## 3. Requirements

- **FS-008.3.1** `speed_tiers(params_b, tok_s)` in `src/relaylm/router/policy.py` returns the tiers served locally: those of `TIERS` that the size allows (`SIMPLE`; plus `MEDIUM` at 14 B parameters or more; plus `COMPLEX` at 30 B or more; `params_b` is the total parameters, device ignored) and whose minimum speed `tok_s` reaches (`SIMPLE` 2, `MEDIUM` 5, `COMPLEX` 5 tokens per second). `SIMPLE` is kept only when `tok_s` is at least 2; below that the result is `[]`.
- **FS-008.3.2** `resolve_local_tiers(config, params_b, on_gpu, tok_s=None)` gives `routing.local_tiers` first (unchanged validation, FS-001.3.2), then `speed_tiers(params_b, tok_s)` when `tok_s` is given, then `local_tiers(params_b, on_gpu)` when it is `None`.
- **FS-008.3.3** `router_inputs(..., predicted_tok_s=None)` passes the value on. When it is `None`, the generated config is identical to the config the code generates without this spec.
- **FS-008.3.4** After `relaylm fit --start` has a healthy engine and a benchmark result (FS-007), it regenerates the router config with the measured decode speed and the model's total parameters, and refreshes the running router the way the provider-add refresh does (FS-001.3.7), validating `routing.local_tiers` before removing the router.
  > Deprecated by [FS-008.3.6](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.3.5** When the router is refreshed from a speed, the setup output prints `Local model: <n> tok/s (<measured or modeled>)` before the `Routing:` line. `relaylm setup` without a prediction prints neither the new line nor changes the `Routing:` line.
  > Deprecated by [FS-008.3.7](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.3.6** After `relaylm fit --start` has a healthy engine and an `ok` benchmark result (FS-007), and the started model is the router's local model (the first entry of `models` in `config.yml`), it regenerates the router config with the measured decode speed and the model's total parameters, and refreshes the running router the way the provider-add refresh does (FS-001.3.7), validating `routing.local_tiers` before removing the router. When the started model is another model, it prints that the router still serves the configured model and leaves the router unchanged.
- **FS-008.3.7** When the router is built from a speed (by `fit --start`, or from a logged or saved speed per FS-008.3.9), the output prints `Local model: <n> tok/s (measured)` before the `Routing:` line. Without a speed, there is no new line and the `Routing:` line is unchanged.
- **FS-008.3.8** `relaylm setup` and `relaylm providers add` pass, as `predicted_tok_s`, the most recent `ok` decode speed in the telemetry log (FS-007.3.1) for the router's local model and this machine's hardware signature; with no such event they pass `None`, so FS-001 behaviour is unchanged.
  > Deprecated by [FS-008.3.9](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.3.9** `relaylm setup` passes, as `predicted_tok_s`, the most recent `ok` decode speed in the telemetry log (FS-007.3.1) for its model, its backend, its policy (`all-gpu` on a GPU, else `ram-resident`) and this machine's hardware signature; events from another backend or policy, and `relaylm bench` events, never match. The speed the router was last built with is saved as `router.local_tok_s`, and `relaylm providers add` passes that value. With no such speed, both pass `None`, so FS-001 behaviour is unchanged.
- **FS-008.3.10** When `fit --start` measures a low-confidence speed and the plan already has a reliable measured one, the router uses the reliable one. With no reliable speed it uses the low-confidence one, shown as `(estimated)`. A start without a speed clears `router.local_tok_s` and `router.local_tok_s_for`. Confidence is defined in FS-007.3.31.

## 4. Design

Files changed:

- `src/relaylm/router/policy.py`: `speed_tiers`, the thresholds as constants beside `STRONG_LOCAL_PARAMS_B`, and the extra argument of `resolve_local_tiers`.
- `src/relaylm/router/litellm.py`: `router_inputs` gains `predicted_tok_s`.
- `src/relaylm/cli/app.py`: the refresh step of `fit --start` and the speed line.
- `docs/config.md` (the automatic table gains the speed rule) and `docs/guide.md`.
- `tests/unit/test_litellm_router.py` gets the new cases.

`speed_tiers` leaves FS-001's `local_tiers` in place for the no-prediction path, so FS-001's requirements still hold. `shortcut: fixed minimum speeds per tier; make them config keys if users disagree.`

## 5. Security and reliability

A wrong speed only moves a tier between local and cloud; it cannot expose a key or open a port. A refresh that fails validation stops before the running router is removed (FS-001.3.10), so a bad `routing.local_tiers` cannot take the router down. With no cloud provider the router sends everything local, whatever the speed (FS-001.3.4).

## 6. Acceptance criteria

- **FS-008.6.1** Verifies FS-008.3.1. `speed_tiers(700, 2.4)` is `["SIMPLE"]`; `speed_tiers(700, 6)` is `["SIMPLE","MEDIUM","COMPLEX"]`; `speed_tiers(8, 40)` is `["SIMPLE"]`; `speed_tiers(14.8, 6)` is `["SIMPLE","MEDIUM"]`; `speed_tiers(70, 1.5)` is `[]`.
- **FS-008.6.2** Verifies FS-008.3.2. With `routing.local_tiers: ["SIMPLE"]` and `tok_s=40`, `resolve_local_tiers` returns `["SIMPLE"]`; without an override and with `tok_s=6` and `params_b=700` it returns three tiers; with `tok_s=None` it returns what `local_tiers` returns.
- **FS-008.6.3** Verifies FS-008.3.3. For a 14.8B model on a GPU with `predicted_tok_s=None`, `yaml.safe_dump(build_litellm_config(...), sort_keys=True)` equals the fixture captured for FS-001.6.8.
- **FS-008.6.4** Verifies FS-008.3.4. With a stubbed benchmark of 6 tok/s for a 700B model, `fit --start` builds the router config with the three-tier split and calls the refresh; with `routing.local_tiers: "SIMPLE"` it exits non-zero without removing the router.
  > Deprecated by [FS-008.6.6](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.6.5** Verifies FS-008.3.5. The refresh output has a `Local model: 6.0 tok/s (measured)` line before `Routing:`; `relaylm setup` output with no prediction has no `Local model:` line.
  > Deprecated by [FS-008.6.7](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.6.6** Verifies FS-008.3.6. With a stubbed benchmark of 6 tok/s for the router's 700B model, `fit --start` builds the router config with the three-tier split and calls the refresh; with `routing.local_tiers: "SIMPLE"` it exits non-zero without removing the router; when the started model is not the router's model, it prints that the router still serves the configured model and does not refresh it.
- **FS-008.6.7** Verifies FS-008.3.7. The refresh output has a `Local model: 6.0 tok/s (measured)` line before `Routing:`; `relaylm setup` output with no logged speed has no `Local model:` line.
- **FS-008.6.8** Verifies FS-008.3.8. With a logged `ok` event of 6 tok/s for the router's model on this hardware, `relaylm setup` and `relaylm providers add` build the router config from that speed; with an event for another model or another hardware signature, or none, the config equals the one built without this spec.
  > Deprecated by [FS-008.6.9](FS-008-router-consumes-ami-predictions.md) on 2026-12-19.
- **FS-008.6.9** Verifies FS-008.3.9. With a logged `ok` event of 6 tok/s for setup's model, backend and policy on this hardware, `relaylm setup` builds the router config from that speed and saves `router.local_tok_s`; an event from another model, backend, policy or hardware signature gives `None`; `relaylm providers add` passes the saved `router.local_tok_s`, or `None` when it is unset.
- **FS-008.6.10** Verifies FS-008.3.10. With 30 tok/s logged from `usage` and 4 tok/s then measured from `stream_events`, `fit --start` builds the router from 30 and `latest_speed` still gives 30; with nothing logged it builds it from 4 and prints `(estimated)`; a start whose speed cannot be measured builds it without a speed and leaves no `router.local_tok_s` or `router.local_tok_s_for` in the config.

## 7. Decomposition and dependencies

None.

## 8. Open questions

None.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-17: created.
- 2026-12-17: approved.
- 2026-12-19: FS-008.3.4 replaced by FS-008.3.6: User decision 2026-12-19: refresh only for the router's own model; routing to another engine (Colibri) is a later spec.
- 2026-12-19: FS-008.3.5 replaced by FS-008.3.7: User decision 2026-12-19: setup and providers add reuse the logged speed.
- 2026-12-19: FS-008.6.4 replaced by FS-008.6.6: Follows the FS-008.3.6 amendment.
- 2026-12-19: FS-008.6.5 replaced by FS-008.6.7: Follows the FS-008.3.7 amendment.
- 2026-12-19: added FS-008.3.8 and FS-008.6.8: User decision 2026-12-19: setup and providers add reuse the logged speed, so a later run does not silently drop the speed-based tiers.
- 2026-12-19: FS-008.3.8 replaced by FS-008.3.9: Review 2026-12-19: a CPU llama.cpp speed must not decide the tiers of a GPU vLLM server.
- 2026-12-19: FS-008.6.8 replaced by FS-008.6.9: Follows the FS-008.3.9 amendment.
- 2026-12-19: implemented.
- 2026-12-20: FS-007.3.21 narrows the speed FS-008.3.9 passes to events of the backend's current version and at most 90 days old.
- 2026-12-20: FS-010.3.5 replaces FS-008.3.6's "only the router's own model" rule: the model `fit --start` started becomes the router's local model; the validation before removal still holds.
- 2026-12-22: FS-008.3.10 and FS-008.6.10 added with FS-007.3.31: a speed counted from stream events replaced a more reliable one, and a start without a speed could inherit the last model's.
