---
type: Capability
title: "AMI model analyzer"
description: "Reads a model's card and files to report whether it is dense or mixture-of-experts, its total and active parameters, expert counts, shared weights, KV cache cost and quantization."
tags: [feature-spec]
x-fs-id: FS-004
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: []
x-fs-deprecates: []
x-fs-created: "2026-12-17"
---

# FS-004 AMI model analyzer

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

`ModelSpec` in `src/relaylm/models/registry.py` holds the numbers RelayLM needs for the models it knows: parameters, hidden size, layers, KV dimension, quantization and size on disk. `heuristic_spec` guesses them from a model name when the model is unknown. None of it says whether a model is a mixture of experts, how many parameters one token touches, or how big the always-used part is. Those three numbers decide whether a model can run out of core, so the planner (FS-005) needs them. Parent: FS-002.

## 2. Scope

### In scope

- A `ModelArchitecture` result built from `config.json`, the safetensors index and GGUF metadata, from the Hugging Face Hub or a local directory.
- Conversion from an existing `ModelSpec`, so registry models work offline.
- Caching of fetched cards.

### Out of scope

- Downloading weights. Only small metadata files are read.
- Architectures with no public config (closed models). They use the heuristic path.
- Vision, audio and diffusion models.

## 3. Requirements

- **FS-004.3.1** `analyze(model, offline=False)` in `src/relaylm/ami/analyzer.py` returns a `ModelArchitecture` with: `is_moe`; `total_params_b`; `active_params_b` (parameters read for one token); `num_experts`, `experts_per_token` and `shared_experts` (all 0 for a dense model); `resident_params_b` (attention, embeddings, dense layers and shared experts, which every token reads); `expert_params_b`; `num_layers`; `hidden_size`; `num_kv_heads`; `head_dim`; `max_context`; `quant` (method and bits per weight); `weights_gb` (size of the files on disk); and `approximate`.
- **FS-004.3.2** `is_moe` is true when `config.json` has an expert-count key (`num_local_experts`, `n_routed_experts` or `num_experts`) greater than 1. The expert count, the experts per token (`num_experts_per_tok`) and the shared-expert count come from the matching keys; a missing key gives 0.
- **FS-004.3.3** For a dense model, `active_params_b` equals `total_params_b`. For a MoE model, `active_params_b` equals `resident_params_b` plus `experts_per_token` times the parameters of one expert times the number of MoE layers, and `expert_params_b` plus `resident_params_b` equals `total_params_b`.
- **FS-004.3.4** Total parameters come from the safetensors index `total_size` divided by the bytes per weight of the declared quantization, and otherwise from a count computed from the config. Quantization comes from `quantization_config` (for example AWQ, GPTQ, FP8) or, for a GGUF file, from its file type; no declared quantization means 16 bits per weight.
- **FS-004.3.5** `ModelArchitecture.kv_bytes_per_token(cache_bits=16)` returns `2 * num_layers * num_kv_heads * head_dim * cache_bits / 8` for grouped-query or multi-head attention. For a config with `kv_lora_rank` (multi-head latent attention) it returns `num_layers * (kv_lora_rank + qk_rope_head_dim) * cache_bits / 8`. A config that uses neither, such as a sliding window, gets the grouped-query formula and `approximate` is true.
- **FS-004.3.6** For a name with no usable `config.json`, `analyze` returns a result built from `heuristic_spec`, with `approximate` true and `is_moe` false, and does not raise. A gated or missing repository raises the error `check_access` in `src/relaylm/models/access.py` gives today.
- **FS-004.3.7** `ModelArchitecture.from_spec(spec)` builds a dense architecture from a `ModelSpec`. For a registry model, `analyze` returns that result without a network call.
- **FS-004.3.8** Fetched cards are cached under the config directory for 7 days. With `offline=True`, or when the network fails, a cached card is used; without one `analyze` raises an error that names the model.
- **FS-004.3.9** `ModelArchitecture.moe_layers` is the number of layers holding routed experts: `num_hidden_layers` minus `first_k_dense_replace` from `config.json`, or `block_count` minus `leading_dense_block_count` from a GGUF header; 0 for a dense model. `expert_read_bytes(slices=3)` returns the bytes of one routed expert in one layer divided by `slices`: `expert_params_b × 1e9 × bits per weight / 8 / (num_experts × moe_layers × slices)`, the size of one read when an engine reads each expert's gate, up and down matrices apart; 0 for a dense model.

## 4. Design

Files changed:

- `src/relaylm/ami/analyzer.py`: `ModelArchitecture`, `analyze`, `from_spec`, a small GGUF header reader.
- `tests/unit/test_ami_analyzer.py`, with `config.json` fixtures for one dense model, one MoE model and one latent-attention MoE model under `tests/unit/fixtures/`.

Reuse: `find` and `heuristic_spec` from `src/relaylm/models/registry.py`, `check_access` from `src/relaylm/models/access.py`, and the Hugging Face client the project already uses for access checks.

## 5. Security and reliability

Only `config.json`, `generation_config.json`, `model.safetensors.index.json` and GGUF headers (the first few MiB, by range request) are fetched; a file over 5 MiB (other than GGUF) is refused. A Hub token is sent only to the Hub. Cache entries are JSON, read with a schema check, never executed. A malformed card yields the heuristic path, not a crash.

## 6. Acceptance criteria

- **FS-004.6.1** Verifies FS-004.3.1, FS-004.3.2. For a dense fixture, `is_moe` is false and the three expert counts are 0. For a MoE fixture with `n_routed_experts: 256`, `num_experts_per_tok: 8`, one shared expert, `is_moe` is true with those counts.
- **FS-004.6.2** Verifies FS-004.3.3. For the dense fixture, `active_params_b == total_params_b`. For the MoE fixture, `active_params_b` is less than `total_params_b / 10`, and `expert_params_b + resident_params_b` equals `total_params_b` within 1%.
- **FS-004.6.3** Verifies FS-004.3.4. A fixture with an index `total_size` of 4e9 bytes and AWQ 4-bit gives about 8B parameters; the same fixture without `quantization_config` gives about 2B.
- **FS-004.6.4** Verifies FS-004.3.5. For a GQA fixture with 32 layers, 8 KV heads and head dim 128, `kv_bytes_per_token()` is 131072; for a fixture with `kv_lora_rank: 512` and `qk_rope_head_dim: 64`, 61 layers, it is `61 * 576 * 2`.
- **FS-004.6.5** Verifies FS-004.3.6. A name with no `config.json` returns `approximate` true without raising; a gated repository raises the `check_access` error.
- **FS-004.6.6** Verifies FS-004.3.7. `analyze("Qwen/Qwen3-14B-AWQ")` for a registry model makes no network call, with the network stubbed to fail.
- **FS-004.6.7** Verifies FS-004.3.8. A second `analyze` within 7 days uses the cache; with the network stubbed to fail and a cached card it succeeds; with neither it raises an error naming the model.
- **FS-004.6.8** Verifies FS-004.3.9. For the MLA MoE fixture, `moe_layers` is its layer count minus its `first_k_dense_replace`, and `expert_read_bytes(1)` is three times `expert_read_bytes(3)` and equals one expert's parameters times its bits over 8; for the dense fixture both are 0.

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
- 2026-12-20: FS-004.3.9 added: the estimator needs the size of one expert read (FS-005.3.16).
