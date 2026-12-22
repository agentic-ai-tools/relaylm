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
x-fs-deprecates: [FS-004.3.4]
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
  > Deprecated by [FS-004.3.10](FS-004-ami-model-analyzer.md) on 2026-12-20.
- **FS-004.3.5** `ModelArchitecture.kv_bytes_per_token(cache_bits=16)` returns `2 * num_layers * num_kv_heads * head_dim * cache_bits / 8` for grouped-query or multi-head attention. For a config with `kv_lora_rank` (multi-head latent attention) it returns `num_layers * (kv_lora_rank + qk_rope_head_dim) * cache_bits / 8`. A config that uses neither, such as a sliding window, gets the grouped-query formula and `approximate` is true.
- **FS-004.3.6** For a name with no usable `config.json`, `analyze` returns a result built from `heuristic_spec`, with `approximate` true and `is_moe` false, and does not raise. A gated or missing repository raises the error `check_access` in `src/relaylm/models/access.py` gives today.
- **FS-004.3.7** `ModelArchitecture.from_spec(spec)` builds a dense architecture from a `ModelSpec`. For a registry model, `analyze` returns that result without a network call.
- **FS-004.3.8** Fetched cards are cached under the config directory for 7 days. With `offline=True`, or when the network fails, a cached card is used; without one `analyze` raises an error that names the model.
- **FS-004.3.9** `ModelArchitecture.moe_layers` is the number of layers holding routed experts: `num_hidden_layers` minus `first_k_dense_replace` from `config.json`, or `block_count` minus `leading_dense_block_count` from a GGUF header; 0 for a dense model. `expert_read_bytes(slices=3)` returns the bytes of one routed expert in one layer divided by `slices`: `expert_params_b × 1e9 × bits per weight / 8 / (num_experts × moe_layers × slices)`, the size of one read when an engine reads each expert's gate, up and down matrices apart; 0 for a dense model.
- **FS-004.3.10** `ModelArchitecture.bits_source` says where `quant`'s bits per weight come from: `exact` (declared: a known `torch_dtype`, AWQ or GPTQ `bits`, FP8, bitsandbytes, MXFP4, or compressed-tensors groups that all declare the same `num_bits`), `derived` (bytes on disk over parameters: a GGUF file, a registry model, or an unknown format with a byte count) or `assumed` (a fallback). An unrecognized `quant_method`, compressed-tensors groups of different widths, and a missing or unrecognized dtype have no declared bits: with a byte count, bits are its size in bits over the parameters counted from the config, `derived`, when that gives 1 to 32 bits; otherwise 16 bits, `assumed`, and for mixed groups the widest declared width, `assumed`, so a model is never sized smaller than it may be. The byte count is the safetensors index `total_size`, or for a checkpoint without an index the size of its single `model.safetensors`: the local file, or the total in the Content-Range of a one-byte Hub request; a failed request (rate limit, server error, network) leaves no byte count and never fails the analysis. `HF_TOKEN` is sent to the Hub only, never with the redirect a download answers with. Total parameters are as in FS-004.3.4: `total_size` over the bytes per weight, else the config count. No unrecognized format is ever taken as 8 bits.
- **FS-004.3.11** A split GGUF (`-0000n-of-0000N.gguf`) is sized from all its parts, whichever part is named: the metadata is the first part's, and the parameters, expert parameters and bytes are the sums over the parts, on disk or on the Hub. A part that is not there (such as an n-gram table published apart) is left out, the parts after it still count, and the result is `approximate`; without the first part there is no metadata, so a local model raises an `AnalyzerError` naming that part. A saved card that counted only the first part is read again. A local GGUF that cannot be read raises an `AnalyzerError` naming the file.

## 4. Design

Files changed:

- `src/relaylm/ami/analyzer.py`: `ModelArchitecture`, `analyze`, `from_spec`, a small GGUF header reader.
- `tests/unit/test_ami_analyzer.py`, with `config.json` fixtures for one dense model, one MoE model and one latent-attention MoE model under `tests/unit/fixtures/`.

Reuse: `find` and `heuristic_spec` from `src/relaylm/models/registry.py`, `check_access` from `src/relaylm/models/access.py`, and the Hugging Face client the project already uses for access checks.

## 5. Security and reliability

Only `config.json`, `generation_config.json`, `model.safetensors.index.json` and GGUF headers (the first few MiB of each part, by range request) are fetched; a file over 5 MiB (other than GGUF) is refused. A Hub token is sent only to the Hub. Cache entries are JSON, read with a schema check, never executed. A malformed card yields the heuristic path, not a crash.

## 6. Acceptance criteria

- **FS-004.6.1** Verifies FS-004.3.1, FS-004.3.2. For a dense fixture, `is_moe` is false and the three expert counts are 0. For a MoE fixture with `n_routed_experts: 256`, `num_experts_per_tok: 8`, one shared expert, `is_moe` is true with those counts.
- **FS-004.6.2** Verifies FS-004.3.3. For the dense fixture, `active_params_b == total_params_b`. For the MoE fixture, `active_params_b` is less than `total_params_b / 10`, and `expert_params_b + resident_params_b` equals `total_params_b` within 1%.
- **FS-004.6.3** Verifies FS-004.3.4. A fixture with an index `total_size` of 4e9 bytes and AWQ 4-bit gives about 8B parameters; the same fixture without `quantization_config` gives about 2B.
- **FS-004.6.4** Verifies FS-004.3.5. For a GQA fixture with 32 layers, 8 KV heads and head dim 128, `kv_bytes_per_token()` is 131072; for a fixture with `kv_lora_rank: 512` and `qk_rope_head_dim: 64`, 61 layers, it is `61 * 576 * 2`.
- **FS-004.6.5** Verifies FS-004.3.6. A name with no `config.json` returns `approximate` true without raising; a gated repository raises the `check_access` error.
- **FS-004.6.6** Verifies FS-004.3.7. `analyze("Qwen/Qwen3-14B-AWQ")` for a registry model makes no network call, with the network stubbed to fail.
- **FS-004.6.7** Verifies FS-004.3.8. A second `analyze` within 7 days uses the cache; with the network stubbed to fail and a cached card it succeeds; with neither it raises an error naming the model.
- **FS-004.6.8** Verifies FS-004.3.9. For the MLA MoE fixture, `moe_layers` is its layer count minus its `first_k_dense_replace`, and `expert_read_bytes(1)` is three times `expert_read_bytes(3)` and equals one expert's parameters times its bits over 8; for the dense fixture both are 0.
- **FS-004.6.9** Verifies FS-004.3.10. An unrecognized `quant_method` with an index `total_size` of a quarter of the counted parameters' 16-bit size derives 4 bits; the same config with no index and a stubbed Hub `model.safetensors` size derives them too, in one request, and a 429 for that request gives 16 bits `assumed` from the config, not the heuristic; a redirected request carries no token; with neither, it is 16 bits `assumed`. A missing dtype with no byte count is 16 bits `assumed`. compressed-tensors groups all at 4 bits are `exact`; groups of 4 and 8 bits derive from a byte count, or take 8 bits `assumed` without one. A GGUF file is `derived`.
- **FS-004.6.10** Verifies FS-004.3.11. For a MoE in three parts, a local path to any part and the Hub name give the summed bytes, parameters and expert parameters, not `approximate`; with a later part missing the result is `approximate` and counts all the others; with the first part missing on disk an `AnalyzerError` names it; a second Hub call uses the saved card, and a saved card with only the first part's counts is fetched again.
- **FS-004.6.11** Verifies FS-004.3.11. An empty, a non-GGUF and a cut-short local `.gguf` raise an `AnalyzerError` naming the file.
- **FS-004.6.12** Verifies FS-004.3.11. A name ending in `-of-00000.gguf` is an ordinary file name, on disk and on the Hub.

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
- 2026-12-20: FS-004.3.4 replaced by FS-004.3.10: review found that an unrecognized quantization was taken as 8 bits and mixed compressed-tensors widths as the narrowest, so a checkpoint without an index could be sized at half its real size and reported as fitting.
- 2026-12-21: FS-004.3.11 added: a split GGUF was sized from its first part alone, so a model several times larger than memory could be reported as fitting.
- 2026-12-22: FS-004.3.11 and FS-004.6.10 clarified after a review: without its first part a split GGUF has no answer (it was sized as a small dense model), and on the Hub the parts after a missing one still count.
- 2026-12-22: FS-004.6.12 added after a review: a name that calls for 0 parts ended `fit` with a traceback.
