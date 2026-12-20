---
type: Capability
title: "Measured GPU memory bandwidth"
description: "Measures each GPU's memory bandwidth with a copy probe run in the CUDA container image, so estimates no longer rest on a published peak or a guess."
tags: [feature-spec]
x-fs-id: FS-009
x-fs-status: deferred
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: ["FS-003", "FS-005"]
x-fs-deprecates: []
x-fs-created: "2026-12-20"
---

# FS-009 Measured GPU memory bandwidth

Original prompt: none; split from the 2026-12-20 review of FS-003 and FS-005.

## 1. Context

FS-003.3.17 takes GPU memory bandwidth from a table of published figures (`nominal`) or a 250 GB/s guess (`assumed`), and FS-005.3.20 discounts a nominal figure by a fixed efficiency band. A real decode reaches a share of the peak that depends on the card, its clocks, its driver and its cooling, so both are approximations until a backend has run (FS-007.3.18). RelayLM ships no CUDA code, but the llama.cpp and vLLM images it already pulls carry a CUDA runtime, so a probe can run there. Parent: FS-002.

## 2. Scope

### In scope

- A device-to-device copy probe run inside an existing CUDA image while profiling.
- A `measured` GPU bandwidth that replaces the table figure and its efficiency band.

### Out of scope

- Shipping CUDA, PyTorch or another GPU library in RelayLM itself.
- Non-NVIDIA GPUs.
- Pulling an image only to measure: the probe runs only when a CUDA image is already present.

## 3. Requirements

- **FS-009.3.1** When a CUDA image a backend uses (FS-007.3.20) is present and a GPU is visible, `profile_topology` runs a probe in that image that copies a buffer of at least 1 GiB device to device on each GPU, best of 3, and reports bytes read plus bytes written over the time as that GPU's `mem_bandwidth_gbs`, source `measured`. The probe has a 60 s timeout and never pulls an image.
- **FS-009.3.2** A probe that is not possible, fails or times out leaves the figure of FS-003.3.17 in place; it never makes the profile fail.
- **FS-009.3.3** A measured GPU bandwidth is cached with the other measured figures (FS-003.3.13), keyed by the GPU name, and `refresh=True` measures it again.
- **FS-009.3.4** `estimate` reads a `measured` GPU bandwidth at the decode efficiency of FS-005.3.20 like every tier, since a copy probe is also a peak, and `assumed` names neither GPU tag.

## 4. Design

To be written when the feature is scheduled. The probe is a short CUDA program or a `python -c` using a library the image already holds; which image holds what is to be checked then.

## 5. Security and reliability

The probe runs in a local image RelayLM already trusts, with no network, no mounted host paths and a timeout; it reads and writes only GPU memory it allocates.

## 6. Acceptance criteria

- **FS-009.6.1** Verifies FS-009.3.1, FS-009.3.2. With the container runtime stubbed: a present CUDA image and a probe output of 800 GB/s give a `measured` 800; no image, a failed run or a timeout give the table figure; no image is ever pulled.
- **FS-009.6.2** Verifies FS-009.3.3. A second profile reads the measured figure from the cache without running the probe; `refresh=True` runs it again.
- **FS-009.6.3** Verifies FS-009.3.4. An `all-gpu` plan reading 10 GB a token on a measured 800 GB/s GPU gives 48 to 68 tok/s, and `assumed` holds no GPU tag.

## 7. Decomposition and dependencies

Depends on FS-003 (profiler and its cache), FS-005 (estimator) and the backend versions of FS-007.3.20 to find a present image.

## 8. Open questions

- Which of the present images can run the probe without extra files, and how long a first run takes.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-20: created, deferred: implementation waits until the table and the efficiency band of FS-005.3.20 prove too coarse.
