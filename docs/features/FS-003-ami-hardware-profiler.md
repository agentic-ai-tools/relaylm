---
type: Capability
title: "AMI hardware profiler"
description: "Measures a machine's memory topology (RAM bandwidth, GPUs, PCIe, NVMe sequential, random and block reads, free disk) so RelayLM can plan how a model is loaded."
tags: [feature-spec]
x-fs-id: FS-003
x-fs-status: implemented
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: "FS-002"
x-fs-depends-on: []
x-fs-deprecates: [FS-003.3.5, FS-003.6.4, FS-003.3.3, FS-003.6.2, FS-003.3.9, FS-003.6.8, FS-003.3.11, FS-003.6.11, FS-003.3.12, FS-003.6.12]
x-fs-created: "2026-12-17"
---

# FS-003 AMI hardware profiler

Original prompt: [FS-002 prompt](prompts/FS-002.md).

## 1. Context

`detect()` in `src/relaylm/hardware/detector.py` reports RAM, free RAM, CPU cores, NVIDIA GPU VRAM (total and free) and compute capability. It runs in milliseconds and `relaylm setup` calls it each time. That is enough to fit a model into VRAM or RAM, but not to plan out-of-core inference: whether experts can stream from disk depends on NVMe read speed, and whether a CPU-resident model is usable depends on RAM bandwidth. Neither is measured today. This spec adds that measurement as a separate, slower profile, so the fast `detect()` path stays as it is. Parent: FS-002.

## 2. Scope

### In scope

- A `MemoryTopology` result with CPU, RAM, GPU, PCIe and storage figures, each tagged with where it came from.
- Probes for RAM bandwidth and for NVMe sequential and 4 KiB random reads in the model directory.
- Caching of measured values, and live reads of free RAM, free VRAM and free disk.

### Out of scope

- Non-NVIDIA GPUs (AMD, Intel, Apple). They appear as no GPU, as today in `detect()`. Deferred.
- Measuring GPU memory bandwidth or PCIe transfer speed. They come from a lookup and the link generation, tagged `nominal`.
- Any change to `detect()` or `HardwareProfile`.
- Native Windows (not WSL2). Disk type and disk speed come back `unknown` there, so out-of-core streaming is off. Native Windows support gets its own spec.

## 3. Requirements

- **FS-003.3.1** `profile_topology(model_dir)` in `src/relaylm/ami/profiler.py` returns a `MemoryTopology` with these fields: CPU model name and core count; RAM total, free and bandwidth in GB/s; for each GPU its name, VRAM total and free, compute capability, memory bandwidth in GB/s, PCIe generation and width and the resulting PCIe bandwidth in GB/s; and for the storage holding `model_dir` its kind, sequential read in GB/s, 4 KiB random read in IOPS and free space in GB.
- **FS-003.3.2** Every measured or looked-up figure is a `Measure(value, source)` where `source` is `measured`, `nominal` or `unknown`. A probe that fails, times out or is unsupported yields `Measure(None, "unknown")`. `profile_topology` never raises for a probe failure.
- **FS-003.3.3** The storage probe writes a temporary file of at least 1 GiB in `model_dir`, reads it back sequentially and with 4 KiB random reads, then deletes it, including when the probe fails. It skips the probe, as `unknown`, when the free space is under 2 GiB plus the file size, or when the page cache cannot be bypassed (`O_DIRECT` or an equivalent) and the file would fit in free RAM.
  > Deprecated by [FS-003.3.10](FS-003-ami-hardware-profiler.md) on 2026-12-17.
- **FS-003.3.4** The RAM bandwidth probe copies a buffer of at least 256 MiB and finishes in under 3 seconds.
- **FS-003.3.5** GPU memory bandwidth comes from a table keyed by the name `nvidia-smi` reports, and is `nominal`; a name not in the table gives `unknown`. PCIe bandwidth is computed from the current link generation and width that `nvidia-smi` reports, and is `nominal`.
  > Deprecated by [FS-003.3.9](FS-003-ami-hardware-profiler.md) on 2026-12-17.
- **FS-003.3.6** The storage `kind` is `nvme`, `ssd`, `hdd`, `network` or `unknown`; a `model_dir` under `/mnt/<drive>` on WSL2 has kind `windows-mount`, which the planner treats as slow.
- **FS-003.3.7** Measured and nominal figures are cached in `hardware.json` under the config directory, keyed by CPU model, GPU names and the storage device, and reused for 30 days. Free RAM, free VRAM and free disk are read live on every call. `profile_topology(model_dir, refresh=True)` ignores the cache.
  > Deprecated by [FS-003.3.13](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.3.8** `detect()` and `HardwareProfile` keep their current fields, signatures and results.
- **FS-003.3.9** GPU memory bandwidth comes from a table keyed by the name `nvidia-smi` reports, and is `nominal`; a name not in the table gives `unknown`. PCIe bandwidth is computed from the maximum link generation and the current link width that `nvidia-smi` reports, and is `nominal`.
  > Deprecated by [FS-003.3.11](FS-003-ami-hardware-profiler.md) on 2026-12-18.
- **FS-003.3.10** The storage probe writes a temporary file of at least 1 GiB in `model_dir`, or, when `model_dir` is not writable, in its nearest writable parent folder on the same disk; reads it back sequentially and with 4 KiB random reads; then deletes it, including when the probe fails. It skips the probe, as `unknown`, when the free space is under 2 GiB plus the file size, when no such folder exists, or when the page cache cannot be bypassed (`O_DIRECT` or an equivalent) and the file would fit in free RAM.
  > Deprecated by [FS-003.3.14](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.3.11** GPU memory bandwidth comes from a table keyed by the name `nvidia-smi` reports, and is `nominal`; an NVIDIA name not in the table gives a conservative 250 GB/s, also `nominal`, and any other name gives `unknown`. PCIe bandwidth is computed from the maximum link generation and the current link width that `nvidia-smi` reports, and is `nominal`.
  > Deprecated by [FS-003.3.12](FS-003-ami-hardware-profiler.md) on 2026-12-18.
- **FS-003.3.12** GPU memory bandwidth comes from a table keyed by the name `nvidia-smi` reports, and is `nominal`; a name not in the table gives a conservative 250 GB/s, also `nominal`, and a GPU whose name `nvidia-smi` did not report gives `unknown`. PCIe bandwidth is computed from the maximum link generation and the current link width that `nvidia-smi` reports, and is `nominal`.
  > Deprecated by [FS-003.3.17](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.3.13** Measured and nominal figures are cached in `hardware.json` under the config directory, one entry per key (CPU model, GPU names and the storage device), each reused for 30 days, so profiling a second disk does not evict the first. Free RAM, free VRAM and free disk are read live on every call. `profile_topology(model_dir, refresh=True)` ignores the cache. A `hardware.json` in the earlier one-entry form is treated as empty.
- **FS-003.3.14** The storage probe writes a temporary file of at least 1 GiB in `model_dir`, or, when `model_dir` is not writable, in its nearest writable parent folder on the same disk; reads at most the file size back sequentially and with 4 KiB random reads; then deletes it, including when the probe fails. When the free space is under 2 GiB plus the file size, or no writable folder exists, it instead reads, without writing, the first bytes of the largest `.gguf` or `.safetensors` file (following links) in `model_dir`, when that file is at least the probe size (`storage_read_in_place`); with no such file the figures are `unknown`. Figures read from a model file are never cached: pages another program maps (llama.cpp maps GGUF files) stay in memory and read too fast. It is also `unknown` when the page cache cannot be bypassed (`O_DIRECT` or an equivalent) and the file would fit in free RAM.
  > Deprecated by [FS-003.3.15](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.3.15** The storage probe uses the same file, the same fallback to `storage_read_in_place` and the same rules for `unknown` as FS-003.3.14, and reads three things: the file sequentially; 4 KiB blocks at random offsets, one at a time (`rand_read_iops`); and blocks of 256 KiB, 4 MiB and 16 MiB at random offsets aligned to the block, each size with 1 thread and with 8 threads, giving `StorageInfo.block_read_gbs`, a map from `(block bytes, threads)` to a `Measure` in GB/s. Each block-size probe drops the file's cached pages first where the platform allows it, reads each block at most once, and runs for at most 0.75 s. Each thread opens its own handle and reads with seek and read, never `os.pread`, so the probe also runs on native Windows. The whole probe stays within the 10 s limit. A block-size probe left less than half its 0.75 s before the limit is `unknown`, and the figures already measured are kept.
- **FS-003.3.16** A `hardware.json` entry without every figure of FS-003.3.15 is treated as missing, so that disk is measured again. A result whose RAM, sequential and 4 KiB figures are known is cached even when the limit cut off block probes: those are stored as 0 and read back as `unknown`, so a slow disk is measured once, not on every run; the cache key does not change, so telemetry recorded under it (FS-007) still matches.
- **FS-003.3.17** A `Measure` source is `measured`, `nominal` (a published specification), `assumed` (a fallback guess, not published for this device) or `unknown`. GPU memory bandwidth comes from a table of published figures keyed by the name `nvidia-smi` reports, and is `nominal`; a name not in the table gives 250 GB/s, `assumed`; a GPU whose name `nvidia-smi` did not report gives `unknown`. PCIe bandwidth is as in FS-003.3.12. A measured GPU bandwidth is specified in [FS-009](FS-009-measured-gpu-memory-bandwidth.md) and deferred.
- **FS-003.3.18** The GPU names and links `nvidia-smi` last reported are kept in `gpu_links.json` under the config directory. When the query fails (an error, a timeout or output that cannot be read), they are used in its place, so the hardware key, and with it the cached figures and the runs logged under it (FS-007), stays the same. A query that works always wins, also when it finds no GPU. `shortcut: a GPU swapped while the query fails keeps the old name until the next query that works.`
- **FS-003.3.19** A storage probe that hits its 10 s limit before the sequential figure is known gives, in place of `unknown`, the most the disk can have reached (the probe size over the limit, about 0.1 GB/s) with source `assumed`, and `unknown` for the rest. It is not cached. So a slow disk whose kind is `unknown`, as on WSL2, is modeled as slow and not offered as one of unknown speed; a measured run still wins.
- **FS-003.3.20** `storage_read_in_place` first drops the file's cached pages and samples 64 places with a cache-only read (`RWF_NOWAIT`, where the platform has it). When any is still in memory, as when a running server maps the file, the figures are `unknown`.

## 4. Design

Files changed:

- `src/relaylm/ami/__init__.py`, `src/relaylm/ami/profiler.py`: `Measure`, `GpuInfo`, `StorageInfo`, `MemoryTopology`, `profile_topology`.
- `src/relaylm/ami/gpu_table.py`: GPU name to memory bandwidth in GB/s. `shortcut: a hand-kept table, replace it by a measured copy kernel when a GPU falls outside it too often.`
- `tests/unit/test_ami_profiler.py`.

Reuse: GPU queries use `_nvidia_smi_path` from `src/relaylm/hardware/detector.py`, with extra `--query-gpu` fields (`name`, `pcie.link.gen.max`, `pcie.link.width.current`) in their own call, as `_gpu_compute_cap` does, so an old driver rejecting a field does not hide the GPU. Free RAM comes from `detect()`.

Probes run in `profile_topology` only. The `relaylm fit` and `relaylm bench` commands call it; `relaylm setup` does not until a later spec says so.

## 5. Security and reliability

The test file is created with mode 0600 inside the model directory and removed in a `finally`. No probe runs as root or touches any other path. A probe is capped at 10 seconds; on timeout the figure is `unknown`. Concurrent heavy disk use skews results, so the result also records the time it was taken, and a value is never cached when the probe's own duration was over twice its expected length.

## 6. Acceptance criteria

- **FS-003.6.1** Verifies FS-003.3.1, FS-003.3.2. With `nvidia-smi` and the probes stubbed, `profile_topology` returns every field of FS-003.3.1; with each probe stubbed to raise, it returns a topology whose affected fields are `Measure(None, "unknown")` and does not raise.
- **FS-003.6.2** Verifies FS-003.3.3. After the storage probe, with the read step stubbed to raise, the temporary file does not exist. With free space under 2 GiB plus the file size, no file is created and the storage figures are `unknown`.
  > Deprecated by [FS-003.6.10](FS-003-ami-hardware-profiler.md) on 2026-12-17.
- **FS-003.6.3** Verifies FS-003.3.4. The RAM probe with a fake clock returns bytes divided by seconds, and its buffer is at least 256 MiB.
- **FS-003.6.4** Verifies FS-003.3.5. A GPU named `NVIDIA GeForce RTX 3060 Ti` with link Gen4 x16 gives a nominal memory bandwidth from the table and a PCIe bandwidth of 31.5 GB/s (Gen4 x16, rounded to one decimal); an unlisted GPU name gives `unknown` bandwidth.
  > Deprecated by [FS-003.6.8](FS-003-ami-hardware-profiler.md) on 2026-12-17.
- **FS-003.6.5** Verifies FS-003.3.6. A `model_dir` of `/mnt/c/models` on a stubbed WSL2 host has kind `windows-mount`.
- **FS-003.6.6** Verifies FS-003.3.7. A second call within 30 days runs no probe but returns a new free-RAM value; `refresh=True` runs the probes again; a cache keyed to a different GPU name is ignored.
- **FS-003.6.7** Verifies FS-003.3.8. `detect()` returns the same `HardwareProfile` fields as before, and the existing `tests/unit/test_hardware_detector.py` passes unchanged.
- **FS-003.6.8** Verifies FS-003.3.9. A GPU named `NVIDIA GeForce RTX 3060 Ti` with link Gen4 x16 gives a nominal memory bandwidth from the table and a PCIe bandwidth of 31.5 GB/s (Gen4 x16, rounded to one decimal), also when its idle link currently reports Gen1; an unlisted GPU name gives `unknown` bandwidth.
  > Deprecated by [FS-003.6.11](FS-003-ami-hardware-profiler.md) on 2026-12-18.
- **FS-003.6.9** Verifies FS-003.3.10. With `model_dir` not writable, the storage probe writes its file in the parent folder on the same disk and removes it afterwards.
- **FS-003.6.10** Verifies FS-003.3.10. After the storage probe, with the read step stubbed to raise, the temporary file does not exist. With free space under 2 GiB plus the file size, no file is created and the storage figures are `unknown`.
  > Deprecated by [FS-003.6.14](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.6.11** Verifies FS-003.3.11. A GPU named `NVIDIA GeForce RTX 3060 Ti` with link Gen4 x16 gives a nominal memory bandwidth from the table and a PCIe bandwidth of 31.5 GB/s (Gen4 x16, rounded to one decimal), also when its idle link currently reports Gen1; an unlisted NVIDIA name gives a nominal 250 GB/s and a non-NVIDIA name gives `unknown` bandwidth.
  > Deprecated by [FS-003.6.12](FS-003-ami-hardware-profiler.md) on 2026-12-18.
- **FS-003.6.12** Verifies FS-003.3.12. A GPU named `NVIDIA GeForce RTX 3060 Ti` with link Gen4 x16 gives a nominal memory bandwidth from the table and a PCIe bandwidth of 31.5 GB/s (Gen4 x16, rounded to one decimal), also when its idle link currently reports Gen1; an unlisted name such as `Tesla P40` gives a nominal 250 GB/s and an unreported name gives `unknown` bandwidth.
  > Deprecated by [FS-003.6.17](FS-003-ami-hardware-profiler.md) on 2026-12-20.
- **FS-003.6.13** Verifies FS-003.3.13. Profiling two folders on different devices and then the first again runs the probes twice, not three times.
- **FS-003.6.14** Verifies FS-003.3.14. With free space under 2 GiB plus the probe size, no file is created; with a model file of at least the probe size in `model_dir`, its read speed is `measured`, the file is unchanged and `hardware.json` is not written; without one the figures are `unknown`. The sequential read stops at the probe size.
- **FS-003.6.15** Verifies FS-003.3.15. With `os.pread` removed, the probe still measures; `block_read_gbs` holds a `measured` figure for each of the six `(block, threads)` pairs; no offset is read twice in one block-size probe; with the deadline already passed before the block probes, or less than half a probe's time left, they are `unknown` while the sequential and 4 KiB figures stay `measured`.
- **FS-003.6.16** Verifies FS-003.3.16. A `hardware.json` entry holding only `ram`, `seq` and `iops` runs the probe again, under the same key; a probe whose large block reads were cut off runs once, and the second call returns those as `unknown`.
- **FS-003.6.17** Verifies FS-003.3.17. `NVIDIA GeForce RTX 3060 Ti` gives its table bandwidth as `nominal`; an unlisted name such as `Tesla P40` gives 250 GB/s as `assumed`; an unreported name gives `unknown`.
- **FS-003.6.18** Verifies FS-003.3.18. After one good profile, a profile whose GPU query times out returns the same topology and key and runs no probe; a later query that names another GPU, or none, changes the key; a damaged `gpu_links.json` gives an `unknown` GPU name and no error.
- **FS-003.6.19** Verifies FS-003.3.19. A probe that times out gives an `assumed` sequential speed under 0.2 GB/s, removes its file, and is not cached.
- **FS-003.6.20** Verifies FS-003.3.20. A file mapped and read by a program is seen as in memory (Linux), and such a file gives `unknown` figures.

## 7. Decomposition and dependencies

None.

## 8. Open questions

None.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-17: created.
- 2026-12-17: approved.
- 2026-12-17: FS-003.3.5 replaced by FS-003.3.9: An idle GPU lowers its current link generation to save power, so the current value depends on when the profile runs.
- 2026-12-17: FS-003.6.4 replaced by FS-003.6.8: Follows FS-003.3.9 and adds the idle GPU case.
- 2026-12-17: FS-003.3.3 replaced by FS-003.3.10: Model containers often create the Hugging Face cache folder as root, so the probe could not write there and disk speed was always unknown.
- 2026-12-17: FS-003.6.2 replaced by FS-003.6.10: Follows FS-003.3.10, which replaced FS-003.3.3.
- 2026-12-18: FS-003.3.9 replaced by FS-003.3.11: Review: RTX 50 and laptop GPUs missing from the table lost every GPU plan in fit.
- 2026-12-18: FS-003.6.8 replaced by FS-003.6.11: Follows the FS-003.3.9 amendment.
- 2026-12-18: FS-003.3.11 replaced by FS-003.3.12: Review: cloud cards are named 'Tesla ...', so an NVIDIA prefix test missed them.
- 2026-12-18: FS-003.6.11 replaced by FS-003.6.12: Follows the FS-003.3.11 amendment.
- 2026-12-19: implemented.
- 2026-12-20: FS-003.3.7 replaced by FS-003.3.13 and FS-003.3.10 by FS-003.3.14 (FS-003.6.10 by FS-003.6.14): review found that a model already on a nearly full disk could not be measured, so it could not stream, and that profiling the disk a model is on would evict the cached figures of `model_dir`.
- 2026-12-20: FS-003.3.14 replaced by FS-003.3.15, and FS-003.3.16 added: review found that expert streaming was estimated from the sequential read alone, while engines read experts as parallel blocks of a fixed size, and that the 4 KiB random probe used `os.pread`, which native Windows lacks.
- 2026-12-20: FS-003.3.12 replaced by FS-003.3.17 (FS-003.6.12 by FS-003.6.17): review found that the 250 GB/s guess for an unlisted GPU was labeled `nominal`, as if it were a published figure.
- 2026-12-22: FS-003.3.18 added: one failed `nvidia-smi` call changed the hardware key, so `fit` found none of the speeds logged on that machine.
- 2026-12-22: FS-003.3.19 and FS-003.3.20 added after a review: with FS-005.3.26 a disk too slow to probe was offered for streaming, and with FS-005.3.33 one model file held in memory could give a whole disk the speed of RAM.
