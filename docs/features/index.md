# Feature specifications

Prompt logs: [prompts/index.md](prompts/index.md)

* [FS-001 Capability-based router tiers](FS-001-capability-based-router-tiers.md) - Lets relaylm-auto decide which prompt complexity tiers stay local from what the local model can handle (its size and whether it runs on a GPU), so machines with no or a weak GPU send more prompts to the cloud.
* [FS-002 Memory-aware out-of-core inference (AMI)](FS-002-memory-aware-out-of-core-inference-ami.md) - Lets RelayLM work out, from a machine's CPU, GPU, RAM and NVMe, the largest useful model it can run and how fast, then load it with a placement plan on an interchangeable inference engine such as Colibrì.
* [FS-003 AMI hardware profiler](FS-003-ami-hardware-profiler.md) - Measures a machine's memory topology (RAM bandwidth, GPUs, PCIe, NVMe sequential, random and block reads, free disk) so RelayLM can plan how a model is loaded.
* [FS-004 AMI model analyzer](FS-004-ami-model-analyzer.md) - Reads a model's card and files to report whether it is dense or mixture-of-experts, its total and active parameters, expert counts, shared weights, KV cache cost and quantization.
* [FS-005 AMI memory planner and performance estimator](FS-005-ami-memory-planner-and-performance-estimator.md) - Chooses where each part of a model lives (GPU, RAM, NVMe) under a named placement policy, predicts the decode speed, and reports the largest useful model for a machine with `relaylm fit`.
* [FS-006 Execution backend abstraction and Colibri backend](FS-006-execution-backend-abstraction-and-colibri-backend.md) - Puts vLLM, llama.cpp, cloud providers and the Colibrì out-of-core engine behind one backend interface that AMI plans for, configures and monitors.
* [FS-007 Adaptive execution, telemetry and benchmarking](FS-007-adaptive-execution-telemetry-and-benchmarking.md) - Records what each plan actually achieved, benchmarks a running engine, feeds measured speed back into predictions, and falls back to the next plan when a start is too slow or fails.
* [FS-008 Router consumes AMI predictions](FS-008-router-consumes-ami-predictions.md) - Lets the prompt router decide which complexity tiers stay local from the local model's size and its predicted or measured speed, so a large out-of-core model serves the tiers it is fast enough for.
* [FS-009 Measured GPU memory bandwidth](FS-009-measured-gpu-memory-bandwidth.md) - Measures each GPU's memory bandwidth with a copy probe run in the CUDA container image, so estimates no longer rest on a published peak or a guess. (Deferred.)
