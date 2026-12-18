# shortcut: a hand-kept table of memory bandwidth in GB/s, keyed by the name
# nvidia-smi reports; replace it with a measured copy kernel when GPUs fall
# outside it too often.
GPU_BANDWIDTH_GBS: dict[str, float] = {
    "NVIDIA GeForce RTX 3060": 360.0,
    "NVIDIA GeForce RTX 3060 Ti": 448.0,
    "NVIDIA GeForce RTX 3070": 448.0,
    "NVIDIA GeForce RTX 3080": 760.0,
    "NVIDIA GeForce RTX 3090": 936.0,
    "NVIDIA GeForce RTX 4060 Ti": 288.0,
    "NVIDIA GeForce RTX 4070": 504.0,
    "NVIDIA GeForce RTX 4080": 717.0,
    "NVIDIA GeForce RTX 4090": 1008.0,
    "NVIDIA A100-SXM4-80GB": 2039.0,
    "NVIDIA H100 80GB HBM3": 3350.0,
}
