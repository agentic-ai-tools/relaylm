# shortcut: a hand-kept table of memory bandwidth in GB/s, keyed by the name
# nvidia-smi reports; replace it with a measured copy kernel when GPUs fall
# outside it too often.
GPU_BANDWIDTH_GBS: dict[str, float] = {
    "NVIDIA GeForce RTX 3060": 360.0,
    "NVIDIA GeForce RTX 3060 Ti": 448.0,
    "NVIDIA GeForce RTX 3070": 448.0,
    "NVIDIA GeForce RTX 3080": 760.0,
    "NVIDIA GeForce RTX 3090": 936.0,
    "NVIDIA GeForce RTX 4060": 272.0,
    "NVIDIA GeForce RTX 4060 Ti": 288.0,
    "NVIDIA GeForce RTX 4070": 504.0,
    "NVIDIA GeForce RTX 4070 SUPER": 504.0,
    "NVIDIA GeForce RTX 4070 Ti": 504.0,
    "NVIDIA GeForce RTX 4070 Ti SUPER": 672.0,
    "NVIDIA GeForce RTX 4080": 717.0,
    "NVIDIA GeForce RTX 4080 SUPER": 736.0,
    "NVIDIA GeForce RTX 4090": 1008.0,
    "NVIDIA GeForce RTX 5060 Ti": 448.0,
    "NVIDIA GeForce RTX 5070": 672.0,
    "NVIDIA GeForce RTX 5070 Ti": 896.0,
    "NVIDIA GeForce RTX 5080": 960.0,
    "NVIDIA GeForce RTX 5090": 1792.0,
    "Tesla T4": 320.0,
    "Tesla V100-SXM2-16GB": 900.0,
    "NVIDIA A10G": 600.0,
    "NVIDIA L4": 300.0,
    "NVIDIA L40S": 864.0,
    "NVIDIA A100-SXM4-40GB": 1555.0,
    "NVIDIA A100-PCIE-40GB": 1555.0,
    "NVIDIA A100 80GB PCIe": 1935.0,
    "NVIDIA A100-SXM4-80GB": 2039.0,
    "NVIDIA H100 PCIe": 2000.0,
    "NVIDIA H100 80GB HBM3": 3350.0,
}

# Any GPU not listed (laptop GPUs, new models): low enough that the plan is
# not oversold on most of them.
UNLISTED_NVIDIA_GBS = 250.0
