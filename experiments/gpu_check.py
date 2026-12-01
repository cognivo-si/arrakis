"""Check that the installed PyTorch can run CUDA kernels on this machine's GPU."""

from importlib import import_module
from typing import Any

_SIDE = 128


def _run_kernel(torch: Any) -> float:
    """Multiply two small matrices on the GPU and return the exact sum."""
    ones = torch.ones((_SIDE, _SIDE), device="cuda")
    total = float((ones @ ones).sum().item())
    torch.cuda.synchronize()
    return total


def main() -> int:
    try:
        torch = import_module("torch")
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        print("FAIL: PyTorch is missing")
        return 1

    available = torch.cuda.is_available()
    architectures = torch.cuda.get_arch_list()
    print(f"torch.__version__: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {available}")
    print(f"torch.cuda.get_arch_list(): {architectures}")

    device = arch = total_memory = free_memory = "unavailable"
    if available:
        try:
            device = torch.cuda.get_device_name()
            major, minor = torch.cuda.get_device_capability()
            arch = f"sm_{major}{minor}"
            free, total = torch.cuda.mem_get_info()
            total_memory = f"{total / 2**30:.2f} GiB"
            free_memory = f"{free / 2**30:.2f} GiB"
        except RuntimeError as error:
            available = False
            print(f"CUDA device check failed: {error}")
    print(f"device: {device}")
    print(f"device architecture: {arch}")
    print(f"total memory: {total_memory}")
    print(f"free memory: {free_memory}")

    if not available:
        print("FAIL: CUDA is unavailable")
        return 1
    if arch not in architectures:
        print(f"FAIL: {arch} is not in this PyTorch build")
        return 1
    try:
        result = _run_kernel(torch)
    except RuntimeError as error:
        print(f"FAIL: CUDA kernel test failed: {error}")
        return 1
    if result != _SIDE**3:
        print(f"FAIL: CUDA kernel returned {result}, expected {_SIDE**3}")
        return 1
    print(f"PASS: CUDA kernels run on {arch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
