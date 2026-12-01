from types import SimpleNamespace
from typing import Any

import pytest

from experiments import gpu_check


def _cuda_torch(arch_list: list[str], capability: tuple[int, int]) -> SimpleNamespace:
    return SimpleNamespace(
        __version__="2.9.1+cu128",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_arch_list=lambda: arch_list,
            get_device_name=lambda: "NVIDIA RTX fixture",
            get_device_capability=lambda: capability,
            mem_get_info=lambda: (11 * 2**30, 12 * 2**30),
        ),
    )


def test_gpu_check_fails_on_cpu_without_reading_device_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = SimpleNamespace(
        __version__="2.9.1+cpu",
        version=SimpleNamespace(cuda=None),
        cuda=SimpleNamespace(is_available=lambda: False, get_arch_list=list),
    )
    monkeypatch.setattr(gpu_check, "import_module", lambda name: torch)

    assert gpu_check.main() == 1

    out = capsys.readouterr().out
    assert "torch.__version__: 2.9.1+cpu" in out
    assert "torch.version.cuda: None" in out
    assert "torch.cuda.is_available(): False" in out
    assert "device: unavailable" in out and "device architecture: unavailable" in out
    assert "total memory: unavailable" in out and "free memory: unavailable" in out
    assert "torch.cuda.get_arch_list(): []" in out
    assert "FAIL: CUDA is unavailable" in out


@pytest.mark.parametrize(
    ("capability", "arch"), [((12, 0), "sm_120"), ((8, 9), "sm_89"), ((9, 0), "sm_90")]
)
def test_gpu_check_passes_for_the_device_architecture_when_kernels_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    capability: tuple[int, int],
    arch: str,
) -> None:
    torch = _cuda_torch(["sm_80", "sm_89", "sm_90", "sm_120"], capability)
    monkeypatch.setattr(gpu_check, "import_module", lambda name: torch)
    monkeypatch.setattr(gpu_check, "_run_kernel", lambda module: float(128**3))

    assert gpu_check.main() == 0

    out = capsys.readouterr().out
    assert "device: NVIDIA RTX fixture" in out
    assert f"device architecture: {arch}" in out
    assert "total memory: 12.00 GiB" in out and "free memory: 11.00 GiB" in out
    assert f"PASS: CUDA kernels run on {arch}" in out


def test_gpu_check_fails_when_the_build_lacks_the_device_architecture(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[Any] = []
    torch = _cuda_torch(["sm_80", "sm_90"], (12, 0))
    monkeypatch.setattr(gpu_check, "import_module", lambda name: torch)
    monkeypatch.setattr(gpu_check, "_run_kernel", ran.append)

    assert gpu_check.main() == 1

    assert "FAIL: sm_120 is not in this PyTorch build" in capsys.readouterr().out
    assert ran == []


def test_gpu_check_fails_when_the_kernel_raises(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(module: Any) -> float:
        raise RuntimeError("no kernel image is available for execution on the device")

    torch = _cuda_torch(["sm_120"], (12, 0))
    monkeypatch.setattr(gpu_check, "import_module", lambda name: torch)
    monkeypatch.setattr(gpu_check, "_run_kernel", broken)

    assert gpu_check.main() == 1

    out = capsys.readouterr().out
    assert "FAIL: CUDA kernel test failed: no kernel image is available" in out


def test_gpu_check_fails_when_the_kernel_result_is_wrong(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    torch = _cuda_torch(["sm_120"], (12, 0))
    monkeypatch.setattr(gpu_check, "import_module", lambda name: torch)
    monkeypatch.setattr(gpu_check, "_run_kernel", lambda module: 0.0)

    assert gpu_check.main() == 1

    assert f"FAIL: CUDA kernel returned 0.0, expected {128**3}" in capsys.readouterr().out
