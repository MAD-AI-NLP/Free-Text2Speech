"""Find the available NVIDIA GPU and decide where to run."""
from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass

CUDA_TORCH_INSTALL = ("pip install --force-reinstall torch==2.11.0 torchaudio==2.11.0 "
                      "--index-url https://download.pytorch.org/whl/cu128")
CHOICES = ("auto", "cuda", "cpu")


class DeviceError(RuntimeError):
    pass


@dataclass
class DeviceInfo:
    cuda: bool = False              # PyTorch can use an NVIDIA GPU
    index: int = 0
    name: str = ""
    total_gb: float = 0.0
    free_gb: float = 0.0
    torch_version: str = ""         # empty: PyTorch is not installed
    torch_cuda: str = ""            # empty: CPU-only build of PyTorch
    driver_gpu: str = ""            # what nvidia-smi reports, even if PyTorch cannot use it
    torch_error: str = ""           # PyTorch is installed but fails to load (broken DLLs, wrong Python)

    @property
    def problem(self) -> str:
        """Why a GPU that exists cannot be used (empty if there is nothing to fix)."""
        if self.torch_error:
            return (f"PyTorch is installed but cannot be loaded: {self.torch_error}\n"
                    "Fix: use a fresh Python 3.12 virtual environment (Python 3.14 is not supported "
                    "yet), install the Microsoft Visual C++ Redistributable, then run: "
                    f"{CUDA_TORCH_INSTALL}")
        if self.cuda or not self.driver_gpu:
            return ""
        if not self.torch_version:
            reason = "PyTorch is not installed."
        elif not self.torch_cuda:
            reason = f"The installed PyTorch ({self.torch_version}) is a CPU-only build."
        else:
            reason = (f"PyTorch (CUDA {self.torch_cuda}) cannot start CUDA. "
                      "Update the NVIDIA driver, then check again.")
        return f"{self.driver_gpu} found, but not usable. {reason} Fix: {CUDA_TORCH_INSTALL}"


def nvidia_smi_gpu() -> str:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    lines = out.stdout.strip().splitlines()
    return lines[0].strip() if out.returncode == 0 and lines else ""


def detect() -> DeviceInfo:
    """Inspect the machine. With several GPUs, pick the one with the most free memory."""
    info = DeviceInfo(driver_gpu=nvidia_smi_gpu())
    try:
        import torch
    except ImportError:
        return info
    except Exception as exc:                # e.g. OSError [WinError 127] from a broken torch install
        info.torch_version = "installed but broken"
        info.torch_error = str(exc).strip().splitlines()[0][:300]
        return info
    info.torch_version = torch.__version__
    info.torch_cuda = torch.version.cuda or ""
    try:
        if not torch.cuda.is_available():
            return info
        best = None
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            if best is None or free > best[1]:
                best = (i, free, total)
        if best:
            info.cuda, info.index = True, best[0]
            info.name = torch.cuda.get_device_name(best[0])
            info.free_gb, info.total_gb = best[1] / 1024**3, best[2] / 1024**3
    except Exception:                       # a broken driver must not stop CPU use
        info.cuda = False
    return info


def resolve(requested: str = "auto", info: DeviceInfo | None = None) -> str:
    """Turn auto / cuda / cpu into the torch device to use ("cuda:0" or "cpu")."""
    if requested not in CHOICES:
        raise DeviceError(f"Unknown device '{requested}'. Choose: {', '.join(CHOICES)}")
    if requested == "cpu":
        return "cpu"
    info = info or detect()
    if info.cuda:
        return f"cuda:{info.index}"
    if requested == "cuda":
        raise DeviceError(info.problem or "No usable NVIDIA GPU was found. Use --device cpu.")
    return "cpu"


def free_memory() -> None:
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def report(info: DeviceInfo) -> str:
    lines = [f"PyTorch      : {info.torch_version or 'not installed'}",
             f"PyTorch CUDA : {info.torch_cuda or ('unknown' if info.torch_error else 'none (CPU build)')}",
             f"Driver sees  : {info.driver_gpu or 'no NVIDIA GPU (nvidia-smi)'}",
             f"Usable GPU   : {'yes' if info.cuda else 'no'}"]
    if info.cuda:
        lines.append(f"GPU          : {info.name} (cuda:{info.index}), "
                     f"{info.free_gb:.1f} GB free of {info.total_gb:.1f} GB")
    lines.append(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    if info.problem:
        lines.append(f"\n{info.problem}")
    return "\n".join(lines)
