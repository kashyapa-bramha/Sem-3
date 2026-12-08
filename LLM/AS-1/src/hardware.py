"""Hardware inspection and capability validation (GPU, BF16, QLoRA stack).

Nothing here assumes a capability: BF16 and 4-bit support are *exercised* on the device, so the report
shows what actually works on this machine.
"""

from __future__ import annotations

import importlib
import platform
import subprocess

import psutil
import torch

GIB = 2**30


def _number(text: str) -> float | None:
    """Parse a numeric nvidia-smi field; laptop GPUs report some fields as '[N/A]'."""
    try:
        return float(text)
    except ValueError:
        return None


def _nvidia_smi() -> dict:
    """Driver version, power limit and memory in use from nvidia-smi (empty if the tool is unavailable)."""
    try:
        line = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,power.limit,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip().splitlines()[0]
        driver, power, used = (part.strip() for part in line.split(","))
        return {"driver_version": driver, "power_limit_w": _number(power), "vram_in_use_by_system_mib": _number(used)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def inspect_hardware(device_index: int = 0) -> dict:
    """Report the GPU, its memory, and the software stack that drives it."""
    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "system_ram_gib": round(psutil.virtual_memory().total / GIB, 1),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not report["cuda_available"]:
        return report
    props = torch.cuda.get_device_properties(device_index)
    free, total = torch.cuda.mem_get_info(device_index)
    report.update({
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "multiprocessors": props.multi_processor_count,
        "total_vram_gib": round(total / GIB, 2),
        "free_vram_gib": round(free / GIB, 2),
        "bf16_reported_supported": bool(torch.cuda.is_bf16_supported()),
        **_nvidia_smi(),
    })
    return report


def validate_bf16(device_index: int = 0, tolerance: float = 0.02) -> dict:
    """Run a real BF16 matrix multiply on the GPU and compare it with FP32."""
    if not torch.cuda.is_available():
        return {"passed": False, "reason": "CUDA is not available"}
    generator = torch.Generator(device=f"cuda:{device_index}").manual_seed(0)
    a = torch.randn(1024, 1024, device=f"cuda:{device_index}", generator=generator)
    b = torch.randn(1024, 1024, device=f"cuda:{device_index}", generator=generator)
    reference = a @ b
    result = (a.bfloat16() @ b.bfloat16()).float()
    relative_error = float((result - reference).abs().max() / reference.abs().max())
    finite = bool(torch.isfinite(result).all())
    return {
        "bf16_matmul_relative_error": relative_error,
        "tolerance": tolerance,
        "finite": finite,
        "passed": finite and relative_error < tolerance,
    }


def validate_qlora_stack(device_index: int = 0) -> dict:
    """Check the libraries QLoRA needs and run one NF4 4-bit layer on the GPU."""
    versions = {}
    for name in ("transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except ImportError:
            versions[name] = None
    result = {"versions": versions, "nf4_forward_passed": False, "error": None}
    if not torch.cuda.is_available() or versions["bitsandbytes"] is None:
        result["error"] = "CUDA or bitsandbytes unavailable"
        return result
    try:
        import bitsandbytes as bnb

        layer = bnb.nn.Linear4bit(128, 128, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
        layer = layer.to(f"cuda:{device_index}")  # weights are quantised to NF4 on the move to the GPU
        out = layer(torch.randn(2, 128, device=f"cuda:{device_index}", dtype=torch.bfloat16))
        result["nf4_forward_passed"] = bool(torch.isfinite(out).all()) and out.dtype == torch.bfloat16
    except Exception as exc:  # report any failure rather than hiding it
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def vram_snapshot(device_index: int = 0) -> dict:
    """Current and peak CUDA memory in GiB for this process."""
    free, total = torch.cuda.mem_get_info(device_index)
    return {
        "allocated_gib": round(torch.cuda.memory_allocated(device_index) / GIB, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(device_index) / GIB, 3),
        "reserved_gib": round(torch.cuda.memory_reserved(device_index) / GIB, 3),
        "free_gib": round(free / GIB, 3),
        "total_gib": round(total / GIB, 3),
    }
