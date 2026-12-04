"""Centralized accelerator detection and tensor acceleration helpers."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
import sys
from typing import Any

import torch

from src.config.settings import config


_PROFILE: "AccelerationProfile | None" = None


@dataclass(frozen=True)
class AccelerationProfile:
    mode: str
    device: torch.device
    enabled: bool
    device_name: str
    python_executable: str
    torch_version: str
    torch_cuda_version: str | None
    amp_enabled: bool
    amp_dtype: torch.dtype | None
    compile_enabled: bool
    tf32_enabled: bool
    compute_capability: tuple[int, int] | None
    total_memory_bytes: int | None
    free_memory_bytes: int | None
    reserve_bytes: int
    chunk_target_bytes: int
    reason: str

    @property
    def device_type(self) -> str:
        return self.device.type

    def can_offload_bytes(self, required_bytes: int, *, working_set_multiplier: float = 1.0) -> bool:
        if not self.enabled or self.free_memory_bytes is None:
            return False
        available = max(0, int(self.free_memory_bytes) - int(self.reserve_bytes))
        return int(required_bytes * working_set_multiplier) <= available

    def to_metadata(self) -> dict[str, Any]:
        capability = None
        if self.compute_capability is not None:
            capability = f"{self.compute_capability[0]}.{self.compute_capability[1]}"
        return {
            "mode": self.mode,
            "device": self.device_type,
            "device_name": self.device_name,
            "python_executable": self.python_executable,
            "torch_version": self.torch_version,
            "torch_cuda_version": self.torch_cuda_version,
            "enabled": self.enabled,
            "amp_enabled": self.amp_enabled,
            "amp_dtype": dtype_name(self.amp_dtype),
            "compile_enabled": self.compile_enabled,
            "tf32_enabled": self.tf32_enabled,
            "compute_capability": capability,
            "total_memory_bytes": self.total_memory_bytes,
            "free_memory_bytes": self.free_memory_bytes,
            "reserve_bytes": self.reserve_bytes,
            "chunk_target_bytes": self.chunk_target_bytes,
            "reason": self.reason,
        }

    def summary(self) -> str:
        parts = [f"mode={self.mode}", f"device={self.device_name}", f"torch={self.torch_version}"]
        if self.torch_cuda_version:
            parts.append(f"torch_cuda={self.torch_cuda_version}")
        if self.enabled and self.total_memory_bytes is not None:
            total_gb = self.total_memory_bytes / (1024 ** 3)
            free_gb = (self.free_memory_bytes or 0) / (1024 ** 3)
            parts.append(f"vram_free={free_gb:.2f}GB/{total_gb:.2f}GB")
        if self.amp_enabled and self.amp_dtype is not None:
            parts.append(f"amp={dtype_name(self.amp_dtype)}")
        if self.compile_enabled:
            parts.append("compile=on")
        if self.tf32_enabled:
            parts.append("tf32=on")
        if self.reason:
            parts.append(f"reason={self.reason}")
        return ", ".join(parts)


def dtype_name(dtype: torch.dtype | None) -> str | None:
    if dtype is None:
        return None
    return str(dtype).replace("torch.", "")


def _select_amp_dtype() -> torch.dtype | None:
    if not torch.cuda.is_available() or not config.Acceleration.ENABLE_AMP:
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _configure_cuda_backends() -> None:
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "tf32" if config.Acceleration.ALLOW_TF32 else "ieee"
    else:  # pragma: no cover - older torch fallback
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = bool(config.Acceleration.ALLOW_TF32)

    if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
        torch.backends.cudnn.conv.fp32_precision = "tf32" if config.Acceleration.ALLOW_TF32 else "ieee"
    else:  # pragma: no cover - older torch fallback
        torch.backends.cudnn.allow_tf32 = bool(config.Acceleration.ALLOW_TF32)
    torch.backends.cudnn.benchmark = True


def get_acceleration_profile(force_refresh: bool = False) -> AccelerationProfile:
    global _PROFILE
    if _PROFILE is not None and not force_refresh:
        return _PROFILE

    mode = str(config.Acceleration.MODE or "auto").lower()
    cuda_available = torch.cuda.is_available()
    mps_available = bool(
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )

    if mode == "cpu":
        _PROFILE = AccelerationProfile(
            mode=mode,
            device=torch.device("cpu"),
            enabled=False,
            device_name="CPU",
            python_executable=sys.executable,
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            amp_enabled=False,
            amp_dtype=None,
            compile_enabled=False,
            tf32_enabled=False,
            compute_capability=None,
            total_memory_bytes=None,
            free_memory_bytes=None,
            reserve_bytes=0,
            chunk_target_bytes=0,
            reason="forced_cpu_mode",
        )
        return _PROFILE

    if not cuda_available and mps_available and mode in {"auto", "mps"}:
        _PROFILE = AccelerationProfile(
            mode=mode,
            device=torch.device("mps"),
            enabled=True,
            device_name="Apple Metal (MPS)",
            python_executable=sys.executable,
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            amp_enabled=False,
            amp_dtype=None,
            compile_enabled=False,
            tf32_enabled=False,
            compute_capability=None,
            total_memory_bytes=None,
            free_memory_bytes=None,
            reserve_bytes=0,
            chunk_target_bytes=max(64 * 1024 * 1024, int(config.Acceleration.GPU_CHUNK_TARGET_MB) * 1024 * 1024),
            reason="mps_available",
        )
        return _PROFILE

    if not cuda_available:
        _PROFILE = AccelerationProfile(
            mode=mode,
            device=torch.device("cpu"),
            enabled=False,
            device_name="CPU",
            python_executable=sys.executable,
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            amp_enabled=False,
            amp_dtype=None,
            compile_enabled=False,
            tf32_enabled=False,
            compute_capability=None,
            total_memory_bytes=None,
            free_memory_bytes=None,
            reserve_bytes=0,
            chunk_target_bytes=0,
            reason="cuda_unavailable",
        )
        return _PROFILE

    free_memory_bytes, total_memory_bytes = torch.cuda.mem_get_info()
    reserve_ratio = max(0.0, float(config.Acceleration.GPU_MEMORY_RESERVE_RATIO))
    reserve_by_ratio = int(total_memory_bytes * reserve_ratio)
    reserve_by_floor = int(config.Acceleration.GPU_MEMORY_RESERVE_MB) * 1024 * 1024
    reserve_bytes = max(reserve_by_ratio, reserve_by_floor)
    chunk_target_bytes = max(
        64 * 1024 * 1024,
        int(config.Acceleration.GPU_CHUNK_TARGET_MB) * 1024 * 1024,
    )

    _configure_cuda_backends()

    _PROFILE = AccelerationProfile(
        mode=mode,
        device=torch.device("cuda"),
        enabled=True,
        device_name=torch.cuda.get_device_name(0),
        python_executable=sys.executable,
        torch_version=torch.__version__,
        torch_cuda_version=torch.version.cuda,
        amp_enabled=bool(config.Acceleration.ENABLE_AMP),
        amp_dtype=_select_amp_dtype(),
        compile_enabled=bool(config.Acceleration.ENABLE_TORCH_COMPILE),
        tf32_enabled=bool(config.Acceleration.ALLOW_TF32),
        compute_capability=tuple(torch.cuda.get_device_capability(0)),
        total_memory_bytes=int(total_memory_bytes),
        free_memory_bytes=int(free_memory_bytes),
        reserve_bytes=int(reserve_bytes),
        chunk_target_bytes=int(chunk_target_bytes),
        reason="cuda_available",
    )
    return _PROFILE


def autocast_context(profile: AccelerationProfile, *, enabled: bool = True):
    if (
        profile.enabled
        and profile.device_type == "cuda"
        and profile.amp_enabled
        and profile.amp_dtype is not None
        and enabled
    ):
        return torch.autocast(device_type="cuda", dtype=profile.amp_dtype)
    return nullcontext()


def maybe_compile_module(
    module: torch.nn.Module,
    profile: AccelerationProfile,
    *,
    logger: logging.Logger | None = None,
):
    if not profile.enabled or not profile.compile_enabled or not hasattr(torch, "compile"):
        return module

    try:
        return torch.compile(module, mode="max-autotune", dynamic=False)
    except Exception as exc:  # pragma: no cover - depends on local torch/driver stack
        if logger is not None:
            logger.warning("torch.compile unavailable for this module. Falling back to eager mode. Error: %s", exc)
        return module


def to_device_tensor(
    value: Any,
    profile: AccelerationProfile,
    *,
    dtype: torch.dtype | None = None,
    non_blocking: bool = True,
) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    target_dtype = dtype or tensor.dtype
    if profile.enabled and profile.device_type == "cuda" and tensor.device.type == "cpu":
        tensor = tensor.contiguous()
        if hasattr(tensor, "pin_memory"):
            tensor = tensor.pin_memory()
    allow_non_blocking = bool(profile.enabled and profile.device_type == "cuda" and non_blocking)
    return tensor.to(device=profile.device, dtype=target_dtype, non_blocking=allow_non_blocking)


def synchronize(profile: AccelerationProfile) -> None:
    if profile.enabled and profile.device_type == "cuda":
        torch.cuda.synchronize()
    elif profile.enabled and profile.device_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def estimate_tensor_nbytes(shape: tuple[int, ...], dtype: torch.dtype = torch.float32) -> int:
    itemsize = torch.tensor([], dtype=dtype).element_size()
    total = 1
    for dimension in shape:
        total *= int(dimension)
    return total * itemsize


def resolve_chunk_rows(
    profile: AccelerationProfile,
    *,
    num_columns: int,
    dtype: torch.dtype = torch.float32,
    buffers_per_row: int = 3,
    min_rows: int = 64,
    max_rows: int | None = None,
) -> int:
    if not profile.enabled:
        return max_rows or min_rows

    itemsize = torch.tensor([], dtype=dtype).element_size()
    bytes_per_row = max(1, int(num_columns) * itemsize * max(1, buffers_per_row))
    target_rows = max(min_rows, profile.chunk_target_bytes // bytes_per_row)

    if profile.free_memory_bytes is not None:
        available = max(0, profile.free_memory_bytes - profile.reserve_bytes)
        safe_rows = max(min_rows, available // bytes_per_row) if available > 0 else min_rows
        target_rows = min(target_rows, safe_rows)

    if max_rows is not None:
        target_rows = min(target_rows, max_rows)
    return max(min_rows, int(target_rows))
