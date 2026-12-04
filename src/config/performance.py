"""Machine preflight, stage telemetry, and thread-budget controls."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

import psutil
import torch

from src.config.acceleration import get_acceleration_profile
from src.config.settings import config, utc_now_iso

try:
    from threadpoolctl import threadpool_limits
except Exception:  # pragma: no cover - optional dependency resolution
    threadpool_limits = None


MACHINE_PREP_STDOUT_LIMIT = 4000
STAGE_PROGRESS_WEIGHTS: dict[str, int] = {
    "initialization": 0,
    "extraction": 10,
    "projection": 20,
    "topology": 25,
    "gnn": 20,
    "heuristics": 25,
    "business_case": 10,
    "monte_carlo": 10,
}
TERMINAL_PROGRESS_INTERVAL_SECONDS = 0.5
DEFAULT_HISTORY_WINDOW = 5


def _run_text_command(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=10)  # noqa: S603
    except Exception:
        return None
    if result.returncode != 0:
        return None
    return (result.stdout or "").strip()


def _powershell_executable() -> str | None:
    return shutil.which("pwsh") or shutil.which("powershell")


def prepare_machine_defaults(repo_root: Path) -> dict[str, str | int | bool | None]:
    if os.name != "nt":
        return {"attempted": False, "applied": False, "reason": "non_windows"}
    if os.environ.get("REOS_SKIP_MACHINE_PREP", "").strip() in {"1", "true", "True"}:
        return {"attempted": False, "applied": False, "reason": "disabled_by_env"}

    powershell = _powershell_executable()
    script_path = repo_root / "ops" / "windows" / "prepare-machine.ps1"
    if not powershell or not script_path.exists():
        return {"attempted": False, "applied": False, "reason": "script_unavailable"}

    result = subprocess.run(  # noqa: S603
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
            "-ApplyDefaults",
            "-NonInteractive",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = (result.stdout or "").strip()
    stderr = (result.stderr or "").strip()
    return {
        "attempted": True,
        "applied": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": stdout[-MACHINE_PREP_STDOUT_LIMIT:] if stdout else "",
        "stderr": stderr[-MACHINE_PREP_STDOUT_LIMIT:] if stderr else "",
        "reason": "ok" if result.returncode == 0 else "prep_failed",
    }


def _active_power_scheme() -> dict[str, Any]:
    output = _run_text_command(["powercfg", "/GETACTIVESCHEME"])
    if not output:
        return {"raw": None, "name": None, "performance_ready": None}

    name = None
    if "(" in output and ")" in output:
        name = output.split("(")[-1].rstrip(")").strip()
    performance_ready = None if name is None else any(
        token in name.lower() for token in ("high performance", "ultimate", "best performance", "performance")
    )
    return {"raw": output, "name": name, "performance_ready": performance_ready}


def _battery_state() -> dict[str, Any]:
    battery = None
    try:
        battery = psutil.sensors_battery()
    except Exception:
        battery = None

    if battery is None:
        return {"available": False, "plugged": None, "percent": None}
    return {
        "available": True,
        "plugged": bool(battery.power_plugged),
        "percent": float(battery.percent) if battery.percent is not None else None,
    }


def _gpu_state() -> dict[str, Any]:
    acceleration = get_acceleration_profile(force_refresh=True)
    free_vram_gb = None
    total_vram_gb = None
    if acceleration.total_memory_bytes is not None:
        total_vram_gb = round(acceleration.total_memory_bytes / (1024 ** 3), 2)
    if acceleration.free_memory_bytes is not None:
        free_vram_gb = round(acceleration.free_memory_bytes / (1024 ** 3), 2)
    return {
        "cuda_available": bool(acceleration.enabled),
        "device_name": acceleration.device_name,
        "torch_version": acceleration.torch_version,
        "torch_cuda_version": acceleration.torch_cuda_version,
        "free_vram_gb": free_vram_gb,
        "total_vram_gb": total_vram_gb,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    }


def collect_machine_preflight(repo_root: Path) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    disk = shutil.disk_usage(repo_root)
    power = _active_power_scheme()
    battery = _battery_state()
    gpu = _gpu_state()

    warnings: list[str] = []
    if power.get("performance_ready") is False:
        warnings.append("Active power scheme is not a sustained performance profile.")
    if battery.get("available") and battery.get("plugged") is False:
        warnings.append("Laptop appears to be on battery power.")
    if (sm.total / (1024 ** 3)) < config.Runtime.MIN_PAGEFILE_GB:
        warnings.append(
            f"Virtual memory is below the recommended floor of {config.Runtime.MIN_PAGEFILE_GB:.0f} GB."
        )
    if (vm.available / (1024 ** 3)) < config.Runtime.MIN_FREE_RAM_GB:
        warnings.append(f"Available RAM is below the recommended floor of {config.Runtime.MIN_FREE_RAM_GB:.0f} GB.")
    if gpu.get("free_vram_gb") is not None and gpu["free_vram_gb"] < config.Runtime.MIN_FREE_VRAM_GB:
        warnings.append(
            f"Free VRAM is below the recommended floor of {config.Runtime.MIN_FREE_VRAM_GB:.0f} GB."
        )
    if (disk.free / (1024 ** 3)) < config.Runtime.MIN_SCRATCH_FREE_GB:
        warnings.append(
            f"Scratch disk free space is below the recommended floor of {config.Runtime.MIN_SCRATCH_FREE_GB:.0f} GB."
        )

    return {
        "collected_at": utc_now_iso(),
        "platform": platform.platform(),
        "cpu": {
            "logical_threads": os.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
            "processor": platform.processor(),
        },
        "memory": {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
        },
        "virtual_memory": {
            "total_gb": round(sm.total / (1024 ** 3), 2),
            "free_gb": round(sm.free / (1024 ** 3), 2),
        },
        "scratch_disk": {
            "path": str(repo_root),
            "total_gb": round(disk.total / (1024 ** 3), 2),
            "free_gb": round(disk.free / (1024 ** 3), 2),
        },
        "power": power,
        "battery": battery,
        "gpu": gpu,
        "warnings": warnings,
        "ready": len(warnings) == 0,
    }


def validate_preflight(preflight: dict[str, Any], policy: str) -> None:
    resolved_policy = str(policy or "warn").lower()
    if resolved_policy == "off":
        return
    warnings = list(preflight.get("warnings", []))
    if warnings and resolved_policy == "strict":
        raise RuntimeError("Machine preflight failed: " + " | ".join(warnings))


def resolve_stage_thread_budget(stage_name: str, profile: str) -> int:
    if str(profile).isdigit():
        return max(1, int(profile))

    resolved_profile = str(profile or "auto").lower()
    if resolved_profile in {"8", "10", "12", "16"}:
        return int(resolved_profile)

    defaults = {
        "extraction": 12,
        "projection": 10,
        "topology": 8,
        "gnn": 10,
        "heuristics": 10,
    }
    return defaults.get(stage_name, max(1, psutil.cpu_count(logical=False) or 8))


@contextmanager
def stage_thread_budget(stage_name: str, profile: str) -> Iterator[int]:
    budget = resolve_stage_thread_budget(stage_name, profile)
    original_torch_threads = torch.get_num_threads() if hasattr(torch, "get_num_threads") else None
    original_interop_threads = torch.get_num_interop_threads() if hasattr(torch, "get_num_interop_threads") else None

    if original_torch_threads is not None:
        try:
            torch.set_num_threads(budget)
        except RuntimeError:
            pass
    if original_interop_threads is not None:
        try:
            torch.set_num_interop_threads(min(budget, original_interop_threads))
        except RuntimeError:
            pass

    limits_ctx = threadpool_limits(limits=budget) if threadpool_limits is not None else None
    try:
        if limits_ctx is not None:
            with limits_ctx:
                yield budget
        else:
            yield budget
    finally:
        if original_torch_threads is not None:
            try:
                torch.set_num_threads(original_torch_threads)
            except RuntimeError:
                pass
        if original_interop_threads is not None:
            try:
                torch.set_num_interop_threads(original_interop_threads)
            except RuntimeError:
                pass


def current_process_memory_snapshot() -> dict[str, float]:
    info = psutil.Process().memory_info()
    payload = {
        "rss_mb": round(getattr(info, "rss", 0) / (1024 ** 2), 2),
    }
    if hasattr(info, "peak_wset"):
        payload["peak_working_set_mb"] = round(getattr(info, "peak_wset", 0) / (1024 ** 2), 2)
    return payload


def format_eta(seconds: float | None) -> str:
    if seconds is None:
        return "estimating"
    clamped = max(0, int(round(seconds)))
    hours, remainder = divmod(clamped, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def detect_interactive_terminal() -> bool:
    if os.environ.get("REOS_FORCE_TERMINAL_PROGRESS", "").strip() in {"1", "true", "True"}:
        return True
    if os.environ.get("REOS_DISABLE_TERMINAL_PROGRESS", "").strip() in {"1", "true", "True"}:
        return False
    try:
        return bool(sys.stderr.isatty())
    except Exception:
        return False


def _stage_boundaries() -> dict[str, tuple[int, int]]:
    ordered: list[tuple[str, int]] = []
    progress = 0
    for stage_name, weight in STAGE_PROGRESS_WEIGHTS.items():
        ordered.append((stage_name, progress))
        progress += weight

    boundaries: dict[str, tuple[int, int]] = {}
    for idx, (stage_name, start) in enumerate(ordered):
        end = start + STAGE_PROGRESS_WEIGHTS[stage_name]
        if idx == len(ordered) - 1:
            end = 100
        boundaries[stage_name] = (start, end)
    return boundaries


STAGE_BOUNDARIES = _stage_boundaries()


def load_historical_stage_timings(
    scenario_dir: Path,
    *,
    current_run_ref: str | None = None,
    limit: int = DEFAULT_HISTORY_WINDOW,
) -> list[dict[str, Any]]:
    manifests: list[tuple[str, dict[str, Any]]] = []
    run_paths = list((scenario_dir / "runs").glob("*/manifests/run_manifest.json"))
    current_manifest = scenario_dir / "current" / "manifests" / "run_manifest.json"
    if current_manifest.exists():
        run_paths.append(current_manifest)

    for manifest_path in run_paths:
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(payload.get("status")) != "completed":
            continue
        run_ref = str(payload.get("run_ref", ""))
        if current_run_ref is not None and run_ref == current_run_ref:
            continue
        stage_telemetry = payload.get("telemetry") or payload.get("stage_telemetry")
        if not isinstance(stage_telemetry, dict) or not stage_telemetry:
            continue
        updated_at = str(payload.get("updated_at", ""))
        manifests.append((updated_at, stage_telemetry))

    manifests.sort(key=lambda item: item[0], reverse=True)
    return [payload for _, payload in manifests[:limit]]


def summarize_historical_stage_durations(history: list[dict[str, Any]]) -> dict[str, float]:
    stage_durations: dict[str, list[float]] = {}
    for run_telemetry in history:
        for stage_name, stage_payload in run_telemetry.items():
            if not isinstance(stage_payload, dict):
                continue
            duration = stage_payload.get("duration_seconds")
            if isinstance(duration, (int, float)) and duration >= 0:
                stage_durations.setdefault(stage_name, []).append(float(duration))

    summary: dict[str, float] = {}
    for stage_name, durations in stage_durations.items():
        if not durations:
            continue
        ordered = sorted(durations)
        middle = len(ordered) // 2
        if len(ordered) % 2 == 1:
            summary[stage_name] = ordered[middle]
        else:
            summary[stage_name] = round((ordered[middle - 1] + ordered[middle]) / 2.0, 3)
    return summary


def summarize_bottlenecks(stage_telemetry: dict[str, Any]) -> dict[str, Any]:
    ranked = []
    total_duration = 0.0
    for stage_name, stage_payload in stage_telemetry.items():
        if not isinstance(stage_payload, dict):
            continue
        duration = stage_payload.get("duration_seconds")
        if not isinstance(duration, (int, float)):
            continue
        ranked.append({"stage": stage_name, "duration_seconds": float(duration)})
        total_duration += float(duration)

    ranked.sort(key=lambda item: item["duration_seconds"], reverse=True)
    return {
        "slowest_stage": ranked[0]["stage"] if ranked else None,
        "slowest_stage_seconds": ranked[0]["duration_seconds"] if ranked else None,
        "top_stages": ranked[:3],
        "total_tracked_seconds": round(total_duration, 3),
    }


@dataclass
class PipelineProgressEstimator:
    scenario_dir: Path
    current_run_ref: str
    history_window: int = DEFAULT_HISTORY_WINDOW
    weights: dict[str, int] = field(default_factory=lambda: dict(STAGE_PROGRESS_WEIGHTS))
    history: list[dict[str, Any]] = field(init=False)
    expected_stage_durations: dict[str, float] = field(init=False)
    pipeline_started_at_perf: float = field(default_factory=time.perf_counter)
    pipeline_started_at_iso: str = field(default_factory=utc_now_iso)
    current_stage_key: str = "initialization"
    current_stage_label: str = "Initializing pipeline"
    current_stage_started_at_perf: float = field(default_factory=time.perf_counter)
    current_stage_started_at_iso: str = field(default_factory=utc_now_iso)
    completed_stages: set[str] = field(default_factory=set)
    finished: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.history = load_historical_stage_timings(
            self.scenario_dir,
            current_run_ref=self.current_run_ref,
            limit=self.history_window,
        )
        self.expected_stage_durations = summarize_historical_stage_durations(self.history)

    def start_stage(self, stage_key: str, stage_label: str) -> None:
        with self._lock:
            self.current_stage_key = stage_key
            self.current_stage_label = stage_label
            self.current_stage_started_at_perf = time.perf_counter()
            self.current_stage_started_at_iso = utc_now_iso()

    def complete_stage(self, stage_key: str) -> None:
        with self._lock:
            self.completed_stages.add(stage_key)

    def complete_pipeline(self) -> None:
        with self._lock:
            self.finished = True

    def _completed_progress(self) -> int:
        return sum(self.weights.get(stage_name, 0) for stage_name in self.completed_stages)

    def _current_stage_expected_duration(self) -> float | None:
        expected = self.expected_stage_durations.get(self.current_stage_key)
        if expected is not None:
            return expected

        completed_progress = self._completed_progress()
        pipeline_elapsed = time.perf_counter() - self.pipeline_started_at_perf
        if completed_progress <= 0 or pipeline_elapsed <= 0:
            return None

        completed_fraction = completed_progress / 100.0
        if completed_fraction <= 0:
            return None
        estimated_total = pipeline_elapsed / completed_fraction
        return estimated_total * (self.weights.get(self.current_stage_key, 0) / 100.0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pipeline_elapsed = max(0.0, time.perf_counter() - self.pipeline_started_at_perf)
            stage_elapsed = max(0.0, time.perf_counter() - self.current_stage_started_at_perf)
            base_progress = self._completed_progress()
            current_weight = self.weights.get(self.current_stage_key, 0)
            expected_stage_duration = self._current_stage_expected_duration()

            stage_fraction = 0.0
            if current_weight > 0 and expected_stage_duration is not None and expected_stage_duration > 0:
                stage_fraction = min(stage_elapsed / expected_stage_duration, 0.99)

            progress_pct = min(99.0, base_progress + (current_weight * stage_fraction))
            if self.finished:
                progress_pct = 100.0

            eta_seconds: float | None = None
            if self.finished:
                eta_seconds = 0.0
            elif expected_stage_duration is not None and expected_stage_duration > 0:
                remaining_current = max(0.0, expected_stage_duration - stage_elapsed)
                remaining_future = sum(
                    self.expected_stage_durations.get(stage_name, 0.0)
                    for stage_name in self.weights
                    if stage_name not in self.completed_stages
                    and stage_name != self.current_stage_key
                )
                eta_seconds = remaining_current + remaining_future
            elif progress_pct > 0:
                estimated_total = pipeline_elapsed / (progress_pct / 100.0)
                eta_seconds = max(0.0, estimated_total - pipeline_elapsed)

            return {
                "progress_pct": int(round(progress_pct)),
                "progress_ratio": max(0.0, min(1.0, progress_pct / 100.0)),
                "current_stage": self.current_stage_label,
                "stage_started_at": self.current_stage_started_at_iso,
                "elapsed_seconds": round(pipeline_elapsed, 1),
                "eta_seconds": None if eta_seconds is None else round(eta_seconds, 1),
                "eta_text": format_eta(eta_seconds),
            }

    def status_payload(self) -> dict[str, Any]:
        snapshot = self.snapshot()
        return {
            "stage_started_at": snapshot["stage_started_at"],
            "elapsed_seconds": snapshot["elapsed_seconds"],
            "eta_seconds": snapshot["eta_seconds"],
            "eta_text": snapshot["eta_text"],
        }


@dataclass
class TerminalProgressRenderer:
    estimator: PipelineProgressEstimator
    enabled: bool = field(default_factory=detect_interactive_terminal)
    bar_width: int = 28
    refresh_interval_seconds: float = TERMINAL_PROGRESS_INTERVAL_SECONDS
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._render_loop, name="platform-terminal-progress", daemon=True)
        self._thread.start()

    def _render_loop(self) -> None:
        while not self._stop_event.is_set():
            self.render()
            self._stop_event.wait(self.refresh_interval_seconds)

    def render(self) -> None:
        if not self.enabled:
            return
        snapshot = self.estimator.snapshot()
        filled = min(self.bar_width, max(0, int(round(snapshot["progress_ratio"] * self.bar_width))))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        terminal_width = max(40, shutil.get_terminal_size((120, 20)).columns - 1)
        message = (
            f"\r[{bar}] {snapshot['progress_pct']:3d}% | "
            f"{snapshot['current_stage']} | elapsed {format_eta(snapshot['elapsed_seconds'])} | "
            f"eta {snapshot['eta_text']}"
        )
        print(message[:terminal_width].ljust(terminal_width), end="", file=sys.stderr, flush=True)

    def stop(self, *, success: bool, current_stage: str) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.render()
        status = "completed" if success else "failed"
        print(f"\nPlatform pipeline {status}: {current_stage}", file=sys.stderr, flush=True)


@dataclass
class StageTelemetryRecorder:
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    _stage_started_at: dict[str, float] = field(default_factory=dict)

    def start(self, stage_name: str, *, extra: dict[str, Any] | None = None) -> None:
        self._stage_started_at[stage_name] = time.perf_counter()
        self.stages.setdefault(stage_name, {})
        self.stages[stage_name]["started_at"] = utc_now_iso()
        self.stages[stage_name]["memory_before"] = current_process_memory_snapshot()
        if extra:
            self.stages[stage_name].update(extra)

    def finish(self, stage_name: str, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        started = self._stage_started_at.get(stage_name, time.perf_counter())
        payload = self.stages.setdefault(stage_name, {})
        payload["finished_at"] = utc_now_iso()
        payload["duration_seconds"] = round(time.perf_counter() - started, 3)
        payload["memory_after"] = current_process_memory_snapshot()
        if extra:
            payload.update(extra)
        return payload

    def as_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.stages))
