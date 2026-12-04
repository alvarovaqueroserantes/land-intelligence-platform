from __future__ import annotations

import torch

import src.config.acceleration as acceleration
from src.config.settings import config
from src.heuristics.alns_solver import ALNSOperators
from src.neural_graphs.gat_encoder import SpatialFinancialEncoder
from src.neural_graphs.gat_encoder import should_compile_gat


def test_get_acceleration_profile_respects_forced_cpu(monkeypatch) -> None:
    monkeypatch.setattr(config.Acceleration, "MODE", "cpu")
    acceleration._PROFILE = None

    profile = acceleration.get_acceleration_profile(force_refresh=True)

    assert profile.enabled is False
    assert profile.device_type == "cpu"
    assert profile.reason == "forced_cpu_mode"

    acceleration._PROFILE = None


def test_get_acceleration_profile_uses_mps_when_available(monkeypatch) -> None:
    if getattr(torch.backends, "mps", None) is None:
        return
    monkeypatch.setattr(config.Acceleration, "MODE", "auto")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    acceleration._PROFILE = None

    profile = acceleration.get_acceleration_profile(force_refresh=True)

    assert profile.enabled is True
    assert profile.device_type == "mps"
    assert profile.reason == "mps_available"

    acceleration._PROFILE = None


def test_resolve_chunk_rows_respects_memory_budget_and_caps() -> None:
    profile = acceleration.AccelerationProfile(
        mode="auto",
        device=torch.device("cuda"),
        enabled=True,
        device_name="Test GPU",
        python_executable="C:/Python/python.exe",
        torch_version="2.11.0+cu129",
        torch_cuda_version="12.9",
        amp_enabled=True,
        amp_dtype=torch.bfloat16,
        compile_enabled=True,
        tf32_enabled=True,
        compute_capability=(12, 0),
        total_memory_bytes=8 * 1024 * 1024 * 1024,
        free_memory_bytes=6 * 1024 * 1024 * 1024,
        reserve_bytes=1 * 1024 * 1024 * 1024,
        chunk_target_bytes=256 * 1024 * 1024,
        reason="cuda_available",
    )

    rows = acceleration.resolve_chunk_rows(
        profile,
        num_columns=4096,
        dtype=torch.float32,
        buffers_per_row=3,
        min_rows=32,
        max_rows=512,
    )

    assert 32 <= rows <= 512
    assert profile.can_offload_bytes(128 * 1024 * 1024)


def test_repair_with_gnn_roulette_accepts_torch_tensor_scores() -> None:
    torch.manual_seed(7)

    repaired = ALNSOperators.repair_with_gnn_roulette(
        solution=[0],
        financial_scores=torch.tensor([0.1, 0.8, 0.4, 0.6], dtype=torch.float32),
        num_to_add=2,
    )

    assert repaired[0] == 0
    assert len(repaired) == 3
    assert len(set(repaired)) == 3


def test_should_compile_gat_disables_cuda_tf32_profile() -> None:
    profile = acceleration.AccelerationProfile(
        mode="auto",
        device=torch.device("cuda"),
        enabled=True,
        device_name="Test GPU",
        python_executable="C:/Python/python.exe",
        torch_version="2.9.0+cu129",
        torch_cuda_version="12.9",
        amp_enabled=True,
        amp_dtype=torch.bfloat16,
        compile_enabled=True,
        tf32_enabled=True,
        compute_capability=(12, 0),
        total_memory_bytes=8 * 1024 * 1024 * 1024,
        free_memory_bytes=6 * 1024 * 1024 * 1024,
        reserve_bytes=1 * 1024 * 1024 * 1024,
        chunk_target_bytes=256 * 1024 * 1024,
        reason="cuda_available",
    )

    assert should_compile_gat(profile) is False


def test_spatial_financial_encoder_falls_back_to_cpu_on_mps(monkeypatch) -> None:
    profile = acceleration.AccelerationProfile(
        mode="auto",
        device=torch.device("mps"),
        enabled=True,
        device_name="Apple Metal (MPS)",
        python_executable="python",
        torch_version="2.11.0",
        torch_cuda_version=None,
        amp_enabled=False,
        amp_dtype=None,
        compile_enabled=False,
        tf32_enabled=False,
        compute_capability=None,
        total_memory_bytes=None,
        free_memory_bytes=None,
        reserve_bytes=0,
        chunk_target_bytes=256 * 1024 * 1024,
        reason="mps_available",
    )
    monkeypatch.setattr("src.neural_graphs.gat_encoder.get_acceleration_profile", lambda: profile)

    encoder = SpatialFinancialEncoder()

    assert encoder.runtime_device.type == "cpu"
    assert encoder.execution_metadata["runtime_fallback"] == "mps_to_cpu_for_pyg_stability"
