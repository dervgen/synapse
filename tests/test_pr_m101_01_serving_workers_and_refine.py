# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M101-01 (NEG-M101-01) regression tests: refine wiring, VRAM unload hooks, and priority workers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving._studio._worker_specs import RFC0116_WORKER_SPECS
from dervgen_serving.vram_manager import VRAMBudgetManager
from synapse.errors import BackendUnavailableError, ExitCode
from synapse.refine._foundary_candidates import (
    CANONICAL_REFINE_SERVICES,
    query_foundary_refine_candidates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m101_01_refine_pipeline_uses_canonical_services_and_fails_closed_exit_30() -> None:
    """refine uses canonical ('flux', 'qwen_image_edit') (never 'sdxl') and exits 30 on failure."""
    src = (REPO_ROOT / "python" / "synapse" / "refine" / "pipeline.py").read_text(encoding="utf-8")
    assert '"sdxl"' not in src
    assert CANONICAL_REFINE_SERVICES == ("flux", "qwen_image_edit")

    called_services: list[str] = []

    class _FailingFoundaryClient:
        def infer(self, service: str, *, inputs: dict[str, Any]) -> Any:
            called_services.append(service)
            raise RuntimeError(f"{service} unreachable")

    crop = np.full((16, 16, 3), 0.5, dtype=np.float32)
    with pytest.raises(BackendUnavailableError) as exc_info:
        query_foundary_refine_candidates(
            _FailingFoundaryClient(),
            region_name="FACE",
            frame_index=0,
            bbox_xyxy=[4.0, 4.0, 20.0, 20.0],
            crop_acescg=crop,
        )
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert called_services == ["flux", "qwen_image_edit"]


def test_neg_m101_01_vram_manager_3_round_lru_invokes_unload_and_cpu_offload_hooks() -> None:
    """VRAMBudgetManager executes explicit unload_hook and handle .unload()/.to('cpu') across 3 LRU rounds."""
    events: list[str] = []

    class _UnloadableHandle:
        def __init__(self, name: str) -> None:
            self.name = name

        def unload(self) -> None:
            events.append(f"unload:{self.name}")

    class _TorchLikeHandle:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device: str) -> None:
            events.append(f"to_{device}:{self.name}")

    mgr = VRAMBudgetManager(
        max_vram_gb=10.0,
        allocated_vram_probe=lambda: 0.0,
        cuda_cleanup_hook=lambda: events.append("cuda_cleanup"),
    )

    # Round 1: explicit unload_hook
    mgr.acquire_model(
        "m1",
        6.0,
        loader=lambda mid, _off: {"id": mid},
        unload_hook=lambda h: events.append(f"hook:{h['id']}"),
    )
    mgr.release_model("m1")

    # Round 2: triggers eviction of m1, loads _UnloadableHandle
    mgr.acquire_model("m2", 6.0, loader=lambda mid, _off: _UnloadableHandle(mid))
    mgr.release_model("m2")

    # Round 3: triggers eviction of m2, loads _TorchLikeHandle
    mgr.acquire_model("m3", 6.0, loader=lambda mid, _off: _TorchLikeHandle(mid))
    mgr.release_model("m3")

    # Round 4: triggers eviction of m3
    mgr.acquire_model("m4", 6.0, loader=lambda mid, _off: {"id": mid})
    mgr.release_model("m4")

    assert mgr.eviction_count() == 3
    assert mgr.needs_graceful_restart is False
    assert "hook:m1" in events
    assert "unload:m2" in events
    assert "to_cpu:m3" in events
    assert events.count("cuda_cleanup") == 3


@pytest.mark.parametrize(
    ("script_rel", "expected_service"),
    [
        ("scripts/workers/trellis2_worker.py", "trellis2"),
        ("scripts/workers/couture_synth_worker.py", "couture_synth"),
        ("scripts/workers/diffusion_renderer_worker.py", "diffusion_renderer"),
    ],
)
def test_neg_m101_01_priority_workers_fail_closed_exit_30_without_weights(
    script_rel: str,
    expected_service: str,
    tmp_path: Path,
) -> None:
    """Priority serving workers exist and fail closed with Exit 30 JSON when weights are absent."""
    script = REPO_ROOT / script_rel
    assert script.is_file()
    assert RFC0116_WORKER_SPECS["diffusion_renderer"].default_worker_script == (
        "scripts/workers/diffusion_renderer_worker.py"
    )
    proc = subprocess.run(
        [sys.executable, str(script), "--model-dir", str(tmp_path / "missing_weights")],
        input="{}",
        capture_output=True,
        text=True,
        env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'python'}"},
        check=False,
    )
    assert proc.returncode == int(ExitCode.BACKEND_UNAVAILABLE), proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "error"
    assert payload["service"] == expected_service
    assert payload["exit_code"] == 30
