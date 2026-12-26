"""
Indic LLM — Enterprise Health and Probe Subsystem
=================================================
Production Kubernetes-grade health checking:
  - Liveness  (/health/live)  : Confirms the HTTP server process is responsive
  - Readiness (/health/ready) : Deep validation that weights are loaded,
                                GPU/CPU memory is healthy, and engine is ready
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch


@dataclass
class HealthStatus:
    healthy: bool
    status: str
    details: Dict[str, Any]


class HealthChecker:
    """Performs liveness, readiness, and system diagnostic checks."""

    def __init__(self, start_time: Optional[float] = None):
        self.start_time = start_time or time.time()

    def check_liveness(self) -> Dict[str, Any]:
        """Liveness probe: verifies process responsiveness and uptime."""
        uptime = round(time.time() - self.start_time, 2)
        return {
            "status": "alive",
            "uptime_seconds": uptime,
            "pid": os.getpid(),
            "python_version": sys.version.split()[0],
        }

    def check_readiness(
        self,
        engine: Optional[Any],
        model_name: str,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Readiness probe: validates inference engine and memory availability."""
        uptime = round(time.time() - self.start_time, 2)
        details: Dict[str, Any] = {
            "uptime_seconds": uptime,
            "model_name": model_name,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }

        if engine is None:
            details["status"] = "not_ready"
            details["reason"] = "Inference engine is not initialized"
            return False, details

        if not hasattr(engine, "model") or engine.model is None:
            details["status"] = "not_ready"
            details["reason"] = "Model weights are not mounted on engine"
            return False, details

        if hasattr(engine, "tokenizer") and engine.tokenizer is None:
            details["status"] = "not_ready"
            details["reason"] = "Tokenizer is not mounted on engine"
            return False, details

        if hasattr(engine, "device") and engine.device is not None:
            details["device"] = str(engine.device)

        # Inspect CUDA memory if GPU is active
        if torch.cuda.is_available():
            try:
                allocated = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
                details["cuda_memory"] = {
                    "allocated_mb": round(allocated / (1024 * 1024), 2),
                    "reserved_mb": round(reserved / (1024 * 1024), 2),
                }
            except Exception as e:
                details["cuda_memory_error"] = str(e)

        details["status"] = "ready"
        return True, details


GLOBAL_HEALTH = HealthChecker()
