from __future__ import annotations

import os
from pathlib import Path


def configure_local_runtime() -> Path:
    """Keep CrewAI runtime state inside the project workspace."""
    project_root = Path(__file__).resolve().parent
    local_home = project_root / ".crewai_home"
    local_home.mkdir(parents=True, exist_ok=True)

    os.environ["HOME"] = str(local_home)
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("CREWAI_DISABLE_TRACKING", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")

    return local_home
