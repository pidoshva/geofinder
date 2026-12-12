"""Preflight diagnostics (`geofinder doctor`) validating OS, dependencies, cameras, keys, and storage."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from typing import Literal

from .backends import build_backends
from .camera import CameraDiscovery
from .config import AppConfig
from .exceptions import CameraError
from .storage import check_disk_space, check_writable_dir

CheckStatus = Literal["PASS", "WARN", "FAIL"]


@dataclass(frozen=True)
class DiagnosticCheck:
    name: str
    status: CheckStatus
    detail: str


def run_diagnostics(config: AppConfig, *, probe_cameras: bool = True) -> list[DiagnosticCheck]:
    checks: list[DiagnosticCheck] = []

    # 1. OS & Python runtime
    py_ver = sys.version.split()[0]
    checks.append(
        DiagnosticCheck(
            name="Runtime",
            status="PASS" if sys.version_info >= (3, 10) else "FAIL",
            detail=f"Python {py_ver} on {platform.system()} {platform.release()} ({platform.machine()})",
        )
    )

    # 2. Configuration validation
    try:
        config.validate()
        checks.append(DiagnosticCheck(name="Config", status="PASS", detail="All configuration fields valid"))
    except Exception as exc:
        checks.append(DiagnosticCheck(name="Config", status="FAIL", detail=str(exc)))

    # 3. Pillow dependency
    try:
        import PIL

        checks.append(DiagnosticCheck(name="Pillow", status="PASS", detail=f"Installed ({PIL.__version__})"))
    except ImportError:
        checks.append(DiagnosticCheck(name="Pillow", status="FAIL", detail="Missing Pillow (pip install Pillow)"))

    # 4. OpenCV dependency & camera discovery
    cv2_ok = False
    try:
        import cv2  # type: ignore[import-not-found]

        cv2_ok = True
        checks.append(DiagnosticCheck(name="OpenCV", status="PASS", detail=f"Installed ({cv2.__version__})"))
    except ImportError:
        checks.append(
            DiagnosticCheck(
                name="OpenCV",
                status="WARN",
                detail="Not installed (pip install opencv-python for live webcams; folder/mock still work)",
            )
        )

    if probe_cameras and cv2_ok:
        try:
            cams = CameraDiscovery.list_cameras(max_probe_index=config.camera.max_probe_index)
            if cams:
                desc = ", ".join(f"#{c.index} ({c.width}x{c.height} via {c.backend_name})" for c in cams)
                checks.append(DiagnosticCheck(name="Cameras", status="PASS", detail=f"Found {len(cams)}: {desc}"))
            else:
                checks.append(
                    DiagnosticCheck(
                        name="Cameras",
                        status="WARN",
                        detail="No live camera detected (check hardware connection and OS camera permissions)",
                    )
                )
        except CameraError as exc:
            checks.append(DiagnosticCheck(name="Cameras", status="FAIL", detail=str(exc)))

    # 5. Backend credentials
    for backend in build_backends(config.backend):
        ok, detail = backend.check_credentials()
        checks.append(
            DiagnosticCheck(
                name=f"Backend:{backend.name}",
                status="PASS" if ok else "WARN",
                detail=detail,
            )
        )

    # 6. Storage writability & free disk space
    writable, write_msg = check_writable_dir(config.storage.output_dir)
    checks.append(DiagnosticCheck(name="OutputDir", status="PASS" if writable else "FAIL", detail=write_msg))

    disk_ok, free_mb = check_disk_space(config.storage.output_dir, config.storage.min_free_disk_mb)
    checks.append(
        DiagnosticCheck(
            name="DiskSpace",
            status="PASS" if disk_ok else "FAIL",
            detail=f"{free_mb:.1f} MiB free (minimum required: {config.storage.min_free_disk_mb} MiB)",
        )
    )

    return checks
