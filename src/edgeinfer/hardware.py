"""Collect machine and dependency metadata without personal identifiers."""

import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path


def collect_metadata(workspace: Path) -> dict:
    """Report detected resources and installed versions."""
    packages = {}
    for name in (
        "torch", "transformers", "datasets", "numpy", "onnx",
        "onnxruntime", "onnxscript", "scikit-learn", "psutil", "pytest",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    cpu_model = platform.processor() or None
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass

    metadata = {
        "os": platform.system(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "wsl": "microsoft" in platform.release().lower() if sys.platform == "linux" else False,
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "physical_cores": None,
        "ram_total_bytes": None,
        "ram_available_bytes": None,
        "disk_free_bytes": shutil.disk_usage(workspace).free,
        "python": platform.python_version(),
        "virtual_environment": sys.prefix != sys.base_prefix,
        "packages": packages,
    }
    if packages["psutil"] is not None:
        import psutil

        memory = psutil.virtual_memory()
        metadata.update(
            physical_cores=psutil.cpu_count(logical=False),
            ram_total_bytes=memory.total,
            ram_available_bytes=memory.available,
        )
    return metadata
