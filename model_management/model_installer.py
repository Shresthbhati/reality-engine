"""Model installation: installs models into managed locations."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Optional


@dataclass
class InstallResult:
    model_id: str
    installed_path: str
    ok: bool
    error: Optional[str] = None


class ModelInstaller:
    def __init__(self, install_root: str) -> None:
        self.install_root = install_root
        os.makedirs(install_root, exist_ok=True)

    def install(self, model_id: str, source_path: str) -> InstallResult:
        target = os.path.join(self.install_root, model_id)
        if os.path.exists(target):
            return InstallResult(model_id=model_id, installed_path=target, ok=False,
                               error=f"model already installed: {model_id}")
        try:
            shutil.copytree(source_path, target)
            return InstallResult(model_id=model_id, installed_path=target, ok=True)
        except Exception as exc:  # noqa: BLE001
            return InstallResult(model_id=model_id, installed_path=target, ok=False, error=str(exc))

    def uninstall(self, model_id: str) -> bool:
        target = os.path.join(self.install_root, model_id)
        if not os.path.exists(target):
            return False
        shutil.rmtree(target)
        return True
