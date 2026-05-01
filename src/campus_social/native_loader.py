"""Optional native extension loader with Python fallback support."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import shutil
import sys
from typing import Any


@dataclass(frozen=True)
class NativeBackend:
    module: Any | None
    available: bool
    reason: str = ""


_BACKEND: NativeBackend | None = None


def _prepare_windows_dll_dirs() -> None:
    """Allow MinGW-built extension modules to find libstdc++/libgcc DLLs."""

    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    for exe_name in ("g++", "gcc"):
        exe = shutil.which(exe_name)
        if not exe:
            continue
        dll_dir = Path(exe).resolve().parent
        try:
            os.add_dll_directory(str(dll_dir))
        except OSError:
            pass


def _candidate_extension_paths() -> list[Path]:
    """Find installed native-extension files even when PYTHONPATH points at src/."""

    candidates: list[Path] = []
    seen: set[Path] = set()
    for entry in sys.path:
        root = Path(entry or ".").resolve()
        package_dir = root / "campus_social"
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            candidate = package_dir / f"_native{suffix}"
            if candidate.exists() and candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)
    return candidates


def _load_extension_file(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("campus_social._native", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_native() -> NativeBackend:
    """Load campus_social._native once and remember the result."""

    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND

    import_error = ""
    try:
        _prepare_windows_dll_dirs()
        from campus_social import _native  # type: ignore[attr-defined]

        _BACKEND = NativeBackend(module=_native, available=True)
        return _BACKEND
    except Exception as exc:  # pragma: no cover - exact import errors depend on platform
        import_error = str(exc)

    load_errors: list[str] = []
    for candidate in _candidate_extension_paths():
        try:
            _BACKEND = NativeBackend(module=_load_extension_file(candidate), available=True)
            return _BACKEND
        except Exception as exc:  # pragma: no cover - depends on local compiler/runtime
            load_errors.append(f"{candidate}: {exc}")

    reason = import_error
    if load_errors:
        reason = f"{reason}; direct extension load failed: {' | '.join(load_errors)}"
    _BACKEND = NativeBackend(module=None, available=False, reason=reason)
    return _BACKEND


def native_status_text() -> str:
    backend = load_native()
    if backend.available:
        return "native C++ extension available"
    return f"native C++ extension unavailable, using Python fallback ({backend.reason})"
