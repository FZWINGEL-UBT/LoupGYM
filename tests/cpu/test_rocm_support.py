"""Mocked CPU tests for LoupGYM ROCm/HIP library discovery, preloading, and static port audit."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from loupgym import _lib as gym_lib

ROOT = Path(__file__).resolve().parents[2]


def _load_check_rocm_port():
    spec = importlib.util.spec_from_file_location("check_rocm_port", ROOT / "tools" / "check_rocm_port.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dual_backend_wheel_selection_and_preloads(tmp_path, monkeypatch):
    from loupmd import _core

    pkg = tmp_path / "loupgym"
    (pkg / "_lib" / "hip").mkdir(parents=True)
    names = ("libloupmd_ft.so", "libloup_lrsk_full_train_v3.so", "libloupstrain.so")
    for name in names:
        (pkg / "_lib" / name).write_bytes(b"")
        (pkg / "_lib" / "hip" / name).write_bytes(b"")

    preloads: list[str] = []
    monkeypatch.setattr(_core, "_preload_nvidia_libs", lambda: preloads.append("nvidia"))
    monkeypatch.setattr(_core, "_preload_rocm_libs", lambda: preloads.append("rocm"))
    monkeypatch.setattr(gym_lib, "_PKG_DIR", pkg)
    monkeypatch.setattr(gym_lib, "_REPO_ROOT", tmp_path)
    for var in ("LOUP_FT_LIB", "LOUP_LRSK_FT_LIB", "LOUP_STRAIN_LIB", "LOUP_LIB", "LOUP_ARCH", "LOUP_GPU"):
        monkeypatch.delenv(var, raising=False)

    # Auto on NVIDIA: picks _lib/<name> and preloads NVIDIA libs
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: False)
    for name in names:
        preloads.clear()
        assert gym_lib.find_native_lib(name) == pkg / "_lib" / name
        assert preloads == ["nvidia"]

    # Auto on AMD ROCm: picks _lib/hip/<name> and preloads ROCm libs
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: True)
    for name in names:
        preloads.clear()
        assert gym_lib.find_native_lib(name) == pkg / "_lib" / "hip" / name
        assert preloads == ["rocm"]
        preloads.clear()
        assert gym_lib.shipped_lib(name) == pkg / "_lib" / "hip" / name
        assert preloads == ["rocm"]

    # Explicit LOUP_GPU=rocm overrides NVIDIA presence; LOUP_GPU=cuda overrides ROCm presence
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: True)
    monkeypatch.setenv("LOUP_GPU", "rocm")
    preloads.clear()
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == pkg / "_lib" / "hip" / "libloupmd_ft.so"
    assert preloads == ["rocm"]

    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: True)
    monkeypatch.setenv("LOUP_GPU", "cuda")
    preloads.clear()
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == pkg / "_lib" / "libloupmd_ft.so"
    assert preloads == ["nvidia"]


def test_checkout_hip_and_env_overrides(tmp_path, monkeypatch):
    pkg = tmp_path / "loupgym"
    pkg.mkdir()
    hip_dir = tmp_path / "build" / "hip" / "gfx90a-gfx942-gfx1100"
    hip_dir.mkdir(parents=True)
    ft_hip = hip_dir / "libloupmd_ft.so"
    ft_hip.write_bytes(b"")
    custom = tmp_path / "custom_ft.so"
    custom.write_bytes(b"")

    monkeypatch.setattr(gym_lib, "_PKG_DIR", pkg)
    monkeypatch.setattr(gym_lib, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(gym_lib, "shipped_lib", lambda *a, **kw: None)
    monkeypatch.setattr(gym_lib, "_has_nvidia_gpu", lambda: False)
    monkeypatch.setattr(gym_lib, "_has_rocm_gpu", lambda: True)
    for var in ("LOUP_FT_LIB", "LOUP_LIB", "LOUP_ARCH", "LOUP_GPU"):
        monkeypatch.delenv(var, raising=False)

    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == ft_hip

    monkeypatch.setenv("LOUP_ARCH", "gfx90a,gfx942,gfx1100")
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == ft_hip

    monkeypatch.setenv("LOUP_FT_LIB", str(custom))
    assert gym_lib.find_native_lib("libloupmd_ft.so", env_var="LOUP_FT_LIB") == custom


def test_check_rocm_port_is_clean_on_loupgym_src():
    mod = _load_check_rocm_port()
    files, findings = mod.audit_tree([ROOT / "src"], root=ROOT)
    assert len(files) >= 35
    assert findings == []
