"""Packaging, metadata, version parity, and zero-torch import tests for standalone LoupGYM."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def project():
    try:
        import tomllib as toml
    except ImportError:
        toml = pytest.importorskip("tomli")
    return toml.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_name_version_license_and_entry_point(project):
    meta = project["project"]
    assert meta["name"] == "loupgym"
    assert meta["dynamic"] == ["version"]
    assert project["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "loupgym.__version__"}
    assert meta["license"] == "MIT"
    assert meta["license-files"] == ["LICENSE", "NOTICE.md"]
    assert meta["scripts"] == {"loupgym": "loupgym.cli:main"}
    assert meta["requires-python"] == ">=3.10"
    assert project["build-system"]["build-backend"] == "setuptools.build_meta"
    assert meta["urls"]["Repository"] == "https://github.com/FZWINGEL-UBT/LoupGYM"


def test_version_matches_header():
    import loupgym

    hdr = (ROOT / "include" / "loupmd.h").read_text(encoding="utf-8")
    m = re.search(r'^#define\s+LOUP_VERSION\s+"([^"]+)"', hdr, re.MULTILINE)
    assert m is not None
    assert loupgym.__version__ == m.group(1)


def test_runtime_dependencies_and_extras(project):
    base = project["project"]["dependencies"]
    names = {d.split(";")[0].split("[")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower() for d in base}
    assert names == {"loupmd", "numpy", "ase", "scipy"}
    assert "torch" not in names

    extras = project["project"]["optional-dependencies"]
    assert set(extras) == {"pytorch", "dev"}
    pt = {d.split("=")[0].strip() for d in extras["pytorch"]}
    assert {"torch", "mace-torch", "graph_longrange", "cuequivariance", "cuequivariance-torch"} <= pt


def test_packages_and_dual_backend_package_data(project):
    st = project["tool"]["setuptools"]
    assert st["packages"]["find"]["include"] == ["loupgym*"]
    data = st["package-data"]["loupgym"]
    assert "_lib/*.so" in data
    assert "_lib/hip/*.so" in data
    assert "fasttrain/recipes/*.json" in data
    assert "distill/water_train.sh" in data


def test_import_loupgym_does_not_import_torch():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, loupgym; assert 'torch' not in sys.modules; print(loupgym.__version__)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "0.0.9"
