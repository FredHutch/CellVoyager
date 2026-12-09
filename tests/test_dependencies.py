"""pyproject.toml (uv, pip) and environment.yml (conda) must list the same dependencies."""
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent

# conda-forge name -> PyPI name, where they differ
CONDA_TO_PYPI = {"python-igraph": "igraph"}


def _norm(spec: str) -> str:
    req = Requirement(spec)
    name = canonicalize_name(CONDA_TO_PYPI.get(req.name, req.name))
    extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
    return f"{name}{extras}{req.specifier}"


def _conda_deps() -> tuple[str, list[str]]:
    """(python version, other dependencies) from environment.yml, conda and pip entries alike."""
    python, deps = "", []
    in_deps = False
    for line in (ROOT / "environment.yml").read_text().splitlines():
        if line.startswith("dependencies:"):
            in_deps = True
            continue
        m = re.match(r"\s+-\s+(.+)", line)
        if not in_deps or not m:
            continue
        item = m.group(1).split("#")[0].strip()
        if item in ("pip", "pip:"):
            continue
        if item.startswith("python="):
            python = item.split("=", 1)[1]
        else:
            deps.append(item)
    return python, deps


def test_pyproject_matches_environment_yml():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    uv_deps = {_norm(d) for d in pyproject["project"]["dependencies"]}
    uv_deps |= {_norm(d) for d in pyproject["dependency-groups"]["dev"]}
    python, conda = _conda_deps()
    assert {_norm(d) for d in conda} == uv_deps
    assert (ROOT / ".python-version").read_text().strip() == python
    assert pyproject["project"]["requires-python"] == f">={python}"


def test_lockfile_and_requirements_cover_every_dependency():
    """uv.lock and requirements.txt must be regenerated after a dependency is added."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    names = {canonicalize_name(Requirement(d).name) for d in pyproject["project"]["dependencies"]}
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    locked = {canonicalize_name(p["name"]) for p in lock["package"]}
    assert names <= locked, f"run `uv lock`: missing {sorted(names - locked)}"
    pinned = {
        canonicalize_name(re.split(r"[=<>;\[ ]", line, maxsplit=1)[0])
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line and not line.startswith((" ", "#"))
    }
    assert names <= pinned, f"regenerate requirements.txt: missing {sorted(names - pinned)}"
