"""XLAB-01 -- cross-lab hygiene: no module imports a sibling rates lab or any
package outside {numpy, scipy, the Python standard library, lmm itself}.

Adversarial correction: the GATE is the allow-list, not a fixed sibling
blacklist (which would silently admit tvm/fixedalt/future labs).  Relative
(intra-package) imports are always allowed; a dynamic __import__/import_module
with a NON-literal argument is banned outright so the guard cannot be evaded.
Any cross-model reference number is recomputed inline, never imported.
"""
import ast
import sys
from pathlib import Path

import pytest

_PKG = Path(__file__).resolve().parent.parent / "lmm"
_ALLOWED = {"numpy", "scipy", "lmm"} | set(sys.stdlib_module_names)
# an explicit extra belt (redundant under the allow-list): sibling rates labs
_FORBIDDEN = {"hjm", "shortrate", "vasicek", "cir", "g2pp", "tvm", "fixedalt"}


def _root(name: str) -> str:
    return name.split(".")[0]


def _violations_in(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                r = _root(alias.name)
                if r not in _ALLOWED or r in _FORBIDDEN:
                    bad.append(f"{path.name}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue  # relative intra-package import: always allowed
            r = _root(node.module or "")
            if r not in _ALLOWED or r in _FORBIDDEN:
                bad.append(f"{path.name}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            is_import = (isinstance(fn, ast.Name) and fn.id == "__import__") or (
                isinstance(fn, ast.Attribute) and fn.attr == "import_module")
            if is_import:
                if not node.args:
                    continue
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    r = _root(arg0.value)
                    if r not in _ALLOWED or r in _FORBIDDEN:
                        bad.append(f"{path.name}: dynamic import {arg0.value}")
                else:
                    bad.append(f"{path.name}: non-literal dynamic import (banned)")
    return bad


def test_xlab01_no_forbidden_imports():
    files = sorted(_PKG.glob("*.py"))
    assert files, "no lmm source files found"
    violations: list[str] = []
    for f in files:
        violations += _violations_in(f)
    assert violations == [], f"forbidden imports found: {violations}"


def test_xlab01_allowlist_is_the_gate():
    # a hypothetical sibling import is caught by the allow-list, not the blacklist
    fake = ast.parse("import hullwhite_lab\n")
    node = fake.body[0]
    assert isinstance(node, ast.Import)
    r = _root(node.names[0].name)
    assert r not in _ALLOWED                              # rejected by allow-list
