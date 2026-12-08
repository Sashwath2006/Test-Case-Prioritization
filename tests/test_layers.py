"""Architecture guard: the core stays language- and dataset-neutral.

Layers (see docs/ARCHITECTURE.md):
    tcp.core          imports nothing from the other tcp layers
    tcp.ingest        may import tcp.core
    tcp.integrations  may import tcp.core and tcp.ingest
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "tcp"

ALLOWED = {
    "core": {"core"},
    "ingest": {"core", "ingest"},
    "integrations": {"core", "ingest", "integrations"},
}


def _tcp_layers_imported(path: Path, root: Path = SRC) -> set[str]:
    """Top-level tcp layers a module imports, resolving relative imports."""
    module_parts = path.relative_to(root.parent).with_suffix("").parts  # ("tcp", "core", ...)
    package_parts = module_parts[:-1]  # same for a module and for a package's __init__
    layers: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import: climb from this module's package
                base = package_parts[: len(package_parts) - (node.level - 1)]
                names = [".".join([*base, node.module] if node.module else base)]
            elif node.module:
                names = [node.module]
        for name in names:
            parts = name.split(".")
            if parts[0] == "tcp" and len(parts) > 1:
                layers.add(parts[1])
    return layers


def _modules(layer: str) -> list[Path]:
    return sorted((SRC / layer).rglob("*.py"))


def test_every_layer_exists():
    for layer in ALLOWED:
        assert (SRC / layer / "__init__.py").is_file(), f"missing package tcp.{layer}"


def test_layers_only_import_downwards():
    violations = []
    for layer, allowed in ALLOWED.items():
        for path in _modules(layer):
            bad = _tcp_layers_imported(path) - allowed
            if bad:
                violations.append(f"{path.relative_to(SRC)} imports tcp.{', tcp.'.join(sorted(bad))}")
    assert not violations, "layer rule broken:\n" + "\n".join(violations)


def test_guard_catches_bad_imports(tmp_path):
    """The checker itself works: absolute and relative imports of tcp.ingest from core are both flagged."""
    root = tmp_path / "tcp"
    (root / "core").mkdir(parents=True)
    absolute = root / "core" / "absolute.py"
    absolute.write_text("from tcp.ingest.rtptorrent import build_tables\n")
    relative = root / "core" / "relative.py"
    relative.write_text("from ..integrations import cli\n")
    fine = root / "core" / "fine.py"
    fine.write_text("from . import schema\nfrom tcp.core.schema import JOBS\nimport pandas as pd\n")
    assert _tcp_layers_imported(absolute, root) == {"ingest"}
    assert _tcp_layers_imported(relative, root) == {"integrations"}
    assert _tcp_layers_imported(fine, root) == {"core"}
