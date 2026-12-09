"""The ML Framework never depends on a Project or names a Project's data (ADR 0005).

In the shared workspace a Project package is importable from the ML Framework,
so these checks read the source instead of relying on the environment.
"""

import ast
import importlib.metadata
import pathlib
import re
import sys
import tomllib

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = PACKAGE_ROOT / "src" / "ml_framework"
TESTS = PACKAGE_ROOT / "tests"
PYPROJECT = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text())

# Words that belong to a Project's domain, never the ML Framework's. Matched as
# whole words, case-insensitively, so `HorizontalFlip` and `DataFrame` pass.
FORBIDDEN_WORDS = re.compile(
    r"\b(flip|flips|page_flip|page-flip|frame|frames|recording|recordings)\b",
    re.IGNORECASE,
)


def _requirement_name(requirement: str) -> str:
    """Return the normalised distribution name of a PEP 508 requirement."""
    name = re.match(r"[A-Za-z0-9._-]+", requirement)
    assert name is not None, requirement
    return re.sub(r"[-_.]+", "-", name.group()).lower()


DECLARED = {_requirement_name(r) for r in PYPROJECT["project"]["dependencies"]}


def _top_level_imports(path: pathlib.Path) -> set[str]:
    """Return the top-level module names a source file imports (absolute only)."""
    tree = ast.parse(path.read_text(), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def _allowed(module: str) -> bool:
    """Allow the standard library, the ML Framework itself, or a declared dependency."""
    if module in sys.stdlib_module_names or module == "ml_framework":
        return True
    distributions = importlib.metadata.packages_distributions().get(module, [])
    return any(_requirement_name(d) in DECLARED for d in distributions)


def _sources() -> list[pathlib.Path]:
    return sorted(SOURCE.rglob("*.py"))


def _tests() -> list[pathlib.Path]:
    """Return the ML Framework's tests: they leave with it when it moves out.

    This file is exempt: it has to spell out the forbidden words to find them.
    """
    this_file = pathlib.Path(__file__).resolve()
    return sorted(p for p in TESTS.rglob("*.py") if p.resolve() != this_file)


def test_the_framework_imports_only_the_stdlib_itself_and_declared_dependencies() -> (
    None
):
    """A Project import, or any undeclared one, fails here."""
    offending = {
        f"{path.relative_to(PACKAGE_ROOT)}: {module}"
        for path in _sources()
        for module in _top_level_imports(path)
        if not _allowed(module)
    }

    assert offending == set()


def test_the_framework_source_and_tests_name_no_project_data() -> None:
    """No Project words in code, comments, docstrings or test data."""
    offending = [
        f"{path.relative_to(PACKAGE_ROOT)}:{number}: {line.strip()}"
        for path in [*_sources(), *_tests()]
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if FORBIDDEN_WORDS.search(line)
    ]

    assert offending == []


def test_the_framework_pyproject_depends_on_no_project() -> None:
    """No Project among the dependencies, and no local (path or workspace) sources."""
    sources = PYPROJECT.get("tool", {}).get("uv", {}).get("sources", {})

    assert [d for d in DECLARED if FORBIDDEN_WORDS.search(d)] == []
    assert sources == {}
