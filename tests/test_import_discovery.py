"""Checks that the import smoke test (tests/test_imports.py) finds modules by itself.

Each test copies test_imports.py next to a throwaway package that is also named
`page_flip_recognition` and runs pytest on it in a subprocess, with that package
put first on PYTHONPATH so it shadows the real one.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SMOKE_TEST = Path(__file__).with_name("test_imports.py")


WriteFakePackage = Callable[[dict[str, str]], None]


@pytest.fixture
def write_fake_package(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> WriteFakePackage:
    """Return a function that writes a fake package, given as {file path: source}."""
    monkeypatch.setenv("PYTHONPATH", str(pytester.path))
    pytester.makepyfile(test_imports=SMOKE_TEST.read_text())

    def write_files(sources_by_path: dict[str, str]) -> None:
        for path_in_package, source in sources_by_path.items():
            path = pytester.path / path_in_package
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)

    return write_files


def test_every_module_in_the_package_is_collected(
    pytester: pytest.Pytester, write_fake_package: WriteFakePackage
) -> None:
    """Each module and subpackage gets exactly one case, named after it."""
    write_fake_package(
        {
            "page_flip_recognition/__init__.py": "",
            "page_flip_recognition/top.py": "",
            "page_flip_recognition/sub/__init__.py": "",
            "page_flip_recognition/sub/inner.py": "",
        }
    )

    result = pytester.runpytest_subprocess("--collect-only", "-q")

    case = "test_imports.py::test_module_imports_from_package_root"
    collected = {line for line in result.outlines if "::" in line}
    assert collected == {
        f"{case}[page_flip_recognition]",
        f"{case}[page_flip_recognition.sub]",
        f"{case}[page_flip_recognition.sub.inner]",
        f"{case}[page_flip_recognition.top]",
    }


@pytest.mark.parametrize(
    "broken_file",
    [
        pytest.param("page_flip_recognition/broken.py", id="module"),
        pytest.param("page_flip_recognition/broken/__init__.py", id="subpackage"),
    ],
)
def test_a_module_that_fails_to_import_fails_only_its_own_case(
    pytester: pytest.Pytester,
    write_fake_package: WriteFakePackage,
    broken_file: str,
) -> None:
    """A broken module or subpackage fails the case named after it; others pass."""
    write_fake_package(
        {
            "page_flip_recognition/__init__.py": "",
            "page_flip_recognition/healthy.py": "",
            broken_file: "raise RuntimeError('broken on import')",
        }
    )

    result = pytester.runpytest_subprocess("-rf")

    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(
        ["FAILED test_imports.py::*[[]page_flip_recognition.broken[]]*"]
    )
