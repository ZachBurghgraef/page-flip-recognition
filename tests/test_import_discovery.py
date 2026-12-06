"""Checks that the import smoke test (tests/test_imports.py) finds modules by itself.

Each test copies test_imports.py next to a throwaway package that is also named
`page_flip_recognition` and runs pytest on it in a subprocess, with that package
put first on PYTHONPATH so it shadows the real one.
"""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

SMOKE_TEST = Path(__file__).with_name("test_imports.py")


@pytest.fixture
def fake_package(pytester, monkeypatch):
    """Return a function that writes a fake package, given as {file path: source}."""
    monkeypatch.setenv("PYTHONPATH", str(pytester.path))
    pytester.makepyfile(test_imports=SMOKE_TEST.read_text())

    def write(files):
        for relative, source in files.items():
            path = pytester.path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source)

    return write


def test_every_module_in_the_package_is_collected(pytester, fake_package):
    fake_package(
        {
            "page_flip_recognition/__init__.py": "",
            "page_flip_recognition/top.py": "",
            "page_flip_recognition/sub/__init__.py": "",
            "page_flip_recognition/sub/inner.py": "",
        }
    )

    result = pytester.runpytest_subprocess("--collect-only", "-q")

    collected = {line for line in result.outlines if "::" in line}
    assert collected == {
        "test_imports.py::test_module_imports_from_package_root[page_flip_recognition]",
        "test_imports.py::test_module_imports_from_package_root[page_flip_recognition.sub]",
        "test_imports.py::test_module_imports_from_package_root[page_flip_recognition.sub.inner]",
        "test_imports.py::test_module_imports_from_package_root[page_flip_recognition.top]",
    }


def test_a_module_that_fails_to_import_fails_the_case_named_after_it(
    pytester, fake_package
):
    fake_package(
        {
            "page_flip_recognition/__init__.py": "",
            "page_flip_recognition/healthy.py": "",
            "page_flip_recognition/broken.py": "raise RuntimeError('broken on import')",
        }
    )

    result = pytester.runpytest_subprocess("-rf")

    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(
        ["FAILED test_imports.py::*[[]page_flip_recognition.broken[]]*"]
    )


def test_a_subpackage_that_fails_to_import_fails_its_own_case_only(
    pytester, fake_package
):
    fake_package(
        {
            "page_flip_recognition/__init__.py": "",
            "page_flip_recognition/healthy.py": "",
            "page_flip_recognition/broken/__init__.py": "raise RuntimeError('broken on import')",
        }
    )

    result = pytester.runpytest_subprocess("-rf")

    result.assert_outcomes(passed=2, failed=1)
    result.stdout.fnmatch_lines(
        ["FAILED test_imports.py::*[[]page_flip_recognition.broken[]]*"]
    )
