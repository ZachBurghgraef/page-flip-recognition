"""`python -m ml_framework.verify_store`: gate CI or a pre-finalize step on it."""

import pathlib
import subprocess
import sys

import pytest

from ml_framework.item_store import store_item
from ml_framework.verify_store import main

# Expected values from `printf '<content>' | sha256sum`.
ITEM_ONE = "1d79a1e5b5dea3c32539506612ed38557a4a855687c8e3c31a395efc9273a738"
ITEM_TWO = "ca53c5144733169a3c67385033b74a01eb190cf78056a5390a3f11aaa750cdf2"
ITEM_THREE = "de9a322c81b5c44734c08dd734f07fa310df4abd6efadf8855ffaa5debe17aea"


@pytest.fixture
def store_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """Return the root of an Item Store holding two intact Items."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "one.jpg").write_bytes(b"item one")
    (source / "two.jpg").write_bytes(b"item two")
    root = tmp_path / "item-store"
    store_item(source / "one.jpg", root)
    store_item(source / "two.jpg", root)
    return root


def test_a_clean_store_exits_zero(store_root: pathlib.Path) -> None:
    """Nothing wrong: exit status 0."""
    assert main([str(store_root)]) == 0


def test_a_corrupt_item_exits_non_zero_and_is_named(
    store_root: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt Item fails the check, and the output says which file it was."""
    stored = store_root / ITEM_ONE[:2] / f"{ITEM_ONE}.jpg"
    stored.chmod(0o600)
    stored.write_bytes(b"item 0ne")

    assert main([str(store_root)]) != 0
    assert str(stored) in capsys.readouterr().out


def _write_manifest(path: pathlib.Path, file_hashes: list[str]) -> pathlib.Path:
    """Write a CSV with a `file_hash` column and one other column, by hand."""
    lines = ["original_path,file_hash"]
    lines += [
        f"item_{index}.jpg,{file_hash}" for index, file_hash in enumerate(file_hashes)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_missing_item_exits_non_zero_and_is_named(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Manifest hash with no stored Item fails the check."""
    manifest = _write_manifest(
        tmp_path / "manifest.csv", [ITEM_ONE, ITEM_TWO, ITEM_THREE]
    )

    assert main([str(store_root), "--manifest", str(manifest)]) != 0
    assert ITEM_THREE in capsys.readouterr().out


def test_orphans_are_reported_but_pass(
    store_root: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A stored Item no Manifest names may belong to another variant: not a failure."""
    manifest = _write_manifest(tmp_path / "manifest.csv", [ITEM_ONE])

    assert main([str(store_root), "--manifest", str(manifest)]) == 0
    assert ITEM_TWO in capsys.readouterr().out


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    """Run `python -m ml_framework.verify_store` with the test's own interpreter."""
    command = [sys.executable, "-m", "ml_framework.verify_store", *args]
    # Our own module and test-made paths, no shell: nothing untrusted is run.
    return subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603


def test_runs_as_a_module(store_root: pathlib.Path) -> None:
    """`python -m ml_framework.verify_store` runs `main` and exits with its status."""
    (store_root / ITEM_ONE[:2] / f"{ITEM_ONE}.jpg").unlink()
    manifest = _write_manifest(store_root.parent / "manifest.csv", [ITEM_ONE])

    clean = _run_module(str(store_root))
    failing = _run_module(str(store_root), "--manifest", str(manifest))

    assert (clean.returncode, failing.returncode) == (0, 1)
    assert f"missing: {ITEM_ONE}" in failing.stdout
